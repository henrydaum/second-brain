"""The security policy: may this call happen now?

Every SDK call a plugin or script makes — a floor syscall, or a method another
plugin provides — comes here before it runs, and so does running a plugin's or
a script's code at all. The answer is one of three:

  free    runs without asking
  ask     the user decides; if nobody is there to decide, refused
  never   refused, whatever anyone says

It is worked out fresh for every call from the call chain, the call's own
arguments, what the validator saw in the code that will run, and the four
standing permissions. Nothing else is remembered: a yes covers that one call.

Who decides what (docs/POLICY.md):
  * each syscall has a rule beside it (floor/rules.py), a function of the
    caller and the call's arguments — fs.write is free in the workspace and
    asks elsewhere, net.http is free for an allowed host, and so on
  * running code — calling a plugin's method, loading it, running a script —
    is judged like a script in the old Second Brain: free if the validator
    trusts the code or it ships with the app, free if every library it uses
    that the validator can't see inside is on the allowed-imports list,
    otherwise ask
  * the four standing permissions are lists in the floor's settings, written
    only by a user's "always allow" answer
  * modes, per session and in memory, as in the old app: lockdown
    refuses whatever would ask, yolo allows it, ask (the default) asks;
    "for the rest of this task" is yolo until whoever began the task ends it.
    Sessions and tasks are the caller's to define (begin_task / end_task)

Asking needs someone there: if the chain of calls did not start with the user
(a timer, the floor loading a plugin, a thread the plugin started) a call that
would ask is refused, never left waiting, and yolo does not reach it.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

from floor import store
from secondbrain.sdk import Denied

MAX_DEPTH = 8                  # longest chain of plugins calling plugins
REFUSAL_MEMORY = 30.0          # seconds a "no" is remembered, so a plugin can't re-ask in a loop
MODES = ("lockdown", "ask", "yolo")

# The standing permissions: the only consent that outlasts a call. Kept in the
# floor's settings (floor.<name>); a plugin can read them but never write them.
STANDING = {
    "allowed_hosts": "Sites plugins may reach without asking (a site covers its subdomains).",
    "writable_folders": "Folders plugins may write in without asking, besides the workspace.",
    "allowed_commands": "Commands plugins may run without asking: a program ('ls') or a program and sub-command ('git status').",
    "allowed_imports": "Libraries Second Brain can't see inside that plugins and scripts may use without asking ('PIL', 'sqlite3').",
}


# --- verdicts -----------------------------------------------------------------------

@dataclass(frozen=True)
class Ask:
    """The user decides. 'always' is what an "always allow" answer would add:
    (standing list, entries); None when no list applies."""
    title: str                                           # "Change files outside the workspace"
    detail: str = ""                                     # "/home/me/notes.md is not in a folder you allowed"
    always: tuple[str, tuple[str, ...]] | None = None


@dataclass(frozen=True)
class Never:
    reason: str


FREE = None
Verdict = Ask | Never | None


def strictest(*verdicts: Verdict) -> Verdict:
    """never beats ask beats free."""
    for kind in (Never, Ask):
        for v in verdicts:
            if isinstance(v, kind):
                return v
    return FREE


# --- the call chain -----------------------------------------------------------------

@dataclass(frozen=True)
class Chain:
    """Who started the work, and the plugins it passed through, last = the caller.
    'session' is a label whoever started the work gave it (the floor doesn't
    know what it stands for); modes are kept per session;
    'clocks' are the timeouts running along the way; they stop while the user
    is being asked something."""
    root: str = "floor"                    # "user" | "floor" | "plugin" (a plugin's own thread)
    links: tuple[str, ...] = ()
    clocks: tuple = field(default=(), compare=False, repr=False)
    session: str | None = None

    @property
    def caller(self) -> str:
        return self.links[-1] if self.links else self.root

    @property
    def attended(self) -> bool:
        return self.root == "user"

    def push(self, name: str) -> "Chain":
        return Chain(self.root, self.links + (name,), self.clocks, self.session)

    def timed(self, clock) -> "Chain":
        return Chain(self.root, self.links, self.clocks + (clock,), self.session)

    def __str__(self) -> str:
        return " → ".join((self.root, *self.links))


# --- the standing permissions -------------------------------------------------------

_lists_lock = threading.Lock()


def standing(name: str) -> list[str]:
    """One standing list, as stored (read live: a change applies to the next call)."""
    value = store.read("settings").get(f"floor.{name}", [])
    return [v for v in value if isinstance(v, str)] if isinstance(value, list) else []


def remember(name: str, entries: Iterable[str]) -> None:
    """Add to a standing list — only ever on a user's "always allow" answer."""
    if name not in STANDING:
        raise KeyError(name)
    with _lists_lock:
        def add(settings: dict) -> None:
            now = settings.get(f"floor.{name}") or []
            settings[f"floor.{name}"] = now + [e for e in entries if e not in now]
        store.update("settings", add)


# --- what the user is asked ---------------------------------------------------------

@dataclass(frozen=True)
class Question:
    who: str                       # who wants it, e.g. "workspace:cleaner"
    call: str                      # "fs.write", or "run images.resize"
    title: str
    detail: str
    args: dict                     # the call's arguments by name
    chain: Chain
    options: tuple[tuple[str, str], ...]     # (answer, label), in the order to show them

    def describe(self) -> str:
        lines = [str(self.chain), f"{self.title}: '{self.who}' wants {self.call}"]
        lines += [f"  {k}: {v!r}" for k, v in self.args.items()]
        if self.detail:
            lines.append(f"  {self.detail}")
        lines.append("  " + "  ".join(f"[{label}]" for _, label in self.options))
        return "\n".join(lines)


# The approver shows a Question and returns one of its options' answers:
# "once", "always", "task" or "no".
Approver = Callable[[Question], str]


class Policy:
    def __init__(self, approver: Approver | None = None) -> None:
        self.approver = approver
        self._modes: dict[str, str] = {}              # session -> mode
        self._tasks: dict[str, str | None] = {}       # session -> its task's mode, while a task is in flight
        self._refused: dict[tuple[str, str], float] = {}
        self._lock = threading.RLock()                # one question at a time

    # --- modes (memory only: a restart returns to ask) ------------------------------
    def mode(self, session: str | None) -> str:
        with self._lock:
            return self._tasks.get(session) or self._modes.get(session, "ask")

    def set_mode(self, session: str | None, mode: str, scope: str = "session") -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        with self._lock:
            if scope == "task":
                if session not in self._tasks:
                    raise ValueError("no task is in flight in that session")
                self._tasks[session] = mode
            else:
                self._modes[session] = mode

    def begin_task(self, session: str) -> None:
        with self._lock:
            self._tasks[session] = None

    def end_task(self, session: str) -> None:
        with self._lock:
            self._tasks.pop(session, None)

    def in_task(self, session: str | None) -> bool:
        return session in self._tasks

    # --- deciding -------------------------------------------------------------------
    def check(self, chain: Chain, who: str, call: str, verdict: Verdict, args: dict | None = None) -> None:
        """Return if the call may go ahead; raise Denied if not."""
        if verdict is FREE:
            return
        if isinstance(verdict, Never):
            raise Denied(f"{call} is not allowed: {verdict.reason}", "never")
        if not chain.attended or self.approver is None:
            raise Denied(f"'{who}' needs your approval for {call} ({_what(verdict)}), "
                         f"and nobody was there to give it", "unattended")
        mode = self.mode(chain.session)
        if mode == "yolo":
            return
        if mode == "lockdown":
            raise Denied(f"'{who}' needs your approval for {call} ({_what(verdict)}); "
                         f"this session is in lockdown", "lockdown")
        with self._lock:
            if time.monotonic() - self._refused.get((who, call), -REFUSAL_MEMORY) < REFUSAL_MEMORY:
                raise Denied(f"you did not allow '{who}' {call}", "refused")
            options = [("once", "Allow once")]
            if verdict.always:
                options.append(("always", f"Always allow {', '.join(verdict.always[1])}"))
            if self.in_task(chain.session):
                options.append(("task", "Allow, and stop asking for the rest of this task"))
            options.append(("no", "Deny"))
            question = Question(who, call, verdict.title, verdict.detail, dict(args or {}), chain, tuple(options))
            for clock in chain.clocks:
                clock.pause()
            try:
                answer = self.approver(question)
            finally:
                for clock in chain.clocks:
                    clock.resume()
            if answer == "always" and verdict.always:
                remember(*verdict.always)
            elif answer == "task" and self.in_task(chain.session):
                self.set_mode(chain.session, "yolo", scope="task")
            elif answer != "once":
                self._refused[(who, call)] = time.monotonic()
                raise Denied(f"you did not allow '{who}' {call}", "refused")


def _what(verdict: Ask) -> str:
    return f"{verdict.title}: {verdict.detail}" if verdict.detail else verdict.title


# --- running code -------------------------------------------------------------------

def code(name: str, tree: str, report) -> Verdict:
    """May this plugin's or script's code run? Judged like a script in the old
    Second Brain: free if the validator trusts it (everything it does goes
    through the SDK, where each call is judged on its own) or it ships with the
    app; free if every library it uses that the validator can't see inside is
    on the allowed-imports list; otherwise ask."""
    if tree == "bundled" or report is None or report.trusted:
        return FREE
    unseen = sorted((report.foreign | report.unmediated) - set(standing("allowed_imports")))
    if not unseen and not report.opaque:
        return FREE
    what = ", ".join(unseen) if unseen else "code the validator can't follow"
    return Ask(f"Run code Second Brain can't see inside",
               f"'{name}' uses {what}; what that does is not checked",
               ("allowed_imports", tuple(unseen)) if unseen and not report.opaque else None)
