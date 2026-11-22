"""The security policy: may this call happen now?

Every SDK call a plugin or script makes — a floor syscall, or a method another
plugin provides — comes here before it runs, and so does running a plugin's or
a script's code at all. The answer is one of three:

  free    runs without asking
  ask     needs approval: the approval mode in force decides how —
          lockdown refuses, ask puts it to the person, yolo allows, a plugin's
          mode answers for itself; if nobody is there to decide, refused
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
  * the standing lists are in the floor's settings, written only by a
    person's answer: four permissions ("always allow") and the silenced plugins
  * the approval mode in force is the strictest of the person's setting
    (floor.approval_mode) and of every plugin in the chain of calls: a
    plugin's own 'min_approval_mode' ("ask" or "lockdown") and the silenced list
    (floor.silenced_plugins, filled by a "silence" answer) only ever tighten
  * an "ask" that reaches the person goes as an approval dialog
    (floor/dialogs.py), answered by the front end or by a plugin with a
    @dialog method

Every plugin may ask the person — on the person's behalf, on a timer, from a
thread of its own. Only the floor's own work (loading plugins at startup) may
not: a question it would raise is refused, never left waiting. And asking
needs someone there to answer; with nobody, or no answer within the dialog's
time, the call is refused.

"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

from floor import store
from secondbrain.plugin import BUILTIN_MODES
from secondbrain.sdk import Denied

MAX_DEPTH = 8                  # longest chain of plugins calling plugins
MODE_SETTING = "floor.approval_mode"     # where the chosen approval mode is kept

# The standing permissions: the only consent that outlasts a call. Kept in the
# floor's settings (floor.<name>); a plugin can read them but never write them.
STANDING = {
    "allowed_hosts": "Sites plugins may reach without asking (a site covers its subdomains).",
    "writable_folders": "Folders plugins may write in without asking, besides the workspace.",
    "allowed_commands": "Commands plugins may run without asking: a program ('ls') or a program and sub-command ('git status').",
    "allowed_imports": "Libraries Second Brain can't see inside that plugins and scripts may use without asking ('PIL', 'sqlite3').",
    "silenced_plugins": "Plugins whose work is refused whatever needs approval, without asking (a 'silence' answer); "
                        "remove a name to hear from it again.",
}
SILENCED = "silenced_plugins"

# How strict each approval mode is; yolo and a plugin's mode are the loosest.
RANK = {"lockdown": 2, "ask": 1}


# --- verdicts -----------------------------------------------------------------------

@dataclass(frozen=True)
class Ask:
    """The user decides. 'always' is what an "always allow" answer would add:
    (standing list, entries); None when no list applies. 'person': only the
    person may answer — never the approval mode (switching modes is one)."""
    title: str                                           # "Change files outside the workspace"
    detail: str = ""                                     # "/home/me/notes.md is not in a folder you allowed"
    always: tuple[str, tuple[str, ...]] | None = None
    person: bool = False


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
    'clocks' are the timeouts running along the way; they stop while a question
    is being answered."""
    root: str = "floor"                    # "user" | "floor" | "plugin" (a plugin's own thread or timer)
    links: tuple[str, ...] = ()
    clocks: tuple = field(default=(), compare=False, repr=False)

    @property
    def caller(self) -> str:
        return self.links[-1] if self.links else self.root

    @property
    def attended(self) -> bool:
        """May this work put a question to the person? Everything but the floor's own."""
        return self.root != "floor"

    def push(self, name: str) -> "Chain":
        return Chain(self.root, self.links + (name,), self.clocks)

    def timed(self, clock) -> "Chain":
        return Chain(self.root, self.links, self.clocks + (clock,))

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
    person: bool = False           # only the person may answer it, never an approval mode
    always: tuple[str, tuple[str, ...]] | None = None    # what "always" would add: (standing list, entries)
    caller: dict = field(default_factory=dict)           # facts about the plugin asking (see data())
    mode: str = "ask"              # the approval mode in force for this request
    silence: str = ""              # the plugin a "silence" answer would silence: the one that started the work

    def data(self) -> dict:
        """The whole question as plain data — everything an approval mode, a front
        end or a log could want to know:

          call        the method asked for ("fs.write"), or "run notes.search" /
                      "load notes" / "run tidy.py" for running a plugin's or script's code
          capability  its capability ("fs"); "" for code
          title, detail   the floor's words: what would happen, and why it asks
          args        the call's arguments by name (long values shortened)
          who         the caller's key, "<tree>:<name>"
          caller      {name, tree, trusted, description, provides, requires}:
                      the plugin asking, as the registry knows it
          chain       {root, links, attended, text}: who started the work
                      ("user", "floor", "plugin"), the plugins it passed through,
                      whether a person started it
          options     the answers on offer, [{answer, label}]
          always      what "always" would add: {list, entries}, or None
          person      True if only a person may answer (never an approval mode)
          mode        the approval mode in force for this request
          silence     the plugin a "silence" answer would silence, or ""
        """
        return {"call": self.call, "capability": self.call.partition(".")[0] if " " not in self.call else "",
                "title": self.title, "detail": self.detail,
                "args": {k: v if len(repr(v)) <= 1000 else _short(v, 1000) for k, v in self.args.items()},
                "who": self.who, "caller": dict(self.caller),
                "chain": {"root": self.chain.root, "links": list(self.chain.links),
                          "attended": self.chain.attended, "text": str(self.chain)},
                "options": [{"answer": a, "label": l} for a, l in self.options],
                "always": {"list": self.always[0], "entries": list(self.always[1])} if self.always else None,
                "person": self.person, "mode": self.mode, "silence": self.silence}

    def describe(self) -> str:
        lines = [str(self.chain), f"{self.title}: '{self.who}' wants {self.call}"]
        lines += [f"  {k}: {_short(v)}" for k, v in self.args.items() if v is not None]
        if self.detail:
            lines.append(f"  {self.detail}")
        lines.append("  " + "  ".join(f"[{label}]" for _, label in self.options))
        return "\n".join(lines)


def _short(value: Any, limit: int = 100) -> str:
    text = repr(value)
    return text if len(text) <= limit else f"{text[:limit]}… ({len(text)} characters)"


# The approver is the person's side: it shows a Question and returns one of its
# options' answers ("once", "always", "silence", "no"), or None if nobody
# answered. The dispatcher's puts the question to the dialog answerers
# (floor/dialogs.py). The judge is a plugin's approval mode: it answers True
# (allow), False (refuse) or None (ask the person), or None if no plugin offers
# the mode just now.
Approver = Callable[[Question], "str | None"]
Judge = Callable[[str, Question], "bool | None"]


class Policy:
    def __init__(self, approver: Approver | None = None, can_ask: Callable[[Chain], bool] | None = None,
                 judge: Judge | None = None, minimum: Callable[[str], str] | None = None,
                 offered: Callable[[str], bool] | None = None) -> None:
        self.approver = approver
        self.can_ask = can_ask                        # is anyone there to answer a question from this chain?
        self.judge = judge                            # runs a plugin's approval mode
        self.minimum = minimum                        # a plugin's own 'min_approval_mode' ("" if none), by name
        self.offered = offered                        # is this plugin mode on offer just now?

    @property
    def mode(self) -> str:
        """The approval mode the person chose, kept in the floor's settings so it
        outlasts a restart (in_force() says what governs one request)."""
        value = store.read("settings").get(MODE_SETTING, "ask")
        return value if isinstance(value, str) and value else "ask"

    @mode.setter
    def mode(self, name: str) -> None:
        store.update("settings", lambda s: s.__setitem__(MODE_SETTING, name))

    def in_force(self, chain: Chain) -> tuple[str, str, bool]:
        """The approval mode governing work on this chain, why, and whether a
        plugin in the chain (its own 'min_approval_mode', or the person having
        silenced it) made it stricter than the person's setting."""
        mode, why, by_chain = self.mode, "your setting", False
        if mode not in BUILTIN_MODES and not (self.offered and self.offered(mode)):
            mode, why = "ask", f"'{mode}' is not on offer just now"
        silenced = set(standing(SILENCED))
        for name in chain.links:
            if name in silenced:
                floor_, reason = "lockdown", f"you silenced '{name}'"
            else:
                floor_, reason = (self.minimum(name) if self.minimum else ""), f"'{name}' runs under {{}} at most"
            if floor_ and RANK.get(floor_, 0) >= RANK.get(mode, 0):
                by_chain = True                       # the chain asks for this much by itself
                if RANK.get(floor_, 0) > RANK.get(mode, 0):
                    mode, why = floor_, reason.format(floor_)
        return mode, why, by_chain

    def check(self, chain: Chain, who: str, call: str, verdict: Verdict, args: dict | None = None,
              caller: dict | None = None) -> None:
        """Return if the call may go ahead; raise Denied if not. 'caller' is what
        the floor knows about the plugin asking (Question.data)."""
        if verdict is FREE:
            return
        if isinstance(verdict, Never):
            raise Denied(f"{call} is not allowed: {verdict.reason}", "never")
        in_force, why, by_chain = self.in_force(chain)
        mode = in_force
        if mode == "lockdown" and not (verdict.person and not by_chain):
            # The one thing lockdown lets through: a question only the person may
            # answer, when the lockdown is the person's own setting — so the
            # person can always switch it off, whatever front end they use.
            raise Denied(f"'{who}' needs approval for {call} ({_what(verdict)}), and the approval mode is "
                         f"lockdown ({why}): refused without asking", "lockdown")
        if verdict.person:
            mode = "ask"                              # only the person answers this one
        if mode == "yolo":
            return
        options = [("once", "Allow once")]
        if verdict.always:
            options.append(("always", f"Always allow {', '.join(verdict.always[1])}"))
        silence = chain.links[0] if chain.links else ""
        if silence:
            options.append(("silence", f"Silence '{silence}': refuse what it starts, without asking"))
        options.append(("no", "Deny"))
        question = Question(who, call, verdict.title, verdict.detail, dict(args or {}), chain, tuple(options),
                            verdict.person, verdict.always, dict(caller or {}), in_force, silence)
        if mode != "ask":                             # a plugin's mode answers first
            answer = self.judge(mode, question) if self.judge else None
            if answer is True:
                return
            if answer is False:
                raise Denied(f"approval mode '{mode}' did not allow '{who}' {call}", "refused")
        if not chain.attended or self.approver is None or (self.can_ask and not self.can_ask(chain)):
            raise Denied(f"'{who}' needs your approval for {call} ({_what(verdict)}), "
                         f"and nobody was there to give it", "unattended")
        for clock in chain.clocks:                   # waiting for the person doesn't count against anyone's time
            clock.pause()
        try:
            answer = self.approver(question)
        finally:
            for clock in chain.clocks:
                clock.resume()
        if answer is None:
            raise Denied(f"'{who}' needs your approval for {call} ({_what(verdict)}), "
                         f"and nobody answered", "unattended")
        if answer == "always" and verdict.always:
            remember(*verdict.always)
        elif answer == "silence" and silence:
            remember(SILENCED, (silence,))
            raise Denied(f"you silenced '{silence}', so '{who}' may not {call}", "refused")
        elif answer not in ("once", "always"):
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
