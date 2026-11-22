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
arguments, what the validator saw in the code that will run, and the person's
standing answers. Nothing else is remembered: a yes covers that one call.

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
    person's answer: four permissions ("always allow" a folder, a site, a
    command, a library), and what each plugin is always allowed or always
    denied, capability by capability
  * the approval modes in force are the person's setting (floor.approval_mode)
    and the 'min_approval_mode' of every plugin in the chain of calls; each
    answers the request — no, ask the person, or yes — and the strictest
    answer wins, so a plugin's own mode only ever tightens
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
MODE_FROM = "floor.approval_mode_from"   # the plugin it was chosen from ("" for the floor's own modes); the floor's own note

# The standing permissions: the only consent that outlasts a call. Kept in the
# floor's settings (floor.<name>); a plugin can read them but never write them.
STANDING = {
    "allowed_hosts": "Sites plugins may reach without asking (a site covers its subdomains).",
    "writable_folders": "Folders plugins may write in without asking, besides the workspace.",
    "allowed_commands": "Commands plugins may run without asking: a program ('make') or a program and sub-command ('git push').",
    "allowed_imports": "Libraries Second Brain can't see inside that plugins and scripts may use without asking ('PIL', 'sqlite3').",
}

# The person's "always" answers about one plugin using one capability:
# {plugin: [capability, ...]}, in the floor's settings like the lists above.
ALWAYS = {
    "always_allow": "What each plugin may do without asking, by capability: {'cleaner': ['config']}. "
                    "Written by an 'always allow' answer.",
    "always_deny": "What each plugin is refused without asking, whenever it would need approval, by capability: "
                   "{'backup': ['net']}. Written by an 'always deny' answer.",
}
# Never allowed always as a whole: fs, net and proc only by folder, site or
# command; dialog because each question a plugin asks is a different one.
NOT_ALWAYS_ALLOWED = ("fs", "net", "proc", "dialog")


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


def always(name: str, plugin: str) -> list[str]:
    """The capabilities a plugin is always allowed (or always denied), as stored."""
    value = store.read("settings").get(f"floor.{name}", {})
    caps = value.get(plugin, []) if isinstance(value, dict) else []
    return [c for c in caps if isinstance(c, str)] if isinstance(caps, list) else []


def remember_always(name: str, plugin: str, capability: str) -> None:
    """Record an "always allow" / "always deny" answer about a plugin's use of a
    capability; the opposite entry, if any, is dropped."""
    if name not in ALWAYS:
        raise KeyError(name)
    other = "always_deny" if name == "always_allow" else "always_allow"
    with _lists_lock:
        def change(settings: dict) -> None:
            for key, add in ((name, True), (other, False)):
                table = settings.get(f"floor.{key}")
                table = dict(table) if isinstance(table, dict) else {}
                held = table.get(plugin)
                caps = [c for c in (held if isinstance(held, list) else []) if c != capability]
                if add:
                    caps.append(capability)
                if caps:
                    table[plugin] = caps
                else:
                    table.pop(plugin, None)
                settings[f"floor.{key}"] = table
        store.update("settings", change)


def remember(name: str, entries: Iterable[str]) -> None:
    """Add to a standing list — only ever on a user's "always allow" answer."""
    if name not in STANDING:
        raise KeyError(name)
    with _lists_lock:
        def add(settings: dict) -> None:
            now = settings.get(f"floor.{name}")
            now = now if isinstance(now, list) else []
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
    mode: str = "ask"              # the approval mode(s) in force for this request: "ask", "auto+careful"
    subject: tuple[str, str] | None = None   # (plugin, capability) the "always" answers would be about, if any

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
          mode        the approval mode in force for this request; several joined
                      with "+" when more than one applies ("auto+careful")
          subject     {plugin, capability} an "always allow" / "always deny"
                      answer would be about, or None
        """
        return {"call": self.call, "capability": self.call.partition(".")[0] if " " not in self.call else "",
                "title": self.title, "detail": self.detail,
                "args": {k: v if len(repr(v)) <= 1000 else _short(v, 1000) for k, v in self.args.items()},
                "who": self.who, "caller": dict(self.caller),
                "chain": {"root": self.chain.root, "links": list(self.chain.links),
                          "attended": self.chain.attended, "text": str(self.chain)},
                "options": [{"answer": a, "label": l} for a, l in self.options],
                "always": {"list": self.always[0], "entries": list(self.always[1])} if self.always else None,
                "person": self.person, "mode": self.mode,
                "subject": {"plugin": self.subject[0], "capability": self.subject[1]} if self.subject else None}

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
# options' answers ("once", "always", "no", "never"), or None if nobody
# answered. The dispatcher's puts the question to the dialog answerers
# (floor/dialogs.py). The judge is a plugin's approval mode: it answers True
# (allow), False (refuse) or None (ask the person), or None if no plugin offers
# the mode just now.
Approver = Callable[[Question], "str | None"]
Judge = Callable[[str, Question], "bool | None"]


@dataclass(frozen=True)
class InForce:
    """One approval mode governing a request, and where it comes from."""
    mode: str
    why: str                       # "your setting", "'agents' asks for it"
    by_chain: bool = False         # a plugin in the chain asked for it (not the person's own setting)


class Policy:
    def __init__(self, approver: Approver | None = None, can_ask: Callable[[Chain], bool] | None = None,
                 judge: Judge | None = None, minimum: Callable[[str], str] | None = None,
                 offered: Callable[[str], str] | None = None) -> None:
        self.approver = approver
        self.can_ask = can_ask                        # is anyone there to answer a question from this chain?
        self.judge = judge                            # runs a plugin's approval mode
        self.minimum = minimum                        # a plugin's own 'min_approval_mode' ("" if none), by name
        self.offered = offered                        # the plugin offering this mode just now, or ""

    @property
    def mode(self) -> str:
        """The approval mode the person chose, kept in the floor's settings so it
        outlasts a restart (in_force() says what governs one request)."""
        value = store.read("settings").get(MODE_SETTING, "ask")
        return value if isinstance(value, str) and value else "ask"

    def choose(self, name: str, provider: str = "") -> None:
        """Record the person's choice of mode, and the plugin offering it — a
        plugin's mode is chosen from that plugin, not by name alone: if another
        plugin later offers a mode of the same name, it is not the one chosen."""
        store.update("settings", lambda s: s.update({MODE_SETTING: name, MODE_FROM: provider}))

    def chosen(self) -> str:
        """The chosen mode if it can answer now, else "ask": a plugin's mode
        counts only while the plugin it was chosen from is offering it."""
        settings = store.read("settings")
        name = settings.get(MODE_SETTING, "ask")
        if not isinstance(name, str) or not name:
            return "ask"
        if name in BUILTIN_MODES:
            return name
        owner = self.offered(name) if self.offered else ""
        return name if owner and owner == settings.get(MODE_FROM) else "ask"

    def in_force(self, chain: Chain) -> list[InForce]:
        """Every approval mode governing work on this chain: the person's
        setting, then what each plugin along the chain asks for with its
        'min_approval_mode'. A request must satisfy all of them (check()), so a
        plugin's own mode can only tighten. A plugin's mode that is not on
        offer just now counts as ask."""
        found = [InForce(self.chosen(), "your setting")]
        for name in chain.links:
            wanted = self.minimum(name) if self.minimum else ""
            if not wanted:
                continue
            mode = self._on_offer(wanted)
            same = next((m for m in found if m.mode == mode), None)
            if same is None:
                found.append(InForce(mode, f"'{name}' asks for it", True))
            elif not same.by_chain:                   # the chain asks for this much by itself, too
                found[found.index(same)] = InForce(mode, same.why, True)
        return found

    def _on_offer(self, mode: str) -> str:
        return mode if mode in BUILTIN_MODES or (self.offered and self.offered(mode)) else "ask"

    def check(self, chain: Chain, who: str, call: str, verdict: Verdict, args: dict | None = None,
              caller: dict | None = None) -> None:
        """Return if the call may go ahead; raise Denied if not. 'caller' is what
        the floor knows about the plugin asking (Question.data).

        In order: free and never; the person's "always deny" for this plugin
        and capability; a lockdown a plugin in the chain asked for; the
        person's "always allow"; the person's own lockdown; then every other
        approval mode in force is asked, and the strictest answer wins — no,
        then ask the person, then yes."""
        if verdict is FREE:
            return
        if isinstance(verdict, Never):
            raise Denied(f"{call} is not allowed: {verdict.reason}", "never")
        plugin = chain.links[-1] if chain.links else ""
        capability = call.partition(".")[0] if " " not in call else ""
        subject = (plugin, capability) if plugin and capability and not verdict.person else None
        if subject and capability in always("always_deny", plugin):
            raise Denied(f"'{who}' may not {call}: you chose to always deny '{plugin}' using {capability}", "refused")
        modes = self.in_force(chain)
        summary = "+".join(m.mode for m in modes)
        allowed = bool(subject and capability in always("always_allow", plugin)
                       and capability not in NOT_ALWAYS_ALLOWED)
        for m in modes:
            if m.mode != "lockdown":
                continue
            # A lockdown a plugin in the chain asked for lets nothing through.
            # The person's own lockdown still honours the person's own answers:
            # an "always allow", and a question only the person may answer — so
            # they can always switch it off, whatever front end they use.
            if m.by_chain or not (allowed or verdict.person):
                raise Denied(f"'{who}' needs approval for {call} ({_what(verdict)}), and the approval mode is "
                             f"lockdown ({m.why}): refused without asking", "lockdown")
        if allowed:
            return                                    # the person's own "always" outranks every other mode
        options = [("once", "Allow once")]
        if verdict.always:
            options.append(("always", f"Always allow {', '.join(verdict.always[1])}"))
        elif subject and capability not in NOT_ALWAYS_ALLOWED:
            options.append(("always", f"Always allow '{plugin}' using {capability}"))
        options.append(("no", "Deny once"))
        if subject:
            options.append(("never", f"Always deny '{plugin}' using {capability}"))
        question = Question(who, call, verdict.title, verdict.detail, dict(args or {}), chain, tuple(options),
                            verdict.person, verdict.always, dict(caller or {}), summary, subject)
        if not verdict.person:                        # only the person answers a person's question
            answers = [self._answer(m.mode, question) for m in modes if m.mode != "lockdown"]
            if any(mode for mode, answer in answers if answer is False):
                refuser = next(mode for mode, answer in answers if answer is False)
                raise Denied(f"approval mode '{refuser}' did not allow '{who}' {call}", "refused")
            if all(answer is True for _, answer in answers):
                return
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
        elif answer == "always" and subject and capability not in NOT_ALWAYS_ALLOWED:
            remember_always("always_allow", plugin, capability)
        elif answer == "never" and subject:
            remember_always("always_deny", plugin, capability)
            raise Denied(f"you chose to always deny '{plugin}' using {capability}, so '{who}' may not {call}", "refused")
        elif answer not in ("once", "always"):
            raise Denied(f"you did not allow '{who}' {call}", "refused")

    def _answer(self, mode: str, question: Question) -> tuple[str, "bool | None"]:
        """One mode's answer to a question: True (yes), False (no), None (ask the person)."""
        if mode == "yolo":
            return mode, True
        if mode == "ask":
            return mode, None
        return mode, (self.judge(mode, question) if self.judge else None)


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
