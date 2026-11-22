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

# The standing grants: the person's "Always allow …" answers, the only consent
# that outlasts a call. One table in the floor's settings, keyed by what each
# grant is about — a capability ("fs", "net", "proc"; "code" for libraries a
# plugin may use; "notes@notes" for a plugin's own capability, named with the
# plugin that gave the grants their meaning). The floor stores the entries as
# opaque strings; the capability's policy alone says what they mean and
# whether a request is covered. A plugin can read them but never write them.
STANDING_SETTING = "floor.standing"
STANDING_DOC = ("What the person always allows, by capability: folders for fs, sites for net, commands for proc, "
                "libraries for code, and what each plugin's own policies offered. Written by 'always allow' answers.")
# The lists the floor kept before the one table; read once and moved over.
OLD_LISTS = {"allowed_hosts": "net", "writable_folders": "fs", "allowed_commands": "proc", "allowed_imports": "code"}

# The person's "always" answers about one plugin using one capability:
# {plugin: [capability, ...]}, in the floor's settings like the lists above.
ALWAYS = {
    "always_allow": "What each plugin may do without asking, by capability: {'cleaner': ['config']}. "
                    "Written by an 'always allow' answer.",
    "always_deny": "What each plugin is refused without asking, whenever it would need approval, by capability: "
                   "{'backup': ['net']}. Written by an 'always deny' answer.",
}


# --- verdicts -----------------------------------------------------------------------

@dataclass(frozen=True)
class Ask:
    """The user decides. 'grant' is what an "Always allow …" answer would add to
    the standing grants for this capability ("example.com", "git push"); with no
    grant, 'always' says whether to offer "Always allow <plugin> using <capability>"
    instead (False: nothing can stand for this request — a command with no
    name, a plugin's own yes-or-no question). 'person': only the person may
    answer — never an approval mode (switching modes is one)."""
    title: str                                           # "Change files outside the workspace"
    detail: str = ""                                     # "/home/me/notes.md is not in a folder you allowed"
    grant: tuple[str, ...] | None = None
    always: bool = True
    person: bool = False


@dataclass(frozen=True)
class Never:
    reason: str


FREE = None
Verdict = Ask | Never | None
INVALID = object()            # from_data's answer for something that is not a verdict


def from_data(answer: Any) -> Any:
    """A verdict from the plain data a plugin's policy returns: None (free),
    {"verdict": "ask", "title", "detail", "grant", "always"}, or
    {"verdict": "never", "reason"} — as sdk.ask() and sdk.never() build them.
    Anything else: INVALID."""
    if answer is None:
        return FREE
    if not isinstance(answer, dict):
        return INVALID
    kind = answer.get("verdict")
    if kind == "never" and isinstance(answer.get("reason"), str) and answer["reason"].strip():
        return Never(answer["reason"])
    if kind == "ask" and isinstance(answer.get("title"), str) and answer["title"].strip():
        grant = answer.get("grant")
        if grant is not None and not (isinstance(grant, list) and grant and all(isinstance(g, str) and g for g in grant)):
            return INVALID
        detail, always = answer.get("detail", ""), answer.get("always", True)
        if not isinstance(detail, str) or not isinstance(always, bool):
            return INVALID
        return Ask(answer["title"], detail, tuple(grant) if grant else None, always)
    return INVALID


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
    read_only: bool = False                # a policy's chain: only the reading built-ins answer on it

    @property
    def caller(self) -> str:
        return self.links[-1] if self.links else self.root

    @property
    def attended(self) -> bool:
        """May this work put a question to the person? Everything but the floor's own."""
        return self.root != "floor"

    def push(self, name: str) -> "Chain":
        return Chain(self.root, self.links + (name,), self.clocks, self.read_only)

    def timed(self, clock) -> "Chain":
        return Chain(self.root, self.links, self.clocks + (clock,), self.read_only)

    def __str__(self) -> str:
        return " → ".join((self.root, *self.links))


# --- the standing permissions -------------------------------------------------------

_lists_lock = threading.Lock()


def standing(key: str) -> list[str]:
    """The standing grants for one key ("fs", "net", "proc", "code", "notes@notes"),
    as stored (read live: a change applies to the next call)."""
    return _standing_table(store.read("settings")).get(key, [])


def _standing_table(settings: dict) -> dict[str, list[str]]:
    """The one table of standing grants — built from the old four lists when a
    settings file still has those and not yet the table."""
    table = settings.get(STANDING_SETTING)
    if not isinstance(table, dict):
        table = {key: settings.get(f"floor.{old}") for old, key in OLD_LISTS.items()}
    return {k: [e for e in v if isinstance(e, str)] for k, v in table.items() if isinstance(k, str) and isinstance(v, list)}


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


def remember(key: str, entries: Iterable[str]) -> None:
    """Add standing grants under a key — only ever on a person's "always allow" answer."""
    with _lists_lock:
        def add(settings: dict) -> None:
            table = _standing_table(settings)
            now = table.get(key, [])
            table[key] = now + [e for e in entries if e not in now]
            settings[STANDING_SETTING] = table
            for old in OLD_LISTS:                    # the old lists are in the table now
                settings.pop(f"floor.{old}", None)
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
    grant: tuple[str, tuple[str, ...]] | None = None     # what "always" would add: (standing key, entries)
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
          grant       what "Always allow" would add to the standing grants: {key, entries}, or None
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
                "grant": {"key": self.grant[0], "entries": list(self.grant[1])} if self.grant else None,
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
              caller: dict | None = None, key: str | None = None) -> None:
        """Return if the call may go ahead; raise Denied if not. 'caller' is what
        the floor knows about the plugin asking (Question.data); 'key' is where
        this call's standing grants live (default: its capability; "code" for
        running code; "notes@notes" for a plugin's own policy).

        In order: free and never; the person's "always deny" for this plugin
        and capability; a lockdown a plugin in the chain asked for; the
        person's "always allow"; the person's own lockdown; then every other
        approval mode in force answers, and the strictest answer wins — no,
        then ask the person, then yes."""
        if verdict is FREE:
            return
        if isinstance(verdict, Never):
            raise Denied(f"{call} is not allowed: {verdict.reason}", "never")
        plugin = chain.links[-1] if chain.links else ""
        capability = call.partition(".")[0] if " " not in call else ""
        subject = (plugin, capability) if plugin and capability and not verdict.person else None
        key = key or capability or "code"
        if subject and capability in always("always_deny", plugin):
            raise Denied(f"'{who}' may not {call}: you chose to always deny '{plugin}' using {capability}", "refused")
        modes = self.in_force(chain)
        allowed = bool(subject and capability in always("always_allow", plugin) and verdict.always)
        self._lockdown(modes, allowed, verdict, who, call)
        if allowed:
            return                                    # the person's own "always" outranks every other mode
        question = self._question(who, call, verdict, args, caller, chain, modes, subject, key)
        if not verdict.person and self._modes_decide(modes, question, who, call):
            return
        answer = self._ask_person(chain, question, who, call, verdict)
        self._record(answer, question, verdict, who, call)

    @staticmethod
    def _lockdown(modes: list[InForce], allowed: bool, verdict: Ask, who: str, call: str) -> None:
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

    @staticmethod
    def _question(who, call, verdict: Ask, args, caller, chain, modes, subject, key) -> "Question":
        """The question as the person (or a mode) sees it, with its four answers:
        Allow once; Always allow (the grant the policy offered, else this plugin
        using this capability, else nothing); Deny once; Always deny."""
        options = [("once", "Allow once")]
        grant = (key, tuple(verdict.grant)) if verdict.grant else None
        if grant:
            options.append(("always", f"Always allow {', '.join(verdict.grant)}"))
        elif subject and verdict.always:
            options.append(("always", f"Always allow '{subject[0]}' using {subject[1]}"))
        options.append(("no", "Deny once"))
        if subject:
            options.append(("never", f"Always deny '{subject[0]}' using {subject[1]}"))
        return Question(who, call, verdict.title, verdict.detail, dict(args or {}), chain, tuple(options),
                        verdict.person, grant, dict(caller or {}), "+".join(m.mode for m in modes), subject)

    def _modes_decide(self, modes: list[InForce], question: "Question", who: str, call: str) -> bool:
        """Every mode in force answers; a no refuses, all yes allows (True), any
        'ask' leaves it to the person (False)."""
        answers = [self._answer(m.mode, question) for m in modes if m.mode != "lockdown"]
        for mode, answer in answers:
            if answer is False:
                raise Denied(f"approval mode '{mode}' did not allow '{who}' {call}", "refused")
        return all(answer is True for _, answer in answers)

    def _ask_person(self, chain: Chain, question: "Question", who: str, call: str, verdict: Ask) -> str:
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
        return answer

    @staticmethod
    def _record(answer: str, question: "Question", verdict: Ask, who: str, call: str) -> None:
        """Act on the person's answer: remember an "always", refuse a no."""
        plugin, capability = question.subject or ("", "")
        if answer == "always" and question.grant:
            remember(*question.grant)
        elif answer == "always" and question.subject and verdict.always:
            remember_always("always_allow", plugin, capability)
        elif answer == "never" and question.subject:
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
    unseen = sorted((report.foreign | report.unmediated) - set(standing("code")))
    if not unseen and not report.opaque:
        return FREE
    what = ", ".join(unseen) if unseen else "code the validator can't follow"
    return Ask(f"Run code Second Brain can't see inside",
               f"'{name}' uses {what}; what that does is not checked",
               tuple(unseen) if unseen and not report.opaque else None, always=False)
