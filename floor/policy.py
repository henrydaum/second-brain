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
    member of the kind "dialog"

Every plugin may ask the person — on the person's behalf, on a timer, from a
thread of its own. Only the floor's own work (loading plugins at startup) may
not: a question it would raise is refused, never left waiting. And asking
needs someone there to answer; with nobody, or no answer within the dialog's
time, the call is refused.

"""
from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Callable, Iterable, Mapping

from floor import store
from secondbrain.plugin import BUILTIN_MODES
from secondbrain.sdk import Denied, Failed, check_tags

MAX_DEPTH = 8                  # longest chain of plugins calling plugins
MODE_SETTING = "floor.approval_mode"     # where the chosen approval mode is kept
MODE_FROM = "floor.approval_mode_from"   # the plugin it was chosen from ("" for the floor's own modes); the floor's own note

# The standing answers: the person's "Always allow …" and "Always deny …", the
# only consent (or refusal) that outlasts a call. One table in the floor's
# settings, keyed by the capability method it is about — "proc.run",
# "calculator.add" — or "code" for the libraries a plugin may use:
#
#     {"proc.run": {"allow": ["git push"], "deny": ["rm"]},
#      "calculator.add": {"allow": ["*"]}}
#
# "*" means the whole method; other entries are the method's own grants,
# opaque strings its policy phrased and alone interprets (a folder, a site, a
# command). They hold for every plugin that calls the method. A plugin can read
# them but never write them.
STANDING_SETTING = "floor.standing"
WHOLE = "*"
STANDING_DOC = ("What the person always allows or always denies, by capability method: "
                "{'proc.run': {'allow': ['git push'], 'deny': ['rm']}, 'calculator.add': {'allow': ['*']}}; "
                "'*' is the whole method, 'code' the libraries plugins may use. Written by 'always' answers.")
# Where the older shapes' entries go: the four lists the floor kept first, and
# the per-capability table after them.
OLD_LISTS = {"allowed_hosts": "net", "writable_folders": "fs", "allowed_commands": "proc", "allowed_imports": "code"}
OLD_KEYS = {"fs": ("fs.write", "fs.write_bytes", "fs.mkdir", "fs.move", "fs.delete"), "net": ("net.http",),
            "proc": ("proc.run", "proc.start"), "code": ("code",)}
# Per-plugin tables from the first version of the four answers (one day old):
# they can't be turned into per-method answers, so they are dropped — with a
# warning naming what was in them — the next time an "always" is recorded.
OLD_TABLES = ("always_allow", "always_deny")


# --- verdicts -----------------------------------------------------------------------

@dataclass(frozen=True)
class Ask:
    """The user decides. 'grant' is what an "always" answer would be about, in
    the policy's own words ("example.com", "git push"); with no grant, 'always'
    says whether the whole method may be always allowed or denied (False:
    nothing can stand for this request — a command with no name, a plugin's
    own yes-or-no question). 'person': only the person may answer — never an
    approval mode (switching modes is one), and never with an "always"."""
    title: str                                           # "Change files outside the workspace"
    detail: str = ""                                     # "/home/me/notes.md is not in a folder you allowed"
    grant: tuple[str, ...] | None = None
    always: bool = True
    person: bool = False


@dataclass(frozen=True)
class Never:
    reason: str


@dataclass(frozen=True)
class Refused:
    """A refusal the person already gave: a policy found the request covered by
    a standing "Always deny" (a folder that contains the path, a command that
    starts the line). Raised as 'refused', like the floor's own exact match."""
    reason: str


FREE = None
Verdict = Ask | Never | Refused | None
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
    """never beats refused beats ask beats free."""
    for kind in (Never, Refused, Ask):
        for v in verdicts:
            if isinstance(v, kind):
                return v
    return FREE


# --- the call chain -----------------------------------------------------------------

@dataclass(frozen=True)
class Chain:
    """Who started the work, and the plugins it passed through, last = the caller.
    'clocks' are the timeouts running along the way; they stop while a question
    is being answered. 'tags' are the context plugins put on the work with
    sdk.scope(...) — a conversation, a turn; the floor carries them and reads none."""
    root: str = "floor"                    # "user" | "floor" | "plugin" (a plugin's own thread or timer)
    links: tuple[str, ...] = ()
    clocks: tuple = field(default=(), compare=False, repr=False)
    read_only: bool = False                # a policy's chain: only the reading built-ins answer on it
    tags: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}), hash=False)   # read-only

    @property
    def caller(self) -> str:
        return self.links[-1] if self.links else self.root

    @property
    def attended(self) -> bool:
        """May this work put a question to the person? Everything but the floor's own."""
        return self.root != "floor"

    def push(self, name: str) -> "Chain":
        return Chain(self.root, self.links + (name,), self.clocks, self.read_only, self.tags)

    def timed(self, clock) -> "Chain":
        return Chain(self.root, self.links, self.clocks + (clock,), self.read_only, self.tags)

    def tagged(self, more: Any) -> "Chain":
        """This chain with more tags on top: they add or shadow, never remove."""
        if not more:
            return self
        if not isinstance(more, dict):
            raise Failed("context tags are a dict of names and plain values", "invalid_argument")
        tags = MappingProxyType(check_tags({**self.tags, **more}))
        return Chain(self.root, self.links, self.clocks, self.read_only, tags)

    def __str__(self) -> str:
        return " → ".join((self.root, *self.links))


# --- the standing answers -----------------------------------------------------------

_lists_lock = threading.Lock()


def standing(key: str) -> dict[str, list[str]]:
    """The standing answers for one capability method ("proc.run", or "code"):
    {"allow": [...], "deny": [...]}, as stored (read live: a change applies to
    the next call). "*" in a list is the whole method."""
    entry = _standing_table(store.read("settings")).get(key, {})
    return {"allow": list(entry.get("allow", [])), "deny": list(entry.get("deny", []))}


def _standing_table(settings: dict) -> dict[str, dict[str, list[str]]]:
    """The one table, read defensively — and built from the older shapes (the
    four lists, or a table of plain lists per capability) if that is what the
    settings file still holds."""
    for old in OLD_TABLES:
        if settings.get(f"floor.{old}"):
            _warn_once(old, settings[f"floor.{old}"])
    raw = settings.get(STANDING_SETTING)
    if not isinstance(raw, dict):
        raw = {key: settings.get(f"floor.{old}") for old, key in OLD_LISTS.items()}
    table: dict[str, dict[str, list[str]]] = {}
    for key, value in raw.items():
        if not isinstance(key, str):
            continue
        if isinstance(value, list):                  # an older shape: allow-entries per capability
            for method in OLD_KEYS.get(key, ()):
                allow = table.setdefault(method, {}).setdefault("allow", [])
                allow += [e for e in value if isinstance(e, str) and e not in allow]
        elif isinstance(value, dict):
            entry = table.setdefault(key, {})
            for kind in ("allow", "deny"):
                entries = value.get(kind)
                if isinstance(entries, list):
                    have = entry.setdefault(kind, [])
                    have += [e for e in entries if isinstance(e, str) and e not in have]
    return table


_warned: set[str] = set()


def _warn_once(name: str, value: Any) -> None:
    if name not in _warned:
        _warned.add(name)
        logging.getLogger("floor.policy").warning(
            "settings.json still has floor.%s from an earlier version (%s); answers are now kept per capability "
            "method in floor.standing, so these are ignored and will be dropped", name, value)


def remember(key: str, entries: Iterable[str], kind: str = "allow") -> None:
    """Record an "always" answer: entries (or "*", the whole method) added to the
    method's allow or deny list — and taken off the other one. Only ever on a
    person's answer."""
    if kind not in ("allow", "deny"):
        raise ValueError(kind)
    other = "deny" if kind == "allow" else "allow"
    entries = list(entries)
    with _lists_lock:
        def change(settings: dict) -> None:
            table = _standing_table(settings)
            entry = table.setdefault(key, {})
            entry[kind] = entry.get(kind, []) + [e for e in entries if e not in entry.get(kind, [])]
            entry[other] = [e for e in entry.get(other, []) if e not in entries]
            settings[STANDING_SETTING] = table
            for old in (*OLD_LISTS, *OLD_TABLES):     # the old lists are in the table now; see OLD_TABLES
                settings.pop(f"floor.{old}", None)
        store.update("settings", change)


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
    label: str = ""                # what the call does, in plain words ("run a command"); "" -> the call's name

    @property
    def text(self) -> str:
        """The request in one plain sentence, for a person (or a model) to read:
        "'helper' wants to run a command: git push origin main"."""
        asker = self.caller.get("name") or self.who.rpartition(":")[2] or self.who
        what = self.label or self.call
        return f"'{asker}' wants to {what}" + (f": {self.detail}" if self.detail else "")

    def data(self) -> dict:
        """The whole question as plain data — everything an approval mode, a front
        end or a log could want to know:

          text        the request in one plain sentence, for a person or a model:
                      "'helper' wants to run a command: git push origin main"
          label       what the call does in plain words ("run a command"; the
                      method's @capability label, else its name)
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
          context     the tags on the chain ({"conversation": "c12"}), set by the
                      plugins along it with sdk.scope(...); {} when none
          options     the answers on offer, [{answer, label}]
          grant       what an "always" answer would be about: {key, entries} — the
                      method ("proc.run") and its grants, or ["*"] for the whole
                      method; None when no "always" is offered
          person      True if only a person may answer (never an approval mode)
          mode        the approval mode in force for this request; several joined
                      with "+" when more than one applies ("auto+careful")
        """
        return {"text": self.text, "label": self.label or self.call,
                "call": self.call, "capability": self.call.partition(".")[0] if " " not in self.call else "",
                "title": self.title, "detail": self.detail,
                "args": {k: v if len(repr(v)) <= 1000 else _short(v, 1000) for k, v in self.args.items()},
                "who": self.who, "caller": dict(self.caller),
                "chain": {"root": self.chain.root, "links": list(self.chain.links),
                          "attended": self.chain.attended, "text": str(self.chain)},
                "context": dict(self.chain.tags),
                "options": [{"answer": a, "label": l} for a, l in self.options],
                "grant": {"key": self.grant[0], "entries": list(self.grant[1])} if self.grant else None,
                "person": self.person, "mode": self.mode}

    def describe(self) -> str:
        """The question for a terminal: the chain, the plain sentence, the
        technical call and its arguments, the buttons."""
        lines = [str(self.chain), self.text, f"  ({self.who} → {self.call})"]
        lines += [f"  {k}: {_short(v)}" for k, v in self.args.items() if v is not None]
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
              caller: dict | None = None, key: str | None = None, label: str = "") -> None:
        """Return if the call may go ahead; raise Denied if not. 'label' is what
        the call does in plain words, shown to the person instead of its name. 'caller' is what
        the floor knows about the plugin asking (Question.data); 'key' is where
        this call's standing answers live (default: the method itself,
        "proc.run"; "code" for running code).

        In order: free and never; the person's standing "always deny"; a
        lockdown a plugin in the chain asked for; the person's standing
        "always allow"; the person's own lockdown; then every other approval
        mode in force answers, and the strictest answer wins — no, then ask the
        person, then yes."""
        if verdict is FREE:
            return
        if isinstance(verdict, Never):
            raise Denied(f"{call} is not allowed: {verdict.reason}", "never")
        if isinstance(verdict, Refused):
            raise Denied(f"'{who}' may not {call}: {verdict.reason}", "refused")
        key = key or (call if " " not in call else "code")
        covers = verdict.grant or ((WHOLE,) if verdict.always else ())   # what an "always" answer is about
        allowed = False
        if not verdict.person:
            held = standing(key)
            # A deny of the whole method refuses every request to it, even one the
            # policy says nothing can stand for; an allow only ever covers what
            # the policy offered to be covered.
            if WHOLE in held["deny"] or any(c in held["deny"] for c in covers):
                denied = (WHOLE,) if WHOLE in held["deny"] else covers
                raise Denied(f"'{who}' may not {call}: you chose to always deny {_named_grant(key, denied)}", "refused")
            allowed = bool(covers) and (WHOLE in held["allow"] or all(c in held["allow"] for c in covers))
        modes = self.in_force(chain)
        self._lockdown(modes, allowed, verdict, who, call)
        if allowed:
            return                                    # the person's own "always" outranks every other mode
        question = self._question(who, call, verdict, args, caller, chain, modes, key, covers, label)
        if not verdict.person and self._modes_decide(modes, question, who, call):
            return
        answer = self._ask_person(chain, question, who, call, verdict)
        self._record(answer, question, who, call)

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
    def _question(who, call, verdict: Ask, args, caller, chain, modes, key, covers, label="") -> "Question":
        """The question as the person (or a mode) sees it, with its four answers:
        Allow once; Always allow (the grants the policy offered, else the whole
        method); Deny once; Always deny (the same). A question only the person
        may answer, or one nothing can stand for, offers no "always"."""
        grant = (key, tuple(covers)) if covers and not verdict.person else None
        options = [("once", "Allow once")]
        shown = _shown_grant(label, *grant) if grant else ""
        shown = shown if shown.startswith(":") else f" {shown}"
        if grant:
            options.append(("always", f"Always allow{shown}"))
        options.append(("no", "Deny once"))
        if grant:
            options.append(("never", f"Always deny{shown}"))
        return Question(who, call, verdict.title, verdict.detail, dict(args or {}), chain, tuple(options),
                        verdict.person, grant, dict(caller or {}), "+".join(m.mode for m in modes), label)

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
    def _record(answer: str, question: "Question", who: str, call: str) -> None:
        """Act on the person's answer: remember an "always", refuse a no."""
        if answer == "always" and question.grant:
            remember(*question.grant, kind="allow")
        elif answer == "never" and question.grant:
            remember(*question.grant, kind="deny")
            raise Denied(f"you chose to always deny {_named_grant(*question.grant)}, so '{who}' may not {call}",
                         "refused")
        elif answer not in ("once", "always"):
            raise Denied(f"you did not allow '{who}' {call}", "refused")

    def _answer(self, mode: str, question: Question) -> tuple[str, "bool | None"]:
        """One mode's answer to a question: True (yes), False (no), None (ask the person)."""
        if mode == "yolo":
            return mode, True
        if mode == "ask":
            return mode, None
        return mode, (self.judge(mode, question) if self.judge else None)


def _named_grant(key: str, entries) -> str:
    """How an "always" answer names what it covers: "proc.run: git push, make",
    "calculator.add" (the whole method), or just the libraries for code."""
    entries = tuple(entries)
    if key == "code":
        return ", ".join(entries)
    return key if entries == (WHOLE,) else f"{key}: {', '.join(entries)}"


def _shown_grant(label: str, key: str, entries) -> str:
    """An "always" button's words after "Always allow" / "Always deny", for the
    person: the method's label instead of its name — ": run a command — git
    push", ": add two numbers" (the whole method)."""
    entries = tuple(entries)
    if key == "code" or not label:
        return _named_grant(key, entries)
    return f": {label}" if entries == (WHOLE,) else f": {label} — {', '.join(entries)}"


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
    unseen = sorted((report.foreign | report.unmediated) - set(standing("code")["allow"]))
    if not unseen and not report.opaque:
        return FREE
    what = ", ".join(unseen) if unseen else "code the validator can't follow"
    return Ask(f"Run code Second Brain can't see inside",
               f"'{name}' uses {what}; what that does is not checked",
               tuple(unseen) if unseen and not report.opaque else None, always=False)
