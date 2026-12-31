"""The security policy: may this call happen now? (docs/POLICY.md)

Every SDK call a plugin or script makes comes here before it runs, and so does
running its code at all. The answer is free, ask (the approval mode decides
how; with nobody to decide, refused) or never, worked out fresh for every call
from the chain, the arguments, what the validator saw and the person's standing
answers; a yes covers that one call. A syscall's rule is beside it
(kernel/rules.py). The standing answers are written only by the person's
"always". Only the kernel's own work may not ask: it is refused.
"""
from __future__ import annotations

import threading
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any, Callable, Iterable, Mapping

from kernel import store
from kernel.sandbox import is_policy_answer
from kernel.plugin import BUILTIN_MODES
from kernel.sdk import UNATTENDED, Denied, Failed, merge_tags

MAX_DEPTH = 16                 # longest chain of plugins calling plugins
MODE_SETTING = "kernel.approval_mode"     # where the chosen approval mode is kept
MODE_FROM = "kernel.approval_mode_from"   # the plugin it was chosen from ("" for the kernel's own modes); the kernel's own note

# The standing answers: the person's "Always allow …" and "Always deny …", the
# only consent (or refusal) that outlasts a call. One table in the kernel's
# settings, keyed by capability method, or "code" for libraries (STANDING_DOC
# shows the shape; docs/POLICY.md §4). "*" is the whole method; other entries
# are grants only the method's policy interprets. They hold for every plugin
# that calls the method; a plugin can read them but never write them.
STANDING_SETTING = "kernel.standing"
WHOLE = "*"
STANDING_DOC = ("What the person always allows or always denies, by capability method: "
                "{'proc.run': {'allow': ['git push'], 'deny': ['rm']}, 'calculator.add': {'allow': ['*']}}; "
                "'*' is the whole method, 'code' the libraries plugins may use. Written by 'always' answers.")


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
    starts the line). Raised as 'refused', like the kernel's own exact match."""
    reason: str


FREE = None
Verdict = Ask | Never | Refused | None
INVALID = object()            # from_data's answer for something that is not a verdict


def from_data(answer: Any) -> Any:
    """A verdict from the plain data a plugin's policy returns: None (free),
    {"verdict": "ask", "title", "detail", "grant", "always"}, or
    {"verdict": "never", "reason"} — as sdk.ask() and sdk.never() build them.
    Anything else: INVALID."""
    if not is_policy_answer(answer):                 # one rule, checked in the box too
        return INVALID
    if answer is None:
        return FREE
    if answer["verdict"] == "never":
        return Never(answer["reason"])
    grant = answer.get("grant")
    return Ask(answer["title"], answer.get("detail", ""), tuple(grant) if grant else None, answer.get("always", True))


def strictest(*verdicts: Verdict) -> Verdict:
    """never beats refused beats ask beats free."""
    for kind in (Never, Refused, Ask):
        for v in verdicts:
            if isinstance(v, kind):
                return v
    return FREE


# --- the call chain -----------------------------------------------------------------

class Cancel:
    """A flag that rides among a chain's clocks: once set, every wait beneath the
    point it was added (a command, a question, a join) ends with Failed 'cancelled'.
    threading.cancel and closing a stream set it. It is never checked by dispatch:
    cleanup after a cancel still needs the SDK."""

    def __init__(self) -> None:
        self.event = threading.Event()

    def pause(self) -> None:                # a clock among clocks: waiting for the person changes nothing
        pass

    resume = pause


@dataclass(frozen=True)
class Chain:
    """Who started the work, and the plugins it passed through, last = the caller.
    'clocks' are the timeouts running along the way; they stop while a question
    is being answered. 'tags' are the context plugins put on the work with
    sdk.scope(...) — a conversation, a turn; the kernel carries them and reads only 'unattended'."""
    root: str = "kernel"                    # "user" | "kernel" | "plugin" (its own thread or timer), or words: "the computer Windows"
    links: tuple[str, ...] = ()
    clocks: tuple = field(default=(), compare=False, repr=False)
    read_only: bool = False                # a policy's chain: only the reading built-ins answer on it
    tags: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}), hash=False)   # read-only
    observing: tuple[str, ...] = ()        # the plugins whose @observe caused this work: they don't hear of it

    @property
    def caller(self) -> str:
        return self.links[-1] if self.links else self.root

    @property
    def unattended(self) -> bool:            # a plugin along it said nobody is there: sdk.scope(unattended=True)
        return bool(self.tags.get(UNATTENDED))

    @property
    def attended(self) -> bool:
        """May this work put a question to the person? Everything but the kernel's own and unattended work."""
        return self.root != "kernel" and not self.unattended

    def push(self, name: str) -> "Chain":
        """One plugin longer."""
        return replace(self, links=self.links + (name,))

    def timed(self, clock) -> "Chain":
        return replace(self, clocks=self.clocks + (clock,))

    @property
    def cancelled(self) -> bool:
        """Was the work this chain is part of cancelled, anywhere along it?"""
        return any(isinstance(c, Cancel) and c.event.is_set() for c in self.clocks)

    def check(self) -> None:
        if self.cancelled:
            raise Failed(f"cancelled: the work '{self.caller}' was doing was stopped", "cancelled")

    def tagged(self, more: Any) -> "Chain":
        """This chain with more tags on top: they add or shadow, never remove, and unattended work stays so."""
        if not more:
            return self
        if not isinstance(more, dict):
            raise Failed("context tags are a dict of names and plain values", "invalid_argument")
        tags = MappingProxyType(merge_tags(dict(self.tags), more))
        return replace(self, tags=tags)

    @contextmanager
    def paused(self):
        """Stop every clock along the chain for the block: waiting for the person
        (or for a judge) is nobody's running time."""
        for clock in self.clocks:
            clock.pause()
        try:
            yield
        finally:
            for clock in self.clocks:
                clock.resume()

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
    """The one table, read defensively: a hand-edited settings file must not break a check."""
    raw = settings.get(STANDING_SETTING)
    table: dict[str, dict[str, list[str]]] = {}
    for key, value in (raw.items() if isinstance(raw, dict) else ()):
        if isinstance(key, str) and isinstance(value, dict):
            table[key] = {kind: [e for e in value[kind] if isinstance(e, str)]
                          for kind in ("allow", "deny") if isinstance(value.get(kind), list)}
    return table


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
        store.update("settings", change)


def pre_approval(calls: Any) -> dict[str, tuple[str, ...]]:
    """What a pre_approve declaration (or approvals.pre_approve) asks to be always allowed, checked:
    {"mcp.mcp_call": ["gmail/get_thread", ...]}, each entry what the method's policy offers "always"
    for. Never "*": a whole method is not asked for ahead of time. ValueError says what is wrong."""
    if not isinstance(calls, dict):
        raise ValueError("it must be a dict of {'capability.method': ['entry', ...]}")
    out = {}
    for method, entries in calls.items():
        if not isinstance(method, str) or method.count(".") != 1 or not all(method.split(".")):
            raise ValueError(f"{method!r} is not a method like 'mcp.mcp_call'")
        if not isinstance(entries, list) or not entries or not all(isinstance(e, str) and e.strip() for e in entries):
            raise ValueError(f"'{method}' must list what to allow, like ['gmail/get_thread']")
        entries = [e.strip() for e in entries]
        if WHOLE in entries:
            raise ValueError(f"'{method}' lists '*', the whole method; name what it needs instead")
        if any(len(e) > 200 or not e.isprintable() for e in entries):     # shown to the person as it is: one plain line
            raise ValueError(f"'{method}' lists an entry that is not one short line")
        out[method] = tuple(dict.fromkeys(entries))
    return out


def unapproved(calls: dict[str, tuple[str, ...]]) -> dict[str, tuple[str, ...]]:
    """Of a pre_approval, what the person has answered neither "always allow" nor "always deny" to, by
    exact entry: a broader answer ("git" for "git push") is asked for once more. A denied one stays denied."""
    out = {}
    for key, entries in calls.items():
        held = standing(key)
        answered = held["allow"] + held["deny"]
        if WHOLE not in answered and (rest := tuple(e for e in entries if e not in answered)):
            out[key] = rest
    return out


def forget(key: str, entry: str) -> bool:
    """Take one standing answer back (approvals.forget, on the person's own say-so): True if it was there."""
    with _lists_lock:
        found = []

        def change(settings: dict) -> None:
            table = _standing_table(settings)
            for kind in ("allow", "deny"):
                if entry in table.get(key, {}).get(kind, []):
                    table[key][kind] = [e for e in table[key][kind] if e != entry]
                    found.append(kind)
            settings[STANDING_SETTING] = table
        store.update("settings", change)
    return bool(found)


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
    mode: str = "ask"              # the approval mode the person chose
    label: str = ""                # what the call does, in plain words ("run a command"); "" -> the call's name
    reason: str = ""               # why the approval mode asks the person, in its words; "" when it gave none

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
          title, detail   the kernel's words: what would happen, and why it asks
          args        the call's arguments by name (long values shortened)
          who         the caller's key, "<tree>:<name>"
          caller      {name, tree, trusted, description, provides, requires}:
                      the plugin asking, as the registry knows it
          chain       {root, links, attended, text}: who started the work ("user",
                      "kernel", "plugin", or words: "the computer Windows"), the plugins it passed
                      through, whether the person may be asked (not in the kernel's own or unattended work)
          context     the tags on the chain ({"conversation": "c12"}), set by the
                      plugins along it with sdk.scope(...); {} when none
          options     the answers on offer, [{answer, label}]
          grant       what an "always" answer would be about: {key, entries} — the
                      method ("proc.run") and its grants, or ["*"] for the whole
                      method; None when no "always" is offered
          person      True if only a person may answer (never an approval mode)
          mode        the approval mode the person chose
          reason      why that mode asks the person ("" when it gave no reason, or did not judge)
        """
        from kernel.observers import cut, known          # late: observers imports this module
        args = cut(self.args, known())                   # first, whole: a request's secrets (a key in a header) and handles hidden
        args = {k: v if isinstance(v, str) or len(repr(v)) <= 1000 else _short(v, 1000) for k, v in args.items()}
        return {"text": self.text, "label": self.label or self.call,
                "call": self.call, "capability": self.call.partition(".")[0] if " " not in self.call else "",
                "title": self.title, "detail": self.detail,
                "args": args,
                "who": self.who, "caller": dict(self.caller),
                "chain": {"root": self.chain.root, "links": list(self.chain.links),
                          "attended": self.chain.attended, "text": str(self.chain)},
                "context": dict(self.chain.tags),
                "options": [{"answer": a, "label": l} for a, l in self.options],
                "grant": {"key": self.grant[0], "entries": list(self.grant[1])} if self.grant else None,
                "person": self.person, "mode": self.mode, "reason": self.reason}


def _short(value: Any, limit: int = 100) -> str:
    text = repr(value)
    return text if len(text) <= limit else f"{text[:limit]}… ({len(text)} characters)"


# The approver is the person's side: it shows a Question and returns one of its
# options' answers ("once", "always", "no", "never"), or None if nobody
# answered. The dispatcher's puts the question to the dialog answerers
# (kernel/dialogs.py). The judge is a plugin's approval mode: it answers True
# (allow), False (refuse) or None (ask the person), or None if no plugin offers
# the mode just now, with the mode's reason ("" for none).
Approver = Callable[[Question], "str | None"]
Judge = Callable[[str, Question], "tuple[bool | None, str]"]


class Policy:
    def __init__(self, approver: Approver | None = None, can_ask: Callable[[Chain], bool] | None = None,
                 judge: Judge | None = None, offered: Callable[[str], str] | None = None) -> None:
        self.approver = approver
        self.can_ask = can_ask                        # is anyone there to answer a question from this chain?
        self.judge = judge                            # runs a plugin's approval mode
        self.offered = offered                        # the plugin offering this mode just now, or ""

    @property
    def mode(self) -> str:
        """The approval mode the person chose, kept in the kernel's settings so it
        outlasts a restart (chosen() is the one in force)."""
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

    def check(self, chain: Chain, who: str, call: str, verdict: Verdict, args: dict | None = None,
              caller: dict | None = None, key: str | None = None, label: str = "", answering=None) -> str | None:
        """Return if the call may go ahead, saying how ("standing", "mode", "person"; None: it was
        free); raise Denied if not. 'label' is what
        the call does in plain words, shown to the person instead of its name. 'caller' is what
        the kernel knows about the plugin asking (Question.data); 'key' is where
        this call's standing answers live (default: the method itself,
        "proc.run"; "code" for running code).

        In order: free and never; the person's standing "always deny"; the
        person's standing "always allow" (it outranks every mode and every
        plugin); then the person's mode answers — yes, no, or ask the person,
        which unattended work (Chain.unattended) is refused instead. 'answering': the call waits for an
        answer of the person's (dialog.answer); asking them for it is the approval, one question, not two."""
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
        if allowed:
            return "standing"                        # the person's own "always" outranks every mode, and any plugin
        mode = self.chosen()
        # Lockdown still lets through a question only the person may answer, so they can always switch it off.
        if mode == "lockdown" and not verdict.person:
            raise Denied(f"'{who}' needs approval for {call} ({_what(verdict)}), and the approval mode is "
                         f"lockdown: refused without asking", "lockdown")
        question = self._question(who, call, verdict, args, caller, chain, mode, key, covers, label)
        if not verdict.person and answering is None:     # the person is asked for an answer anyway: theirs approves
            allowed, reason = self._mode_allows(question, who, call)
            if allowed:
                return "mode"
            question = replace(question, reason=reason)
        if answering is not None and not verdict.person:     # raises if they closed it; the person's own is asked as itself
            answering(question)
            return "person"
        answer = self._ask_person(chain, question, who, call, verdict)
        self._record(answer, question, who, call)
        return "person"

    @staticmethod
    def _question(who, call, verdict: Ask, args, caller, chain, mode, key, covers, label="") -> "Question":
        """The question as the person (or a mode) sees it, with its four answers:
        Allow once; Always allow (the grants the policy offered, else the whole
        method); Deny once; Always deny (the same). A question only the person
        may answer, or one nothing can stand for, offers no "always"; the person's own says plain Allow and Deny."""
        grant = (key, tuple(covers)) if covers and not verdict.person else None
        options = [("once", "Allow" if verdict.person else "Allow once")]     # the person's own: no "once" about it
        shown = _shown_grant(label, *grant) if grant else ""
        shown = shown if shown.startswith(":") else f" {shown}"
        if grant:
            options.append(("always", f"Always allow{shown}"))
        options.append(("no", "Deny" if verdict.person else "Deny once"))
        if grant:
            options.append(("never", f"Always deny{shown}"))
        return Question(who, call, verdict.title, verdict.detail, dict(args or {}), chain, tuple(options),
                        verdict.person, grant, dict(caller or {}), mode, label)

    def _mode_allows(self, question: "Question", who: str, call: str) -> tuple[bool, str]:
        """The person's mode answers: yolo allows, a plugin's mode judges (its no
        refuses, with its reason in the error, for the agent to read), ask leaves it to
        the person (False). Returns (allowed, the mode's reason)."""
        mode = question.mode
        answer, reason = (True if mode == "yolo" else None), ""
        if mode not in BUILTIN_MODES and self.judge:
            answer, reason = self.judge(mode, question)
        if answer is False:
            raise Denied(f"approval mode '{mode}' did not allow '{who}' to {call}" + (f": {reason}" if reason else ""),
                         "refused")
        return answer is True, reason

    def _ask_person(self, chain: Chain, question: "Question", who: str, call: str, verdict: Ask) -> str:
        if not chain.attended or self.approver is None or (self.can_ask and not self.can_ask(chain)):
            raise Denied(f"'{who}' needs your approval for {call} ({_what(verdict)}), and nobody was there "
                         f"to give it{' (the work runs unattended)' if chain.unattended else ''}"
                         + (f". Approval mode '{question.mode}' asked because {question.reason}" if question.reason else ""),
                         "unattended")
        with chain.paused():
            answer = self.approver(question)
        if answer is None:
            raise Denied(f"'{who}' needs your approval for {call} ({_what(verdict)}), "
                         f"and it was not given (the question was closed, or nobody answered)", "unattended")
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
            raise Denied(f"you did not allow '{who}' to {call}", "refused")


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

def code(name: str, tree: str, report, who: str = "") -> Verdict:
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
               f"{who or repr(name)} uses {what}; what that does is not checked",      # 'who': how to say it, if not by name
               tuple(unseen) if unseen and not report.opaque else None, always=False)
