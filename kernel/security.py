"""The security policy: may this call happen now? (docs/POLICY.md)

Every SDK call a plugin or script makes comes here before it runs, and so does
running its code at all. The answer is free, ask (the approval mode decides
how; with nobody to decide, refused) or never, worked out fresh for every call
from the chain, the arguments, what the validator saw and the person's standing
answers; a yes covers that one call. A syscall's rule is beside it
(kernel/syscalls). The standing answers are written only by the person's
"always". Only the kernel's own work may not ask: it is refused.
"""
from __future__ import annotations

import threading
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Callable, Iterable, Mapping

from kernel import store
from kernel.plugin import BUILTIN_MODES
from kernel.sdk import UNATTENDED, Denied, Failed, merge_tags

if TYPE_CHECKING:
    from kernel.dispatch import Dispatcher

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
    approval mode (switching modes is one), and with an "always" only if a
    grant names it (restarting is one: grant=(WHOLE,))."""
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


def from_data(answer: Any) -> Verdict:
    """The verdict in the plain data a plugin's policy returns: None (free), or what sdk.ask() and sdk.never()
    build. Anything else is Failed, saying what a policy may answer."""
    if answer is None:
        return FREE
    said = answer if isinstance(answer, dict) else {}
    title, detail, grant, always = said.get("title"), said.get("detail", ""), said.get("grant") or [], said.get("always", True)
    if said.get("verdict") == "never" and _words(said.get("reason")):
        return Never(said["reason"])
    if said.get("verdict") == "ask" and _words(title) and isinstance(detail, str) and isinstance(always, bool) \
            and isinstance(grant, list) and all(map(_words, grant)):
        return Ask(title, detail, tuple(grant) or None, always)
    raise Failed(f"it answered {answer!r}; a policy answers None (free), sdk.ask(title, detail) or sdk.never(reason)", "invalid")


def _words(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def strictness(verdict: Verdict) -> int:
    """Free 0, an approval 1, the person's alone 2, an "always deny" 3, never 4."""
    return 0 if verdict is FREE else 4 if isinstance(verdict, Never) else 3 if isinstance(verdict, Refused) else 1 + verdict.person


def strictest(a: Verdict, b: Verdict) -> Verdict:
    """The stricter of two verdicts on one call; when both ask, one question that names both."""
    if not (isinstance(a, Ask) and isinstance(b, Ask)):
        return max(a, b, key=strictness)
    grant = tuple(dict.fromkeys(a.grant + b.grant)) if a.grant and b.grant else None
    return Ask(a.title, f"{a.detail}, and {b.detail}", grant, always=False)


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

    @property
    def elsewhere(self) -> bool:
        """Another computer's work: its questions are asked there, so they are not in line with the ones here."""
        return self.root not in ("user", "plugin", "kernel")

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


@dataclass(frozen=True)
class Caller:
    """Who is making a built-in call, as the built-in and its rule receive it. Built by dispatch from the chain."""
    name: str                  # the plugin's name, 'script:<stem>', or 'kernel'
    key: str                   # '<tree>:<name>': who it is to the policy
    tree: str                  # 'bundled' | 'installed' | 'workspace' | 'kernel' | ...
    chain: Chain
    dispatcher: "Dispatcher"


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


def settled(who: str, call: str, key: str, covers: tuple[str, ...]) -> bool:
    """Whether the person's standing answers, as they are now, allow this request ('covers': what an "always" about
    it would name); Denied if they refuse it. A deny of the whole method refuses every request to it, even one the
    policy says nothing can stand for; an allow only ever covers what the policy offered to be covered."""
    held = standing(key)
    if WHOLE in held["deny"] or any(c in held["deny"] for c in covers):
        denied = (WHOLE,) if WHOLE in held["deny"] else covers
        raise Denied(f"'{who}' may not {call}: you chose to always deny {_named_grant(key, denied)}", "refused")
    return bool(covers) and (WHOLE in held["allow"] or all(c in held["allow"] for c in covers))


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

    @property
    def why(self) -> str:
        """The kernel's words: what would happen, and why it asks."""
        return f"{self.title}: {self.detail}" if self.detail else self.title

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
    def __init__(self, approver: Approver | None = None, can_ask: Callable[[], bool] | None = None,
                 judge: Judge | None = None, offered: Callable[[str], str] | None = None) -> None:
        self.approver = approver
        self.can_ask = can_ask                        # is anyone there to put a question to the person?
        self.judge = judge                            # runs a plugin's approval mode
        self.offered = offered                        # the plugin offering this mode just now, or ""
        self._line = threading.Lock()                 # one approval at a time, until its "always" is kept: the next may be settled by it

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
            return None
        if isinstance(verdict, Never):
            raise Denied(f"{call} is not allowed: {verdict.reason}", "never")
        if isinstance(verdict, Refused):
            raise Denied(f"'{who}' may not {call}: {verdict.reason}", "refused")
        key = key or (call if " " not in call else "code")
        covers = verdict.grant or ((WHOLE,) if verdict.always and not verdict.person else ())   # what an "always" answer is about
        if (covers or not verdict.person) and settled(who, call, key, covers):
            return "standing"                            # the person's own "always" outranks every mode, and any plugin
        grant = (key, covers) if covers else None
        question = Question(who, call, verdict.title, verdict.detail, dict(args or {}), chain, _options(verdict.person, grant, label),
                            verdict.person, grant, dict(caller or {}), self.chosen(), label)
        # Lockdown still lets through a question only the person may answer, so they can always switch it off.
        if question.mode == "lockdown" and not verdict.person:
            raise Denied(f"'{who}' needs approval for {call} ({question.why}), and the approval mode is "
                         f"lockdown: refused without asking", "lockdown")
        if not verdict.person:
            if answering is not None:                    # they are asked for an answer anyway: theirs approves
                answering(question)                      # (it raises if they closed it)
                return "person"
            allowed, reason = self._mode_allows(question)
            if allowed:
                return "mode"
            question = replace(question, reason=reason)
        return self._ask_person(question)

    def _mode_allows(self, question: "Question") -> tuple[bool, str]:
        """The person's mode answers: yolo allows, a plugin's mode judges (its no
        refuses, with its reason in the error, for the agent to read), ask leaves it to
        the person (False). Returns (allowed, the mode's reason)."""
        mode = question.mode
        answer, reason = (True if mode == "yolo" else None), ""
        if mode not in BUILTIN_MODES and self.judge:
            answer, reason = self.judge(mode, question)
        if answer is False:
            raise Denied(f"approval mode '{mode}' did not allow '{question.who}' to {question.call}"
                         + (f": {reason}" if reason else ""), "refused")
        return answer is True, reason

    def someone_there(self, chain: Chain, needs: str) -> None:
        """Refuse, unless this work may ask the person and somebody can put it to them. 'needs' says who
        needs what of them: "'notes' needs your approval for fs.write"."""
        if not chain.attended or self.approver is None or (self.can_ask and not self.can_ask()):
            raise Denied(f"{needs}, and nobody was there to give it" + (" (the work runs unattended)" if chain.unattended else ""),
                         "unattended")

    def _ask_person(self, question: "Question") -> str:
        """Put it to the person when its turn comes, and act on their answer. Returns how it was allowed: "person", or
        "standing" when an "always" they gave meanwhile, to the same question before it in line, covers it."""
        needs = f"'{question.who}' needs your approval for {question.call} ({question.why})" + \
            (f", which approval mode '{question.mode}' asks about because {question.reason}" if question.reason else "")
        self.someone_there(question.chain, needs)
        with question.chain.paused(), nullcontext() if question.chain.elsewhere else self._line:
            if question.grant and settled(question.who, question.call, *question.grant):
                return "standing"
            answer = self.approver(question)
            if answer is None:
                raise Denied(f"{needs}, and it was not given (the question was closed, or nobody answered)", "unattended")
            self._record(answer, question)
        return "person"

    @staticmethod
    def _record(answer: str, question: "Question") -> None:
        """Act on the person's answer: remember an "always", refuse a no."""
        if answer == "always" and question.grant:
            remember(*question.grant, kind="allow")
        elif answer == "never" and question.grant:
            remember(*question.grant, kind="deny")
            raise Denied(f"you chose to always deny {_named_grant(*question.grant)}, so '{question.who}' may not {question.call}",
                         "refused")
        elif answer not in ("once", "always"):
            raise Denied(f"you did not allow '{question.who}' to {question.call}", "refused")


def _options(person: bool, grant: tuple | None, label: str) -> tuple[tuple[str, str], ...]:
    """The answers a question offers: Allow once; Always allow (the grants the policy offered, else the
    whole method); Deny once; Always deny (the same). One that nothing can stand for offers no
    "always"; then the person's own says plain Allow and Deny."""
    if person and grant is None:
        return ("once", "Allow"), ("no", "Deny")
    if grant is None:
        return ("once", "Allow once"), ("no", "Deny once")
    shown = _shown_grant(label, *grant)
    return ("once", "Allow once"), ("always", f"Always allow{shown}"), ("no", "Deny once"), ("never", f"Always deny{shown}")


def _named_grant(key: str, entries: tuple[str, ...]) -> str:
    """How an "always" answer names what it covers: "proc.run: git push, make",
    "calculator.add" (the whole method), or just the libraries for code."""
    if key == "code":
        return ", ".join(entries)
    return key if entries == (WHOLE,) else f"{key}: {', '.join(entries)}"


def _shown_grant(label: str, key: str, entries: tuple[str, ...]) -> str:
    """An "always" button's words after "Always allow" / "Always deny", for the
    person: the method's label instead of its name — ": run a command — git
    push", ": add two numbers" (the whole method)."""
    if key == "code" or not label:
        return f" {_named_grant(key, entries)}"
    return f": {label}" if entries == (WHOLE,) else f": {label} — {', '.join(entries)}"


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
