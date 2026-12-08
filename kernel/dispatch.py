"""Dispatch: the one path every SDK call takes.

From a process box's pipe or straight from an inline box, a call arrives as
(chain, "capability.method", args, kwargs) and goes: find who provides it (a
syscall, or the one box providing that capability); ask the security policy
(kernel/security.py) — a syscall is judged by its @policy on its real arguments,
a plugin's method by whether its code may run; run it, handing a syscall a
Caller, or calling into the provider's box with the chain one name longer.

Errors come back as sdk.Failed / sdk.Denied with a code, unchanged however
many boxes they pass through.
"""
from __future__ import annotations

import contextlib
import difflib
import inspect
import logging
import threading
import time
from typing import Any, TYPE_CHECKING

from kernel import kinds, observers, syscalls, values
from kernel.handles import Handles
from kernel import security
from kernel.dialogs import Answerer, Dialog, Dialogs
from kernel.security import MAX_DEPTH, Chain, Policy, Question, Verdict
from kernel.manifest import ManifestError, Method
from kernel.observers import Observers, hide
from kernel.plugin import LABEL_MARK
from kernel.syscalls import config
from kernel.syscalls.dialog import ANSWER, MAX_BODY
from kernel.sdk import Denied, Failed

if TYPE_CHECKING:
    from kernel.boxes import Box

logger = logging.getLogger("kernel.dispatch")

CALL_TIMEOUT = 300.0       # seconds a plugin-to-plugin call may run (its own running time)
POLICY_TIMEOUT = 10.0      # seconds a plugin's @policy may take over one request
# What a plugin's policy may call: the built-ins that only read. Nothing else
# answers on a read-only chain — no writes (even in the workspace), commands,
# requests, dialogs, or calls into other plugins.
READ_ONLY = frozenset({"fs.read", "fs.read_bytes", "fs.list", "fs.search", "fs.stat", "fs.exists", "config.read",
                       "paths.get", "info.list", "info.describe", "plugins.list", "plugins.describe",
                       "approvals.mode", "log.debug", "log.info", "log.warning", "log.error"})
JUDGE_TIMEOUT = 30.0       # seconds a plugin's approval mode may take over one question


class Dispatcher:
    def __init__(self, answerer: Answerer | None = None, syscall_objects=None) -> None:
        """'answerer' is the front end's: it answers dialogs put to the person
        (kernel/dialogs.py), approvals among them."""
        self.handles = Handles()
        self.syscall_objects = syscall_objects if syscall_objects is not None else syscalls.standard()
        self.syscalls = syscalls.methods(self.syscall_objects)
        self.dialogs = Dialogs(self)
        if answerer is not None:
            self.dialogs.add(answerer)
        self.policy = Policy(self._approve, self.dialogs.can_answer, self._judge,
                             lambda mode: getattr(self.mode_owner(mode), "name", ""))
        self.reserved = set(syscalls.names(self.syscall_objects))
        self.on_stop = None                        # set by whoever runs the app: on_stop(restart: bool)
        self.lifecycle = None                      # set by kernel.lifecycle.Lifecycle, when plugins are managed
        self.boxes: dict[str, "Box"] = {}          # every running box, by name
        self.providers: dict[str, "Box"] = {}      # capability -> the box providing it
        self.offering: set["Box"] = set()          # boxes whose capabilities and approval modes are on offer
        self.observers = Observers()               # who hears about calls after the fact (@observe)
        self._lock = threading.Lock()

    # --- who is here ----------------------------------------------------------
    def enlist(self, box: "Box") -> None:
        """Know about a running box, without offering its capabilities yet."""
        with self._lock:
            other = self.boxes.get(box.name)
            if other is not None and other is not box and not other.dead:
                raise Failed(f"a box named '{box.name}' is already running", "conflict")
            self.boxes[box.name] = box

    def provide(self, box: "Box") -> None:
        """Make a box's capabilities callable. One provider per capability, one
        plugin per approval mode name, one definer per kind; and its members must
        fit their kinds as defined on disk right now (a member may load before
        its definer: kernel/kinds.py)."""
        with self._lock:
            for mode in self.modes_of(box):
                other = self.mode_owner(mode)
                if other is not None and other is not box:
                    raise Failed(f"approval mode '{mode}' is already offered by '{other.name}'", "conflict")
            manifest = getattr(box, "manifest", None)
            if manifest is not None:
                known = kinds.definitions_of(self)
                for kind in manifest.kinds:
                    # A running definer keeps its kind, whatever appears on disk later; among
                    # plugins not running, the first by name has it.
                    holder = next((b for b in self.offering if b is not box and not b.dead
                                   and kind in getattr(getattr(b, "manifest", None), "kinds", {})), None)
                    definer = holder.name if holder else known.get(kind, {}).get("definer", box.name)
                    if definer != box.name:
                        raise Failed(f"the kind '{kind}' is already defined by '{definer}'", "conflict")
                try:
                    kinds.check(manifest, known)
                except ManifestError as e:
                    raise Failed(str(e), "invalid") from None
                for n in (n for o in manifest.observers for n in o.names if "." in n and "*" not in n):
                    if n.partition(".")[0] in self.reserved and n not in self.syscalls:   # a misspelt built-in call
                        close = difflib.get_close_matches(n, self.syscalls, 1)
                        raise Failed(f"@observe(\"{n}\"): there is no built-in call {n}"
                                     + (f"; did you mean {close[0]}?" if close else ""), "invalid")
            for cap in box.provides:
                if cap in self.reserved:
                    raise Failed(f"'{cap}' is provided by the kernel", "conflict")
                other = self.providers.get(cap)
                if other is not None and other is not box and not other.dead:
                    raise Failed(f"'{cap}' is already provided by '{other.name}'", "conflict")
            for cap in box.provides:
                self.providers[cap] = box
            self.boxes[box.name] = box
            self.offering.add(box)
        self.observers.add(box)

    def withdraw(self, box: "Box") -> None:
        """Hide a box's capabilities (first step of stopping it, or it died); what
        a syscall keeps for it alone (its timers) goes too."""
        with self._lock:
            for cap in [c for c, b in self.providers.items() if b is box]:
                del self.providers[cap]
            self.offering.discard(box)
        self.observers.remove(box)
        for obj in self.syscall_objects:
            if dropper := getattr(obj, "_drop", None):
                dropper(box)

    def _approve(self, question: Question) -> "str | None":
        """Put an approval to the person as a dialog: the answer is one of the
        question's options, or None if they closed it or nobody could answer."""
        body = f"{question.text}\n(started by {_who_started(question.chain)})"
        dialog = Dialog(question.title, body, {"type": "string", "oneOf": [{"const": a, "title": l} for a, l in question.options]},
                        kind="approval", detail=question.data(), question=question)
        return self.dialogs.ask(dialog, question.chain)

    def _judge(self, mode: str, question: Question) -> "bool | None":
        """Let the plugin offering this approval mode answer the question: True,
        False, or None to ask the person (also None if the mode is not on offer
        or the plugin fails)."""
        member = self.mode_member(mode)
        if member is None or member[0].name in question.chain.links:      # a mode never judges its own work
            return None
        box, method = member
        try:
            with question.chain.paused():                       # the judge's time is not the asker's
                answer = box.call(method.full_name, [question.data()], chain=Chain("kernel"), timeout=JUDGE_TIMEOUT)
        except Failed as e:
            logger.warning("approval mode '%s' failed on %s: %s", mode, question.call, e)
            return None
        if not isinstance(answer, bool) and answer is not None:
            logger.warning("approval mode '%s' answered %r; asking the person", mode, answer)
        return answer if isinstance(answer, bool) else None

    # --- approval modes offered by plugins (see kernel/syscalls/approvals.py) --------
    # A mode is a method of the kind "approval_mode"; the mode's name is the method's.
    @staticmethod
    def modes_of(box: "Box") -> list[str]:
        manifest = getattr(box, "manifest", None)
        return [m.name for m in manifest.methods if m.kind == "approval_mode"] if manifest else []

    def mode_member(self, mode: str) -> "tuple | None":
        """(box, Method) of the running plugin offering this approval mode, if any."""
        return next(((b, m) for b, m in kinds.members(self, "approval_mode") if m.name == mode), None)

    def mode_owner(self, mode: str) -> "Box | None":
        member = self.mode_member(mode)
        return member[0] if member else None

    def died(self, box: "Box") -> None:
        """A box ended by itself; whoever manages plugins should know."""
        if self.lifecycle is not None:
            self.lifecycle.box_died(box)

    def forget(self, box: "Box") -> None:
        self.withdraw(box)
        with self._lock:
            if self.boxes.get(box.name) is box:
                del self.boxes[box.name]
        self.handles.drop(box)

    # --- the path -------------------------------------------------------------
    def dispatch(self, chain: Chain, method: str, args: list, kwargs: dict, via: str = "") -> Any:
        """'via': the kind this call was made through (sdk.kinds.call(via, method, args)), or "".
        A plugin's 'args' and 'kwargs' are plain (read off a pipe, or copied by its box): a box gets them uncopied.
        A plugin's call that someone observes is told to them when it ends, refused calls too.
        An error's message has every secret hidden: it may quote a header or what a server echoed."""
        try:
            return self._watched(chain, method, args, kwargs, via)
        except Failed as e:
            with contextlib.suppress(Failed):          # a damaged settings file: the message as it was
                e.args = (hide(str(e)),)
            raise

    def _watched(self, chain: Chain, method: str, args: list, kwargs: dict, via: str) -> Any:
        if not chain.links or method in Handles.METHODS or not self.observers.wants(method):
            return self._dispatch(chain, method, args, kwargs, via, {})
        seen, started = {}, time.monotonic()
        try:
            value = self._dispatch(chain, method, args, kwargs, via, seen)
        except Exception as e:
            self._observed(chain, method, kwargs, seen, started, error=e)
            raise
        self._observed(chain, method, kwargs, seen, started, value=value)
        return value

    def _observed(self, chain: Chain, method: str, kwargs: dict, seen: dict, started: float, value: Any = None,
                  error: Exception | None = None) -> None:
        """Tell the observers of 'method' how the call went. 'seen': what _dispatch found on the way.
        The call has ended: nothing here may change how it went for its caller."""
        args = seen.get("args", kwargs)                # the secrets in it are hidden by Observers.tell
        approval = None if isinstance(error, Denied) else seen.get("approval") or "free"    # refused: not approved
        error = error and {"code": getattr(error, "code", "error"), "message": str(error)}
        try:
            self.observers.tell(method, {"args": args, **self._who(chain), "ok": error is None, "error": error,
                                         "result": value, "approval": approval,
                                         "ms": round((time.monotonic() - started) * 1000)}, chain)
        except Exception as e:  # noqa: BLE001 — a damaged settings file, a result whose str() raises
            logger.warning("the observers of %s could not be told: %s", method, e)

    def _dispatch(self, chain: Chain, method: str, args: list, kwargs: dict, via: str, seen: dict) -> Any:
        if len(chain.links) > MAX_DEPTH:
            raise Failed(f"calls nested more than {MAX_DEPTH} plugins deep: {chain}", "too_deep")
        if chain.read_only and method not in READ_ONLY:   # a plugin's policy may only read
            raise Denied(f"a policy may only read, and {method} would do more; it can use: "
                         f"{', '.join(sorted(READ_ONLY))}", "read_only")
        if method in Handles.METHODS:                  # stream.next / stream.close
            return self.handles.call(chain, method, args, kwargs)
        answer = _answer_in(args, kwargs) if chain.links else None     # sdk.dialog.answer: the person fills it in
        if answer and answer["ask"].get("schema") is None:            # it gave none: the setting's own, or secret text
            answer["ask"]["schema"] = self._setting_of(chain, args, kwargs) if method == "config.write" else \
                {"type": "string", "writeOnly": True}
        if method in self.syscalls:
            fn, policy_fn = self.syscalls[method]
            caller = self.caller(chain)
            named = seen["args"] = _shown(_named(fn, caller, args, kwargs, method))
            if chain.links:                            # the kernel itself is not judged
                if answer and method.startswith("scripts."):
                    raise Failed("an answer can't go into a script, which hands back what it likes: put "
                                 "sdk.dialog.answer(...) in the call that needs the answer", "invalid_argument")
                if answer:
                    answer["to"], answer["where"] = _destination(caller, method, fn, named)
                verdict = policy_fn(caller, self._request(chain, method, named)) if policy_fn else security.FREE
                seen["approval"] = self._check(chain, method, verdict, named, label=getattr(fn, LABEL_MARK, ""),
                                               answer=answer)
            if answer:                                 # judged again on what was typed: never more than was asked
                args, kwargs = self._answered(chain, method, answer, args, kwargs)
                real = policy_fn(caller, self._request(chain, method, _named(fn, caller, args, kwargs, method))) \
                    if policy_fn else security.FREE
                if _strictness(real) > _strictness(verdict):
                    raise Denied(f"{method}, with what you typed in it, needs more than you were asked, so it was "
                                 f"not made", "refused")
            try:
                value = fn(caller, *args, **kwargs)
                return self.handles.keep(value, chain.caller) if inspect.isgenerator(value) else _hidden(value, answer)
            except Failed:
                raise
            except Exception as e:
                logger.exception("syscall %s failed", method)
                raise Failed(f"{method} failed: {type(e).__name__}: {e}", "error") from e
        box = self.providers.get(method.partition(".")[0])
        if box is None or box.dead or method not in box.methods:
            raise Failed(f"'{method}' is not available to '{chain.caller}'{self._why_not(method)}", "unavailable")
        member = _method_of(box, method)
        if member.kind:                                # a member of a closed kind answers to its definer alone
            known = kinds.definitions_of(self)
            why = kinds.closed_to(chain.caller, member.kind, known)
            if why:
                raise Denied(f"'{method}' is a member of {kinds.closed_phrase(member.kind, known)}; {why}", "closed")
        if len(chain.links) >= MAX_DEPTH:              # this call would make the chain one plugin longer
            raise Failed(f"calls nested more than {MAX_DEPTH} plugins deep: {chain} → {box.name}", "too_deep")
        if chain.links:
            named = seen["args"] = _shown(_by_name(box, method, args, kwargs))
            if answer:
                answer["to"], answer["where"] = box.name, (f"the plugin '{box.name}' ({ORIGINS.get(box.tree, 'from ' + box.tree)}), to "
                                   f"{member.label or method}{_others(named)}")
            seen["approval"] = self._check(chain, method, security.code(box.name, box.tree, box.report), named,
                                           call=f"run {method}", label=f"use the plugin '{box.name}'", via=via,
                                           answer=answer)
            if _policy_of(box, method):               # the plugin's own rule for this method
                seen["approval"] = self._check(chain, method, self._judge_policy(box, method, named, chain), named,
                                               label=member.label, via=via, answer=answer) or seen["approval"]
        if answer:
            args, kwargs = self._answered(chain, method, answer, args, kwargs)
        return _hidden(box.call(method, args, kwargs, chain, timeout=box.timeout or CALL_TIMEOUT,
                                plain=bool(chain.links)), answer)

    def _request(self, chain: Chain, method: str, named: dict) -> dict:
        """What a built-in's policy is asked about — the same shape a plugin's
        policy receives: the arguments by name, who asks, and the person's
        standing answers for the method ({"allow": [...], "deny": [...]})."""
        return {"args": named, "standing": security.standing(method), **self._who(chain)}

    def _who(self, chain: Chain) -> dict:
        asker = self.boxes.get(chain.caller)
        return {"caller": {**(facts(asker) if asker else {"name": chain.caller}), "chain": str(chain)},
                "context": dict(chain.tags)}

    def _judge_policy(self, box: "Box", method: str, named: dict, chain: Chain) -> Verdict:
        """Run the provider's @policy for this method in its own box, read-only, as a verdict. One that
        fails, overruns or answers nonsense leaves the question to the person: never a silent yes or no."""
        request = self._request(chain, method, dict(named))     # a copy: a policy can't change the call it judges
        try:
            with chain.paused():                      # the policy's time is not the asker's
                answer = box.call(f"policy:{method}", [request], chain=Chain("kernel", read_only=True),
                                  timeout=POLICY_TIMEOUT)
        except (Failed, Denied) as e:
            logger.warning("%s: its policy for %s failed: %s", box.name, method, e)
            stopped = box.dead or self.providers.get(method.partition(".")[0]) is not box
            if stopped:                               # a process box that overran was stopped: nothing to allow now
                raise Failed(f"'{box.name}' could not judge this request and was stopped: {e}", "unavailable") from None
            return security.Ask(f"'{box.name}' could not judge this request", f"{method}: its policy failed ({e})")
        verdict = security.from_data(answer)
        if verdict is security.INVALID:
            logger.warning("%s: its policy for %s answered %r", box.name, method, answer)
            return security.Ask(f"'{box.name}' could not judge this request",
                              f"{method}: its policy answered {answer!r}, which is not an answer")
        return verdict

    def _why_not(self, method: str) -> str:
        """If a known plugin would provide the method but isn't running, say so."""
        if self.lifecycle is None:
            return ""
        capability = method.partition(".")[0]
        for entry in self.lifecycle.list():
            if capability in entry["provides"] and entry["state"] != "active":
                return f": plugin '{entry['name']}' is {entry['state']}" + (f" ({entry['error']})" if entry["error"] else "")
        return ""

    def close(self) -> None:
        """End every open dialog (its asker gets no answer), stop every box, then let
        each syscall release what it holds (running processes, timers)."""
        self.dialogs.close()
        for box in list(self.boxes.values()):
            try:
                box.stop()
            except Exception:
                logger.exception("stopping %s", box.name)
        for obj in self.syscall_objects:
            if closer := getattr(obj, "_close", None):
                closer()

    def caller(self, chain: Chain) -> syscalls.Caller:
        box = self.boxes.get(chain.caller) if chain.links else None
        if box is None:
            return syscalls.Caller(chain.caller, chain.caller, "kernel" if not chain.links else "unknown", chain, self)
        return syscalls.Caller(box.name, box.key, box.tree, chain, self)

    def _check(self, chain: Chain, method: str, verdict: Verdict, named: dict, call: str | None = None,
               key: str | None = None, label: str = "", via: str = "", answer: dict | None = None) -> str | None:
        """A call that isn't free must be written out in the caller's code (its
        grants: what the user is shown of it) — by name, or as the kind it was
        made through ("kind:tool"); then the policy decides."""
        if verdict is None:
            return
        caller = self.boxes.get(chain.caller)
        if caller is None or not (method in caller.grants or (via and f"kind:{via}" in caller.grants)):
            raise Denied(f"'{chain.caller}' calls {method}, which its code does not show; calls must be written "
                         f"out as sdk.<capability>.<method>(...)", "undeclared")
        answering = (lambda question: self._ask_answer(chain, method, answer, question)) \
            if answer and "value" not in answer else None
        return self.policy.check(chain, caller.key, call or method, verdict, named, facts(caller), key, label,
                                 answering=answering)

    def _setting_of(self, chain: Chain, args: list, kwargs: dict) -> dict:
        """The setting a config.write fills, as the question for it: an answer with no schema of its own."""
        key = kwargs["key"] if "key" in kwargs else args[0] if args else None
        if not isinstance(key, str):
            return {"type": "string", "writeOnly": True}
        owner, short = config.resolve(self.caller(chain), key)
        if (spec := config.declared(self, owner).get(short)) is None:      # before anyone types it in
            raise Failed(f"no setting '{owner}.{short}' is declared", "not_found")
        return dict(spec)

    def _answered(self, chain: Chain, method: str, answer: dict, args: list, kwargs: dict) -> tuple[list, dict]:
        """The call's arguments with the person's answer in its marker's place: asked now, if no approval asked it."""
        if "value" not in answer:
            self._ask_answer(chain, method, answer, None)
        args, kwargs = list(args), dict(kwargs)
        if isinstance(answer["at"], int):
            args[answer["at"]] = answer["value"]
        else:
            kwargs[answer["at"]] = answer["value"]
        return args, kwargs

    def _ask_answer(self, chain: Chain, method: str, answer: dict, question: Question | None) -> None:
        """Put a dialog.answer's question to the person, saying where the answer goes, and keep the answer in
        'answer'. 'question': the approval the call needs, which answering gives (one question, not two)."""
        ask = answer["ask"]
        title = str(ask.get("title") or "A question")[:200]
        if not chain.attended or not self.dialogs.can_answer(chain):
            raise Denied(f"'{chain.caller}' needs your answer to \"{title}\" for {method}, and nobody was there to "
                         f"give it{' (the work runs unattended)' if chain.unattended else ''}", "unattended")
        try:                                       # a marker may be written by hand: checked again here
            schema = values.declare(ask.get("schema"))
        except (ValueError, TypeError, AttributeError) as e:
            raise Failed(f"the question {title!r} cannot be asked: {e}", "invalid_argument") from None
        approves = question and f"Answering also allows this, once: {question.title}" + \
            (f" ({question.detail})" if question.detail else "")
        asker = "The assistant" if "agent" in chain.links else \
            "A script" if chain.caller.startswith("script:") else f"The plugin '{chain.caller}'"
        told = f" {asker}, which asks, is not given {'it' if schema.get('writeOnly') else 'the hidden fields'}." \
            if answer["to"] != chain.caller and values.has_secret(schema) else ""
        body = "\n\n".join(filter(None, [str(ask.get("body") or "")[:MAX_BODY],
                                         f"Your answer goes only to {answer['where']}.{told}", approves]))
        value = self.dialogs.ask(Dialog(title, body, schema, detail={"who": chain.caller, "chain": str(chain)}), chain)
        chain.check()
        if value is None:
            raise Denied(f"you did not answer \"{title}\", so {method} was not made", "refused")
        answer["value"] = value = values.expand(schema, value)
        answer["secrets"] = [s for p in values.secret_parts(schema, value) for s in observers.strings(p) if s]
        observers.ANSWERS.update(answer["secrets"])


ORIGINS = {"bundled": "it comes with Second Brain", "installed": "an installed plugin",
           "workspace": "written in the workspace, by the agent or you"}


def _is_answer(value: Any) -> bool:
    return isinstance(value, dict) and len(value) == 1 and isinstance(value.get(ANSWER), dict)


def _answer_in(args: list, kwargs: dict) -> dict | None:
    """The marker of the one answer a call waits for (dialog.answer), and where it sits: {"ask", "at"}, or None."""
    found = [{"ask": v[ANSWER], "at": i} for i, v in enumerate(args) if _is_answer(v)]
    found += [{"ask": v[ANSWER], "at": k} for k, v in kwargs.items() if _is_answer(v)]
    if len(found) > 1:
        raise Failed("a call takes one sdk.dialog.answer(...); make a call for each answer", "invalid_argument")
    if any(_is_answer(x) for v in [*args, *kwargs.values()] for x in (v.values() if isinstance(v, dict) else
                                                                       v if isinstance(v, list) else ())):
        raise Failed("sdk.dialog.answer(...) is an argument of its own, never inside a list or dict: ask for the "
                     "whole value (an object schema), or call a method that takes the one secret", "invalid_argument")
    return found[0] if found else None


def _destination(caller, method: str, fn, named: dict) -> tuple[str, str]:
    """Who a built-in hands an answer to, and how the question says it: a setting is read by its owner alone."""
    if method == "config.write" and isinstance(named.get("key"), str):
        owner, _, short = named["key"].rpartition(".")
        owner = owner or caller.name
        if f"{owner}.{short}" not in values.SECRETS:
            if named.get("value") == "(your secret)":
                raise Denied(f"a secret typed for a call goes only into a setting declared writeOnly, which "
                             f"{owner}.{short} is not: every plugin could read it", "never")
            return owner, f"the setting {owner}.{short}"
        return owner, f"the setting {owner}.{short}, which only " + \
            ("Second Brain reads" if owner == "kernel" else f"the plugin '{owner}' reads")
    return "kernel", f"Second Brain itself, to {getattr(fn, LABEL_MARK, '') or method}{_others(named)}"


def _strictness(verdict: Verdict) -> int:
    """Free 0, an approval 1, the person's alone 2, never 3: an answer may not make a call need more."""
    return 0 if verdict is None else 3 if isinstance(verdict, security.Never) else 2 if verdict.person else 1


def _shown(named: dict) -> dict:
    """A call's arguments as policies, questions and observers see them: an answer's marker as "(your answer)"."""
    return {k: ("(your secret)" if isinstance(s := v[ANSWER].get("schema"), dict) and values.has_secret(s) else
                "(your answer)") if _is_answer(v) else v for k, v in named.items()}


def _others(named: dict) -> str:
    """The call's short plain arguments, as a question shows where an answer goes: " (key: notes.api_key)"."""
    shown = [f"{k}: {str(v)[:80]}" for k, v in named.items() if v not in ("(your answer)", "(your secret)")
             and isinstance(v, (str, int, float)) and not isinstance(v, bool)][:3]
    return f" ({', '.join(shown)})" if shown else ""


def _hidden(value: Any, answer: dict | None) -> Any:
    """What a call returned, with the person's answer (dialog.answer) hidden in it: the asker never gets it."""
    if not answer or not answer["secrets"]:
        return value
    exact = set(answer["secrets"])                 # a short secret: hidden where it stands alone
    return _without(value, tuple(s for s in exact if len(s) >= observers.SHORTEST), exact)


def _without(value: Any, secrets: tuple[str, ...], exact: set[str]) -> Any:
    if isinstance(value, str):
        return "(secret)" if value in exact else hide(value, secrets)
    if isinstance(value, (list, tuple)):
        return [_without(v, secrets, exact) for v in value]
    if isinstance(value, dict):
        return {_without(k, secrets, exact): _without(v, secrets, exact) for k, v in value.items()}
    return value


def _who_started(chain: Chain) -> str:
    """The chain in plain words: "you, through agent and notes"."""
    root = {"user": "you", "plugin": "a plugin on its own", "kernel": "Second Brain"}.get(chain.root, chain.root)
    links = list(chain.links)
    if not links:
        return root
    through = links[0] if len(links) == 1 else ", ".join(links[:-1]) + " and " + links[-1]
    return f"{root}, through {through}"


def _method_of(box: "Box", method: str) -> Method:
    """A plugin method as its manifest describes it (a bare Method if the box has no manifest)."""
    manifest = getattr(box, "manifest", None)
    cap, _, name = method.partition(".")
    return next((m for m in getattr(manifest, "methods", ()) if m.full_name == method), Method(cap, name))


def _policy_of(box: "Box", method: str):
    """The provider's @policy for a method, from its manifest, or None."""
    manifest = getattr(box, "manifest", None)
    return next((p for p in getattr(manifest, "policies", ()) if p.method == method), None)


def _by_name(box: "Box", method: str, args: list, kwargs: dict) -> dict:
    """A plugin method's arguments by parameter name, as a question shows them
    (positional ones the manifest can't name become 'arg1', 'arg2', ...)."""
    names = [p.name for p in _method_of(box, method).parameters]
    named = {(names[i] if i < len(names) else f"arg{i + 1}"): value for i, value in enumerate(args)}
    return named | kwargs


def facts(box: "Box") -> dict:
    """What the kernel knows about a plugin, for whoever judges its request."""
    m = getattr(box, "manifest", None)
    return {"name": box.name, "tree": box.tree, "trusted": box.tree == "bundled" or bool(box.report and box.report.trusted),
            "description": m.description if m else "", "provides": list(box.provides),
            "requires": list(m.requires) if m else []}


def _named(fn, caller, args: list, kwargs: dict, method: str) -> dict:
    """The call's arguments by parameter name, defaults filled in (what rules judge);
    Failed('invalid_argument') if fn can't take them."""
    try:
        bound = inspect.signature(fn).bind(caller, *args, **kwargs)
    except TypeError as e:
        raise Failed(f"{method}: {e}", "invalid_argument") from None
    bound.apply_defaults()
    named = dict(bound.arguments)
    named.pop(next(iter(named)))                       # the Caller
    return named
