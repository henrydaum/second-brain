"""dialog — ask the person something.

    sdk.dialog.ask("Which folder?", type="folder")              -> "C:\\Users\\ann\\notes", or None
    sdk.dialog.approve("Send the draft to Ann?")                 -> True / False

The question goes to whoever answers the person's dialogs (kernel/dialogs.py);
the first answer wins. Asking is free but needs someone there: with nobody to
answer, or under a plugin's lockdown, it is refused, never left waiting.
dialog.approve is an approval like any other, but grants nothing.
"""
from __future__ import annotations

from typing import Any

from kernel import observers, values
from kernel.dialogs import Dialog
from kernel.security import Ask
from kernel.syscalls import Caller
from kernel.plugin import capability
from kernel.sdk import Denied, Failed

MAX_TITLE = 200
MAX_BODY = 10_000


class DialogSyscall:
    name = "dialog"
    # The kind a plugin marks its dialog method with (kernel/kinds.py). Only the kernel calls members.
    kinds = {"dialog": {"description": "Puts the kernel's dialogs to a person and returns what they did: the answer, "
                                       "or None if they declined (closed it). Raises when nobody is there to ask, to leave "
                                       "it to the others. Called again with {'kind': 'cancel', 'id': ...} when it was "
                                       "answered elsewhere.",
                        "params": ["dialog"], "closed": True}}

    @capability("dialog", label="ask you a question")
    def ask(self, caller: Caller, title: str, body: str = "", type: str = "text", options: list | None = None,
            default: Any = None, list: bool = False, secret: bool = False) -> Any:
        """Ask the person a question and return the answer, or None if they
        declined (closed it) or nobody answered. The answer is declared as a setting is (kernel/values.py): type
        "text" (the default), "boolean", "integer", "decimal", "choice" (one of 'options':
        strings, or {"answer", "label"}), "file" or "folder" (an absolute path), or
        "json"; 'list' asks for a list of them; 'secret'
        (an API key) is hidden as it is typed and never seen by an observer.
        'default' is the answer to suggest."""
        decl = {k: v for k, v in {"type": type, "options": options, "list": list, "secret": secret,
                                  "default": default}.items() if v is not None}
        dialog = self._dialog(caller, title, body, decl)
        answer = values.expand(dialog.declared(), self._ask(caller, dialog))
        if secret and answer is not None:               # maybe not stored yet: hidden from observers by value
            observers.ANSWERS.update(observers.strings(answer))
        return answer

    @capability("dialog", label="check an answer")
    def check(self, caller: Caller, dialog: dict, answer: Any) -> str:
        """What is wrong with 'answer' to a dialog, as a dialog member received it, in words for the
        person; "" if it fits. A front end checks before it returns an answer: what fits, the kernel takes."""
        try:
            decl = values.declare({k: dialog.get(k) for k in values.KEYS if dialog.get(k) not in (None, [])})
        except (AttributeError, ValueError) as e:
            raise Failed(f"that is not a dialog the kernel sent: {e}", "invalid_argument") from None
        return values.problem(decl, answer)

    @capability("dialog", label="ask for your yes or no")
    def approve(self, caller: Caller, reason: str) -> bool:
        """Ask for a yes or no, as an approval: the approval mode
        decides how (lockdown: False without asking; ask: the person answers;
        yolo: True; a plugin's mode: its answer). No answer is False. It offers
        no "always": each question a plugin asks is a new one. It grants
        nothing: it is the plugin's own question."""
        if not isinstance(reason, str) or not reason.strip() or len(reason) > MAX_TITLE:
            raise Failed(f"the reason must be words, at most {MAX_TITLE} characters", "invalid_argument")
        from kernel.dispatch import facts
        box = caller.dispatcher.boxes.get(caller.name)
        try:
            caller.dispatcher.policy.check(caller.chain, caller.key, "dialog.approve",
                                           Ask(reason, f"'{caller.name}' asks this itself; a yes grants nothing else",
                                               always=False),
                                           {"reason": reason}, facts(box) if box else {})
        except Denied:
            return False
        return True

    # --- helpers ------------------------------------------------------------------
    @staticmethod
    def _dialog(caller: Caller, title, body, decl: dict) -> Dialog:
        if not isinstance(title, str) or not title.strip() or len(title) > MAX_TITLE:
            raise Failed(f"the title must be words, at most {MAX_TITLE} characters", "invalid_argument")
        if not isinstance(body, str) or len(body) > MAX_BODY:
            raise Failed(f"the body must be text, at most {MAX_BODY} characters", "invalid_argument")
        try:
            declared = values.declare(decl)
        except ValueError as e:
            raise Failed(str(e), "invalid_argument") from None
        return Dialog(title, body, **declared, kind="input", detail={"who": caller.key, "chain": str(caller.chain)})

    @staticmethod
    def _ask(caller: Caller, dialog: Dialog) -> Any:
        dialogs = caller.dispatcher.dialogs
        if caller.chain.locked:                     # a plugin's lockdown; the person's own governs approvals only
            raise Denied(f"'{caller.name}' asked you \"{dialog.title}\", and '{caller.chain.locked}' runs its work "
                         "in lockdown: nothing is asked", "lockdown")
        if not caller.chain.attended or not dialogs.can_answer(caller.chain):
            raise Denied(f"'{caller.name}' asked you \"{dialog.title}\", and nobody was there to answer",
                         "unattended")
        answer = dialogs.ask(dialog, caller.chain)
        caller.chain.check()                         # cancelled while it was open: not "nobody answered"
        if answer is None and dialogs.closed:
            raise Failed(f"'{caller.name}' asked you \"{dialog.title}\", and Second Brain stopped before it was answered",
                         "cancelled")
        return answer
