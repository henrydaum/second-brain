"""dialog — ask the person something.

    sdk.dialog.ask("Which folder?", schema={"type": "string", "format": "folder"})   -> "C:\\Users\\ann\\notes", or None
    sdk.dialog.approve("Send the draft to Ann?")                 -> True / False

The question goes to whoever answers the person's dialogs (kernel/dialogs.py);
the first answer wins. Asking is free but needs someone there: with nobody to
answer, or from work marked unattended, it is refused, never left waiting.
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
ANSWER = "$answer"      # dialog.answer's marker, put by kernel/dispatch.py in place of the person's answer


class DialogSyscall:
    name = "dialog"
    # The kind a plugin marks its dialog method with (kernel/kinds.py). Only the kernel calls members.
    kinds = {"dialog": {"description": "Puts the kernel's dialogs to a person and returns what they did: the answer, "
                                       "or None if they declined (closed it). Raises when nobody is there to ask, to leave "
                                       "it to the others. Called again with {'kind': 'cancel', 'id': ...} when it was "
                                       "answered elsewhere.",
                        "params": ["dialog"], "closed": True}}

    @capability("dialog", label="ask you a question")
    def ask(self, caller: Caller, title: str, body: str = "", schema: dict | None = None) -> Any:
        """Ask the person a question and return the answer, or None if they declined (closed it)
        or nobody answered. 'schema' declares the answer as a setting is declared (kernel/values.py,
        a small part of JSON Schema); text if left out. {"type": "boolean"}, {"type": "string",
        "enum": ["md", "txt"]}, {"type": "string", "format": "folder"}, {"type": "array", "items":
        ...}; "writeOnly": True for a secret (an API key: hidden as it is typed, never seen by an
        observer); "default": the answer to suggest."""
        dialog = self._dialog(caller, title, body, schema or {"type": "string"})
        answer = values.expand(dialog.schema, self._ask(caller, dialog))
        if answer is not None:                     # its secret parts, maybe not stored yet: hidden by value
            observers.ANSWERS.update(s for p in values.secret_parts(dialog.schema, answer) for s in observers.strings(p))
        return answer

    @capability("dialog", label="ask you for something to put straight into a call")
    def answer(self, caller: Caller, title: str, body: str = "", schema: dict | None = None) -> dict:
        """A question whose answer goes into one call, never back to you: pass what this returns as an argument
        of that call, sdk.config.write("openai_compat.secret_openai_key", sdk.dialog.answer("Your OpenAI API
        key")). Nothing is asked here. When the call is made the person is asked, shown where the answer goes;
        answering is also the call's approval, if it needs one (one question, not two). The answer takes this
        one's place and the call runs; what it returns comes back with the answer hidden in it. Closing the
        question refuses the call, and unattended work cannot ask. 'schema' declares it as dialog.ask's does, and
        its writeOnly parts are secrets, hidden as they are typed, in the log, from observers and in what the call
        returns. With no schema, config.write asks for its setting as declared, and any other call for one secret
        line of text. One per call."""
        if schema is not None and not isinstance(schema, dict):
            raise Failed("the schema is a dict, as dialog.ask's: {\"type\": \"string\"}", "invalid_argument")
        dialog = self._dialog(caller, title, body, schema or {"type": "string"})
        return {ANSWER: {"title": dialog.title, "body": dialog.body, "schema": dialog.schema if schema else None}}

    @capability("dialog", label="check an answer")
    def check(self, caller: Caller, dialog: dict, answer: Any) -> str:
        """What is wrong with 'answer' to a dialog, as a dialog member received it, in words for the
        person; "" if it fits. A front end checks before it returns an answer: what fits, the kernel takes."""
        try:
            schema = values.declare(dialog["schema"])
        except (KeyError, TypeError, ValueError) as e:
            raise Failed(f"that is not a dialog the kernel sent: {e}", "invalid_argument") from None
        return values.problem(schema, answer)

    @capability("dialog", label="ask for your yes or no")
    def approve(self, caller: Caller, reason: str) -> bool:
        """Ask for a yes or no, as an approval: the approval mode
        decides how (lockdown: False without asking; ask: the person answers, False if unattended;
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
    def _dialog(caller: Caller, title, body, schema: dict) -> Dialog:
        if not isinstance(title, str) or not title.strip() or len(title) > MAX_TITLE:
            raise Failed(f"the title must be words, at most {MAX_TITLE} characters", "invalid_argument")
        if not isinstance(body, str) or len(body) > MAX_BODY:
            raise Failed(f"the body must be text, at most {MAX_BODY} characters", "invalid_argument")
        try:
            schema = values.declare(schema)
        except ValueError as e:
            raise Failed(str(e), "invalid_argument") from None
        return Dialog(title, body, schema, kind="input", detail={"who": caller.key, "chain": str(caller.chain)})

    @staticmethod
    def _ask(caller: Caller, dialog: Dialog) -> Any:
        dialogs = caller.dispatcher.dialogs         # the person's lockdown governs approvals only
        if not caller.chain.attended or not dialogs.can_answer(caller.chain):
            raise Denied(f"'{caller.name}' asked you \"{dialog.title}\", and nobody was there to answer"
                         + (" (the work runs unattended)" if caller.chain.unattended else ""), "unattended")
        answer = dialogs.ask(dialog, caller.chain)
        caller.chain.check()                         # cancelled while it was open: not "nobody answered"
        if answer is None and dialogs.closed:
            raise Failed(f"'{caller.name}' asked you \"{dialog.title}\", and Second Brain stopped before it was answered",
                         "cancelled")
        return answer
