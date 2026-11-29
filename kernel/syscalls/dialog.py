"""dialog — ask the person something.

    sdk.dialog.ask("Which folder?", type="text")                -> "~/notes", or None
    sdk.dialog.approve("Send the draft to Ann?")                 -> True / False

The question goes to whoever answers the person's dialogs (kernel/dialogs.py);
the first answer wins. Asking is free but needs someone there: with nobody to
answer, or under a plugin's lockdown, it is refused, never left waiting.
dialog.approve is an approval like any other, but grants nothing.
"""
from __future__ import annotations

from typing import Any

from kernel import observers
from kernel.dialogs import TYPES, Dialog
from kernel.security import Ask
from kernel.syscalls import Caller
from kernel.plugin import capability
from kernel.sdk import Denied, Failed

MAX_TITLE = 200
MAX_BODY = 10_000
MAX_OPTIONS = 50


class DialogSyscall:
    name = "dialog"
    # The kind a plugin marks its dialog method with (kernel/kinds.py). Only the kernel calls members.
    kinds = {"dialog": {"description": "Puts the kernel's dialogs to a person and returns the answer (None to leave it "
                                       "to the others); called again with {'kind': 'cancel', 'id': ...} when someone "
                                       "else answered first.",
                        "params": ["dialog"], "closed": True}}

    @capability("dialog", label="ask you a question")
    def ask(self, caller: Caller, title: str, body: str = "", type: str = "text",
            options: list | None = None, default: Any = None) -> Any:
        """Ask the person a question and return the answer, or None if nobody
        answered. type: "text" (default), "secret" (text such as an API key: front
        ends hide it, and no observer ever sees it), "choice" (one of 'options':
        strings, or {"answer", "label"}), "boolean", "number" or "integer".
        'default' is the answer to suggest."""
        dialog = self._dialog(caller, title, body, type, options, default)
        answer = self._ask(caller, dialog)
        if type == "secret" and isinstance(answer, str):     # maybe not stored yet: hidden from observers by value
            observers.ANSWERS.add(answer)
        return answer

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
    def _dialog(caller: Caller, title, body, type, options, default) -> Dialog:
        if not isinstance(title, str) or not title.strip() or len(title) > MAX_TITLE:
            raise Failed(f"the title must be words, at most {MAX_TITLE} characters", "invalid_argument")
        if not isinstance(body, str) or len(body) > MAX_BODY:
            raise Failed(f"the body must be text, at most {MAX_BODY} characters", "invalid_argument")
        if type not in TYPES:
            raise Failed(f"type must be one of {', '.join(TYPES)}", "invalid_argument")
        choices: list[dict] = []
        if type == "choice":
            if not isinstance(options, list) or not 0 < len(options) <= MAX_OPTIONS:
                raise Failed(f"a choice needs options: a list of 1 to {MAX_OPTIONS}", "invalid_argument")
            for o in options:
                if isinstance(o, str):
                    o = {"answer": o, "label": o}
                if not (isinstance(o, dict) and isinstance(o.get("answer"), str)
                        and isinstance(o.get("label", o.get("answer")), str)):
                    raise Failed("each option is a string, or {'answer': str, 'label': str}", "invalid_argument")
                choices.append({"answer": o["answer"], "label": o.get("label", o["answer"])})
            if len({c["answer"] for c in choices}) != len(choices):
                raise Failed("two options have the same answer", "invalid_argument")
        elif options is not None:
            raise Failed("options are only for type='choice'", "invalid_argument")
        dialog = Dialog(title, body, type, choices, None, kind="input",
                        detail={"who": caller.key, "chain": str(caller.chain)})
        if default is not None:
            if not dialog.fits(default):
                raise Failed(f"the default {default!r} is not a possible answer", "invalid_argument")
            dialog.default = default
        return dialog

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
