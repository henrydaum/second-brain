"""approvals — the approval mode: how a request that needs approval is answered.

The kernel has three modes of its own — lockdown (refuse), ask (ask the person;
the default) and yolo (allow) — and plugins may offer more: a
method of the kind "approval_mode" (@capability("x", kind="approval_mode")),
named after the mode. Offering a mode is free; choosing one is not:
tightening is free, loosening only with the person's permission. The choice is kept in the kernel's settings
(kernel.approval_mode), so it outlasts a restart.

Work marked sdk.scope(unattended=True) is answered by the mode too; what it
would put to the person is refused instead (kernel/security.py).
"""
from __future__ import annotations

import logging

from kernel import kinds, security
from kernel.security import FREE, Ask, Caller, Never, Verdict
from kernel.syscalls import info
from kernel.plugin import BUILTIN_MODES, capability, policy
from kernel.sdk import Failed

logger = logging.getLogger("kernel.approvals")

DESCRIPTIONS = {
    "lockdown": "Refuse every request that needs approval, without asking.",
    "ask": "Ask the person about every request that needs approval. The default.",
    "yolo": "Allow every request that needs approval, without asking.",
}


class Approvals:
    name = "approvals"
    # The kind a plugin marks an approval mode with (kernel/kinds.py). Only the kernel calls members.
    kinds = {"approval_mode": {"description": "Answers an approval question: True (allow), False (refuse) or None "
                                              "(ask the person), bare or as {\"answer\": ..., \"why\": text}: a "
                                              "refusal's error and the person's question then say why. The mode's "
                                              "name is the method's name.",
                               "params": ["question"], "closed": True}}

    @capability("approvals", label="list the approval modes")
    def modes(self, caller: Caller) -> list[dict]:
        """Every approval mode that can be chosen now: [{name, provider, description, current}]."""
        current = self.mode(caller)
        out = [{"name": m, "provider": "kernel", "description": DESCRIPTIONS[m], "current": m == current}
               for m in BUILTIN_MODES]
        for box, mode in kinds.members(caller.dispatcher, "approval_mode"):
            out.append({"name": mode.name, "provider": box.name, "description": mode.doc, "current": mode.name == current})
        return out

    @capability("approvals", label="read the approval mode")
    def mode(self, caller: Caller) -> str:
        """The approval mode the person chose. A plugin's mode counts as 'ask' while
        the plugin it was chosen from is not offering it, and comes back when it
        is again."""
        return caller.dispatcher.policy.chosen()

    @capability("approvals", label="change the approval mode")
    def set_mode(self, caller: Caller, name: str) -> str:
        """Choose the approval mode. Tightening is free (to lockdown; to ask, unless
        leaving lockdown); anything looser asks the person."""
        owner = None if name in BUILTIN_MODES else caller.dispatcher.mode_owner(name)
        if name not in BUILTIN_MODES and owner is None:
            raise Failed(f"no approval mode '{name}'; approvals.modes() lists them", "not_found")
        caller.dispatcher.policy.choose(name, owner.name if owner else "")
        logger.info("approval mode set to %s%s by %s", name, f" (from '{owner.name}')" if owner else "", caller.key)
        return name

    @capability("approvals", label="take back a standing answer")
    def forget(self, caller: Caller, key: str, entry: str) -> bool:
        """Remove one standing answer: the method's key ('proc.run', 'code') and the entry
        ('git push', or '*' for the whole method). Only the person may approve it. True if it was there."""
        return security.forget(key, entry)

    @capability("approvals", label="always allow calls ahead of time")
    def pre_approve(self, caller: Caller, calls: dict, asked_for: str = "") -> dict:
        """Ask the person, once, to always allow calls before they happen, so that work nobody
        watches (a scheduled script) does not stop on them: {"mcp.mcp_call": ["gmail/get_thread"]},
        each entry what that method's "always" covers; a plugin or script declares the same as
        pre_approve. Only the person may answer, never an approval mode; what is already allowed is
        not asked again. 'asked_for': what wants them, for the question ("the script label_email.py").
        Answers what was added: {} when nothing was missing."""
        missing = security.unapproved(_checked(calls))
        for key, entries in missing.items():
            security.remember(key, entries)
        return {key: list(entries) for key, entries in missing.items()}

    @policy("approvals.pre_approve")
    def pre_approve_policy(self, caller: Caller, request: dict) -> Verdict:
        """Free when everything asked for is allowed already; otherwise one question, for all of it, that only the
        person may answer. Each method must be one that can be called now."""
        missing, asked_for = security.unapproved(_checked(request["args"]["calls"])), request["args"]["asked_for"]
        if not missing:
            return FREE
        if caller.dispatcher.policy.chosen() == "lockdown":
            return Never("the approval mode is lockdown: nothing is asked for")
        labels = {m["name"]: m["label"] or m["name"] for m in info.methods(caller.dispatcher)}
        for key in missing:
            if key not in labels:
                raise Failed(f"pre_approve: nothing called '{key}' can be called now", "not_found")
        asked_for = " ".join(asked_for.split())[:100] if isinstance(asked_for, str) else ""
        return Ask("Always allow these" + (f" for {asked_for}" if asked_for else ""),
                   "\n".join(f"{labels[key]}: {', '.join(entries)}" for key, entries in missing.items()), person=True)

    @policy("approvals.forget")
    def forget_policy(self, caller: Caller, request: dict) -> Verdict:
        """Only the person decides what stands for them, and never for good."""
        return Ask("Take back a standing answer", f"{request['args']['key']}: {request['args']['entry']}", person=True)

    @policy("approvals.set_mode")
    def set_mode_policy(self, caller: Caller, request: dict) -> Verdict:
        """Tightening (to lockdown, or to ask from yolo or a plugin's mode) is free; loosening (to ask from
        lockdown, to yolo, to a mode a plugin offers) only the person may allow: the mode in force never answers this."""
        name = request["args"]["name"]
        if name == "lockdown" or (name == "ask" and caller.dispatcher.policy.chosen() != "lockdown"):
            return FREE                                  # tightening, or no change
        if name == "ask":
            return Ask("Switch the approval mode from lockdown to ask",
                       "requests that need approval would be put to you again", person=True)
        if name == "yolo":
            return Ask("Switch the approval mode to yolo",
                       "every request that needs approval would be allowed without asking you", person=True)
        owner = caller.dispatcher.mode_owner(name) if isinstance(name, str) else None
        if owner is None:
            return FREE                                  # no such mode: set_mode says so
        return Ask(f"Let '{owner.name}' answer approval questions",
                   f"approval mode '{name}' would decide which requests are allowed", person=True)


def _checked(calls) -> dict[str, tuple[str, ...]]:
    try:
        return security.pre_approval(calls)
    except ValueError as e:
        raise Failed(f"pre_approve: {e}", "invalid_argument") from None
