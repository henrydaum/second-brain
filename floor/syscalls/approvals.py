"""approvals — the approval mode: how a request that needs approval is answered.

The floor has three modes of its own — lockdown (refuse), ask (ask the person;
the default) and yolo (allow) — and plugins may offer more: a
method of the kind "approval_mode" (@capability("x", kind="approval_mode")),
named after the mode. Offering a mode is free; choosing one is not:
tightening is free, loosening only with the person's permission. The choice is kept in the floor's settings
(floor.approval_mode), so it outlasts a restart.

More than one mode may govern a request: the person's choice, and the
'min_approval_mode' of every plugin in the chain of calls. Each answers — no,
ask the person, or yes — and the strictest answer wins (floor/policy.py).
"""
from __future__ import annotations

import logging

from floor import kinds, rules
from floor.policy import Verdict
from floor.syscalls import Caller
from secondbrain.plugin import BUILTIN_MODES, capability, policy
from secondbrain.sdk import Failed

logger = logging.getLogger("floor.approvals")

DESCRIPTIONS = {
    "lockdown": "Refuse every request that needs approval, without asking.",
    "ask": "Ask the person about every request that needs approval. The default.",
    "yolo": "Allow every request that needs approval, without asking.",
}


class Approvals:
    name = "approvals"
    # The kind a plugin marks an approval mode with (floor/kinds.py). Only the floor calls members.
    kinds = {"approval_mode": {"description": "Answers an approval question: True (allow), False (refuse) or None "
                                              "(ask the person). The mode's name is the method's name.",
                               "params": ["question"], "closed": True}}

    @capability("approvals", label="list the approval modes")
    def modes(self, caller: Caller) -> list[dict]:
        """Every approval mode that can be chosen now: [{name, provider, description, current}]."""
        current = self.mode(caller)
        out = [{"name": m, "provider": "floor", "description": DESCRIPTIONS[m], "current": m == current}
               for m in BUILTIN_MODES]
        for box, mode in kinds.members(caller.dispatcher, "approval_mode"):
            out.append({"name": mode.name, "provider": box.name, "description": mode.doc, "current": mode.name == current})
        return out

    @capability("approvals", label="read the approval mode")
    def mode(self, caller: Caller) -> str:
        """The approval mode the person chose. A plugin's mode counts as 'ask' while
        the plugin it was chosen from is not offering it, and comes back when it
        is again. (The modes governing the caller's own work: in_force.)"""
        return caller.dispatcher.policy.chosen()

    @capability("approvals", label="read the approval modes in force")
    def in_force(self, caller: Caller) -> list[dict]:
        """The approval modes governing the caller's work right now, and where
        each comes from: [{mode, why}] — the person's choice first, then what
        plugins in the chain ask for. A request must satisfy all of them."""
        return [{"mode": m.mode, "why": m.why} for m in caller.dispatcher.policy.in_force(caller.chain)]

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

    @policy("approvals.set_mode")
    def set_mode_policy(self, caller: Caller, request: dict) -> Verdict:
        """Tightening is free; loosening only the person may allow (floor/rules.py)."""
        return rules.switches_mode(caller, request)
