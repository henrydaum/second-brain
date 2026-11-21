"""approvals — the approval mode: how a request that needs approval is answered.

The floor has three modes of its own — lockdown (refuse), ask (ask the person;
the default) and yolo (allow) — and plugins may offer more with
@approval_mode("name"). Offering a mode is free; choosing one is not: ask and
lockdown may be chosen by anyone, yolo and every plugin's mode only with the
person's permission. The mode lives in memory: every start is 'ask'.

(Which answer each mode gives is the next step; today every request that needs
approval is still put to the person.)
"""
from __future__ import annotations

from floor import rules
from floor.syscalls import Caller
from secondbrain.plugin import BUILTIN_MODES
from secondbrain.sdk import Failed

DESCRIPTIONS = {
    "lockdown": "Refuse every request that needs approval, without asking.",
    "ask": "Ask the person about every request that needs approval. The default.",
    "yolo": "Allow every request that needs approval, without asking.",
}


class Approvals:
    name = "approvals"
    rules = {"set_mode": rules.switches_mode}

    def modes(self, caller: Caller) -> list[dict]:
        """Every approval mode that can be chosen now: [{name, provider, description, current}]."""
        current = self.mode(caller)
        out = [{"name": m, "provider": "floor", "description": DESCRIPTIONS[m], "current": m == current}
               for m in BUILTIN_MODES]
        d = caller.dispatcher
        for box in sorted(d.offering, key=lambda b: b.name):
            if box.dead:
                continue
            for mode in box.manifest.modes if box.manifest else ():
                out.append({"name": mode.name, "provider": box.name, "description": mode.doc,
                            "current": mode.name == current})
        return out

    def mode(self, caller: Caller) -> str:
        """The approval mode in force. A plugin's mode whose plugin has stopped falls back to 'ask'."""
        policy = caller.dispatcher.policy
        if policy.mode not in BUILTIN_MODES and caller.dispatcher.mode_owner(policy.mode) is None:
            policy.mode = "ask"
        return policy.mode

    def set_mode(self, caller: Caller, name: str) -> str:
        """Choose the approval mode. ask and lockdown: free; yolo or a plugin's mode: asks the person."""
        if name not in BUILTIN_MODES and caller.dispatcher.mode_owner(name) is None:
            raise Failed(f"no approval mode '{name}'; approvals.modes() lists them", "not_found")
        caller.dispatcher.policy.mode = name
        return name
