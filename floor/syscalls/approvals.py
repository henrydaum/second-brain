"""approvals — the approval mode: how a request that needs approval is answered.

The floor has three modes of its own — lockdown (refuse), ask (ask the person;
the default) and yolo (allow) — and plugins may offer more with
@approval_mode("name"). Offering a mode is free; choosing one is not:
tightening is free, loosening only with the person's permission. The choice is kept in the floor's settings
(floor.approval_mode), so it outlasts a restart.

More than one mode may govern a request: the person's choice, and the
'min_approval_mode' of every plugin in the chain of calls. Each answers — no,
ask the person, or yes — and the strictest answer wins (floor/policy.py).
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
        """The approval mode the person chose. A plugin's mode counts as 'ask' while
        its plugin is not running, and comes back when it runs again. (The mode
        governing the caller's own work may be stricter: in_force.)"""
        chosen = caller.dispatcher.policy.mode
        if chosen not in BUILTIN_MODES and caller.dispatcher.mode_owner(chosen) is None:
            return "ask"
        return chosen

    def in_force(self, caller: Caller) -> list[dict]:
        """The approval modes governing the caller's work right now, and where
        each comes from: [{mode, why}] — the person's choice first, then what
        plugins in the chain ask for. A request must satisfy all of them."""
        return [{"mode": m.mode, "why": m.why} for m in caller.dispatcher.policy.in_force(caller.chain)]

    def set_mode(self, caller: Caller, name: str) -> str:
        """Choose the approval mode. Tightening is free (to lockdown; to ask, unless
        leaving lockdown); anything looser asks the person."""
        if name not in BUILTIN_MODES and caller.dispatcher.mode_owner(name) is None:
            raise Failed(f"no approval mode '{name}'; approvals.modes() lists them", "not_found")
        caller.dispatcher.policy.mode = name
        return name
