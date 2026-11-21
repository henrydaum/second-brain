"""security — the session's security mode (lockdown, ask, yolo).

The mode lives in memory, per session, as in the old Second Brain: a
restart returns to ask. Tightening to lockdown is free; anything looser asks
(and so is refused while in lockdown — the way back is the user's own, through
the front end, which sets the mode on the policy directly).
"""
from __future__ import annotations

from floor import policy, rules
from floor.syscalls import Caller
from secondbrain.sdk import Failed


class Security:
    name = "security"
    rules = {"set_mode": rules.sets_mode}

    def mode(self, caller: Caller) -> str:
        """The mode of the session this call belongs to: 'lockdown', 'ask' or 'yolo'."""
        return caller.dispatcher.policy.mode(caller.chain.session)

    def set_mode(self, caller: Caller, mode: str, scope: str = "session") -> str:
        """Set the mode for the whole session, or scope='task' for the task in flight."""
        if mode not in policy.MODES:
            raise Failed(f"mode must be one of {', '.join(policy.MODES)}", "invalid_argument")
        if scope not in ("session", "task"):
            raise Failed("scope must be 'session' or 'task'", "invalid_argument")
        if caller.chain.session is None:
            raise Failed("this call is not part of a session", "invalid_argument")
        try:
            caller.dispatcher.policy.set_mode(caller.chain.session, mode, scope)
        except ValueError as e:
            raise Failed(str(e), "invalid_argument") from None
        return mode
