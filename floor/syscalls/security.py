"""security — the conversation's security mode (lockdown, ask, yolo).

The mode lives in memory, per conversation, as in the old Second Brain: a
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
        """The mode of the conversation this call belongs to: 'lockdown', 'ask' or 'yolo'."""
        return caller.dispatcher.policy.mode(caller.chain.conversation)

    def set_mode(self, caller: Caller, mode: str, scope: str = "conversation") -> str:
        """Set the mode for the whole conversation, or scope='turn' for the turn in flight."""
        if mode not in policy.MODES:
            raise Failed(f"mode must be one of {', '.join(policy.MODES)}", "invalid_argument")
        if scope not in ("conversation", "turn"):
            raise Failed("scope must be 'conversation' or 'turn'", "invalid_argument")
        if caller.chain.conversation is None:
            raise Failed("this call is not part of a conversation", "invalid_argument")
        try:
            caller.dispatcher.policy.set_mode(caller.chain.conversation, mode, scope)
        except ValueError as e:
            raise Failed(str(e), "invalid_argument") from None
        return mode
