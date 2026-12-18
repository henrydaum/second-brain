"""The actions a conversation is made of, and the phase they are judged against.

Every change to a conversation is an action: a typed node appended to the
log. Each action class says what its body needs (`required`, `defaults`) and
whether it is legal now (`is_legal(phase)`). The plugin enacts it: check,
append, move the head, fire hooks (see plugin.py). Nothing here touches the
SDK; it is pure data and rules, so it can be read and tested on its own.

The phase is derived, never stored: walk the path root -> head, note the
last TurnBegan / TurnEnded, and from there what the turn is waiting for.
"""

import json

class Action:
    """One typed change to a conversation.

    Subclasses set `kind`, the body's `required` keys and the `defaults` for the
    optional ones. `is_legal(phase)` is the rule; the base rule is "always".

    Args:
        body: The action's data, a JSON-shaped dict.
        by: Who enacts it (sdk.caller: a plugin's name, or "user").
        frontend: Whether `by` is a front end (a member of the kind `frontend`, or the user).
    """

    kind = ""
    required = ()
    defaults = {}

    def __init__(self, body, by, frontend=False):
        self.body = self.clean(body)
        self.by = by
        self.frontend = frontend

    @classmethod
    def clean(cls, body):
        """The body with its defaults filled in, or a ValueError naming what is wrong."""
        if body is None:
            body = {}
        if not isinstance(body, dict):
            raise ValueError(f"{cls.kind}: the body must be a dict")
        missing = [k for k in cls.required if k not in body]
        if missing:
            raise ValueError(f"{cls.kind}: the body needs {', '.join(cls.required)}; missing {missing[0]!r}")
        out = dict(cls.defaults)
        out.update(body)
        try:
            json.dumps(out)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{cls.kind}: the body must be JSON-shaped ({exc})") from None
        return out

    def is_legal(self, phase):
        """Whether this action may be enacted now.

        Args:
            phase: The conversation's phase, as `derive` builds it.

        Returns:
            (True, "") or (False, the reason in words).
        """
        return True, ""

    # --- the rules the classes share ---

    def _turn_open(self, phase):
        if not phase["turn_open"]:
            return False, f"{self.kind} needs an open turn, and none is open"
        return True, ""

    def _agent_side(self, phase):
        ok, why = self._turn_open(phase)
        if not ok:
            return ok, why
        if self.by != phase["turn_by"]:
            return False, f"{self.kind} must come from '{phase['turn_by']}', which opened the turn, not '{self.by}'"
        return True, ""


class UserSaid(Action):
    kind = "UserSaid"
    required = ("text",)
    defaults = {"attachments": []}


class ModelSaid(Action):
    kind = "ModelSaid"
    required = ("text",)
    defaults = {"tool_calls": [], "usage": {}, "interrupted": False}

    def is_legal(self, phase):
        return self._agent_side(phase)


class ToolCalled(Action):
    kind = "ToolCalled"
    required = ("call_id", "tool", "args")

    def is_legal(self, phase):
        return self._agent_side(phase)


class ToolAnswered(Action):
    kind = "ToolAnswered"
    required = ("call_id", "result")
    defaults = {"error": None, "attachments": []}

    def is_legal(self, phase):
        ok, why = self._agent_side(phase)
        if not ok:
            return ok, why
        if self.body["call_id"] not in phase["pending_calls"]:
            return False, f"no tool call {self.body['call_id']!r} is waiting for an answer"
        return True, ""


class Shown(Action):
    """What the chat shows the person where it lands in a turn (a file, or a page such as "/browser?tab=main"), while
    the tool call that showed it runs. The model is not sent it."""
    kind = "Shown"
    required = ("src",)

    def is_legal(self, phase):
        return self._agent_side(phase)


class CommandRun(Action):
    kind = "CommandRun"
    required = ("command",)
    defaults = {"args": {}, "output": ""}


class FormStep(Action):
    kind = "FormStep"
    required = ("form_id", "field", "value")

    def is_legal(self, phase):
        if not self.frontend:
            return False, f"FormStep comes from a front end, not from '{self.by}'"
        if phase["open_form"] and phase["open_form"] != self.body["form_id"]:
            return False, f"the form {phase['open_form']!r} is still open"
        return True, ""


class ApprovalAsked(Action):
    kind = "ApprovalAsked"
    required = ("question",)

    def is_legal(self, phase):
        ok, why = self._agent_side(phase)
        if not ok:
            return ok, why
        if phase["open_approval"]:
            return False, "an approval is already waiting for its answer"
        return True, ""


class ApprovalAnswered(Action):
    kind = "ApprovalAnswered"
    required = ("answer",)

    def is_legal(self, phase):
        if not phase["open_approval"]:
            return False, "no approval is waiting for an answer"
        return True, ""


class Compacted(Action):
    kind = "Compacted"
    required = ("summary", "covers")

    @classmethod
    def clean(cls, body):
        out = super().clean(body)
        covers = out["covers"]
        if not (isinstance(covers, list) and len(covers) == 2 and all(isinstance(x, str) for x in covers)):
            raise ValueError("Compacted: 'covers' is [first_node, last_node], two node ids")
        return out

    def is_legal(self, phase):
        # Between turns, or mid-turn from the caller that opened the turn (the agent's compaction hook).
        if phase["turn_open"] and self.by != phase["turn_by"]:
            return False, (f"Compacted mid-turn must come from '{phase['turn_by']}', which opened the turn, "
                           f"not '{self.by}'")
        first, last = self.body["covers"]
        path = phase["path"]
        if first not in path or last not in path:
            return False, "Compacted covers nodes that are not on this conversation's path"
        if path.index(first) > path.index(last):
            return False, "Compacted covers [first, last] in the wrong order"
        return True, ""


class ContextNoted(Action):
    kind = "ContextNoted"
    required = ("text",)

    def is_legal(self, phase):
        # At any time; while a turn is open, only from the caller that opened it (the agent).
        if phase["turn_open"] and self.by != phase["turn_by"]:
            return False, (f"ContextNoted during a turn must come from '{phase['turn_by']}', which opened the "
                           f"turn, not '{self.by}'")
        return True, ""


class Forked(Action):
    kind = "Forked"
    required = ("child",)
    # Legal at any time, mid-turn included: a subagent tool forks during its parent's turn.


class SubagentSpawned(Action):
    kind = "SubagentSpawned"
    required = ("child", "prompt")


class SubagentReturned(Action):
    kind = "SubagentReturned"
    required = ("child", "report")


class ControlReleased(Action):
    kind = "ControlReleased"
    required = ("tab",)
    # Legal at any time: the person let go of (or closed) a browser tab an agent sleeps on, mid-turn or between.


class TurnBegan(Action):
    kind = "TurnBegan"

    def is_legal(self, phase):
        if phase["turn_open"]:
            return False, f"a turn is already open (opened by '{phase['turn_by']}' at node {phase['turn']})"
        return True, ""


class TurnEnded(Action):
    kind = "TurnEnded"
    required = ("reason",)

    def is_legal(self, phase):
        return self._agent_side(phase)


ACTIONS = {cls.kind: cls for cls in (
    UserSaid, ModelSaid, ToolCalled, ToolAnswered, Shown, CommandRun, FormStep, ApprovalAsked, ApprovalAnswered,
    Compacted, ContextNoted, Forked, SubagentSpawned, SubagentReturned, ControlReleased, TurnBegan, TurnEnded)}

KINDS = tuple(ACTIONS)


def make(kind, body, by, frontend=False):
    """The action for a kind and body, or a ValueError.

    Args:
        kind: One of KINDS, e.g. "UserSaid".
        body: The action's body.
        by: Who enacts it (sdk.caller).
        frontend: Whether `by` is a front end.
    """
    cls = ACTIONS.get(kind)
    if cls is None:
        raise ValueError(f"unknown action kind {kind!r}; the kinds are {', '.join(KINDS)}")
    return cls(body, by, frontend)


def derive(path):
    """The phase of a conversation from its path, root first.

    Args:
        path: The nodes from the root to the head, in order (dicts with id, kind, body, by).

    Returns:
        A dict: turn_open, turn (the open TurnBegan's id or None), turn_by (who opened it),
        awaiting ("model", "tools" or None), pending_calls (call_ids called but not answered),
        open_approval, open_form (a form_id or None), depth (nodes on the path), head
        (the last node's id or None) and path (the ids, root first).
    """
    phase = {"turn_open": False, "turn": None, "turn_by": None, "awaiting": None, "pending_calls": [],
             "open_approval": False, "open_form": None, "depth": len(path),
             "head": path[-1]["id"] if path else None, "path": [n["id"] for n in path]}
    start = 0
    for i in range(len(path) - 1, -1, -1):          # back to the last turn boundary
        kind = path[i]["kind"]
        if kind == "TurnBegan":
            phase.update(turn_open=True, turn=path[i]["id"], turn_by=path[i]["by"])
            start = i + 1
            break
        if kind == "TurnEnded":
            start = i + 1
            break
    pending = []
    for node in path[start:]:                        # the open turn's own nodes, if any
        kind, body = node["kind"], node["body"]
        if kind == "ToolCalled":
            pending.append(body["call_id"])
        elif kind == "ToolAnswered" and body["call_id"] in pending:
            pending.remove(body["call_id"])
        elif kind == "ApprovalAsked":
            phase["open_approval"] = True
        elif kind == "ApprovalAnswered":
            phase["open_approval"] = False
    for node in path:                                # a form spans turns: open until a CommandRun closes it
        if node["kind"] == "FormStep":
            phase["open_form"] = node["body"]["form_id"]
        elif node["kind"] == "CommandRun":
            phase["open_form"] = None
    phase["pending_calls"] = pending
    if phase["turn_open"]:
        phase["awaiting"] = "tools" if pending else "model"
    return phase
