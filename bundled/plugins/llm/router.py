"""The router's pure helpers: checking a request, relaying a backend's stream.

Nothing here touches the SDK; plugin.py hands in what it needs. Every event
that crosses the router is a dict with a "type":

    {"type": "text", "delta": str}
    {"type": "tool_call", "id": str, "name": str, "args": dict}
    {"type": "done", "text": str, "tool_calls": [...], "usage": {...}, "model": str}
"""

import json

ROLES = ("system", "user", "assistant", "tool")


class BadRequest(ValueError):
    """A message or tool list the router will not send on."""


def check_messages(messages):
    """Check a messages list before it goes to a backend.

    Args:
        messages: OpenAI-style messages, [{"role", "content", "tool_calls"?, "tool_call_id"?}].

    Returns:
        The same list, with every message a plain dict.

    Raises:
        BadRequest: when the list or one of its messages is malformed.
    """
    if not isinstance(messages, list) or not messages:
        raise BadRequest("messages must be a non-empty list of {role, content} dicts")
    out = []
    for i, m in enumerate(messages):
        if not isinstance(m, dict):
            raise BadRequest(f"message {i} is not a dict")
        role = m.get("role")
        if role not in ROLES:
            raise BadRequest(f"message {i} has role {role!r}; expected one of {', '.join(ROLES)}")
        content = m.get("content", "")
        if content is None:
            content = ""
        if not isinstance(content, str):
            raise BadRequest(f"message {i}: content must be text")
        if role == "tool" and not isinstance(m.get("tool_call_id"), str):
            raise BadRequest(f"message {i}: a tool message needs a tool_call_id")
        if "tool_calls" in m and not isinstance(m["tool_calls"], list):
            raise BadRequest(f"message {i}: tool_calls must be a list")
        out.append(dict(m, content=content))
    return out


def check_tools(tools):
    """Check a tool list: every entry needs a name, a description and a JSON-schema parameters object.

    Args:
        tools: [{"name", "description", "parameters"}].

    Returns:
        The tools, with parameters defaulting to an empty object schema.

    Raises:
        BadRequest: when an entry is malformed.
    """
    if tools is None:
        return []
    if not isinstance(tools, list):
        raise BadRequest("tools must be a list of {name, description, parameters} dicts")
    out = []
    seen = set()
    for i, t in enumerate(tools):
        if not isinstance(t, dict) or not isinstance(t.get("name"), str) or not t["name"]:
            raise BadRequest(f"tool {i} needs a name")
        if t["name"] in seen:
            raise BadRequest(f"tool {t['name']!r} is listed twice")
        seen.add(t["name"])
        params = t.get("parameters") or {"type": "object", "properties": {}}
        if not isinstance(params, dict):
            raise BadRequest(f"tool {t['name']!r}: parameters must be a JSON schema object")
        out.append({"name": t["name"], "description": str(t.get("description", "")), "parameters": params})
    return out


def pick_profile(profiles, name, default_name):
    """Find the profile to use.

    Args:
        profiles: The profiles setting, name -> {"backend", "model", "params"}.
        name: The profile asked for, or "" for the default.
        default_name: The default_profile setting.

    Returns:
        (name, profile) with backend, model and params filled in.

    Raises:
        BadRequest: when no such profile exists or it names no backend.
    """
    name = name or default_name
    if not isinstance(profiles, dict) or name not in profiles:
        known = ", ".join(sorted(profiles)) if isinstance(profiles, dict) and profiles else "none"
        raise BadRequest(f"no profile {name!r}; the profiles are: {known}")
    p = profiles[name]
    if not isinstance(p, dict) or not isinstance(p.get("backend"), str) or not p["backend"]:
        raise BadRequest(f"profile {name!r} names no backend")
    params = p.get("params") or {}
    if not isinstance(params, dict):
        raise BadRequest(f"profile {name!r}: params must be a dict")
    return name, {"backend": p["backend"], "model": str(p.get("model", "")), "params": params}


def add_usage(total, usage):
    """Add one usage dict's numbers into a running total (non-numbers are kept from the latest).

    Args:
        total: The running total, changed in place.
        usage: A backend's usage dict, e.g. {"input_tokens": 12, "output_tokens": 5}.

    Returns:
        The total.
    """
    if not isinstance(usage, dict):
        return total
    for k, v in usage.items():
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            total[k] = v
        else:
            total[k] = total.get(k, 0) + v if isinstance(total.get(k, 0), (int, float)) else v
    return total


class Relay:
    """Collects a backend's events into the final "done" event while they pass through.

    Usage:
        relay = Relay(model)
        for event in backend_stream:
            for out in relay.take(event):
                yield out
        yield from relay.finish()       # a "done" if the backend never sent one
    """

    def __init__(self, model):
        self.model = model
        self.text = []
        self.tool_calls = []
        self.usage = {}
        self.done = False
        self.count = 0

    def take(self, event):
        """Normalise one backend event; returns the events to pass on (usually one)."""
        if not isinstance(event, dict) or not isinstance(event.get("type"), str):
            raise BadRequest(f"a backend event must be a dict with a 'type'; got {json.dumps(event, default=str)[:80]}")
        kind = event["type"]
        if "usage" in event:
            add_usage(self.usage, event["usage"])
        if kind == "text":
            delta = event.get("delta", "")
            if not isinstance(delta, str):
                raise BadRequest("a text event's delta must be text")
            self.text.append(delta)
            self.count += 1
            return [{"type": "text", "delta": delta}]
        if kind == "tool_call":
            call = {"id": str(event.get("id") or f"call_{len(self.tool_calls) + 1}"),
                    "name": str(event.get("name", "")), "args": event.get("args") or {}}
            if not isinstance(call["args"], dict) or not call["name"]:
                raise BadRequest("a tool_call event needs a name and a dict of args")
            self.tool_calls.append(call)
            self.count += 1
            return [dict(call, type="tool_call")]
        if kind == "done":
            self.done = True
            self.count += 1
            return [self._done(event)]
        return [event]                              # something new; passed on unchanged

    def _done(self, event=None):
        event = event or {}
        text = event.get("text") if isinstance(event.get("text"), str) else "".join(self.text)
        calls = event.get("tool_calls") if isinstance(event.get("tool_calls"), list) else self.tool_calls
        return {"type": "done", "text": text, "tool_calls": calls, "usage": dict(self.usage),
                "model": str(event.get("model") or self.model)}

    def finish(self):
        """The closing "done" event if the backend did not send one."""
        if self.done:
            return []
        self.done = True
        return [self._done()]
