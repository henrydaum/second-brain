"""The router's pure helpers: checking a request, relaying a backend's stream.

Nothing here touches the SDK; plugin.py hands in what it needs. Every event
that crosses the router is a dict with a "type":

    {"type": "text", "delta": str}
    {"type": "reasoning", "delta": str}         the model's visible thinking, if it shows any
    {"type": "tool_call", "id": str, "name": str, "args": dict}
    {"type": "done", "text": str, "reasoning": str, "tool_calls": [...], "usage": {...}, "model": str,
     "stop": "end" | "tool_calls" | "max_tokens", "replay"?: opaque}
        replay, when present, is what that backend needs back on this assistant message
        next time (e.g. Anthropic's signed thinking); callers store it and send it back
        as the message's "replay" key, without looking inside.
"""

import base64
import json
import re

ROLES = ("system", "user", "assistant", "tool")
STOPS = ("end", "tool_calls", "max_tokens")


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
        if not isinstance(m.get("attachments", []), list) or not all(isinstance(a, str) for a in m.get("attachments", [])):
            raise BadRequest(f"message {i}: attachments must be a list of paths")
        out.append(dict(m, content=content))
    return out


# --- attachments ------------------------------------------------------------------------------

MEDIA = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".gif": "image/gif",
         ".webp": "image/webp", ".pdf": "application/pdf", ".wav": "audio/wav", ".mp3": "audio/mpeg"}
SHOWN_MOST = 20                        # files shown in one request at most, the newest
SHOWN_STEP = 10                        # ...and the oldest stop being shown this many at a time, so the request's
                                       # start (the provider's prompt cache) changes once in that many new files
SHOWN_BYTES = 10 * 1024 * 1024         # their bytes together at most: as base64 the request still fits one message
                                       # to a backend in its own box (16 MB), and each file one read_bytes
IMAGE_BYTES = 3_750_000                # one image at most: 5 MB as base64, what the providers take


def inline(messages, size_of, read, shown=True):
    """The messages with each one's "attachments" paths turned into the files the model is shown.

    A file of a kind in MEDIA becomes {"name", "media_type", "data" (base64)}, the newest first, up to SHOWN_MOST
    files and SHOWN_BYTES in all; past SHOWN_MOST, the oldest are left out SHOWN_STEP at a time. One left out, or
    gone, or every one when not shown (a model that takes no files), gets a note in its message's text instead. Other files (a text file, a spilled result) are only
    named in the text already, and are dropped without a note.

    Args:
        messages: The checked messages; each may carry "attachments": [path].
        size_of: path -> its size in bytes, or None when it is not a file.
        read: path -> its bytes, or None when it cannot be read.
        shown: Whether the model takes files at all.

    Returns:
        New message dicts; "attachments" is kept only where files are shown.
    """
    def media_of(path):
        name = path.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
        return name, MEDIA.get("." + name.rsplit(".", 1)[-1].lower()) if "." in name else None

    sizes = {}
    for m in messages:                                   # each file that could be shown, oldest first
        for path in m.get("attachments") or []:
            if shown and media_of(path)[1] and path not in sizes:
                sizes[path] = size_of(path)
    fit = [p for p, n in sizes.items() if n is not None and n <= (IMAGE_BYTES if media_of(p)[1].startswith("image/")
                                                                    else SHOWN_BYTES)]
    old = set(fit[:max(0, -(-(len(fit) - SHOWN_MOST) // SHOWN_STEP) * SHOWN_STEP)])
    out, total = [dict(m) for m in messages], 0
    for m in reversed(out):
        files, notes = [], []
        for path in m.pop("attachments", None) or []:
            name, media = media_of(path)
            if not media:
                continue
            size = sizes.get(path) if shown else 0
            cap = IMAGE_BYTES if media.startswith("image/") else SHOWN_BYTES
            why = ("the model in use takes no files" if not shown else "it is gone" if size is None
                   else f"it is too large ({size / 1e6:.1f} MB)" if size > cap
                   else "more files are shown already" if path in old or total + size > SHOWN_BYTES else "")
            data = None if why else read(path)
            if data is None:
                notes.append(f"[not shown to you: {name}; {why or 'it is gone'}]")
                continue
            files.append({"name": name, "media_type": media, "data": base64.b64encode(data).decode("ascii")})
            total += size
        if files:
            m["attachments"] = files
        if notes:
            m["content"] = (m["content"] + "\n" + "\n".join(notes)).strip()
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
        profiles: The profiles setting, name -> {"backend", "provider"?, "model", "base_url"?, "params"}.
        name: The profile asked for, or "" for the default.
        default_name: The default profile's name ("" when there is none).

    Returns:
        (name, profile) with backend, provider, model, base_url and params filled in
        (provider and base_url "" when the profile gives none).

    Raises:
        BadRequest: when no such profile exists or it names no backend.
    """
    name = name or default_name
    if not name and not profiles:
        raise BadRequest("no model is set up yet: add one on the Models page (/llm/models), or with /config llm.profiles")
    if not isinstance(profiles, dict) or name not in profiles:
        known = ", ".join(sorted(profiles)) if isinstance(profiles, dict) and profiles else "none"
        raise BadRequest(f"no profile {name!r}; the profiles are: {known}")
    p = profiles[name]
    if not isinstance(p, dict) or not isinstance(p.get("backend"), str) or not p["backend"]:
        raise BadRequest(f"profile {name!r} names no backend")
    params = p.get("params") or {}
    if not isinstance(params, dict):
        raise BadRequest(f"profile {name!r}: params must be a dict")
    return name, {"backend": p["backend"], "provider": str(p.get("provider") or ""), "model": str(p.get("model", "")),
                  "base_url": str(p.get("base_url") or ""), "params": params}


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
        self.reasoning = []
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
        if kind == "reasoning":
            delta = event.get("delta", "")
            if not isinstance(delta, str):
                raise BadRequest("a reasoning event's delta must be text")
            self.reasoning.append(delta)
            self.count += 1
            return [{"type": "reasoning", "delta": delta}]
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
        reasoning = event.get("reasoning") if isinstance(event.get("reasoning"), str) else "".join(self.reasoning)
        stop = event.get("stop") if event.get("stop") in STOPS else ("tool_calls" if calls else "end")
        done = {"type": "done", "text": text, "reasoning": reasoning, "tool_calls": calls, "usage": dict(self.usage),
                "model": str(event.get("model") or self.model), "stop": stop}
        if event.get("replay"):
            done["replay"] = event["replay"]        # the backend's own state, handed back on the assistant message
        return done

    def finish(self):
        """The closing "done" event if the backend did not send one."""
        if self.done:
            return []
        self.done = True
        return [self._done()]


WAIT = re.compile(r"try again in (\d+(?:\.\d+)?) s")
MAX_WAIT = 30                                  # seconds, at most, before retrying a rate-limited request


def wait_for(message):
    """The seconds a rate-limited failure asks us to wait ("try again in N s"), at most MAX_WAIT.

    Args:
        message: The failure's message.

    Returns:
        The seconds to sleep, 0 when the message names none.
    """
    found = WAIT.search(message or "")
    return min(float(found.group(1)), MAX_WAIT) if found else 0
