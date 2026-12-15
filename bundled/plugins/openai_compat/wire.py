"""OpenAI chat-completions wire format: building a request, reading its stream.

Pure: no SDK. plugin.py sends what build_body makes and feeds each streamed
line to a Reader, which turns the provider's chunks into the shared events:

    {"type": "text", "delta"}, {"type": "reasoning", "delta"},
    {"type": "tool_call", "id", "name", "args"},
    {"type": "done", "text", "reasoning", "tool_calls", "usage", "model", "stop"}
"""

import json

STOPS = {"stop": "end", "tool_calls": "tool_calls", "function_call": "tool_calls", "length": "max_tokens"}
FILTERED = "[The provider's content filter stopped this reply.]"   # added to a filtered reply, so it never ends in silence


REPLAYS_REASONING = ("deepseek",)     # presets that want an assistant's reasoning back within a run of tool calls


def wire_messages(messages, preset=""):
    """Turn the router's messages into chat-completions messages.

    Args:
        messages: [{"role", "content", "tool_calls"?: [{"id", "name", "args"}], "tool_call_id"?,
            "attachments"?: [{"name", "media_type", "data"}]}].

    Returns:
        The messages with tool calls in the {"id", "type": "function", "function": {...}} form, and a
        message's files as content parts after its text (file_part). A tool message takes text only, so
        the files tool answers showed go in one user message after the last of them.
    """
    out, held = [], []                   # held: the files tool answers showed, for a user message after them all
    for m in messages:
        if held and m["role"] != "tool":
            out.append({"role": "user", "content": [{"type": "text", "text": "[the files the tools above showed]"}]
                        + held})
            held = []
        w = {"role": m["role"], "content": m.get("content") or ""}
        parts = [file_part(f) for f in m.get("attachments") or []]
        if m["role"] == "tool":
            w["tool_call_id"] = m.get("tool_call_id", "")
            held += parts
        elif parts:
            w["content"] = ([{"type": "text", "text": w["content"]}] if w["content"] else []) + parts
        calls = m.get("tool_calls") or []
        if m["role"] == "assistant" and calls:
            w["tool_calls"] = [wire_call(c) for c in calls]
            replay = m.get("replay") if isinstance(m.get("replay"), dict) else {}
            if preset in REPLAYS_REASONING and isinstance(replay.get("reasoning_content"), str):
                w["reasoning_content"] = replay["reasoning_content"]     # thinking mode with tools needs it back
            if not w["content"]:
                w["content"] = None
        out.append(w)
    if held:
        out.append({"role": "user", "content": [{"type": "text", "text": "[the files the tools above showed]"}] + held})
    return out


def file_part(f):
    """One file shown to the model, {name, media_type, data (base64)}, as a content part: an image as a data URL,
    audio as input_audio, anything else (a PDF) as a file."""
    url = f"data:{f['media_type']};base64,{f['data']}"
    if f["media_type"].startswith("image/"):
        return {"type": "image_url", "image_url": {"url": url}}
    if f["media_type"].startswith("audio/"):
        return {"type": "input_audio", "input_audio": {"data": f["data"],
                                                       "format": "mp3" if f["media_type"] == "audio/mpeg" else "wav"}}
    return {"type": "file", "file": {"filename": f["name"], "file_data": url}}


def wire_call(call):
    """One tool call in the wire form (a call already in that form is kept)."""
    if isinstance(call.get("function"), dict):
        return call
    return {"id": str(call.get("id", "")), "type": "function",
            "function": {"name": str(call.get("name", "")),
                         "arguments": json.dumps(call.get("args") or {}, ensure_ascii=False)}}


def build_body(request, preset):
    """The JSON body of one streamed chat-completions request.

    Args:
        request: {"model", "messages", "tools", "params"} from the router.
        preset: The preset's name; "openai" takes max_completion_tokens instead of max_tokens.

    Returns:
        The body dict.
    """
    params = request.get("params") or {}
    body = {"model": request.get("model", ""), "messages": wire_messages(request.get("messages") or [], preset),
            "stream": True, "stream_options": {"include_usage": True}}
    tools = request.get("tools") or []
    if tools:
        body["tools"] = [{"type": "function", "function": {"name": t["name"], "description": t.get("description", ""),
                                                           "parameters": t.get("parameters") or {"type": "object", "properties": {}}}}
                         for t in tools]
    for key in ("temperature", "top_p", "stop", "reasoning_effort"):
        if params.get(key) not in (None, "", []):
            body[key] = params[key]
    if params.get("max_output_tokens"):
        body["max_completion_tokens" if preset == "openai" else "max_tokens"] = params["max_output_tokens"]
    extra = params.get("extra") or {}
    if isinstance(extra, dict):
        body.update(extra)
    return body


class Reader:
    """Reads a chat-completions SSE stream, line by line, into events.

    Usage:
        reader = Reader(model)
        for line in lines:
            yield from reader.line(line)
        yield from reader.finish()
    """

    def __init__(self, model):
        self.model = model
        self.text, self.reasoning = [], []
        self.calls = {}                           # index -> {"id", "name", "args": str}
        self.usage = {"input_tokens": 0, "output_tokens": 0, "cached_tokens": 0}
        self.stop = "end"
        self.ended = self.filtered = False      # [DONE] or a finish_reason came: the reply is whole

    def line(self, line):
        """Take one line of the stream; returns the events it makes."""
        line = line.strip()
        if not line.startswith("data:"):
            return []
        data = line[5:].strip()
        if data == "[DONE]":
            self.ended = True
            return []
        try:
            chunk = json.loads(data)
        except ValueError:
            return []
        if not isinstance(chunk, dict):
            return []
        if chunk.get("error"):
            raise StreamError(chunk["error"])          # plugin.py maps it like an HTTP error
        self.model = chunk.get("model") or self.model
        if isinstance(chunk.get("usage"), dict):
            self._usage(chunk["usage"])
        out = []
        for choice in chunk.get("choices") or []:
            delta = choice.get("delta") or {}
            thought = delta.get("reasoning_content") or delta.get("reasoning")
            if isinstance(thought, str) and thought:
                self.reasoning.append(thought)
                out.append({"type": "reasoning", "delta": thought})
            if isinstance(delta.get("content"), str) and delta["content"]:
                self.text.append(delta["content"])
                out.append({"type": "text", "delta": delta["content"]})
            for tc in delta.get("tool_calls") or []:
                slot = self.calls.setdefault(tc.get("index", len(self.calls)), {"id": "", "name": "", "args": ""})
                fn = tc.get("function") or {}
                slot["id"] = tc.get("id") or slot["id"]
                if fn.get("name") and fn["name"] != slot["name"]:   # some providers repeat the whole name in each chunk
                    slot["name"] += fn["name"]
                slot["args"] += fn.get("arguments") or ""
            if choice.get("finish_reason"):
                self.stop, self.ended = STOPS.get(choice["finish_reason"], "end"), True
                self.filtered = choice["finish_reason"] == "content_filter"
        return out

    def _usage(self, u):
        details = u.get("prompt_tokens_details") or {}
        cached = details.get("cached_tokens") or u.get("prompt_cache_hit_tokens") or 0
        self.usage = {"input_tokens": int(u.get("prompt_tokens") or 0),
                      "output_tokens": int(u.get("completion_tokens") or 0),
                      "cached_tokens": int(cached)}

    def finish(self):
        """The assembled tool calls, then the closing "done" event. A stream with neither [DONE] nor a finish_reason
        was cut (a connection closed early): StreamError, never a whole reply."""
        if not self.ended:
            raise StreamError({"message": "the reply ended before its end: the connection was cut", "code": 503})
        out = []
        if self.filtered:
            out.append({"type": "text", "delta": ("\n\n" if self.text else "") + FILTERED})
            self.text.append(out[0]["delta"])
        calls = []
        for i, slot in enumerate(self.calls[k] for k in sorted(self.calls)):
            try:
                args = json.loads(slot["args"]) if slot["args"].strip() else {}
            except ValueError:
                args = {"_unparsed": slot["args"]}
            if not isinstance(args, dict):
                args = {"value": args}
            calls.append({"id": slot["id"] or f"call_{i + 1}", "name": slot["name"], "args": args})
        out += [dict(c, type="tool_call") for c in calls]
        stop = "tool_calls" if calls and self.stop == "end" else self.stop
        out.append({"type": "done", "text": "".join(self.text), "reasoning": "".join(self.reasoning),
                    "tool_calls": calls, "usage": dict(self.usage), "model": self.model, "stop": stop})
        if calls and self.reasoning:              # kept for the step after the calls (wire_messages sends it back)
            out[-1]["replay"] = {"reasoning_content": "".join(self.reasoning)}
        return out


class StreamError(Exception):
    """The provider sent an error object inside the stream."""


def classify(status, message):
    """The shared error code for an HTTP status and the error text.

    Args:
        status: The HTTP status.
        message: The provider's error message.

    Returns:
        (code, retryable): "auth", "rate_limited", "context_limit", "bad_request" or "unavailable".
    """
    low = (message or "").lower()
    if status in (401, 403):
        return "auth", False
    if status == 429:
        return "rate_limited", True
    if status in (400, 413, 422) and "context" in low:
        return "context_limit", False
    if 400 <= status < 500:
        return "bad_request", False
    return "unavailable", True


def error_text(lines):
    """The provider's error message from an error reply's body lines (JSON or plain)."""
    raw = "".join(lines).strip()
    try:
        data = json.loads(raw)
    except ValueError:
        return raw[:300]
    err = data.get("error") if isinstance(data, dict) else None
    if isinstance(err, dict):
        return str(err.get("message") or err)[:300]
    if isinstance(err, str):
        return err[:300]
    if isinstance(data, dict) and data.get("message"):
        return str(data["message"])[:300]
    return raw[:300]


def context_of(row):
    """The context length in a /models listing row, or 0 when it gives none."""
    for key in ("context_length", "context_window", "max_model_len", "max_context_length"):
        v = row.get(key)
        if isinstance(v, int) and not isinstance(v, bool) and v > 0:
            return v
    top = row.get("top_provider")
    if isinstance(top, dict) and isinstance(top.get("context_length"), int):
        return top["context_length"]
    return 0
