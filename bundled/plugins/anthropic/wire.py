"""Anthropic Messages API wire format: building a request, reading its stream.

Pure: no SDK. The router hands over OpenAI-style messages; to_anthropic turns
them into Anthropic's (system apart, tool calls as tool_use blocks, tool
answers as tool_result blocks in a user message, same-role neighbours merged, a message's files as
image and document blocks: a tool's images inside its tool_result, its PDFs after the answers)
and marks two cache breakpoints: the system prompt (with the tools before it; kept an hour) and the
last message's last block (five minutes), so the whole prefix is reused on the next step. The longer
one comes first, as the API requires. Every assistant message's signed thinking (its "replay") goes back
as it came, and in its place among the text and the tool calls, so what was sent before is sent again byte for byte. A profile's reasoning_effort asks for
adaptive thinking at that effort (output_config), with its summary shown; without one the model thinks as it does by default. A Reader turns the SSE
stream into the shared events:

    {"type": "text", "delta"}, {"type": "reasoning", "delta"},
    {"type": "tool_call", "id", "name", "args"},
    {"type": "done", "text", "reasoning", "tool_calls", "usage", "model", "stop"}
"""

import json

EPHEMERAL = {"type": "ephemeral"}                    # the conversation's tail: 5 minutes, refreshed by every step
LASTING = {"type": "ephemeral", "ttl": "1h"}         # tools + system, shared by every conversation: an hour, so a
                                                     # chat woken after a long task still finds them (2x to write, rarely)
STOPS = {"end_turn": "end", "stop_sequence": "end", "tool_use": "tool_calls", "max_tokens": "max_tokens",
         "model_context_window_exceeded": "max_tokens", "pause_turn": "end", "refusal": "end"}   # cut, like max_tokens
REFUSED = "[The model declined to answer this.]"   # added to a refused reply, so it never ends in silence
ERRORS = {"authentication_error": ("auth", False), "permission_error": ("auth", False),
          "rate_limit_error": ("rate_limited", True), "overloaded_error": ("unavailable", True),
          "api_error": ("unavailable", True), "invalid_request_error": ("bad_request", False),
          "not_found_error": ("bad_request", False), "request_too_large": ("context_limit", False)}


def to_anthropic(messages):
    """Split the router's messages into Anthropic's system text and message list.

    Args:
        messages: [{"role": "system"|"user"|"assistant"|"tool", "content", "tool_calls"?, "tool_call_id"?,
            "replay"?, "attachments"?: [{"name", "media_type", "data"}]}].

    Returns:
        (system, messages): the system messages' text joined, and the rest as
        [{"role": "user"|"assistant", "content": [blocks]}] with same-role neighbours merged.
    """
    system, out = [], []
    for m in messages:
        role, text = m["role"], m.get("content") or ""
        if role == "system":
            if text:
                system.append(text)
            continue
        blocks, shown, after = [], [], []          # the files shown: in the message, or after a tool's answers
        for f in m.get("attachments") or []:
            if f["media_type"].startswith("image/"):
                shown.append({"type": "image", "source": {"type": "base64", "media_type": f["media_type"],
                                                          "data": f["data"]}})
            elif f["media_type"] == "application/pdf":
                (after if role == "tool" else shown).append(
                    {"type": "document", "source": {"type": "base64", "media_type": f["media_type"], "data": f["data"]}})
            else:
                text = (text + f"\n[not shown to you: {f['name']}; Anthropic's models take no {f['media_type']}]").strip()
        if role == "tool":
            role = "user"
            blocks.append({"type": "tool_result", "tool_use_id": str(m.get("tool_call_id", "")),
                           "content": [{"type": "text", "text": text or "(no output)"}] + shown if shown else text})
            if m.get("is_error"):
                blocks[-1]["is_error"] = True
            blocks.extend(after)
        else:
            blocks.extend(shown)
            calls = {}
            if role == "assistant":
                for c in m.get("tool_calls") or []:
                    fn = c.get("function") if isinstance(c.get("function"), dict) else None
                    args = c.get("args") or {}
                    if fn:                                              # an OpenAI-form call
                        try:
                            args = json.loads(fn.get("arguments") or "{}")
                        except ValueError:
                            args = {}
                    calls[str(c.get("id", ""))] = {"type": "tool_use", "id": str(c.get("id", "")),
                                                   "name": str(fn["name"] if fn else c.get("name", "")), "input": args}
            kept = m.get("replay") if isinstance(m.get("replay"), dict) else {}
            for b in kept.get("anthropic_thinking") or []:             # signed thinking as it came, the rest in its place
                if b.get("type") == "text":
                    said, text = text[:b["length"]], text[b["length"]:]
                    if said.strip():                                   # the API refuses text that is only spaces
                        blocks.append({"type": "text", "text": said})
                elif b.get("type") == "tool_use":
                    blocks.extend([calls.pop(b["id"])] if b["id"] in calls else [])
                else:
                    blocks.append(dict(b))
            if text:
                blocks.append({"type": "text", "text": text})
            blocks.extend(calls.values())
        if not blocks:
            continue
        if out and out[-1]["role"] == role:
            out[-1]["content"].extend(blocks)
        else:
            out.append({"role": role, "content": blocks})
    for m in out:                       # tool answers lead their message: a file shown after one goes after them all
        m["content"].sort(key=lambda b: b["type"] != "tool_result")
    return "\n\n".join(system), out


def build_body(request, default_max_tokens=64000):
    """The JSON body of one streamed Messages request, with two cache breakpoints.

    Args:
        request: {"model", "messages", "tools", "params"} from the router.
        default_max_tokens: max_tokens when params has no max_output_tokens (Anthropic requires one).

    Returns:
        The body dict.
    """
    params = request.get("params") or {}
    system, messages = to_anthropic(request.get("messages") or [])
    if messages:
        last = messages[-1]["content"][-1]
        last["cache_control"] = dict(EPHEMERAL)
    body = {"model": request.get("model", ""), "messages": messages, "stream": True,
            "max_tokens": int(params.get("max_output_tokens") or default_max_tokens)}
    if system:
        body["system"] = [{"type": "text", "text": system, "cache_control": dict(LASTING)}]
    tools = request.get("tools") or []
    if tools:
        body["tools"] = [{"name": t["name"], "description": t.get("description", ""),
                          "input_schema": t.get("parameters") or {"type": "object", "properties": {}}} for t in tools]
    if params.get("reasoning_effort"):
        body["thinking"] = {"type": "adaptive", "display": "summarized"}   # current models omit it unless asked:
                                                                          # the person's reasoning view would be empty
        body["output_config"] = {"effort": params["reasoning_effort"]}
    for key in ("temperature", "top_p"):        # current models refuse both: sent only when the profile sets them
        if params.get(key) is not None:
            body[key] = params[key]
    stop = params.get("stop")
    if stop:
        body["stop_sequences"] = [stop] if isinstance(stop, str) else list(stop)
    extra = params.get("extra") or {}
    if isinstance(extra, dict):
        body.update(extra)
    return body


UNBOUND = "bound to a different conversation"          # in the 400 for thinking whose request has changed since


def drop_unbound(body, headers):
    """Ask the API to drop the signed thinking that no longer fits instead of refusing the request. Thinking is
    signed for the tools, system text and messages before it, so a plugin loaded or unloaded mid-chat changes what
    earlier thinking stood on, and every later request would be refused. Changes both in place."""
    headers["anthropic-beta"] = "thinking-binding-controls-2026-08-01"
    body["thinking"] = {**(body.get("thinking") or {"type": "adaptive"}),
                        "block_binding": {"prefix_mismatch_behavior": "drop_block"}}


class StreamError(Exception):
    """The server sent an error event inside the stream: args (code, retryable, message)."""


class Reader:
    """Reads a Messages SSE stream, line by line, into events.

    Usage:
        reader = Reader(model)
        for line in lines:
            yield from reader.line(line)
        yield from reader.finish()
    """

    def __init__(self, model):
        self.model = model
        self.text, self.reasoning, self.calls = [], [], []
        self.blocks = {}                          # index -> the open block {"type", "id", "name", "json"}
        self.thinking = []                        # the signed thinking blocks, as the API wants them back, and where the
                                                  # rest came among them: {"type": "text", "length"}, {"type": "tool_use", "id"}
        self.usage = {"input_tokens": 0, "output_tokens": 0, "cached_tokens": 0, "cache_write_tokens": 0}
        self.stop = "end"
        self.ended = self.refused = False         # message_stop (or a stop reason) came: the reply is whole

    def line(self, line):
        """Take one line of the stream; returns the events it makes."""
        line = line.strip()
        if not line.startswith("data:"):
            return []                              # "event: ..." lines repeat the data's type
        try:
            data = json.loads(line[5:].strip())
        except ValueError:
            return []
        if not isinstance(data, dict):
            return []
        kind = data.get("type")
        if kind == "message_start":
            msg = data.get("message") or {}
            self.model = msg.get("model") or self.model
            self._usage(msg.get("usage") or {})
        elif kind == "content_block_start":
            block = data.get("content_block") or {}
            self.blocks[data.get("index", 0)] = {"type": block.get("type"), "id": block.get("id", ""),
                                                 "name": block.get("name", ""), "json": "", "thinking": "",
                                                 "signature": "", "data": block.get("data", "")}
            if block.get("type") == "text":
                self.thinking.append({"type": "text", "length": len(block.get("text") or "")})
            if block.get("type") == "text" and block.get("text"):
                self.text.append(block["text"])
                return [{"type": "text", "delta": block["text"]}]
        elif kind == "content_block_delta":
            delta = data.get("delta") or {}
            dt = delta.get("type")
            if dt == "text_delta" and delta.get("text"):
                self.text.append(delta["text"])
                if self.thinking and self.thinking[-1]["type"] == "text":
                    self.thinking[-1]["length"] += len(delta["text"])
                return [{"type": "text", "delta": delta["text"]}]
            if dt == "signature_delta" and data.get("index", 0) in self.blocks:
                self.blocks[data.get("index", 0)]["signature"] += delta.get("signature") or ""
            if dt == "thinking_delta" and delta.get("thinking"):
                if data.get("index", 0) in self.blocks:
                    self.blocks[data.get("index", 0)]["thinking"] += delta["thinking"]
                self.reasoning.append(delta["thinking"])
                return [{"type": "reasoning", "delta": delta["thinking"]}]
            if dt == "input_json_delta":
                self.blocks.setdefault(data.get("index", 0), {"type": "tool_use", "id": "", "name": "", "json": ""})
                self.blocks[data.get("index", 0)]["json"] += delta.get("partial_json") or ""
        elif kind == "content_block_stop":
            block = self.blocks.pop(data.get("index", 0), None)
            if block and block["type"] == "thinking":
                self.thinking.append({"type": "thinking", "thinking": block["thinking"], "signature": block["signature"]})
            if block and block["type"] == "redacted_thinking":
                self.thinking.append({"type": "redacted_thinking", "data": block["data"]})
            if block and block["type"] == "tool_use":
                try:
                    args = json.loads(block["json"]) if block["json"].strip() else {}
                except ValueError:
                    args = {"_unparsed": block["json"]}
                call = {"id": block["id"] or f"call_{len(self.calls) + 1}", "name": block["name"],
                        "args": args if isinstance(args, dict) else {"value": args}}
                self.calls.append(call)
                self.thinking.append({"type": "tool_use", "id": call["id"]})
                return [dict(call, type="tool_call")]
        elif kind == "message_delta":
            reason = (data.get("delta") or {}).get("stop_reason")
            if reason:
                self.stop, self.ended, self.refused = STOPS.get(reason, "end"), True, reason == "refusal"
            self._usage(data.get("usage") or {})
        elif kind == "message_stop":
            self.ended = True
        elif kind == "error":
            err = data.get("error") or {}
            code, retry = ERRORS.get(err.get("type"), ("unavailable", True))
            msg = str(err.get("message") or err.get("type") or "error")
            if code == "bad_request" and "context" in msg.lower():
                code = "context_limit"
            raise StreamError(code, retry, msg)
        return []

    def _usage(self, u):
        if "input_tokens" in u or "cache_read_input_tokens" in u:
            cached, written = int(u.get("cache_read_input_tokens") or 0), int(u.get("cache_creation_input_tokens") or 0)
            self.usage["input_tokens"] = int(u.get("input_tokens") or 0) + cached + written
            self.usage["cached_tokens"] = cached
            self.usage["cache_write_tokens"] = written
        if "output_tokens" in u:
            self.usage["output_tokens"] = int(u.get("output_tokens") or 0)

    def finish(self):
        """The closing "done" event; "replay" holds the signed thinking blocks and the order they came in, when there are any. A stream that ended
        without message_stop or a stop reason was cut (a connection closed early): StreamError, never a whole reply."""
        if not self.ended:
            raise StreamError("unavailable", True, "the reply ended before its end: the connection was cut")
        out = []
        if self.refused:
            out.append({"type": "text", "delta": ("\n\n" if self.text else "") + REFUSED})
            self.text.append(out[0]["delta"])
        done = {"type": "done", "text": "".join(self.text), "reasoning": "".join(self.reasoning),
                "tool_calls": list(self.calls), "usage": dict(self.usage), "model": self.model,
                "stop": self.stop}
        if any("thinking" in b["type"] for b in self.thinking):
            done["replay"] = {"anthropic_thinking": list(self.thinking)}
        return out + [done]


def classify(status, message):
    """The shared error code for an HTTP status and the error text.

    Args:
        status: The HTTP status.
        message: The error message.

    Returns:
        (code, retryable).
    """
    low = (message or "").lower()
    if status in (401, 403):
        return "auth", False
    if status == 429:
        return "rate_limited", True
    if status in (400, 413) and ("context" in low or "too long" in low):
        return "context_limit", False
    if 400 <= status < 500:
        return "bad_request", False
    if status == 529:
        return "unavailable", True
    return "unavailable", True


def error_text(lines):
    """The error message from an error reply's body lines."""
    raw = "".join(lines).strip()
    try:
        data = json.loads(raw)
    except ValueError:
        return raw[:300]
    err = data.get("error") if isinstance(data, dict) else None
    if isinstance(err, dict) and err.get("message"):
        return str(err["message"])[:300]
    return raw[:300]
