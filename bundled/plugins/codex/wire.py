"""The Codex Responses wire format: building a request, reading its stream, and the account's listings.

Pure: no SDK. The endpoint is ChatGPT's private one for Codex (chatgpt.com/backend-api/codex/responses), which
speaks OpenAI's Responses API with a few rules of its own: the reply always streams, nothing is stored on
the server (store: false), and temperature, top_p, max_output_tokens and stop are refused, so a profile's
values for them are left out. A profile's reasoning_effort is sent, and so is its extra, as it is.

build_body turns the router's messages into the Responses input: the system messages become instructions,
an assistant's tool calls become function_call items, a tool's answer a function_call_output. Nothing is
kept on the server, so the model's reasoning goes back by hand: a reply's reasoning items (encrypted, as
the server gave them) are its "replay", and they go back before that reply's text and calls, as they came,
less their ids, which point at nothing that is kept. A Reader turns the SSE stream into the shared events:

    {"type": "text", "delta"}, {"type": "reasoning", "delta"},
    {"type": "tool_call", "id", "name", "args"},
    {"type": "done", "text", "reasoning", "tool_calls", "usage", "model", "stop", "replay"?}
"""

import json
import time

FILTERED = "[The provider's content filter stopped this reply.]"   # added to a filtered reply, so it never ends in silence
REPLAY = "codex_reasoning"                                        # the replay's key: the reasoning items, as they came


# --- the request ----------------------------------------------------------------------------------

def file_part(f):
    """One file shown to the model, {name, media_type, data (base64)}, as an input part; None for one the
    endpoint takes no part for (audio)."""
    url = f"data:{f['media_type']};base64,{f['data']}"
    if f["media_type"].startswith("image/"):
        return {"type": "input_image", "image_url": url, "detail": "auto"}
    if f["media_type"] == "application/pdf":
        return {"type": "input_file", "filename": f["name"], "file_data": url}
    return None


def user_item(text, files):
    """A user message: its text, then its files; the ones that cannot be shown are named in the text."""
    parts = []
    for f in files:
        part = file_part(f)
        if part:
            parts.append(part)
        else:
            text = (text + f"\n[not shown to you: {f['name']}; Codex takes no {f['media_type']}]").strip()
    return {"type": "message", "role": "user", "content": ([{"type": "input_text", "text": text}] if text else []) + parts}


def args_of(call):
    """A tool call's arguments as the JSON text the endpoint wants (a call already in OpenAI's form is kept)."""
    fn = call.get("function") if isinstance(call.get("function"), dict) else None
    if fn:
        return str(fn.get("arguments") or "{}")
    return json.dumps(call.get("args") or {}, ensure_ascii=False)


def to_input(messages):
    """Split the router's messages into the instructions and the Responses input.

    Args:
        messages: [{"role": "system"|"user"|"assistant"|"tool", "content", "tool_calls"?, "tool_call_id"?,
            "replay"?, "attachments"?: [{"name", "media_type", "data"}]}].

    Returns:
        (instructions, items). A tool's answer takes text only, so the files tools showed go in one user
        message after the last of their answers.
    """
    instructions, items, held = [], [], []      # held: the files tool answers showed, for a user message after them
    for m in messages:
        role, text = m["role"], m.get("content") or ""
        if held and role != "tool":
            items.append(user_item("[the files the tools above showed]", held))
            held = []
        if role == "system":
            if text:
                instructions.append(text)
        elif role == "tool":
            items.append({"type": "function_call_output", "call_id": str(m.get("tool_call_id") or ""),
                          "output": text or "(no output)"})
            held += m.get("attachments") or []
        elif role == "user":
            items.append(user_item(text, m.get("attachments") or []))
        else:
            replay = m.get("replay") if isinstance(m.get("replay"), dict) else {}
            items += [{k: v for k, v in r.items() if k != "id"} for r in replay.get(REPLAY) or [] if isinstance(r, dict)]
            if text:
                items.append({"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}]})
            for c in m.get("tool_calls") or []:
                fn = c.get("function") if isinstance(c.get("function"), dict) else {}
                items.append({"type": "function_call", "call_id": str(c.get("id") or ""),
                              "name": str(fn.get("name") or c.get("name") or ""), "arguments": args_of(c)})
    if held:
        items.append(user_item("[the files the tools above showed]", held))
    return "\n\n".join(instructions), items


def build_body(request, cache_key=""):
    """The JSON body of one streamed Codex request.

    Args:
        request: {"model", "messages", "tools", "params"} from the router.
        cache_key: What the provider's prompt cache is kept under (the conversation); "" for none.

    Returns:
        The body dict.
    """
    params = request.get("params") or {}
    instructions, items = to_input(request.get("messages") or [])
    body = {"model": request.get("model", ""), "instructions": instructions, "input": items,
            "stream": True, "store": False, "include": ["reasoning.encrypted_content"],
            "reasoning": {"summary": "auto"}}
    if params.get("reasoning_effort"):
        body["reasoning"]["effort"] = params["reasoning_effort"]
    tools = request.get("tools") or []
    if tools:
        body["tools"] = [{"type": "function", "name": t["name"], "description": t.get("description", ""),
                          "parameters": t.get("parameters") or {"type": "object", "properties": {}}, "strict": False}
                         for t in tools]
        body["tool_choice"] = "auto"
        body["parallel_tool_calls"] = True
    if cache_key:
        body["prompt_cache_key"] = cache_key
    extra = params.get("extra") or {}
    if isinstance(extra, dict):
        body.update(extra)
    body["stream"], body["store"] = True, False    # the endpoint takes nothing else, whatever extra says
    return body


# --- the stream ---------------------------------------------------------------------------------

class StreamError(Exception):
    """The server failed the reply inside the stream: args (code, retryable, message)."""


class Reader:
    """Reads a Responses SSE stream, line by line, into events.

    Usage:
        reader = Reader(model)
        for line in lines:
            yield from reader.line(line)
        yield from reader.finish()
    """

    def __init__(self, model):
        self.model = model
        self.text, self.reasoning = [], []
        self.calls = {}                           # output_index -> {"id", "name", "args": str}
        self.thinking = []                        # the reasoning items, as the endpoint wants them back
        self.part = None                          # (output_index, summary_index) of the summary being read
        self.usage = {"input_tokens": 0, "output_tokens": 0, "cached_tokens": 0}
        self.stop = "end"
        self.ended = self.filtered = False        # response.completed (or .incomplete) came: the reply is whole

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
        kind = data.get("type") or ""
        if kind == "response.output_text.delta" and data.get("delta"):
            self.text.append(data["delta"])
            return [{"type": "text", "delta": data["delta"]}]
        if kind == "response.reasoning_summary_text.delta" and data.get("delta"):
            at = (data.get("output_index"), data.get("summary_index"))
            delta = ("\n\n" if self.reasoning and at != self.part else "") + data["delta"]   # a new part: a paragraph
            self.part = at
            self.reasoning.append(delta)
            return [{"type": "reasoning", "delta": delta}]
        if kind == "response.function_call_arguments.delta":
            self._slot(data.get("output_index"))["args"] += data.get("delta") or ""
        elif kind in ("response.output_item.added", "response.output_item.done"):
            item = data.get("item") or {}
            if item.get("type") == "function_call":
                slot = self._slot(data.get("output_index"))
                slot["id"] = item.get("call_id") or slot["id"]
                slot["name"] = item.get("name") or slot["name"]
                if kind.endswith(".done") and isinstance(item.get("arguments"), str):
                    slot["args"] = item["arguments"]          # the whole of it: it wins over the pieces
            elif item.get("type") == "reasoning" and kind.endswith(".done") and item.get("encrypted_content"):
                self.thinking.append(dict(item))
        elif kind in ("response.created", "response.in_progress"):
            self.model = (data.get("response") or {}).get("model") or self.model
        elif kind in ("response.completed", "response.done", "response.incomplete"):
            response = data.get("response") or {}
            self.model = response.get("model") or self.model
            self._usage(response.get("usage") or {})
            self.ended = True
            reason = (response.get("incomplete_details") or {}).get("reason") or ""
            if kind == "response.incomplete":
                self.stop = "max_tokens" if reason == "max_output_tokens" else "end"
                self.filtered = reason == "content_filter"
        elif kind in ("response.failed", "error"):
            err = data.get("error") or (data.get("response") or {}).get("error") or data
            raise StreamError(*failure(500, err if isinstance(err, dict) else {"message": str(err)}))
        return []

    def _slot(self, index):
        key = index if isinstance(index, int) else len(self.calls)
        return self.calls.setdefault(key, {"id": "", "name": "", "args": ""})

    def _usage(self, u):
        if not isinstance(u, dict) or "input_tokens" not in u:
            return
        self.usage = {"input_tokens": int(u.get("input_tokens") or 0),     # all of it: the cached part is a share
                      "output_tokens": int(u.get("output_tokens") or 0),   # reasoning included
                      "cached_tokens": int((u.get("input_tokens_details") or {}).get("cached_tokens") or 0)}

    def finish(self):
        """The assembled tool calls, then the closing "done" event, whose "replay" holds the reasoning items when
        there are any. A stream that ended without response.completed was cut (a connection closed early):
        StreamError, never a whole reply."""
        if not self.ended:
            raise StreamError("unavailable", True, "the reply ended before its end: the connection was cut")
        out = []
        if self.filtered:
            out.append({"type": "text", "delta": ("\n\n" if self.text else "") + FILTERED})
            self.text.append(out[0]["delta"])
        calls = []
        for i, slot in enumerate(self.calls[k] for k in sorted(self.calls)):
            if not slot["name"]:
                continue
            try:
                args = json.loads(slot["args"]) if slot["args"].strip() else {}
            except ValueError:
                args = {"_unparsed": slot["args"]}
            calls.append({"id": slot["id"] or f"call_{i + 1}", "name": slot["name"],
                          "args": args if isinstance(args, dict) else {"value": args}})
        out += [dict(c, type="tool_call") for c in calls]
        stop = "tool_calls" if calls and self.stop == "end" else self.stop
        done = {"type": "done", "text": "".join(self.text), "reasoning": "".join(self.reasoning),
                "tool_calls": calls, "usage": dict(self.usage), "model": self.model, "stop": stop}
        if self.thinking:
            done["replay"] = {REPLAY: list(self.thinking)}
        return out + [done]


# --- errors -------------------------------------------------------------------------------------

def error_of(lines):
    """The error object of an error reply's body lines: {"message", "type"?, "code"?, "resets_at"?, ...}."""
    raw = "".join(lines).strip()
    try:
        data = json.loads(raw)
    except ValueError:
        return {"message": raw[:300]}
    err = data.get("error") if isinstance(data, dict) else None
    if isinstance(err, dict):
        return err
    if isinstance(data, dict) and (data.get("detail") or data.get("message")):
        return {"message": str(data.get("detail") or data.get("message"))}
    return {"message": str(err or raw)[:300]}


def failure(status, err, retry_after=""):
    """The shared error code for an HTTP status and the endpoint's error object.

    Args:
        status: The HTTP status (500 for an error inside the stream).
        err: The error object, as error_of gives it.
        retry_after: The Retry-After header, if any.

    Returns:
        (code, retryable, message). A plan's usage limit is rate_limited but not retryable: it lasts hours, and
        the message says when it resets.
    """
    kind = str(err.get("type") or err.get("code") or "")
    msg = str(err.get("message") or kind or f"HTTP {status}")[:300]
    low = f"{kind} {msg}".lower()
    if kind == "usage_limit_reached" or "usage limit" in low:
        resets = err.get("resets_at")
        if not isinstance(resets, (int, float)) and isinstance(err.get("resets_in_seconds"), (int, float)):
            resets = time.time() + err["resets_in_seconds"]
        when = f" (it resets {clock(resets)})" if isinstance(resets, (int, float)) else ""
        plan = str(err.get("plan_type") or "").replace("_", " ").title()
        return "rate_limited", False, f"the ChatGPT {plan + ' ' if plan else ''}plan's Codex usage limit is reached{when}"
    if status in (401, 403):
        return "auth", False, msg
    if "context_length" in low or "context window" in low:
        return "context_limit", False, msg
    if status == 429 or "rate_limit" in low:
        return "rate_limited", True, msg + (f" (try again in {retry_after} s)" if retry_after else "")
    if 400 <= status < 500:
        return "bad_request", False, msg
    return "unavailable", True, msg


def clock(at, now=None):
    """A time to come, as people read it: "at 14:05" today, else "on Mon Dec 21 at 14:05"."""
    now = time.time() if now is None else now
    day = time.strftime("%Y-%m-%d", time.localtime(at)) == time.strftime("%Y-%m-%d", time.localtime(now))
    return time.strftime("at %H:%M" if day else "on %a %b %d at %H:%M", time.localtime(at))


# --- the account's listings ---------------------------------------------------------------------------

def catalog_rows(body):
    """The models an account may use, from the endpoint's /models answer, in the endpoint's order.

    Returns:
        [{"id", "context", "provider": "codex", "label"}]; context is 0 when the listing gives none.
    """
    entries = body.get("models") if isinstance(body, dict) else None
    ranked, seen = [], set()
    for i, item in enumerate(entries if isinstance(entries, list) else []):
        slug = item.get("slug") if isinstance(item, dict) else None
        if not isinstance(slug, str) or not slug.strip() or str(item.get("visibility") or "").lower() in ("hide", "hidden"):
            continue
        rank = item.get("priority") if isinstance(item.get("priority"), (int, float)) else 10000
        window = item.get("context_window")
        ranked.append((rank, i, {"id": slug.strip(), "provider": "codex",
                                 "context": int(window) if isinstance(window, int) and window > 0 else 0,
                                 "label": str(item.get("display_name") or slug).strip()}))
    out = []
    for _, _, row in sorted(ranked, key=lambda r: (r[0], r[1])):
        if row["id"] not in seen:
            seen.add(row["id"])
            out.append(row)
    return out


def usage_lines(body, now=None):
    """The plan's limits, from the usage endpoint's answer, as lines for people: each window's share used and
    when it resets, then credits."""
    now = time.time() if now is None else now
    limits = body.get("rate_limit") or body.get("rate_limits") or {}
    lines = []
    for fallback, window in (("primary", limits.get("primary_window") or limits.get("primary")),
                             ("secondary", limits.get("secondary_window") or limits.get("secondary"))):
        if isinstance(window, dict):
            lines.append(window_line(window, fallback, now))
    for extra in body.get("additional_rate_limits") or []:
        window = ((extra.get("rate_limit") or {}).get("primary_window") or {}) if isinstance(extra, dict) else {}
        if isinstance(window, dict) and window:
            lines.append(window_line(window, str(extra.get("limit_name") or extra.get("metered_feature") or "other"), now))
    credits = body.get("credits") or {}
    if isinstance(credits, dict) and credits.get("unlimited") is True:
        lines.append("Credits: unlimited")
    elif isinstance(credits, dict) and credits.get("balance") is not None:
        lines.append(f"Credits: {credits['balance']}")
    if not lines:
        lines.append("OpenAI gave no limits for this account.")
    if limits.get("limit_reached"):
        lines.append("A limit is reached: Codex models refuse until it resets.")
    return lines


def window_line(window, fallback, now):
    """One limit window as a line: "5-hour: 12% used, resets at 16:40"."""
    seconds = window.get("limit_window_seconds")
    if seconds is None and isinstance(window.get("window_minutes"), (int, float)):
        seconds = window["window_minutes"] * 60
    seconds = float(seconds) if isinstance(seconds, (int, float)) else 0
    label = ("5-hour" if 4 * 3600 <= seconds <= 6 * 3600 else "Weekly" if 6 * 86400 <= seconds <= 8 * 86400
             else f"{seconds / 3600:g}-hour" if seconds else fallback.replace("_", " ").capitalize())
    used = window.get("used_percent")
    used = f"{float(used):g}% used" if isinstance(used, (int, float)) else "use not known"
    reset = window.get("reset_at") or window.get("resets_at")
    if not isinstance(reset, (int, float)) and isinstance(window.get("reset_after_seconds"), (int, float)):
        reset = now + window["reset_after_seconds"]
    return f"{label}: {used}" + (f", resets {clock(reset, now)}" if isinstance(reset, (int, float)) else "")
