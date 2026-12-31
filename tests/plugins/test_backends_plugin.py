"""The real backends (bundled/plugins/openai_compat, bundled/plugins/anthropic, bundled/plugins/codex) through
llm.chat, against a fake server on 127.0.0.1 that speaks all three wire formats: streamed text, a streamed
tool call, reasoning, usage, errors (401, 429, 400 context) and model listings. Nothing here
reaches the internet: every profile points its base_url at the fake server.

Plugin tests (see tests/README.md): each backend's main paths end to end, its key
in the request's headers.
"""
import base64
import importlib.util
import json
import textwrap
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from kernel import installs, paths, store
from kernel.dispatch import Dispatcher
from kernel.lifecycle import Lifecycle
from kernel.security import Chain
from kernel import Failed

from conftest import log_lines, only

BUNDLED = Path(__file__).resolve().parents[2] / "bundled" / "plugins"
SEEN = []                                      # (path, headers, body) of every request the server got

CLIENT = '''
    from kernel import Plugin, capability

    class P(Plugin):
        name = "client"
        requires = ["llm"]

        @capability("client")
        def chat(self, sdk, messages, tools=None, profile=""):
            return list(sdk.llm.chat(messages, tools=tools or [], profile=profile))

        @capability("client")
        def models(self, sdk):
            return sdk.models.models("llm")

        @capability("client")
        def use(self, sdk, profile):
            return sdk.models.use("llm", profile)
'''

TOOLS = [{"name": "tools__read_file", "description": "Read a file.",
          "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}]


# --- the fake server --------------------------------------------------------------------------

def sse(chunks):
    return [f"data: {json.dumps(c)}\n\n".encode() for c in chunks] + [b"data: [DONE]\n\n"]


def openai_reply(body):
    """The chunks an OpenAI-style server streams for the last user text."""
    text = last_user(body["messages"])
    model = body["model"]
    if body["messages"][-1]["role"] == "tool":
        text = "say got " + body["messages"][-1]["content"]
    chunks = []
    if "think" in text:
        chunks += [{"model": model, "choices": [{"index": 0, "delta": {"reasoning_content": piece}}]}
                   for piece in ("Let me ", "think.")]
    if "tool" in text:
        args = json.dumps({"path": "notes.txt"})
        chunks += [
            {"model": model, "choices": [{"index": 0, "delta": {"tool_calls": [
                {"index": 0, "id": "call_a", "type": "function", "function": {"name": "tools__read_file", "arguments": ""}}]}}]},
            {"model": model, "choices": [{"index": 0, "delta": {"tool_calls": [
                {"index": 0, "function": {"arguments": args[:9]}}]}}]},
            {"model": model, "choices": [{"index": 0, "delta": {"tool_calls": [
                {"index": 0, "function": {"arguments": args[9:]}}]}, "finish_reason": "tool_calls"}]},
        ]
    else:
        words = text.replace("say ", "", 1).split() if text.startswith("say ") else ["hello", "from", "openai"]
        chunks += [{"model": model, "choices": [{"index": 0, "delta": {"content": w if i == 0 else " " + w}}]}
                   for i, w in enumerate(words)]
        chunks.append({"model": model, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
    chunks.append({"model": model, "choices": [], "usage": {"prompt_tokens": 50, "completion_tokens": 7,
                                                             "prompt_tokens_details": {"cached_tokens": 32}}})
    return sse(chunks)


def anthropic_reply(body):
    """The events Anthropic's Messages API streams for the last user text."""
    last = body["messages"][-1]["content"][-1]
    text = last.get("text", "") if last["type"] == "text" else "say got " + last["content"]
    ev = [("message_start", {"type": "message_start", "message": {"model": body["model"], "usage": {
        "input_tokens": 10, "cache_read_input_tokens": 40, "cache_creation_input_tokens": 0, "output_tokens": 1}}})]
    i = 0
    if "think" in text:
        ev += [("content_block_start", {"type": "content_block_start", "index": i, "content_block": {"type": "thinking", "thinking": ""}}),
               ("content_block_delta", {"type": "content_block_delta", "index": i, "delta": {"type": "thinking_delta", "thinking": "Hmm, "}}),
               ("content_block_delta", {"type": "content_block_delta", "index": i, "delta": {"type": "thinking_delta", "thinking": "yes."}}),
               ("content_block_delta", {"type": "content_block_delta", "index": i, "delta": {"type": "signature_delta", "signature": "sig"}}),
               ("content_block_stop", {"type": "content_block_stop", "index": i})]
        i += 1
    if "tool" in text:
        ev += [("content_block_start", {"type": "content_block_start", "index": i, "content_block": {
                   "type": "tool_use", "id": "toolu_1", "name": "tools__read_file", "input": {}}}),
               ("content_block_delta", {"type": "content_block_delta", "index": i, "delta": {"type": "input_json_delta", "partial_json": '{"path": '}}),
               ("content_block_delta", {"type": "content_block_delta", "index": i, "delta": {"type": "input_json_delta", "partial_json": '"notes.txt"}'}}),
               ("content_block_stop", {"type": "content_block_stop", "index": i})]
        stop = "tool_use"
    else:
        words = text.replace("say ", "", 1).split() if text.startswith("say ") else ["hello", "from", "claude"]
        ev += [("content_block_start", {"type": "content_block_start", "index": i, "content_block": {"type": "text", "text": ""}})]
        ev += [("content_block_delta", {"type": "content_block_delta", "index": i, "delta": {"type": "text_delta", "text": w if j == 0 else " " + w}})
               for j, w in enumerate(words)]
        ev += [("content_block_stop", {"type": "content_block_stop", "index": i})]
        stop = "end_turn"
    ev += [("message_delta", {"type": "message_delta", "delta": {"stop_reason": stop}, "usage": {"output_tokens": 9}}),
           ("message_stop", {"type": "message_stop"})]
    return [f"event: {name}\ndata: {json.dumps(data)}\n\n".encode() for name, data in ev]


def codex_reply(body):
    """The events the Codex Responses endpoint streams for the last user text (or a tool's answer)."""
    last = body["input"][-1]
    text = "say got " + last["output"] if last["type"] == "function_call_output" else last["content"][-1]["text"]
    ev = [{"type": "response.created", "response": {"model": body["model"]}}]
    if "think" in text:
        item = {"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": "Hmm, yes."}],
                "encrypted_content": "enc-1"}
        ev += [{"type": "response.output_item.added", "output_index": 0, "item": {"type": "reasoning", "id": "rs_1"}},
               {"type": "response.reasoning_summary_text.delta", "output_index": 0, "summary_index": 0, "delta": "Hmm, "},
               {"type": "response.reasoning_summary_text.delta", "output_index": 0, "summary_index": 0, "delta": "yes."},
               {"type": "response.output_item.done", "output_index": 0, "item": item}]
    if "tool" in text:
        args = json.dumps({"path": "notes.txt"})
        call = {"type": "function_call", "id": "fc_1", "call_id": "call_x", "name": "tools__read_file"}
        ev += [{"type": "response.output_item.added", "output_index": 1, "item": dict(call, arguments="")},
               {"type": "response.function_call_arguments.delta", "output_index": 1, "delta": args[:9]},
               {"type": "response.function_call_arguments.delta", "output_index": 1, "delta": args[9:]},
               {"type": "response.output_item.done", "output_index": 1, "item": dict(call, arguments=args)}]
    else:
        words = text.split("say ", 1)[1].split() if "say " in text else ["hello", "from", "codex"]
        ev += [{"type": "response.output_text.delta", "output_index": 1, "delta": w if i == 0 else " " + w}
               for i, w in enumerate(words)]
    ev.append({"type": "response.completed", "response": {"model": body["model"], "usage": {
        "input_tokens": 50, "input_tokens_details": {"cached_tokens": 30}, "output_tokens": 9}}})
    return [f"event: {e['type']}\ndata: {json.dumps(e)}\n\n".encode() for e in ev]


def last_user(messages):
    for m in reversed(messages):
        if m["role"] == "user":
            return m["content"] if isinstance(m["content"], str) else m["content"][-1].get("text", "")
    return ""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, status, lines, headers=None, content_type="text/event-stream"):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        for line in lines:
            self.wfile.write(line)
            self.wfile.flush()

    def error(self, status, message, kind="error", headers=None):
        body = json.dumps({"type": "error", "error": {"type": kind, "message": message}}).encode()
        self.reply(status, [body], headers, "application/json")

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        path = urllib.parse.urlsplit(self.path).path
        SEEN.append((path, {k.lower(): v for k, v in self.headers.items()}, body))
        if path == "/codex/responses":
            last = body["input"][-1]
            text = last["content"][-1]["text"] if last.get("type") == "message" else ""
            if "fail401" in text:
                return self.reply(401, [b'{"detail": "Unauthorized"}'], content_type="application/json")
            if "faillimit" in text:
                return self.reply(429, [json.dumps({"error": {"type": "usage_limit_reached", "plan_type": "plus",
                    "message": "The usage limit has been reached", "resets_in_seconds": 3600}}).encode()],
                    content_type="application/json")
            if "failctx" in text:
                return self.reply(400, [json.dumps({"error": {"code": "context_length_exceeded",
                    "message": "Your input exceeds the context window of this model."}}).encode()],
                    content_type="application/json")
            return self.reply(200, codex_reply(body))
        anthropic = path.endswith("/v1/messages")
        text = last_user(body["messages"])
        if "fail401" in text:
            return self.error(401, "invalid x-api-key" if anthropic else "Incorrect API key provided",
                              "authentication_error")
        if "fail429" in text:
            return self.error(429, "Rate limit reached", "rate_limit_error", {"Retry-After": "1"})
        if "failctx" in text:
            return self.error(400, "prompt is too long: 300000 tokens > 200000 maximum" if anthropic
                              else "This model's maximum context length is 8192 tokens", "invalid_request_error")
        if anthropic and body["model"] == "claude-strict" and any(
                b["type"] == "thinking" for m in body["messages"] for b in m["content"]) \
                and "block_binding" not in body.get("thinking", {}):           # its request has changed since
            return self.error(400, "messages.1.content.0: Invalid `signature` in `thinking` block. The block is bound "
                              "to a different conversation. Remove the block.", "invalid_request_error")
        self.reply(200, anthropic_reply(body) if anthropic else openai_reply(body))

    def do_GET(self):
        parts = urllib.parse.urlsplit(self.path)
        SEEN.append((parts.path, {k.lower(): v for k, v in self.headers.items()}, None))
        if parts.path == "/v1/models" and self.headers.get("x-api-key"):      # Anthropic: two pages
            after = urllib.parse.parse_qs(parts.query).get("after_id", [""])[0]
            page = ({"data": [{"id": "claude-b", "display_name": "Claude B"}], "has_more": False, "last_id": "claude-b"}
                    if after == "claude-a" else
                    {"data": [{"id": "claude-a", "display_name": "Claude A"}], "has_more": True, "last_id": "claude-a"})
            return self.reply(200, [json.dumps(page).encode()], content_type="application/json")
        if parts.path == "/codex/models":
            listing = {"models": [{"slug": "gpt-hidden", "visibility": "hide", "priority": 0},
                                  {"slug": "gpt-test", "display_name": "GPT Test", "context_window": 272000, "priority": 1}]}
            return self.reply(200, [json.dumps(listing).encode()], content_type="application/json")
        if parts.path == "/v1/models":
            listing = {"object": "list", "data": [{"id": "big-model", "context_length": 131072},
                                                  {"id": "deepseek-chat"},
                                                  {"id": "odd-model"}]}
            return self.reply(200, [json.dumps(listing).encode()], content_type="application/json")
        self.reply(404, [b"no such page"], content_type="text/plain")


@pytest.fixture(scope="module")
def server():
    s = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{s.server_address[1]}"
    s.shutdown()


# --- Second Brain on a scratch data folder -------------------------------------------------------

def jwt(claims):
    """An unsigned JWT with these claims: what the codex plugin reads its expiry and account from."""
    part = base64.urlsafe_b64encode(json.dumps(claims).encode()).decode().rstrip("=")
    return f"e30.{part}.sig"


CODEX_TOKEN = jwt({"exp": 4102444800, "https://api.openai.com/auth": {"chatgpt_account_id": "acct-1",
                                                                       "chatgpt_plan_type": "plus"}})


def start(tmp_path, monkeypatch, settings):
    paths.relocate(tmp_path / "data")                         # the real bundled plugins load
    paths.ensure_layout()
    monkeypatch.setattr(installs, "PIP", lambda args: (0, ""))
    store.write("settings", {"kernel.approval_mode": "yolo", **settings})
    folder = paths.WORKSPACE.path / "plugins"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "client.py").write_text(textwrap.dedent(CLIENT))
    d = Dispatcher()
    life = Lifecycle(d)
    only("llm", "openai_compat", "anthropic", "codex")
    life.start()
    return life


@pytest.fixture
def life(tmp_path, logfile, monkeypatch, server):
    SEEN.clear()
    life = start(tmp_path, monkeypatch, {
        "openai_compat.secret_deepseek_key": "sk-deepseek-test",
        "openai_compat.secret_custom_key": "sk-custom-123",
        "openai_compat.custom_base_url": f"{server}/v1",
        "anthropic.secret_api_key": "sk-ant-456",
        "anthropic.base_url": server,
        "codex.secret_signin": {"access_token": CODEX_TOKEN},       # no refresh token: nothing reaches auth.openai.com
        "models.profiles": {"llm": {
            "default": {"backend": "mock", "model": "mock-small", "params": {}},
            "ds": {"backend": "openai_compat", "provider": "deepseek", "base_url": f"{server}/v1",
                   "model": "deepseek-chat", "params": {}},
            "oa": {"backend": "openai_compat", "provider": "custom", "model": "big-model",
                   "params": {"temperature": 0.2, "max_output_tokens": 500, "extra": {"seed": 7}}},
            "claude": {"backend": "anthropic", "model": "claude-a",
                       "params": {"max_output_tokens": 1000, "temperature": 0.5}},
            "claude_strict": {"backend": "anthropic", "model": "claude-strict", "params": {}},
            "claude_thinks": {"backend": "anthropic", "model": "claude-a", "params": {"reasoning_effort": "low"}},
            "local": {"backend": "openai_compat", "provider": "ollama", "base_url": f"{server}/v1", "model": "big-model",
                      "params": {}},
            "nokey": {"backend": "openai_compat", "provider": "groq", "base_url": f"{server}/v1", "model": "x",
                      "params": {}},
            "cx": {"backend": "codex", "base_url": f"{server}/codex", "model": "gpt-test",
                   "params": {"reasoning_effort": "low", "temperature": 0.3}},
        }},
    })
    yield life
    life.stop()
    life.dispatcher.close()


def call(life, method, *args, **kwargs):
    return life.dispatcher.dispatch(Chain("user"), method, list(args), kwargs)


def user(text):
    return [{"role": "system", "content": "be brief"}, {"role": "user", "content": text}]


def failure(life, *args, **kwargs):
    with pytest.raises(Failed) as e:
        call(life, "client.chat", *args, **kwargs)
    return e.value


# --- openai_compat ----------------------------------------------------------------------------

def test_openai_text_streams_with_usage_and_the_key_swapped_in(life):
    events = call(life, "client.chat", user("say one two three"), profile="oa")
    assert [e["delta"] for e in events if e["type"] == "text"] == ["one", " two", " three"]
    done = events[-1]
    assert done["type"] == "done" and done["text"] == "one two three" and done["stop"] == "end"
    assert done["usage"] == {"input_tokens": 50, "output_tokens": 7, "cached_tokens": 32}
    assert done["model"] == "big-model" and done["reasoning"] == ""
    path, headers, body = SEEN[-1]
    assert path == "/v1/chat/completions"
    assert headers["authorization"] == "Bearer sk-custom-123"              # the kernel put the real key in
    assert body["stream"] is True and body["stream_options"] == {"include_usage": True}
    assert body["temperature"] == 0.2 and body["max_tokens"] == 500 and body["seed"] == 7
    assert body["messages"] == user("say one two three")
    states = {p["name"]: p["state"] for p in life.list()}
    assert states["openai_compat"] == "active" and states["anthropic"] == "active", states
    # reasoning deltas become reasoning events
    events = call(life, "client.chat", user("think, then answer"), profile="oa")
    assert [e["delta"] for e in events if e["type"] == "reasoning"] == ["Let me ", "think."]
    assert events[-1]["reasoning"] == "Let me think." and events[-1]["text"] == "hello from openai"


def test_deepseek_replays_reasoning_even_when_the_reply_made_no_calls(life):
    history = user("think, then answer")
    done = call(life, "client.chat", history, TOOLS, profile="ds")[-1]
    history += [{"role": "assistant", "content": done["text"], "replay": done["replay"]},
                {"role": "user", "content": "think and use a tool"}]
    step = call(life, "client.chat", history, TOOLS, profile="ds")[-1]
    assert SEEN[-1][2]["messages"][2]["reasoning_content"] == "Let me think."
    history += [{"role": "assistant", "content": "", "tool_calls": step["tool_calls"], "replay": step["replay"]},
                {"role": "tool", "tool_call_id": "call_a", "content": "ok"}]
    call(life, "client.chat", history, TOOLS, profile="ds")
    assert [m["reasoning_content"] for m in SEEN[-1][2]["messages"] if m["role"] == "assistant"] == ["Let me think."] * 2
    call(life, "client.chat", history, TOOLS, profile="oa")
    assert all("reasoning_content" not in m for m in SEEN[-1][2]["messages"])


def test_openai_streamed_tool_call_is_assembled(life):
    events = call(life, "client.chat", user("use a tool"), TOOLS, profile="oa")
    calls = [e for e in events if e["type"] == "tool_call"]
    assert calls == [{"type": "tool_call", "id": "call_a", "name": "tools__read_file", "args": {"path": "notes.txt"}}]
    done = events[-1]
    assert done["stop"] == "tool_calls" and done["tool_calls"] == [{"id": "call_a", "name": "tools__read_file",
                                                                   "args": {"path": "notes.txt"}}]
    body = SEEN[-1][2]
    assert body["tools"] == [{"type": "function", "function": TOOLS[0]}]
    # the call and its answer go back in the wire form
    history = user("use a tool") + [
        {"role": "assistant", "content": "", "tool_calls": done["tool_calls"]},
        {"role": "tool", "tool_call_id": "call_a", "content": "file text"}]
    events = call(life, "client.chat", history, TOOLS, profile="oa")
    assert events[-1]["text"] == "got file text"
    sent = SEEN[-1][2]["messages"]
    assert sent[2] == {"role": "assistant", "content": None, "tool_calls": [
        {"id": "call_a", "type": "function", "function": {"name": "tools__read_file", "arguments": '{"path": "notes.txt"}'}}]}
    assert sent[3] == {"role": "tool", "tool_call_id": "call_a", "content": "file text"}


def test_both_backends_map_errors_to_the_shared_codes(life):
    err = failure(life, user("fail401"), profile="oa")
    assert err.code == "auth" and not err.retryable
    n, began = len(SEEN), time.monotonic()
    err = failure(life, user("fail429"), profile="oa")
    assert err.code == "rate_limited" and err.retryable
    assert len(SEEN) - n == 3                                              # the router tried twice more,
    assert time.monotonic() - began >= 1.5                                 # waiting the second asked each time (a kernel, never a ceiling)
    err = failure(life, user("failctx"), profile="oa")
    assert err.code == "context_limit" and not err.retryable
    # a preset without its key fails as auth without sending
    n = len(SEEN)
    err = failure(life, user("hi"), profile="nokey")
    assert err.code == "auth" and "secret_groq_key" in str(err)
    assert len(SEEN) == n
    # anthropic
    assert failure(life, user("fail401"), profile="claude").code == "auth"
    err = failure(life, user("fail429"), profile="claude")
    assert err.code == "rate_limited" and err.retryable
    err = failure(life, user("failctx"), profile="claude")
    assert err.code == "context_limit" and "too long" in str(err)


# --- anthropic --------------------------------------------------------------------------------

def test_anthropic_text_streams_with_cache_breakpoints_and_usage(life):
    events = call(life, "client.chat", user("say hi there"), profile="claude")
    assert [e["delta"] for e in events if e["type"] == "text"] == ["hi", " there"]
    done = events[-1]
    assert done["text"] == "hi there" and done["stop"] == "end" and done["model"] == "claude-a"
    assert done["usage"] == {"input_tokens": 50, "output_tokens": 9, "cached_tokens": 40, "cache_write_tokens": 0}
    path, headers, body = SEEN[-1]
    assert path == "/v1/messages"
    assert headers["x-api-key"] == "sk-ant-456" and headers["anthropic-version"] == "2023-06-01"
    assert body["system"] == [{"type": "text", "text": "be brief", "cache_control": {"type": "ephemeral", "ttl": "1h"}}]
    assert body["messages"] == [{"role": "user", "content": [
        {"type": "text", "text": "say hi there", "cache_control": {"type": "ephemeral"}}]}]
    assert body["max_tokens"] == 1000 and body["temperature"] == 0.5 and "thinking" not in body


def test_anthropic_tool_call_and_the_conversation_converted(life):
    events = call(life, "client.chat", user("use a tool"), TOOLS, profile="claude")
    done = events[-1]
    assert [e for e in events if e["type"] == "tool_call"] == [
        {"type": "tool_call", "id": "toolu_1", "name": "tools__read_file", "args": {"path": "notes.txt"}}]
    assert done["stop"] == "tool_calls" and done["tool_calls"][0]["args"] == {"path": "notes.txt"}
    assert SEEN[-1][2]["tools"] == [{"name": "tools__read_file", "description": "Read a file.",
                                     "input_schema": TOOLS[0]["parameters"]}]
    history = user("use a tool") + [
        {"role": "assistant", "content": "Reading it.", "tool_calls": done["tool_calls"]},
        {"role": "tool", "tool_call_id": "toolu_1", "content": "file text"},
        {"role": "user", "content": "<context>\ntoday\n</context>"}]
    events = call(life, "client.chat", history, TOOLS, profile="claude")
    sent = SEEN[-1][2]["messages"]
    assert sent == [
        {"role": "user", "content": [{"type": "text", "text": "use a tool"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "Reading it."},
                                          {"type": "tool_use", "id": "toolu_1", "name": "tools__read_file",
                                           "input": {"path": "notes.txt"}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "file text"},
                                     {"type": "text", "text": "<context>\ntoday\n</context>",
                                      "cache_control": {"type": "ephemeral"}}]}]


def test_anthropic_thinking_and_its_replay(life):
    events = call(life, "client.chat", user("think about it"), profile="claude_thinks")
    assert [e["delta"] for e in events if e["type"] == "reasoning"] == ["Hmm, ", "yes."]
    assert events[-1]["reasoning"] == "Hmm, yes." and events[-1]["text"] == "hello from claude"
    body = SEEN[-1][2]
    assert body["thinking"] == {"type": "adaptive", "display": "summarized"} and body["output_config"] == {"effort": "low"}
    # every assistant message's signed thinking goes back as it came, so the prefix stays the same
    first = call(life, "client.chat", user("think, then use a tool"), TOOLS, profile="claude_thinks")[-1]
    assert first["replay"] == {"anthropic_thinking": [{"type": "thinking", "thinking": "Hmm, yes.", "signature": "sig"},
                                                      {"type": "tool_use", "id": "toolu_1"}]}
    old = {"anthropic_thinking": [{"type": "thinking", "thinking": "old", "signature": "old-sig"}]}
    history = user("think, then use a tool") + [
        {"role": "assistant", "content": "earlier", "replay": old},
        {"role": "user", "content": "think, then use a tool"},
        {"role": "assistant", "content": "", "tool_calls": first["tool_calls"], "replay": first["replay"]},
        {"role": "tool", "tool_call_id": "toolu_1", "content": "file text"}]
    call(life, "client.chat", history, TOOLS, profile="claude_thinks")
    sent = SEEN[-1][2]["messages"]
    assert sent[1]["content"] == [{"type": "thinking", "thinking": "old", "signature": "old-sig"},
                                  {"type": "text", "text": "earlier"}]
    assert sent[3]["content"][0] == {"type": "thinking", "thinking": "Hmm, yes.", "signature": "sig"}
    assert sent[3]["content"][1]["type"] == "tool_use"
    call(life, "client.chat", history, TOOLS, profile="claude")                        # no effort set: sent back too
    assert "thinking" not in SEEN[-1][2] and SEEN[-1][2]["messages"][3]["content"][0]["type"] == "thinking"
    # thinking between the text and the calls goes back between them
    thought = [{"type": "thinking", "thinking": t, "signature": t} for t in "ab"]
    order = {"anthropic_thinking": [thought[0], {"type": "text", "length": 3}, {"type": "tool_use", "id": "c1"}, thought[1],
                                    {"type": "tool_use", "id": "c2"}]}
    calls = [{"id": i, "name": "tools__read_file", "args": {}} for i in ("c1", "c2")]
    call(life, "client.chat", user("go") + [{"role": "assistant", "content": "One", "tool_calls": calls, "replay": order}] + [
        {"role": "tool", "tool_call_id": i, "content": "say ok"} for i in ("c1", "c2")], TOOLS, profile="claude")
    assert [b.get("id") or b.get("text") or b["thinking"] for b in SEEN[-1][2]["messages"][1]["content"]] == \
        ["a", "One", "c1", "b", "c2"]
    # thinking refused because the tools changed since: asked again to drop it, and from the start after that
    n = len(SEEN)
    for sends in (2, 3):
        assert call(life, "client.chat", history + user("say ok")[1:], TOOLS, profile="claude_strict")[-1]["text"] == "ok"
        assert len(SEEN) - n == sends
    path, headers, body = SEEN[-1]
    assert headers["anthropic-beta"] == "thinking-binding-controls-2026-08-01"
    assert body["thinking"] == {"type": "adaptive", "block_binding": {"prefix_mismatch_behavior": "drop_block"}}
    # openai_compat ignores replay
    history = user("hi") + [{"role": "assistant", "content": "yo", "replay": {"anthropic_thinking": []}},
                            {"role": "user", "content": "say ok"}]
    assert call(life, "client.chat", history, profile="oa")[-1]["text"] == "ok"
    assert all("replay" not in m for m in SEEN[-1][2]["messages"])


def test_files_are_shown_where_each_api_takes_them(life):
    ws = paths.WORKSPACE.path
    for name, data in (("pic.png", b"\x89PNG one"), ("doc.pdf", b"%PDF two"), ("talk.mp3", b"ID3 three"),
                       ("notes.txt", b"just text")):
        (ws / name).write_bytes(data)
    png, pdf, mp3 = "iVBORyBvbmU=", "JVBERiB0d28=", "SUQzIHRocmVl"                       # their base64
    call_ = {"id": "c1", "name": "tools__read_file", "args": {"path": "pic.png"}}
    history = [{"role": "system", "content": "be brief"},
               {"role": "user", "content": "look", "attachments": ["pic.png", "talk.mp3", "notes.txt", "gone.png"]},
               {"role": "assistant", "content": "", "tool_calls": [call_, dict(call_, id="c2")]},
               {"role": "tool", "tool_call_id": "c1", "content": "pic.png: an image", "attachments": ["pic.png"]},
               {"role": "tool", "tool_call_id": "c2", "content": "doc.pdf: a PDF", "attachments": ["doc.pdf"]},
               {"role": "user", "content": "say ok"}]
    assert call(life, "client.chat", history, TOOLS, profile="claude")[-1]["text"] == "ok"
    sent = SEEN[-1][2]["messages"]
    image = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png}}
    assert sent[0]["content"] == [image, {"type": "text", "text": "look\n[not shown to you: gone.png; it is gone]\n"
                                          "[not shown to you: talk.mp3; Anthropic's models take no audio/mpeg]"}]
    assert sent[2]["content"][:3] == [                       # the answers first, the PDF after them, then the words
        {"type": "tool_result", "tool_use_id": "c1", "content": [{"type": "text", "text": "pic.png: an image"}, image]},
        {"type": "tool_result", "tool_use_id": "c2", "content": "doc.pdf: a PDF"},
        {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": pdf}}]
    assert call(life, "client.chat", history, TOOLS, profile="oa")[-1]["text"] == "ok"
    sent = SEEN[-1][2]["messages"]
    assert sent[1]["content"] == [{"type": "text", "text": "look\n[not shown to you: gone.png; it is gone]"},
                                  {"type": "image_url", "image_url": {"url": "data:image/png;base64," + png}},
                                  {"type": "input_audio", "input_audio": {"data": mp3, "format": "mp3"}}]
    assert [m["role"] for m in sent[2:]] == ["assistant", "tool", "tool", "user", "user"]
    assert sent[3]["content"] == "pic.png: an image" and sent[5]["content"][1:] == [     # after the tool answers
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + png}},
        {"type": "file", "file": {"filename": "doc.pdf", "file_data": "data:application/pdf;base64," + pdf}}]


# --- codex ------------------------------------------------------------------------------------

def test_codex_streams_text_reasoning_and_usage(life):
    events = call(life, "client.chat", user("think, then say hi there"), profile="cx")
    assert [e["delta"] for e in events if e["type"] == "reasoning"] == ["Hmm, ", "yes."]
    assert [e["delta"] for e in events if e["type"] == "text"] == ["hi", " there"]
    done = events[-1]
    assert done["text"] == "hi there" and done["stop"] == "end" and done["model"] == "gpt-test"
    assert done["usage"] == {"input_tokens": 50, "output_tokens": 9, "cached_tokens": 30}
    assert done["replay"]["codex_reasoning"][0]["encrypted_content"] == "enc-1"
    path, headers, body = SEEN[-1]
    assert path == "/codex/responses"
    assert headers["authorization"] == f"Bearer {CODEX_TOKEN}" and headers["chatgpt-account-id"] == "acct-1"
    assert body["store"] is False and body["stream"] is True and body["instructions"] == "be brief"
    assert body["input"] == [{"type": "message", "role": "user",
                              "content": [{"type": "input_text", "text": "think, then say hi there"}]}]
    assert body["reasoning"] == {"summary": "auto", "effort": "low"} and "temperature" not in body   # it refuses one


def test_codex_tool_call_and_its_reasoning_sent_back(life):
    done = call(life, "client.chat", user("think, then use a tool"), TOOLS, profile="cx")[-1]
    assert done["stop"] == "tool_calls" and done["tool_calls"] == [
        {"id": "call_x", "name": "tools__read_file", "args": {"path": "notes.txt"}}]
    assert SEEN[-1][2]["tools"] == [{"type": "function", **TOOLS[0], "strict": False}]
    history = user("think, then use a tool") + [
        {"role": "assistant", "content": "", "tool_calls": done["tool_calls"], "replay": done["replay"]},
        {"role": "tool", "tool_call_id": "call_x", "content": "file text"}]
    assert call(life, "client.chat", history, TOOLS, profile="cx")[-1]["text"] == "got file text"
    sent = SEEN[-1][2]["input"]
    assert sent[1:] == [                          # nothing is kept on the server: the reasoning goes back, less its id
        {"type": "reasoning", "summary": [{"type": "summary_text", "text": "Hmm, yes."}], "encrypted_content": "enc-1"},
        {"type": "function_call", "call_id": "call_x", "name": "tools__read_file", "arguments": '{"path": "notes.txt"}'},
        {"type": "function_call_output", "call_id": "call_x", "output": "file text"}]


def test_codex_errors_and_its_model_list(life):
    n = len(SEEN)
    err = failure(life, user("faillimit"), profile="cx")
    assert err.code == "rate_limited" and not err.retryable and "resets" in str(err)
    assert len(SEEN) - n == 1                                              # a plan's limit is not retried
    assert failure(life, user("fail401"), profile="cx").code == "auth"     # and nothing can renew the sign-in
    assert failure(life, user("failctx"), profile="cx").code == "context_limit"
    rows = [m for m in call(life, "client.models") if m["backend"] == "codex"]
    assert [(m["id"], m["context"], m["label"]) for m in rows] == [("gpt-test", 272000, "GPT Test")]


# --- the router -------------------------------------------------------------------------------

def test_models_lists_every_backend_with_context(life, logfile):
    models = call(life, "client.models")
    rows = {(m["backend"], m["provider"], m["id"]): m["context"] for m in models}
    assert rows[("openai_compat", "custom", "big-model")] == 131072          # from the listing
    assert rows[("openai_compat", "custom", "deepseek-chat")] == 64000       # from the hand-kept table
    assert rows[("openai_compat", "custom", "odd-model")] == 0               # nobody knows
    assert rows[("anthropic", "anthropic", "claude-a")] == 200000
    assert ("anthropic", "anthropic", "claude-b") in rows                    # the second page
    assert rows[("openai_compat", "ollama", "big-model")] == 131072         # a profile uses ollama: asked at its base_url
    assert not any("LM Studio" in line for line in log_lines(logfile))     # no profile uses lmstudio: never asked
    assert {m["label"] for m in models if m["backend"] == "anthropic"} == {"Claude A", "Claude B"}
    n = len(SEEN)
    call(life, "client.models")
    assert len(SEEN) == n                                                    # kept for an hour


def test_use_sets_the_default_profile(life):
    profiles = call(life, "client.use", "claude")
    assert profiles["claude"]["default"] and not profiles["default"]["default"]
    assert call(life, "client.chat", user("say via default"))[-1]["text"] == "via default"
    assert SEEN[-1][0] == "/v1/messages"
    with pytest.raises(Failed) as e:
        call(life, "client.use", "nobody")
    assert e.value.code == "invalid_argument"


# --- the pure parts -------------------------------------------------------------------------

def load(plugin, module):
    spec = importlib.util.spec_from_file_location(f"_{plugin}_{module}", BUNDLED / plugin / f"{module}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_openai_preset_takes_max_completion_tokens_and_effort():
    wire = load("openai_compat", "wire")
    req = {"model": "o3", "messages": user("x"), "tools": [], "params": {"max_output_tokens": 100, "reasoning_effort": "high"}}
    body = wire.build_body(req, "openai")
    assert body["max_completion_tokens"] == 100 and "max_tokens" not in body and body["reasoning_effort"] == "high"
    assert wire.build_body(req, "deepseek")["max_tokens"] == 100


def test_anthropic_merges_same_role_neighbours():
    wire = load("anthropic", "wire")
    system, msgs = wire.to_anthropic([{"role": "system", "content": "a"}, {"role": "user", "content": "one"},
                                      {"role": "user", "content": "two"}, {"role": "system", "content": "b"}])
    assert system == "a\n\nb"
    assert msgs == [{"role": "user", "content": [{"type": "text", "text": "one"}, {"type": "text", "text": "two"}]}]
