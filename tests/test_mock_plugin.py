"""The bundled mock backend (bundled/plugins/mock): model list, streamed words and reasoning, tool
choice from the offered tools (names, method names, verbs), plans with "then" and "and", the errors
asked for in the text, a real context overflow, and usage with a prefix-cache stand-in.

The reply logic (script.py) is tested directly; a few tests go through the floor (the real bundled
tree on a scratch data folder) to see the plugin's state and its errors as Failed.

Plugin tests (see tests/README.md): the mock is what every end-to-end test talks to, so its behaviour is
pinned here once, a case or two per feature.
"""
import importlib.util
import textwrap
from pathlib import Path

import pytest

from floor import installs, paths, store
from floor.dispatch import Dispatcher
from floor.lifecycle import Lifecycle
from floor.policy import Chain
from secondbrain import Failed

_spec = importlib.util.spec_from_file_location(
    "mock_script", Path(__file__).resolve().parents[1] / "bundled" / "plugins" / "mock" / "script.py")
script = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(script)

TOOLS = [
    {"name": "tools__list_files", "description": "List what a folder holds, one entry per line.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "pattern": {"type": "string"}}}},
    {"name": "tools__read_file", "description": "Read a text file, or a window of its lines.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "start": {"type": "integer"}},
                    "required": ["path"]}},
    {"name": "tools__search_files", "description": "Find lines containing a text in the files under a folder.",
     "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}, "path": {"type": "string"}},
                    "required": ["pattern"]}},
    {"name": "tools__run_command", "description": "Run a command to completion.",
     "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}},
]


def ask(text, model="mock-small", tools=TOOLS, history=(), seen=None, failed=None):
    """The mock's events for one request, without pauses."""
    messages = [{"role": "system", "content": "be brief"}, {"role": "user", "content": text}, *history]
    return list(script.reply({"model": model, "messages": messages, "tools": tools, "params": {}},
                             seen=seen, failed=failed, sleep=lambda s: None))


def answered(calls, results):
    """The messages after a batch of calls: the assistant's calls, then one tool answer each."""
    out = [{"role": "assistant", "content": "", "tool_calls": [{"id": c["id"], "name": c["name"], "args": c["args"]} for c in calls]}]
    out += [{"role": "tool", "tool_call_id": c["id"], "content": r} for c, r in zip(calls, results)]
    return out


def calls_of(events):
    return [(e["name"], e["args"]) for e in events if e["type"] == "tool_call"]


# --- models and streaming --------------------------------------------------------------------

def test_the_models_and_text_streamed_word_by_word():
    assert [(m["id"], m["context"]) for m in script.MODELS] == [
        ("mock-small", 8000), ("mock-large", 200000), ("mock-thinker", 32000)]
    assert script.model_info("mock-1")["id"] == "mock-small"          # the old name still works
    events = ask("hello there", tools=[])
    assert [e["delta"] for e in events if e["type"] == "text"] == ["mock: ", "hello ", "there"]
    done = events[-1]
    assert done["type"] == "done" and done["text"] == "mock: hello there" and done["stop"] == "end"
    assert done["reasoning"] == "" and done["tool_calls"] == [] and done["model"] == "mock-small"
    assert set(done["usage"]) == {"input_tokens", "output_tokens", "cached_tokens"}


def test_the_thinker_reasons_first():
    events = ask("hello", model="mock-thinker", tools=[])
    kinds = [e["type"] for e in events]
    assert kinds[0] == "reasoning" and kinds.count("reasoning") >= 2 and kinds.index("text") > kinds.index("reasoning")
    done = events[-1]
    assert done["reasoning"] == "".join(e["delta"] for e in events if e["type"] == "reasoning")
    assert "hello" in done["reasoning"]


# --- choosing tools --------------------------------------------------------------------------

def test_a_tool_is_chosen_from_the_offered_list():
    assert calls_of(ask("call tools__read_file on 'notes.txt'")) == [("tools__read_file", {"path": "notes.txt"})]
    assert calls_of(ask("read 'notes.txt' for me")) == [("tools__read_file", {"path": "notes.txt"})]
    assert calls_of(ask("search for 'TODO'")) == [("tools__search_files", {"pattern": "TODO"})]  # the required one
    assert calls_of(ask("read 'notes.txt'", tools=[])) == []               # not offered: no call, an echo
    assert calls_of(ask('use tools__run_command args {"command": "echo a and b then c"}')) == [
        ("tools__run_command", {"command": "echo a and b then c"})]        # "and"/"then" inside args are text
    events = ask("please list_files now")
    assert calls_of(events) == [("tools__list_files", {})]
    assert events[-1]["stop"] == "tool_calls" and events[-1]["text"] == ""
    assert events[-1]["tool_calls"][0]["name"] == "tools__list_files"
    # "say" wins over tool words; "use" calls even a tool not offered
    events = ask("please say I read the list then ran")
    assert calls_of(events) == [] and events[-1]["text"] == "I read the list then ran"
    assert calls_of(ask("use search", tools=[])) == [("search", {})]


def test_a_two_step_plan():
    text = "read 'a.txt' then search for 'TODO' then say all checked"
    first = ask(text)
    assert calls_of(first) == [("tools__read_file", {"path": "a.txt"})]
    calls1 = first[-1]["tool_calls"]
    second = ask(text, history=answered(calls1, ["alpha"]))
    assert calls_of(second) == [("tools__search_files", {"pattern": "TODO"})]
    calls2 = second[-1]["tool_calls"]
    third = ask(text, history=answered(calls1, ["alpha"]) + answered(calls2, ["a.txt:3: TODO fix"]))
    assert calls_of(third) == [] and third[-1]["text"] == "all checked" and third[-1]["stop"] == "end"


def test_after_the_tools_the_answer_quotes_them():
    first = ask("list the files in 'docs' and read 'b.txt'")
    assert calls_of(first) == [("tools__list_files", {"path": "docs"}), ("tools__read_file", {"path": "b.txt"})]
    after = ask("list the files in 'docs' and read 'b.txt'", history=answered(first[-1]["tool_calls"], ["x.md", "hello b"]))
    assert after[-1]["text"] == 'mock: list_files said "x.md"; read_file said "hello b"'
    # a context note is not the person's text
    note = [{"role": "user", "content": "<context>\ntoday: Monday\n</context>"}]
    events = ask("read 'a.txt'", history=note)
    assert calls_of(events) == [("tools__read_file", {"path": "a.txt"})]
    after = ask("read 'a.txt'", history=note + answered(events[-1]["tool_calls"], ["text of a"]))
    assert after[-1]["text"] == 'mock: read_file said "text of a"'


# --- errors ----------------------------------------------------------------------------------

def test_errors_asked_for_are_raised_once():
    for word, code, retryable in [("rate_limit", "rate_limited", True), ("auth", "auth", False),
                                  ("context", "context_limit", False)]:
        failed = set()
        with pytest.raises(script.MockFailure) as err:
            ask(f"hello fail {word}", failed=failed)
        assert err.value.code == code and err.value.retryable is retryable
        events = ask(f"hello fail {word}", failed=failed)                  # the same request again: it answers
        assert events[-1]["text"] == "mock: hello"


def test_a_real_context_overflow():
    big = "word " * 8000                                                    # 40000 chars: 10000 tokens
    with pytest.raises(script.MockFailure) as err:
        ask(big, tools=[])
    assert err.value.code == "context_limit" and "8000" in str(err.value)
    assert ask(big, model="mock-large", tools=[])[-1]["type"] == "done"


# --- usage -----------------------------------------------------------------------------------

def test_usage_counts_characters_and_the_cached_prefix():
    seen = []
    first = ask("read 'a.txt'", seen=seen)
    assert first[-1]["usage"]["cached_tokens"] == 0
    assert first[-1]["usage"]["input_tokens"] == -(-(len("be brief") + len("read 'a.txt'")) // 4)
    second = ask("read 'a.txt'", seen=seen, history=answered(first[-1]["tool_calls"], ["text of a"]))
    usage = second[-1]["usage"]
    assert 0 < usage["cached_tokens"] < usage["input_tokens"]              # the whole first request is the prefix
    assert usage["output_tokens"] == -(-len(second[-1]["text"]) // 4)


# --- through the floor -------------------------------------------------------------------------

CLIENT = '''
    from secondbrain import Plugin, capability

    class P(Plugin):
        name = "client"
        requires = ["llm"]

        @capability("client")
        def direct(self, sdk, request):
            return list(sdk.kinds.call("llm_backend", "mock.chat", {"request": request}))

        @capability("client")
        def models(self, sdk):
            return list(sdk.kinds.call("llm_backend", "mock.models", {}))

        @capability("client")
        def routed(self, sdk, messages, tools=None):
            return list(sdk.llm.chat(messages, tools=tools or []))
'''


@pytest.fixture
def life(tmp_path, logfile, monkeypatch):
    paths.relocate(tmp_path / "data")
    paths.ensure_layout()
    monkeypatch.setattr(installs, "PIP", lambda args: (0, ""))
    store.write("settings", {"floor.approval_mode": "yolo"})
    folder = paths.WORKSPACE.path / "plugins"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "client.py").write_text(textwrap.dedent(CLIENT))
    d = Dispatcher()
    life = Lifecycle(d)
    life.start()
    yield life
    life.stop()
    d.close()


def call(life, method, *args):
    return life.dispatcher.dispatch(Chain("user"), method, list(args), {})


def request(text, history=(), model="mock-small"):
    return {"model": model, "messages": [{"role": "system", "content": "be brief"}, {"role": "user", "content": text},
                                         *history], "tools": TOOLS, "params": {}}


def test_the_plugin_lists_models_and_keeps_the_cache_between_requests(life):
    assert [m["id"] for m in call(life, "client.models")] == ["mock-small", "mock-large", "mock-thinker"]
    first = call(life, "client.direct", request("read 'a.txt'"))
    assert first[-1]["usage"]["cached_tokens"] == 0
    second = call(life, "client.direct", request("read 'a.txt'", answered(first[-1]["tool_calls"], ["text of a"])))
    assert second[-1]["usage"]["cached_tokens"] > 0 and second[-1]["text"] == 'mock: read_file said "text of a"'


def test_the_plugin_raises_failed_with_the_codes_and_the_router_retries(life):
    with pytest.raises(Failed) as err:
        call(life, "client.direct", request("hi fail auth"))
    assert err.value.code == "auth" and not err.value.retryable
    with pytest.raises(Failed) as err:
        call(life, "client.direct", request("hi fail rate_limit"))
    assert err.value.code == "rate_limited" and err.value.retryable
    assert call(life, "client.direct", request("hi fail rate_limit"))[-1]["text"] == "mock: hi"
    # through the router, a rate limit is retried
    events = call(life, "client.routed", [{"role": "user", "content": "hi fail rate_limit"}])
    assert events[-1]["type"] == "done" and events[-1]["text"] == "mock: hi"


