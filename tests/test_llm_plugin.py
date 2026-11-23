"""The bundled llm plugin (bundled/plugins/llm) and its mock backend (bundled/plugins/mock):
the router streams a backend's events through a profile, retries retryable failures,
and lists models and profiles. Loads the real bundled tree on a scratch data folder."""
import textwrap
import time

import pytest

from floor import installs, paths, store
from floor.dispatch import Dispatcher
from floor.lifecycle import Lifecycle
from floor.policy import Chain
from secondbrain import Failed

# A workspace plugin that calls llm the way the agent will, and hands the stream back as a list.
CLIENT = '''
    from secondbrain import Plugin, capability

    class P(Plugin):
        name = "client"
        requires = ["llm"]

        @capability("client")
        def chat(self, sdk, messages, tools=None, profile=""):
            return list(sdk.llm.chat(messages, tools=tools or [], profile=profile))

        @capability("client")
        def first(self, sdk, messages):
            for event in sdk.llm.chat(messages):
                return event                      # stops reading early; the stream is closed

        @capability("client")
        def models(self, sdk):
            return sdk.llm.models()

        @capability("client")
        def profiles(self, sdk):
            return sdk.llm.profiles()
'''

# A backend that fails twice with a retryable error, then answers.
FLAKY = '''
    from secondbrain import Plugin, capability

    class Flaky(Plugin):
        name = "flaky"

        def on_load(self, sdk):
            self.calls = 0

        @capability("flaky", kind="llm_backend", display_name="Flaky")
        def chat(self, sdk, request):
            self.calls += 1
            if self.calls < 3:
                raise sdk.Failed(f"down ({self.calls})", "unavailable", retryable=True)
            yield {"type": "text", "delta": f"up after {self.calls}"}
            yield {"type": "done", "text": f"up after {self.calls}", "tool_calls": [],
                   "usage": {"input_tokens": 1, "output_tokens": 3}, "model": request["model"]}
'''


def put(name, text):
    folder = paths.WORKSPACE.path / "plugins"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.py"
    path.write_text(textwrap.dedent(text))
    return path


@pytest.fixture
def life(tmp_path, logfile, monkeypatch):
    paths.relocate(tmp_path / "data")                         # no bundled=: the real bundled plugins load
    paths.ensure_layout()
    monkeypatch.setattr(installs, "PIP", lambda args: (0, ""))
    store.write("settings", {
        "floor.approval_mode": "yolo",
        "llm.profiles": {"default": {"backend": "mock", "model": "mock-1", "params": {}},
                         "shaky": {"backend": "flaky", "model": "flaky-9", "params": {"temperature": 0}},
                         "gone": {"backend": "nobody", "model": "x", "params": {}}},
    })
    put("client", CLIENT)
    put("flaky", FLAKY)
    d = Dispatcher()
    life = Lifecycle(d)
    life.start()
    yield life
    life.stop()
    d.close()


def call(life, method, *args, **kwargs):
    return life.dispatcher.dispatch(Chain("user"), method, list(args), kwargs)


def states(life):
    return {p["name"]: p["state"] for p in life.list()}


def user(text):
    return [{"role": "system", "content": "be brief"}, {"role": "user", "content": text}]


# --- loading ---------------------------------------------------------------------------------

def test_llm_and_mock_load_from_the_bundled_tree(life):
    s = states(life)
    assert s["llm"] == "active" and s["mock"] == "active" and s["client"] == "active", s
    kinds = {k["name"]: k for k in life.dispatcher.dispatch(Chain("user"), "kinds.defined", [], {})}
    assert kinds["llm_backend"]["definer"] == "llm"
    assert kinds["llm_backend"]["methods"] == {"chat": ["request"], "models": []}
    assert kinds["llm_backend"]["required"] == ["chat"]


# --- chat through the mock -------------------------------------------------------------------

def test_chat_echoes_through_the_default_profile(life):
    events = call(life, "client.chat", user("hello there"))
    assert events[0] == {"type": "text", "delta": "mock: hello there"}
    done = events[-1]
    assert done["type"] == "done" and done["text"] == "mock: hello there" and done["tool_calls"] == []
    assert done["model"] == "mock-1"
    assert done["usage"] == {"input_tokens": 4, "output_tokens": 3}


def test_say_streams_word_by_word(life):
    start = time.monotonic()
    events = call(life, "client.chat", user("please say one two three"))
    took = time.monotonic() - start
    deltas = [e["delta"] for e in events if e["type"] == "text"]
    assert deltas == ["one ", "two ", "three"]
    assert events[-1]["text"] == "one two three" and events[-1]["usage"]["output_tokens"] == 3
    assert took >= 0.04                                        # a 20 ms pause between words


def test_use_makes_a_tool_call_with_args(life):
    tools = [{"name": "weather", "description": "The forecast.", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}]
    events = call(life, "client.chat", user('use weather args {"city": "Paris", "days": 2}'), tools)
    assert [e["type"] for e in events] == ["tool_call", "done"]
    (tc, done) = events
    assert tc["name"] == "weather" and tc["args"] == {"city": "Paris", "days": 2} and tc["id"].startswith("call_")
    assert done["tool_calls"] == [{"id": tc["id"], "name": "weather", "args": {"city": "Paris", "days": 2}}]
    assert done["text"] == ""
    # without "args", the call has none
    events = call(life, "client.chat", user("use search"))
    assert events[0] == {"type": "tool_call", "id": events[0]["id"], "name": "search", "args": {}}


def test_the_reader_may_stop_early(life):
    assert call(life, "client.first", user("say a b c d")) == {"type": "text", "delta": "a "}
    assert call(life, "client.chat", user("hi"))[-1]["type"] == "done"       # the plugin still answers


# --- the router's own rules ------------------------------------------------------------------

def test_retryable_failures_are_tried_twice_more(life):
    events = call(life, "client.chat", user("hi"), None, "shaky")
    assert [e["type"] for e in events] == ["text", "done"]
    assert events[-1]["text"] == "up after 3" and events[-1]["model"] == "flaky-9"


def test_bad_input_and_missing_backends_fail_plainly(life):
    with pytest.raises(Failed) as err:
        call(life, "client.chat", [{"role": "robot", "content": "x"}])
    assert err.value.code == "invalid_argument" and "robot" in str(err.value)
    with pytest.raises(Failed) as err:
        call(life, "client.chat", user("hi"), None, "nope")
    assert err.value.code == "invalid_argument" and "nope" in str(err.value)
    with pytest.raises(Failed) as err:
        call(life, "client.chat", user("hi"), None, "gone")
    assert err.value.code == "unavailable" and "nobody" in str(err.value)
    with pytest.raises(Failed) as err:
        call(life, "client.chat", user("hi"), [{"description": "no name"}])
    assert err.value.code == "invalid_argument"


def test_models_and_profiles(life):
    models = call(life, "client.models")
    assert {"id": "mock-1", "context": 8000, "backend": "mock"} in models
    assert all(m["backend"] != "flaky" for m in models)            # flaky has no models(); that is allowed
    profiles = call(life, "client.profiles")
    assert profiles["default"] == {"backend": "mock", "model": "mock-1", "params": {}, "default": True}
    assert profiles["shaky"] == {"backend": "flaky", "model": "flaky-9", "params": {"temperature": 0}, "default": False}
