"""The bundled llm plugin (bundled/plugins/llm): the router retries
retryable failures, and lists models and profiles. Loads the real bundled tree on a scratch data folder.

Plugin tests (see tests/README.md): the router's paths end to end. Backends are members of the kind llm_backend (tenet 8).
"""
import textwrap

import pytest

from conftest import only
from kernel import installs, paths, store
from kernel.dispatch import Dispatcher
from kernel.lifecycle import Lifecycle
from kernel.security import Chain
from kernel import Failed

# A workspace plugin that calls llm the way the agent will, and hands the stream back as a list.
CLIENT = '''
    import time
    from kernel import Plugin, capability

    class P(Plugin):
        name = "client"
        requires = ["llm"]

        @capability("client")
        def chat(self, sdk, messages, tools=None, profile=""):
            return list(sdk.llm.chat(messages, tools=tools or [], profile=profile))

        @capability("client")
        def times(self, sdk, messages):
            start = time.monotonic()
            return [time.monotonic() - start for event in sdk.llm.chat(messages)]

        @capability("client")
        def first(self, sdk, messages):
            for event in sdk.llm.chat(messages):
                return event                      # stops reading early; the stream is closed

        @capability("client")
        def models(self, sdk):
            return sdk.models.models("llm")

        @capability("client")
        def profiles(self, sdk):
            return sdk.models.profiles("llm")
'''

# A backend that fails twice with a retryable error, then answers.
FLAKY = '''
    from kernel import Plugin, capability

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

# A backend whose model takes no files: a request with any is refused, as a text-only model's provider does.
PICKY = '''
    from kernel import Plugin, capability

    class Picky(Plugin):
        name = "picky"

        def on_load(self, sdk):
            self.seen = []

        @capability("picky")
        def requests(self, sdk):
            return self.seen

        @capability("picky", kind="llm_backend", display_name="Picky")
        def chat(self, sdk, request):
            self.seen.append(request["messages"])
            if any(m.get("attachments") for m in request["messages"]):
                raise sdk.Failed("this model takes text only", "bad_request")
            yield {"type": "done", "text": "ok", "tool_calls": [], "usage": {}, "model": request["model"]}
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
        "kernel.approval_mode": "yolo",
        "models.profiles": {"llm": {"default": {"backend": "mock", "model": "mock-1", "params": {}},
                         "shaky": {"backend": "flaky", "model": "flaky-9", "params": {"temperature": 0}},
                         "gone": {"backend": "nobody", "model": "x", "params": {}},
                         "picky": {"backend": "picky", "model": "text-only", "params": {}}}},
    })
    put("client", CLIENT)
    put("flaky", FLAKY)
    put("picky", PICKY)
    d = Dispatcher()
    life = Lifecycle(d)
    only("llm")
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

# --- the router's own rules ------------------------------------------------------------------

def test_retryable_failures_are_tried_twice_more(life):
    events = call(life, "client.chat", user("hi"), None, "shaky")
    assert [e["type"] for e in events] == ["text", "done"]
    assert events[-1]["text"] == "up after 3" and events[-1]["model"] == "flaky-9"


def test_a_model_that_refuses_files_gets_their_names_from_then_on(life):
    (paths.WORKSPACE.path / "pic.png").write_bytes(b"\x89PNG")
    said = [{"role": "user", "content": "look", "attachments": ["pic.png"]}]
    assert call(life, "client.chat", said, None, "picky")[-1]["text"] == "ok"
    first, again = call(life, "picky.requests")
    assert first[0]["attachments"] == [{"name": "pic.png", "media_type": "image/png", "data": "iVBORw=="}]
    assert again[0] == {"role": "user", "content": "look\n[not shown to you: pic.png; the model in use takes no files]"}
    assert call(life, "client.chat", said, None, "picky")[-1]["text"] == "ok"
    assert call(life, "picky.requests")[2:] == [[again[0]]]                             # one request: no files tried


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
    assert all(m["backend"] != "flaky" for m in models)            # flaky has no models(); that is allowed
    profiles = call(life, "client.profiles")
    assert profiles["default"] == {"backend": "mock", "provider": "", "model": "mock-1", "base_url": "", "params": {},
                                   "default": True}
    assert profiles["shaky"] == {"backend": "flaky", "provider": "", "model": "flaky-9", "base_url": "",
                                 "params": {"temperature": 0}, "default": False}
