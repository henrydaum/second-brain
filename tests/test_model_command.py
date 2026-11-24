"""The /model command (bundled/plugins/console/model.py) and what it calls: llm.add_profile,
remove_profile, set_param and use; openai_compat and anthropic set_key and keys. Driven by a pretend
person at the console's terminal, over the real bundled plugins. Nothing reaches the internet: the
DeepSeek preset is pointed at a fake server on 127.0.0.1 for the test's length.

Plugin tests (see tests/README.md): /model's main paths end to end. Keys: only the person at the console
sets one without being asked, and it never shows anywhere but the settings store (tenets 9 and 10).
Every wait polls with a generous deadline; nothing depends on a fixed sleep.
"""
import json
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from floor import installs, paths, store
from floor.dispatch import Dispatcher
from floor.lifecycle import Lifecycle
from floor.policy import Chain
from secondbrain import Denied, Failed

from conftest import log_lines
from test_console_plugin import Person, waits_for

KEY = "sk-test-Zq81xKEYVALUE"                  # must never show up anywhere but the settings store

CLIENT = '''
from secondbrain import Plugin, capability


class P(Plugin):
    name = "client"

    @capability("client")
    def set_key(self, sdk, provider, key):
        return sdk.openai_compat.set_key(provider, key)

    @capability("client")
    def set_key_as_console(self, sdk, provider, key):
        with sdk.scope(by="user", frontend="console"):
            return sdk.openai_compat.set_key(provider, key)

    @capability("client")
    def add(self, sdk, name, backend, model, params=None):
        return sdk.llm.add_profile(name, backend, model=model, params=params)
'''


class Models(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        body = json.dumps({"object": "list", "data": [{"id": "deepseek-chat"}, {"id": "deepseek-reasoner"}]}).encode()
        self.send_response(200 if self.path.endswith("/models") else 404)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture
def life(tmp_path, logfile, monkeypatch):
    server = ThreadingHTTPServer(("127.0.0.1", 0), Models)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    paths.relocate(tmp_path / "data")
    paths.ensure_layout()
    monkeypatch.setattr(installs, "PIP", lambda args: (0, ""))
    store.write("settings", {"floor.approval_mode": "yolo", "agent.max_steps": 3, "console.color": False})
    folder = paths.WORKSPACE.path / "plugins"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "client.py").write_text(CLIENT)
    d = Dispatcher()
    made = Lifecycle(d)
    made.start()
    presets = [m for m in list(sys.modules.values()) if isinstance(getattr(m, "PRESETS", None), dict)
               and "deepseek" in m.PRESETS]
    for m in presets:                                   # DeepSeek lives on the fake server for now
        monkeypatch.setitem(m.PRESETS["deepseek"], "base_url", f"http://127.0.0.1:{server.server_address[1]}/v1")
    assert presets
    yield made
    made.stop()
    d.close()
    server.shutdown()


def call(life, method, *args, **kwargs):
    return life.dispatcher.dispatch(Chain("user"), method, list(args), kwargs)


def pick(person, label):
    """Type the number of the option whose label starts with 'label', once it shows."""
    def found():
        return [n for n, text in re.findall(r"^\s+(\d+)\. (.*)$", person.screen, re.M) if text.startswith(label)]
    assert waits_for(found), person.screen
    person.type(found()[-1])


def answer(person, prompt_text, line):
    person.sees(prompt_text)
    person.type(line)


def test_add_a_mock_profile_use_it_and_list_it(life):
    person = Person(life)
    person.sees("/help")
    person.type("/model")
    person.sees("model profile: default")
    person.sees("backend mock, provider Mock, model mock-small, effort off")
    person.type("/model add")
    pick(person, "Mock")
    pick(person, "mock-large")                          # the live list of the mock backend
    answer(person, "An empty line calls it mock-large.", "big")
    answer(person, "Make it the default?", "y")
    person.sees("added the profile big: Mock, model mock-large; it is the default now")
    assert store.read("settings")["llm.default_profile"] == "big"
    person.type("/model list")
    person.sees("* 1. big")                             # numbered in the settings' (name) order
    assert "  2. default" in person.screen
    person.type("/model 2")
    person.sees("now using default: Mock, model mock-small")
    person.type("/model big")
    person.sees("now using big")
    person.type("say hello")
    c = store.read("settings")["console.current"]
    assert waits_for(lambda: any(n["kind"] == "ModelSaid" for n in call(life, "conversations.read", c)))
    said = [n["body"] for n in call(life, "conversations.read", c) if n["kind"] == "ModelSaid"][0]
    assert said["model"] == "mock-large", said
    person.type("/quit")
    assert person.done.wait(20) and not person.error


def test_add_a_preset_asks_its_key_first_then_lists_its_models(life, logfile):
    person = Person(life)
    person.sees("/help")
    person.type("/model add")
    pick(person, "DeepSeek - needs a key")
    person.sees("DeepSeek needs an API key first.")
    answer(person, "The key will show on screen as you type", KEY)
    pick(person, "deepseek-reasoner")                   # listed live once the key was there
    answer(person, "An empty line calls it deepseek-reasoner.", "")
    answer(person, "Make it the default?", "n")
    person.sees("added the profile deepseek-reasoner: DeepSeek, model deepseek-reasoner")
    person.type("/model list")
    person.sees("DeepSeek (deepseek)")
    assert re.search(r"DeepSeek \(deepseek\)\s+yes", person.screen) and re.search(r"OpenAI \(openai\)\s+no", person.screen)
    profile = store.read("settings")["llm.profiles"]["deepseek-reasoner"]
    assert profile == {"backend": "openai_compat", "provider": "deepseek", "model": "deepseek-reasoner", "params": {}}
    person.type("/quit")
    assert person.done.wait(20) and not person.error
    assert_key_nowhere(life, person, logfile)


def assert_key_nowhere(life, person, logfile):
    assert KEY not in person.screen
    assert all(ord(ch) < 128 for ch in person.term.stdout.getvalue())
    for row in call(life, "conversations.list"):
        assert KEY not in json.dumps(call(life, "conversations.read", row["conversation"]))
    assert not [line for line in log_lines(logfile) if KEY in line]
    data = paths.DATA_DIR
    leaks = [p for p in data.rglob("*") if p.is_file() and p.stat().st_size < 5_000_000 and p.name != "settings.json"
             and KEY.encode() in p.read_bytes()]
    assert not leaks, leaks


def test_effort_set_and_remove_change_the_profiles(life):
    person = Person(life)
    person.sees("/help")
    person.type("/model effort high")
    person.sees("effort for default: high")
    person.type("/model set temperature 0.3")
    person.sees("default: temperature = 0.3")
    person.type("/model set seed 7")
    person.sees("default: seed = 7")
    params = store.read("settings")["llm.profiles"]["default"]["params"]
    assert params == {"reasoning_effort": "high", "temperature": 0.3, "extra": {"seed": 7}}
    person.type("/model set seed none")
    person.sees("default: seed removed")
    person.type("/model effort off")
    person.sees("effort for default: off")
    person.type("/model effort max")
    person.sees("/model effort low, medium, high or off")
    person.type("/model set temperature 9")
    person.sees("temperature is a number from 0 to 2")
    person.type("/model set model gpt-4o")
    person.sees("model is not a parameter")
    assert store.read("settings")["llm.profiles"]["default"]["params"] == {"temperature": 0.3}
    person.type("/model")
    person.sees("effort off")
    person.type("/quit")
    assert person.done.wait(20) and not person.error
    # remove a profile, but not the default
    call(life, "client.add", "spare", "mock", "mock-thinker")
    person = Person(life)
    person.sees("/help")
    person.type("/model remove 1")
    person.sees("'default' is the default profile; make another one the default first")
    person.type("/model remove Spare")
    person.sees("removed the profile spare")
    assert list(store.read("settings")["llm.profiles"]) == ["default"]
    person.type("/model remove 5")
    person.sees("there is no profile 5")
    person.type("/model nonsense")
    person.sees("no profile is called 'nonsense'")
    person.type("/quit")
    assert person.done.wait(20) and not person.error
    # add_profile checks what it stores
    with pytest.raises(Failed, match="1 to 64 printable"):
        call(life, "client.add", "", "mock", "mock-1")
    with pytest.raises(Failed, match="stream is not a parameter"):
        call(life, "client.add", "x", "mock", "mock-1", params={"extra": {"stream": False}})
    with pytest.raises(Failed, match="reasoning_effort is low, medium or high"):
        call(life, "client.add", "x", "mock", "mock-1", params={"reasoning_effort": "max"})
    profiles = call(life, "client.add", "x", "mock", "mock-1", params={"top_p": 0.9, "extra": {"seed": 1}})
    assert profiles["x"]["params"] == {"top_p": 0.9, "extra": {"seed": 1}}
    with pytest.raises(Failed, match="already a profile called 'x'"):
        call(life, "client.add", "x", "mock", "mock-1")


def test_only_the_person_at_the_console_sets_a_key_and_it_shows_nowhere(life, logfile):
    call(life, "approvals.set_mode", "ask")
    person = Person(life)
    person.sees("/help")
    for method in ("client.set_key", "client.set_key_as_console"):    # the tags alone don't make it the person
        result, start = [], len(person.screen)
        worker = threading.Thread(target=lambda: result.append(_try(life, method, "groq", KEY)))
        worker.start()
        assert waits_for(lambda: "Change the API key for Groq" in person.screen[start:]), person.screen
        assert waits_for(lambda: "leave it) > " in person.screen[start:])   # the dialog is reading: the line is its own
        pick(person, "Deny")
        worker.join(20)
        assert isinstance(result[0], Denied), result
        assert KEY not in person.screen
    assert call(life, "openai_compat.keys")["groq"] is False
    start = len(person.screen)
    person.type("/model key groq")                                   # the person, at the console: no question
    answer(person, "API key for Groq", KEY)
    person.sees("the key for Groq is stored")
    assert "Change the API key" not in person.screen[start:]
    assert call(life, "openai_compat.keys")["groq"] is True
    person.type("/quit")
    assert person.done.wait(20) and not person.error
    assert_key_nowhere(life, person, logfile)
    # the key is asked in a dialog; a bad one is refused, not echoed
    person = Person(life)
    person.sees("/help")
    person.type("/model key openai")
    answer(person, "nothing else stores or prints it", KEY)
    person.sees("the key for OpenAI is stored")
    person.type("/model key anthropic")
    answer(person, "API key for Anthropic", "sk-ant bad key")                   # a space: refused, not echoed
    person.sees("was not stored: it has a space")
    assert "sk-ant" not in person.screen
    assert call(life, "openai_compat.keys")["openai"] is True
    assert call(life, "anthropic.keys") == {"anthropic": False}
    assert store.read("settings")["openai_compat.secret_openai_key"] == KEY
    c = store.read("settings")["console.current"]
    runs = [n["body"] for n in call(life, "conversations.read", c) if n["kind"] == "CommandRun"]
    run = next(r for r in runs if r["args"] == "key openai")
    assert run["command"] == "model" and run["output"] == "the key for OpenAI is stored"
    person.type("/quit")
    assert person.done.wait(20) and not person.error
    assert_key_nowhere(life, person, logfile)


def _try(life, method, *args):
    try:
        return call(life, method, *args)
    except Failed as exc:
        return exc


def test_add_a_custom_url_and_a_provider_that_lists_nothing(life):
    person = Person(life)
    person.sees("/help")
    person.type("/model add")
    pick(person, "a custom URL")
    answer(person, "Its OpenAI-compatible base URL", "http://127.0.0.1:9/v1")
    answer(person, "Does the server need an API key?", "n")
    answer(person, "The name the custom server knows the model by", "my-model")
    answer(person, "An empty line calls it my-model.", "mine")
    answer(person, "Make it the default?", "n")
    person.sees("added the profile mine: the custom server, model my-model")
    assert store.read("settings")["llm.profiles"]["mine"] == {
        "backend": "openai_compat", "provider": "custom", "model": "my-model", "base_url": "http://127.0.0.1:9/v1",
        "params": {}}
    person.type("/model add")
    pick(person, "Ollama (this computer)")
    person.sees("could not get Ollama (this computer)'s list of models")
    answer(person, "The model's id", "llama3.2")
    answer(person, "An empty line calls it llama3.2.", "mine")
    answer(person, "There is already a profile called mine. Replace it?", "n")
    person.sees("nothing added")
    assert store.read("settings")["llm.profiles"]["mine"]["model"] == "my-model"
    person.type("/quit")
    assert person.done.wait(20) and not person.error
