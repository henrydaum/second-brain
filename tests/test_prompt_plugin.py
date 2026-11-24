"""The bundled prompt plugin (bundled/plugins/prompt) and how the agent uses it: a system text that
stays byte-identical from step to step, and a context note that lands in the conversation only when
the facts change. Runs on the mock model through the real plugins on a scratch floor.

Plugin tests (see tests/README.md): prompt members are a kind (tenet 8); the rest is the plugin's own
promise of a cache-friendly prompt, end to end.
"""
import datetime
import textwrap

import pytest

from floor import installs, paths, store
from floor.dispatch import Dispatcher
from floor.lifecycle import Lifecycle
from floor.policy import Chain

# Drives turns, records what the model was sent, and offers prompt members of both kinds.
DRIVER = '''
    from secondbrain import Plugin, capability

    class Driver(Plugin):
        name = "driver"
        requires = ["agent", "conversations", "prompt"]

        def on_load(self, sdk):
            self.sent = []
            self.mood = "calm"

        @capability("driver")
        def say(self, sdk, text, title=""):
            c = sdk.conversations.create(title)
            sdk.conversations.act(c, "UserSaid", {"text": text})
            return c

        @capability("driver")
        def run(self, sdk, conversation):
            return list(sdk.agent.turn(conversation))

        @capability("driver")
        def set_mood(self, sdk, mood):
            self.mood = mood

        @capability("driver")
        def sent_messages(self, sdk):
            return self.sent

        @capability("driver", kind="hook", points=["before_model"])
        def record(self, sdk, event):
            self.sent.append(event["messages"])

        @capability("driver", kind="prompt", where="context", order=10)
        def mood_line(self, sdk, conversation):
            return "Mood: " + self.mood

        @capability("driver", kind="prompt", order=20)
        def second(self, sdk, conversation):
            return "SYSTEM-B from the driver"

        @capability("driver", kind="prompt", order=5)
        def first(self, sdk, conversation):
            return "SYSTEM-A from the driver"

        @capability("driver", kind="prompt")
        def nothing(self, sdk, conversation):
            return None

        @capability("driver", kind="prompt", where="context")
        def broken(self, sdk, conversation):
            raise RuntimeError("this member is broken")

        @capability("driver", kind="prompt", where="nowhere")
        def misplaced(self, sdk, conversation):
            return "MISPLACED"
'''

# Two tool plugins whose prompt keywords must come out sorted by tool name and de-duplicated.
ZULU = '''
    from secondbrain import Plugin, capability

    class Zulu(Plugin):
        name = "zulu"

        @capability("zulu", kind="tool", prompt="KEYWORD-ZULU: last by name.")
        def ping(self, sdk):
            """Answer pong."""
            return "pong"

        @capability("zulu", kind="tool", prompt="KEYWORD-ALPHA: first by name.")
        def echo(self, sdk, text: str):
            """Echo.

            Args:
                text: What to echo.
            """
            return text
'''

ALPHA = '''
    from secondbrain import Plugin, capability

    class Alpha(Plugin):
        name = "alpha"

        @capability("alpha", kind="tool", prompt="KEYWORD-ALPHA: first by name.")
        def look(self, sdk):
            """Look around."""
            return "nothing here"
'''


def put(name, text):
    folder = paths.WORKSPACE.path / "plugins"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.py"
    path.write_text(textwrap.dedent(text))
    return path


def start(tmp_path, monkeypatch, settings=None):
    paths.relocate(tmp_path / "data")
    paths.ensure_layout()
    monkeypatch.setattr(installs, "PIP", lambda args: (0, ""))
    store.write("settings", {"floor.approval_mode": "yolo", "agent.max_steps": 4, **(settings or {})})
    put("driver", DRIVER)
    put("zulu", ZULU)
    put("alpha", ALPHA)
    (paths.WORKSPACE.path / "hello.txt").write_text("hi\n")
    d = Dispatcher()
    life = Lifecycle(d)
    life.start()
    return life, d


@pytest.fixture
def life(tmp_path, logfile, monkeypatch):
    life, d = start(tmp_path, monkeypatch)
    yield life
    life.stop()
    d.close()


def call(life, method, *args, **kwargs):
    return life.dispatcher.dispatch(Chain("user"), method, list(args), kwargs)


def kinds(nodes):
    return [n["kind"] for n in nodes]


def notes(nodes):
    return [n for n in nodes if n["kind"] == "ContextNoted"]


# --- build --------------------------------------------------------------------------------------

def test_build_gives_a_stable_system_and_the_facts_as_context(life):
    c = call(life, "driver.say", "say hi", "Weekend plans")
    first, again = call(life, "prompt.build", c), call(life, "prompt.build", c)
    assert first == again                                                       # the same inputs, the same bytes
    system = first["system"]
    assert system.startswith("You are Second Brain")                            # system.md
    assert "Workspace: " + str(paths.WORKSPACE.path) in system and "Platform: " in system
    assert "AGENT_GUIDE.md" in system and "SDK.md" in system
    assert system.index("SYSTEM-A") < system.index("SYSTEM-B")                  # by order
    assert "MISPLACED" not in system and "Mood:" not in system
    today = datetime.date.today()
    assert today.strftime("%A") not in system and str(today.year) not in system  # nothing that changes per day
    context = first["context"].splitlines()
    assert context[0] == "Mood: calm"                                           # members first, then the plugin's facts
    assert context[1] == f"Today: {today:%A} {today.day} {today:%B} {today.year}"
    assert context[2].startswith("Approval mode: yolo")
    assert context[3] == "Conversation title: Weekend plans"
    assert len(context) == 4                                                    # the broken member left nothing
    assert all(line.isascii() for line in context)
    # the prompt plugin defines the kind "prompt"
    states = {p["name"]: p["state"] for p in life.list()}
    assert states["prompt"] == "active" and states["driver"] == "active", states
    kind = {k["name"]: k for k in call(life, "kinds.defined")}["prompt"]
    assert kind["definer"] == "prompt" and kind["meta"] == {"where": "system", "order": 500}
    # tool prompt keywords are sorted by tool name and said once
    system = call(life, "prompt.build", call(life, "driver.say", "say hi"))["system"]
    assert system.count("KEYWORD-ALPHA") == 1                                   # alpha.look and zulu.echo share it
    assert system.index("KEYWORD-ALPHA") < system.index("KEYWORD-ZULU")         # alpha.look < zulu.ping
    assert system.index("KEYWORD-ZULU") < system.index("SYSTEM-A")              # tools before prompt members


def test_the_system_text_setting_replaces_system_md(tmp_path, logfile, monkeypatch):
    life, d = start(tmp_path, monkeypatch, {"prompt.system_text": "You are a test double."})
    try:
        system = call(life, "prompt.build", call(life, "driver.say", "say hi"))["system"]
        assert system.startswith("You are a test double.\n\nWorkspace: ")
        assert "You are Second Brain" not in system
    finally:
        life.stop()
        d.close()


# --- the agent: one system text, a note only when the facts change ---------------------------------

def test_the_system_message_is_byte_identical_across_steps_and_turns(life):
    c = call(life, "driver.say", 'use tools__list_files args {"pattern": "*.txt"}')
    call(life, "driver.run", c)
    call(life, "conversations.act", c, "UserSaid", {"text": "say again"})
    call(life, "driver.run", c)
    sent = call(life, "driver.sent_messages")
    assert len(sent) == 3                                                       # tool step, answer step, second turn
    systems = {m[0]["content"] for m in sent}
    assert len(systems) == 1 and all(m[0]["role"] == "system" for m in sent)
    assert sent[0] == sent[1][:len(sent[0])]                                    # each step only adds at the tail
    assert sent[1] == sent[2][:len(sent[1])]


def test_the_context_note_is_appended_only_when_it_changes(life):
    c = call(life, "driver.say", 'use tools__list_files args {"pattern": "*.txt"}')
    call(life, "driver.run", c)                                                 # two steps, the same facts
    nodes = call(life, "conversations.read", c)
    assert len(notes(nodes)) == 1
    assert kinds(nodes)[:3] == ["UserSaid", "TurnBegan", "ContextNoted"]
    assert notes(nodes)[0]["by"] == "agent" and "Mood: calm" in notes(nodes)[0]["body"]["text"]
    call(life, "conversations.act", c, "UserSaid", {"text": "say same facts"})
    call(life, "driver.run", c)
    assert len(notes(call(life, "conversations.read", c))) == 1                 # nothing changed: no new note
    call(life, "driver.set_mood", "curious")
    call(life, "conversations.act", c, "UserSaid", {"text": "say new facts"})
    events = call(life, "driver.run", c)
    nodes = call(life, "conversations.read", c)
    assert len(notes(nodes)) == 2
    assert kinds(nodes)[-4:] == ["TurnBegan", "ContextNoted", "ModelSaid", "TurnEnded"]
    assert "Mood: curious" in notes(nodes)[-1]["body"]["text"]
    assert [e["node"]["kind"] for e in events if e["type"] == "node"][:2] == ["TurnBegan", "ContextNoted"]
    last = call(life, "driver.sent_messages")[-1]
    assert last[-1] == {"role": "user", "content": "<context>\n" + notes(nodes)[-1]["body"]["text"] + "\n</context>"}
    assert last[-2] == {"role": "user", "content": "say new facts"}
    assert nodes[-2]["body"]["text"] == "new facts"                             # the mock read past the note
    # while a turn is open, ContextNoted is the turn opener's alone
    c = call(life, "driver.say", "say hi")
    node = call(life, "conversations.act", c, "ContextNoted", {"text": "Today: someday"})
    assert node["kind"] == "ContextNoted" and call(life, "conversations.read", c)[-1]["id"] == node["id"]
    call(life, "conversations.act", c, "TurnBegan", {})
    with pytest.raises(Exception) as err:
        life.dispatcher.dispatch(Chain("driver"), "conversations.act", [c, "ContextNoted", {"text": "x"}], {})
    assert "ContextNoted" in str(err.value)


# --- reasoning ------------------------------------------------------------------------------------

def test_reasoning_is_kept_but_never_sent_back():
    import importlib.util
    spec = importlib.util.spec_from_file_location("agent_compose", paths.ROOT_DIR / "bundled/plugins/agent/compose.py")
    compose = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(compose)
    said = {"kind": "ModelSaid", "body": {"text": "four", "tool_calls": [], "reasoning": "two and two make four"}}
    noted = {"kind": "ContextNoted", "body": {"text": "Today: Monday"}}
    out = compose.messages([{"kind": "UserSaid", "body": {"text": "2+2?"}}, said, noted])
    assert out == [{"role": "user", "content": "2+2?"}, {"role": "assistant", "content": "four"},
                   {"role": "user", "content": "<context>\nToday: Monday\n</context>"}]
    assert compose.last_context([noted, said]) == "Today: Monday" and compose.last_context([said]) == ""
    replayed = {"kind": "ModelSaid", "body": {"text": "", "tool_calls": [], "reasoning": "secret", "replay": [{"sig": "x"}]}}
    assert compose.messages([replayed]) == [{"role": "assistant", "content": "", "replay": [{"sig": "x"}]}]
