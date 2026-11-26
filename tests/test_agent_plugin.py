"""The bundled agent plugin (bundled/plugins/agent): the turn loop on the mock model, through the
real conversations, llm, mock and tools plugins on a scratch kernel. A workspace plugin drives the
agent the way a front end will (it reads the turn's stream) and records what the hooks see.

Plugin tests (see tests/README.md): the agent's turn end to end. Subagents under lockdown pin tenet 4
(nobody to answer means no; a child is refused what its parent was asked).
"""
import json
import os
import sys
import textwrap

import pytest

from kernel import installs, paths, store
from kernel.dispatch import Dispatcher
from kernel.lifecycle import Lifecycle
from kernel.security import Chain

# Drives the agent and records hook events. turn_ending sends the model back once when asked.
DRIVER = '''
    from kernel import Plugin, capability

    class Driver(Plugin):
        name = "driver"
        requires = ["agent", "conversations"]

        def on_load(self, sdk):
            self.seen = []
            self.shown = []
            self.sent_back = 0

        @capability("driver")
        def say(self, sdk, text, title=""):
            c = sdk.conversations.create(title)
            sdk.conversations.act(c, "UserSaid", {"text": text})
            return c

        @capability("driver")
        def run(self, sdk, conversation, stop_after_deltas=0):
            events, deltas = [], 0
            for event in sdk.agent.turn(conversation):
                events.append(event)
                if event["type"] == "text":
                    deltas += 1
                    if stop_after_deltas and deltas == stop_after_deltas:
                        sdk.agent.stop(conversation)
            return events

        @capability("driver")
        def interject(self, sdk, conversation, text):
            events = []
            for event in sdk.agent.turn(conversation):
                events.append(event)
                if event["type"] == "text" and len([e for e in events if e["type"] == "text"]) == 1:
                    sdk.conversations.act(conversation, "UserSaid", {"text": text})   # typed while the answer streams
            return events

        @capability("driver")
        def busy(self, sdk, conversation):
            first = sdk.agent.turn(conversation)
            it = iter(first)
            opened = next(it)                               # TurnBegan landed: the turn is open
            try:
                list(sdk.agent.turn(conversation))
                code = None
            except sdk.Failed as exc:
                code = exc.code
            status = sdk.agent.status(conversation)
            rest = list(it)
            return {"opened": opened, "code": code, "status": status, "last": rest[-1]}

        @capability("driver")
        def events(self, sdk):
            return self.seen

        @capability("driver", kind="frontend")
        def show(self, sdk, event):
            self.shown.append(event)

        @capability("driver")
        def notices(self, sdk):
            return self.shown

        @capability("driver", kind="prompt", where="system")
        def watching(self, sdk, conversation):
            return "Remember: the driver is watching."

        @capability("driver", kind="hook", points=["before_model", "before_tool", "turn_ending"], order=50)
        def on_hook(self, sdk, event):
            point = event["point"]
            self.seen.append({"point": point, "scope": dict(sdk.context),
                              "messages": event.get("messages"), "text": event.get("text")})
            if point == "turn_ending" and "send me back" in (event.get("text") or "") and not self.sent_back:
                self.sent_back += 1
                return {"send_back": "say second time"}
            return None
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
    store.write("settings", {"kernel.approval_mode": "yolo", "agent.max_steps": 2})
    put("driver", DRIVER)
    (paths.WORKSPACE.path / "hello.txt").write_text("hi\n")
    d = Dispatcher()
    life = Lifecycle(d)
    life.start()
    yield life
    life.stop()
    d.close()


def call(life, method, *args, **kwargs):
    return life.dispatcher.dispatch(Chain("user"), method, list(args), kwargs)


def kinds(nodes):
    return [n["kind"] for n in nodes]


def node_kinds(events):
    return [e["node"]["kind"] for e in events if e["type"] == "node"]


# --- loading and the kind -------------------------------------------------------------------------

# --- turns ---------------------------------------------------------------------------------------

def test_a_text_turn_streams_and_lands_in_the_log(life):
    c = call(life, "driver.say", "please say hello there world")
    events = call(life, "driver.run", c)
    assert [e["delta"] for e in events if e["type"] == "text"] == ["hello ", "there ", "world"]
    assert node_kinds(events) == ["TurnBegan", "ContextNoted", "ModelSaid", "TurnEnded"]
    assert {k: events[-1][k] for k in ("type", "reason", "detail")} == {"type": "done", "reason": "completed", "detail": ""}
    assert events[-1]["usage"]["calls"] == 1 and events[-1]["usage"]["input"] > 0     # the turn's tokens, summed
    nodes = call(life, "conversations.read", c)
    assert kinds(nodes) == ["UserSaid", "TurnBegan", "ContextNoted", "ModelSaid", "TurnEnded"]
    said = nodes[3]
    assert said["body"]["text"] == "hello there world" and said["by"] == "agent" and said["turn"] == nodes[1]["id"]
    assert said["body"]["usage"]["output_tokens"] > 0
    assert call(life, "conversations.phase", c)["turn_open"] is False
    assert call(life, "agent.status", c)["running"] is False
    # the agent defines the kind "tool"; the tools and subagents plugins are members
    states = {p["name"]: p["state"] for p in life.list()}
    assert states["agent"] == "active" and states["tools"] == "active" and states["driver"] == "active", states
    assert states["subagents"] == "active", states
    kind = {k["name"]: k for k in call(life, "kinds.defined")}["tool"]
    assert kind["definer"] == "agent"
    assert kind["meta"] == {"exclusive": False, "prompt": "", "schema": None}
    members = {m["name"]: m for m in call(life, "kinds.list", "tool")}
    assert "tools.read_file" in members and "subagents.spawn_subagent" in members
    assert members["tools.run_command"]["meta"]["exclusive"] is True
    assert call(life, "agent.status", "c-none") == {"running": False, "step": 0, "turn": None, "stopping": False}


def test_a_tool_call_runs_through_the_tools_plugin(life):
    c = call(life, "driver.say", 'use tools__list_files args {"pattern": "*.txt"}')
    events = call(life, "driver.run", c)
    # the mock asks for the tool, then says what it returned
    assert node_kinds(events) == ["TurnBegan", "ContextNoted", "ModelSaid", "ToolCalled", "ToolAnswered", "ModelSaid",
                                  "TurnEnded"]
    assert events[-1]["reason"] == "completed"
    results = [e for e in events if e["type"] == "tool_result"]
    assert len(results) == 1 and "hello.txt" in results[0]["result"] and results[0]["tool"] == "tools__list_files"
    nodes = call(life, "conversations.read", c)
    called, answered = nodes[4], nodes[5]
    assert called["body"]["tool"] == "tools__list_files" and called["body"]["args"] == {"pattern": "*.txt"}
    assert answered["body"]["call_id"] == called["body"]["call_id"] and answered["body"]["error"] is None
    assert "hello.txt" in answered["body"]["result"]
    calls = [e for e in call(life, "driver.events") if e["point"] == "before_tool"]
    assert calls and calls[0]["scope"]["conversation"] == c and calls[0]["scope"]["turn"] == nodes[1]["id"]


def test_hooks_shape_the_prompt_and_send_the_model_back(life):
    c = call(life, "driver.say", "say send me back")
    events = call(life, "driver.run", c)
    assert events[-1]["reason"] == "completed"
    nodes = call(life, "conversations.read", c)
    assert kinds(nodes) == ["UserSaid", "TurnBegan", "ContextNoted", "ModelSaid", "UserSaid", "ModelSaid", "TurnEnded"]
    assert nodes[4]["body"] == {"text": "say second time", "attachments": [], "hook": True} and nodes[4]["by"] == "agent"
    assert nodes[5]["body"]["text"] == "second time"
    seen = call(life, "driver.events")
    points = [e["point"] for e in seen]
    assert points == ["before_model", "turn_ending", "before_model", "turn_ending"]
    system = seen[0]["messages"][0]
    assert system["role"] == "system" and "Remember: the driver is watching." in system["content"]
    assert "Second Brain" in system["content"]
    assert seen[0]["messages"][1] == {"role": "user", "content": "say send me back"}
    assert seen[0]["messages"][2]["content"].startswith("<context>\n")
    assert seen[2]["messages"][0] == system                                        # the same system text at every step
    assert all(e["scope"]["conversation"] == c for e in seen)


def test_stop_cuts_the_model_short(life):
    c = call(life, "driver.say", "say " + " ".join(f"w{i}" for i in range(40)))
    events = call(life, "driver.run", c, stop_after_deltas=3)
    assert events[-1]["reason"] == "cancelled"
    deltas = [e for e in events if e["type"] == "text"]
    assert 3 <= len(deltas) < 40
    nodes = call(life, "conversations.read", c)
    assert kinds(nodes) == ["UserSaid", "TurnBegan", "ContextNoted", "ModelSaid", "TurnEnded"]
    assert nodes[3]["body"]["interrupted"] is True and nodes[3]["body"]["text"].startswith("w0 w1 w2")
    assert nodes[4]["body"]["reason"] == "cancelled"
    assert call(life, "agent.stop", c) is False                                    # nothing runs now


def test_a_reader_that_lets_go_mid_answer_ends_the_turn_there(life):
    c = call(life, "driver.say", "say " + " ".join(f"w{i}" for i in range(40)))
    turn = call(life, "agent.turn", c)
    while call(life, "stream.next", turn)["items"][0]["type"] != "text":
        pass
    call(life, "stream.close", turn)                                               # the turn's finally runs in this call
    assert call(life, "agent.status", c)["running"] is False
    last = call(life, "conversations.read", c)[-1]
    assert last["kind"] == "TurnEnded" and last["body"]["reason"] == "cancelled"


def test_forty_tools_at_once_are_all_answered(life):
    many = " and ".join(["use tools__list_files args {}"] * 40)                    # more than the kernel's threads per plugin
    events = call(life, "driver.run", call(life, "driver.say", many))
    results = [e for e in events if e["type"] == "tool_result"]
    assert len(results) == 40 and not [r for r in results if r.get("error")], results[:2]
    assert events[-1]["reason"] in ("completed", "blocked")                        # the turn went on (two steps allowed here)


def test_one_turn_at_a_time_but_the_person_can_type_during_it(life):
    c = call(life, "driver.say", "say one two three")
    out = call(life, "driver.busy", c)
    assert out["opened"]["node"]["kind"] == "TurnBegan"
    assert out["code"] == "busy"
    assert out["status"]["running"] is True and out["status"]["turn"] == out["opened"]["node"]["id"]
    assert out["last"]["reason"] == "completed"
    assert kinds(call(life, "conversations.read", c)) == ["UserSaid", "TurnBegan", "ContextNoted", "ModelSaid", "TurnEnded"]
    # words typed while the answer streams are answered in the same turn
    c = call(life, "driver.say", "say one two three four five")
    events = call(life, "driver.interject", c, "say late answer")
    assert events[-1]["reason"] == "completed"
    nodes = call(life, "conversations.read", c)
    assert kinds(nodes) == ["UserSaid", "TurnBegan", "ContextNoted", "UserSaid", "ModelSaid", "ModelSaid", "TurnEnded"]
    assert nodes[4]["body"]["text"] == "one two three four five" and nodes[5]["body"]["text"] == "late answer"


def test_compaction_when_the_context_limit_is_tiny(life, logfile):
    store.write("settings", {"kernel.approval_mode": "yolo", "agent.max_steps": 2, "agent.context_limit": 10})
    life.stop()
    life.start()
    c = call(life, "driver.say", "say alpha beta gamma delta")
    call(life, "driver.run", c)
    call(life, "conversations.act", c, "UserSaid", {"text": "say epsilon zeta eta theta"})
    events = call(life, "driver.run", c)
    assert events[-1]["reason"] == "completed"
    nodes = call(life, "conversations.read", c)
    assert "Compacted" in kinds(nodes)
    compacted = next(n for n in nodes if n["kind"] == "Compacted")
    assert compacted["by"] == "agent" and compacted["body"]["summary"] == "alpha beta gamma delta"   # the mock's "say" reading of the transcript
    assert kinds(nodes) == ["Compacted", "TurnBegan", "ContextNoted", "ModelSaid", "TurnEnded", "UserSaid", "TurnBegan",
                            "ModelSaid", "TurnEnded"]
    assert compacted["body"]["covers"] == [nodes[1]["parent"], nodes[1]["parent"]]     # it stands for the first UserSaid
    before_model = [e for e in call(life, "driver.events") if e["point"] == "before_model"]
    assert before_model                                                            # the driver's hook still ran
    for word in ("iota", "kappa", "lambda"):                                       # and again, turn after turn: the new
        call(life, "conversations.act", c, "UserSaid", {"text": f"say {word}"})    # summary takes the old one's place
        assert call(life, "driver.run", c)[-1]["reason"] == "completed"
        nodes = call(life, "conversations.read", c)
        assert kinds(nodes).count("Compacted") == 1 and nodes[0]["kind"] == "Compacted" and len(nodes) < 12, kinds(nodes)
    assert "not legal" not in logfile.read_text()                                  # no compaction was refused on the way


def test_a_turn_left_open_by_a_run_that_died_is_closed_by_the_next(life):
    c = call(life, "driver.say", "say " + " ".join(f"w{i}" for i in range(40)))
    turn = call(life, "agent.turn", c)                                             # a turn starts, and the app dies under it:
    while call(life, "stream.next", turn)["items"][0]["type"] != "text":           # nothing ever reads this stream again
        pass
    d = Dispatcher()
    again = Lifecycle(d)                                                           # the next start, on the same data folder
    again.start()
    try:
        assert call(again, "conversations.phase", c)["turn_open"] is True
        call(again, "conversations.act", c, "UserSaid", {"text": "say after restart"})
        events = call(again, "driver.run", c)
        assert events[-1]["reason"] == "completed"
        nodes = call(again, "conversations.read", c)
        assert kinds(nodes) == ["UserSaid", "TurnBegan", "ContextNoted", "UserSaid", "TurnEnded", "TurnBegan", "ModelSaid",
                                "TurnEnded"]
        assert nodes[4]["body"]["reason"] == "cancelled" and nodes[-1]["body"]["reason"] == "completed"
        assert nodes[-2]["body"]["text"] == "after restart"
    finally:
        again.stop()
        d.close()


def test_a_conversation_longer_than_the_model_can_read_is_compacted(life):
    long = "say " + " ".join(w * 2000 for w in "abc")                              # about 1,500 tokens; mock-small reads 8,000,
    for model in ("mock-small", "mock-unlisted"):                                  # far below the default context_limit
        store.write("settings", {"kernel.approval_mode": "yolo", "agent.max_steps": 2,
                                 "llm.profiles": {"default": {"backend": "mock", "model": model, "params": {}}}})
        life.stop()
        life.start()
        c = call(life, "driver.say", long)
        reasons = [call(life, "driver.run", c)[-1]["reason"]]
        for _ in range(5):                                                         # the size is known and kept under; or it is
            call(life, "conversations.act", c, "UserSaid", {"text": long})         # not (the mock reads an unlisted model as
            reasons.append(call(life, "driver.run", c)[-1]["reason"])              # mock-small), and its refusal is answered
        assert reasons == ["completed"] * 6, (model, reasons)                      # by compacting and asking once more
        assert "Compacted" in kinds(call(life, "conversations.read", c))


def test_spawn_subagent_forks_runs_and_reports(life):
    c = call(life, "driver.say", 'use subagents__spawn_subagent args {"prompt": "say child report ready", "title": "kid"}')
    events = call(life, "driver.run", c)
    results = [e for e in events if e["type"] == "tool_result"]
    assert results[0]["result"] == "child report ready"
    nodes = call(life, "conversations.read", c)
    assert kinds(nodes)[:8] == ["UserSaid", "TurnBegan", "ContextNoted", "ModelSaid", "ToolCalled", "Forked",
                                "SubagentSpawned", "SubagentReturned"]
    child = nodes[5]["body"]["child"]
    assert nodes[6]["body"] == {"child": child, "prompt": "say child report ready"}
    assert nodes[7]["body"] == {"child": child, "report": "child report ready"}
    child_nodes = call(life, "conversations.read", child)
    assert kinds(child_nodes) == ["UserSaid", "UserSaid", "TurnBegan", "ContextNoted", "ModelSaid", "TurnEnded"]   # the parent's ask, then its own
    assert child_nodes[0]["id"] == nodes[0]["id"]                                  # shared by reference, forked before the turn
    listed = {row["conversation"]: row for row in call(life, "conversations.list")}
    assert listed[child]["title"] == "kid" and listed[child]["parent_conversation"] == c
    notices = call(life, "driver.notices")
    assert [(n["type"], n["conversation"]) for n in notices] == [("notice", c)]   # the parent's turn; none for the child
    # a subagent without a title is named after its prompt
    c = call(life, "driver.say", 'use subagents__spawn_subagent args {"prompt": "say child report ready"}')
    call(life, "driver.run", c)
    child = next(n["body"]["child"] for n in call(life, "conversations.read", c) if n["kind"] == "Forked")
    listed = {row["conversation"]: row["title"] for row in call(life, "conversations.list")}
    assert listed[child] == "Subagent: say child report ready"


# --- subagents work under lockdown ---------------------------------------------------------------

class Person:
    """Answers approval questions from a list; records each one asked."""
    def __init__(self):
        self.answers, self.asked = [], []

    def __call__(self, dialog):
        self.asked.append(dialog.question)
        return self.answers.pop(0) if self.answers else "no"


@pytest.fixture
def asking(tmp_path, logfile, monkeypatch):
    paths.relocate(tmp_path / "data")
    paths.ensure_layout()
    monkeypatch.setattr(installs, "PIP", lambda args: (0, ""))
    store.write("settings", {"kernel.approval_mode": "ask", "agent.max_steps": 1})
    put("driver", DRIVER)
    person = Person()
    d = Dispatcher(answerer=person)
    life = Lifecycle(d)
    life.person = person
    life.start()
    yield life
    life.stop()
    d.close()


def test_a_subagent_is_refused_what_its_parent_is_asked(asking, tmp_path):
    python = "python3" if os.name != "nt" else sys.executable                       # on Windows python3 may be a Store stub
    command = json.dumps({"command": [python, "-c", "print(41 + 1)"]})
    asking.person.answers = ["once"]
    c = call(asking, "driver.say", "use tools__run_command args " + command)
    events = call(asking, "driver.run", c)
    result = [e for e in events if e["type"] == "tool_result"][0]
    assert "42" in result["result"], result                                        # the parent's own tool asked, and ran
    asked = lambda: [q for q in asking.person.asked if "41 + 1" in q.detail]      # (the vcs hook asks about git too)
    assert len(asked()) == 1
    prompt = json.dumps({"prompt": "use tools__run_command args " + command})
    c = call(asking, "driver.say", "use subagents__spawn_subagent args " + prompt)
    events = call(asking, "driver.run", c)
    report = [e for e in events if e["type"] == "tool_result"][0]["result"]
    child = [n for n in call(asking, "conversations.read", c) if n["kind"] == "SubagentReturned"][0]["body"]["child"]
    answered = [n for n in call(asking, "conversations.read", child) if n["kind"] == "ToolAnswered"]
    assert answered and answered[0]["body"]["error"].startswith("refused:"), answered
    assert "lockdown" in answered[0]["body"]["error"] and "blocked" in report
    assert len(asked()) == 1                                                       # the child's was never put to the person
    # two tools at once in a helper's turn run on threads of the agent's: they are the helper's calls all the same
    writes = " and ".join("use tools__write_file args " + json.dumps({"path": str(tmp_path / f"out{i}"), "text": "x"}) for i in (1, 2))
    c = call(asking, "driver.say", "use subagents__spawn_subagent args " + json.dumps({"prompt": writes}))
    call(asking, "driver.run", c)
    child = [n for n in call(asking, "conversations.read", c) if n["kind"] == "SubagentReturned"][0]["body"]["child"]
    answered = [n for n in call(asking, "conversations.read", child) if n["kind"] == "ToolAnswered"]
    assert len(answered) == 2 and all("lockdown" in n["body"].get("error", "") for n in answered), answered
    assert not [q for q in asking.person.asked if "out1" in q.detail or "out2" in q.detail]
