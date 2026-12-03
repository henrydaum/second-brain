"""The bundled agent's driver and the subagents plugin's background tasks (bundled/plugins/agent, subagents).
Loads the real bundled tree on a scratch data folder, with a scripted model backend in the workspace.

Plugin tests (see tests/README.md): words said while a turn runs are answered, not dropped; a task works in
the background and its report reaches the conversation that started it and wakes it; the agent can answer a
task and the task can finish itself; the back and forth stops at max_rounds (tenet 8: the backend is a member
of the kind llm_backend).
"""
import textwrap
import time

import pytest

from kernel import installs, paths, store
from kernel.dispatch import Dispatcher
from kernel.lifecycle import Lifecycle
from kernel.security import Chain

# A model that answers from the last message it is sent: "slow" streams for a while; "TASK", "ASK" and "PESTER"
# start a task that reports once, asks a question and then finishes, or asks forever; tools' answers are
# acknowledged; anything else is echoed. The context note (the date, the mode) is not what was said.
SCRIPTED = '''
    import time
    from kernel import Plugin, capability

    def start(title, prompt):
        return "", [{"id": "c1", "name": "start_task", "args": {"title": title, "prompt": prompt}}]

    def tool(name, **args):
        return "", [{"id": "c2", "name": name, "args": args}]

    class Scripted(Plugin):
        name = "scripted"

        @capability("scripted", kind="llm_backend", display_name="Scripted")
        def chat(self, sdk, request):
            last = [m for m in request["messages"] if m["role"] != "assistant"
                    and not str(m.get("content") or "").startswith("<context>")][-1]
            said = str(last.get("content") or "")
            calls = []
            if last["role"] == "tool":
                text = ("started it" if "Started task" in said else "stopping here" if "most allowed" in said
                        else "sent" if "Sent to task" in said else "bye" if "Finished" in said else "ok")
            elif "final report" in said:
                text = "all done"
            elif "found 42" in said:
                text = "the task found 42"
            elif "which folder?" in said:
                text, calls = tool("message_task", task="1", text="the docs folder")
            elif "what next?" in said:
                text, calls = tool("message_task", task="1", text="go on")
            elif said.startswith("TASK"):
                text, calls = start("Number hunt", "look for the number")
            elif said.startswith("ASK"):
                text, calls = start("Asker", "ask me something")
            elif said.startswith("PESTER"):
                text, calls = start("Pest", "keep asking")
            elif said.endswith("look for the number"):
                text = "found 42"
            elif said.endswith("ask me something"):
                text = "which folder?"
            elif said.endswith("the docs folder"):
                text, calls = tool("finish_task", report="done in docs")
            elif said.endswith("keep asking") or said.endswith("go on"):
                text = "what next?"
            else:
                text = "re: " + said
            if said == "slow":
                for _ in range(10):
                    time.sleep(0.1)
                    yield {"type": "text", "delta": "."}
            yield {"type": "done", "text": text, "tool_calls": calls, "usage": {}, "model": "scripted-1"}
'''


@pytest.fixture
def life(tmp_path, logfile, monkeypatch):
    paths.relocate(tmp_path / "data")                         # no bundled=: the real bundled plugins load
    paths.ensure_layout()
    monkeypatch.setattr(installs, "PIP", lambda args: (0, ""))
    store.write("settings", {"kernel.approval_mode": "yolo", "subagents.max_rounds": 2,
                             "llm.profiles": {"default": {"backend": "scripted", "model": "scripted-1", "params": {}}}})
    folder = paths.WORKSPACE.path / "plugins"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "scripted.py").write_text(textwrap.dedent(SCRIPTED))
    d = Dispatcher()
    life = Lifecycle(d)
    life.start()
    yield life
    life.stop()
    d.close()


def call(life, method, *args, **kwargs):
    return life.dispatcher.dispatch(Chain("user"), method, list(args), kwargs)


def said(life, conversation):
    """The model's answers in text, in order."""
    return [n["body"]["text"] for n in call(life, "conversations.read", conversation)
            if n["kind"] == "ModelSaid" and n["body"]["text"] and not n["body"]["tool_calls"]]


def settle(life, check, seconds=20):
    """Wait until check() is true; the turns run on the agent's threads."""
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if check():
            return
        time.sleep(0.05)
    raise AssertionError("timed out")


def test_words_said_while_a_turn_runs_are_answered(life):
    c = call(life, "conversations.create", "chat")
    call(life, "agent.say", c, "slow")
    settle(life, lambda: call(life, "agent.status", c)["running"])
    call(life, "agent.say", c, "and this")                    # mid-turn: taken in, not dropped
    settle(life, lambda: "re: and this" in said(life, c) and not call(life, "agent.status", c)["running"])
    assert said(life, c)[0] == "re: slow" and said(life, c)[-1] == "re: and this"


def test_a_task_reports_back_and_wakes_its_parent(life):
    c = call(life, "conversations.create", "chat")
    call(life, "agent.say", c, "TASK please")
    settle(life, lambda: "the task found 42" in said(life, c))
    tasks = call(life, "subagents.tasks", c)
    assert [(t["title"], t["state"], t["why"]) for t in tasks] == [("Number hunt", "paused", "ready")]
    task = tasks[0]["task"]
    assert call(life, "conversations.info", task)["meta"]["kind"] == "task"
    assert said(life, task) == ["found 42"]
    back = [n["body"] for n in call(life, "conversations.read", c) if n["kind"] == "SubagentReturned"]
    assert len(back) == 1 and back[0]["child"] == task and back[0]["report"] == "found 42" and "failed" not in back[0]
    assert not back[0]["final"]
    assert said(life, c) == ["started it", "the task found 42"]   # the report woke a turn of its own


def test_the_agent_answers_a_task_and_the_task_finishes(life):
    c = call(life, "conversations.create", "chat")
    call(life, "agent.say", c, "ASK please")
    settle(life, lambda: "all done" in said(life, c))
    [task] = call(life, "subagents.tasks", c)
    assert (task["state"], task["why"], task["ended_by"]) == ("ended", "finished", "task")
    back = [n["body"] for n in call(life, "conversations.read", c) if n["kind"] == "SubagentReturned"]
    assert [(b["report"], b["final"]) for b in back] == [("which folder?", False), ("done in docs", True)]
    words = [n["body"] for n in call(life, "conversations.read", task["task"]) if n["kind"] == "UserSaid"]
    assert [w.get("from") for w in words][-2:] == ["agent", "agent"] and words[-1]["text"] == "the docs folder"


def test_the_back_and_forth_stops_at_max_rounds(life):
    c = call(life, "conversations.create", "chat")
    call(life, "agent.say", c, "PESTER please")
    settle(life, lambda: "stopping here" in said(life, c) and not call(life, "agent.status", c)["running"])
    back = [n for n in call(life, "conversations.read", c) if n["kind"] == "SubagentReturned"]
    assert len(back) == 2                                      # max_rounds is 2: the second report is not answered
    [task] = call(life, "subagents.tasks", c)
    assert task["state"] == "paused"
