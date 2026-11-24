"""The subagents plugin's delegate tool, end to end: real bundled plugins, the mock model, a scratch kernel.

Plugin tests (see tests/README.md): several helpers run at once, their reports come back numbered and
titled, a failing helper is reported rather than fatal, a fresh helper starts from its brief alone,
and stopping the parent's turn stops the helpers.
"""
import json
import textwrap
import threading
import time

import pytest

from kernel import installs, paths, store
from kernel.dispatch import Dispatcher
from kernel.lifecycle import Lifecycle
from kernel.security import Chain

DRIVER = '''
    from kernel import Plugin, capability

    class Driver(Plugin):
        name = "driver"
        requires = ["agent", "conversations"]

        @capability("driver")
        def say(self, sdk, text):
            c = sdk.conversations.create("")
            sdk.conversations.act(c, "UserSaid", {"text": text})
            return c

        @capability("driver")
        def run(self, sdk, conversation):
            return list(sdk.agent.turn(conversation))
'''

ENDING = "Finish with a short report: what you found or did, how you checked it, and what you are unsure of."


@pytest.fixture
def life(tmp_path, logfile, monkeypatch):
    paths.relocate(tmp_path / "data")                         # no bundled=: the real bundled plugins load
    paths.ensure_layout()
    monkeypatch.setattr(installs, "PIP", lambda args: (0, ""))
    store.write("settings", {"kernel.approval_mode": "yolo", "agent.max_steps": 2})
    folder = paths.WORKSPACE.path / "plugins"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "driver.py").write_text(textwrap.dedent(DRIVER))
    d = Dispatcher()
    life = Lifecycle(d)
    life.start()
    yield life
    life.stop()
    d.close()


def call(life, method, *args, **kwargs):
    return life.dispatcher.dispatch(Chain("user"), method, list(args), kwargs)


def delegate(life, tasks, stop_when_spawned=0):
    """Ask the mock to call delegate with these tasks; the parent, its turn's events, and the tool's result.
    stop_when_spawned=n: stop the parent's turn once n helpers are under way."""
    args = json.dumps({"tasks": tasks}).replace("fail", "f\\u0061il")      # the helper reads "fail"; the parent's mock not
    c = call(life, "driver.say", "use subagents__delegate args " + args)
    out = {}
    turn = threading.Thread(target=lambda: out.update(events=call(life, "driver.run", c)))
    turn.start()
    while stop_when_spawned and turn.is_alive():
        if kinds(call(life, "conversations.read", c)).count("SubagentSpawned") == stop_when_spawned:
            time.sleep(0.3)
            call(life, "agent.stop", c)
            break
        time.sleep(0.05)
    turn.join()
    events = out["events"]
    results = [e for e in events if e["type"] == "tool_result"]
    assert len(results) == 1, events
    return c, events, results[0].get("result") or results[0].get("error")


def kinds(nodes):
    return [n["kind"] for n in nodes]


def children(life, parent):
    """The parent's SubagentSpawned bodies and SubagentReturned bodies, by child."""
    nodes = call(life, "conversations.read", parent)
    spawned = [n["body"] for n in nodes if n["kind"] == "SubagentSpawned"]
    returned = {n["body"]["child"]: n["body"] for n in nodes if n["kind"] == "SubagentReturned"}
    return spawned, returned


def test_two_helpers_run_at_once_and_report_under_their_titles(life):
    words = " ".join(f"w{i}" for i in range(12))
    c, events, result = delegate(life, [{"task": "say alpha " + words, "title": "First look"},
                                        {"task": "say beta " + words}])
    assert events[-1]["reason"] == "completed"
    assert result.startswith("2 helpers: 2 finished.")
    assert "## 1. First look\nalpha w0" in result and "## 2. say beta w0 w1" in result
    assert result.index("## 1.") < result.index("## 2.") and "FAILED" not in result
    spawned, returned = children(life, c)
    assert [s["title"] for s in spawned] == ["First look", "say beta w0 w1 w2 w3 w4 w5..."]
    assert all(s["prompt"].endswith("\n\n" + ENDING) and s["fresh"] is False for s in spawned)
    times = []
    for s in spawned:
        nodes = call(life, "conversations.read", s["child"])
        assert nodes[0]["id"] == call(life, "conversations.read", c)[0]["id"]   # a fork: the parent's words first
        began = next(n["at"] for n in nodes if n["kind"] == "TurnBegan")
        ended = next(n["at"] for n in nodes if n["kind"] == "TurnEnded")
        times.append((began, ended))
        assert returned[s["child"]]["report"].startswith(("alpha", "beta"))
    assert max(b for b, _ in times) < min(e for _, e in times)                 # both began before either ended
    titles = {row["conversation"]: row["title"] for row in call(life, "conversations.list")}
    assert titles[spawned[0]["child"]] == "First look"


def test_a_failing_helper_is_reported_and_the_others_finish(life):
    c, events, result = delegate(life, [{"task": "say all good here", "title": "ok"},
                                        {"task": "fail auth then say never", "title": "doomed"}])
    assert events[-1]["reason"] == "completed"
    assert result.startswith("2 helpers: 1 finished, 1 failed (2).")
    assert "## 1. ok\nall good here" in result
    assert "## 2. doomed - FAILED: error" in result and "key was refused" in result
    spawned, returned = children(life, c)
    assert "failed" not in returned[spawned[0]["child"]] and "refused" in returned[spawned[1]["child"]]["failed"]


def test_a_fresh_helper_starts_from_its_brief_alone(life):
    c, _, result = delegate(life, [{"task": "say fresh start", "fresh": True}, {"task": "say forked"}])
    assert "## 1. say fresh start\nfresh start" in result
    spawned, _ = children(life, c)
    fresh, fork = (call(life, "conversations.read", s["child"]) for s in spawned)
    said = lambda nodes: [n["body"]["text"] for n in nodes if n["kind"] == "UserSaid"]
    assert said(fresh) == ["say fresh start\n\n" + ENDING]                        # nothing of the parent's
    assert said(fork)[0].startswith("use subagents__delegate") and said(fork)[1] == "say forked\n\n" + ENDING
    listed = {row["conversation"]: row for row in call(life, "conversations.list")}
    assert spawned[0]["fresh"] is True and listed[spawned[1]["child"]]["parent_conversation"] == c


def test_delegate_refuses_bad_task_lists_and_stopping_the_turn_stops_the_helpers(life):
    _, _, result = delegate(life, [{"task": "say x"}] * 7)
    assert "at most 6" in result
    _, _, result = delegate(life, [{"title": "no brief"}])
    assert "needs \"task\"" in result
    long = "say " + " ".join(f"w{i}" for i in range(200))                        # ~4 s of streaming each
    c, events, result = delegate(life, [{"task": long}, {"task": long}], stop_when_spawned=2)
    assert events[-1]["reason"] == "cancelled"
    assert result.startswith("2 helpers: 0 finished, 2 failed (1, 2).") and result.count("FAILED: stopped") == 2
