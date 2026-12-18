"""The bundled agent's driver and the subagents plugin's background tasks (bundled/plugins/agent, subagents).
Loads the real bundled tree on a scratch data folder, with a scripted model backend in the workspace.

Plugin tests (see tests/README.md): words said while a turn runs are answered, not dropped; a task works in
the background and its report reaches the conversation that started it and wakes it; the agent can answer a
task and close it; the back and forth stops after ROUNDS reports; a scheduled task's report wakes no one, comes
with one notice marked to push, and the run stops once it has reported; a silent one reports nowhere; a stopped turn goes on at the next message; tasks run unattended when set. The loop: a transcript too long for the model is summarized, never lost; turn_starting
hooks add a note before the model is called, or end the turn without it; after_tool
hooks change what the model reads of a tool's answer; a reply cut off at its length limit runs no tool
call and goes on, but not for ever (tenet 8: the backend and the hook are members of kinds). A tool can put the
agent to sleep (yield_turn): the turn ends with no model call after it, and a ControlReleased note wakes it; one
that came before the turn ended keeps it going, never lost.
"""
import textwrap
import time

import pytest

from kernel import installs, paths, store
from kernel.dispatch import Dispatcher
from kernel.lifecycle import Lifecycle
from kernel.security import Chain

# A model that answers from the last message it is sent: "slow" streams for a while; "TASK", "ASK" and "PESTER"
# start a task that reports once, asks a question and then reports (and is closed), or asks forever; tools' answers are
# acknowledged; anything else is echoed. The context note (the date, the mode) is not what was said.
# It reads at most READS tokens (the system text and the tools too, about 12000: keep READS well above that plus one
# LONG message, and below it plus two), counted as characters / 4,
# and says so as Anthropic does; "LONG" messages are answered "noted"; a summary request (the last message, at the end
# of the chat's own request or of its older part) is answered at once.
SCRIPTED = '''
    import json
    import time
    from kernel import Plugin, capability

    READS = 18000

    def start(title, prompt):
        return "", [{"id": "c1", "name": "start_task", "args": {"title": title, "prompt": prompt}}]

    def tool(name, **args):
        return "", [{"id": "c2", "name": name, "args": args}]

    class Scripted(Plugin):
        name = "scripted"

        def on_load(self, sdk):
            self.too_long = 0
            self.forked = 0

        @capability("scripted")
        def errors(self, sdk):
            return self.too_long

        @capability("scripted")
        def forks(self, sdk):
            return self.forked

        @capability("scripted", kind="llm_backend", display_name="Scripted")
        def chat(self, sdk, request):
            read = (sum(len(str(m.get("content") or "")) + len(json.dumps(m.get("tool_calls") or []))
                        for m in request["messages"]) + len(json.dumps(request.get("tools") or []))) // 4
            if read > READS:
                self.too_long += 1
                raise sdk.Failed(f"prompt is too long: {read} tokens > {READS} maximum", "context_limit")
            last = [m for m in request["messages"] if m["role"] != "assistant"
                    and not str(m.get("content") or "").startswith("<context>")][-1]
            said = str(last.get("content") or "")
            if said.startswith("[From Second Brain, not the person.] Stop here"):     # a summary, asked for at the
                self.forked += 1                                                     # end of the chat's own request
                yield {"type": "done", "text": "SUMMARY of what came before", "tool_calls": [], "usage": {}}
                return
            calls, stop = [], "end"
            if last["role"] == "tool" and "checked by the hook" in said:
                text = "saw the note"
            elif any(str(m.get("content") or "").startswith("ENDLESS") for m in request["messages"]):
                text, stop = "more", "max_tokens"
            elif said.startswith("[Your reply was cut off"):
                text = "carried on"
            elif said.startswith("CUT"):
                text, calls, stop = "half a", [{"id": "c9", "name": "todo", "args": {}}], "max_tokens"
            elif said.startswith("LONG"):
                text = "noted"
            elif said.startswith("NAP"):
                text, calls = tool("nap", early="early" in said)
            elif said.startswith("TODO"):
                text, calls = tool("todo", items=[{"text": "one", "status": "todo"}])
            elif last["role"] == "tool":
                text = ("started it" if "Started task" in said else "stopping here" if "most allowed" in said
                        else "sent" if "Sent to task" in said else "all done" if "Stopped task" in said else "ok")
            elif "done in docs" in said:
                text, calls = tool("end_task", task="1", reason="done")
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
            elif said == "go on" and any("was stopped here" in str(m.get("content")) for m in request["messages"]):
                text = "going on"
            elif said.endswith("run a command"):
                text, calls = tool("run_command", command="echo hi")
            elif said.startswith("RUN"):
                text, calls = start("Runner", "run a command")
            elif said.endswith("look for the number"):
                text = "found 42"
            elif said.endswith("ask me something"):
                text = "which folder?"
            elif said.endswith("the docs folder"):
                text = "done in docs"
            elif said.endswith("keep asking") or said.endswith("go on"):
                text = "what next?"
            else:
                text = "re: " + said
            if said == "slow":
                for _ in range(10):
                    time.sleep(0.1)
                    yield {"type": "text", "delta": "."}
            yield {"type": "done", "text": text, "tool_calls": calls, "usage": {"input_tokens": read},
                   "model": "scripted-1", "stop": stop}
'''

# An after_tool hook: one todo call's answer is replaced, and a note added after it. And a front end that keeps the
# notices it is sent.
HOOK = '''
    from kernel import Plugin, capability

    class Checker(Plugin):
        name = "checker"
        requires = ["conversations", "agent"]

        def on_load(self, sdk):
            self.shown = []

        @capability("checker", kind="frontend")
        def show(self, sdk, event):
            self.shown.append(event)

        @capability("checker")
        def notices(self, sdk):
            return self.shown

        @capability("checker", kind="hook", points=["after_tool"])
        def check(self, sdk, event):
            if event["tool"] == "todo" and (event["args"].get("items") or [{}])[0].get("text") == "one":
                return {"result": "replaced", "note": "checked by the hook"}

        @capability("checker", kind="tool")
        def nap(self, sdk, early: bool = False):
            """Sleep until the person lets go of the tab.

            Args:
                early: They let go before the turn ended.
            """
            if early:
                sdk.conversations.act(sdk.context["conversation"], "ControlReleased", {"tab": "main", "why": "released"})
            return "asleep" if sdk.agent.yield_turn("waiting for the person") else "awake"

        @capability("checker", kind="hook", points=["turn_starting"])
        def starting(self, sdk, event):
            text = event["words"][-1]["body"].get("text", "") if event["words"] else ""
            if text.startswith("AUTO"):
                return {"note": "set up by the hook", "end": text == "AUTO alone"}
'''


def boot(tmp_path, monkeypatch, **settings):
    paths.relocate(tmp_path / "data")                         # no bundled=: the real bundled plugins load
    paths.ensure_layout()
    monkeypatch.setattr(installs, "PIP", lambda args: (0, ""))
    store.write("settings", {"kernel.approval_mode": "yolo",
                             "llm.profiles": {"default": {"backend": "scripted", "model": "scripted-1", "params": {}}},
                             **settings})
    folder = paths.WORKSPACE.path / "plugins"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "scripted.py").write_text(textwrap.dedent(SCRIPTED))
    (folder / "checker.py").write_text(textwrap.dedent(HOOK))
    asked = []
    d = Dispatcher(answerer=lambda dialog: asked.append(dialog.question) or "no")
    life = Lifecycle(d)
    life.asked = asked
    life.start()
    return life


@pytest.fixture
def life(tmp_path, logfile, monkeypatch):
    life = boot(tmp_path, monkeypatch)
    yield life
    life.stop()
    life.dispatcher.close()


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
    # in before the model call is made, both are answered at once; in while it streams, the turn answers it next
    assert said(life, c) in (["re: slow", "re: and this"], ["re: and this"])


def test_a_stopped_turn_goes_on_at_the_next_message(life):
    c = call(life, "conversations.create", "chat")
    call(life, "agent.say", c, "slow")
    settle(life, lambda: call(life, "agent.status", c)["running"])
    assert call(life, "agent.stop", c)
    settle(life, lambda: not call(life, "agent.status", c)["running"])
    ends = [n["body"]["reason"] for n in call(life, "conversations.read", c) if n["kind"] == "TurnEnded"]
    assert ends == ["cancelled"] and not call(life, "agent.status", c)["queued"]
    call(life, "agent.say", c, "go on")                       # the message is the unpause; the model reads the stop
    settle(life, lambda: "going on" in said(life, c))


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
    assert said(life, c) == ["started it", "the task found 42"]   # the report woke a turn of its own


def test_the_agent_answers_a_task_and_closes_it(life):
    c = call(life, "conversations.create", "chat")
    call(life, "agent.say", c, "ASK please")
    settle(life, lambda: "all done" in said(life, c))
    [task] = call(life, "subagents.tasks", c)
    assert (task["state"], task["why"], task["stopped_by"]) == ("stopped", "done", "agent")
    back = [n["body"] for n in call(life, "conversations.read", c) if n["kind"] == "SubagentReturned"]
    assert [b["report"] for b in back] == ["which folder?", "done in docs"]
    words = [n["body"] for n in call(life, "conversations.read", task["task"]) if n["kind"] == "UserSaid"]
    assert [w.get("from") for w in words][-2:] == ["agent", "agent"] and words[-1]["text"] == "the docs folder"


def test_the_back_and_forth_stops_after_five_reports(life):
    c = call(life, "conversations.create", "chat")
    call(life, "agent.say", c, "PESTER please")
    settle(life, lambda: "stopping here" in said(life, c) and not call(life, "agent.status", c)["running"])
    back = [n for n in call(life, "conversations.read", c) if n["kind"] == "SubagentReturned"]
    assert len(back) == 5                                      # ROUNDS is 5: the fifth report is not answered
    [task] = call(life, "subagents.tasks", c)
    assert task["state"] == "paused"


def test_a_scheduled_tasks_report_wakes_no_one(life):
    main = call(life, "agent.main")
    made = call(life, "subagents.start", "Morning numbers", "look for the number")
    settle(life, lambda: any(n["kind"] == "SubagentReturned" for n in call(life, "conversations.read", main)))
    [back] = [n["body"] for n in call(life, "conversations.read", main) if n["kind"] == "SubagentReturned"]
    assert back["quiet"] and back["report"] == "found 42" and back["child"] == made["task"]
    time.sleep(1.5)                                            # past the relay tick that would have woken it
    assert said(life, main) == [] and not call(life, "agent.status", main)["running"]
    [task] = call(life, "subagents.tasks", main)
    assert task["scheduled"] and (task["state"], task["why"], task["stopped_by"]) == ("stopped", "finished", "schedule")
    [notice] = [e for e in call(life, "checker.notices") if e.get("conversation") == made["task"]]   # one, its own
    assert notice["push"] and notice["text"] == "found 42" and notice["url"] == f"/chat?t={made['task']}"


def test_a_silent_scheduled_task_reports_nowhere(life):
    main = call(life, "agent.main")
    made = call(life, "subagents.start", "Quiet numbers", "look for the number", notify=False)
    settle(life, lambda: call(life, "subagents.tasks", main)[0]["state"] == "stopped")
    assert said(life, made["task"]) == ["found 42"]                                # it ran
    assert not any(n["kind"] == "SubagentReturned" for n in call(life, "conversations.read", main))
    assert not any(e.get("conversation") == made["task"] for e in call(life, "checker.notices"))


@pytest.mark.parametrize("locked", [True, False])
def test_tasks_run_unattended_when_set(tmp_path, logfile, monkeypatch, locked):
    life = boot(tmp_path, monkeypatch, **{"kernel.approval_mode": "ask", "subagents.unattended": locked})
    try:
        c = call(life, "conversations.create", "chat")
        call(life, "agent.say", c, "RUN please")
        answered = lambda: [n["body"] for t in call(life, "subagents.tasks", c)              # the task's tool was
                            for n in call(life, "conversations.read", t["task"]) if n["kind"] == "ToolAnswered"]
        settle(life, answered)                                                                # answered, whatever it reads as now
        [answer] = answered()
        if locked:                                             # refused without a word to the person
            assert "unattended" in answer["error"] and life.asked == []
        else:                                                  # asked, as the main agent's turn would be
            assert answer["error"] and life.asked
    finally:
        life.stop()
        life.dispatcher.close()


def test_a_transcript_too_long_is_summarized_and_nothing_is_lost(life):
    c = call(life, "conversations.create", "chat")
    texts = [f"LONG {i} " + "x" * 16000 for i in range(3)]          # 4000 tokens each; the model reads 18000, the tools about 8000 of it
    for i, text in enumerate(texts):
        call(life, "agent.say", c, text)
        settle(life, lambda: sum(n["kind"] == "TurnEnded" for n in call(life, "conversations.read", c, folded=False))
               == i + 1 and not call(life, "agent.status", c)["running"])
    # the second was too long: the model said so, the first was summarized and the call made again; the
    # third was summarized ahead of the call, from the limit llm learned from the error
    assert call(life, "scripted.errors") == 1
    ends = [n["body"]["reason"] for n in call(life, "conversations.read", c, folded=False) if n["kind"] == "TurnEnded"]
    assert ends == ["completed"] * 3
    every = call(life, "conversations.read", c, folded=False)
    assert [n["body"]["text"] for n in every if n["kind"] == "UserSaid"] == texts     # nothing deleted
    assert sum(n["kind"] == "Compacted" for n in every) == 2
    folded = call(life, "conversations.read", c)
    assert folded[0]["kind"] == "Compacted" and folded[0]["body"]["summary"] == "SUMMARY of what came before"
    assert [n["body"]["text"] for n in folded if n["kind"] == "UserSaid"] == texts[-1:]


def test_the_person_can_compact_a_conversation(life):
    c = call(life, "conversations.create", "chat")
    for text in ("one", "two"):
        call(life, "agent.say", c, text)
        settle(life, lambda: ("re: " + text) in said(life, c) and not call(life, "agent.status", c)["running"])
    done = call(life, "agent.compact", c)
    assert done == {"compacted": True, "summary": "SUMMARY of what came before"}
    assert call(life, "scripted.forks") == 1          # asked at the end of the chat's own request: the cache reads it
    assert call(life, "conversations.read", c)[0]["kind"] == "Compacted"
    assert [n["body"]["text"] for n in call(life, "conversations.read", c) if n["kind"] == "UserSaid"] == ["two"]
    every = call(life, "conversations.read", c, folded=False)
    assert [n["body"]["text"] for n in every if n["kind"] == "UserSaid"] == ["one", "two"]


def test_after_tool_replaces_an_answer_and_adds_a_note(life):
    c = call(life, "conversations.create", "chat")
    call(life, "agent.say", c, "TODO please")
    settle(life, lambda: "saw the note" in said(life, c))
    [answer] = [n["body"] for n in call(life, "conversations.read", c) if n["kind"] == "ToolAnswered"]
    assert answer["result"] == "replaced" and answer["notes"] == ["checked by the hook"]


def test_turn_starting_adds_a_note_before_the_model_or_ends_the_turn_without_it(life):
    c = call(life, "conversations.create", "chat")
    call(life, "agent.say", c, "AUTO then you")
    settle(life, lambda: "re: set up by the hook" in said(life, c)       # the model read the note, after the words,
           and not call(life, "agent.status", c)["running"])               # and the turn ended before the next one
    call(life, "agent.say", c, "AUTO alone")
    settle(life, lambda: [n for n in call(life, "conversations.read", c) if n["kind"] == "TurnEnded"][1:])
    nodes = call(life, "conversations.read", c)
    last = nodes[[n["kind"] for n in nodes].index("TurnEnded") + 1:]
    assert [n["kind"] for n in last] == ["UserSaid", "TurnBegan", "UserSaid", "TurnEnded"]
    assert last[2]["body"]["hook"] and last[2]["body"]["text"] == "set up by the hook"   # the model was never called
    assert last[3]["body"]["reason"] == "completed"


def test_a_tool_pauses_the_turn_until_a_note_wakes_it(life):
    c = call(life, "conversations.create", "chat")
    call(life, "agent.say", c, "NAP please")
    settle(life, lambda: any(n["kind"] == "TurnEnded" for n in call(life, "conversations.read", c)))
    nodes = call(life, "conversations.read", c)
    [end] = [n["body"] for n in nodes if n["kind"] == "TurnEnded"]
    assert end["reason"] == "yielded" and end["detail"] == "waiting for the person" and end["stopped_at"]
    assert sum(n["kind"] == "ModelSaid" for n in nodes) == 1          # no model call after the tool
    assert [n["body"]["result"] for n in nodes if n["kind"] == "ToolAnswered"] == ["asleep"]
    settle(life, lambda: not call(life, "agent.status", c)["running"])
    assert not call(life, "agent.status", c)["queued"]                 # asleep: nothing wakes it by itself
    call(life, "conversations.act", c, "ControlReleased", {"tab": "main", "why": "released"})
    call(life, "agent.wake", c)
    settle(life, lambda: any(s.startswith('re: [The person let go of the browser tab "main"') for s in said(life, c)))


def test_a_release_before_the_pause_lands_keeps_the_turn_going(life):
    c = call(life, "conversations.create", "chat")
    call(life, "agent.say", c, "NAP early")
    settle(life, lambda: any(s.startswith("re: [The person let go") for s in said(life, c))
           and not call(life, "agent.status", c)["running"])
    nodes = call(life, "conversations.read", c)
    assert [n["body"]["reason"] for n in nodes if n["kind"] == "TurnEnded"] == ["completed"]


def test_a_reply_cut_off_runs_no_tool_and_goes_on(life):
    c = call(life, "conversations.create", "chat")
    call(life, "agent.say", c, "CUT please")
    settle(life, lambda: "carried on" in said(life, c) and not call(life, "agent.status", c)["running"])
    nodes = call(life, "conversations.read", c)
    cut = next(n["body"] for n in nodes if n["kind"] == "ModelSaid")
    assert cut["stop"] == "max_tokens" and cut["tool_calls"] == [] and cut["text"] == "half a"
    assert not any(n["kind"] == "ToolCalled" for n in nodes)
    assert any(n["kind"] == "UserSaid" and n["body"].get("hook") for n in nodes)


def test_a_reply_cut_off_again_and_again_ends_the_turn(life):
    c = call(life, "conversations.create", "chat")
    call(life, "agent.say", c, "ENDLESS please")
    settle(life, lambda: any(n["kind"] == "TurnEnded" for n in call(life, "conversations.read", c)))
    nodes = call(life, "conversations.read", c)
    assert [n["body"]["reason"] for n in nodes if n["kind"] == "TurnEnded"] == ["blocked"]
    assert sum(n["kind"] == "ModelSaid" for n in nodes) == 4          # the first, and three times carried on


def test_words_said_after_a_stop_still_want_an_answer():
    import importlib.util
    spec = importlib.util.spec_from_file_location("agent_compose", paths.ROOT_DIR / "bundled/plugins/agent/compose.py")
    compose = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(compose)

    def node(kind, at, **body):
        return {"kind": kind, "at": at, "body": body}
    turn = [node("UserSaid", 1, text="slow"), node("TurnBegan", 2),
            node("ModelSaid", 5, text="..", tool_calls=[], interrupted=True)]
    stopped = node("TurnEnded", 6, reason="cancelled", stopped_at=4)
    assert not compose.unanswered(turn + [stopped])                             # the stop answers what it stopped
    late = node("UserSaid", 4.5, text="and this")                               # said after Stop, before the turn ended
    assert compose.unanswered(turn[:2] + [late] + turn[2:] + [stopped])
    early = node("UserSaid", 3, text="and that")                                # said before Stop: Stop wins
    assert not compose.unanswered(turn[:2] + [early] + turn[2:] + [stopped])
