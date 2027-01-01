"""The bundled conversations plugin (bundled/plugins/conversations): the log, its phase, hooks, forks, undo, follow.

Plugin tests (see tests/README.md): a conversation's DAG and legality rules end to end on a real kernel.
Hooks are members of the kind "hook" (tenet 8) and fire under the conversation's scope (tenet 9).
"""
import textwrap
import threading
import time
from pathlib import Path

import pytest

from conftest import only
from kernel import installs, paths, store
from kernel.dispatch import Dispatcher
from kernel.lifecycle import Lifecycle
from kernel.security import Chain
from kernel import Failed

ROOT = Path(__file__).resolve().parents[2]

# A workspace plugin: a hook that records what it sees, and a door into 'act' from another caller.
RECORDER = '''
    from kernel import Plugin, capability

    class Recorder(Plugin):
        name = "recorder"
        requires = ["conversations"]

        def on_load(self, sdk):
            self.seen = []

        @capability("recorder", kind="hook", points=["UserSaid", "TurnEnded", "after_tool"], order=50)
        def on_event(self, sdk, event):
            self.seen.append({"point": event.get("point"), "kind": (event.get("node") or {}).get("kind"),
                              "scope": sdk.context.get("conversation"), "depth": (event.get("phase") or {}).get("depth")})
            return "recorder saw " + str(event.get("point"))

        @capability("recorder")
        def events(self, sdk):
            return self.seen

        @capability("recorder")
        def act(self, sdk, conversation, kind, body=None):
            return sdk.conversations.act(conversation, kind, body)

        @capability("recorder")
        def watch(self, sdk, conversation, until):
            items = []
            for item in sdk.conversations.follow(conversation):
                items.append(item)
                if item.get("kind") == until or item.get("type") == until:
                    return items
'''

# A front end: a member of the kind "frontend" that records what it is shown, and follows.
FRONT = '''
    from kernel import Plugin, capability

    class Front(Plugin):
        name = "front"
        requires = ["conversations"]

        def on_load(self, sdk):
            self.shown = []

        @capability("front", kind="frontend")
        def show(self, sdk, event):
            self.shown.append(event)

        @capability("front")
        def shown_events(self, sdk):
            return self.shown

        @capability("front")
        def watch(self, sdk, conversation, until):
            items = []
            for item in sdk.conversations.follow(conversation):
                items.append(item)
                if item.get("kind") == until or item.get("type") == until:
                    return items
'''

# A hook with a misspelt point: logged once and skipped, never called. And one that raises.
MISSPELT = '''
    from kernel import Plugin, capability

    class Bad(Plugin):
        name = "badhook"
        requires = ["conversations"]

        @capability("badhook", kind="hook", points=["UserSad"])
        def on_event(self, sdk, event):
            raise RuntimeError("never")

        @capability("badhook", kind="hook", points=["before_tool"])
        def broken(self, sdk, event):
            raise RuntimeError("boom")
'''


def put(name, text):
    folder = paths.WORKSPACE.path / "plugins"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.py"
    path.write_text(textwrap.dedent(text))
    return path


@pytest.fixture
def life(logfile, monkeypatch, tmp_path):
    paths.relocate(tmp_path / "data")                       # the real bundled tree: database + conversations load
    paths.ensure_layout()
    monkeypatch.setattr(installs, "PIP", lambda args: (0, ""))
    store.write("settings", {"kernel.approval_mode": "yolo"})
    put("recorder", RECORDER)
    put("badhook", MISSPELT)
    put("front", FRONT)
    d = Dispatcher()
    life = Lifecycle(d)
    only("conversations")
    life.start()
    yield life
    life.stop()
    d.close()


def call(life, method, *args, **kwargs):
    return life.dispatcher.dispatch(Chain("user"), method, list(args), kwargs)


def illegal(life, method, *args, **kwargs):
    with pytest.raises(Failed) as info:
        call(life, method, *args, **kwargs)
    return info.value


def states(life):
    return {p["name"]: p["state"] for p in life.list()}


def kinds(nodes):
    return [n["kind"] for n in nodes]


def open_turn(life, c, text="hi"):
    """A user message and an open turn, as the agent would do it (here the user is the agent too)."""
    call(life, "conversations.act", c, "UserSaid", {"text": text})
    return call(life, "conversations.act", c, "TurnBegan", {})


def test_loads_creates_and_names_conversations(life):
    assert states(life)["conversations"] == "active" and states(life)["recorder"] == "active"
    assert call(life, "conversations.list") == []
    c = call(life, "conversations.create", title="first")
    rows = call(life, "conversations.list")
    assert rows[0]["conversation"] == c and rows[0]["title"] == "first" and rows[0]["head"] is None
    call(life, "conversations.title", c, "renamed")
    assert call(life, "conversations.list")[0]["title"] == "renamed"
    assert call(life, "conversations.read", c) == []
    assert call(life, "conversations.phase", c)["depth"] == 0
    assert illegal(life, "conversations.read", "c-nothing").code == "not_found"
    title_of = lambda conv: {r["conversation"]: r["title"] for r in call(life, "conversations.list")}[conv]
    c = call(life, "conversations.create")
    assert title_of(c) == "New conversation"
    call(life, "conversations.act", c, "UserSaid", {"text": "  Plan the\nweekend trip to the lake with Ana and the kids please"})
    title = title_of(c)
    assert title == "Plan the weekend trip to the lake..." and len(title) <= 40
    call(life, "conversations.act", c, "UserSaid", {"text": "something else"})         # only the first message names it
    assert title_of(c) == title
    named = call(life, "conversations.create", "Kept")                                 # a given title stays
    call(life, "conversations.act", named, "UserSaid", {"text": "hello there"})
    short = call(life, "conversations.create")
    call(life, "conversations.act", short, "UserSaid", {"text": "hi"})
    titles = {r["conversation"]: r["title"] for r in call(life, "conversations.list")}
    assert titles[named] == "Kept" and titles[short] == "hi"
    child = call(life, "conversations.fork", c)
    assert {r["conversation"]: r["title"] for r in call(life, "conversations.list")}[child] == title + " (fork)"


def test_a_turn_from_begin_to_end(life):
    c = call(life, "conversations.create")
    said = call(life, "conversations.act", c, "UserSaid", {"text": "hello"})
    assert said["kind"] == "UserSaid" and said["body"] == {"text": "hello", "attachments": []}
    assert said["by"] == "user" and said["parent"] is None and said["turn"] is None
    began = call(life, "conversations.act", c, "TurnBegan", {})
    assert began["turn"] == began["id"] and began["parent"] == said["id"]
    phase = call(life, "conversations.phase", c)
    assert phase["turn_open"] and phase["turn"] == began["id"] and phase["awaiting"] == "model"
    call(life, "conversations.act", c, "ModelSaid", {"text": "", "tool_calls": [{"id": "t1"}]})
    call(life, "conversations.act", c, "ToolCalled", {"call_id": "t1", "tool": "fs.read", "args": {"path": "a"}})
    phase = call(life, "conversations.phase", c)
    assert phase["awaiting"] == "tools" and phase["pending_calls"] == ["t1"]
    answered = call(life, "conversations.act", c, "ToolAnswered", {"call_id": "t1", "result": "text"})
    assert answered["turn"] == began["id"]
    assert call(life, "conversations.phase", c)["awaiting"] == "model"
    call(life, "conversations.act", c, "ModelSaid", {"text": "done"})
    call(life, "conversations.act", c, "TurnEnded", {"reason": "completed"})
    phase = call(life, "conversations.phase", c)
    assert not phase["turn_open"] and phase["awaiting"] is None and phase["depth"] == 7
    nodes = call(life, "conversations.read", c)
    assert kinds(nodes) == ["UserSaid", "TurnBegan", "ModelSaid", "ToolCalled", "ToolAnswered", "ModelSaid", "TurnEnded"]
    assert [n["parent"] for n in nodes[1:]] == [n["id"] for n in nodes[:-1]]
    assert kinds(call(life, "conversations.read", c, until=nodes[2]["id"])) == ["UserSaid", "TurnBegan", "ModelSaid"]


def test_illegal_actions_are_refused_and_the_agent_side_is_one_caller(life):
    c = call(life, "conversations.create")
    assert illegal(life, "conversations.act", c, "ModelSaid", {"text": "x"}).code == "illegal"
    assert illegal(life, "conversations.act", c, "TurnEnded", {"reason": "completed"}).code == "illegal"
    assert illegal(life, "conversations.act", c, "UserSaid", {}).code == "invalid_argument"        # text is required
    assert illegal(life, "conversations.act", c, "Shouted", {"text": "x"}).code == "invalid_argument"
    open_turn(life, c)
    assert illegal(life, "conversations.act", c, "TurnBegan", {}).code == "illegal"
    err = illegal(life, "conversations.act", c, "ToolAnswered", {"call_id": "nope", "result": 1})
    assert err.code == "illegal" and "nope" in str(err)
    assert illegal(life, "conversations.act", c, "Compacted", {"summary": "s", "covers": ["a", "b"]}).code == "illegal"
    assert call(life, "conversations.fork", c).startswith("c-")                    # a fork is legal mid-turn (subagents)
    assert illegal(life, "conversations.undo", c, "n-x").code == "illegal"
    assert illegal(life, "conversations.act", c, "ApprovalAnswered", {"answer": True}).code == "illegal"
    call(life, "conversations.act", c, "ApprovalAsked", {"question": "may I?"})
    assert call(life, "conversations.phase", c)["open_approval"]
    call(life, "conversations.act", c, "ApprovalAnswered", {"answer": True})
    assert not call(life, "conversations.phase", c)["open_approval"]
    # the person acts mid-turn, but the agent side is one caller
    c = call(life, "conversations.create")
    call(life, "recorder.act", c, "UserSaid", {"text": "hi"})
    began = call(life, "recorder.act", c, "TurnBegan", {})                      # 'recorder' is the agent here
    assert began["by"] == "recorder" and call(life, "conversations.phase", c)["turn_by"] == "recorder"
    call(life, "conversations.act", c, "UserSaid", {"text": "and another thing"})       # the person never waits
    call(life, "conversations.act", c, "CommandRun", {"command": "status", "args": {}, "output": "ok"})
    err = illegal(life, "conversations.act", c, "ModelSaid", {"text": "x"})              # but 'user' is not the agent
    assert err.code == "illegal" and "'recorder'" in str(err) and "'user'" in str(err)
    assert illegal(life, "conversations.act", c, "TurnEnded", {"reason": "cancelled"}).code == "illegal"
    call(life, "recorder.act", c, "ModelSaid", {"text": "noted"})
    call(life, "recorder.act", c, "TurnEnded", {"reason": "completed"})
    assert kinds(call(life, "conversations.read", c)) == ["UserSaid", "TurnBegan", "UserSaid", "CommandRun",
                                                           "ModelSaid", "TurnEnded"]


def test_hooks_fire_after_the_append_under_the_conversation_scope(life, logfile):
    from conftest import log_lines, only
    c = call(life, "conversations.create")
    call(life, "conversations.act", c, "UserSaid", {"text": "hi"})
    call(life, "conversations.act", c, "TurnBegan", {})                                  # not a point of the recorder
    call(life, "conversations.act", c, "TurnEnded", {"reason": "completed"})
    seen = call(life, "recorder.events")
    assert [(e["point"], e["kind"], e["scope"], e["depth"]) for e in seen] == [
        ("UserSaid", "UserSaid", c, 1), ("TurnEnded", "TurnEnded", c, 3)]
    out = call(life, "conversations.fire", "after_tool", {"conversation": c, "result": "ok"})
    assert [o for o in out if o is not None] == ["recorder saw after_tool"]   # other hooks (the agent's) answer None
    reader, got = watching(life, "recorder", c, "hook_failed")
    assert call(life, "conversations.fire", "before_tool", {"conversation": c}) == []    # a hook that raises breaks nothing,
    reader.join(15)                                                                       # and the followers are told
    assert got["items"][-1]["hook"] == "badhook.broken" and "boom" in got["items"][-1]["error"]
    assert illegal(life, "conversations.fire", "before_lunch", {}).code == "invalid_argument"
    warned = [l for l in log_lines(logfile) if "badhook.on_event" in l and "UserSad" in l]
    assert len(warned) == 1, warned                                                       # logged once, skipped


def test_fork_shares_the_prefix_and_undo_keeps_the_tail(life):
    c = call(life, "conversations.create", title="root")
    open_turn(life, c)
    call(life, "conversations.act", c, "ModelSaid", {"text": "a"})
    call(life, "conversations.act", c, "TurnEnded", {"reason": "completed"})
    nodes = call(life, "conversations.read", c)
    child = call(life, "conversations.fork", c)
    assert kinds(call(life, "conversations.read", c)) == kinds(nodes) + ["Forked"]
    assert call(life, "conversations.read", c)[-1]["body"] == {"child": child}
    assert call(life, "conversations.read", child) == nodes                             # the same nodes, by reference
    rows = {r["conversation"]: r for r in call(life, "conversations.list")}
    assert rows[child]["parent_conversation"] == c and rows[child]["title"] == "root (fork)" and rows[c]["parent_conversation"] is None
    call(life, "conversations.act", child, "UserSaid", {"text": "on the branch"})
    assert kinds(call(life, "conversations.read", c))[-1] == "Forked"                    # the parent did not move
    earlier = call(life, "conversations.fork", c, at=nodes[0]["id"])
    assert kinds(call(life, "conversations.read", earlier)) == ["UserSaid"]
    assert illegal(life, "conversations.fork", c, at="n-nowhere").code == "not_found"
    # undo moves the head back and keeps the tail reachable
    c = call(life, "conversations.create")
    first = open_turn(life, c)["parent"]
    call(life, "conversations.act", c, "ModelSaid", {"text": "a"})
    last = call(life, "conversations.act", c, "TurnEnded", {"reason": "completed"})
    phase = call(life, "conversations.undo", c, first)
    assert phase["head"] == first and phase["depth"] == 1 and not phase["turn_open"]
    assert kinds(call(life, "conversations.read", c)) == ["UserSaid"]
    assert illegal(life, "conversations.undo", c, last["id"]).code == "not_found"       # no longer on the path
    node = call(life, "conversations.act", c, "UserSaid", {"text": "again"})           # a new branch from 'first'
    assert node["parent"] == first
    back = call(life, "conversations.fork", c, at=first)                               # and the old one can be reached
    assert [n["id"] for n in call(life, "conversations.read", back)] == [first]


def test_delete_forgets_a_conversation_and_never_breaks_a_fork_of_it(life):
    c = call(life, "conversations.create", title="parent")
    open_turn(life, c)
    call(life, "conversations.act", c, "TurnEnded", {"reason": "completed"})
    child = call(life, "conversations.fork", c)
    kept = call(life, "conversations.read", child)
    call(life, "conversations.delete", c)
    assert c not in {r["conversation"] for r in call(life, "conversations.list")}
    assert illegal(life, "conversations.read", c).code == "not_found"
    assert call(life, "conversations.read", child) == kept                              # its nodes are still there
    call(life, "conversations.delete", child)
    assert illegal(life, "conversations.delete", child).code == "not_found"


def test_redo_undoes_each_undo_newest_first_until_the_person_speaks(life):
    c = call(life, "conversations.create")
    ends = []
    for text in ("one", "two"):
        open_turn(life, c, text)
        ends.append(call(life, "conversations.act", c, "TurnEnded", {"reason": "completed"})["id"])
    first_said = call(life, "conversations.read", c)[0]["id"]
    call(life, "conversations.undo", c, ends[0])                       # back past "two"
    call(life, "conversations.act", c, "CommandRun", {"command": "undo", "args": "", "output": "ok"})
    call(life, "conversations.undo", c, first_said)                    # and past "one"'s turn
    assert call(life, "conversations.redo", c)["undone_to"] == first_said   # newest undo first
    assert kinds(call(life, "conversations.read", c))[-2:] == ["TurnEnded", "CommandRun"]
    back = call(life, "conversations.redo", c)
    assert back["head"] == ends[1] and back["undone_to"] == ends[0]    # the /undo record is left off the path
    assert kinds(call(life, "conversations.read", c))[-1] == "TurnEnded"
    assert illegal(life, "conversations.redo", c).code == "illegal"     # nothing left to redo
    call(life, "conversations.undo", c, ends[0])
    call(life, "conversations.act", c, "UserSaid", {"text": "something else"})   # new words: no redo
    assert illegal(life, "conversations.redo", c).code == "illegal"


def test_compacted_stands_in_for_the_span_it_covers(life):
    c = call(life, "conversations.create")
    open_turn(life, c)
    call(life, "conversations.act", c, "ModelSaid", {"text": "a"})
    call(life, "conversations.act", c, "TurnEnded", {"reason": "completed"})
    nodes = call(life, "conversations.read", c)
    summary = call(life, "conversations.act", c, "Compacted",
                   {"summary": "they greeted", "covers": [nodes[0]["id"], nodes[2]["id"]]})
    folded = call(life, "conversations.read", c)
    assert [n["id"] for n in folded] == [summary["id"], nodes[3]["id"]]
    assert len(call(life, "conversations.read", c, until=nodes[1]["id"])) == 2          # before the summary: unfolded
    part = call(life, "conversations.read", c, folded=False, since=nodes[1]["id"], kinds=[nodes[1]["kind"], "Compacted"])
    assert part[0]["id"] == nodes[1]["id"] and part[-1]["id"] == summary["id"]
    err = illegal(life, "conversations.act", c, "Compacted", {"summary": "s", "covers": [nodes[2]["id"], nodes[0]["id"]]})
    assert "wrong order" in str(err)
    call(life, "conversations.act", c, "UserSaid", {"text": "more"})
    assert kinds(call(life, "conversations.read", c)) == ["Compacted", "TurnEnded", "UserSaid"]


def test_follow_streams_nodes_and_published_events(life):
    c = call(life, "conversations.create")
    handle = call(life, "conversations.follow", c)
    got = {}

    def read():
        got["batch"] = call(life, "stream.next", handle)
    t = threading.Thread(target=read)
    t.start()
    time.sleep(0.3)
    assert t.is_alive()                                                                  # blocks until something lands
    node = call(life, "conversations.act", c, "UserSaid", {"text": "hi"})
    t.join(5)
    assert got["batch"]["items"] == [node] and not got["batch"]["done"]
    assert call(life, "conversations.publish", c, {"type": "delta", "text": "He"}) == 1
    batch = call(life, "stream.next", handle)
    assert batch["items"] == [{"type": "delta", "text": "He", "conversation": c}]
    assert illegal(life, "conversations.publish", c, {"text": "no type"}).code == "invalid_argument"
    t = threading.Thread(target=read)
    t.start()
    time.sleep(0.3)                                                                      # a read is waiting, in silence
    call(life, "stream.close", handle)
    t.join(5)
    assert got["batch"] == {"items": [], "done": True}                                   # the close woke it at once
    assert call(life, "conversations.publish", c, {"type": "delta", "text": "!"}) == 0   # and the follow is over
    # follow(after=...) replays the backlog, then waits
    c = call(life, "conversations.create")
    first = call(life, "conversations.act", c, "UserSaid", {"text": "one"})
    second = call(life, "conversations.act", c, "UserSaid", {"text": "two"})
    third = call(life, "conversations.act", c, "UserSaid", {"text": "three"})
    handle = call(life, "conversations.follow", c, after=first["id"])
    items = []
    while len(items) < 2:
        items += call(life, "stream.next", handle)["items"]
    assert items == [second, third]
    fourth = call(life, "conversations.act", c, "UserSaid", {"text": "four"})
    assert call(life, "stream.next", handle)["items"] == [fourth]
    call(life, "stream.close", handle)
    handle = call(life, "conversations.follow", c, after="n-nowhere")                 # a stream fails on its first read
    assert illegal(life, "stream.next", handle).code == "not_found"


# --- which conversation is the person's: showing and the one notice -----------------------------

def a_turn(life, c, text):
    open_turn(life, c, "go")
    call(life, "conversations.act", c, "ModelSaid", {"text": text, "tool_calls": []})
    return call(life, "conversations.act", c, "TurnEnded", {"reason": "completed"})


def watching(life, who, c, until):
    """Start who.watch(c, until) on a thread: it follows c until a node or event of that kind arrives.

    Returns once the follow is registered (a front end shows c; a reader receives a published ping),
    not after a guessed sleep.
    """
    got = {}
    t = threading.Thread(target=lambda: got.update(items=call(life, f"{who}.watch", c, until)), daemon=True)
    t.start()
    deadline = time.monotonic() + 15
    registered = (lambda: call(life, "conversations.showing", c)) if who == "front" else \
        (lambda: call(life, "conversations.publish", c, {"type": "ping"}) >= 1)
    while not registered():
        assert time.monotonic() < deadline, "the follow never registered"
        time.sleep(0.05)
    return t, got


def test_a_turn_nobody_shows_raises_one_notice_and_one_a_front_end_shows_none(life):
    c = call(life, "conversations.create", "errand")
    reader, got = watching(life, "recorder", c, "stop")                                 # a reader, not a front end
    assert call(life, "conversations.showing", c) is False
    ended = a_turn(life, c, "done: " + "x" * 600)
    shown = call(life, "front.shown_events")
    assert len(shown) == 1, shown                                                       # no node events, one notice
    notice = shown[0]
    assert notice["type"] == "notice" and notice["conversation"] == c and notice["title"] == "errand"
    assert notice["reason"] == "completed" and notice["origin"] == ended["by"] == "user"
    assert notice["text"].startswith("done: xxx") and len(notice["text"]) <= 500        # a preview, not the whole text
    assert call(life, "conversations.publish", c, {"type": "stop"}) == 1                # the reader still gets events
    reader.join(15)
    assert ended in got["items"] and len(call(life, "front.shown_events")) == 1         # the front end does not

    reader, got = watching(life, "front", c, "TurnEnded")                               # now a front end follows it
    assert call(life, "conversations.showing", c) is True
    ended = a_turn(life, c, "answer")
    reader.join(15)
    assert got["items"][-1] == ended                                                    # it saw the turn on its stream
    assert len(call(life, "front.shown_events")) == 1                                   # and got no new notice
    assert call(life, "conversations.showing", c) is False                              # its follow ended with its loop
    a_turn(life, c, "later")
    assert [e["type"] for e in call(life, "front.shown_events")] == ["notice", "notice"]
