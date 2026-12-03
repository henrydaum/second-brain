"""The bundled file_tracker plugin (bundled/plugins/file_tracker): which files each turn changed, heard with @observe.

Plugin tests (see tests/README.md): a write, a delete and a command inside a turn are listed under
that turn and summed along the conversation's path, so a fork keeps only the turns it shares and an
undone turn drops out; what is not the agent's work (no turn, the agent's own bookkeeping, .git) is not.
A file a message only names is listed as mentioned, and undo in the main chat puts back only what the
undone turns changed.
"""
import shutil
import sys
import time

import pytest

from kernel import installs, paths, store
from kernel.dispatch import Dispatcher
from kernel.lifecycle import Lifecycle
from kernel.security import Chain


@pytest.fixture
def life(tmp_path, logfile, monkeypatch):
    paths.relocate(tmp_path / "data")                         # no bundled=: the real bundled plugins load
    paths.ensure_layout()
    monkeypatch.setattr(installs, "PIP", lambda args: (0, ""))
    store.write("settings", {"kernel.approval_mode": "yolo"})
    d = Dispatcher()
    life = Lifecycle(d)
    life.start()
    yield life
    life.stop()
    d.close()


def call(life, method, *args, chain=None, **kwargs):
    return life.dispatcher.dispatch(chain or Chain("user"), method, list(args), kwargs)


def turn(life, c, text, *work, answer=""):
    """One turn: the person's words, then each (caller, method, args) made inside it, tagged as the agent tags it,
    then the agent's answer, if any."""
    call(life, "conversations.act", c, "UserSaid", {"text": text})
    began = call(life, "conversations.act", c, "TurnBegan", {})
    for i, (who, method, args) in enumerate(work):
        tags = {"conversation": c, "turn": began["id"], "call": f"call-{i}"}
        call(life, method, *args, chain=Chain("user", ("agent",) if who == "agent" else ("agent", who)).tagged(tags))
    if answer:
        call(life, "conversations.act", c, "ModelSaid", {"text": answer})
    ended = call(life, "conversations.act", c, "TurnEnded", {"reason": "completed"})
    return began["id"], ended["id"]


def listed(life, c, count, **kw):
    for _ in range(200):                                       # observers hear after the fact, on a thread of their own
        got = call(life, "file_tracker.list", c, **kw)
        if len(got) >= count:
            return got
        time.sleep(0.02)
    return got


def names(entries):
    return {e["path"].replace("\\", "/").rsplit("/", 1)[-1]: (e["change"], e["via"]) for e in entries}


def test_changes_are_listed_by_turn_and_summed_along_the_path(life):
    assert {p["name"]: p["state"] for p in life.list()}["file_tracker"] == "active"
    c = call(life, "conversations.create", "work")
    call(life, "fs.write", "untagged.txt", "the person's own")         # no turn: not the agent's work
    first = turn(life, c, "write a note",
                 ("tools", "fs.write", ["a.txt", "one"]),
                 ("agent", "fs.write", ["spill.txt", "the agent's bookkeeping"]),
                 ("tools", "fs.write", [".git/config", "machinery"]))
    second = turn(life, c, "clean up and build",
                  ("tools", "fs.delete", ["a.txt"]),
                  ("tools", "proc.run", [[sys.executable, "-c", "import sys; open(sys.argv[1], 'w').write('x')",
                                          "made.txt"]]))
    got = listed(life, c, 2)
    assert names(got) == {"a.txt": ("deleted", "fs"), "made.txt": ("changed", "command")}
    assert got[0]["turns"] == [first[0], second[0]] and got[0]["calls"] == ["call-0"]
    assert names(call(life, "file_tracker.list", c, turn=first[0])) == {"a.txt": ("changed", "fs")}

    (paths.WORKSPACE.path / "docs").mkdir()
    (paths.WORKSPACE.path / "docs" / "plan.md").write_text("the plan")
    third = turn(life, c, "what is in @docs/plan.md?", answer="It says what `made.txt` is for; see docs/plan.md. "
                 "Not `nothing-here.txt`, nor https://example.com/a.txt.")
    got = listed(life, c, 3)
    assert names(got) == {"a.txt": ("deleted", "fs"), "made.txt": ("changed", "command"),
                          "plan.md": ("mentioned", "")}                   # named only: a change outranks it
    assert names(call(life, "file_tracker.list", c, turn=third[0])) == {"made.txt": ("mentioned", ""),
                                                                 "plan.md": ("mentioned", "")}   # that turn named both

    child = call(life, "conversations.fork", c, at=first[1])           # shares the first turn only
    assert names(call(life, "file_tracker.list", child)) == {"a.txt": ("changed", "fs")}
    call(life, "conversations.undo", c, first[1])                      # the later turns are undone: their files go
    assert names(call(life, "file_tracker.list", c)) == {"a.txt": ("changed", "fs")}


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_undo_puts_back_only_what_the_undone_turns_changed(life):
    if {p["name"]: p["state"] for p in life.list()}.get("vcs") != "active":
        pytest.skip("needs the vcs plugin, which puts the files back")
    ws = paths.WORKSPACE.path
    c = call(life, "conversations.create", "mine", meta={"kind": "main"})
    other = call(life, "conversations.create", "another")
    turn(life, c, "write a", ("tools", "fs.write", ["a.txt", "one"]))
    turn(life, c, "change a, make b", ("tools", "fs.write", ["a.txt", "two"]), ("tools", "fs.write", ["b.txt", "new"]))
    listed(life, c, 2)
    turn(life, other, "write elsewhere", ("tools", "fs.write", ["other.txt", "theirs"]))
    (ws / "mine.txt").write_text("the person's own edit")
    last = [n for n in call(life, "conversations.read", c) if n["kind"] == "UserSaid"][-1]
    said = call(life, "agent.undo", c, last["parent"])                  # back to before the person's last message
    assert (ws / "a.txt").read_text() == "one" and not (ws / "b.txt").exists()
    assert (ws / "other.txt").read_text() == "theirs" and (ws / "mine.txt").read_text() == "the person's own edit"
    assert [n.rsplit("\\", 1)[-1].rsplit("/", 1)[-1] for n in said["files"]["restored"]] == ["a.txt"]
    assert [n.rsplit("\\", 1)[-1].rsplit("/", 1)[-1] for n in said["files"]["removed"]] == ["b.txt"]
    said = call(life, "agent.redo", c)                                  # and back again
    assert (ws / "a.txt").read_text() == "two" and (ws / "b.txt").read_text() == "new"
    assert (ws / "mine.txt").read_text() == "the person's own edit" and len(said["files"]["restored"]) == 2
