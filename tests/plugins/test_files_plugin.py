"""The bundled files plugin (bundled/plugins/files): which files each turn changed, heard with @observe.

Plugin tests (see tests/README.md): a write, a delete and a command inside a turn are listed under
that turn and summed along the conversation's path, so a fork keeps only the turns it shares and an
undone turn drops out; what is not the agent's work (no turn, the agent's own bookkeeping, .git) is not.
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


def turn(life, c, text, *work):
    """One turn: the person's words, then each (caller, method, args) made inside it, tagged as the agent tags it."""
    call(life, "conversations.act", c, "UserSaid", {"text": text})
    began = call(life, "conversations.act", c, "TurnBegan", {})
    for i, (who, method, args) in enumerate(work):
        tags = {"conversation": c, "turn": began["id"], "call": f"call-{i}"}
        call(life, method, *args, chain=Chain("user", ("agent",) if who == "agent" else ("agent", who)).tagged(tags))
    ended = call(life, "conversations.act", c, "TurnEnded", {"reason": "completed"})
    return began["id"], ended["id"]


def listed(life, c, count, **kw):
    for _ in range(200):                                       # observers hear after the fact, on a thread of their own
        got = call(life, "files.list", c, **kw)
        if len(got) >= count:
            return got
        time.sleep(0.02)
    return got


def names(entries):
    return {e["path"].replace("\\", "/").rsplit("/", 1)[-1]: (e["change"], e["via"]) for e in entries}


def test_changes_are_listed_by_turn_and_summed_along_the_path(life):
    assert {p["name"]: p["state"] for p in life.list()}["files"] == "active"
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
    assert names(call(life, "files.list", c, turn=first[0])) == {"a.txt": ("changed", "fs")}

    shown = call(life, "files.files", c, "")                           # /files: by message, plain text
    assert shown.splitlines()[0] == "2 files changed in this conversation:"
    assert '"write a note"' in shown and "deleted  a.txt" in shown and "made.txt  (by a command)" in shown

    child = call(life, "conversations.fork", c, at=first[1])           # shares the first turn only
    assert names(call(life, "files.list", child)) == {"a.txt": ("changed", "fs")}
    call(life, "conversations.undo", c, first[1])                      # the second turn is undone: its files go
    assert names(call(life, "files.list", c)) == {"a.txt": ("changed", "fs")}


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_undo_puts_back_only_what_the_undone_turns_changed(life):
    ws = paths.WORKSPACE.path
    c, other = call(life, "conversations.create", "mine"), call(life, "conversations.create", "another")
    turn(life, c, "write a", ("tools", "fs.write", ["a.txt", "one"]))
    turn(life, c, "change a, make b", ("tools", "fs.write", ["a.txt", "two"]), ("tools", "fs.write", ["b.txt", "new"]))
    listed(life, c, 2)
    turn(life, other, "write elsewhere", ("tools", "fs.write", ["other.txt", "theirs"]))
    (ws / "mine.txt").write_text("the person's own edit")
    said = call(life, "console.undo", c, "")
    assert (ws / "a.txt").read_text() == "one" and not (ws / "b.txt").exists()
    assert (ws / "other.txt").read_text() == "theirs" and (ws / "mine.txt").read_text() == "the person's own edit"
    assert "put back 1 file: a.txt" in said and "removed 1 file it made: b.txt" in said
    said = call(life, "console.redo", c, "")                            # and back again
    assert (ws / "a.txt").read_text() == "two" and (ws / "b.txt").read_text() == "new"
    assert (ws / "mine.txt").read_text() == "the person's own edit" and "put back 2 files" in said
