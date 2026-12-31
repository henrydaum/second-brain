"""The bundled file_tracker plugin (bundled/plugins/file_tracker): which files each turn changed, heard with @observe.

Plugin tests (see tests/README.md): a write, a delete and a command inside a turn are listed under
that turn and summed along the conversation's path, so a fork keeps only the turns it shares and an
undone turn drops out; what is not the agent's work (no turn, the agent's spill files, a plugin's own storage
folder such as a backup, .git) is not.
A file a tool showed the model (read_file) is listed as viewed, and one a message only names as mentioned.
"""
import sys
import time

import pytest

from conftest import only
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
    only("file_tracker", "tools", "agent")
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
                 ("backups", "fs.write", [str(paths.STORAGE / "backups" / "index.json"), "[]"]),   # its own: a backup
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
    third = turn(life, c, "what is in @docs/plan.md?", ("agent", "kinds.call", ["tool", "tools.read_file", {"path": "docs/plan.md"}]),
                 answer="It says what `made.txt` is for; see docs/plan.md. Not `nothing-here.txt`, nor https://example.com/a.txt.")
    for _ in range(200):                                       # the read is heard after the fact
        if names(got := call(life, "file_tracker.list", c)).get("plan.md", ("",))[0] == "viewed":
            break
        time.sleep(0.02)
    assert names(got) == {"a.txt": ("deleted", "fs"), "made.txt": ("changed", "command"),
                          "plan.md": ("viewed", "")}                      # read and named: a look outranks a mention
    assert names(call(life, "file_tracker.list", c, turn=third[0])) == {"made.txt": ("mentioned", ""),
                                                                 "plan.md": ("viewed", "")}   # that turn named one

    child = call(life, "conversations.fork", c, at=first[1])           # shares the first turn only
    assert names(call(life, "file_tracker.list", child)) == {"a.txt": ("changed", "fs")}
    call(life, "conversations.undo", c, first[1])                      # the later turns are undone: their files go
    assert names(call(life, "file_tracker.list", c)) == {"a.txt": ("changed", "fs")}

