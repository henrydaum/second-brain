"""The bundled vcs plugin (bundled/plugins/vcs): a git checkpoint after every turn of the main chat, revert, history.
Loads the real bundled tree on a scratch data folder with a real git.

Plugin tests (see tests/README.md): checkpoint, revert and history end to end; only the main chat's turns
checkpoint, so the history is one line; on_install makes the repository (tenet 7); the checkpoint is a member of
the kind "hook" (tenet 8).
"""
import shutil
import sqlite3
import subprocess
import textwrap

import pytest

from conftest import log_lines

from kernel import installs, paths, security, store
from kernel.dispatch import Dispatcher
from kernel.lifecycle import Lifecycle
from kernel.security import Chain
from kernel import Failed

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")

# A workspace plugin standing in for the agent: it runs a whole turn on a conversation
# (TurnBegan, ModelSaid, TurnEnded) so the vcs hook fires from the real act() path.
AGENT = '''
    from kernel import Plugin, capability

    class P(Plugin):
        name = "driver"
        requires = ["conversations", "vcs"]

        @capability("driver")
        def turn(self, sdk, conversation, text="done"):
            with sdk.scope(conversation=conversation):
                sdk.conversations.act(conversation, "TurnBegan", {})
                sdk.conversations.act(conversation, "ModelSaid", {"text": text})
                return sdk.conversations.act(conversation, "TurnEnded", {"reason": "completed"})

        @capability("driver")
        def say(self, sdk, conversation, text):
            return sdk.conversations.act(conversation, "UserSaid", {"text": text})
'''


# A helper's runner in miniature: everything beneath it in the chain is in lockdown.
HELPER = '''
    from kernel import Plugin, capability

    class P(Plugin):
        name = "helper"
        requires = ["driver"]
        lockdown = True

        @capability("helper")
        def turn(self, sdk, conversation):
            return sdk.driver.turn(conversation)
'''


def put(name, text):
    folder = paths.WORKSPACE.path / "plugins"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.py").write_text(textwrap.dedent(text))


@pytest.fixture
def life(tmp_path, logfile, monkeypatch):
    paths.relocate(tmp_path / "data")                         # no bundled=: the real bundled plugins load
    paths.ensure_layout()
    monkeypatch.setattr(installs, "PIP", lambda args: (0, ""))
    store.write("settings", {"kernel.approval_mode": "yolo"})  # git add/commit/checkout without a dialog
    put("driver", AGENT)
    d = Dispatcher()
    life = Lifecycle(d)
    life.start()
    yield life
    life.stop()
    d.close()


def call(life, method, *args, **kwargs):
    return life.dispatcher.dispatch(Chain("user"), method, list(args), kwargs)


def main_chat(life, title=""):
    """A conversation marked as the main chat: the one vcs checkpoints."""
    return call(life, "conversations.create", title, meta={"kind": "main"})


def states(life):
    return {p["name"]: p["state"] for p in life.list()}


def gitdir():
    return paths.WORKSPACE.path / ".secondbrain" / "vcs.git"


def git(*args):
    return subprocess.run(["git", *args], cwd=gitdir(), capture_output=True, text=True, check=True).stdout


def write(name, text):
    path = paths.WORKSPACE.path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def test_install_makes_the_repository_and_status_reports_it(life):
    s = states(life)
    assert s["vcs"] == "active" and s["conversations"] == "active" and s["driver"] == "active", s
    assert (gitdir() / "HEAD").exists() and (gitdir() / "config").exists()
    assert not (paths.WORKSPACE.path / ".git").exists()                 # the person's folder is not made a repo
    exclude = (gitdir() / "info" / "exclude").read_text()
    assert ".secondbrain/" in exclude and "temp/" in exclude and ".venv/" in exclude and "node_modules/" in exclude
    assert "?? plugins/" in git("status", "--porcelain")                 # the work tree is the workspace (driver.py is in it)
    hooks = {m["name"]: m for m in call(life, "kinds.list", "hook")}
    assert hooks["vcs.checkpoint"]["meta"]["points"] == ["TurnEnded"] and hooks["vcs.checkpoint"]["meta"]["order"] == 900
    st = call(life, "vcs.status")
    assert st["repository"] == str(gitdir()) and st["workspace"] == str(paths.WORKSPACE.path)
    assert st["dirty"] is True and "?? plugins/" in st["changes"]       # driver.py (and the seed skills), not yet checkpointed
    call(life, "driver.turn", main_chat(life))
    assert call(life, "vcs.status")["dirty"] is False
    write("new.txt", "x\n")
    st = call(life, "vcs.status")
    assert st["dirty"] is True and any("new.txt" in line for line in st["changes"])


def test_turn_ended_commits_and_records_the_node(life):
    side = call(life, "conversations.create", "aside", meta={"kind": "side"})
    write("aside.txt", "from a side chat\n")
    call(life, "driver.turn", side)                                    # not the main chat: no checkpoint
    assert call(life, "db.query", "SELECT sha FROM vcs_commits") == []
    c = main_chat(life, "work")
    write("notes.txt", "first\n")
    ended = call(life, "driver.turn", c)
    assert ended["kind"] == "TurnEnded"
    rows = call(life, "db.query", "SELECT node, sha, message, conversation FROM vcs_commits")
    assert len(rows) == 1 and rows[0]["node"] == ended["id"] and rows[0]["conversation"] == c
    assert rows[0]["message"] == "work, turn 1"                         # the title and the turn's number, no ids
    assert git("log", "--format=%H %s").strip() == f"{rows[0]['sha']} work, turn 1"
    assert "notes.txt" in git("ls-files", "--full-name", ":/")
    assert "aside.txt" in git("ls-files", "--full-name", ":/")         # the side chat's change: in the main chat's next
    assert git("status", "--porcelain").strip() == ""
    # history makes old messages (with ids) readable
    c = main_chat(life, "Old times")
    write("a.txt", "a\n")
    ended = call(life, "driver.turn", c)
    with sqlite3.connect(paths.STORAGE / "database" / "database.db") as db:     # as an older version wrote it
        db.execute("UPDATE vcs_commits SET message = ? WHERE node = ?", [f"turn {ended['id']}", ended["id"]])
    assert [h["message"] for h in call(life, "vcs.history")][0] == "Old times, turn 1"


def test_no_change_means_no_commit(life):
    c = main_chat(life)
    write("a.txt", "a\n")
    call(life, "driver.turn", c)
    write("temp/scratch.txt", "ignored\n")                             # excluded: not a change
    call(life, "driver.turn", c)
    call(life, "driver.turn", c)
    assert len(call(life, "vcs.history")) == 1
    assert git("log", "--format=%s").strip().count("\n") == 0


def test_a_turn_in_lockdown_checkpoints_only_once_git_is_always_allowed(life, logfile):
    put("helper", HELPER)
    life.sync()
    c = main_chat(life, "helping")
    write("a.txt", "a\n")
    call(life, "helper.turn", c)                                       # git add would ask: skipped, and quietly
    assert call(life, "vcs.history") == []
    said = [line for line in log_lines(logfile) if "git add" in line]
    assert len(said) == 1 and "no checkpoint for this turn" in said[0], said     # one debug line, no warning
    security.remember("proc.run", ["git add", "git commit"])             # the person's "Always allow"
    call(life, "helper.turn", c)
    assert [h["message"] for h in call(life, "vcs.history")] == ["helping, turn 2"]


def test_revert_checks_out_commits_anew_and_saves_your_edits_first(life):
    c = main_chat(life, "Docs")
    write("doc.md", "version one\n")
    first = call(life, "driver.turn", c)
    write("doc.md", "version two\n")
    write("extra.md", "added later\n")
    second = call(life, "driver.turn", c)
    out = call(life, "vcs.revert", first["id"])
    assert (paths.WORKSPACE.path / "doc.md").read_text() == "version one\n"
    assert (paths.WORKSPACE.path / "extra.md").exists()                  # added since: left alone, never deleted
    assert out["node"] == first["id"] and out["saved"] is None and out["commit"]
    messages = git("log", "--format=%s").split("\n")
    assert second["id"] and messages[0] == "back to Docs, turn 1" and messages[1] == "Docs, turn 2"
    assert out["message"] == "back to Docs, turn 1"
    history = call(life, "vcs.history")
    assert [h["message"] for h in history][0] == "back to Docs, turn 1" and history[0]["node"] == first["id"]
    # a node without a checkpoint of its own (the UserSaid) resolves to the checkpoint just before it
    said = call(life, "driver.say", c, "hello")
    again = call(life, "vcs.revert", said["id"])
    assert again["sha"] == out["commit"] and again["commit"] is None      # the files already matched
    with pytest.raises(Failed) as e:
        call(life, "vcs.revert", "n-nowhere")
    assert e.value.code == "not_found"
    # a dirty tree is saved as "your edits" before a revert
    c = main_chat(life)
    call(life, "driver.say", c, "Fix the readme please")              # names the conversation
    write("doc.md", "one\n")
    first = call(life, "driver.turn", c)
    write("doc.md", "two\n")
    call(life, "driver.turn", c)
    write("doc.md", "hand edit\n")                                     # the person edits between turns
    out = call(life, "vcs.revert", first["id"])
    assert out["saved"] and git("show", "-s", "--format=%s", out["saved"]).strip() == "your edits"
    assert git("show", f"{out['saved']}:doc.md") == "hand edit\n"      # nothing lost
    assert (paths.WORKSPACE.path / "doc.md").read_text() == "one\n"
    assert [h["message"] for h in call(life, "vcs.history", 2)] == ["back to Fix the readme please, turn 1", "your edits"]
    assert call(life, "vcs.history", 1)[0]["sha"] == out["commit"]


