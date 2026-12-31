"""The bundled backups plugin (bundled/plugins/backups): the workspace's files after every turn that changed them,
and putting them back.

Plugin tests (see tests/README.md): a turn of any chat that changed files leaves a backup, one that changed none
does not, and a scheduled run's (unattended) is taken without a question; with the setting "automatic" off,
only Back up now takes one; one file or the whole workspace is put
back from any backup, the workspace backed up first so the restore can be undone, and the main chat is told. The
backup is a member of the kind "hook" (tenet 8). Loads the real bundled tree on a scratch data folder.
"""
import textwrap
import time

import pytest

from conftest import only
from kernel import installs, paths, store
from kernel.dispatch import Dispatcher
from kernel.lifecycle import Lifecycle
from kernel.security import Chain

# A workspace plugin standing in for the agent: a whole turn on a conversation, so the hook fires from act().
DRIVER = '''
    from kernel import Plugin, capability

    class P(Plugin):
        name = "driver"
        requires = ["conversations"]

        @capability("driver")
        def turn(self, sdk, conversation):
            with sdk.scope(conversation=conversation):
                sdk.conversations.act(conversation, "TurnBegan", {})
                sdk.conversations.act(conversation, "ModelSaid", {"text": "done"})
                return sdk.conversations.act(conversation, "TurnEnded", {"reason": "completed"})
'''

# A scheduled run in miniature: everything beneath it in the chain is unattended, where a question is refused.
HELPER = '''
    from kernel import Plugin, capability

    class P(Plugin):
        name = "helper"
        requires = ["driver"]

        @capability("helper")
        def turn(self, sdk, conversation):
            with sdk.scope(unattended=True):
                return sdk.driver.turn(conversation)
'''


@pytest.fixture
def life(tmp_path, logfile, monkeypatch):
    paths.relocate(tmp_path / "data")
    paths.ensure_layout()
    monkeypatch.setattr(installs, "PIP", lambda args: (0, ""))
    store.write("settings", {"kernel.approval_mode": "yolo"})     # unattended work's questions are refused all the same
    folder = paths.WORKSPACE.path / "plugins"
    folder.mkdir(parents=True, exist_ok=True)
    for name, text in (("driver", DRIVER), ("helper", HELPER)):
        (folder / f"{name}.py").write_text(textwrap.dedent(text))
    life = Lifecycle(Dispatcher(answerer=lambda dialog: "no"))
    only("backups", "file_tracker", "agent")
    life.start()
    yield life
    life.stop()
    life.dispatcher.close()


def call(life, method, *args, **kwargs):
    return life.dispatcher.dispatch(Chain("user"), method, list(args), kwargs)


def settle(check, seconds=10):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if check():
            return
        time.sleep(0.05)
    raise AssertionError("timed out")


def write(name, text):
    path = paths.WORKSPACE.path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def test_turns_that_change_files_are_backed_up_and_any_backup_can_be_put_back(life):
    ws = paths.WORKSPACE.path
    hooks = {m["name"]: m for m in call(life, "kinds.list", "hook")}
    assert hooks["backups.after_turn"]["meta"]["points"] == ["TurnEnded"]
    listed = lambda: call(life, "backups.backups")["backups"]                     # noqa: E731 (newest first)
    settle(lambda: listed())                                                         # the look at start
    start = len(listed())

    main = call(life, "conversations.create", "Main chat", meta={"kind": "main"})
    write("notes.md", "one\n")
    write("old.txt", "keep me\n")
    call(life, "driver.turn", main)
    settle(lambda: len(listed()) == start + 1)
    first = listed()[0]
    assert (first["label"], first["added"], first["changed"], first["removed"]) == ("Main chat", 2, 0, 0)
    assert call(life, "backups.back_up") is None                                     # nothing changed since

    side = call(life, "conversations.create", "Check email", meta={"kind": "side"})
    write("notes.md", "two\n")
    (ws / "old.txt").unlink()
    write("new.txt", "made\n")
    write("mail.db", "a database: not backed up\n")
    call(life, "helper.turn", side)                                                  # unattended: nobody to ask
    settle(lambda: len(listed()) == start + 2)
    second = listed()[0]
    assert second["label"] == "Check email"
    assert call(life, "backups.changes", second["id"]) == {
        "added": ["new.txt"], "changed": ["notes.md"], "removed": ["old.txt"], "previous": first["id"]}

    out = call(life, "backups.restore", first["id"], "old.txt")                      # one deleted file brought back
    assert out["restored"] == ["old.txt"] and (ws / "old.txt").read_text() == "keep me\n"
    assert (ws / "notes.md").read_text() == "two\n" and (ws / "new.txt").exists()

    write("notes.md", "the person's own edit\n")
    out = call(life, "backups.restore", first["id"])                                 # everything
    assert (ws / "notes.md").read_text() == "one\n" and not (ws / "new.txt").exists()
    assert out["restored"] == ["notes.md"] and out["removed"] == ["new.txt"]
    assert (ws / "mail.db").exists() and (ws / "plugins" / "driver.py").exists()     # not backed up: left alone
    before, after = listed()[1], listed()[0]
    assert before["label"] == "Before a restore" and after["label"].startswith("Restored to ")
    told = [n["body"]["text"] for n in call(life, "conversations.read", main) if n["kind"] == "ContextNoted"]
    assert told and "restored the workspace's files" in told[-1]

    call(life, "backups.restore", before["id"])                                      # and the restore undone
    assert (ws / "notes.md").read_text() == "the person's own edit\n" and (ws / "new.txt").read_text() == "made\n"
    assert not (ws / ".secondbrain").exists()                                        # kept outside the workspace


def test_with_automatic_backups_off_only_back_up_now_takes_one(life):
    life.stop()
    store.write("settings", {"kernel.approval_mode": "yolo", "backups.automatic": False})
    life.start()
    before = call(life, "backups.backups")                                          # the first start's, if it finished
    main = call(life, "conversations.create", "Main chat", meta={"kind": "main"})
    write("notes.md", "one\n")
    call(life, "driver.turn", main)                                                  # the hook returns at once
    after = call(life, "backups.backups")
    assert after["automatic"] is False and after["backups"] == before["backups"]
    taken = call(life, "backups.back_up")
    assert taken["label"] == "Backed up by hand" and taken["added"] >= 1
