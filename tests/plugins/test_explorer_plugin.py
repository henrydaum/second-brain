"""The bundled explorer plugin (bundled/plugins/explorer): the folders on this computer, browsed in the web front end.

Plugin tests (see tests/README.md): a folder lists folders first, says its parent up to the top of the drive, and
says when a path is a file; a search finds names in every folder below; and a page following a folder is told at
once when Second Brain makes a file in it, and not about another folder.
"""
import socket
import threading
import time

import pytest

from kernel import installs, paths, store
from kernel.dispatch import Dispatcher
from kernel.lifecycle import Lifecycle
from kernel.security import Chain

# A plugin that writes a file, as the agent's tools do: observers hear what plugins do, not the person's own calls.
WRITER = '''from kernel import Plugin, capability


class Writer(Plugin):
    name = "writer"

    @capability("writer")
    def put(self, sdk, path: str, text: str) -> None:
        """Write a file."""
        sdk.fs.write(path, text)
'''


@pytest.fixture
def life(tmp_path, logfile, monkeypatch):
    paths.relocate(tmp_path / "data")                         # no bundled=: the real bundled plugins load
    paths.ensure_layout()
    writer = paths.WORKSPACE.path / "plugins" / "writer"
    writer.mkdir(parents=True)
    (writer / "plugin.py").write_text(WRITER, encoding="utf-8")
    monkeypatch.setattr(installs, "PIP", lambda args: (0, ""))
    with socket.socket() as s:                                 # http listens too: on a port free now, not the person's
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    store.write("settings", {"kernel.approval_mode": "yolo", "http.port": port,
                             "kernel.standing": {"net.listen": {"allow": [f"http:{port}"]}}})
    d = Dispatcher()
    life = Lifecycle(d)
    life.start()
    yield life
    life.stop()
    d.close()


def call(life, method, *args, **kwargs):
    return life.dispatcher.dispatch(Chain("user"), method, list(args), kwargs)


def test_a_folder_lists_folders_first_and_knows_its_parent(life):
    assert {p["name"]: p["state"] for p in life.list()}["explorer"] == "active"
    call(life, "fs.write", "work/b.txt", "bb")
    call(life, "fs.write", "work/A.md", "a")
    call(life, "fs.write", "work/zeta/deep/notes-here.txt", "x")
    call(life, "fs.mkdir", "work/alpha")
    here = call(life, "explorer.folder", "work")
    assert [(e["name"], e["folder"]) for e in here["entries"]] == [
        ("alpha", True), ("zeta", True), ("A.md", False), ("b.txt", False)]
    assert here["name"] == "work" and here["entries"][3]["size"] == 2 and not here["more"]
    assert call(life, "explorer.folder", here["parent"])["path"] == here["parent"]          # up a folder
    workspace = call(life, "explorer.folder")                                                # no path: the workspace
    assert "work" in [e["name"] for e in workspace["entries"]] and here["parent"] == workspace["path"]
    top = here["path"]
    while call(life, "explorer.folder", top)["parent"]:                                     # up to the top of the drive
        top = call(life, "explorer.folder", top)["parent"]
    assert call(life, "explorer.folder", top)["parent"] == ""
    assert call(life, "explorer.folder", "work/b.txt")["file"] is True
    with pytest.raises(Exception) as missing:
        call(life, "explorer.folder", "no/such/folder")
    assert getattr(missing.value, "code", "") == "not_found"

    found = call(life, "explorer.find", "work", "NOTES")                                     # any case, any depth
    assert [(e["name"], e["where"].replace("\\", "/")) for e in found["entries"]] == [("notes-here.txt", "zeta/deep")]
    assert call(life, "explorer.find", "work", "  ")["entries"] == []


def test_follow_hears_a_new_file_in_the_folder_at_once(life):
    call(life, "fs.mkdir", "watched")
    call(life, "fs.mkdir", "elsewhere")
    handle = call(life, "explorer.follow", "watched")
    assert call(life, "stream.next", handle)["items"] == [{"changed": False}]          # listening
    got = {}

    def read():
        got["batch"] = call(life, "stream.next", handle)
    t = threading.Thread(target=read)
    t.start()
    call(life, "writer.put", "elsewhere/x.txt", "y")                                   # another folder: not told
    time.sleep(0.3)
    assert t.is_alive()
    started = time.monotonic()
    call(life, "writer.put", "watched/new.txt", "made")
    t.join(5)
    assert got["batch"]["items"] == [{"changed": True}] and time.monotonic() - started < 2
    call(life, "stream.close", handle)
