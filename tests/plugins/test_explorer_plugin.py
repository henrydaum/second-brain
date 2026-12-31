"""The bundled explorer plugin (bundled/plugins/explorer): the folders on this computer, browsed in the web front end.

Plugin tests (see tests/README.md): a folder lists folders first, says its parent up to the top of the drive, and
says when a path is a file; a search finds names in every folder below; and a page following a folder is told at
once when Second Brain makes a file in it, and not about another folder. The page's file operations never replace
anything unasked, an upload lands whole, and a batch stops at the first "no".
"""
import socket
import threading
import time

import pytest

from conftest import only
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
    only("explorer", "http")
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
    places = call(life, "explorer.drives")                                    # the workspace, the code, then drives
    assert places[0] == {"name": "Workspace", "path": workspace["path"], "folder": True}
    assert places[1]["name"] == "Kernel" and "kernel" in [e["name"] for e in call(life, "explorer.folder", places[1]["path"])["entries"]]
    assert top in [p["path"] for p in places[2:]]
    assert call(life, "explorer.folder", top)["name"] in ("/", top.rstrip("\\"))            # C:\ is "C:"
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


def names(life, folder):
    return [e["name"] for e in call(life, "explorer.folder", folder)["entries"]]


def test_the_page_makes_renames_moves_copies_and_deletes_and_never_replaces_unasked(life):
    call(life, "fs.write", "box/a.txt", "a")
    call(life, "fs.write", "box/b.txt", "b")
    call(life, "fs.write", "box/sub/b.txt", "the one already there")
    box = call(life, "explorer.folder", "box")["path"]
    made = call(life, "explorer.make_folder", box, "new one")
    assert names(life, "box") == ["new one", "sub", "a.txt", "b.txt"]
    with pytest.raises(Exception) as twice:
        call(life, "explorer.make_folder", box, "new one")
    assert getattr(twice.value, "code", "") == "exists"
    for bad in ("", "..", "a/b", "what?", "dot."):
        with pytest.raises(Exception) as refused:
            call(life, "explorer.make_folder", box, bad)
        assert getattr(refused.value, "code", "") == "invalid_argument", bad

    renamed = call(life, "explorer.rename", made["path"], "News")
    assert call(life, "explorer.rename", renamed["path"], "news")["path"].endswith("news")      # case alone
    with pytest.raises(Exception) as taken:
        call(life, "explorer.rename", f"{box}/a.txt", "b.txt")
    assert getattr(taken.value, "code", "") == "exists"

    sub = call(life, "explorer.folder", "box/sub")["path"]
    copied = call(life, "explorer.move", [f"{box}/a.txt", f"{box}/b.txt"], sub, copy=True)
    assert len(copied["done"]) == 1 and copied["skipped"] == [{"name": "b.txt", "why": "something of that name is there already"}]
    assert call(life, "fs.read", "box/sub/b.txt") == "the one already there"                    # never replaced
    moved = call(life, "explorer.move", [f"{box}/b.txt"], f"{box}/news")
    assert len(moved["done"]) == 1 and not moved["stopped"]
    gone = call(life, "explorer.delete", [f"{box}/news", f"{box}/a.txt"])
    assert len(gone["done"]) == 2 and names(life, "box") == ["sub"]


def test_an_upload_arrives_in_parts_and_replaces_only_when_told(life):
    folder = call(life, "explorer.folder")["path"]
    first = call(life, "explorer.upload", folder, "photo.bin", "AAEC", last=False)                # bytes 0 1 2
    assert not call(life, "fs.exists", "photo.bin")                                               # not until whole
    done = call(life, "explorer.upload", folder, "photo.bin", "AwQF", token=first["token"])     # bytes 3 4 5
    assert call(life, "fs.read_bytes", done["path"]) == bytes(range(6))
    with pytest.raises(Exception) as there:
        call(life, "explorer.upload", folder, "photo.bin", "Bw==")
    assert getattr(there.value, "code", "") == "exists"
    call(life, "explorer.upload", folder, "photo.bin", "Bw==", replace=True)
    assert call(life, "fs.read_bytes", "photo.bin") == b"\x07"
    with pytest.raises(Exception) as over:
        call(life, "explorer.upload", folder, "x.bin", "AA==", token="no-such-upload")
    assert getattr(over.value, "code", "") == "not_found"


def test_a_folder_upload_keeps_its_shape_and_stays_in_the_folder(life):
    folder = call(life, "explorer.folder")["path"]
    done = call(life, "explorer.upload", folder, "app.js", "AA==", under="plaid/pages\\index")    # either slash
    assert call(life, "fs.read_bytes", "plaid/pages/index/app.js") == b"\x00" and done["path"].endswith("app.js")
    for under in ("../out", "plaid/../../out", "a:b"):
        with pytest.raises(Exception) as refused:
            call(life, "explorer.upload", folder, "x.bin", "AA==", under=under)
        assert getattr(refused.value, "code", "") == "invalid_argument", under


def test_a_batch_stops_at_the_first_no(life, tmp_path):
    outside = tmp_path / "outside"                                     # writing here asks; lockdown says no
    outside.mkdir()
    for name in ("one.txt", "two.txt"):
        (outside / name).write_text("kept", encoding="utf-8")
    store.write("settings", {**store.read("settings"), "kernel.approval_mode": "lockdown"})
    got = call(life, "explorer.delete", [str(outside / "one.txt"), str(outside / "two.txt")])
    assert got["stopped"] and got["done"] == [] and got["skipped"][1] == {"name": "two.txt", "why": "not tried"}
    assert "lockdown" in got["skipped"][0]["why"]
    assert sorted(p.name for p in outside.iterdir()) == ["one.txt", "two.txt"]
