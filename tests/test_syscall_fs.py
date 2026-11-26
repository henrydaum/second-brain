"""fs: files and folders, through dispatch and from real plugins.

Tenet 10 (files): Second Brain's own files are never reachable, by any path, link or move.
(Workspace free / elsewhere asks is pinned in test_policy.py and test_scripts.py.) Also the
call's own promises: relative paths mean the workspace, and reads, listings and searches are
bounded and never follow links out or block.
"""
import os
import sys
from pathlib import Path

import pytest

from kernel import paths, store
from kernel.boxes import open_plugin
from kernel.dispatch import Dispatcher
from kernel.security import Chain
from kernel import Failed
from test_boxes import plugin
from conftest import SYMLINKS, needs_symlinks


@pytest.fixture
def d(data_dir):
    paths.ensure_layout()
    d = Dispatcher()
    yield d
    for box in list(d.boxes.values()):
        box.stop()


@pytest.fixture
def fs(d):
    d._check = lambda *a, **k: None        # these tests are about fs itself; the policy is tested elsewhere
    def call(method, *args, **kwargs):
        return d.dispatch(Chain("kernel", ("tester",)), f"fs.{method}", list(args), kwargs)
    return call


def code(fn):
    with pytest.raises(Failed) as err:
        fn()
    return err.value.code



def test_files_and_folders_round_trip_in_the_workspace(fs, monkeypatch):
    assert fs("write", "notes/today.md", "hello")["bytes"] == 5
    fs("write", "notes/today.md", " world", mode="append")
    assert (paths.WORKSPACE.path / "notes" / "today.md").read_text() == "hello world"   # relative = workspace
    assert fs("read", str(paths.WORKSPACE.path / "notes" / "today.md")) == "hello world"
    blob = bytes(range(256))
    fs("write_bytes", "blob.bin", blob)
    assert fs("read_bytes", "blob.bin", offset=10, length=4) == bytes([10, 11, 12, 13])
    info = fs("stat", "blob.bin")
    assert info["is_file"] and info["size"] == 256
    fs("move", "notes", "moved/notes", copy=True)
    fs("move", "notes", "gone")
    fs("delete", "gone")
    assert fs("read", "moved/notes/today.md") == "hello world" and not fs("exists", "gone")
    assert code(lambda: fs("read", "nope.txt")) == "not_found"
    assert code(lambda: fs("write", "x.txt", b"bytes")) == "invalid_argument"
    import kernel.syscalls.fs as fsmod
    monkeypatch.setattr(fsmod, "MAX_READ", 10)
    if sys.platform == "linux":
        assert code(lambda: fs("read", "/proc/self/status")) == "too_large"     # small-looking files too


def test_list_and_search_stay_inside_and_never_block(fs, tmp_path):
    for rel in ("p/a.py", "p/sub/c.py", "p/.git/objects/x"):
        fs("write", rel, "alpha")
    deep = fs("list", "p", glob="**/*.py", recursive=True)
    assert [Path(e).relative_to(paths.WORKSPACE.path / "p").as_posix() for e in deep["entries"]] == ["a.py", "sub/c.py"]
    assert not any(".git" in e for e in fs("list", "p", recursive=True, files_only=True)["entries"])
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("alpha")
    if SYMLINKS:
        os.symlink(outside, paths.WORKSPACE.path / "p" / "link")
    if hasattr(os, "mkfifo"):                                                  # not on Windows
        os.mkfifo(paths.WORKSPACE.path / "p" / "fifo")
        assert code(lambda: fs("read", "p/fifo")) == "invalid_argument"
    assert not any("secret" in e for e in fs("list", "p", recursive=True)["entries"])   # links are not followed
    assert sorted(fs("search", "alpha", path="p", mode="files")["results"]) == ["a.py", "sub/c.py"]


def test_the_kernels_own_files_are_out_of_reach(fs):
    store.write("settings", {"notes.secret_api_key": "hunter2"})
    settings = str(store.path("settings"))
    assert code(lambda: fs("read", settings)) == "protected"
    assert code(lambda: fs("write", settings, "{}")) == "protected"
    assert code(lambda: fs("delete", settings)) == "protected"
    assert code(lambda: fs("move", settings, "stolen.json", copy=True)) == "protected"
    assert code(lambda: fs("read", "../settings.json")) == "protected"
    assert code(lambda: fs("read", "../Settings.JSON")) == "protected"      # whatever the case: some disks ignore it
    store.write("installed", {})
    assert code(lambda: fs("read", str(store.path("installed")))) == "protected"     # every record, not only settings
    assert fs("search", "hunter2", path=str(paths.DATA_DIR))["results"] == []


@needs_symlinks
def test_no_link_or_move_reaches_the_kernels_own_files(fs, tmp_path):
    store.write("settings", {"notes.secret_api_key": "hunter2"})
    os.symlink(paths.DATA_DIR, paths.WORKSPACE.path / "data_link")
    os.symlink(store.path("settings"), paths.WORKSPACE.path / "file_link")
    linux = [f"/proc/self/root{store.path('settings')}"] if sys.platform.startswith("linux") else []
    for sneaky in ["data_link/settings.json", "file_link", *linux]:
        assert code(lambda: fs("read", sneaky)) == "protected", sneaky
        assert code(lambda: fs("write", sneaky, "{}")) == "protected", sneaky
    fs("write", "evil/settings.json", "{}")
    assert code(lambda: fs("move", "evil/settings.json", str(store.path("settings")), copy=True)) == "protected"
    assert code(lambda: fs("delete", str(paths.DATA_DIR))) == "protected"
    assert code(lambda: fs("move", str(paths.DATA_DIR), "elsewhere")) == "protected"
    fs("delete", "file_link")                                  # deletes the link, not the settings
    assert store.read("settings") == {"notes.secret_api_key": "hunter2"}


FILER = '''
from kernel import Plugin, capability

class Filer(Plugin):
    name = "filer"

    @capability("filer")
    def roundtrip(self, sdk, text: str, blob: bytes) -> dict:
        sdk.fs.write("filer/t.txt", text)
        sdk.fs.write_bytes("filer/b.bin", blob)
        found = sdk.fs.search("needle", path="filer")
        return {"text": sdk.fs.read("filer/t.txt"), "blob": sdk.fs.read_bytes("filer/b.bin"),
                "listed": len(sdk.fs.list("filer")["entries"]), "hits": found["results"],
                "exists": sdk.fs.exists("filer/t.txt")}

    @capability("filer")
    def missing(self, sdk) -> str:
        try:
            sdk.fs.read("nope.txt")
        except sdk.Failed as exc:
            return exc.code
'''


def test_from_a_plugin(d):
    box = open_plugin(plugin("filer", FILER), d, where="process")
    out = box.call("filer.roundtrip", ["a needle here", b"\x00\x01"])
    assert out == {"text": "a needle here", "blob": b"\x00\x01", "listed": 2,
                   "hits": ["t.txt:1: a needle here"], "exists": True}
    assert box.call("filer.missing") == "not_found"


def test_windows_spellings_of_a_path_are_judged_by_the_plain_name(tmp_path, monkeypatch):
    """On Windows, a '\\\\?\\' prefix, a trailing dot or space and a short name all name the same
    file as the plain spelling; the kernel judges the plain one (pretending to be Windows here)."""
    from kernel import syscalls
    from kernel.syscalls import resolve_path
    monkeypatch.setattr(syscalls, "WINDOWS", True)
    assert resolve_path("\\\\?\\" + str(tmp_path / "x")) == resolve_path(str(tmp_path / "x"))
    for odd in ("settings.json.", "logs "):
        assert code(lambda: resolve_path(str(tmp_path / odd), link=True)) == "invalid_argument"
    (tmp_path / "real.txt").write_text("x")
    assert resolve_path(str(tmp_path / "real.txt"), link=True) == (tmp_path / "real.txt").resolve()
