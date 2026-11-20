"""fs: files and folders, through dispatch and from real plugins."""
import os
import time

import pytest

from floor import paths, store
from floor.boxes import open_plugin
from floor.dispatch import Dispatcher
from floor.policy import Chain
from secondbrain import Failed
from test_boxes import WHERE, plugin


@pytest.fixture
def d(data_dir):
    paths.ensure_layout()
    d = Dispatcher()
    yield d
    for box in list(d.boxes.values()):
        box.stop()


@pytest.fixture
def fs(d):
    d.policy.check = lambda *a, **k: None        # these tests are about fs itself; the policy is tested elsewhere
    def call(method, *args, **kwargs):
        return d.dispatch(Chain("floor", ("tester",)), f"fs.{method}", list(args), kwargs)
    return call


def code(fn):
    with pytest.raises(Failed) as err:
        fn()
    return err.value.code


def test_write_read_append_and_relative_paths(fs):
    assert fs("write", "notes/today.md", "hello") == {"path": str(paths.WORKSPACE.path / "notes" / "today.md"), "bytes": 5}
    fs("write", "notes/today.md", " world", mode="append")
    assert fs("read", "notes/today.md") == "hello world"
    assert (paths.WORKSPACE.path / "notes" / "today.md").read_text() == "hello world"   # relative = workspace
    assert fs("read", str(paths.WORKSPACE.path / "notes" / "today.md")) == "hello world"
    assert code(lambda: fs("write", "x.txt", b"bytes")) == "invalid_argument"
    assert code(lambda: fs("write", "x.txt", "t", mode="insert")) == "invalid_argument"
    assert code(lambda: fs("read", "nope.txt")) == "not_found"


def test_bytes_and_windows(fs):
    blob = bytes(range(256)) * 4
    assert fs("write_bytes", "blob.bin", blob)["bytes"] == 1024
    assert fs("read_bytes", "blob.bin") == blob
    assert fs("read_bytes", "blob.bin", offset=256, length=4) == bytes([0, 1, 2, 3])
    assert fs("read", "blob.bin")[:1] == "\x00"                 # text read replaces, never fails
    assert code(lambda: fs("read_bytes", "blob.bin", offset=-1)) == "invalid_argument"


def test_stat_exists_mkdir(fs):
    fs("write", "a/b.txt", "12345")
    info = fs("stat", "a/b.txt")
    assert info["is_file"] and not info["is_dir"] and info["size"] == 5 and isinstance(info["mtime"], int)
    assert fs("exists", "a/b.txt") and not fs("exists", "a/c.txt")
    assert code(lambda: fs("stat", "a/c.txt")) == "not_found"
    fs("mkdir", "empty/inside")
    assert fs("stat", "empty/inside")["is_dir"]
    assert code(lambda: fs("mkdir", "empty/inside", exist_ok=False)) == "exists"
    assert code(lambda: fs("mkdir", "a/b.txt")) == "invalid_argument"


def test_move_copy_delete(fs):
    fs("write", "src/one.txt", "1")
    fs("move", "src/one.txt", "dst/sub/one.txt", copy=True)
    assert fs("read", "src/one.txt") == fs("read", "dst/sub/one.txt") == "1"
    fs("move", "src", "moved")
    assert not fs("exists", "src") and fs("read", "moved/one.txt") == "1"
    fs("delete", "moved")
    fs("delete", "dst/sub/one.txt")
    assert not fs("exists", "moved") and not fs("exists", "dst/sub/one.txt")
    assert code(lambda: fs("delete", "moved")) == "not_found"


def test_list(fs):
    for rel in ("p/a.py", "p/b.txt", "p/sub/c.py", "p/.git/objects/x", "p/node_modules/m/i.js"):
        fs("write", rel, "x")
    flat = fs("list", "p")
    assert [os.path.basename(e) for e in flat["entries"]] == [".git", "a.py", "b.txt", "node_modules", "sub"]
    deep = fs("list", "p", glob="**/*.py", recursive=True)
    assert [os.path.relpath(e, paths.WORKSPACE.path / "p") for e in deep["entries"]] == ["a.py", "sub/c.py"]
    top = fs("list", "p", glob="*.py", recursive=True)                   # '*' stays in one folder
    assert [os.path.basename(e) for e in top["entries"]] == ["a.py"]
    walked = fs("list", "p", recursive=True, files_only=True)
    assert not any(".git" in e or "node_modules" in e for e in walked["entries"])
    detailed = fs("list", "p", details=True, limit=2)
    assert detailed["truncated"] and set(detailed["entries"][0]) == {"path", "name", "is_dir", "size", "mtime"}
    assert code(lambda: fs("list", "nowhere")) == "not_found"


def test_list_never_follows_links(fs, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("x")
    fs("mkdir", "q")
    os.symlink(outside, paths.WORKSPACE.path / "q" / "link")
    assert fs("list", "q", recursive=True)["entries"] == []


def test_search(fs):
    fs("write", "s/old.py", "def alpha():\n    return 1\n")
    time.sleep(0.01)
    fs("write", "s/new.py", "# alpha and Alpha\nx = 2\n")
    fs("write_bytes", "s/bin.dat", b"\x00alpha")
    hits = fs("search", "alpha", path="s")
    assert hits["results"] == ["new.py:1: # alpha and Alpha", "old.py:1: def alpha():"]   # newest first
    assert hits["skipped_binary"] == 1
    assert fs("search", "ALPHA", path="s", case_insensitive=True, mode="count")["results"] == [["new.py", 2], ["old.py", 1]]
    assert fs("search", r"return \d", path="s", regex=True, mode="files")["results"] == ["old.py"]
    ctx = fs("search", "return", path="s", context_lines=1)["results"]
    assert ctx == ["old.py:1- def alpha():\nold.py:2: return 1" .replace("return 1", "    return 1")]
    assert fs("search", "alpha", path="s", glob="new.*")["results"] == ["new.py:1: # alpha and Alpha"]
    assert fs("search", "alpha", path="s", limit=1)["truncated"]
    assert code(lambda: fs("search", "(", path="s", regex=True)) == "invalid_argument"
    assert code(lambda: fs("search", "x", path="s", mode="lines")) == "invalid_argument"


def test_temp(fs):
    f = fs("temp", suffix=".png")
    folder = fs("temp", directory=True)
    assert f.endswith(".png") and os.path.isfile(f) and os.path.isdir(folder)
    assert os.path.basename(f).startswith("tester-") and f.startswith(str(paths.TEMP))


def test_the_floors_own_files_are_out_of_reach(fs):
    store.write("settings", {"notes.secret_api_key": "hunter2"})
    settings = str(store.path("settings"))
    assert code(lambda: fs("read", settings)) == "protected"
    assert code(lambda: fs("write", settings, "{}")) == "protected"
    assert code(lambda: fs("delete", settings)) == "protected"
    assert code(lambda: fs("move", settings, "stolen.json", copy=True)) == "protected"
    assert code(lambda: fs("read", "../settings.json")) == "protected"
    assert fs("search", "hunter2", path=str(paths.DATA_DIR))["results"] == []


FILER = '''
from secondbrain import Plugin, capability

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


@pytest.mark.parametrize("where", WHERE)
def test_from_a_plugin(d, where):
    box = open_plugin(plugin("filer", FILER), d, where=where)
    out = box.call("filer.roundtrip", ["a needle here", b"\x00\x01"])
    assert out == {"text": "a needle here", "blob": b"\x00\x01", "listed": 2,
                   "hits": ["t.txt:1: a needle here"], "exists": True}
    assert box.call("filer.missing") == "not_found"


# --- the verifiers' cases ----------------------------------------------------------------

def test_links_lead_where_they_point(fs, tmp_path):
    store.write("settings", {"notes.secret_api_key": "hunter2"})
    os.symlink(paths.DATA_DIR, paths.WORKSPACE.path / "data_link")
    os.symlink(store.path("settings"), paths.WORKSPACE.path / "file_link")
    os.link(store.path("settings"), tmp_path / "hard")
    for sneaky in ("data_link/settings.json", "file_link", str(tmp_path / "hard"),
                   f"/proc/self/root{store.path('settings')}"):
        assert code(lambda: fs("read", sneaky)) == "protected", sneaky
        assert code(lambda: fs("write", sneaky, "{}")) == "protected", sneaky
    assert store.read("settings") == {"notes.secret_api_key": "hunter2"}
    fs("delete", "file_link")                                  # deletes the link, not the settings
    assert store.path("settings").exists() and not (paths.WORKSPACE.path / "file_link").exists()


def test_copying_a_folder_keeps_links_as_links(fs):
    fs("mkdir", "bag")
    os.symlink(store.path("settings"), paths.WORKSPACE.path / "bag" / "s.json")
    store.write("settings", {"x": 1})
    fs("move", "bag", "bag2", copy=True)
    assert os.path.islink(paths.WORKSPACE.path / "bag2" / "s.json")


def test_moves_and_deletes_that_would_take_the_floors_records(fs):
    store.write("settings", {"x": 1})
    fs("write", "evil/settings.json", "{}")
    assert code(lambda: fs("move", "evil/settings.json", str(paths.DATA_DIR), copy=True)) == "protected"
    assert code(lambda: fs("move", "evil/settings.json", str(store.path("settings")), copy=True)) == "protected"
    assert code(lambda: fs("delete", str(paths.DATA_DIR))) == "protected"
    assert code(lambda: fs("move", str(paths.DATA_DIR), "elsewhere")) == "protected"
    assert store.read("settings") == {"x": 1}


def test_folders_into_themselves(fs):
    fs("write", "loop/a.txt", "x")
    assert code(lambda: fs("move", "loop", "loop/inner", copy=True)) == "invalid_argument"
    assert code(lambda: fs("move", "loop", "loop")) in ("invalid_argument", "exists")


def test_fifos_never_block(fs):
    fs("mkdir", "pipes")
    os.mkfifo(paths.WORKSPACE.path / "pipes" / "fifo")
    fs("write", "pipes/real.txt", "findme")
    assert fs("search", "findme", path="pipes")["results"] == ["real.txt:1: findme"]
    assert code(lambda: fs("read", "pipes/fifo")) == "invalid_argument"


def test_small_looking_files_still_respect_the_cap(fs, monkeypatch):
    import floor.syscalls.fs as fsmod
    monkeypatch.setattr(fsmod, "MAX_READ", 10)
    assert code(lambda: fs("read", "/proc/self/status")) == "too_large"


def test_writing_under_a_file_says_so(fs):
    fs("write", "plain.txt", "x")
    err = pytest.raises(Failed, fs, "write", "plain.txt/child.txt", "y")
    assert err.value.code == "invalid_argument" and "a file where a folder should be" in err.value.error
