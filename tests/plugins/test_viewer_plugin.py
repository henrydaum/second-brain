"""The bundled viewer plugin (bundled/plugins/viewer): one file, shown in the web front end as what it is.

Plugin tests (see tests/README.md): the page's members tell a file's kind (text in any of its usual encodings,
Markdown, a table, a PDF, a picture, bytes, a folder), read its text whole or its first part, hand sb.url its bytes a
window at a time and a page its bytes in base64 (a PDF's), and follow it: a write by Second Brain is heard at once, and closing the follow ends it at once.
"""
import base64
import codecs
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
WRITER = """from kernel import Plugin, capability


class Writer(Plugin):
    name = "writer"

    @capability("writer")
    def put(self, sdk, path: str, text: str) -> None:
        \"\"\"Write a file.\"\"\"
        sdk.fs.write(path, text)
"""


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
    only("viewer", "http")
    life.start()
    yield life
    life.stop()
    d.close()


def call(life, method, *args, **kwargs):
    return life.dispatcher.dispatch(Chain("user"), method, list(args), kwargs)


def test_a_file_is_described_by_kind_and_its_text_read_in_its_own_encoding(life):
    assert {p["name"]: p["state"] for p in life.list()}["viewer"] == "active"
    call(life, "fs.write", "notes/a.py", "print('hi')\n")
    call(life, "fs.write", "notes/read me.md", "# Hi\n")
    call(life, "fs.write", "notes/ps.txt", codecs.BOM_UTF16_LE + "café\r\n".encode("utf-16-le"))
    call(life, "fs.write", "notes/old.txt", "café".encode("cp1252"))
    call(life, "fs.write", "notes/blob.bin", bytes(range(256)))
    call(life, "fs.write", "notes/pic.png", b"\x89PNG\r\n\x1a\n")
    call(life, "fs.write", "notes/empty.txt", "")
    call(life, "fs.write", "notes/sums.csv", "name,total\nAnn,3\n")
    call(life, "fs.write", "notes/sums.tsv", "name\ttotal\n")
    call(life, "fs.write", "notes/paper.pdf", b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    kinds = {name: call(life, "viewer.describe", f"notes/{name}")["kind"]
             for name in ("a.py", "read me.md", "ps.txt", "old.txt", "blob.bin", "pic.png", "empty.txt", "sums.csv",
                          "paper.pdf")}
    assert kinds == {"a.py": "text", "read me.md": "markdown", "ps.txt": "text", "old.txt": "text",
                     "blob.bin": "binary", "pic.png": "image", "empty.txt": "text", "sums.csv": "table",
                     "paper.pdf": "pdf"}
    assert call(life, "viewer.describe", "notes/sums.tsv")["delimiter"] == "\t"
    assert call(life, "viewer.describe", "notes")["kind"] == "folder"
    about = call(life, "viewer.describe", "notes/a.py")
    assert about["name"] == "a.py" and about["size"] == 12 and about["path"].endswith("a.py")
    assert about["folder"] + "a.py" == about["path"]                   # written as the path is, slash included
    assert call(life, "viewer.text", "notes/ps.txt")["text"] == "café\r\n"
    assert call(life, "viewer.text", "notes/old.txt")["text"] == "café"
    with pytest.raises(Exception) as missing:
        call(life, "viewer.describe", "notes/nothing.txt")
    assert getattr(missing.value, "code", "") == "not_found"


def test_a_long_text_is_cut_on_a_line_and_bytes_come_a_window_at_a_time(life):
    line = "0123456789" * 9 + "é\n"                                  # 93 bytes: the e is two
    call(life, "fs.write", "big.log", line * 30000)                    # 2.8 MB: past the 2 MiB shown
    got = call(life, "viewer.text", "big.log")
    assert got["cut"] and got["size"] == 93 * 30000
    assert got["text"].endswith("\n") and set(got["text"].splitlines()) == {line[:-1]}
    window = call(life, "viewer.file", "big.log", offset=93, length=10)
    assert window == {"size": 93 * 30000, "data": b"0123456789"}
    piece = call(life, "viewer.chunk", "big.log", offset=93, length=10)                # a page's, for a PDF
    assert piece["size"] == 93 * 30000 and base64.b64decode(piece["data"]) == b"0123456789"
    assert call(life, "viewer.chunk", "big.log", offset=93 * 30000)["data"] == ""     # past the end


def test_follow_hears_a_write_at_once_and_ends_when_closed(life):
    call(life, "fs.write", "watched.txt", "one")
    call(life, "fs.write", "other.txt", "x")
    handle = call(life, "viewer.follow", "watched.txt")
    assert call(life, "stream.next", handle)["items"] == [{"changed": False}]          # listening
    got = {}

    def read():
        got["batch"] = call(life, "stream.next", handle)
    t = threading.Thread(target=read)
    t.start()
    call(life, "writer.put", "other.txt", "y")                                         # another file: not told
    time.sleep(0.3)
    assert t.is_alive()
    started = time.monotonic()
    call(life, "writer.put", "watched.txt", "two")
    t.join(5)
    assert got["batch"]["items"] == [{"changed": True}] and time.monotonic() - started < 2
    t = threading.Thread(target=read)
    t.start()
    time.sleep(0.3)                                                                    # a read waits, in silence
    started = time.monotonic()
    call(life, "stream.close", handle)
    t.join(5)
    assert got["batch"] == {"items": [], "done": True} and time.monotonic() - started < 2
