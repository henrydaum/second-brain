"""Viewer: one file, shown in the web front end as what it is.

Text and code (coloured), Markdown (drawn, or as its source), CSV and TSV (a table, or as their source), PDFs (their
pages drawn, by pdf.js in the kit), images, audio and video. Anything else gets its name, size and type, and a
download. A folder is not shown: that is an explorer's job.

Its page draws the file with the kit's /kit/v1/file.js, which any page may use to show a file the same way, reading
it through these page members (describe, text, file, chunk): a page of another plugin reaches them through its own
plugin.

Its page is /viewer/view?path=<path>. Any page may open a file in it, with sb.open or as a popup with sb.panel:

    sb.panel("/viewer/view?path=" + encodeURIComponent(path))

Relative paths are in the agent's workspace. The page follows the file: it reads it again when Second Brain writes
it, moves it or deletes it (heard after the fact, with @observe), and when the tab comes back into view (for an
editor outside Second Brain). Reading is free, so viewing a file never asks.
"""

import base64
import codecs
import mimetypes
import posixpath
from threading import Condition, Event

from kernel import Plugin, capability, observe, when_closed

SNIFF = 8192                     # bytes read to tell text from binary
TEXT = 2 * 1024 * 1024           # bytes of a text file shown at most; past them the page says it is cut
HEARD = 256                      # changed paths remembered, for the pages following a file
WAIT = 30                        # seconds a follower waits before it looks whether it was closed
CHUNK = 4 * 1024 * 1024          # bytes of a file one chunk() hands a page at most

MARKDOWN = {".md", ".markdown", ".mdown", ".mkd", ".mdx"}
IMAGE = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".avif", ".bmp", ".ico", ".svg", ".apng"}
AUDIO = {".mp3", ".wav", ".ogg", ".oga", ".m4a", ".aac", ".flac", ".opus", ".weba"}
VIDEO = {".mp4", ".webm", ".ogv", ".mov", ".m4v"}
TABLES = {".csv": ",", ".tsv": "\t", ".tab": "\t"}           # a table's file, and what parts its cells
BOMS = ((codecs.BOM_UTF8, "utf-8-sig"), (codecs.BOM_UTF16_LE, "utf-16"), (codecs.BOM_UTF16_BE, "utf-16"))


class Viewer(Plugin):
    name = "viewer"
    description = "Shows one file in the web front end: text and code, Markdown, tables, PDFs, images, audio and video."

    def on_load(self, sdk):
        self._heard = Condition()
        self._count = 0                       # changes heard so far; a follower waits for this to move
        self._changed = []                    # [(count, folded path)], the last HEARD
        self._closing = False

    def on_unload(self, sdk):
        with self._heard:
            self._closing = True
            self._heard.notify_all()

    # --- what the page calls --------------------------------------------------------------------------------

    @capability("viewer", kind="page")
    def describe(self, sdk, path: str) -> dict:
        """What the file is, for the page to pick how to show it: {path, name, folder, size, modified, kind, type,
        encoding}, and a table's delimiter. kind is text, markdown, table, pdf, image, audio, video, binary or folder.
        Raises not_found."""
        info = sdk.fs.stat(path)
        full = info["path"]
        name = info["name"]
        ext = posixpath.splitext(name.lower())[1]
        out = {"path": full, "name": name, "folder": _folder(full), "size": info["size"],
               "modified": info["mtime"] / 1e9, "type": mimetypes.guess_type(name)[0] or "", "encoding": ""}
        if info["is_dir"]:
            return {**out, "kind": "folder"}
        if ext in IMAGE:
            return {**out, "kind": "image"}
        if ext in AUDIO or ext in VIDEO:
            return {**out, "kind": "audio" if ext in AUDIO else "video"}
        if ext == ".pdf":
            return {**out, "kind": "pdf", "type": "application/pdf"}
        encoding = _encoding(sdk.fs.read_bytes(full, 0, SNIFF), info["size"] > SNIFF) if info["size"] else "utf-8"
        if encoding is None:
            return {**out, "kind": "binary"}
        if ext in TABLES:
            return {**out, "kind": "table", "delimiter": TABLES[ext], "encoding": encoding, "type": out["type"] or "text/csv"}
        return {**out, "kind": "markdown" if ext in MARKDOWN else "text", "encoding": encoding,
                "type": out["type"] or "text/plain"}

    @capability("viewer", kind="page")
    def text(self, sdk, path: str, limit: int = 0) -> dict:
        """A text file's text, up to 2 MiB of it, or up to limit bytes (a preview's): {text, size, cut}. cut is true
        when there was more."""
        size = sdk.fs.stat(path)["size"]
        want = min(int(limit), TEXT) if limit and int(limit) > 0 else TEXT
        data = sdk.fs.read_bytes(path, 0, want) if size else b""
        cut = size > len(data)
        encoding = _encoding(data[:SNIFF], size > SNIFF) or "utf-8"
        text = codecs.getincrementaldecoder(encoding)(errors="replace").decode(data, final=not cut)
        if cut and "\n" in text:
            text = text[:text.rindex("\n") + 1]          # end on a whole line
        return {"text": text, "size": size, "cut": cut}

    @capability("viewer", kind="page")
    def file(self, sdk, path: str, offset: int = 0, length: int = 0) -> dict:
        """The file's bytes, a window at a time, for sb.url: an image, a player, a download."""
        return {"size": sdk.fs.stat(path)["size"], "data": sdk.fs.read_bytes(path, offset, length)}

    @capability("viewer", kind="page")
    def download(self, sdk, path: str, offset: int = 0, length: int = 0) -> dict:
        """The file's bytes as file() gives them, but saved by the browser under its name rather than shown."""
        info = sdk.fs.stat(path)
        return {"size": info["size"], "data": sdk.fs.read_bytes(path, offset, length), "save_as": info["name"],
                "type": mimetypes.guess_type(info["name"])[0] or "application/octet-stream"}

    @capability("viewer", kind="page")
    def chunk(self, sdk, path: str, offset: int = 0, length: int = 4194304) -> dict:
        """A piece of the file's bytes, in base64, for a page that draws them itself (a PDF: a page has no network to
        fetch them): {size, data}. length is 4 MiB at most; data is "" past the end."""
        size = sdk.fs.stat(path)["size"]
        offset, want = max(0, int(offset)), max(0, min(int(length), CHUNK))
        data = sdk.fs.read_bytes(path, offset, want) if want and offset < size else b""
        return {"size": size, "data": base64.b64encode(data).decode("ascii")}

    @capability("viewer", kind="page", shared=True)
    def follow(self, sdk, path: str):
        """Yields {"changed": true} each time Second Brain writes, moves or deletes the file, until the page goes; and
        {"changed": false} first, once it is listening, so a page reads again what changed before it was."""
        want = _fold(sdk.fs.stat(path)["path"])
        gone = Event()

        def close():
            gone.set()
            with self._heard:
                self._heard.notify_all()

        when_closed(close)
        with self._heard:
            seen = self._count
        yield {"changed": False}
        while not gone.is_set():
            with self._heard:
                self._heard.wait_for(lambda: self._count != seen or gone.is_set() or self._closing, WAIT)
                if self._closing:
                    return
                news = [p for n, p in self._changed if n > seen]
                seen = self._count
            if want in news:
                yield {"changed": True}

    # --- hearing ---------------------------------------------------------------------------------------------

    @observe("fs.write", "fs.write_bytes", "fs.move", "fs.delete", "proc.run")
    def heard(self, sdk, event):
        """Note the files a call changed, and wake the pages following them."""
        if not event["ok"] or not isinstance(event["result"], dict):
            return
        result = event["result"]
        if event["observed"] == "proc.run":
            paths = [c["path"] for c in result.get("changed") or []]
        else:
            paths = [result[k] for k in ("path", "src", "dst") if result.get(k)]
        if not paths:
            return
        with self._heard:
            for p in paths:
                self._count += 1
                self._changed.append((self._count, _fold(p)))
            del self._changed[:-HEARD]
            self._heard.notify_all()


def _fold(path):
    """A path as it is compared: one kind of slash, and one case (Windows and a Mac ignore it; elsewhere a page is
    only told about a file it isn't showing, and reads it again for nothing)."""
    return str(path).replace("\\", "/").rstrip("/").casefold()


def _folder(path):
    """The folder a full path is in, written as the path is."""
    cut = max(path.rfind("/"), path.rfind("\\"))
    return path[:cut + 1] if cut >= 0 else ""


def _encoding(head, more):
    """The encoding of text that starts with these bytes, or None when they aren't text. more: the file goes on, so
    the last character may be cut in two."""
    for bom, encoding in BOMS:
        if head.startswith(bom):
            return encoding
    if b"\0" in head:
        return None
    try:
        codecs.getincrementaldecoder("utf-8")().decode(head, final=not more)
        return "utf-8"
    except UnicodeDecodeError:
        pass
    control = sum(1 for b in head if b < 9 or 13 < b < 32)
    return "cp1252" if control * 20 < len(head) else None
