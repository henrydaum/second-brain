"""Explorer: the folders on this computer, browsed in the web front end.

Its page is /explorer/browse?path=<folder>, the agent's workspace when there is no path. A folder's files and
folders are listed (folders first), sorted by name, by when they changed or by size, and filtered by name, or found
by name in every folder below. A file opens in the viewer plugin's page (/viewer/view?path=...), over the list.

Any page may open a folder here, with sb.open or as a popup with sb.panel:

    sb.panel("/explorer/browse?path=" + encodeURIComponent(folder))

The page follows the folder: it reads it again when Second Brain changes something in it (heard after the fact,
with @observe), and when the tab comes back into view. Listing is free, so browsing never asks.

It also changes them: a new folder, a rename, moving or copying to another folder, deleting, and files (or a whole
folder) uploaded from the person's device. Each is the person's own act, so it is free in the workspace and asks elsewhere, as any write
does; a batch stops at the first "no" rather than asking again for every item. Nothing is ever replaced without
being asked for: a move or copy onto a name already there is skipped, and an upload onto one is refused unless the
page says to replace it. An upload arrives in parts into a scratch file, then is moved in place once whole, so it
asks at most once however big it is.
"""

import base64
import io
import mimetypes
import secrets
import time
import zipfile
from threading import Condition, Event, Lock

from kernel import Denied, Failed, Plugin, capability, observe, when_closed

SHOWN = 5000                     # entries of one folder listed at most
FOUND = 200                      # files a search below a folder gives at most
HEARD = 256                      # changed paths remembered, for the pages following a folder
WAIT = 30                        # seconds a follower waits before it looks whether it was closed
PART = 2 * 1024 * 1024           # bytes of an upload in one call (as base64 it must fit a request's 4 MiB)
UPLOAD_LIFE = 3600               # seconds an unfinished upload's scratch file is kept since its last part
ZIP_MOST = 1024 ** 3             # bytes of files a folder's download holds at most (it is made in memory)
NOT_IN_NAMES = set('/\\<>:"|?*') # characters a file's name can't hold (on Windows; a slash nowhere)


class Explorer(Plugin):
    name = "explorer"
    description = "Browses the folders on this computer in the web front end, and opens their files in the viewer."

    def on_load(self, sdk):
        self._heard = Condition()
        self._count = 0                       # changes heard so far; a follower waits for this to move
        self._changed = []                    # [(count, folded folder the change was in)], the last HEARD
        self._closing = False
        self._lock = Lock()
        self._uploads = {}                    # token -> {"temp", "path", "at"}: uploads still arriving

    def on_unload(self, sdk):
        with self._heard:
            self._closing = True
            self._heard.notify_all()
        for upload in self._uploads.values():
            _quietly(sdk.fs.delete, upload["temp"])

    # --- what the page calls --------------------------------------------------------------------------------

    @capability("explorer", kind="page")
    def folder(self, sdk, path: str = "") -> dict:
        """A folder and what is in it: {path, name, parent, entries, more}. Each entry is {name, path, folder (a
        folder or not), size, modified}; folders first, then by name. parent is "" at the top of a drive. path ""
        is the agent's workspace. A path that is a file gives {path, name, parent, file: true}. Raises not_found."""
        info = sdk.fs.stat(path or ".")
        here = info["path"]
        top = {"path": here, "name": info["name"] or here.rstrip("\\/") or here, "parent": _parent(here)}   # Z:\ is "Z:"
        if not info["is_dir"]:
            return {**top, "file": True}
        got = sdk.fs.list(here, details=True, limit=SHOWN)
        entries = sorted((_entry(e) for e in got["entries"]), key=lambda e: (not e["folder"], e["name"].casefold()))
        return {**top, "entries": entries, "more": got["truncated"]}

    @capability("explorer", kind="page")
    def drives(self, sdk) -> list:
        """The places to start from: the workspace, Second Brain's own code (the folder kernel/ and bundled/ are in),
        then each drive ([{name, path, folder}]; folder is true for the first two). On Windows, every drive letter
        that answers (C:\\, Z:\\); elsewhere /, and what is under /Volumes (a Mac's disks)."""
        workspace = sdk.fs.stat(".")["path"]
        code = sdk.fs.stat(sdk.paths.get("bundled") + "/..")["path"]
        places = [{"name": "Workspace", "path": workspace, "folder": True},
                  {"name": "Kernel", "path": code, "folder": True}]
        if len(workspace) > 1 and workspace[1] == ":":
            for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
                if sdk.fs.exists(f"{letter}:\\"):
                    places.append({"name": f"{letter}:", "path": f"{letter}:\\"})
            return places
        places.append({"name": "/", "path": "/"})
        if sdk.fs.exists("/Volumes"):
            places += [{"name": e["name"], "path": e["path"]}
                       for e in sdk.fs.list("/Volumes", details=True)["entries"] if e["is_dir"]]
        return places

    @capability("explorer", kind="page")
    def find(self, sdk, path: str, name: str) -> dict:
        """Files and folders below a folder, at any depth, whose names hold 'name' (any case; * and ? are
        wildcards): {entries, more}, each entry as folder() gives it with 'where', its folder from 'path'. Folders
        like .git and node_modules are not looked in, and a search stops after 20,000 entries."""
        text = name.strip()
        if not text:
            return {"entries": [], "more": False}
        root = sdk.fs.stat(path or ".")["path"]
        got = sdk.fs.list(root, glob=f"**/*{text}*", recursive=True, details=True, limit=FOUND)
        entries = []
        for e in got["entries"]:
            entry = _entry(e)
            inside = entry["path"][len(root):].lstrip("\\/")
            entries.append({**entry, "where": inside[:len(inside) - len(entry["name"])].rstrip("\\/")})
        return {"entries": entries, "more": got["truncated"] or got["scan_truncated"]}

    @capability("explorer", kind="page", shared=True)
    def follow(self, sdk, path: str):
        """Yields {"changed": true} each time Second Brain makes, writes, moves or deletes something in the folder,
        until the page goes; and {"changed": false} first, once it is listening, so a page reads again what changed
        before it was."""
        want = _fold(sdk.fs.stat(path or ".")["path"])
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

    # --- what the page changes -------------------------------------------------------------------------------

    @capability("explorer", kind="page")
    def make_folder(self, sdk, folder: str, name: str) -> dict:
        """A new, empty folder 'name' in 'folder': {path}. Refused (exists) if something has that name already."""
        path = _join(sdk.fs.stat(folder)["path"], _name(name))
        sdk.fs.mkdir(path, exist_ok=False)
        return {"path": path}

    @capability("explorer", kind="page")
    def rename(self, sdk, path: str, name: str) -> dict:
        """Give a file or folder a new name in the same folder: {path}. Refused (exists) if something else there
        has that name already. A change of case alone works too (README.md to readme.md)."""
        here = sdk.fs.stat(path)["path"]
        new = _join(_parent(here), _name(name))
        if new == here:
            return {"path": here}
        if _fold(new) == _fold(here):            # case alone: the disk calls them one file, so by way of another name
            step = f"{new}.renaming-{secrets.token_hex(4)}"
            sdk.fs.move(here, step)
            sdk.fs.move(step, new)
            return {"path": new}
        if sdk.fs.exists(new):
            raise Failed(f"there is already something called {_base(new)} here", "exists")
        sdk.fs.move(here, new)
        return {"path": new}

    @capability("explorer", kind="page")
    def move(self, sdk, paths: list, folder: str, copy: bool = False) -> dict:
        """Move (or copy) files and folders into 'folder', each keeping its name: {done: [new paths], skipped:
        [{name, why}], stopped}. One whose name is in the folder already is skipped, never replaced. stopped is
        true when the person said no, and the rest were not tried."""
        target = sdk.fs.stat(folder)
        if not target["is_dir"]:
            raise Failed(f"{target['name']} is a file, not a folder", "invalid_argument")
        return self._each(sdk, paths, lambda p: self._move_one(sdk, p, target["path"], copy))

    @capability("explorer", kind="page")
    def delete(self, sdk, paths: list) -> dict:
        """Delete files and folders (a folder with everything in it), for good: {done, skipped, stopped}, as move."""
        return self._each(sdk, paths, lambda p: sdk.fs.delete(p)["path"])

    @capability("explorer", kind="page")
    def upload(self, sdk, folder: str, name: str, data: str, token: str = "", last: bool = True,
               replace: bool = False, under: str = "") -> dict:
        """One part of a file from the person's device, as base64 (2 MiB of the file at most). The first part
        (no token) names the folder and the file, and is refused (exists) if something has that name there, unless
        replace; it is answered {token}, which the other parts carry. The last part (last=True) puts the file in
        place: {path}. A file of one part is both. A file of an uploaded folder says where in it it was with under
        ("plaid/pages/index", slashes either way): those folders are made in 'folder' as it lands."""
        try:
            chunk = base64.b64decode(data, validate=True)
        except ValueError:
            raise Failed("an upload's data is base64", "invalid_argument") from None
        if len(chunk) > PART:
            raise Failed(f"an upload comes {PART} bytes at a time at most", "too_large")
        with self._lock:
            for old, upload in list(self._uploads.items()):          # ones a page gave up on: their scratch goes
                if time.time() - upload["at"] > UPLOAD_LIFE:
                    del self._uploads[old]
                    _quietly(sdk.fs.delete, upload["temp"])
            upload = self._uploads.get(token) if token else None
        if token and upload is None:
            raise Failed("that upload is over or was given up; start it again", "not_found")
        if upload is None:
            path = sdk.fs.stat(folder)["path"]
            for part in [p for p in str(under).replace("\\", "/").split("/") if p] + [name]:
                path = _join(path, _name(part))              # each a plain name: never "..", so it stays in 'folder'
            if sdk.fs.exists(path) and (not replace or sdk.fs.stat(path)["is_dir"]):
                raise Failed(f"there is already something called {_base(path)} here", "exists")
            upload = {"temp": sdk.fs.temp(), "path": path, "at": time.time()}
            token = secrets.token_hex(8)
            sdk.fs.write_bytes(upload["temp"], chunk)
        else:
            sdk.fs.write_bytes(upload["temp"], chunk, mode="append")
        upload["at"] = time.time()
        if not last:
            with self._lock:
                self._uploads[token] = upload
            return {"token": token}
        with self._lock:
            self._uploads.pop(token, None)
        try:
            sdk.fs.move(upload["temp"], upload["path"])
        except Failed:
            _quietly(sdk.fs.delete, upload["temp"])
            raise
        return {"path": upload["path"]}

    @capability("explorer", kind="page")
    def download(self, sdk, path: str, offset: int = 0, length: int = 0) -> dict:
        """A file's bytes, a window at a time, for sb.url: a download link."""
        return {"size": sdk.fs.stat(path)["size"], "data": sdk.fs.read_bytes(path, offset, length),
                "type": mimetypes.guess_type(_base(path))[0] or "application/octet-stream", "save_as": _base(path)}

    @capability("explorer", kind="page")
    def download_folder(self, sdk, path: str) -> dict:
        """A folder and everything in it as one zip, for sb.url, made in memory. Folders like .git and node_modules
        are left out, as fs.list leaves them; a folder of more than 1 GiB of files is refused (too_large)."""
        root = sdk.fs.stat(path)["path"]
        files = sdk.fs.list(root, recursive=True, files_only=True, details=True, limit=0)["entries"]
        if sum(e["size"] or 0 for e in files) > ZIP_MOST:
            raise Failed(f"{_base(root)} holds more than {ZIP_MOST // 1024 ** 3} GiB of files: too much to zip", "too_large")
        out = io.BytesIO()
        top = _base(root) or "folder"
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
            for e in files:
                inside = e["path"][len(root):].lstrip("\\/").replace("\\", "/")
                z.writestr(f"{top}/{inside}", sdk.fs.read_bytes(e["path"]))
        return {"data": out.getvalue(), "type": "application/zip", "save_as": f"{top}.zip"}

    def _move_one(self, sdk, path, folder, copy):
        new = _join(folder, _base(path))
        if _fold(new) == _fold(path):
            raise Failed("it is in that folder already", "exists")
        if sdk.fs.exists(new):
            raise Failed("something of that name is there already", "exists")
        return sdk.fs.move(path, new, copy=copy)["dst"]

    def _each(self, sdk, paths, act):
        """act(path) for each path, gathering what was done and why the others weren't; the first refusal by the
        person stops the rest, so a batch asks once, not once per item."""
        done, skipped = [], []
        for i, path in enumerate(paths):
            try:
                done.append(act(str(path)))
            except Denied as e:
                skipped.append({"name": _base(str(path)), "why": _said(e)})
                skipped += [{"name": _base(str(p)), "why": "not tried"} for p in paths[i + 1:]]
                return {"done": done, "skipped": skipped, "stopped": True}
            except Failed as e:
                skipped.append({"name": _base(str(path)), "why": _said(e)})
        return {"done": done, "skipped": skipped, "stopped": False}

    # --- hearing ---------------------------------------------------------------------------------------------

    @observe("fs.write", "fs.write_bytes", "fs.move", "fs.delete", "fs.mkdir", "proc.run")
    def heard(self, sdk, event):
        """Note the folders a call changed something in (and a folder itself, moved or deleted), and wake the pages
        following them."""
        if not event["ok"] or not isinstance(event["result"], dict):
            return
        result = event["result"]
        if event["observed"] == "proc.run":
            paths = [c["path"] for c in result.get("changed") or []]
        else:
            paths = [result[k] for k in ("path", "src", "dst") if result.get(k)]
        folders = {_fold(f) for p in paths for f in (p, _parent(str(p))) if f}
        if not folders:
            return
        with self._heard:
            for f in folders:
                self._count += 1
                self._changed.append((self._count, f))
            del self._changed[:-HEARD]
            self._heard.notify_all()


def _entry(e):
    """An entry of fs.list(details=True), for the page."""
    return {"name": e["name"], "path": e["path"], "folder": e["is_dir"], "size": e["size"],
            "modified": e["mtime"] / 1e9 if e["mtime"] is not None else None}


def _parent(path):
    """The folder a full path is in, written as the path is: C:\\a\\b -> C:\\a -> C:\\ -> "" (the top of a drive),
    and /a/b -> /a -> / -> ""."""
    trimmed = str(path).rstrip("\\/")
    cut = max(trimmed.rfind("/"), trimmed.rfind("\\"))
    if cut < 0:
        return ""
    head = trimmed[:cut]
    return trimmed[:cut + 1] if not head or head.endswith(":") else head


def _name(name):
    """A new name for a file or folder, as typed, or refused (invalid_argument) with why."""
    name = str(name).strip()
    if not name or name in (".", ".."):
        raise Failed("give it a name", "invalid_argument")
    bad = sorted(NOT_IN_NAMES & set(name)) + (["a control character"] if any(ord(c) < 32 for c in name) else [])
    if bad:
        raise Failed(f"a name can't hold {' '.join(bad)}", "invalid_argument")
    if name.endswith("."):
        raise Failed("a name can't end in a dot", "invalid_argument")
    return name


def _join(folder, name):
    """'name' in 'folder', with the folder's own kind of slash."""
    slash = "\\" if "\\" in folder else "/"
    return folder.rstrip("\\/") + slash + name


def _base(path):
    """The last part of a path: its file's or folder's name."""
    return str(path).rstrip("\\/").replace("\\", "/").rsplit("/", 1)[-1]


def _said(error):
    """What a failure said, for a person."""
    return getattr(error, "error", "") or str(error)


def _quietly(act, *args):
    """Do something that may fail without it mattering (tidying a scratch file)."""
    try:
        act(*args)
    except Failed:
        pass


def _fold(path):
    """A path as it is compared: one kind of slash, no slash at the end, and one case (Windows and a Mac ignore it;
    elsewhere a page is only told about a folder it isn't showing, and reads it again for nothing)."""
    return str(path).replace("\\", "/").rstrip("/").casefold() or "/"
