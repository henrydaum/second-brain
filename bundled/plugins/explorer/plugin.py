"""Explorer: the folders on this computer, browsed in the web front end.

Its page is /explorer/browse?path=<folder>, the agent's workspace when there is no path. A folder's files and
folders are listed (folders first), sorted by name, by when they changed or by size, and filtered by name, or found
by name in every folder below. A file opens in the viewer plugin's page (/viewer/view?path=...), over the list.

Any page may open a folder here, with sb.open or as a popup with sb.panel:

    sb.panel("/explorer/browse?path=" + encodeURIComponent(folder))

The page follows the folder: it reads it again when Second Brain changes something in it (heard after the fact,
with @observe), and when the tab comes back into view. Listing is free, so browsing never asks.
"""

from threading import Condition, Event

from kernel import Plugin, capability, observe, when_closed

SHOWN = 5000                     # entries of one folder listed at most
FOUND = 200                      # files a search below a folder gives at most
HEARD = 256                      # changed paths remembered, for the pages following a folder
WAIT = 30                        # seconds a follower waits before it looks whether it was closed


class Explorer(Plugin):
    name = "explorer"
    description = "Browses the folders on this computer in the web front end, and opens their files in the viewer."

    def on_load(self, sdk):
        self._heard = Condition()
        self._count = 0                       # changes heard so far; a follower waits for this to move
        self._changed = []                    # [(count, folded folder the change was in)], the last HEARD
        self._closing = False

    def on_unload(self, sdk):
        with self._heard:
            self._closing = True
            self._heard.notify_all()

    # --- what the page calls --------------------------------------------------------------------------------

    @capability("explorer", kind="page")
    def folder(self, sdk, path: str = "") -> dict:
        """A folder and what is in it: {path, name, parent, entries, more}. Each entry is {name, path, folder (a
        folder or not), size, modified}; folders first, then by name. parent is "" at the top of a drive. path ""
        is the agent's workspace. A path that is a file gives {path, name, parent, file: true}. Raises not_found."""
        info = sdk.fs.stat(path or ".")
        here = info["path"]
        top = {"path": here, "name": info["name"] or here, "parent": _parent(here)}
        if not info["is_dir"]:
            return {**top, "file": True}
        got = sdk.fs.list(here, details=True, limit=SHOWN)
        entries = sorted((_entry(e) for e in got["entries"]), key=lambda e: (not e["folder"], e["name"].casefold()))
        return {**top, "entries": entries, "more": got["truncated"]}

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


def _fold(path):
    """A path as it is compared: one kind of slash, no slash at the end, and one case (Windows and a Mac ignore it;
    elsewhere a page is only told about a folder it isn't showing, and reads it again for nothing)."""
    return str(path).replace("\\", "/").rstrip("/").casefold() or "/"
