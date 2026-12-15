"""Backups: copies of the workspace's files, taken after every turn that changed them, to put back when something
went badly wrong.

When a turn of any conversation ends (the main chat, a side chat, a task, a scheduled run), the hook at TurnEnded
looks for files changed since the last backup (unless the setting "automatic" is off: then only by hand), on a thread of its own so that the turn does not wait, and when
something changed it keeps a backup labelled with the conversation's title. One is looked for when the plugin
loads too, so the first turn's changes have something to be compared with. The person takes one by hand on the
page (/backups), with a name, and puts back one file or the whole workspace there. A restore first backs up the
workspace as it is ("Before a restore"), so a restore is undone the same way. The main chat is then told
(a ContextNoted node), so the agent does not go on from files that are no longer there; not while a turn of its is
running, which only the agent may add to.

Nothing ties a backup to a point in a conversation, and a restore never changes a chat. A backup holds what was
in the workspace when it was taken, whoever changed it: the person's own edits between turns land in the next.

Kept in this plugin's storage folder, outside the workspace (a workspace deleted by mistake does not take its
backups with it), one folder per workspace (kernel.workspace may name another; each keeps its own):
  <key>/folder.txt              the workspace folder these are backups of
  <key>/index.json              one entry per backup, oldest first: {id, at, label, name, files, added, changed,
                                removed, first, partial}
  <key>/backups/<id>.json       a backup: {id, at, label, name, folder, files: {path: [sha256, size, mtime_ns]}}
  <key>/objects/<ab>/<sha256>   a file's contents, once however many backups hold it, as they were
Plain JSON and plain files, so that a file can be found and copied back by hand if this plugin is what broke.

Not backed up: what fs.list's walks skip (.git, node_modules, .venv, __pycache__ and the like), databases
(EXCLUDE: they change under the program that has them open), files over 10 MB, and beyond fs.list's 20,000 files
the rest (those keep what the last backup had). Kept: every backup for a week, then the newest of each day for 90
days, a named one for good; contents no backup holds any more are deleted.
"""

import fnmatch
import hashlib
import json
import time
from datetime import datetime
from threading import Lock

from kernel import Plugin, capability

EXCLUDE = ("*.db", "*.sqlite", "*.sqlite3", "*.db-wal", "*.db-shm", "*.db-journal", "*.sqlite-wal", "*.sqlite-shm",
           "*.sqlite-journal")
LARGE = 10 * 1024 * 1024                # bytes: a bigger file is not backed up (and one read_bytes holds it)
WEEK = 7 * 86400                        # every backup is kept this long
KEEP = 90 * 86400                       # then the newest of each day, this long
PRUNE_EVERY = 3600                      # seconds between looks for backups to let go


class Backups(Plugin):
    name = "backups"
    description = "Copies of the workspace's files after every turn that changed them; put one file or all back."
    requires = ["conversations"]
    storage = True
    settings = {
        "automatic": {"type": "boolean", "default": True, "title": "Back up after every turn",
                      "description": "Back up the workspace after every turn of a chat that changed files. Off: "
                                     "only when you press Back up now on the Backups page."},
    }

    def on_load(self, sdk):
        self._lock = Lock()                 # one backup or restore at a time
        self._pruned = 0.0
        self._kept = {}                     # storage folder -> the hashes of the contents kept there (read once)
        if self.settings["automatic"]:
            sdk.threading.start("_take", {"label": "Second Brain started"})

    # --- after every turn --------------------------------------------------------------------------------

    @capability("backups", kind="hook", points=["TurnEnded"], order=900, label="back up the workspace after a turn")
    def after_turn(self, sdk, event: dict) -> None:
        """A turn ended: back up the workspace if anything in it changed, labelled with the conversation's title.
        On a thread: the turn does not wait for it. Nothing while the setting "automatic" is off."""
        if not self.settings["automatic"]:
            return
        try:
            label = sdk.conversations.info((event or {}).get("conversation") or "")["title"] or "A chat"
        except sdk.Failed:
            label = "A chat"
        try:
            sdk.threading.start("_take", {"label": label})
        except sdk.Failed as exc:                # too many at once: the next turn's backup takes this one's in
            sdk.log.info(f"backups: none after this turn: {exc}")

    # --- for the page ------------------------------------------------------------------------------------

    @capability("backups", kind="page")
    def backups(self, sdk) -> dict:
        """The current workspace's backups.

        Returns:
            {folder, automatic: the setting, backups: [{id, at, label, name, files, added, changed, removed, first, partial}], newest
            first}: label is what took it (a chat's title, "Before a restore"...), name the person's own or "";
            files how many it holds; added, changed, removed how many since the one before; first: none before
            it; partial: the workspace had more files than one look reaches.
        """
        workspace, store = self._where(sdk)
        return {"folder": workspace, "automatic": self.settings["automatic"],
                "backups": list(reversed(self._index(sdk, store)))}

    @capability("backups", kind="page")
    def changes(self, sdk, backup: str) -> dict:
        """What one backup holds that the one before it did not.

        Args:
            backup: The backup's id.

        Returns:
            {added, changed, removed: [paths relative to the workspace], previous: the id of the one before, or ""}.
            A removed file is put back from the previous one.
        """
        _, store = self._where(sdk)
        index = self._index(sdk, store)
        at = next((i for i, e in enumerate(index) if e["id"] == str(backup)), None)
        if at is None:
            raise sdk.Failed("there is no such backup of this workspace", "not_found")
        now = self._manifest(sdk, store, index[at]["id"])["files"]
        previous = index[at - 1]["id"] if at else ""
        then = self._manifest(sdk, store, previous)["files"] if previous else {}
        return {"added": sorted(p for p in now if p not in then),
                "changed": sorted(p for p in now if p in then and now[p][0] != then[p][0]),
                "removed": sorted(p for p in then if p not in now), "previous": previous}

    @capability("backups", kind="page")
    def back_up(self, sdk, name: str = "") -> dict | None:
        """Back the workspace up now. A named one is kept for good, and taken even when nothing changed.

        Args:
            name: The person's name for it; "" for none.

        Returns:
            The backup's entry (as backups() lists them), or None when nothing changed and no name was given.
        """
        return self._take(sdk, "Backed up by hand", " ".join(str(name or "").split())[:120])

    @capability("backups", kind="page")
    def restore(self, sdk, backup: str, path: str = "") -> dict:
        """Put files back as one backup holds them: one file, or the whole workspace (files that backup does
        not hold are deleted then). The workspace is backed up first, so this can be undone; the main chat is
        told.

        Args:
            backup: The backup's id.
            path: One file, relative to the workspace, as changes() lists it; "" for every file.

        Returns:
            {restored, removed: the paths put back and deleted, text: what the main chat was told}.
        """
        with self._lock:
            workspace, store = self._where(sdk)
            target = self._manifest(sdk, store, backup)
            wanted = target["files"]
            if path and path not in wanted:
                raise sdk.Failed(f"that backup has no {path}", "not_found")
            self._take_locked(sdk, "Before a restore")
            index = self._index(sdk, store)
            now = self._manifest(sdk, store, index[-1]["id"])["files"]
            restored, removed = [], []
            for rel in [path] if path else sorted(wanted):
                digest = wanted[rel][0]
                if now.get(rel, [None])[0] != digest:
                    sdk.fs.write_bytes(f"{workspace}/{rel}", sdk.fs.read_bytes(self._object(store, digest)))
                    restored.append(rel)
            for rel in [] if path else sorted(set(now) - set(wanted)):
                try:
                    sdk.fs.delete(f"{workspace}/{rel}")
                    removed.append(rel)
                except sdk.Failed as exc:
                    if exc.code != "not_found":
                        raise
            when = _when(target["at"])
            self._take_locked(sdk, f"{path} put back from {when}" if path else f"Restored to {when}")
        if path:
            text = (f"The person put back the file {path} as it was in the backup from {when}"
                    + ("." if restored else " (it was the same already)."))
        else:
            text = (f"The person restored the workspace's files to the backup from {when}: {len(restored)} put "
                    f"back, {len(removed)} deleted. Read a file again before relying on what you saw of it earlier.")
        try:
            sdk.conversations.act(sdk.agent.main(), "ContextNoted", {"text": text})
        except sdk.Failed as exc:
            sdk.log.info(f"backups: the main chat was not told of the restore: {exc}")
        return {"restored": restored, "removed": removed, "text": text}

    # --- inside ------------------------------------------------------------------------------------------

    def _take(self, sdk, label, name=""):
        with self._lock:
            return self._take_locked(sdk, label, name)

    def _take_locked(self, sdk, label, name=""):
        """A backup of the workspace as it is, if it changed since the last (or it is named): its entry, or None."""
        workspace, store = self._where(sdk)
        index = self._index(sdk, store)
        last = self._manifest(sdk, store, index[-1]["id"], damaged_ok=True) if index else {"files": {}}
        files, partial = self._scan(sdk, workspace, store, last["files"])
        same = {p: f[0] for p, f in files.items()} == {p: f[0] for p, f in last["files"].items()}
        if same and not name:
            if index and files != last["files"]:            # touched, not changed: keep the times, to skip them next
                self._write(sdk, f"{store}/backups/{last['id']}.json", {**last, "files": files})
            return None
        at = time.time()
        ident = str(max(int(at * 1000), int(index[-1]["id"]) + 1 if index else 0))
        then = last["files"]
        self._write(sdk, f"{store}/backups/{ident}.json",
                    {"id": ident, "at": at, "label": label, "name": name, "folder": workspace, "files": files})
        entry = {"id": ident, "at": at, "label": label, "name": name, "files": len(files),
                 "added": sum(p not in then for p in files), "removed": sum(p not in files for p in then),
                 "changed": sum(p in then and files[p][0] != then[p][0] for p in files),
                 "first": not index, "partial": partial}
        index.append(entry)
        if len(index) == 1:
            sdk.fs.write(f"{store}/folder.txt", workspace + "\n")
        if at - self._pruned > PRUNE_EVERY:
            self._pruned = at
            index = self._prune(sdk, store, index, at)
        self._write(sdk, f"{store}/index.json", index)
        return entry

    def _scan(self, sdk, workspace, store, before):
        """The workspace's files now, {path: [sha256, size, mtime_ns]}, with the contents not yet kept stored; and
        whether the look stopped short. A file with the size and time it had in 'before' is taken as unchanged."""
        listing = sdk.fs.list(workspace, recursive=True, files_only=True, details=True, limit=0)
        root = listing["root"].replace("\\", "/").rstrip("/") + "/"
        files = {}
        for entry in listing["entries"]:
            full = entry["path"].replace("\\", "/")
            rel = full[len(root):] if full.startswith(root) else ""
            name = rel.rsplit("/", 1)[-1].lower()
            if not rel or entry["size"] is None or entry["size"] > LARGE or any(fnmatch.fnmatch(name, p) for p in EXCLUDE):
                continue
            was = before.get(rel)
            if was and was[1] == entry["size"] and was[2] == entry["mtime"]:
                files[rel] = was
                continue
            try:                                            # its size, not the cap: a read sets the length aside
                data = sdk.fs.read_bytes(entry["path"], 0, entry["size"]) if entry["size"] else b""
            except sdk.Failed as exc:                       # locked, or gone since the listing
                sdk.log.info(f"backups: {rel} not read: {exc}")
                if was:
                    files[rel] = was
                continue
            digest = hashlib.sha256(data).hexdigest()
            if store not in self._kept:                     # the contents kept already: one look, when needed
                self._kept[store] = {p.replace("\\", "/").rsplit("/", 1)[-1] for p in self._stored(sdk, store)}
            if digest not in self._kept[store]:
                sdk.fs.write_bytes(self._object(store, digest), data)
                self._kept[store].add(digest)
            files[rel] = [digest, len(data), entry["mtime"]]   # a file that grew meanwhile: read whole next time
        partial = bool(listing["scan_truncated"])
        if partial:                                         # not reached: as the last backup had them
            for rel, was in before.items():
                files.setdefault(rel, was)
        return files, partial

    def _prune(self, sdk, store, index, now):
        """Let go of the backups past keeping (WEEK, KEEP; named ones stay), and of contents none holds. The index
        left."""
        kept, days = [], set()
        for entry in reversed(index):
            age, day = now - entry["at"], time.strftime("%Y-%m-%d", time.localtime(entry["at"]))
            if entry["name"] or entry is index[-1] or age < WEEK:
                kept.append(entry)
            elif age < KEEP and day not in days:
                kept.append(entry)
                days.add(day)
        if len(kept) == len(index):
            return index
        kept.reverse()
        held = set()
        for entry in kept:
            held.update(f[0] for f in self._manifest(sdk, store, entry["id"], damaged_ok=True)["files"].values())
        for entry in index:
            if entry not in kept:
                sdk.fs.delete(f"{store}/backups/{entry['id']}.json")
        for found in self._stored(sdk, store):
            if found.replace("\\", "/").rsplit("/", 1)[-1] not in held:
                sdk.fs.delete(found)
        self._kept.pop(store, None)
        sdk.log.info(f"backups: let go of {len(index) - len(kept)} old backups")
        return kept

    def _where(self, sdk):
        """The workspace folder, and the storage folder its backups are kept in."""
        workspace = str(sdk.paths.get("workspace")).rstrip("/\\")
        folded = workspace.replace("\\", "/")
        if sdk.paths.get("platform") in ("win32", "darwin"):    # their disks ignore case
            folded = folded.lower()
        return workspace, f"{sdk.paths.get('storage')}/{hashlib.sha256(folded.encode()).hexdigest()[:16]}"

    @staticmethod
    def _object(store, digest):
        return f"{store}/objects/{digest[:2]}/{digest}"

    def _stored(self, sdk, store):
        """The paths of every file's contents kept."""
        try:
            return sdk.fs.list(f"{store}/objects", recursive=True, files_only=True, limit=0)["entries"]
        except sdk.Failed:                                  # none yet
            return []

    def _index(self, sdk, store):
        """The list of backups, oldest first. One that cannot be read (a disk fault, or a hand edit) is made again
        from the backups' own records, so none drops out of the list and a later prune never lets go of what they
        hold."""
        try:
            index = json.loads(sdk.fs.read(f"{store}/index.json"))
        except sdk.Failed as exc:
            if exc.code == "not_found":
                return []
            raise
        except ValueError:
            index = None
        if isinstance(index, list):
            return index
        sdk.log.warning("backups: the list of backups was damaged; made again from the backups themselves")
        rebuilt = []
        for found in sorted(sdk.fs.list(f"{store}/backups", files_only=True, limit=0)["entries"]):
            ident = found.replace("\\", "/").rsplit("/", 1)[-1].removesuffix(".json")
            record = self._manifest(sdk, store, ident, damaged_ok=True) if ident.isdigit() else None
            if record and record.get("at"):
                rebuilt.append({"id": ident, "at": record["at"], "label": record.get("label") or "", "name": record.get("name") or "",
                                "files": len(record["files"]), "added": 0, "removed": 0, "changed": 0,
                                "first": not rebuilt, "partial": False})
        rebuilt.sort(key=lambda e: int(e["id"]))
        return rebuilt

    def _manifest(self, sdk, store, ident, damaged_ok=False):
        """One backup's record. damaged_ok: one that cannot be read is {"files": {}} (the next backup then takes every
        file afresh), not a failure that would stop every backup from here on."""
        if not str(ident).isdigit():
            raise sdk.Failed("there is no such backup of this workspace", "not_found")
        try:
            return json.loads(sdk.fs.read(f"{store}/backups/{ident}.json"))
        except sdk.Failed as exc:
            if exc.code == "not_found":
                raise sdk.Failed("there is no such backup of this workspace", "not_found") from None
            raise
        except ValueError:
            if damaged_ok:
                sdk.log.warning(f"backups: the record of backup {ident} is damaged; the next backup takes every file")
                return {"id": str(ident), "files": {}}
            raise sdk.Failed("that backup's record is damaged and cannot be restored", "failed") from None

    def _write(self, sdk, path, value):
        """Write a record whole or not at all: a crash mid-write leaves the old one, never half of the new."""
        sdk.fs.write(path + ".tmp", json.dumps(value, separators=(",", ":")))
        sdk.fs.move(path + ".tmp", path)


def _when(at):
    """'Dec 5, 3:42 PM'."""
    d = datetime.fromtimestamp(at)
    return f"{d:%b} {d.day}, {d.hour % 12 or 12}:{d:%M %p}"
