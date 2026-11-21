"""The watcher: notices that the plugin folders changed, and says so.

It decides nothing. Once a second it takes a full look at each tree's plugins
folder and notes, for every plugin — a file, or a folder with everything in
it — the size and time of each of its files. (The floor's settings file is
watched the same way: it names the active workspace.) A plugin is reported
only when it differs from what was last reported *and* looked the same on two
looks in a row, so nothing half-written is picked up; each plugin is judged
by itself, so one that keeps changing never holds up the others. The report
says what was added, changed and removed, and which plugins are still
changing; the lifecycle then reads the quiet ones and works out what to do
(floor/lifecycle.py: sync). A save that leaves the bytes as they were makes a
report, and the lifecycle, comparing hashes, does nothing.

Polling, not operating-system notifications: standard library only, the same
on every platform, and it cannot miss an event — each look is a full look, so
a change is seen on the next one whatever happened in between. One blind spot
remains in sizes and times: bytes that change while both stay the same (a copy
that keeps the old time, a clock too coarse to tell two saves apart). So every
RESYNC looks the lifecycle is asked to compare hashes anyway.
"""
from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Callable

from floor import paths, store

logger = logging.getLogger("floor.watcher")

INTERVAL = 1.0                 # seconds between looks
RESYNC = 30                    # every this many looks, ask for a comparison of hashes too

Look = dict[str, frozenset]    # plugin path (a file or a folder) -> {(file, modified time in ns, size)}


def look() -> Look:
    """Every plugin in the watched folders, with its files' times and sizes."""
    out: Look = {}
    for folder in paths.dirs("plugins"):
        try:
            entries = list(os.scandir(folder))
        except OSError:
            continue
        for entry in entries:
            if entry.name.startswith(".") or entry.name == "__pycache__":
                continue
            files: set = set()
            if entry.is_dir():
                for base, dirs, names in os.walk(entry.path):
                    dirs[:] = [d for d in dirs if d != "__pycache__" and not d.startswith(".")]
                    for name in names:
                        _stat(Path(base) / name, files)
            else:
                _stat(Path(entry.path), files)
            out[entry.path] = frozenset(files)
    settings: set = set()
    _stat(store.path("settings"), settings)
    if settings:
        out[str(store.path("settings"))] = frozenset(settings)
    return out


def _stat(path: Path, out: set) -> None:
    try:
        s = os.stat(path)
        out.add((str(path), s.st_mtime_ns, s.st_size))
    except OSError:
        pass                                   # gone between listing and looking: the next look settles it


class Watcher:
    def __init__(self, on_change: Callable[[dict[str, list[str]]], None], interval: float = INTERVAL) -> None:
        self.on_change = on_change
        self.interval = interval
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._reported: Look = {}
        self._previous: Look = {}

    def start(self) -> None:
        """Begin watching. What is in the folders now counts as already known."""
        if self._thread is not None:
            return
        self._previous = look()
        self._reported = dict(self._previous)
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="watcher", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._thread is None:
            return
        self._stop.set()
        self._thread.join()
        self._thread = None

    def check(self, force: bool = False) -> dict[str, list[str]] | None:
        """One look. Reports the plugins that differ from what was last reported
        and have looked the same twice running; names the ones still changing.
        'force' reports even when nothing seems to have changed."""
        now, previous = look(), self._previous
        self._previous = now
        found: dict[str, list[str]] = {"added": [], "changed": [], "removed": [], "changing": []}
        for path in sorted(set(now) | set(self._reported)):
            seen, known = now.get(path), self._reported.get(path)
            if seen == known:
                continue
            if seen != previous.get(path):
                found["changing"].append(path)             # not the same twice yet: wait for the next look
                continue
            found["added" if known is None else "removed" if seen is None else "changed"].append(path)
            if seen is None:
                del self._reported[path]
            else:
                self._reported[path] = seen
        if not (force or found["added"] or found["changed"] or found["removed"]):
            return None
        if found["added"] or found["changed"] or found["removed"]:
            logger.info("plugin folders changed: %s", ", ".join(
                f"{len(found[k])} {k}" for k in ("added", "changed", "removed") if found[k]))
        self.on_change(found)
        return found

    def _run(self) -> None:
        looks = 0
        while not self._stop.wait(self.interval):
            try:
                looks += 1
                self.check(force=looks % RESYNC == 0)
            except Exception:  # noqa: BLE001 — the watcher must never stop watching
                logger.exception("the watcher failed a look; it will look again")
