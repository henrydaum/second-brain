"""The floor's own persistence: a few JSON files in the data folder.

The floor keeps no database (the 'db' capability is a plugin). What it must
remember lives in small files, each read whole and rewritten whole — written
to a temporary file, flushed to disk, then swapped into place — so a crash
leaves either the old file or the new one, never half of each.

  settings.json   setting values: "floor.<key>" and "<plugin>.<key>" -> value
  installed.json  the installed plugins and what installing each did (floor/installs.py)
"""
from __future__ import annotations

import json
import os
import tempfile
import threading
from pathlib import Path
from typing import Any, Callable

from floor import paths

_lock = threading.RLock()


def path(name: str) -> Path:
    return paths.DATA_DIR / f"{name}.json"


def read(name: str) -> dict[str, Any]:
    """The file's contents, or {} if it doesn't exist yet."""
    with _lock:
        try:
            data = json.loads(path(name).read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        except ValueError as e:
            from secondbrain.sdk import Failed
            raise Failed(f"the floor's {name}.json is damaged ({e}); fix or delete {path(name)}", "io_error") from None
        if not isinstance(data, dict):
            from secondbrain.sdk import Failed
            raise Failed(f"the floor's {name}.json should hold an object; fix or delete {path(name)}", "io_error")
        return data


def write(name: str, data: dict[str, Any]) -> None:
    target = path(name)
    target.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    with _lock:
        try:
            if os.stat(target).st_nlink > 1:              # someone linked to it: don't leave them the old contents
                with open(target, "r+b") as old:
                    old.truncate(0)
        except FileNotFoundError:
            pass
        fd, tmp = tempfile.mkstemp(prefix=f".{name}.", suffix=".tmp", dir=target.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(text)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, target)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
        _fsync_dir(target.parent)


def update(name: str, change: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
    """Read, change in place, write back — as one step with respect to this process."""
    with _lock:
        data = read(name)
        change(data)
        write(name, data)
        return data


def _fsync_dir(folder: Path) -> None:
    try:
        fd = os.open(folder, os.O_RDONLY)
    except OSError:
        return                                   # not possible on every platform (Windows)
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)
