"""The kernel's own persistence: a few JSON files in the data folder.

The kernel keeps no database (the 'db' capability is a plugin). What it must
remember lives in small files, each read whole and rewritten whole — written
to a temporary file, flushed to disk, then swapped into place — so a crash
leaves either the old file or the new one, never half of each.

  settings.json   setting values: "kernel.<key>" and "<plugin>.<key>" -> value; "kernel.disabled" (installs.turn_off)
  installed.json  the installed plugins and what installing each did (kernel/installs.py)
"""
from __future__ import annotations

import json
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable

from kernel import paths

_lock = threading.RLock()
RETRY = 1.0         # seconds a swap is retried on Windows while another program holds the file (KI-77)


def replace(src: str | Path, dst: str | Path) -> None:
    """os.replace (a file or a folder). On Windows a virus scanner or indexer may hold
    a file just written for a moment, and the swap fails 'Access denied': try again."""
    deadline = time.monotonic() + RETRY
    while True:
        try:
            return os.replace(src, dst)
        except PermissionError:
            if os.name != "nt" or time.monotonic() > deadline:
                raise
            time.sleep(0.05)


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
            from kernel.sdk import Failed
            raise Failed(f"the kernel's {name}.json is damaged ({e}); fix or delete {path(name)}", "io_error") from None
        if not isinstance(data, dict):
            from kernel.sdk import Failed
            raise Failed(f"the kernel's {name}.json should hold an object; fix or delete {path(name)}", "io_error")
        return data


def write(name: str, data: dict[str, Any]) -> None:
    target = path(name)
    target.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    with _lock:
        fd, tmp = tempfile.mkstemp(prefix=f".{name}.", suffix=".tmp", dir=target.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(text)
                f.flush()
                os.fsync(f.fileno())
            replace(tmp, target)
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
