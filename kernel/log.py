"""Logging: one setup, one file.

main.py calls setup() once. Everything in the kernel then logs the usual way —
logging.getLogger("kernel.<part>") — and plugins log through the SDK
(sdk.log.info(...), see kernel/syscalls/log.py), which lands in the same file under
the name "plugin.<plugin name>".

The file is DATA_DIR/logs/second-brain.log, rotated so it cannot grow without bound.
"""
from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

from kernel import paths
from kernel.observers import hide

FILE_NAME = "second-brain.log"
FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"
MAX_BYTES = 5 * 1024 * 1024
BACKUPS = 3

_handlers: list[logging.Handler] = []


def log_file() -> Path:
    return paths.LOGS / FILE_NAME


def setup(level: int = logging.INFO, console: bool = True) -> Path:
    """Send all logging to the log file (and, by default, the terminal).
    Safe to call again: it replaces its own handlers, e.g. after paths.relocate()."""
    root = logging.getLogger()
    for h in _handlers:
        root.removeHandler(h)
        h.close()
    _handlers.clear()

    paths.LOGS.mkdir(parents=True, exist_ok=True)
    formatter = _Hiding(FORMAT)
    file_handler = RotatingFileHandler(log_file(), maxBytes=MAX_BYTES, backupCount=BACKUPS, encoding="utf-8")
    _handlers.append(file_handler)
    if console:
        _handlers.append(logging.StreamHandler(sys.stderr))
    for h in _handlers:
        h.setFormatter(formatter)
        root.addHandler(h)
    root.setLevel(level)
    return log_file()


class _Hiding(logging.Formatter):
    """Every line, tracebacks too, with the secrets in it hidden (kernel/observers.py)."""

    def format(self, record: logging.LogRecord) -> str:
        line = super().format(record)
        try:
            return hide(line)
        except Exception:                                # noqa: BLE001 — a damaged settings file: the line as it is
            return line
