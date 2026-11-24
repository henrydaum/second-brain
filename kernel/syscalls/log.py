"""log — write a line to the Second Brain log file.

The line is recorded under "plugin.<name of the calling plugin>" (or
"script.<name>" for a script). Logging never fails: whatever is passed is
turned into text.
"""
from __future__ import annotations

import logging
from typing import Any

from floor.syscalls import Caller
from secondbrain.plugin import capability


class Log:
    name = "log"

    @capability("log", label="write to the log")
    def debug(self, caller: Caller, message: Any) -> None:
        """Log a detail only worth reading when hunting a problem."""
        self._write(caller, logging.DEBUG, message)

    @capability("log", label="write to the log")
    def info(self, caller: Caller, message: Any) -> None:
        """Log what happened, for the record."""
        self._write(caller, logging.INFO, message)

    @capability("log", label="write to the log")
    def warning(self, caller: Caller, message: Any) -> None:
        """Log something that went wrong but was handled."""
        self._write(caller, logging.WARNING, message)

    @capability("log", label="write to the log")
    def error(self, caller: Caller, message: Any) -> None:
        """Log a failure."""
        self._write(caller, logging.ERROR, message)

    def _write(self, caller: Caller, level: int, message: Any) -> None:
        logging.getLogger(log_name(caller.name)).log(level, "%s", message)


def log_name(name: str, kind: str = "plugin") -> str:
    """The logger a plugin's lines go under: 'plugin.hello', or 'script.tidy'
    for the box named 'script:tidy'."""
    prefix, _, rest = name.rpartition(":")
    return f"{prefix or kind}.{rest}"
