"""log — write a line to the Second Brain log file.

The line is recorded under "plugin.<name of the calling plugin>" (or
"script.<name>" for a script). Logging never fails: whatever is passed is
turned into text.
"""
from __future__ import annotations

import logging
from typing import Any

from kernel.security import Caller
from kernel.plugin import capability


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
        prefix, _, name = caller.name.rpartition(":")                    # a script's box is named 'script:tidy'
        logging.getLogger(f"{prefix or 'plugin'}.{name}").log(level, "%s", message)
