"""The core SDK: capabilities the floor itself provides.

This is the immutable part of the SDK. Plugins add capabilities with
@capability and those come and go; the ones here are always present, cannot be
replaced by a plugin, and are implemented by the floor directly. To plugin code
they look exactly the same:

    self.sdk.log.info("Hello, world")

Adding a core capability: write a class below with a 'name' and one method per
SDK method, and list an instance in CORE. Every method receives 'caller' first —
the name of the calling plugin, filled in by the floor, never by the plugin —
followed by what the plugin passed.

Keep this file to what genuinely cannot be a plugin. Today: log.
"""
from __future__ import annotations

import functools
import logging
from typing import Any, Callable


class Log:
    """log — write a line to the Second Brain log file.

    The line is recorded under "plugin.<name of the calling plugin>". Logging
    never fails: whatever is passed is turned into text.
    """

    name = "log"

    def debug(self, caller: str, message: Any) -> None:
        self._write(caller, logging.DEBUG, message)

    def info(self, caller: str, message: Any) -> None:
        self._write(caller, logging.INFO, message)

    def warning(self, caller: str, message: Any) -> None:
        self._write(caller, logging.WARNING, message)

    def error(self, caller: str, message: Any) -> None:
        self._write(caller, logging.ERROR, message)

    def _write(self, caller: str, level: int, message: Any) -> None:
        logging.getLogger(f"plugin.{caller}").log(level, "%s", message)


CORE = (Log(),)

# Names no plugin may provide.
CAPABILITIES: tuple[str, ...] = tuple(c.name for c in CORE)


def table(caller: str) -> dict[str, Callable[..., Any]]:
    """The core part of one plugin's SDK table: 'log.info' -> handler, with the
    caller's name already bound."""
    out: dict[str, Callable[..., Any]] = {}
    for cap in CORE:
        for method in vars(type(cap)):
            if method.startswith("_") or not callable(getattr(cap, method)):
                continue
            out[f"{cap.name}.{method}"] = functools.partial(getattr(cap, method), caller)
    return out
