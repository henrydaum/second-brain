"""The plugin contract: the base class every plugin subclasses.

A plugin is one file holding one Plugin subclass. Its class attributes are
plain literals so the floor can read them by parsing the file (see
secondbrain.manifest) without ever importing plugin code.

Words:
  capability  a named set of methods other plugins can call, e.g. "db".
              The capability name is not the plugin name: the plugin "database"
              may provide "db", and other plugins require "db".
  method      one callable of a capability, e.g. db.insert. Other plugins call
              it as self.sdk.db.insert(...).
"""
from __future__ import annotations

import re
from typing import Any, Callable

NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")

CAPABILITY_MARK = "__capability__"


def capability(name: str) -> Callable[[Callable], Callable]:
    """Mark a method as part of a capability this plugin provides.

        @capability("db")
        def insert(self, table: str, row: dict) -> int: ...

    makes db.insert available to other plugins. The capability name is the only
    thing that can be passed — safety is decided by the floor, never by the plugin.
    """
    if not isinstance(name, str) or not NAME_RE.match(name):
        raise TypeError(f'@capability needs the capability name, e.g. @capability("db"), got {name!r}')

    def mark(method: Callable) -> Callable:
        setattr(method, CAPABILITY_MARK, name)
        return method
    return mark


class Plugin:
    """Base class for every plugin.

    Declarations (literals, read without importing):
      name         required; lowercase [a-z0-9_]; identifies the plugin
      description  one line for humans and the agent
      requires     capabilities this plugin cannot load without, e.g. ["db"]
      pip          pip packages to install before loading
      settings     {"key": {"default": ..., "description": "..."}} owned by this plugin

    Worked out by the floor from the code, never written:
      provides     the capabilities named in this class's @capability marks
      grants       every method this plugin calls through the SDK
                   (self.sdk.db.insert -> "db.insert"). This is what the user's
                   approval of the plugin covers. A capability called but not
                   required is optional: if it is missing the call raises
                   self.sdk.Failed.

    Lifecycle hooks (optional):
      on_load()    after every capability in 'requires' is available
      on_unload()  before the plugin goes away; release what the floor can't see
                   (threads, sockets). What was set up through the SDK is undone
                   by the floor.
    """

    name: str = ""
    description: str = ""
    requires: list[str] = []
    pip: list[str] = []
    settings: dict[str, dict[str, Any]] = {}

    def __init__(self, sdk: Any, settings: dict[str, Any] | None = None) -> None:
        self.sdk = sdk
        # Instance-level settings are the *values* (defaults filled in by the floor);
        # the class-level 'settings' dict is the declaration.
        self.settings = dict(settings or {})

    def on_load(self) -> None: ...
    def on_unload(self) -> None: ...

    @classmethod
    def methods(cls) -> dict[str, Callable]:
        """'capability.method' -> function, for every @capability on this class."""
        found = {}
        for attr, fn in vars(cls).items():                       # definition order
            cap = getattr(fn, CAPABILITY_MARK, None) if callable(fn) else None
            if cap:
                found[f"{cap}.{attr}"] = fn
        return found

    @classmethod
    def provides(cls) -> list[str]:
        return list(dict.fromkeys(m.split(".")[0] for m in cls.methods()))
