"""The plugin contract: the base class every plugin subclasses.

A plugin is one file (plugins/notes.py), or a folder whose entry is plugin.py
with helper files beside it. The entry holds one Plugin subclass whose class
attributes are plain literals, so the floor can read them by parsing (see
secondbrain.manifest) without ever importing plugin code.

The SDK is handed to every method that may use it, as the argument 'sdk':

    class HealthTracker(Plugin):
        name = "health_tracker"
        requires = ["db"]

        def on_load(self, sdk):
            sdk.db.define(table="health", columns=["day", "steps"])

        @capability("health")
        def log_steps(self, sdk, day: str, steps: int) -> None:
            sdk.db.insert(table="health", row={"day": day, "steps": steps})

Words:
  capability  a named set of methods other plugins can call, e.g. "db".
              The capability name is not the plugin name: the plugin "database"
              may provide "db", and other plugins require "db".
  method      one callable of a capability, e.g. db.insert, called by other
              plugins as sdk.db.insert(...).
"""
from __future__ import annotations

import re
from typing import Any, Callable

NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")

CAPABILITY_MARK = "__capability__"
APPROVAL_MODE_MARK = "__approval_mode__"
BUILTIN_MODES = ("lockdown", "ask", "yolo")     # the floor's own approval modes


def capability(name: str) -> Callable[[Callable], Callable]:
    """Mark a method as part of a capability this plugin provides.

        @capability("db")
        def insert(self, sdk, table: str, row: dict) -> int: ...

    makes db.insert available to other plugins. The capability name is the only
    thing that can be passed — safety is decided by the floor, never by the plugin.
    """
    if not isinstance(name, str) or not NAME_RE.match(name):
        raise TypeError(f'@capability needs the capability name, e.g. @capability("db"), got {name!r}')

    def mark(method: Callable) -> Callable:
        setattr(method, CAPABILITY_MARK, name)
        return method
    return mark


def approval_mode(name: str) -> Callable[[Callable], Callable]:
    """Offer a method as an approval mode — a way of answering the floor's
    approval questions that the user may choose, next to lockdown, ask and yolo:

        @approval_mode("careful")
        def careful(self, sdk, question: dict):
            '''Allow reading-only commands; ask the person about the rest.'''
            return True if question["call"] == "proc.run" and ... else None

    The method is called with the question as plain data and answers True
    (allow), False (refuse) or None (ask the person). Offering a mode is free;
    switching to it always needs the person's permission.
    """
    if not isinstance(name, str) or not NAME_RE.match(name) or name in BUILTIN_MODES:
        raise TypeError(f'@approval_mode needs a mode name other than {", ".join(BUILTIN_MODES)}, '
                        f'e.g. @approval_mode("careful"), got {name!r}')

    def mark(method: Callable) -> Callable:
        setattr(method, APPROVAL_MODE_MARK, name)
        return method
    return mark


class Plugin:
    """Base class for every plugin.

    Declarations (literals, read without importing):
      name         required; lowercase [a-z0-9_]; identifies the plugin
      description  one line saying what it does
      requires     capabilities this plugin cannot load without, e.g. ["db"]
      pip          pip packages to install before loading
      settings     {"key": {"default": ..., "description": "..."}} owned by this plugin

    Worked out by the floor from the code, never written:
      provides     the capabilities named in this class's @capability marks
      grants       every method the plugin's files call through the SDK
                   (sdk.db.insert -> "db.insert"). This is what the user's
                   approval of the plugin covers. A capability called but not
                   required is optional: if it is missing the call raises
                   sdk.Failed.

    Methods the floor calls, all optional, all given the SDK:
      on_load(self, sdk)      after every capability in 'requires' is available
      on_unload(self, sdk)    before the plugin goes away; release what the
                              floor can't see (threads, sockets)
      @capability("x") methods: def name(self, sdk, ...)
      @approval_mode("x") methods: def name(self, sdk, question) -> True | False | None
    """

    name: str = ""
    description: str = ""
    requires: list[str] = []
    pip: list[str] = []
    settings: dict[str, dict[str, Any]] = {}

    def __init__(self, settings: dict[str, Any] | None = None) -> None:
        # Instance-level settings are the *values* (defaults filled in by the floor);
        # the class-level 'settings' dict is the declaration.
        self.settings = dict(settings or {})

    def on_load(self, sdk: Any) -> None: ...
    def on_unload(self, sdk: Any) -> None: ...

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
    def approval_modes(cls) -> dict[str, Callable]:
        """mode name -> function, for every @approval_mode on this class."""
        return {getattr(fn, APPROVAL_MODE_MARK): fn for fn in vars(cls).values()
                if callable(fn) and getattr(fn, APPROVAL_MODE_MARK, None)}

    @classmethod
    def provides(cls) -> list[str]:
        return list(dict.fromkeys(m.split(".")[0] for m in cls.methods()))
