"""The plugin contract: the base class every plugin subclasses.

A plugin is one file (plugins/notes.py), or a folder whose entry is plugin.py
with helper files beside it. The entry holds one Plugin subclass whose class
attributes are plain literals, so the kernel can read them by parsing (see
kernel.manifest) without ever importing plugin code.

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
POLICY_MARK = "__policy__"
OBSERVE_MARK = "__observe__"
EVENTS = ("plugins", "settings")    # what an observer may hear about besides calls
OBSERVED_RE = re.compile(r"\*|[a-z][a-z0-9_]*\.(\*|[a-z][a-z0-9_]*)|" + "|".join(EVENTS))
LABEL_MARK = "__label__"
MAX_LABEL = 80                 # characters in a capability method's human-readable label
MAX_TIMEOUT = 3600.0           # the longest 'timeout' a plugin may declare, in seconds
MAX_MEMORY_MB = 16384          # the most 'memory_mb' a plugin may declare
BUILTIN_MODES = ("lockdown", "ask", "yolo")     # the kernel's own approval modes


def _mark(marks: dict[str, Any]) -> Callable[[Callable], Callable]:
    """A decorator that leaves marks on a method. What they may say is checked where the kernel reads the
    source (kernel/manifest.py), before any of it runs."""
    def mark(method: Callable) -> Callable:
        vars(method).update(marks)
        return method
    return mark


def capability(name: str, label: str = "", kind: str = "", **meta: Any) -> Callable[[Callable], Callable]:
    """Mark a method as part of a capability this plugin provides: @capability("db",
    label="add a row to a table") makes db.insert callable by other plugins. 'label' is a
    few plain words shown in approval questions; 'kind' says what the method is for, and
    further keywords are its data for that kind. Safety is never decided by the label.
    docs/SDK.md, "A plugin" and "Kinds"."""
    return _mark({CAPABILITY_MARK: name, LABEL_MARK: label})


def policy(*methods: str) -> Callable[[Callable], Callable]:
    """Mark a method as the plugin's own rule for one or more of its capability methods
    (@policy("notes.delete")), run by the kernel before each, read-only, answering None (free),
    sdk.ask(...) or sdk.never(...) from 'request': args, caller, context and standing. A
    policy can only tighten. docs/SDK.md, "Judging your own methods"."""
    return _mark({POLICY_MARK: methods})


def observe(*names: str) -> Callable[[Callable], Callable]:
    """Mark a method that hears, after the fact, about the calls or events it names:
    @observe("fs.write", "fs.*", "*", "plugins", "settings"), written (self, sdk, event).
    Its answer is ignored and its failure only logged. docs/SDK.md, "Observing"."""
    return _mark({OBSERVE_MARK: names})


def marked(cls: type, mark: str) -> dict[str, Callable]:
    """The methods a class's own body puts this mark on, by name, in the order they are written."""
    return {name: fn for name, fn in vars(cls).items() if callable(fn) and getattr(fn, mark, None)}


def provided(cls: type) -> dict[str, Callable]:
    """'capability.method' -> function, for every @capability method of a class."""
    return {f"{getattr(fn, CAPABILITY_MARK)}.{name}": fn for name, fn in marked(cls, CAPABILITY_MARK).items()}


def policies(cls: type) -> dict[str, Callable]:
    """'capability.method' -> the function that judges it, for every @policy method of a class."""
    return {method: fn for fn in marked(cls, POLICY_MARK).values() for method in getattr(fn, POLICY_MARK)}


class Plugin:
    """Base class for every plugin. The declarations below are plain literals the
    kernel reads without importing the code; 'provides' and 'grants' it works out
    itself. The hooks it calls (on_load, on_unload, on_install, on_uninstall),
    @capability, @policy and @observe methods and the kinds a plugin may define
    are all in docs/SDK.md, "A plugin"."""

    name: str = ""
    description: str = ""
    requires: list[str] = []
    pip: list[str] = []
    settings: dict[str, dict[str, Any]] = {}
    subprocess: bool = False
    timeout: float = 300.0
    memory_mb: int = 4096
    kinds: dict[str, dict[str, Any]] = {}

    def __init__(self, settings: dict[str, Any] | None = None) -> None:
        # Instance-level settings are the *values* (defaults filled in by the kernel);
        # the class-level 'settings' dict is the declaration.
        self.settings = dict(settings or {})

    def on_load(self, sdk: Any) -> None: ...
    def on_unload(self, sdk: Any) -> None: ...
    def on_install(self, sdk: Any) -> None: ...
    def on_uninstall(self, sdk: Any) -> None: ...
