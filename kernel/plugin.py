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


def capability(name: str, label: str = "", kind: str = "", **meta: Any) -> Callable[[Callable], Callable]:
    """Mark a method as part of a capability this plugin provides:
    @capability("db", label="add a row to a table") makes db.insert callable by
    other plugins. 'label' is a few plain words shown in approval questions;
    'kind' says what the method is for, and further keywords are its data for
    that kind. Safety is never decided by the label. docs/SDK.md, "A plugin" and "Kinds".
    """
    if not isinstance(name, str) or not NAME_RE.match(name):
        raise TypeError(f'@capability needs the capability name, e.g. @capability("db"), got {name!r}')
    if not isinstance(label, str) or "\n" in label or len(label) > MAX_LABEL:
        raise TypeError(f"@capability's label is a few words on one line, at most {MAX_LABEL} characters")
    if not isinstance(kind, str) or (kind and not NAME_RE.match(kind)):
        raise TypeError(f'@capability\'s kind is a name like kind="tool", got {kind!r}')
    if meta and not kind:
        raise TypeError("@capability: keywords other than label and kind belong to a kind; say which with kind=\"...\"")

    def mark(method: Callable) -> Callable:
        setattr(method, CAPABILITY_MARK, name)
        setattr(method, LABEL_MARK, label)
        return method
    return mark


def policy(method_name: str) -> Callable[[Callable], Callable]:
    """Mark a method as the plugin's own rule for one of its capability methods
    (@policy("notes.delete")), run by the kernel before it, read-only, answering
    None (free), sdk.ask(...) or sdk.never(...) from 'request': args, caller,
    context and standing. A policy can only tighten. docs/SDK.md, "Judging your own methods".
    """
    if not isinstance(method_name, str) or not re.fullmatch(r"[a-z][a-z0-9_]*\.[a-z][a-z0-9_]*", method_name):
        raise TypeError(f'@policy needs the method it judges, e.g. @policy("notes.delete"), got {method_name!r}')

    def mark(method: Callable) -> Callable:
        setattr(method, POLICY_MARK, method_name)
        return method
    return mark


def observe(*names: str) -> Callable[[Callable], Callable]:
    """Mark a method that hears, after the fact, about the calls or events it names:
    @observe("fs.write", "fs.*", "*", "plugins", "settings"), written (self, sdk, event).
    Its answer is ignored and its failure only logged. docs/SDK.md, "Observing"."""
    if not names or not all(isinstance(n, str) and OBSERVED_RE.fullmatch(n) for n in names):
        raise TypeError(f'@observe names calls or events, e.g. @observe("fs.write") or @observe("plugins"), got {names!r}')

    def mark(method: Callable) -> Callable:
        setattr(method, OBSERVE_MARK, names)
        return method
    return mark


class Plugin:
    """Base class for every plugin. The declarations below are plain literals the
    kernel reads without importing the code; 'provides' and 'grants' it works
    out itself. The hooks it calls (on_load, on_unload, on_install,
    on_uninstall), @capability, @policy and @observe methods and the kinds a
    plugin may define are all in docs/SDK.md, "A plugin".
    """

    name: str = ""
    description: str = ""
    requires: list[str] = []
    pip: list[str] = []
    settings: dict[str, dict[str, Any]] = {}
    autoload: bool = True
    subprocess: bool = False
    timeout: float = 300.0
    memory_mb: int = 4096
    lockdown: bool = False
    kinds: dict[str, dict[str, Any]] = {}

    def __init__(self, settings: dict[str, Any] | None = None) -> None:
        # Instance-level settings are the *values* (defaults filled in by the kernel);
        # the class-level 'settings' dict is the declaration.
        self.settings = dict(settings or {})

    def on_load(self, sdk: Any) -> None: ...
    def on_unload(self, sdk: Any) -> None: ...
    def on_install(self, sdk: Any) -> None: ...
    def on_uninstall(self, sdk: Any) -> None: ...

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
    def policies(cls) -> dict[str, Callable]:
        """method name ("notes.delete") -> function, for every @policy on this class."""
        return {getattr(fn, POLICY_MARK): fn for fn in vars(cls).values()
                if callable(fn) and getattr(fn, POLICY_MARK, None)}

    @classmethod
    def observers(cls) -> dict[str, Callable]:
        """method's own name -> function, for every @observe on this class."""
        return {a: fn for a, fn in vars(cls).items() if callable(fn) and getattr(fn, OBSERVE_MARK, None)}
