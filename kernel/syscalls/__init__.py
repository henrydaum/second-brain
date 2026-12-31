"""Syscalls: the SDK methods the kernel itself provides to every plugin.

A plugin reaches anything outside itself only through these. They look like
methods other plugins provide, but they are always there, no plugin may provide
one of the same name, and the kernel implements them, so the policy sees every
door. Each capability is one class in its own module, written like a plugin: a
'name', one @capability("fs") method per SDK method and, beside a method that
needs judging, a @policy("fs.write") method, its rule: (self, caller, request) ->
verdict, 'request' being {"args": the call's arguments by name, defaults filled in;
"caller": who asks; "context": the chain's tags; "standing": the person's standing
answers for the method, {"allow": [...], "deny": [...]}}. What a standing entry
covers is the rule's to say, allowed and denied alike: a folder what is under it, a
site its subdomains, a command its sub-commands. Every method receives a Caller
first, then what the plugin passed. docs/SDK.md, docs/POLICY.md §2.
"""
from __future__ import annotations

from types import MethodType
from typing import Any, Callable

from kernel.plugin import policies, provided
from kernel.syscalls.app import App
from kernel.syscalls.approvals import Approvals
from kernel.syscalls.config import Config
from kernel.syscalls.dialog import DialogSyscall
from kernel.syscalls.fs import Fs
from kernel.syscalls.info import Info
from kernel.syscalls.kinds import Kinds
from kernel.syscalls.log import Log
from kernel.syscalls.net import Net
from kernel.syscalls.paths import Paths
from kernel.syscalls.plugins import Plugins
from kernel.syscalls.proc import Proc
from kernel.syscalls.scripts import Scripts
from kernel.syscalls.terminal import Terminal
from kernel.syscalls.threads import Threading
from kernel.syscalls.timers import Timers

CLASSES = (Log, Fs, Net, Proc, Scripts, Config, Paths, Plugins, App, Info, Approvals, DialogSyscall, Kinds, Timers,
           Threading, Terminal)
RESERVED = ("stream",)          # a capability the kernel provides through other machinery (kernel/handles.py)
NAMES = (*(cls.name for cls in CLASSES), *RESERVED)      # what no plugin may provide


def standard() -> tuple:
    """A fresh set of syscall objects (they hold state, e.g. running processes)."""
    return tuple(cls() for cls in CLASSES)


def methods(objects) -> dict[str, tuple[Callable[..., Any], Callable | None]]:
    """'fs.read' -> (handler taking a Caller first, its policy or None) for every
    @capability method of every syscall object. A marked method under another
    name than the object's, or a @policy naming no method of its class, is a
    slip in the kernel's own code and fails here, at startup."""
    out: dict[str, tuple[Callable[..., Any], Callable | None]] = {}
    for obj in objects:
        handlers, rules = provided(type(obj)), policies(type(obj))
        for name in {*handlers, *rules}:
            if name not in handlers or name.partition(".")[0] != obj.name:
                raise TypeError(f"{type(obj).__name__} marks {name!r}, which the class '{obj.name}' does not provide")
        for name, fn in handlers.items():
            out[name] = (MethodType(fn, obj), MethodType(rules[name], obj) if name in rules else None)
    return out
