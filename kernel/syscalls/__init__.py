"""Syscalls: the SDK methods the kernel itself provides to every plugin.

A plugin reaches anything outside itself — files, the network, processes, the
kernel's settings — only through these. They look like methods other plugins
provide, but they are always there, no plugin may provide one of the same
name, and the kernel implements them itself, so the policy sees every door.

Each capability is one class in its own module, written the way a plugin is:
a 'name', one @capability("fs") method per SDK method, and beside a method
that needs judging a @policy("fs.write") method — its rule (kernel/rules.py). A
method with no policy is free; one without the @capability mark is a helper.
Every method receives a Caller first — who is asking, filled in by the kernel —
then what the plugin passed. The reference for every method is docs/SDK.md.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, TYPE_CHECKING

from kernel.plugin import CAPABILITY_MARK, POLICY_MARK

if TYPE_CHECKING:
    from kernel.dispatch import Dispatcher
    from kernel.security import Chain

# Capabilities the kernel provides through other machinery (kernel/handles.py).
RESERVED = ("stream",)
WINDOWS = os.name == "nt"


@dataclass(frozen=True)
class Caller:
    """Who is making a syscall. Built by dispatch from the call chain."""
    name: str                  # the plugin's name, 'script:<stem>', or 'kernel'
    key: str                   # '<tree>:<name>' — who it is to the policy
    tree: str                  # 'bundled' | 'installed' | 'workspace' | 'kernel' | ...
    chain: "Chain"
    dispatcher: "Dispatcher"


def resolve_path(path: Any, base: Path | None = None, link: bool = False) -> Path:
    """The real path a plugin's path points at: '~' expanded, relative paths
    taken from 'base' (default: the agent workspace — never the box's working
    folder), and symlinks followed, so what the policy judges is what the act
    touches. link=True keeps the last part unresolved, for acts on a link
    itself (delete it, move it)."""
    from kernel import paths
    from kernel.sdk import Failed
    if not isinstance(path, str) or not path or "\x00" in path:
        raise Failed(f"{path!r} is not a path", "invalid_argument")
    if WINDOWS and path.startswith("\\\\?\\"):   # Windows: the '\\?\' spelling names the same file; judge the plain one
        path = "\\\\" + path[8:] if path[4:8].upper() == "UNC\\" else path[4:]
    p = Path(os.path.expanduser(path))
    if not p.is_absolute():
        p = (base or paths.WORKSPACE.path) / p
    p = Path(os.path.normpath(p))
    if link:
        if WINDOWS and p.name[-1:] in ". ":      # Windows drops a trailing dot or space: a second spelling of any name
            raise Failed(f"{path!r} ends in a dot or a space", "invalid_argument")
        if WINDOWS and os.path.lexists(p) and not (os.path.islink(p) or os.path.isjunction(p)):
            return Path(os.path.realpath(p))              # a short name (SETTIN~1.JSO) is judged by its real name
        return Path(os.path.realpath(p.parent)) / p.name
    return Path(os.path.realpath(p))


def standard() -> tuple:
    """A fresh set of syscall objects (they hold state, e.g. running processes)."""
    from kernel.syscalls.app import App
    from kernel.syscalls.config import Config, Secrets
    from kernel.syscalls.fs import Fs
    from kernel.syscalls.log import Log
    from kernel.syscalls.net import Net
    from kernel.syscalls.paths import Paths
    from kernel.syscalls.plugins import Plugins
    from kernel.syscalls.proc import Proc
    from kernel.syscalls.scripts import Scripts
    from kernel.syscalls.approvals import Approvals
    from kernel.syscalls.info import Info
    from kernel.syscalls.dialog import DialogSyscall
    from kernel.syscalls.kinds import Kinds
    from kernel.syscalls.terminal import Terminal
    from kernel.syscalls.threads import Threading
    from kernel.syscalls.timers import Timers
    return (Log(), Fs(), Net(), Proc(), Scripts(), Config(), Secrets(), Paths(), Plugins(), App(), Info(), Approvals(),
            DialogSyscall(), Kinds(), Timers(), Threading(), Terminal())


def methods(objects) -> dict[str, tuple[Callable[..., Any], Callable | None]]:
    """'fs.read' -> (handler taking a Caller first, its policy or None) for every
    @capability method of every syscall object. A marked method under another
    name than the object's, or a @policy naming no method of its class, is a
    slip in the kernel's own code and fails here, at startup."""
    out: dict[str, tuple[Callable[..., Any], Callable | None]] = {}
    for obj in objects:
        policies = {}                                    # 'fs.write' -> the bound policy method
        for attr, fn in vars(type(obj)).items():
            if callable(fn) and getattr(fn, POLICY_MARK, None):
                policies[getattr(fn, POLICY_MARK)] = getattr(obj, attr)
        for attr, fn in vars(type(obj)).items():
            cap = getattr(fn, CAPABILITY_MARK, None) if callable(fn) else None
            if cap is None:
                continue
            if cap != obj.name:
                raise TypeError(f"{type(obj).__name__}.{attr} is marked @capability({cap!r}) but the class provides {obj.name!r}")
            out[f"{cap}.{attr}"] = (getattr(obj, attr), policies.pop(f"{cap}.{attr}", None))
        if policies:
            raise TypeError(f"{type(obj).__name__} has a @policy for {', '.join(policies)}, which it does not provide")
    return out


def names(objects) -> tuple[str, ...]:
    """Capability names no plugin may provide."""
    return tuple(o.name for o in objects) + RESERVED


# Every name a standard kernel provides — what discovery refuses in plugins.
NAMES = ("log", "fs", "net", "proc", "scripts", "config", "secrets", "paths", "plugins", "app", "info", "approvals", "dialog",
         "kinds", "timers", "threading", "terminal") + RESERVED
