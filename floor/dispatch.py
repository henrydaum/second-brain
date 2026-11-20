"""Dispatch: the one path every SDK call takes.

Whether it comes down a pipe from a process box or straight from an inline
box, a call arrives here as (chain, "capability.method", args, kwargs) and goes:

  1. find who provides it — the floor's syscalls, or the box of the plugin
     that provides that capability (one provider per capability)
  2. ask the security policy (floor/policy.py) — may the caller do this?
  3. run it — the syscall, handed a Caller saying who is asking, or a call
     into the provider's box, which extends the chain with the provider's name

Errors come back as sdk.Failed / sdk.Denied with a code, unchanged however
many boxes they pass through.
"""
from __future__ import annotations

import logging
import threading
from typing import Any, TYPE_CHECKING

from floor import syscalls
from floor.handles import Handles
from floor.policy import MAX_DEPTH, Approver, Chain, Policy, Rating
from secondbrain.box import check_arguments
from secondbrain.sdk import Failed

if TYPE_CHECKING:
    from floor.boxes import Box

logger = logging.getLogger("floor.dispatch")

CALL_TIMEOUT = 300.0       # seconds a plugin-to-plugin call may run (its own running time)


class Dispatcher:
    def __init__(self, approver: Approver | None = None, syscall_objects=None) -> None:
        self.handles = Handles()
        self.syscall_objects = syscall_objects if syscall_objects is not None else syscalls.standard()
        self.syscalls = syscalls.methods(self.syscall_objects)
        self.policy = Policy({m: r for m, (_, r) in self.syscalls.items()} | {m: Rating.ALWAYS_SAFE for m in Handles.METHODS},
                             approver=approver)
        self.reserved = set(syscalls.names(self.syscall_objects))
        self.on_stop = None                        # set by whoever runs the app: on_stop(restart: bool)
        self.boxes: dict[str, "Box"] = {}          # every running box, by name
        self.providers: dict[str, "Box"] = {}      # capability -> the box providing it
        self._lock = threading.Lock()

    # --- who is here ----------------------------------------------------------
    def enlist(self, box: "Box") -> None:
        """Know about a running box, without offering its capabilities yet.
        A box from the app's own tree holds its whole grants list."""
        with self._lock:
            other = self.boxes.get(box.name)
            if other is not None and other is not box and not other.dead:
                raise Failed(f"a box named '{box.name}' is already running", "conflict")
            self.boxes[box.name] = box
        if box.tree == "bundled":
            self.policy.trust(box.key, box.grants)

    def provide(self, box: "Box") -> None:
        """Make a box's capabilities callable. One provider per capability."""
        with self._lock:
            for cap in box.provides:
                if cap in self.reserved:
                    raise Failed(f"'{cap}' is provided by the floor", "conflict")
                other = self.providers.get(cap)
                if other is not None and other is not box and not other.dead:
                    raise Failed(f"'{cap}' is already provided by '{other.name}'", "conflict")
            for cap in box.provides:
                self.providers[cap] = box
            self.boxes[box.name] = box

    def withdraw(self, box: "Box") -> None:
        """Hide a box's capabilities (first step of stopping it, or it died)."""
        with self._lock:
            for cap in [c for c, b in self.providers.items() if b is box]:
                del self.providers[cap]

    def forget(self, box: "Box") -> None:
        self.withdraw(box)
        with self._lock:
            if self.boxes.get(box.name) is box:
                del self.boxes[box.name]
        self.handles.drop(box)

    def available(self) -> list[str]:
        with self._lock:
            provided = [m for b in set(self.providers.values()) for m in b.methods]
        return sorted([*self.syscalls, *Handles.METHODS, *provided])

    # --- the path -------------------------------------------------------------
    def dispatch(self, chain: Chain, method: str, args: list, kwargs: dict) -> Any:
        if len(chain.links) > MAX_DEPTH:
            raise Failed(f"calls nested more than {MAX_DEPTH} plugins deep: {chain}", "too_deep")
        if method in Handles.METHODS:                  # stream.next / stream.close
            return self.handles.call(chain, method, args, kwargs)
        if method in self.syscalls:
            fn, _ = self.syscalls[method]
            self._check(chain, method, args, kwargs)
            caller = self.caller(chain)
            check_arguments(fn, [caller, *args], kwargs, method)
            try:
                return fn(caller, *args, **kwargs)
            except Failed:
                raise
            except Exception as e:
                logger.exception("syscall %s failed", method)
                raise Failed(f"{method} failed: {type(e).__name__}: {e}", "error") from e
        box = self.providers.get(method.partition(".")[0])
        if box is None or box.dead or method not in box.methods:
            raise Failed(f"'{method}' is not available to '{chain.caller}'", "unavailable")
        self._check(chain, method, args, kwargs)
        return box.call(method, args, kwargs, chain, timeout=CALL_TIMEOUT)

    def close(self) -> None:
        """Stop every box, then let each syscall release what it holds (running processes)."""
        for box in list(self.boxes.values()):
            try:
                box.stop()
            except Exception:
                logger.exception("stopping %s", box.name)
        for obj in self.syscall_objects:
            closer = getattr(obj, "_close", None)
            if closer:
                closer()

    def caller(self, chain: Chain) -> syscalls.Caller:
        box = self.boxes.get(chain.caller) if chain.links else None
        if box is None:
            return syscalls.Caller(chain.caller, chain.caller, "floor" if not chain.links else "unknown", chain, self)
        return syscalls.Caller(box.name, box.key, box.tree, chain, self)

    def _check(self, chain: Chain, method: str, args: list, kwargs: dict) -> None:
        if not chain.links:                            # the floor itself is asking
            return
        caller = self.boxes.get(chain.caller)
        if caller is None:
            self.policy.check(chain, method, args, kwargs, who=f"unknown:{chain.caller}", grants=())
        else:
            self.policy.check(chain, method, args, kwargs, who=caller.key, grants=caller.grants)
