"""Handles: references to things that stay with the plugin that made them.

A plugin's method may return a live object wrapped in handle(obj), or be a
generator (a stream). The object stays in the provider's box; the box hands
the floor a *local* id, and the floor gives callers a token of its own —
unguessable, meaningful only here. When a token comes back as an argument to
the plugin that owns it, the floor swaps it for the local id again, and the box
passes its method the real object.

Streams are read through two core methods the SDK calls for you:
  stream.next(handle, max_items) -> {"items": [...], "done": bool}
  stream.close(handle)                            (the provider's finally runs)
A token dies when its owner stops. Streams a plugin still holds when it stops
are closed.
"""
from __future__ import annotations

import secrets
import threading
from dataclasses import dataclass, field
from typing import Any, TYPE_CHECKING

from secondbrain import wire
from secondbrain.box import RELEASE, STREAM_NEXT, Owned, check_arguments
from secondbrain.sdk import Failed, Handle

if TYPE_CHECKING:
    from floor.boxes import Box
    from floor.policy import Chain


@dataclass
class _Entry:
    owner: "Box"
    local: str
    stream: bool
    holders: set[str] = field(default_factory=set)


class Floor:
    """The floor as an owner: a built-in that yields (net.http with stream=True)
    keeps its generator here, and reads go to it as they would to a box."""
    name = "floor"
    dead = False
    timeout = None

    def __init__(self) -> None:
        self.owned = Owned()

    def call(self, method: str, args: list, kwargs: dict | None = None, chain: Any = None,
             timeout: float | None = None) -> Any:
        if method == STREAM_NEXT:
            return self.owned.next(args[0].token, (kwargs or {}).get("max_items", 64))
        return self.owned.release(args[0].token)


class Handles:
    METHODS = ("stream.next", "stream.close")      # the core methods that read streams
    LIMIT = 1000                                   # live handles one owner may hand out

    def __init__(self) -> None:
        self._entries: dict[str, _Entry] = {}
        self._lock = threading.Lock()
        self.floor = Floor()

    def keep(self, generator, holder: str) -> Handle:
        """A stream from a built-in: kept by the floor, handed to 'holder'."""
        return self.export(self.floor, self.floor.owned.export(generator), holder)

    def export(self, owner: "Box", value: Any, holder: str) -> Any:
        """Replace the local Handles in a value returned by 'owner' with floor tokens
        held by 'holder'. A floor token 'owner' was given and passes on makes
        'holder' a holder too."""
        def mint(h: Handle) -> Handle:
            if not h.token.startswith("local:"):
                entry = self._use(h, owner.name)
                with self._lock:
                    entry.holders.add(holder)
                return h
            token = secrets.token_urlsafe(16)
            with self._lock:
                if sum(1 for e in self._entries.values() if e.owner is owner) >= self.LIMIT:
                    raise Failed(f"'{owner.name}' has handed out {self.LIMIT} handles that are still open; "
                                 "close some (end streams, release handles) first", "too_many_handles")
                self._entries[token] = _Entry(owner, h.token, h.stream, {holder})
            return Handle(token, h.stream)
        return wire.walk(value, mint)

    def localize(self, target: "Box", value: Any, caller: str) -> Any:
        """Prepare arguments 'caller' is sending to 'target': tokens 'target' owns
        become its local ids; others are passed on, and 'target' now holds them too."""
        def swap(h: Handle) -> Handle:
            entry = self._use(h, caller)
            if entry.owner is target:
                return Handle(entry.local, entry.stream)
            with self._lock:
                entry.holders.add(target.name)
            return h
        return wire.walk(value, swap)

    def call(self, chain: "Chain", method: str, args: list, kwargs: dict) -> Any:
        """stream.next(handle, max_items=64) / stream.close(handle), for the last
        plugin in 'chain'. The provider's generator runs as part of that chain."""
        fn = self.next if method == "stream.next" else self.close
        check_arguments(fn, [chain, *args], kwargs, method)
        return fn(chain, *args, **kwargs)

    def next(self, chain: "Chain", handle: Any, max_items: int = 64) -> dict:
        """The next batch of a stream's items: {items, done}. (Iterating a stream does this for you.)"""
        entry = self._use(handle, chain.caller)
        if not entry.stream:
            raise Failed("that handle is not a stream", "invalid_argument")
        batch = entry.owner.call(STREAM_NEXT, [Handle(entry.local, True)], {"max_items": max_items}, chain,
                                 timeout=_limit(entry.owner))
        if batch.get("done"):
            self._forget(handle.token)
        batch["items"] = self.export(entry.owner, batch["items"], chain.caller)
        return batch

    def close(self, chain: "Chain", handle: Any) -> None:
        """End a stream early; the provider's generator finishes (its finally runs)."""
        entry = self._use(handle, chain.caller)
        self._forget(handle.token)
        if not entry.owner.dead:
            entry.owner.call(RELEASE, [Handle(entry.local, entry.stream)], {}, chain, timeout=_limit(entry.owner))

    def drop(self, box: "Box") -> None:
        """A box stopped: its own tokens die; streams it was the only holder of are closed."""
        with self._lock:
            owned = [t for t, e in self._entries.items() if e.owner is box]
            for t in owned:
                del self._entries[t]
            orphaned = []
            for t, e in self._entries.items():
                e.holders.discard(box.name)
                if not e.holders:
                    orphaned.append((t, e))
            for t, _ in orphaned:
                del self._entries[t]
        for _, e in orphaned:
            if not e.owner.dead:
                try:
                    e.owner.call(RELEASE, [Handle(e.local, e.stream)], timeout=_limit(e.owner))
                except Failed:
                    pass

    def _use(self, handle: Any, caller: str) -> _Entry:
        token = handle.token if isinstance(handle, Handle) else None
        with self._lock:
            entry = self._entries.get(token) if token else None
        if entry is None:
            raise Failed("unknown or expired handle (its owner may have stopped)", "unknown_handle")
        if caller not in entry.holders:
            raise Failed(f"'{caller}' was never given that handle", "unknown_handle")
        if entry.owner.dead:
            self._forget(token)
            raise Failed(f"the handle's owner '{entry.owner.name}' has stopped", "unknown_handle")
        return entry

    def _forget(self, token: str) -> None:
        with self._lock:
            self._entries.pop(token, None)


def _limit(box: "Box") -> float:
    """How long one batch (or closing) may take: the provider's own per-call
    limit, as for any call into it — a stream that hangs half way is cut off too."""
    from floor.dispatch import CALL_TIMEOUT
    return box.timeout or CALL_TIMEOUT
