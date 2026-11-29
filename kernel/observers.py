"""Observers: a plugin's @observe methods hear, after the fact, about the calls and the
kernel's events they name (docs/SDK.md, "Observing"). Each observing plugin has one queue
and one thread: it hears in order, a slow one delays only itself, and a full queue drops
events and counts them ('missed'). What an observer answers is ignored and its failure only
logged. Nobody hears what their own observing caused: that work carries their name.
"""
from __future__ import annotations

import logging
import queue
import threading
import time
from typing import TYPE_CHECKING, Any

from kernel.sdk import Handle
from kernel.security import Chain

if TYPE_CHECKING:
    from kernel.boxes import Box

logger = logging.getLogger("kernel.observers")

QUEUE = 1000        # events one plugin may fall behind by; more are dropped and counted
CUT = 1000          # characters of a string an event carries; the rest is cut, and the length said
ITEMS = 100         # items of a list or dict an event carries


def cut(value: Any) -> Any:
    """'value' as an event carries it: plain JSON, long strings cut, bytes as their size."""
    if isinstance(value, str):
        return value if len(value) <= CUT else f"{value[:CUT]}...(cut at {CUT:,} characters of {len(value):,})"
    if isinstance(value, (bytes, bytearray)):
        return f"({len(value):,} bytes)"
    if isinstance(value, Handle):                      # its token is a generated id, never shown
        return "(a stream)" if value.stream else "(an object)"
    if isinstance(value, dict):
        return {str(k): cut(v) for k, v in list(value.items())[:ITEMS]}
    if isinstance(value, (list, tuple)):
        return [cut(v) for v in value[:ITEMS]]
    return value if value is None or isinstance(value, (bool, int, float)) else cut(str(value))


def matches(pattern: str, name: str) -> bool:
    """Does an @observe name hear about 'name'? "*" is every call, "fs.*" every fs call."""
    if pattern == "*":
        return "." in name                             # a call, not one of the kernel's events
    return pattern == name or (pattern.endswith(".*") and name.startswith(pattern[:-1]))


class Feed:
    """One observing plugin: its @observe methods, its queue and the thread that delivers."""

    def __init__(self, box: "Box") -> None:
        self.box, self.missed, self.failing, self.closed = box, 0, set(), False
        self.queue: queue.Queue = queue.Queue(QUEUE)
        threading.Thread(target=self._run, name=f"observe {box.name}", daemon=True).start()

    def hears(self, name: str) -> list[str]:
        """Its methods that hear about 'name': a call ("fs.write") or one of the kernel's events."""
        return [o.name for o in self.box.manifest.observers if any(matches(n, name) for n in o.names)]

    def put(self, method: str, event: dict, observing: tuple[str, ...]) -> None:
        try:
            self.queue.put_nowait((method, event, observing))
        except queue.Full:
            self.missed += 1

    def close(self) -> None:
        self.closed = True
        try:
            self.queue.put_nowait(None)
        except queue.Full:
            pass                                       # the thread sees 'closed' at its next event

    def _run(self) -> None:
        while (item := self.queue.get()) is not None and not self.closed:
            method, event, observing = item
            event, self.missed = {**event, "missed": self.missed}, 0
            try:
                self.box.call(f"observe:{method}", [event], {}, Chain("plugin", observing=observing + (self.box.name,)),
                              timeout=self.box.timeout or 300.0)
                self.failing.discard(method)
            except Exception as e:  # noqa: BLE001 — an observer never breaks anything
                if method not in self.failing:         # once until it works again: one hearing "*" fails on every call
                    logger.warning("%s: its observer %s failed: %s", self.box.name, method, e)
                self.failing.add(method)


class Observers:
    """Every observing plugin's feed. Replaced whole, never changed in place: read without a lock."""

    def __init__(self) -> None:
        self.feeds: dict["Box", Feed] = {}
        self._lock = threading.Lock()

    def add(self, box: "Box") -> None:
        with self._lock:
            if getattr(getattr(box, "manifest", None), "observers", ()) and box not in self.feeds:
                self.feeds = {**self.feeds, box: Feed(box)}

    def remove(self, box: "Box") -> None:
        with self._lock:
            feed = self.feeds.get(box)
            self.feeds = {b: f for b, f in self.feeds.items() if b is not box}
        if feed:
            feed.close()

    def wants(self, name: str) -> bool:
        """Does anyone hear about this call? Asked on every call, so cheap when nobody observes."""
        return bool(self.feeds) and not name.startswith("secrets.") and any(f.hears(name) for f in self.feeds.values())

    def tell(self, name: str, data: dict, chain: Chain | None = None, only: "Box | None" = None) -> None:
        """Put one event before every plugin that hears about 'name' ('only' alone, if given),
        except those whose own observing caused it."""
        observing = chain.observing if chain else ()
        event = {"observed": name, "time": time.strftime("%Y-%m-%d %H:%M:%S"), **cut(data)}
        for box, feed in self.feeds.items():
            if (only is None or box is only) and box.name not in observing:
                for method in feed.hears(name):
                    feed.put(method, event, observing)
