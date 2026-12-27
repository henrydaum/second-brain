"""Observers: a plugin's @observe methods hear, after the fact, about the calls and the
kernel's events they name (docs/SDK.md, "Observing"). Each observing plugin has one queue
and one thread: it hears in order, a slow one delays only itself, and a full queue drops
events and counts them ('missed'). What an observer answers is ignored and its failure only
logged. Nobody hears what their own observing caused: that work carries their name.
"""
from __future__ import annotations

import contextlib
import logging
import queue
import threading
import time
from typing import TYPE_CHECKING, Any

from kernel import store, values
from kernel.sdk import Handle
from kernel.security import Chain

if TYPE_CHECKING:
    from kernel.boxes import Box

logger = logging.getLogger("kernel.observers")

QUEUE = 1000        # events one plugin may fall behind by; more are dropped and counted
CUT = 1000          # characters of a string an event carries; the rest is cut, and the length said
ITEMS = 100         # items of a list or dict an event carries
SHORTEST = 8        # characters a secret needs to be hidden; shorter would blank out words and invite guesses
ANSWERS: set[str] = set()   # answers to secret dialogs: kept in memory, never written


def known() -> tuple[str, ...]:
    """Every secret the kernel knows: the stored secret settings' values, and the answers to
    secret dialogs. The longest first, so one that contains another is hidden whole."""
    stored = [v for k, v in store.read("settings").items() if k in values.SECRETS]
    found = {s for s in strings(stored) + list(ANSWERS) if len(s) >= SHORTEST}
    return tuple(sorted(found, key=len, reverse=True))


def hide(text: str, secrets: tuple[str, ...] | None = None) -> str:
    """'text' with every secret in it read as "(secret)": for observers, the log and errors."""
    for secret in known() if secrets is None else secrets:
        text = text.replace(secret, "(secret)")
    return text


def redact(value: Any, secrets: tuple[str, ...], exact=()) -> Any:
    """Hide secrets throughout a result, including its keys. Short answers count only on an exact match."""
    if isinstance(value, str):
        return "(secret)" if value in exact else hide(value, secrets)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return "(secret)" if str(value) in exact or str(value) in secrets else value
    if isinstance(value, dict):
        return {redact(k, secrets, exact): redact(v, secrets, exact) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact(x, secrets, exact) for x in value]
    return value


def cut(value: Any, secrets: tuple[str, ...] = ()) -> Any:
    """'value' as an event carries it: plain JSON, every secret replaced, long strings cut,
    bytes as their size."""
    if isinstance(value, str):
        value = hide(value, secrets)
        return value if len(value) <= CUT else f"{value[:CUT]}...(cut at {CUT:,} characters of {len(value):,})"
    if isinstance(value, (bytes, bytearray)):
        return f"({len(value):,} bytes)"
    if isinstance(value, Handle):                      # its token is a generated id, never shown
        return "(a stream)" if value.stream else "(an object)"
    if isinstance(value, dict):
        return {hide(str(k), secrets): cut(v, secrets) for k, v in list(value.items())[:ITEMS]}
    if isinstance(value, (list, tuple)):
        return [cut(v, secrets) for v in value[:ITEMS]]
    if isinstance(value, (int, float)) and not isinstance(value, bool):    # a secret number, by its digits
        return "(secret)" if str(value) in secrets else value
    return value if value is None or isinstance(value, bool) else cut(str(value), secrets)


def strings(value: Any) -> list[str]:
    """Every string inside a setting's value (a number as its digits): a secret may be a dict of tokens."""
    if isinstance(value, dict):
        return [s for v in value.values() for s in strings(v)]
    if isinstance(value, list):
        return [s for v in value for s in strings(v)]
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return [str(value)]
    return [value] if isinstance(value, str) else []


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
        with contextlib.suppress(queue.Full):  # the thread sees 'closed' at its next event
            self.queue.put_nowait(None)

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
        return bool(self.feeds) and any(f.hears(name) for f in self.feeds.values())

    def tell(self, name: str, data: dict, chain: Chain | None = None, only: "Box | None" = None) -> None:
        """Put one event, every secret in it hidden, before every plugin that hears about 'name'
        ('only' alone, if given), except those whose own observing caused it."""
        observing = chain.observing if chain else ()
        hearing = [(feed, method) for box, feed in self.feeds.items()
                   if (only is None or box is only) and box.name not in observing for method in feed.hears(name)]
        if hearing:
            event = {"observed": name, "time": time.strftime("%Y-%m-%d %H:%M:%S"), **cut(data, known())}
            for feed, method in hearing:
                feed.put(method, event, observing)
