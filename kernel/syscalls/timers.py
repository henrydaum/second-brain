"""timers — run one of your own methods every so often.

A plugin that must poll asks the kernel to call one of its methods every N
seconds instead of keeping a thread: sdk.timers.every(60, "_poll"). Any method
of its class will do, as for sdk.threading. One scheduler thread; each tick is
one more call into the box, started by nobody (Chain("plugin", (name,))), so
what it does is judged call by call. A tick still running when the next is due
is skipped, and so is one due before the plugin's on_load has finished; one
that fails is noted in last_error and the timer keeps going.
A plugin's timers are cancelled when it unloads, dies or reloads.
"""
from __future__ import annotations

import logging
import secrets
import threading
import time
from typing import Any

from kernel.handles import call_limit
from kernel.security import Chain
from kernel.syscalls import Caller
from kernel.sandbox import OWN
from kernel.plugin import capability
from kernel.sdk import Failed

logger = logging.getLogger("kernel.timers")

MIN_SECONDS = 1.0               # the shortest period
MAX_SECONDS = 86400.0           # the longest: a day
MAX_TIMERS = 32                 # timers one plugin may have at once


class Timers:
    name = "timers"              # every method is free: a tick is judged when it runs

    def __init__(self) -> None:
        self._timers: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()
        self._wake = threading.Event()       # set when the table changed: the scheduler looks again
        self._thread: threading.Thread | None = None
        self._closed = False

    @capability("timers", label="run one of your methods every so often")
    def every(self, caller: Caller, seconds: float, method: str, args: dict | None = None) -> str:
        """Call one of your own methods ('_poll': self._poll(sdk, **args)) every 'seconds'
        (1 to 86400), starting after the first period; returns the timer's id. What a tick
        does is judged when it runs, as the plugin's own work; a tick still running when
        the next is due is skipped, and one that fails is noted in list()'s last_error."""
        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not MIN_SECONDS <= seconds <= MAX_SECONDS:
            raise Failed(f"seconds must be a number from {MIN_SECONDS:g} to {MAX_SECONDS:g}", "invalid_argument")
        box = caller.dispatcher.boxes.get(caller.name)
        name = method.rpartition(".")[2] if box is not None and method in box.methods else method   # "mail.poll": poll
        if box is None or not isinstance(name, str) or not name.isidentifier() or name.startswith("__"):
            raise Failed(f"timers run your own methods by name, like '_poll'; not {method!r}", "invalid_argument")
        if args is None:
            args = {}
        if not isinstance(args, dict):
            raise Failed("args must be a dict of keyword arguments, e.g. {'folder': 'inbox'}", "invalid_argument")
        entry = {"id": secrets.token_urlsafe(12), "owner": caller.key, "method": method,
                 "seconds": float(seconds), "args": args, "runs": 0, "last_started": None, "last_error": None,
                 "running": False, "due": time.monotonic() + seconds, "call": (box, OWN + name)}
        with self._lock:
            if sum(1 for e in self._timers.values() if e["owner"] == caller.key) >= MAX_TIMERS:
                raise Failed(f"'{caller.name}' already has {MAX_TIMERS} timers; cancel one first", "too_many")
            self._timers[entry["id"]] = entry
            self._start()
        self._wake.set()
        return entry["id"]

    @capability("timers", label="stop a timer")
    def cancel(self, caller: Caller, id: str) -> bool:
        """Stop one of your timers (a tick already running finishes)."""
        with self._lock:
            entry = self._timers.get(id) if isinstance(id, str) else None
            if entry is None or entry["owner"] != caller.key:      # someone else's looks like no one's
                raise Failed(f"no timer {id!r} of yours; timers.list() shows the ones you made", "not_found")
            del self._timers[id]
        self._wake.set()
        return True

    @capability("timers", label="list your timers")
    def list(self, caller: Caller) -> list[dict]:
        """Your timers: [{id, method, seconds, args, runs, last_started, last_error}], oldest first."""
        with self._lock:
            return [_described(e) for e in self._timers.values() if e["owner"] == caller.key]

    # --- for the kernel ---------------------------------------------------------------
    def _drop(self, box) -> None:
        """A box is going: its timers go with it (kernel/dispatch.py, withdraw)."""
        with self._lock:
            for tid in [t for t, e in self._timers.items() if e["owner"] == box.key]:
                del self._timers[tid]

    def _close(self) -> None:
        """Stop the scheduler — for the kernel, at shutdown."""
        with self._lock:
            self._closed = True
            self._timers.clear()
        self._wake.set()

    # --- the scheduler -------------------------------------------------------------------
    def _start(self) -> None:
        if self._thread is None and not self._closed:
            self._thread = threading.Thread(target=self._run, name="timers", daemon=True)
            self._thread.start()

    def _run(self) -> None:
        while True:
            with self._lock:
                if self._closed:
                    return
                now = time.monotonic()
                due = [e for e in self._timers.values() if e["due"] <= now]
                for e in due:
                    e["due"] = now + e["seconds"]
                wait = min((e["due"] for e in self._timers.values()), default=None)
            for e in due:
                self._fire(e)
            self._wake.wait(None if wait is None else max(0.0, wait - time.monotonic()))
            self._wake.clear()

    def _fire(self, entry: dict) -> None:
        with self._lock:
            if entry["running"]:
                logger.debug("timer %s (%s): the last tick is still running; this one is skipped",
                             entry["id"], entry["method"])
                return
            box = entry["call"][0]
            if box not in box.dispatcher.offering and not box.name.startswith("script:"):
                return                                   # its on_load has not finished: no tick before it has
            entry["running"] = True
            entry["runs"] += 1
            entry["last_started"] = time.time()
        threading.Thread(target=self._tick, args=(entry,), name=f"timer-{entry['id']}", daemon=True).start()

    def _tick(self, entry: dict) -> None:
        try:
            # Chain("plugin"): the box adds its own name, so inside the plugin the tick's chain is
            # "plugin → name": work nobody started (kernel/boxes.py, _serve).
            box, method = entry["call"]
            box.call(method, [], dict(entry["args"]), Chain("plugin"), timeout=call_limit(box))
            error = None
        except Exception as e:  # noqa: BLE001 — a failing tick is noted; the timer keeps going
            error = str(e)
            logger.warning("timer %s: %s failed: %s", entry["id"], entry["method"], e)
        with self._lock:
            entry["last_error"] = error
            entry["running"] = False


def _described(entry: dict) -> dict:
    return {k: entry[k] for k in ("id", "method", "seconds", "args", "runs", "last_started", "last_error")}
