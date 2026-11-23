"""timers — run one of your own methods every so often.

A plugin that must poll (a mailbox, a folder, a feed) asks the floor to call
one of its own capability methods every N seconds instead of keeping a thread
of its own: sdk.timers.every(60, "mail.poll"). The floor keeps one scheduler
thread; each tick runs on a thread of its own through the dispatcher, exactly
as a call the plugin made from a thread of its own would — inside the plugin
the chain is Chain("plugin", (name,)) — so what a tick does is judged call by
call when it runs, and a tick may ask the person only if someone is there to answer.

A tick still running when the next is due is skipped (ticks never overlap). A
tick that fails is noted in the timer's last_error and logged; the timer
keeps going. A plugin's timers are cancelled when it unloads, dies or reloads
(dispatch.withdraw), and the scheduler stops with the floor.
"""
from __future__ import annotations

import logging
import secrets
import threading
import time
from typing import Any

from floor import kinds
from floor.policy import Chain
from floor.syscalls import Caller
from secondbrain.plugin import capability
from secondbrain.sdk import Failed

logger = logging.getLogger("floor.timers")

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
        """Call one of your own methods ('mail.poll') every 'seconds' (1 to 86400), with
        'args' as keyword arguments, starting after the first period; returns the timer's
        id. A tick runs as if you called the method from a thread of your own, judged
        when it runs; a tick still running when the next is due is skipped."""
        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not MIN_SECONDS <= seconds <= MAX_SECONDS:
            raise Failed(f"seconds must be a number from {MIN_SECONDS:g} to {MAX_SECONDS:g}", "invalid_argument")
        box = caller.dispatcher.boxes.get(caller.name)
        own = tuple(box.methods) if box is not None else ()
        if not isinstance(method, str) or method not in own:
            raise Failed(f"timers run your own methods: {method!r} is not one of '{caller.name}'s"
                         f" ({', '.join(own) if own else 'it provides none'})", "invalid_argument")
        member = next((m for m in box.manifest.methods if m.full_name == method), None) if box.manifest else None
        if member is not None and member.kind:           # a tick could never run a member of a closed kind
            known = kinds.definitions_of(caller.dispatcher)
            why = kinds.closed_to(caller.name, member.kind, known)
            if why:
                raise Failed(f"'{method}' is a member of {kinds.closed_phrase(member.kind, known)}; {why}", "closed")
        if args is None:
            args = {}
        if not isinstance(args, dict):
            raise Failed("args must be a dict of keyword arguments, e.g. {'folder': 'inbox'}", "invalid_argument")
        entry = {"id": secrets.token_urlsafe(12), "owner": caller.key, "method": method,
                 "seconds": float(seconds), "args": args, "runs": 0, "last_started": None, "last_error": None,
                 "running": False, "due": time.monotonic() + seconds, "dispatcher": caller.dispatcher}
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

    # --- for the floor ---------------------------------------------------------------
    def _drop(self, box) -> None:
        """A box is going: its timers go with it (floor/dispatch.py, withdraw)."""
        with self._lock:
            for tid in [t for t, e in self._timers.items() if e["owner"] == box.key]:
                del self._timers[tid]

    def _close(self) -> None:
        """Stop the scheduler — for the floor, at shutdown."""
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
            entry["running"] = True
            entry["runs"] += 1
            entry["last_started"] = time.time()
        threading.Thread(target=self._tick, args=(entry,), name=f"timer-{entry['id']}", daemon=True).start()

    def _tick(self, entry: dict) -> None:
        try:
            # Chain("plugin"): the box adds its own name, so inside the plugin the tick's chain is
            # "plugin → name", exactly what a thread of its own sees (floor/boxes.py, _serve).
            entry["dispatcher"].dispatch(Chain("plugin"), entry["method"], [], dict(entry["args"]))
            error = None
        except Exception as e:  # noqa: BLE001 — a failing tick is noted; the timer keeps going
            error = str(e)
            logger.warning("timer %s: %s failed: %s", entry["id"], entry["method"], e)
        with self._lock:
            entry["last_error"] = error
            entry["running"] = False


def _described(entry: dict) -> dict:
    return {k: entry[k] for k in ("id", "method", "seconds", "args", "runs", "last_started", "last_error")}
