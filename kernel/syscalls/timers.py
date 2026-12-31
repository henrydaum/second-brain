"""timers — run one of your own methods every so often.

A plugin that must poll asks the kernel to call one of its methods every N
seconds instead of keeping a thread: sdk.timers.every(60, "_poll"). Any method
of its class will do, as for sdk.threading. A timer is a thread that waits out
the period and makes the tick, one more call into the box, started by nobody
(Chain("plugin", (name,))), so what it does is judged call by call. What comes
due while a tick runs is skipped, and so is a tick before the plugin's on_load
has finished; one that fails is noted in last_error and the timer keeps going.
A plugin's timers are cancelled when it unloads, dies or reloads.
"""
from __future__ import annotations

import logging
import threading
import time

from kernel.handles import call_limit
from kernel.plugin import capability
from kernel.sdk import Failed
from kernel.security import Caller, Chain
from kernel.syscalls.kept import Kept, own_method

logger = logging.getLogger("kernel.timers")

MIN_SECONDS = 1.0               # the shortest period
MAX_SECONDS = 86400.0           # the longest: a day
MAX_TIMERS = 32                 # timers one plugin may have at once
SHOWN = ("id", "method", "seconds", "args", "runs", "last_started", "last_error")      # what list() says of one


class Timers:
    name = "timers"              # every method is free: a tick is judged when it runs

    def __init__(self) -> None:
        self._timers = Kept()

    @capability("timers", label="run one of your methods every so often")
    def every(self, caller: Caller, seconds: float, method: str, args: dict | None = None) -> str:
        """Call one of your own methods ('_poll': self._poll(sdk, **args)) every 'seconds'
        (1 to 86400), starting after the first period; returns the timer's id. What a tick
        does is judged when it runs, as the plugin's own work; a tick still running when
        the next is due is skipped, and one that fails is noted in list()'s last_error."""
        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not MIN_SECONDS <= seconds <= MAX_SECONDS:
            raise Failed(f"seconds must be a number from {MIN_SECONDS:g} to {MAX_SECONDS:g}", "invalid_argument")
        box, own, args = own_method(caller, method, args, "timers")
        with self._timers.lock:
            if len(self._timers.of(caller.key)) >= MAX_TIMERS:
                raise Failed(f"'{caller.name}' already has {MAX_TIMERS} timers; cancel one first", "too_many")
            timer = self._timers.add(caller.key, method=method, seconds=float(seconds), args=args, runs=0, last_started=None,
                                     last_error=None, gone=threading.Event())
        threading.Thread(target=self._run, args=(timer, box, own), name=f"timer-{caller.name}-{method}", daemon=True).start()
        return timer["id"]

    @capability("timers", label="stop a timer")
    def cancel(self, caller: Caller, id: str) -> bool:
        """Stop one of your timers (a tick already running finishes)."""
        if (timer := self._timers.get(caller.key, id)) is None:
            raise Failed(f"no timer {id!r} of yours; timers.list() shows the ones you made", "not_found")
        self._end([timer])
        return True

    @capability("timers", label="list your timers")
    def list(self, caller: Caller) -> list[dict]:
        """Your timers: [{id, method, seconds, args, runs, last_started, last_error}], oldest first."""
        return [{k: timer[k] for k in SHOWN} for timer in self._timers.of(caller.key)]

    # --- for the kernel ---------------------------------------------------------------
    def _drop(self, box) -> None:
        """A box is going: its timers go with it (kernel/dispatch.py, withdraw)."""
        self._end(self._timers.of(box.key))

    def _close(self) -> None:
        self._end(self._timers.of())

    def _end(self, timers) -> None:
        for timer in timers:
            timer["gone"].set()
            self._timers.drop(timer)

    @staticmethod
    def _run(timer: dict, box, own: str) -> None:
        """A timer's thread, until the timer is gone."""
        due = time.monotonic() + timer["seconds"]
        while not timer["gone"].wait(max(0.0, due - time.monotonic())):
            if box in box.dispatcher.offering or box.name.startswith("script:"):       # no tick before its on_load has finished
                timer["runs"], timer["last_started"] = timer["runs"] + 1, time.time()
                try:
                    # Chain("plugin"): the box adds its own name, so inside the plugin the tick's chain is
                    # "plugin → name": work nobody started (kernel/boxes.py, _serve).
                    box.call(own, [], timer["args"], Chain("plugin"), timeout=call_limit(box))
                    timer["last_error"] = None
                except Exception as e:  # noqa: BLE001 — a failing tick is noted; the timer keeps going
                    timer["last_error"] = str(e)
                    logger.warning("%s: its timer's %s failed: %s", box.name, timer["method"], e)
            due += timer["seconds"]
            while due < time.monotonic():                    # it came due while the tick ran: skipped
                due += timer["seconds"]
