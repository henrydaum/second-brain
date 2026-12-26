"""threading — run your own methods at the same time as the call that started them.

    id = sdk.threading.start("_poll", {"folder": "inbox"})      # self._poll(sdk, folder="inbox"), on a thread
    values = sdk.threading.join([id1, id2], timeout=None)       # their return values, or None if time ran out
    sdk.threading.cancel(id)                                    # what it waits in ends with Failed 'cancelled'
    if sdk.threading.cancelled(): ...                           # asked by a loop of your own that stops politely

The method is any method of the plugin's own class (in a script: any function
taking sdk first). The thread is the kernel's, and what runs on it is one more
call into the box, on the chain of the call that started it: same root, callers,
tags and clocks. (One started from on_load or on_install at startup, the
kernel's own work, is the plugin's own work, as a timer's tick is: it may ask
the person. One a judge, a dialog member or on_unload starts stays the kernel's.)
It has no time limit of its own and ends when the method
returns or the plugin stops. At most MAX_THREADS run at once per plugin.
"""
from __future__ import annotations

import dataclasses
import logging
import secrets
import threading
import time

from kernel.handles import ThreadCancel
from kernel.syscalls import Caller
from kernel.sandbox import OWN
from kernel.plugin import capability
from kernel.sdk import Failed

logger = logging.getLogger("kernel.threading")

MAX_THREADS = 32                # threads one plugin may have running at once
MAX_KEPT = 256                  # finished threads nobody has joined yet, kept per plugin: then the oldest is forgotten


class Threading:
    name = "threading"           # every method is free: what a thread does is judged call by call

    def __init__(self) -> None:
        self._threads: dict[str, dict] = {}
        self._lock = threading.Lock()

    @capability("threading", label="run one of your methods on a thread")
    def start(self, caller: Caller, method: str, args: dict | None = None) -> str:
        """Run one of your own methods ('_poll': self._poll(sdk, **args)) on a thread, under
        the call you are in: its chain, tags and clocks. Returns the thread's id, for join.
        A thread nobody joins has its failure logged and its result forgotten."""
        box = caller.dispatcher.boxes.get(caller.name)
        if box is None or not isinstance(method, str) or not method.isidentifier() or method.startswith("__"):
            raise Failed(f"threads run your own methods by name, like '_poll'; not {method!r}", "invalid_argument")
        if not isinstance(args, (dict, type(None))):
            raise Failed("args must be a dict of keyword arguments, e.g. {'folder': 'inbox'}", "invalid_argument")
        entry = {"id": secrets.token_urlsafe(12), "owner": box.key, "done": threading.Event(), "value": None, "error": None,
                 "cancel": ThreadCancel()}
        with self._lock:
            mine = [e for e in self._threads.values() if e["owner"] == box.key]
            done = [e for e in mine if e["done"].is_set()]
            if len(mine) - len(done) >= MAX_THREADS:
                raise Failed(f"'{caller.name}' already has {MAX_THREADS} threads running", "too_many", True)
            if len(done) >= MAX_KEPT:                    # results nobody came for: the oldest goes
                logger.debug("%s: a finished thread nobody joined is forgotten", caller.name)
                del self._threads[done[0]["id"]]
            self._threads[entry["id"]] = entry
        root = "plugin" if box.loading else caller.chain.root   # on_load's: its own
        chain = dataclasses.replace(caller.chain, root=root, links=caller.chain.links[:-1]).timed(entry["cancel"])   # box.call adds the plugin back

        def run() -> None:
            try:
                entry["value"] = box.call(OWN + method, [], args or {}, chain, waited=False)
            except Exception as e:  # noqa: BLE001 — the thread's failure is join's to raise
                entry["error"] = e                       # (logged too: nobody may join it; quietly if the plugin has stopped)
                logger.log(logging.DEBUG if box.dead else logging.WARNING, "%s: its thread %s failed: %s", caller.name, method, e)
            finally:
                entry["done"].set()
        threading.Thread(target=run, name=f"{caller.name}-{method}", daemon=True).start()
        return entry["id"]

    @capability("threading", label="wait for your threads")
    def join(self, caller: Caller, ids: list, timeout: float | None = None) -> list | None:
        """Wait for these threads of yours: their return values, in order, once all have
        finished (then they are forgotten), or None if 'timeout' seconds pass first. The
        first one that failed raises its failure here; Failed 'cancelled' if your own work is cancelled meanwhile."""
        with self._lock:
            entries = [self._threads.get(i) if isinstance(i, str) else None for i in ids] if isinstance(ids, list) else [None]
        if any(e is None or e["owner"] != caller.key for e in entries):
            raise Failed("join takes ids that start() gave you, each once", "not_found")
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float, type(None))):
            raise Failed("timeout is a number of seconds, or None to wait as long as it takes", "invalid_argument")
        end = None if timeout is None else time.monotonic() + timeout
        for e in entries:
            while not e["done"].wait(0.1 if end is None else max(0.0, min(0.1, end - time.monotonic()))):
                caller.chain.check()
                if end is not None and time.monotonic() >= end:
                    return None
        with self._lock:
            for e in entries:
                self._threads.pop(e["id"], None)
        for e in entries:
            if e["error"] is not None:
                raise e["error"]
        return [e["value"] for e in entries]

    @capability("threading", label="cancel one of your threads")
    def cancel(self, caller: Caller, id: str) -> bool:
        """Cancel a thread of yours: the command, question, join or stream read it waits in, now or
        later, ends with Failed 'cancelled'. True if it was still running. Its code runs on until then
        (or until it asks cancelled()), and join still gives its result."""
        with self._lock:
            e = self._threads.get(id) if isinstance(id, str) else None
        if e is None or e["owner"] != caller.key:
            raise Failed("cancel takes an id that start() gave you", "not_found")
        e["cancel"].event.set()
        caller.dispatcher.handles.wake()
        return not e["done"].is_set()

    @capability("threading", label="ask whether your work was cancelled")
    def cancelled(self, caller: Caller) -> bool:
        """Whether the work you are in was cancelled (threading.cancel, or the stream it runs in was closed)."""
        return caller.chain.cancelled

    def _drop(self, box) -> None:
        """A box is going: forget its threads (kernel/dispatch.py, withdraw). Those still
        running end when their method returns or its next SDK call finds the box gone."""
        with self._lock:
            for tid in [t for t, e in self._threads.items() if e["owner"] == box.key]:
                del self._threads[tid]
