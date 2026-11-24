"""threading — run your own methods at the same time as the call that started them.

The replacement for Python's threading.Thread in a plugin or script:

    id = sdk.threading.start("_poll", {"folder": "inbox"})      # self._poll(sdk, folder="inbox"), on a thread
    values = sdk.threading.join([id1, id2], timeout=None)       # their return values, or None if time ran out

The method is any method of the plugin's own class, private ones included (in a
script: any function that takes sdk first); arguments and results cross as
JSON, like every call. The thread is the floor's, and what runs on it is one
more call into the plugin's box, on the chain of the call that started it: the
same root, the same callers, the same tags (sdk.scope included) and the same
clocks, so a question it raises pauses its starter's timeout too. It has no
time limit of its own — a join is inside its caller's — and it ends when the
method returns or the plugin stops (floor/boxes.py: stop() does not wait for it).
At most MAX_THREADS run at once per plugin; a finished one waits to be joined.
"""
from __future__ import annotations

import dataclasses
import logging
import secrets
import threading
import time

from floor.syscalls import Caller
from secondbrain.box import OWN
from secondbrain.plugin import capability
from secondbrain.sdk import Failed

logger = logging.getLogger("floor.threading")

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
        entry = {"id": secrets.token_urlsafe(12), "owner": box.key, "done": threading.Event(), "value": None, "error": None}
        with self._lock:
            mine = [e for e in self._threads.values() if e["owner"] == box.key]
            done = [e for e in mine if e["done"].is_set()]
            if len(mine) - len(done) >= MAX_THREADS:
                raise Failed(f"'{caller.name}' already has {MAX_THREADS} threads running", "too_many", True)
            if len(done) >= MAX_KEPT:                    # results nobody came for: the oldest goes
                logger.debug("%s: a finished thread nobody joined is forgotten", caller.name)
                del self._threads[done[0]["id"]]
            self._threads[entry["id"]] = entry
        chain = dataclasses.replace(caller.chain, links=caller.chain.links[:-1])     # box.call adds the plugin back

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
        first one that failed raises its failure here."""
        with self._lock:
            entries = [self._threads.get(i) if isinstance(i, str) else None for i in ids] if isinstance(ids, list) else [None]
        if any(e is None or e["owner"] != caller.key for e in entries):
            raise Failed("join takes ids that start() gave you, each once", "not_found")
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float, type(None))):
            raise Failed("timeout is a number of seconds, or None to wait as long as it takes", "invalid_argument")
        end = None if timeout is None else time.monotonic() + timeout
        for e in entries:
            if not e["done"].wait(None if end is None else max(0.0, end - time.monotonic())):
                return None
        with self._lock:
            for e in entries:
                self._threads.pop(e["id"], None)
        for e in entries:
            if e["error"] is not None:
                raise e["error"]
        return [e["value"] for e in entries]

    def _drop(self, box) -> None:
        """A box is going: forget its threads (floor/dispatch.py, withdraw). Those still
        running end when their method returns or its next SDK call finds the box gone."""
        with self._lock:
            for tid in [t for t, e in self._threads.items() if e["owner"] == box.key]:
                del self._threads[tid]
