"""The running kernel: the dispatcher, the plugin lifecycle and the watcher,
started and stopped together.

    kernel = Kernel(answerer=ask_the_user)
    kernel.start()            # load every plugin found; start watching the folders
    restart = kernel.wait()   # until sdk.app.shutdown() / restart(), or kernel.request_stop()
    kernel.stop()             # stop watching; unload every plugin, dependents first
"""
from __future__ import annotations

import logging
import threading

from kernel import paths
from kernel.dispatch import Dispatcher
from kernel.lifecycle import Lifecycle
from kernel.dialogs import Answerer
from kernel.watcher import INTERVAL, Watcher

logger = logging.getLogger("kernel.run")


class Kernel:
    def __init__(self, answerer: Answerer | None = None, watch_interval: float = INTERVAL) -> None:
        self.dispatcher = Dispatcher(answerer=answerer)
        self.lifecycle = Lifecycle(self.dispatcher)
        self.registry = self.lifecycle.registry
        self.watcher = Watcher(lambda changing: self.lifecycle.sync(wait=False, hold=changing), interval=watch_interval)
        self.dispatcher.on_stop = self.request_stop
        self._stop = threading.Event()
        self.restart = False
        self.update = ""                    # the commit to change to before the restart (kernel/update.py)
        self.running = False

    def start(self) -> None:
        paths.ensure_layout()
        self.running = True                 # set first, so stop() works while a slow load is still starting
        self.lifecycle.start()
        if self.running:                    # unless stop() was called meanwhile
            self.watcher.start()
        logger.info("started; %d plugin(s) active", sum(p["running"] for p in self.lifecycle.list()))

    def request_stop(self, restart: bool = False, update: str = "") -> None:
        """Ask the app to shut down (what sdk.app.shutdown, restart and update do). The
        one who called start() carries it out, after wait() returns."""
        self.restart, self.update = bool(restart), update
        self._stop.set()

    @property
    def stop_requested(self) -> bool:
        return self._stop.is_set()

    def wait(self, timeout: float | None = None) -> bool:
        """Block until a stop is requested; answers whether a restart was asked for."""
        self._stop.wait(timeout)
        return self.restart

    def stop(self) -> None:
        if not self.running:
            return
        self.running = False
        self.watcher.stop()
        self.dispatcher.dialogs.close()            # whoever is waiting on a question gets no answer, now
        self.lifecycle.stop()
        self.dispatcher.close()
        logger.info("stopped")
