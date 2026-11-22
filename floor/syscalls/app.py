"""app — the application itself."""
from __future__ import annotations

from floor import rules
from floor.syscalls import Caller
from secondbrain.sdk import Failed


class App:
    name = "app"
    rules = {"shutdown": rules.asks("Shut down Second Brain", person=True),
             "restart": rules.asks("Restart Second Brain", person=True)}

    def shutdown(self, caller: Caller) -> str:
        """Unload every plugin and end Second Brain. Always asks."""
        return self._stop(caller, False)

    def restart(self, caller: Caller) -> str:
        """Unload every plugin and start Second Brain again. Always asks."""
        return self._stop(caller, True)

    @staticmethod
    def _stop(caller: Caller, restart: bool) -> str:
        handler = caller.dispatcher.on_stop
        if handler is None:
            raise Failed("nothing here knows how to stop the app yet", "unavailable")
        handler(restart)
        return "Restarting." if restart else "Shutting down."
