"""app — the application itself."""
from __future__ import annotations

from floor.policy import Ask, Verdict
from floor.syscalls import Caller
from secondbrain.plugin import capability, policy
from secondbrain.sdk import Failed


class App:
    name = "app"

    @capability("app", label="shut down Second Brain")
    def shutdown(self, caller: Caller) -> str:
        """Unload every plugin and end Second Brain. Always asks."""
        return self._stop(caller, False)

    @policy("app.shutdown")
    def shutdown_policy(self, caller: Caller, request: dict) -> Verdict:
        """Always asks, and only the person may answer — never an approval mode."""
        return Ask("Shut down Second Brain", person=True)

    @capability("app", label="restart Second Brain")
    def restart(self, caller: Caller) -> str:
        """Unload every plugin and start Second Brain again. Always asks."""
        return self._stop(caller, True)

    @policy("app.restart")
    def restart_policy(self, caller: Caller, request: dict) -> Verdict:
        """Always asks, and only the person may answer — never an approval mode."""
        return Ask("Restart Second Brain", person=True)

    @staticmethod
    def _stop(caller: Caller, restart: bool) -> str:
        handler = caller.dispatcher.on_stop
        if handler is None:
            raise Failed("nothing here knows how to stop the app yet", "unavailable")
        handler(restart)
        return "Restarting." if restart else "Shutting down."
