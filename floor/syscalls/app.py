"""app — the application itself."""
from __future__ import annotations

from floor.policy import Rating
from floor.syscalls import Caller
from secondbrain.sdk import Failed


class App:
    name = "app"
    rating = Rating.SAFE                    # asks, always (policy step)

    def stop(self, caller: Caller, restart: bool = False) -> str:
        """End Second Brain, or restart it. What /quit and /restart do."""
        handler = caller.dispatcher.on_stop
        if handler is None:
            raise Failed("nothing here knows how to stop the app yet", "unavailable")
        handler(bool(restart))
        return "Restarting." if restart else "Stopping."
