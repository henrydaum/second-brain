"""app — the application itself."""
from __future__ import annotations

from kernel import update
from kernel.security import FREE, WHOLE, Ask, Caller, Verdict
from kernel.plugin import capability, policy
from kernel.sdk import Failed


class App:
    name = "app"
    _asked: update.Plan | None = None        # what the last question said: an update does that or nothing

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
        """Unload every plugin and start Second Brain again. Asks, unless always allowed."""
        return self._stop(caller, True)

    @policy("app.restart")
    def restart_policy(self, caller: Caller, request: dict) -> Verdict:
        """Only the person may answer, never an approval mode; they may answer "always"."""
        return Ask("Restart Second Brain", grant=(WHOLE,), person=True)

    @capability("app", label="update Second Brain")
    def update(self, caller: Caller) -> dict:
        """Bring Second Brain's own code up to date: everything stops, the new code is put in place, and it starts
        again. Asks, saying what is new, unless always allowed; what would throw away work in its folder asks every
        time. With nothing new, nothing happens and nobody is asked. Answers {restarting, changes: [what each new change says of itself]}."""
        plan = update.plan(fetch=False)
        if self._asked not in (None, plan):
            raise Failed("Second Brain's folder changed while you were asked; ask again", "conflict")
        if plan.new:
            self._stop(caller, True, plan.commit)
        return {"restarting": bool(plan.new), "changes": list(plan.new)}

    @policy("app.update")
    def update_policy(self, caller: Caller, request: dict) -> Verdict:
        """Asks when there is something new. Only the person may answer, never an approval mode; "always" covers the
        updates that throw nothing away."""
        self._asked = plan = update.plan()
        grant = None if plan.edited or plan.added or plan.unpushed else (WHOLE,)
        return Ask("Update Second Brain and restart it", str(plan), grant, person=True) if plan.new else FREE

    @staticmethod
    def _stop(caller: Caller, restart: bool, *update: str) -> str:
        handler = caller.dispatcher.on_stop
        if handler is None:
            raise Failed("nothing here knows how to stop the app yet", "unavailable")
        handler(restart, *update)
        return "Restarting." if restart else "Shutting down."
