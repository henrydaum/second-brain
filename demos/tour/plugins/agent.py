"""A plain plugin that uses notes on the person's behalf — the caller a policy judges."""
from secondbrain import Plugin, capability


class Agent(Plugin):
    name = "agent"

    @capability("agent")
    def tidy(self, sdk, path: str) -> str:
        return sdk.notes.delete(path)
