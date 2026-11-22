"""Asks that its own work also run under the mode "auto", whatever the person
chose: a plugin's mode as a minimum. It can only tighten."""
from secondbrain import Plugin, capability


class Careful(Plugin):
    name = "careful"
    description = "Saves files, under 'auto' as well as the person's mode."
    min_approval_mode = "auto"

    @capability("careful")
    def save(self, sdk, path: str) -> int:
        return sdk.fs.write(path, "saved by careful")["bytes"]
