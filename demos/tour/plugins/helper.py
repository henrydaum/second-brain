"""A plain, trusted plugin: standard library only. Some of its methods are pure,
some reach the outside world through the SDK, and one calls into 'fancy'."""
from secondbrain import Plugin, capability


class Helper(Plugin):
    name = "helper"
    description = "Small jobs for the tour."
    settings = {"note": {"default": "", "description": "A note anyone may read."}}

    @capability("helper")
    def count(self, sdk, text: str) -> int:
        """How many words. Touches nothing."""
        return len(text.split())

    @capability("helper")
    def newest(self, sdk, versions: list) -> str:
        """The newest version in a list — worked out by calling fancy.newer."""
        best = versions[0]
        for v in versions[1:]:
            best = sdk.fancy.newer(best, v)
        return best

    @capability("helper")
    def save(self, sdk, path: str, text: str = "saved by helper") -> int:
        """Write a file; returns the bytes written."""
        return sdk.fs.write(path, text)["bytes"]

    @capability("helper")
    def run(self, sdk, argv: object, shell: object = None) -> str:
        """Run a command; returns what it printed."""
        return sdk.proc.run(argv, shell=shell)["stdout"]

    @capability("helper")
    def check(self, sdk, reason: str) -> bool:
        """Ask the person yes or no."""
        return sdk.dialog.approve(reason)

    @capability("helper")
    def switch(self, sdk, mode: str) -> str:
        """Choose the approval mode."""
        return sdk.approvals.set_mode(mode)

    @capability("helper")
    def in_force(self, sdk) -> list:
        return sdk.approvals.in_force()

    @capability("helper")
    def retitle(self, sdk, value: str) -> None:
        """Change ANOTHER plugin's setting (subagent.title)."""
        sdk.config.write("subagent.title", value)
