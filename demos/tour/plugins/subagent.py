"""Declares a lockdown for everything it starts: what is free still runs,
whatever needs approval is refused without asking — whatever mode the person chose."""
from secondbrain import Plugin, capability


class Subagent(Plugin):
    name = "subagent"
    description = "Runs work that must never ask the person or act beyond what is free."
    min_approval_mode = "lockdown"
    settings = {"title": {"default": "untitled", "description": "A title another plugin may try to change."}}

    @capability("subagent")
    def count(self, sdk, text: str) -> int:
        return sdk.helper.count(text)

    @capability("subagent")
    def newest(self, sdk, versions: list) -> str:
        return sdk.helper.newest(versions)

    @capability("subagent")
    def save(self, sdk, path: str) -> int:
        return sdk.helper.save(path)

    @capability("subagent")
    def check(self, sdk, reason: str) -> bool:
        return sdk.dialog.approve(reason)

    @capability("subagent")
    def switch(self, sdk, mode: str) -> str:
        return sdk.approvals.set_mode(mode)

    @capability("subagent")
    def retitle(self, sdk, value: str) -> None:
        sdk.helper.retitle(value)
