"""Unattended: wakes a conversation in lockdown.

A plugin's lockdown = True is read when the kernel loads it, so no setting can switch it; but every call
through a plugin that declares it runs in lockdown from there on (the chain notes it when the link is made).
This plugin is that link and nothing else: a turn it wakes, and everything that turn does, has whatever
would need the person's approval refused instead of asked. The subagents plugin wakes tasks through it
when its setting "lockdown" is on.
"""

from kernel import Plugin, capability


class Unattended(Plugin):
    name = "unattended"
    description = "Wakes a conversation in lockdown, for work nobody watches (tasks, when set so)."
    requires = ["agent"]
    lockdown = True

    @capability("unattended", label="answer what waits in a conversation, in lockdown")
    def wake(self, sdk, conversation: str) -> bool:
        """agent.wake, with this plugin in the chain: the turns it starts run in lockdown.

        Args:
            conversation: The conversation's id.

        Returns:
            What agent.wake returns: True if turns were started.
        """
        return sdk.agent.wake(conversation)
