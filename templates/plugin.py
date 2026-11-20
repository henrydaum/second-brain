"""Template for a plugin. Copy this file into <tree>/plugins/<file>.py.

One file, one class. The class attributes below are read by the floor without
importing this file, so keep them plain literals.
"""
from secondbrain import Plugin, capability


class Greeter(Plugin):
    name = "greeter"                       # identifies the plugin
    description = "One line saying what this plugin is for."
    requires = []                          # capabilities it cannot load without, e.g. ["db"]
    pip = []                               # e.g. ["rapidfuzz"] — installed before loading
    settings = {                           # read back as self.settings["greeting"]
        "greeting": {"default": "hello", "description": "What hello() says."},
    }

    def on_load(self):
        """Runs once every capability in 'requires' is available."""

    def on_unload(self):
        """Runs before the plugin goes away. Release threads or sockets here;
        anything set up through the SDK is undone by the floor."""

    @capability("greet")                   # provides greet.hello: self.sdk.greet.hello(name="Henry")
    def hello(self, name: str) -> str:
        """Say hello to someone."""
        greeting = self.settings.get("greeting", "hello")
        try:                               # optional: calls "clock" without requiring it
            return f"{greeting}, {name} — it is {self.sdk.clock.now()}"
        except self.sdk.Failed:
            return f"{greeting}, {name}"
