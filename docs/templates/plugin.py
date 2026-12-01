"""Template for a plugin. Copy this file to <tree>/plugins/<file>.py — or, if it
needs helper files, to <tree>/plugins/<folder>/plugin.py with the helpers beside
it (import them with 'from .helper import thing').

The class attributes below are read by the kernel without importing this file,
so keep them plain literals. The SDK is handed to every method as 'sdk'.
"""
from kernel import Plugin, capability


class Greeter(Plugin):
    name = "greeter"                       # identifies the plugin
    description = "One line saying what this plugin is for."
    requires = []                          # capabilities it cannot load without, e.g. ["db"]
    pip = []                               # e.g. ["rapidfuzz"] — installed before loading
    settings = {                           # read back as self.settings["greeting"]
        "greeting": {"type": "string", "default": "hello", "description": "What hello() says."},
    }

    def on_load(self, sdk):
        """Runs once every capability in 'requires' is available."""
        sdk.log.info("greeter is ready")

    def on_unload(self, sdk):
        """Runs before the plugin goes away. Release threads or sockets here."""

    @capability("greet")                   # provides greet.hello: sdk.greet.hello(name="Henry")
                                           # kind="tool" would also offer it to whoever lists tools (docs/SDK.md, "Kinds")
    def hello(self, sdk, name: str) -> str:
        """Say hello to someone."""
        greeting = self.settings.get("greeting", "hello")
        try:                               # optional: calls "clock" without requiring it
            return f"{greeting}, {name} — it is {sdk.clock.now()}"
        except sdk.Failed:
            return f"{greeting}, {name}"
