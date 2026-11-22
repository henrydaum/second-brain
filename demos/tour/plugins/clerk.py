"""A second plain, trusted plugin that uses the same capability methods as
helper and agent — writing a file, running a command, changing another
plugin's setting, deleting a note. It shows that your "always" answers are
about the method, not the plugin: they hold for clerk as much as for the
plugin you first answered."""
from secondbrain import Plugin, capability


class Clerk(Plugin):
    name = "clerk"
    description = "Does the same small jobs as helper and agent, to show that standing answers hold for every plugin."

    @capability("clerk")
    def save(self, sdk, path: str, text: str = "saved by clerk") -> int:
        """Write a file; returns the bytes written."""
        return sdk.fs.write(path, text)["bytes"]

    @capability("clerk")
    def run(self, sdk, argv: object) -> str:
        """Run a command; returns what it printed."""
        return sdk.proc.run(argv)["stdout"]

    @capability("clerk")
    def retitle(self, sdk, value: str) -> None:
        """Change ANOTHER plugin's setting (subagent.title)."""
        sdk.config.write("subagent.title", value)

    @capability("clerk")
    def tidy(self, sdk, path: str) -> str:
        """Delete a note through the notes plugin."""
        return sdk.notes.delete(path)
