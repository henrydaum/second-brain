from secondbrain import Plugin, capability


class Mail(Plugin):
    name = "mail"
    description = "Watches a mailbox."

    def on_load(self, sdk):
        self.seen = 0
        sdk.timers.every(1, "mail.poll", {"folder": "inbox"})

    @capability("mail")
    def poll(self, sdk, folder: str = "inbox") -> int:
        """Look for new mail; the number seen so far."""
        self.seen += len(sdk.fs.list(folder)["entries"])
        return self.seen
