"""For the SDK tour: a small plugin to unload, load, reload, describe and validate."""
from secondbrain import Plugin, capability


class TourSample(Plugin):
    name = "tour_sample"
    description = "Says hello and counts how often it was asked, for the SDK tour."

    def on_load(self, sdk):
        self.asked = 0                   # starts again from zero every time the plugin is loaded

    @capability("tour_sample")
    def hello(self, sdk, name: str = "world") -> str:
        """Say hello, and how many times this has been asked since the plugin was loaded."""
        self.asked += 1
        return f"hello {name} (#{self.asked})"
