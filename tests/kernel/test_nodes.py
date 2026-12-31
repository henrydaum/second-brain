"""Reaching another node: sdk.node(...) and plugins.call, the two pieces of the kernel that the network plugin
stands on (docs/NETWORK.md). What travels between two computers is that plugin's, and is tested with it.

Tenets pinned: 1 (the reader sees what goes to another node: one grant, network.call), 3 (a call made by its name
goes down the one call path and is judged as if it were written out, and only a plugin that ships with the app may
make one), 5 (the same from both kinds of box) and 9 (a question carries the tags of the work that asks it).
"""
import sys

import pytest

from kernel import paths
from kernel.boxes import open_plugin
from kernel.dispatch import Dispatcher
from kernel.security import Chain
from test_context import WHERE, plugin

FAR = '''
from kernel import Plugin, capability

class Far(Plugin):
    name = "far"

    @capability("far")
    def go(self, sdk) -> dict:
        windows = sdk.node("Windows")                       # may be kept, unlike sdk itself
        with sdk.scope(turn=3):
            return {"call": windows.photos.crop("cat.jpg", width=4),
                    "through": sdk.node("Mac").node("Windows").fs.read("a.txt"),
                    "stream": list(windows.feed.follow("news"))}
'''

NETWORK = '''
from kernel import Plugin, capability

class Network(Plugin):
    name = "network"

    @capability("network")
    def call(self, sdk, node: str, method: str, args: list, kwargs: dict):
        """Say what was asked, and by whom."""
        return self.items(node, args) if method == "feed.follow" else [node, method, args, kwargs, sdk.caller, sdk.context]

    def items(self, node, args):
        yield node
        yield from args
'''

PASSES = '''
from kernel import Plugin, capability

class Passes(Plugin):
    name = "passes"

    @capability("passes")
    def on(self, sdk, method: str, args: list):
        """Make the call it is told to."""
        try:
            return sdk.plugins.call(method, args, by="the computer Windows")
        except sdk.Failed as e:
            return e.code

    @capability("passes")
    def wonder(self, sdk) -> str:
        """Ask the person something of its own."""
        with sdk.scope(job="j1"):
            return sdk.dialog.ask("Which album?")
'''


@pytest.fixture
def d(logfile):
    asked = []
    d = Dispatcher(lambda dialog: asked.append(dialog) or ("no" if dialog.kind == "approval" else "Holidays"))
    d.asked = asked
    yield d
    for box in list(d.boxes.values()):
        box.stop()


@pytest.mark.parametrize("where", WHERE)
def test_a_call_to_another_node_goes_to_the_network_plugin(d, where):
    far = plugin("far", FAR)
    assert far.grants == ("network.call",)
    open_plugin(plugin("network", NETWORK), d, where=where)
    said = open_plugin(far, d, where=where).call("far.go", chain=Chain("user"))
    assert said["call"] == ["Windows", "photos.crop", ["cat.jpg"], {"width": 4}, "far", {"turn": 3}]
    assert said["through"][:3] == ["Mac", "network.call", ["Windows", "fs.read", ["a.txt"], {}]]     # a node through another
    assert said["stream"] == ["Windows", "news"]


def test_a_call_made_by_its_name_is_judged_like_any_other(d, tmp_path):
    passes, user = open_plugin(plugin("passes", PASSES), d, where="inline"), Chain("user")
    assert passes.call("passes.on", ["paths.get", ["platform"]], chain=user) == sys.platform and not d.asked
    outside = tmp_path / "outside.txt"
    assert passes.call("passes.on", ["fs.write", [str(outside), "hi"]], chain=user) == "refused" and not outside.exists()
    assert (d.asked[0].question.who, d.asked[0].question.call) == ("bundled:passes", "fs.write")
    assert "(started by the computer Windows, through passes)" in d.asked[0].body
    assert passes.call("passes.on", ["fs.read", [str(paths.DATA_DIR / "settings.json")]], chain=user) == "protected"


def test_only_a_plugin_that_ships_with_the_app_calls_by_name(d):
    mine = open_plugin(plugin("passes", PASSES, tree="workspace"), d)                  # in a process, as its kind are
    assert mine.call("passes.on", ["paths.get", ["platform"]], chain=Chain("user")) == "undeclared"


def test_a_question_carries_the_tags_of_the_work_that_asks(d):
    passes = open_plugin(plugin("passes", PASSES), d, where="inline")
    assert passes.call("passes.wonder", chain=Chain("user").tagged({"conversation": "c1"})) == "Holidays"
    assert d.asked[0].detail["context"] == {"conversation": "c1", "job": "j1"}
