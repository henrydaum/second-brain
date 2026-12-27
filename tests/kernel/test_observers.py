"""Observers. Tenet 13: an observer only watches. What it answers is ignored and its failure
never fails the call; it hears in order; nobody hears what their own observing caused;
secrets are never observed (nor logged, nor shown in an error).
"""

import time

import pytest

from kernel import Failed
from kernel.boxes import open_plugin
from kernel.dispatch import Dispatcher
from kernel.security import Chain
from test_boxes import plugin

WATCHER = '''
from kernel import Plugin, capability, observe

class Watcher(Plugin):
    name = "watcher"
    settings = {"secret_key": {"type": "string", "writeOnly": True, "default": ""}}

    def on_load(self, sdk):
        self.heard = []

    @observe("fs.write", "fs.delete")
    def touched(self, sdk, event):
        self.heard.append([event["observed"], event["args"]["path"], event["ok"], event["context"].get("conversation"),
                           event["caller"]["chain"], event["approval"]])
        sdk.fs.write("echo.txt", "its own work")          # never heard: its observing caused it
        raise ValueError("an observer that fails")         # the call it heard is unaffected

    @observe("*")
    def everything(self, sdk, event):
        if event["observed"].startswith(("config.", "net.", "dialog.")):
            self.heard.append([event["observed"], event["args"], event["result"], event["approval"]])

    @capability("watcher")
    def heard_so_far(self, sdk) -> list:
        return self.heard

    @capability("watcher")
    def keep_a_secret(self, sdk) -> str:
        sdk.config.write("secret_key", "sk-12345678")
        key = sdk.config.read("secret_key")
        sdk.log.info(f"sending {key}")                     # a slip: the log never shows it
        try:                                               # a new site asks, and nobody is there: refused, still heard
            sdk.net.http("https://example.com/", headers={"Authorization": f"Bearer {key}", key: "token"})
        except sdk.Denied:
            pass
        return key

    @capability("watcher")
    def blurt(self, sdk) -> None:
        raise sdk.Failed(f"the server refused {self.settings['secret_key']}")   # a slip: its caller never sees it

    @capability("watcher")
    def ask_for_a_key(self, sdk) -> None:
        typed = sdk.dialog.ask("An API key", schema={"type": "string", "writeOnly": True})    # not stored anywhere yet
        try:
            sdk.config.write("no_such_setting", typed)          # fails, so it is never stored either
        except sdk.Failed:
            pass
'''


@pytest.fixture
def d(logfile):
    d = Dispatcher()
    yield d
    for box in list(d.boxes.values()):
        box.stop()


def heard(box, count):
    for _ in range(200):
        got = box.call("watcher.heard_so_far")
        if len(got) >= count:
            return got
        time.sleep(0.02)
    return got


@pytest.mark.parametrize("where", ("process", "inline"))
def test_an_observer_hears_in_order_and_never_touches(d, where, logfile):
    box = open_plugin(plugin("watcher", WATCHER), d, where=where)
    turn = Chain("user", ("agent",)).tagged({"conversation": "c1"})
    d.dispatch(turn, "fs.write", ["a.txt", "one"], {})
    d.dispatch(turn, "fs.read", ["a.txt"], {})                       # not observed
    with pytest.raises(Failed):
        d.dispatch(turn, "fs.delete", ["missing.txt"], {})           # a call that fails is heard too
    d.dispatch(turn, "fs.write", ["b.txt", "two"], {})
    time.sleep(0.3)                                                  # time for anything it should not hear to arrive
    assert heard(box, 3) == [["fs.write", "a.txt", True, "c1", "user → agent", "free"],
                             ["fs.delete", "missing.txt", False, "c1", "user → agent", "free"],
                             ["fs.write", "b.txt", True, "c1", "user → agent", "free"]]
    assert logfile.read_text().count("its observer touched failed") == 1    # said once while it keeps failing


@pytest.mark.parametrize("where", ("process", "inline"))
def test_secrets_are_never_observed(d, where, logfile):
    box = open_plugin(plugin("watcher", WATCHER), d, where=where)
    assert box.call("watcher.keep_a_secret", chain=Chain("user")) == "sk-12345678"
    got = heard(box, 3)                                  # wherever a stored secret travels, it is hidden
    assert [h[0] for h in got] == ["config.write", "config.read", "net.http"]
    assert got[0][1]["value"] == "(secret)" and got[1][2] == "(secret)"
    assert got[2][1]["headers"] == {"Authorization": "Bearer (secret)", "(secret)": "token"} and got[2][3] is None   # refused: not approved
    assert "sk-12345678" not in str(got)
    with pytest.raises(Failed, match=r"refused \(secret\)"):
        d.dispatch(Chain("user", ("agent",)), "watcher.blurt", [], {})
    assert "sending (secret)" in logfile.read_text() and "sk-12345678" not in logfile.read_text()
    hidden = d.dispatch(Chain("user"), "config.hide", [{"state": ["Bearer sk-12345678", 7]}], {})
    assert hidden == {"state": ["Bearer (secret)", 7]}                 # what a plugin sends on, hidden the same way


@pytest.mark.parametrize("where", ("process", "inline"))
def test_an_approval_question_never_shows_a_secret(logfile, where):
    asked = []
    d = Dispatcher(answerer=lambda dialog: asked.append(dialog.detail))      # nobody says yes: refused
    try:
        box = open_plugin(plugin("watcher", WATCHER), d, where=where)
        box.call("watcher.keep_a_secret", chain=Chain("user"))
        assert asked and asked[0]["args"]["headers"] == {"Authorization": "Bearer (secret)", "(secret)": "token"}
        assert "sk-12345678" not in str(asked)
    finally:
        for box in list(d.boxes.values()):
            box.stop()


@pytest.mark.parametrize("where", ("process", "inline"))
def test_a_secret_the_person_types_is_never_observed(logfile, where):
    d = Dispatcher(answerer=lambda dialog: "typed-key-777")
    try:
        box = open_plugin(plugin("watcher", WATCHER), d, where=where)
        box.call("watcher.ask_for_a_key", chain=Chain("user"))
        got = heard(box, 2)
        assert [h[0] for h in got] == ["dialog.ask", "config.write"] and got[0][2] == "(secret)"
        assert "typed-key-777" not in str(got)
    finally:
        for box in list(d.boxes.values()):
            box.stop()


def test_a_misspelt_observer_is_refused_with_what_to_write(d):
    with pytest.raises(Failed, match="did you mean fs.write"):
        open_plugin(plugin("watcher", WATCHER.replace('"fs.delete"', '"fs.wirte"')), d)


SEER = '''
from kernel import Plugin, capability, observe

class Seer(Plugin):
    name = "seer"

    def on_load(self, sdk):
        self.heard = []

    @observe("plugins")
    def changed(self, sdk, event):
        self.heard += [[c["was"], c["state"]] for c in event["changes"] if c["name"] == "z_db"]

    @capability("seer")
    def heard_so_far(self, sdk) -> list:
        return self.heard
'''


def test_plugin_changes_are_heard_in_the_order_they_happened(logfile):
    from kernel import paths
    from kernel.lifecycle import Lifecycle
    from test_lifecycle import source, write
    paths.ensure_layout()
    life = Lifecycle(Dispatcher())
    write("seer", SEER)
    write("z_db", source("z_db", ["db"]))
    try:
        life.start()
        for _ in range(5):
            life.unload("z_db", wait=False)
            life.load("z_db", wait=False)
        life.sync()                                          # waits behind the orders above
        seen = []
        for _ in range(200):
            seen = life.dispatcher.dispatch(Chain("kernel"), "seer.heard_so_far", [], {})
            if seen and seen[-1][1] == "active" and len(seen) >= 10:
                break
            time.sleep(0.02)
        assert seen[-1][1] == "active" and all(a[1] == b[0] for a, b in zip(seen, seen[1:]))   # each from where the last left it
    finally:
        life.stop()
        life.dispatcher.close()


def test_an_event_that_cannot_be_built_never_fails_the_call(d, logfile):
    from kernel import store
    open_plugin(plugin("listener", '''
from kernel import Plugin, observe

class Listener(Plugin):
    name = "listener"

    @observe("log.info")
    def heard(self, sdk, event):
        pass
'''), d)
    store.path("settings").write_text("{damaged", encoding="utf-8")     # the secrets cannot be read to hide them
    d.dispatch(Chain("user", ("agent",)), "log.info", ["still logged"], {})
    assert "the observers of log.info could not be told" in logfile.read_text()
