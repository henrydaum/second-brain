"""Approval modes: the floor's own three, the ones plugins offer as members of
the floor's kind "approval_mode", and choosing between them."""
import textwrap

import pytest

from floor import kinds, paths, store
from floor.dispatch import Dispatcher
from floor.lifecycle import Lifecycle
from floor.policy import Chain, Question
from secondbrain import Denied, Failed, manifest
from secondbrain.manifest import ManifestError

CAREFUL = '''
from secondbrain import Plugin, capability

class Careful(Plugin):
    name = "careful"

    @capability("careful", kind="approval_mode")
    def careful(self, sdk, question: dict):
        """Allow writes inside /tmp; ask the person about the rest."""
        if question.get("call") == "fs.write" and str(question.get("args", {}).get("path", "")).startswith("/tmp/"):
            return True
        if question.get("call") == "bad":
            return "maybe"
        return None
'''

SWITCHER = '''
from secondbrain import Plugin, capability

class Switcher(Plugin):
    name = "switcher"

    @capability("switch")
    def to(self, sdk, name: str) -> str:
        return sdk.approvals.set_mode(name)

    @capability("switch")
    def current(self, sdk) -> str:
        return sdk.approvals.mode()

    @capability("switch")
    def modes(self, sdk) -> list:
        return sdk.approvals.modes()

    @capability("switch")
    def judge(self, sdk) -> object:
        return sdk.careful.careful({"call": "fs.write", "args": {"path": "/tmp/x"}})
'''


class Person:
    def __init__(self):
        self.answers, self.asked = [], []

    def __call__(self, dialog):
        self.asked.append(dialog.question)
        return self.answers.pop(0) if self.answers else "no"


def write(name, source):
    path = paths.WORKSPACE.path / "plugins" / f"{name}.py"
    path.write_text(textwrap.dedent(source))
    return path


@pytest.fixture
def life(logfile):
    paths.ensure_layout()
    write("careful", CAREFUL)
    write("switcher", SWITCHER)
    person = Person()
    life = Lifecycle(Dispatcher(answerer=person))
    life.person = person
    life.start()
    yield life
    life.stop()
    life.dispatcher.close()


def switch(life, method, *args, chain=None):
    return life.dispatcher.dispatch(chain or Chain("user"), f"switch.{method}", list(args), {})


# --- the mark, read by the manifest; the floor's rules for it ----------------------------------

def test_the_manifest_reads_approval_modes(tmp_path):
    p = tmp_path / "careful.py"
    p.write_text(textwrap.dedent(CAREFUL))
    m = manifest.read(p)
    assert [(x.full_name, x.kind, x.doc) for x in m.methods] == [
        ("careful.careful", "approval_mode", "Allow writes inside /tmp; ask the person about the rest.")]
    assert m.provides == ("careful",)                       # a mode is an ordinary method, with a kind


@pytest.mark.parametrize("method,signature,error", [
    ("yolo", "(self, sdk, question)", "one of the floor's own approval modes"),
    ("m", "(self, sdk)", "b.m is an approval_mode, and an approval_mode is written 'def m\\(self, sdk, question\\):'"),
    ("m", "(self, sdk, question, extra)", "an approval_mode is written"),
    ("m", "(self, sdk, q)", "an approval_mode is written"),
    ("m", "(self, sdk, question=None)", "an approval_mode is written"),
])
def test_approval_modes_are_checked(tmp_path, method, signature, error):
    p = tmp_path / "bad.py"
    p.write_text(f"from secondbrain import Plugin, capability\nclass B(Plugin):\n    name = 'b'\n"
                 f"    @capability('b', kind='approval_mode')\n    def {method}{signature}:\n        return None\n")
    m = manifest.read(p)                                    # the reader knows nothing of the floor's kinds
    with pytest.raises(ManifestError, match=error):
        kinds.check(m, kinds.definitions([m]))


def test_a_mode_carries_no_other_decorator(tmp_path):
    p = tmp_path / "bad.py"
    p.write_text("from secondbrain import Plugin, capability, policy\nclass B(Plugin):\n    name = 'b'\n"
                 "    @capability('b', kind='approval_mode')\n    @policy('b.m')\n    def m(self, sdk, question):\n        return None\n")
    with pytest.raises(ManifestError, match="no other decorator"):
        manifest.read(p)


# --- listing and choosing -------------------------------------------------------------------------

def test_modes_lists_the_floors_and_the_plugins(life):
    assert {p["name"]: p["members"] for p in life.list()}["careful"] == {"careful.careful": "approval_mode"}
    assert switch(life, "modes") == [
        {"name": "lockdown", "provider": "floor", "description": "Refuse every request that needs approval, without asking.", "current": False},
        {"name": "ask", "provider": "floor", "description": "Ask the person about every request that needs approval. The default.", "current": True},
        {"name": "yolo", "provider": "floor", "description": "Allow every request that needs approval, without asking.", "current": False},
        {"name": "careful", "provider": "careful", "description": "Allow writes inside /tmp; ask the person about the rest.", "current": False},
    ]
    assert switch(life, "current") == "ask"


def test_tightening_is_free_and_loosening_is_the_persons(life):
    assert switch(life, "to", "lockdown") == "lockdown"
    assert switch(life, "to", "lockdown", chain=Chain("floor")) == "lockdown"     # even with nobody there
    assert life.person.asked == []
    with pytest.raises(Denied) as err:                                            # out of lockdown: the person decides
        switch(life, "to", "ask")
    assert err.value.code == "refused" and life.person.asked[-1].title == "Switch the approval mode from lockdown to ask"
    life.person.answers = ["once"]
    assert switch(life, "to", "ask") == "ask"
    assert switch(life, "to", "ask") == "ask" and len(life.person.asked) == 2       # no change: free


@pytest.mark.parametrize("mode,title", [("yolo", "Switch the approval mode to yolo"),
                                        ("careful", "Let 'careful' answer approval questions")])
def test_yolo_and_plugin_modes_need_the_persons_permission(life, mode, title):
    with pytest.raises(Denied) as err:                                # the person says no
        switch(life, "to", mode)
    assert err.value.code == "refused" and switch(life, "current") == "ask"
    (q,) = life.person.asked
    assert q.person and q.title == title and q.who == "workspace:switcher"
    with pytest.raises(Denied) as err:                                # nobody there: refused, never waiting
        switch(life, "to", mode, chain=Chain("floor"))
    assert err.value.code == "unattended"
    life.person.answers = ["once"]
    assert switch(life, "to", mode) == mode and switch(life, "current") == mode


def test_unknown_modes_are_not_found(life):
    with pytest.raises(Failed) as err:
        switch(life, "to", "nonesuch")
    assert err.value.code == "not_found" and life.person.asked == []


def test_a_plugin_mode_falls_back_to_ask_when_its_plugin_stops(life):
    life.person.answers = ["once"]
    switch(life, "to", "careful")
    life.unload("careful")
    assert switch(life, "current") == "ask"
    assert [m["name"] for m in switch(life, "modes")] == ["lockdown", "ask", "yolo"]
    life.load("careful")                                              # the choice was kept: it comes back
    assert switch(life, "current") == "careful"


def test_the_mode_outlasts_a_restart(life):
    switch(life, "to", "lockdown")
    assert store.read("settings")["floor.approval_mode"] == "lockdown"
    fresh = Dispatcher()                                              # a new floor reads the same settings
    assert fresh.policy.mode == "lockdown"


def test_plugins_cannot_write_the_mode_as_a_setting(life, tmp_path):
    write("setter", '''
from secondbrain import Plugin, capability

class Setter(Plugin):
    name = "setter"

    @capability("setter")
    def go(self, sdk) -> None:
        sdk.config.write("floor.approval_mode", "yolo")
''')
    life.sync()
    with pytest.raises(Denied) as err:
        life.dispatcher.dispatch(Chain("user"), "setter.go", [], {})
    assert err.value.code == "never" and switch(life, "current") == "ask" and life.person.asked == []


def test_one_plugin_per_mode_name(life):
    write("careful_too", CAREFUL.replace('name = "careful"', 'name = "careful_too"'))
    life.sync()
    entry = {p["name"]: p for p in life.list()}["careful_too"]
    assert entry["state"] == "failed" and "approval mode 'careful' is already offered by 'careful'" in entry["error"]


# --- the floor runs a mode: an ordinary method of the box, called by the floor alone -------------

def test_the_floor_runs_a_mode_and_checks_its_answer(life, caplog):
    box = life.get("careful").box
    assert box.call("careful.careful", [{"call": "fs.write", "args": {"path": "/tmp/x"}}]) is True
    assert box.call("careful.careful", [{"call": "net.http", "args": {}}]) is None
    judge = life.dispatcher._judge
    question = lambda call: Question("workspace:switcher", call, "t", "", {}, Chain("user", ("switcher",)), ())
    assert judge("careful", question("fs.write")) is None   # the real question carries the args; none here
    assert judge("nonesuch", question("fs.write")) is None
    with caplog.at_level("WARNING", logger="floor.dispatch"):
        assert judge("careful", question("bad")) is None      # "maybe" is not an answer: the person is asked
    assert "approval mode 'careful' answered 'maybe'; asking the person" in caplog.text
    with pytest.raises(Failed) as err:                        # a plugin cannot call a mode: the floor alone does
        switch(life, "judge", chain=Chain("user", ("switcher",)))
    assert err.value.code == "closed" and "only the floor calls it" in str(err.value)
