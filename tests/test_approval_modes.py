"""Approval modes: the floor's own three, the ones plugins offer with
@approval_mode, and choosing between them."""
import textwrap

import pytest

from floor import paths, store
from floor.dispatch import Dispatcher
from floor.lifecycle import Lifecycle
from floor.policy import Chain
from secondbrain import Denied, Failed, manifest
from secondbrain.manifest import ManifestError

CAREFUL = '''
from secondbrain import Plugin, approval_mode

class Careful(Plugin):
    name = "careful"

    @approval_mode("careful")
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


# --- the decorator, read by the manifest ------------------------------------------------------

def test_the_manifest_reads_approval_modes(tmp_path):
    p = tmp_path / "careful.py"
    p.write_text(textwrap.dedent(CAREFUL))
    m = manifest.read(p)
    assert [(x.name, x.method, x.doc) for x in m.modes] == [
        ("careful", "careful", "Allow writes inside /tmp; ask the person about the rest.")]
    assert m.provides == () and m.methods == ()


@pytest.mark.parametrize("mark,signature,error", [
    ('@approval_mode("yolo")', "(self, sdk, question)", "one of the floor's own approval modes"),
    ('@approval_mode', "(self, sdk, question)", "takes only the mode's name"),
    ('@approval_mode("x", strict=True)', "(self, sdk, question)", "takes only the mode's name"),
    ('@approval_mode("x")', "(self, sdk)", "an approval mode must be written"),
    ('@approval_mode("x")', "(self, sdk, question, extra)", "an approval mode must be written"),
    ('@approval_mode("x")\n    @capability("c")', "(self, sdk, question)", "no other decorator"),
])
def test_approval_modes_are_checked(tmp_path, mark, signature, error):
    p = tmp_path / "bad.py"
    p.write_text(f"from secondbrain import Plugin, approval_mode, capability\nclass B(Plugin):\n    name = 'b'\n"
                 f"    {mark}\n    def m{signature}:\n        return None\n")
    with pytest.raises(ManifestError, match=error):
        manifest.read(p)


def test_the_decorator_refuses_the_floors_names():
    from secondbrain import approval_mode
    with pytest.raises(TypeError):
        approval_mode("ask")


# --- listing and choosing -------------------------------------------------------------------------

def test_modes_lists_the_floors_and_the_plugins(life):
    assert {p["name"]: p["modes"] for p in life.list()}["careful"] == ["careful"]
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


# --- the box runs a mode ----------------------------------------------------------------------

def test_the_box_runs_a_mode_and_checks_its_answer(life):
    box = life.get("careful").box
    assert box.call("mode:careful", [{"call": "fs.write", "args": {"path": "/tmp/x"}}]) is True
    assert box.call("mode:careful", [{"call": "net.http", "args": {}}]) is None
    with pytest.raises(Failed) as err:
        box.call("mode:careful", [{"call": "bad"}])
    assert err.value.code == "invalid" and "True, False or None" in str(err.value)
    with pytest.raises(Failed):
        box.call("mode:nonesuch", [{}])
