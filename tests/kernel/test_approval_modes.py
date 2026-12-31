"""Approval modes: the kernel's own three, the ones plugins offer as members of
the kernel's kind "approval_mode", and choosing between them.

Tenets pinned: 4 (the modes: tightening is free, loosening is the person's, the choice lasts and
falls back to ask without its plugin) and 8 (approval_mode is a kernel kind: the kernel alone calls it).
"""
import textwrap

import pytest

from kernel import kinds, paths, store
from kernel.dispatch import Dispatcher
from kernel.lifecycle import Lifecycle
from kernel.security import Chain, Question
from kernel import Denied, Failed, manifest
from kernel.manifest import ManifestError

CAREFUL = '''
from kernel import Plugin, capability

class Careful(Plugin):
    name = "careful"

    @capability("careful", kind="approval_mode")
    def careful(self, sdk, question: dict):
        """Allow writes inside /tmp; ask the person about the rest."""
        if question.get("call") == "fs.write" and str(question.get("args", {}).get("path", "")).startswith("/tmp/"):
            return True
        if question.get("call") == "bad":
            return "maybe"
        if question.get("call") == "proc.run":
            return {"answer": False, "why": "it deletes\\n  your files"}
        return None
'''

SWITCHER = '''
from kernel import Plugin, capability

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


# --- the mark, read by the manifest; the kernel's rules for it ----------------------------------

@pytest.mark.parametrize("method,signature,error", [
    ("yolo", "(self, sdk, question)", "kernel's own approval modes"),
    ("m", "(self, sdk)", "an approval_mode is written"),
])
def test_approval_modes_are_checked(tmp_path, method, signature, error):
    p = tmp_path / "bad.py"
    p.write_text(f"from kernel import Plugin, capability\nclass B(Plugin):\n    name = 'b'\n"
                 f"    @capability('b', kind='approval_mode')\n    def {method}{signature}:\n        return None\n")
    m = manifest.read(p)                                    # the reader knows nothing of the kernel's kinds
    with pytest.raises(ManifestError, match=error):
        kinds.check(m, kinds.definitions([m]))


# --- listing and choosing -------------------------------------------------------------------------

def test_modes_lists_the_kernels_and_the_plugins(life):
    assert {p["name"]: p["members"] for p in life.list()}["careful"] == {"careful.careful": "approval_mode"}
    assert [(m["name"], m["provider"], m["current"]) for m in switch(life, "modes")] == [
        ("lockdown", "kernel", False), ("ask", "kernel", True), ("yolo", "kernel", False), ("careful", "careful", False)]
    assert switch(life, "current") == "ask"


def test_tightening_is_free_and_loosening_is_the_persons(life):
    assert switch(life, "to", "lockdown") == "lockdown"
    assert switch(life, "to", "lockdown", chain=Chain("kernel")) == "lockdown"     # even with nobody there
    assert life.person.asked == []
    with pytest.raises(Denied) as err:                                            # out of lockdown: the person decides
        switch(life, "to", "ask")
    assert err.value.code == "refused" and life.person.asked[-1].person
    life.person.answers = ["once"]
    assert switch(life, "to", "ask") == "ask"
    assert switch(life, "to", "ask") == "ask" and len(life.person.asked) == 2       # no change: free


@pytest.mark.parametrize("mode", ["yolo", "careful"])
def test_yolo_and_plugin_modes_need_the_persons_permission(life, mode):
    with pytest.raises(Denied) as err:                                # the person says no
        switch(life, "to", mode)
    assert err.value.code == "refused" and switch(life, "current") == "ask"
    (q,) = life.person.asked
    assert q.person and q.who == "workspace:switcher"
    with pytest.raises(Denied) as err:                                # nobody there: refused, never waiting
        switch(life, "to", mode, chain=Chain("kernel"))
    assert err.value.code == "unattended"
    life.person.answers = ["once"]
    assert switch(life, "to", mode) == mode and switch(life, "current") == mode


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
    assert store.read("settings")["kernel.approval_mode"] == "lockdown"
    fresh = Dispatcher()                                              # a new kernel reads the same settings
    assert fresh.policy.chosen() == "lockdown"


def test_one_plugin_per_mode_name(life):
    write("careful_too", CAREFUL.replace('name = "careful"', 'name = "careful_too"'))
    life.sync()
    entry = {p["name"]: p for p in life.list()}["careful_too"]
    assert entry["state"] == "failed" and "already offered" in entry["error"]


# --- the kernel runs a mode: an ordinary method of the box, called by the kernel alone -------------

def test_the_kernel_runs_a_mode_and_checks_its_answer(life, caplog):
    box = life.get("careful").box
    assert box.call("careful.careful", [{"call": "fs.write", "args": {"path": "/tmp/x"}}]) is True
    assert box.call("careful.careful", [{"call": "net.http", "args": {}}]) is None
    judge = life.dispatcher._judge
    question = lambda call: Question("workspace:switcher", call, "t", "", {}, Chain("user", ("switcher",)), ())
    assert judge("careful", question("fs.write")) == (None, "")   # the real question carries the args; none here
    assert judge("nonesuch", question("fs.write")) == (None, "")
    assert judge("careful", question("proc.run")) == (False, "it deletes your files")    # with its reason, on one line
    with caplog.at_level("WARNING", logger="kernel.dispatch"):
        assert judge("careful", question("bad")) == (None, "")  # "maybe" is not an answer: the person is asked
    assert "maybe" in caplog.text
    with pytest.raises(Failed) as err:                        # a plugin cannot call a mode: the kernel alone does
        switch(life, "judge", chain=Chain("user", ("switcher",)))
    assert err.value.code == "closed"
