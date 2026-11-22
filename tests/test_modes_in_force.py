"""The approval mode at work: lockdown refuses, ask asks, yolo allows, a
plugin's mode answers; a plugin's own min_approval_mode and the silenced list only
tighten, along the whole chain; dialog.approve follows the mode."""
import textwrap

import pytest

from floor import paths, store
from floor.dispatch import Dispatcher
from floor.lifecycle import Lifecycle
from floor.policy import Chain
from secondbrain import Denied, manifest
from secondbrain.manifest import ManifestError

WRITER = '''
from secondbrain import Plugin, capability

class Writer(Plugin):
    name = "writer"

    @capability("writer")
    def write(self, sdk, path: str) -> int:
        return sdk.fs.write(path, "hi")["bytes"]

    @capability("writer")
    def approve(self, sdk, reason: str) -> bool:
        return sdk.dialog.approve(reason)

    @capability("writer")
    def ask(self, sdk, title: str) -> object:
        return sdk.dialog.ask(title)

    @capability("writer")
    def to(self, sdk, mode: str) -> str:
        return sdk.approvals.set_mode(mode)

    @capability("writer")
    def in_force(self, sdk) -> dict:
        return sdk.approvals.in_force()

    @capability("writer")
    def modes(self, sdk) -> list:
        return sdk.approvals.modes()
'''

CAREFUL = '''
from secondbrain import Plugin, approval_mode

class Careful(Plugin):
    name = "careful"

    @approval_mode("careful")
    def careful(self, sdk, question: dict):
        """Allow paths with 'yes' in them, refuse 'refuse', ask about the rest."""
        path = str(question.get("args", {}).get("path", ""))
        if "yes" in path:
            return True
        if "refuse" in path:
            return False
        return None
'''

LOCKED = '''
from secondbrain import Plugin, capability

class Locked(Plugin):
    name = "locked"
    min_approval_mode = "lockdown"

    @capability("locked")
    def write(self, sdk, path: str) -> int:
        return sdk.fs.write(path, "hi")["bytes"]

    @capability("locked")
    def via_writer(self, sdk, path: str) -> int:
        return sdk.writer.write(path)

    @capability("locked")
    def in_force(self, sdk) -> dict:
        return sdk.approvals.in_force()

    @capability("locked")
    def to(self, sdk, mode: str) -> str:
        return sdk.approvals.set_mode(mode)
'''

STRICT = '''
from secondbrain import Plugin, capability

class Strict(Plugin):
    name = "strict"
    min_approval_mode = "ask"

    @capability("strict")
    def write(self, sdk, path: str) -> int:
        return sdk.fs.write(path, "hi")["bytes"]
'''


class Person:
    def __init__(self):
        self.answers, self.asked, self.silent = [], [], False

    def __call__(self, dialog):
        self.asked.append(dialog.question)
        return self.answers.pop(0) if self.answers else (None if self.silent else "no")


def write(name, source):
    (paths.WORKSPACE.path / "plugins" / f"{name}.py").write_text(textwrap.dedent(source))


@pytest.fixture
def life(logfile):
    paths.ensure_layout()
    for name, source in (("writer", WRITER), ("careful", CAREFUL), ("locked", LOCKED), ("strict", STRICT)):
        write(name, source)
    person = Person()
    life = Lifecycle(Dispatcher(answerer=person))
    life.person = person
    life.start()
    yield life
    life.stop()
    life.dispatcher.close()


def call(life, method, *args, chain=None):
    return life.dispatcher.dispatch(chain or Chain("user"), method, list(args), {})


def outside(tmp_path, name="a.md"):
    return str(tmp_path / "outside" / name)


@pytest.fixture
def out(tmp_path):
    (tmp_path / "outside").mkdir()
    return tmp_path


# --- the floor's own modes ---------------------------------------------------------------------

def test_lockdown_refuses_without_asking(life, out):
    call(life, "writer.to", "lockdown")
    with pytest.raises(Denied) as err:
        call(life, "writer.write", outside(out))
    assert err.value.code == "lockdown" and "your setting" in str(err.value) and life.person.asked == []
    with pytest.raises(Denied) as err:                               # the person's own lockdown: a person-only question
        call(life, "writer.to", "yolo")                               # still reaches them (here: "no")
    assert err.value.code == "refused" and [q.person for q in life.person.asked] == [True]
    life.person.answers = ["once"]
    assert call(life, "writer.to", "ask") == "ask"                   # the way out: the person's yes
    call(life, "writer.to", "lockdown")
    with pytest.raises(Denied) as err:                               # but a chain's lockdown lets nothing through
        call(life, "locked.to", "ask")
    assert err.value.code == "lockdown" and len(life.person.asked) == 2


def test_ask_asks_and_yolo_allows(life, out):
    life.person.answers = ["once"]
    assert call(life, "writer.write", outside(out)) == 2
    assert [q.call for q in life.person.asked] == ["fs.write"] and life.person.asked[0].mode == "ask"
    life.person.answers = ["once"]
    call(life, "writer.to", "yolo")                                  # the switch itself needs the person
    assert call(life, "writer.write", outside(out, "b.md")) == 2     # allowed, nobody asked
    assert len(life.person.asked) == 2
    with pytest.raises(Denied):                                      # only the person may choose a plugin's mode: still asked
        call(life, "writer.to", "careful")
    assert life.person.asked[-1].call == "approvals.set_mode" and life.person.asked[-1].person


def test_a_plugins_mode_answers(life, out):
    life.person.answers = ["once"]
    call(life, "writer.to", "careful")
    assert call(life, "writer.write", outside(out, "yes.md")) == 2    # the mode allowed it
    with pytest.raises(Denied) as err:
        call(life, "writer.write", outside(out, "refuse.md"))
    assert err.value.code == "refused" and "approval mode 'careful'" in str(err.value)
    assert len(life.person.asked) == 1
    life.person.answers = ["once"]
    assert call(life, "writer.write", outside(out, "maybe.md")) == 2  # the mode passed: the person decided
    assert life.person.asked[-1].call == "fs.write" and life.person.asked[-1].mode == "careful"
    life.unload("careful")                                           # its plugin gone: ask, until it is back
    life.person.answers = ["once"]
    assert call(life, "writer.write", outside(out, "yes2.md")) == 2 and life.person.asked[-1].mode == "ask"


# --- a plugin's own minimum, along the chain ------------------------------------------------------

def test_a_plugins_min_approval_mode_only_tightens(life, out):
    life.person.answers = ["once"]
    call(life, "writer.to", "yolo")
    with pytest.raises(Denied) as err:                               # locked runs under lockdown whatever the setting
        call(life, "locked.write", outside(out))
    assert err.value.code == "lockdown" and "'locked' runs under lockdown" in str(err.value)
    with pytest.raises(Denied) as err:                               # and so does everything it calls
        call(life, "locked.via_writer", outside(out))
    assert err.value.code == "lockdown"
    assert call(life, "locked.in_force") == {"mode": "lockdown", "why": "'locked' runs under lockdown at most"}
    assert call(life, "writer.in_force") == {"mode": "yolo", "why": "your setting"}
    life.person.answers = ["once"]
    assert call(life, "strict.write", outside(out)) == 2            # strict: asks even under yolo
    assert life.person.asked[-1].call == "fs.write" and life.person.asked[-1].mode == "ask"
    assert {p["name"]: p["min_approval_mode"] for p in life.list()} == {"careful": "", "locked": "lockdown",
                                                                      "strict": "ask", "writer": ""}


@pytest.mark.parametrize("body,error", [
    ("    min_approval_mode = 'yolo'\n", "min_approval_mode"),
    ("    min_approval_mode = 'LOCKDOWN'\n", "min_approval_mode"),
])
def test_bad_minimums_are_refused(tmp_path, body, error):
    p = tmp_path / "bad.py"
    p.write_text("from secondbrain import Plugin\nclass B(Plugin):\n    name = 'b'\n" + body)
    with pytest.raises(ManifestError, match=error):
        manifest.read(p)


def test_a_minimum_and_an_offered_mode_live_side_by_side(tmp_path):
    p = tmp_path / "both.py"
    p.write_text("from secondbrain import Plugin, approval_mode\nclass B(Plugin):\n    name = 'b'\n"
                 "    min_approval_mode = 'ask'\n    @approval_mode('m')\n    def m(self, sdk, q):\n        return None\n")
    m = manifest.read(p)
    assert m.min_approval_mode == "ask" and [x.name for x in m.modes] == ["m"]


# --- silencing ----------------------------------------------------------------------------------

def test_silencing_a_plugin(life, out):
    life.person.answers = ["silence"]
    with pytest.raises(Denied) as err:
        call(life, "writer.write", outside(out))
    assert err.value.code == "refused" and "silenced 'writer'" in str(err.value)
    assert life.person.asked[0].silence == "writer"
    assert store.read("settings")["floor.silenced_plugins"] == ["writer"]
    with pytest.raises(Denied) as err:                               # from now on: refused, nobody asked
        call(life, "writer.write", outside(out, "b.md"))
    assert err.value.code == "lockdown" and "you silenced 'writer'" in str(err.value)
    assert call(life, "writer.approve", "May I?") is False and len(life.person.asked) == 1
    assert {p["name"]: p["silenced"] for p in life.list()}["writer"] is True
    store.update("settings", lambda s: s.__setitem__("floor.silenced_plugins", []))   # the person relents
    life.person.answers = ["once"]
    assert call(life, "writer.write", outside(out, "c.md")) == 2


def test_the_silenced_list_is_the_persons_alone(life):
    write("setter", '''
from secondbrain import Plugin, capability

class Setter(Plugin):
    name = "setter"

    @capability("setter")
    def go(self, sdk) -> None:
        sdk.config.write("floor.silenced_plugins", [])
''')
    life.sync()
    with pytest.raises(Denied) as err:
        call(life, "setter.go")
    assert err.value.code == "never"


# --- dialog.approve and dialog.ask follow the mode ----------------------------------------------

def test_dialog_approve_follows_the_mode(life):
    life.person.answers = ["once", "no"]
    assert call(life, "writer.approve", "Send it?") is True
    assert call(life, "writer.approve", "Send it?") is False
    q = life.person.asked[0]
    assert q.call == "dialog.approve" and q.title == "Send it?" and q.who == "workspace:writer"
    call(life, "writer.to", "lockdown")
    assert call(life, "writer.approve", "Send it?") is False and len(life.person.asked) == 2
    with pytest.raises(Denied) as err:
        call(life, "writer.ask", "Name?")
    assert err.value.code == "lockdown"
    life.person.answers = ["once", "once"]
    call(life, "writer.to", "ask")
    call(life, "writer.to", "yolo")
    assert call(life, "writer.approve", "Send it?") is True and len(life.person.asked) == 4   # the two switches asked


# --- what the review found ------------------------------------------------------------------------

def test_a_silenced_plugin_neither_answers_dialogs_nor_judges(life, out):
    write("screen", '''
from secondbrain import Plugin, dialog

class Screen(Plugin):
    name = "screen"

    @dialog
    def show(self, sdk, d):
        return "once" if d["kind"] == "approval" else None
''')
    life.sync()
    life.person.silent = True
    assert call(life, "writer.write", outside(out)) == 2            # screen allowed it; the person said nothing
    assert len(life.person.asked) == 1
    store.update("settings", lambda s: s.__setitem__("floor.silenced_plugins", ["screen", "careful"]))
    life.person.silent, life.person.answers = False, ["no"]
    with pytest.raises(Denied):                                      # now only the person answers
        call(life, "writer.write", outside(out, "b.md"))
    assert len(life.person.asked) == 2
    assert [m["name"] for m in call(life, "writer.modes") if m["provider"] != "floor"] == []   # careful not on offer


def test_a_mode_never_judges_its_own_work_and_has_a_time_limit(life, out, monkeypatch):
    write("careful", CAREFUL.replace("        path = str(", "        if question['call'] == 'fs.write' and 'slow' in str(question.get('args', {})):\n"
                                     "            import time; time.sleep(3)\n        path = str("))
    life.sync()
    life.person.answers = ["once"]
    call(life, "writer.to", "careful")
    monkeypatch.setattr("floor.dispatch.JUDGE_TIMEOUT", 0.5)
    life.person.answers = ["once"]
    assert call(life, "writer.write", outside(out, "slow.md")) == 2    # the mode took too long: the person decided
    assert life.person.asked[-1].call == "fs.write"
    assert {p["name"]: p["state"] for p in life.list()}["writer"] == "active"   # the asker was not punished


def test_moving_the_workspace_is_the_persons_and_never_onto_second_brains_own(life, tmp_path):
    write("mover", '''
from secondbrain import Plugin, capability

class Mover(Plugin):
    name = "mover"

    @capability("mover")
    def to(self, sdk, folder: str) -> None:
        sdk.config.write("floor.workspace", folder)
''')
    life.sync()
    life.person.answers = ["once"]
    call(life, "writer.to", "yolo")
    with pytest.raises(Denied) as err:                               # yolo does not cover this: the person said no
        call(life, "mover.to", str(tmp_path / "elsewhere"))
    assert err.value.code == "refused" and life.person.asked[-1].title.startswith("Move the workspace")
    with pytest.raises(OSError):
        paths.use_workspace(paths.DATA_DIR)
    with pytest.raises(OSError):
        paths.use_workspace(paths.DATA_DIR.parent)
    with pytest.raises(OSError):
        paths.use_workspace(paths.ROOT_DIR / "floor")


def test_yolo_still_asks_before_stopping_the_app(life):
    write("stopper", '''
from secondbrain import Plugin, capability

class Stopper(Plugin):
    name = "stopper"

    @capability("stopper")
    def go(self, sdk) -> str:
        return sdk.app.shutdown()
''')
    life.sync()
    life.person.answers = ["once"]
    call(life, "writer.to", "yolo")
    with pytest.raises(Denied) as err:
        call(life, "stopper.go")
    assert err.value.code == "refused" and life.person.asked[-1].title == "Shut down Second Brain"
