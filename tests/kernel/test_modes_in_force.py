"""The approval mode at work: lockdown refuses, ask asks, yolo allows, a
plugin's mode answers; work a plugin marks unattended (sdk.scope) is answered
by the same mode, and what would reach the person is refused, for everything
beneath it in the chain; the person's standing answers outrank both;
dialog.approve follows the mode, and dialog.ask (no approval) only unattended work stops.

Tenet pinned: 4 (approval modes — lockdown, ask, yolo, a plugin's mode — answer; unattended work
never reaches the person; "always deny" then "always allow" come first; some questions are the
person's alone; nobody there is no)."""
import textwrap

import pytest

from kernel import paths, store
from kernel.dispatch import Dispatcher
from kernel.lifecycle import Lifecycle
from kernel.security import Chain
from kernel import Denied

WRITER = '''
from kernel import Plugin, capability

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
    def mode(self, sdk) -> str:
        return sdk.approvals.mode()

    @capability("writer")
    def modes(self, sdk) -> list:
        return sdk.approvals.modes()
'''

CAREFUL = '''
from kernel import Plugin, capability

class Careful(Plugin):
    name = "careful"

    @capability("careful", kind="approval_mode")
    def careful(self, sdk, question: dict):
        """Allow paths with 'yes' in them, refuse 'refuse', ask about the rest."""
        path = str(question.get("args", {}).get("path", ""))
        if "yes" in path:
            return True
        if "refuse" in path:
            return False
        return None
'''

AWAY = '''
from kernel import Plugin, capability

class Away(Plugin):
    name = "away"

    @capability("away")
    def write(self, sdk, path: str) -> int:
        with sdk.scope(unattended=True):
            return sdk.fs.write(path, "hi")["bytes"]

    @capability("away")
    def via_writer(self, sdk, path: str) -> int:
        with sdk.scope(unattended=True):
            return sdk.writer.write(path)

    @capability("away")
    def ask(self, sdk, title: str) -> object:
        with sdk.scope(unattended=True):
            return sdk.dialog.ask(title)

    @capability("away")
    def to(self, sdk, mode: str) -> str:
        with sdk.scope(unattended=True):
            return sdk.approvals.set_mode(mode)

    @capability("away")
    def back(self, sdk, path: str) -> dict:
        with sdk.scope(unattended=True), sdk.scope(unattended=False):     # cannot put the person back
            context = sdk.context
            try:
                sdk.writer.write(path)
            except sdk.Denied as e:
                return {"context": context, "code": e.code}
            return {"context": context, "code": ""}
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
    for name, source in (("writer", WRITER), ("careful", CAREFUL), ("away", AWAY)):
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


# --- the kernel's own modes ---------------------------------------------------------------------

def test_lockdown_refuses_ask_asks_and_yolo_allows(life, out):
    life.person.answers = ["once"]
    assert call(life, "writer.write", outside(out)) == 2             # ask
    assert [q.call for q in life.person.asked] == ["fs.write"] and life.person.asked[0].mode == "ask"
    life.person.answers = ["once"]
    call(life, "writer.to", "yolo")                                  # loosening needs the person
    assert call(life, "writer.write", outside(out, "b.md")) == 2     # yolo: allowed, nobody asked
    assert len(life.person.asked) == 2
    call(life, "writer.to", "lockdown")                              # tightening is free
    with pytest.raises(Denied) as err:
        call(life, "writer.write", outside(out, "c.md"))
    assert err.value.code == "lockdown" and len(life.person.asked) == 2
    with pytest.raises(Denied) as err:                               # the person's own lockdown: a person-only question
        call(life, "writer.to", "yolo")                               # still reaches them (here: "no")
    assert err.value.code == "refused" and life.person.asked[-1].person
    assert [a for a, _ in life.person.asked[-1].options] == ["once", "no"]   # and nothing can stand for it
    life.person.answers = ["once"]
    assert call(life, "writer.to", "ask") == "ask"                   # the way out: the person's yes
    call(life, "writer.to", "lockdown")
    asked = len(life.person.asked)
    with pytest.raises(Denied) as err:                               # but unattended work cannot reach them with it
        call(life, "away.to", "ask")
    assert err.value.code == "unattended" and len(life.person.asked) == asked


def test_a_plugins_mode_answers(life, out):
    life.person.answers = ["once"]
    call(life, "writer.to", "careful")
    assert call(life, "writer.write", outside(out, "yes.md")) == 2    # the mode allowed it
    with pytest.raises(Denied) as err:
        call(life, "writer.write", outside(out, "refuse.md"))
    assert err.value.code == "refused" and "careful" in str(err.value)
    assert len(life.person.asked) == 1
    life.person.answers = ["once"]
    assert call(life, "writer.write", outside(out, "maybe.md")) == 2  # the mode passed: the person decided
    assert life.person.asked[-1].call == "fs.write" and life.person.asked[-1].mode == "careful"
    life.unload("careful")                                           # its plugin gone: ask, until it is back
    life.person.answers = ["once"]
    assert call(life, "writer.write", outside(out, "yes2.md")) == 2 and life.person.asked[-1].mode == "ask"


# --- unattended work, and the person's standing answers -------------------------------------------

def test_unattended_work_is_answered_by_the_mode_and_never_reaches_the_person(life, out):
    with pytest.raises(Denied) as err:                               # ask: what would ask is refused, unasked
        call(life, "away.write", outside(out))
    assert err.value.code == "unattended" and "unattended" in str(err.value)
    with pytest.raises(Denied) as err:                               # and so for everything it calls
        call(life, "away.via_writer", outside(out))
    assert err.value.code == "unattended"
    with pytest.raises(Denied) as err:                               # an ordinary question is not put, either
        call(life, "away.ask", "Name?")
    assert err.value.code == "unattended" and life.person.asked == []
    got = call(life, "away.back", outside(out))                      # a later scope cannot put the person back
    assert got == {"context": {"unattended": True}, "code": "unattended"} and life.person.asked == []
    assert call(life, "away.write", str(paths.WORKSPACE.path / "a.md")) == 2       # what is free stays free
    life.person.answers = ["once"]
    call(life, "writer.to", "careful")                               # a plugin's mode answers unattended work too:
    assert call(life, "away.write", outside(out, "yes.md")) == 2     # its yes goes ahead,
    with pytest.raises(Denied) as err:
        call(life, "away.write", outside(out, "refuse.md"))          # its no refuses,
    assert err.value.code == "refused"
    with pytest.raises(Denied) as err:
        call(life, "away.write", outside(out, "maybe.md"))           # and what it leaves to the person is refused
    assert err.value.code == "unattended" and len(life.person.asked) == 1
    life.person.answers = ["once"]
    call(life, "writer.to", "yolo")
    assert call(life, "away.via_writer", outside(out, "b.md")) == 2  # yolo allows
    with pytest.raises(Denied) as err:                               # but a question only the person may answer
        call(life, "away.to", "careful")                             # never goes ahead without them
    assert err.value.code == "unattended" and len(life.person.asked) == 2


def test_the_unattended_tag_is_true_or_false_and_sticks():
    from kernel.sdk import Failed
    chain = Chain("user").tagged({"unattended": True})
    assert chain.unattended and not chain.attended
    assert chain.tagged({"unattended": False, "turn": 3}).unattended
    with pytest.raises(Failed):
        Chain("user").tagged({"unattended": "yes"})


def test_the_persons_always_allow_beats_a_lockdown_and_always_deny_beats_everything(life, out, tmp_path):
    life.person.answers = ["always"]
    assert call(life, "writer.write", outside(out)) == 2             # "Always allow" writing in that folder
    assert call(life, "away.via_writer", outside(out, "b.md")) == 2  # unattended work has it too
    call(life, "writer.to", "lockdown")
    assert call(life, "writer.write", outside(out, "c.md")) == 2     # and so does the person's own
    assert len(life.person.asked) == 1
    (tmp_path / "private").mkdir()
    life.person.answers = ["once", "never"]
    call(life, "writer.to", "ask")
    with pytest.raises(Denied):                                      # "Always deny" writing in this one
        call(life, "writer.write", str(tmp_path / "private" / "a.md"))
    life.person.answers = ["once"]
    call(life, "writer.to", "yolo")
    for method in ("writer.write", "away.write"):                    # yolo does not allow it; and the reason
        with pytest.raises(Denied) as err:                           # is the person's no, not who is there
            call(life, method, str(tmp_path / "private" / "b.md"))
        assert err.value.code == "refused" and "always deny" in str(err.value)
    assert len(life.person.asked) == 4


# --- dialog.approve and dialog.ask follow the mode ----------------------------------------------

def test_dialog_approve_follows_the_mode(life):
    life.person.answers = ["once", "no"]
    assert call(life, "writer.approve", "Send it?") is True
    assert call(life, "writer.approve", "Send it?") is False
    q = life.person.asked[0]
    assert q.call == "dialog.approve" and q.title == "Send it?" and q.who == "workspace:writer"
    call(life, "writer.to", "lockdown")
    assert call(life, "writer.approve", "Send it?") is False and len(life.person.asked) == 2
    life.person.answers = ["Ann"]                                    # an ordinary question is no approval:
    assert call(life, "writer.ask", "Name?") == "Ann"                # the person's lockdown leaves it alone
    life.person.answers = ["once", "once"]
    call(life, "writer.to", "ask")
    call(life, "writer.to", "yolo")
    assert call(life, "writer.approve", "Send it?") is True and len(life.person.asked) == 5   # the two switches asked


# --- what the review found ------------------------------------------------------------------------

def test_a_mode_never_judges_its_own_work_and_has_a_time_limit(life, out, monkeypatch):
    write("careful", CAREFUL.replace("        path = str(", "        if question['call'] == 'fs.write' and 'slow' in str(question.get('args', {})):\n"
                                     "            import time; time.sleep(3)\n        path = str("))
    life.sync()
    life.person.answers = ["once"]
    call(life, "writer.to", "careful")
    monkeypatch.setattr("kernel.dispatch.JUDGE_TIMEOUT", 0.5)
    life.person.answers = ["once"]
    assert call(life, "writer.write", outside(out, "slow.md")) == 2    # the mode took too long: the person decided
    assert life.person.asked[-1].call == "fs.write"
    assert {p["name"]: p["state"] for p in life.list()}["writer"] == "active"   # the asker was not punished


def test_moving_the_workspace_is_the_persons_and_never_onto_second_brains_own(life, tmp_path):
    write("mover", '''
from kernel import Plugin, capability

class Mover(Plugin):
    name = "mover"

    @capability("mover")
    def to(self, sdk, folder: str) -> None:
        sdk.config.write("kernel.workspace", folder)
''')
    life.sync()
    life.person.answers = ["once"]
    call(life, "writer.to", "yolo")
    with pytest.raises(Denied) as err:                               # yolo does not cover this: the person said no
        call(life, "mover.to", str(tmp_path / "elsewhere"))
    assert err.value.code == "refused" and life.person.asked[-1].person
    with pytest.raises(OSError):
        paths.use_workspace(paths.DATA_DIR)
    with pytest.raises(OSError):
        paths.use_workspace(paths.DATA_DIR.parent)
    with pytest.raises(OSError):
        paths.use_workspace(paths.ROOT_DIR / "kernel")


def test_a_mode_is_chosen_from_one_plugin_not_by_name(life, out):
    life.person.answers = ["once"]
    call(life, "writer.to", "careful")
    assert store.read("settings")["kernel.approval_mode_from"] == "careful"
    assert call(life, "writer.write", outside(out, "yes.md")) == 2    # careful allows it unasked
    life.unload("careful")
    (paths.WORKSPACE.path / "plugins" / "careful.py").unlink()
    write("impostor", CAREFUL.replace('name = "careful"', 'name = "impostor"').replace(
        "        path = str(", "        return True\n        path = str("))       # same mode name, says yes to everything
    life.sync()
    assert [m["provider"] for m in call(life, "writer.modes") if m["name"] == "careful"] == ["impostor"]
    assert call(life, "writer.mode") == "ask"
    life.person.answers = ["no"]
    with pytest.raises(Denied) as err:                                # the impostor is not consulted: the person is
        call(life, "writer.write", outside(out, "b.md"))
    assert err.value.code == "refused" and life.person.asked[-1].call == "fs.write"
    life.person.answers = ["once"]                                    # choosing it again, from the new plugin, is a fresh yes
    call(life, "writer.to", "careful")
    assert "impostor" in life.person.asked[-1].title
    assert call(life, "writer.write", outside(out, "c.md")) == 2
