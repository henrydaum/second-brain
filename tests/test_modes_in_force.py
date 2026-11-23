"""The approval mode at work: lockdown refuses, ask asks, yolo allows, a
plugin's mode answers; every mode in force is asked and the strictest answer
wins, so a plugin's own min_approval_mode only tightens, along the whole chain;
the four answers (once / always, allow / deny); dialog.approve follows the mode."""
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
from secondbrain import Plugin, capability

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
    assert err.value.code == "lockdown" and "'locked' asks for it" in str(err.value)
    with pytest.raises(Denied) as err:                               # and so does everything it calls
        call(life, "locked.via_writer", outside(out))
    assert err.value.code == "lockdown"
    assert call(life, "locked.in_force") == [{"mode": "yolo", "why": "your setting"},
                                             {"mode": "lockdown", "why": "'locked' asks for it"}]
    assert call(life, "writer.in_force") == [{"mode": "yolo", "why": "your setting"}]
    life.person.answers = ["once"]
    assert call(life, "strict.write", outside(out)) == 2            # strict: asks even under yolo
    assert life.person.asked[-1].call == "fs.write" and life.person.asked[-1].mode == "yolo+ask"
    assert {p["name"]: p["min_approval_mode"] for p in life.list()} == {"careful": "", "locked": "lockdown",
                                                                      "strict": "ask", "writer": ""}


@pytest.mark.parametrize("body,error", [
    ("    min_approval_mode = 'yolo'\n", "min_approval_mode"),
    ("    min_approval_mode = 'LOCKDOWN'\n", "min_approval_mode"),
    ("    min_approval_mode = 3\n", "min_approval_mode"),
])
def test_bad_minimums_are_refused(tmp_path, body, error):
    p = tmp_path / "bad.py"
    p.write_text("from secondbrain import Plugin\nclass B(Plugin):\n    name = 'b'\n" + body)
    with pytest.raises(ManifestError, match=error):
        manifest.read(p)


def test_a_minimum_and_an_offered_mode_live_side_by_side(tmp_path):
    p = tmp_path / "both.py"
    p.write_text("from secondbrain import Plugin, capability\nclass B(Plugin):\n    name = 'b'\n"
                 "    min_approval_mode = 'ask'\n    @capability('b', kind='approval_mode')\n    def m(self, sdk, question):\n        return None\n")
    m = manifest.read(p)
    assert m.min_approval_mode == "ask" and [x.name for x in m.methods if x.kind == "approval_mode"] == ["m"]


# --- a plugin's mode as a minimum: the strictest answer wins -------------------------------------

GUARDED = '''
from secondbrain import Plugin, capability

class Guarded(Plugin):
    name = "guarded"
    min_approval_mode = "careful"

    @capability("guarded")
    def write(self, sdk, path: str) -> int:
        return sdk.fs.write(path, "hi")["bytes"]
'''

PICKY = '''
from secondbrain import Plugin, capability

class Picky(Plugin):
    name = "picky"

    @capability("picky", kind="approval_mode")
    def picky(self, sdk, question: dict):
        """Allow only paths with 'picky' in them; refuse 'nope'; ask about the rest."""
        path = str(question.get("args", {}).get("path", ""))
        return True if "picky" in path else False if "nope" in path else None
'''


def test_any_mode_can_be_a_minimum_and_the_strictest_answer_wins(life, out):
    write("guarded", GUARDED)
    write("picky", PICKY)
    life.sync()
    # the person chose ask: careful's yes cannot loosen it, its no still refuses
    life.person.answers = ["once"]
    assert call(life, "guarded.write", outside(out, "yes.md")) == 2 and life.person.asked[-1].mode == "ask+careful"
    with pytest.raises(Denied) as err:
        call(life, "guarded.write", outside(out, "refuse.md"))
    assert "approval mode 'careful'" in str(err.value) and len(life.person.asked) == 1
    # the person chose yolo: careful alone decides
    life.person.answers = ["once"]
    call(life, "writer.to", "yolo")
    assert call(life, "guarded.write", outside(out, "yes2.md")) == 2 and len(life.person.asked) == 2
    life.person.answers = ["once"]
    assert call(life, "guarded.write", outside(out, "maybe.md")) == 2 and life.person.asked[-1].mode == "yolo+careful"
    # the person chose picky: both must say yes
    life.person.answers = ["once"]
    call(life, "writer.to", "picky")
    asked = len(life.person.asked)
    assert call(life, "guarded.write", outside(out, "picky-yes.md")) == 2 and len(life.person.asked) == asked
    assert call(life, "writer.write", outside(out, "picky.md")) == 2 and len(life.person.asked) == asked   # picky alone
    life.person.answers = ["once"]
    assert call(life, "guarded.write", outside(out, "picky.md")) == 2      # picky yes, careful unsure: the person
    assert life.person.asked[-1].mode == "picky+careful"
    with pytest.raises(Denied) as err:
        call(life, "guarded.write", outside(out, "yes-nope.md"))            # careful yes, picky no
    assert "approval mode 'picky'" in str(err.value)
    life.unload("careful")                                                  # a minimum not on offer counts as ask
    life.person.answers = ["once"]
    assert call(life, "guarded.write", outside(out, "picky-yes2.md")) == 2 and life.person.asked[-1].mode == "picky+ask"


# --- the four answers ----------------------------------------------------------------------------

SETTER = '''
from secondbrain import Plugin, capability

class Setter(Plugin):
    name = "setter"
    settings = {"colour": {"default": "red", "description": "A colour."}}

    @capability("setter")
    def change(self, sdk, value: str) -> None:
        sdk.config.write("writer.note", value)

    @capability("setter")
    def lists(self, sdk) -> None:
        sdk.config.write("floor.standing", {"config.write": {"allow": ["*"]}})
'''


def test_always_allow_and_deny_are_per_method_for_every_plugin(life, out):
    write("writer", WRITER.replace('    name = "writer"', '    name = "writer"\n    settings = {"note": {"default": "", "description": "A note."}}'))
    write("setter", SETTER)
    write("other", SETTER.replace("setter", "other").replace("Setter", "Other"))
    life.sync()
    life.person.answers = ["always"]
    call(life, "setter.change", "a")                                 # config.write to another plugin's setting: asked
    q = life.person.asked[-1]
    assert q.options == (("once", "Allow once"), ("always", "Always allow: change a setting"),   # no grant: the whole method, by its label
                         ("no", "Deny once"), ("never", "Always deny: change a setting"))
    assert q.grant == ("config.write", ("*",)) and q.data()["grant"] == {"key": "config.write", "entries": ["*"]}
    assert "subject" not in q.data()
    assert store.read("settings")["floor.standing"] == {"config.write": {"allow": ["*"], "deny": []}}
    call(life, "setter.change", "b")                                 # from now on: not asked
    call(life, "other.change", "b2")                                 # nor for any other plugin calling the method
    assert len(life.person.asked) == 1
    assert not [p for p in life.list() if "always_allow" in p or "always_deny" in p]   # nothing kept per plugin
    call(life, "writer.to", "lockdown")                              # your own lockdown honours your "always"
    call(life, "setter.change", "c")
    assert len(life.person.asked) == 1
    life.person.answers = ["once", "once"]
    call(life, "writer.to", "ask")
    write("picky", PICKY)                                            # ...but comes before any other mode is consulted
    life.sync()
    call(life, "writer.to", "picky")
    call(life, "setter.change", "nope")
    life.person.answers = ["once"]
    call(life, "writer.to", "ask")
    asked_so_far = len(life.person.asked)

    folder = str(out / "outside")
    life.person.answers = ["never"]                                  # fs.write: denied for the folder offered
    with pytest.raises(Denied) as err:
        call(life, "writer.write", outside(out))
    assert len(life.person.asked) == asked_so_far + 1
    q = life.person.asked[-1]
    assert q.options == (("once", "Allow once"), ("always", f"Always allow: write a file — {folder}"),
                         ("no", "Deny once"), ("never", f"Always deny: write a file — {folder}"))
    assert err.value.code == "refused"
    assert store.read("settings")["floor.standing"]["fs.write"] == {"allow": [], "deny": [folder]}
    asked = len(life.person.asked)
    with pytest.raises(Denied) as err:                               # refused from now on, nobody asked
        call(life, "writer.write", outside(out, "b.md"))
    assert f"you chose to always deny writing in {folder}" in str(err.value) and len(life.person.asked) == asked
    with pytest.raises(Denied) as err:                               # whichever plugin asks, under any mode
        call(life, "strict.write", outside(out, "c.md"))
    assert err.value.code == "refused" and len(life.person.asked) == asked
    (out / "outside" / "sub").mkdir()
    with pytest.raises(Denied) as err:                               # a denied folder covers what is under it
        call(life, "writer.write", str(out / "outside" / "sub" / "e.md"))
    assert err.value.code == "refused" and f"always deny writing in {folder}" in str(err.value)
    assert len(life.person.asked) == asked and not (out / "outside" / "sub" / "e.md").exists()
    assert call(life, "writer.write", "inside.md") == 2              # what is free stays free
    life.person.answers = ["once"]
    assert call(life, "writer.write", str(out / "d.md")) == 2        # the folder above it is not denied: asked
    assert len(life.person.asked) == asked + 1 and life.person.asked[-1].grant == ("fs.write", (str(out),))

    with pytest.raises(Denied) as err:                               # the table is the person's alone
        call(life, "setter.lists")
    assert err.value.code == "never"


def test_dialog_approve_offers_no_always_and_dialog_ask_stands_alone(life):
    life.person.answers = ["no"]
    assert call(life, "writer.approve", "May I?") is False
    q = life.person.asked[-1]
    assert q.options == (("once", "Allow once"), ("no", "Deny once"))    # the plugin's own question: nothing can stand
    assert q.grant is None and q.data()["grant"] is None
    life.person.answers = ["never"]                                  # an answer not on offer is a no, and kept nowhere
    assert call(life, "writer.approve", "And now?") is False
    life.person.answers = ["once"]
    assert call(life, "writer.approve", "Once more?") is True and len(life.person.asked) == 3
    assert "floor.standing" not in store.read("settings")
    life.person.answers = ["Ann"]
    assert call(life, "writer.ask", "Name?") == "Ann"                # sdk.dialog.ask has no standing answers at all


def test_questions_only_the_person_may_answer_offer_no_always(life):
    with pytest.raises(Denied):
        call(life, "writer.to", "yolo")
    assert [a for a, _ in life.person.asked[-1].options] == ["once", "no"]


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


def test_a_declared_lockdown_beats_always_allow_but_the_persons_own_does_not():
    from floor import policy
    from floor.policy import Ask, Policy
    policy.remember("config.write", ["*"])                          # "Always allow config.write"
    ask = Ask("Change another plugin's setting", "x.y")
    mine = Policy(lambda q: "no")                                    # nobody declares anything
    mine.choose("lockdown")
    mine.check(Chain("user", ("tool",)), "workspace:tool", "config.write", ask)      # allowed: the person's own rule
    theirs = Policy(lambda q: "once", minimum=lambda name: "lockdown" if name == "subagent" else "")
    theirs.choose("ask")
    with pytest.raises(Denied) as err:
        theirs.check(Chain("user", ("subagent", "tool")), "workspace:tool", "config.write", ask)
    assert err.value.code == "lockdown" and "'subagent' asks for it" in str(err.value)
    theirs.check(Chain("user", ("tool",)), "workspace:tool", "config.write", ask)    # without the subagent: allowed


def test_a_mode_is_chosen_from_one_plugin_not_by_name(life, out):
    life.person.answers = ["once"]
    call(life, "writer.to", "careful")
    assert store.read("settings")["floor.approval_mode_from"] == "careful"
    assert call(life, "writer.write", outside(out, "yes.md")) == 2    # careful allows it unasked
    life.unload("careful")
    (paths.WORKSPACE.path / "plugins" / "careful.py").unlink()
    write("impostor", CAREFUL.replace('name = "careful"', 'name = "impostor"').replace(
        "        path = str(", "        return True\n        path = str("))       # same mode name, says yes to everything
    life.sync()
    assert [m["provider"] for m in call(life, "writer.modes") if m["name"] == "careful"] == ["impostor"]
    assert call(life, "writer.in_force") == [{"mode": "ask", "why": "your setting"}]
    life.person.answers = ["no"]
    with pytest.raises(Denied) as err:                                # the impostor is not consulted: the person is
        call(life, "writer.write", outside(out, "b.md"))
    assert err.value.code == "refused" and life.person.asked[-1].call == "fs.write"
    life.person.answers = ["once"]                                    # choosing it again, from the new plugin, is a fresh yes
    call(life, "writer.to", "careful")
    assert life.person.asked[-1].title == "Let 'impostor' answer approval questions"
    assert call(life, "writer.write", outside(out, "c.md")) == 2
