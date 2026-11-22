"""Dialogs: the @dialog decorator, the plugin attributes that came with it
(autoload, subprocess, timeout, memory_mb), the floor's broadcast of each dialog
to every answerer, sdk.dialog, and approvals answered through a dialog."""
import textwrap
import time

import pytest

from floor import dialogs, paths, policy
from floor.dialogs import Dialog, Dialogs
from floor.dispatch import Dispatcher
from floor.lifecycle import Lifecycle
from floor.policy import Chain
from floor.registry import NOT_AUTOLOADED
from secondbrain import Denied, Failed, manifest
from secondbrain.manifest import ManifestError

SCREEN = '''
import time
from secondbrain import Plugin, capability, dialog

class Screen(Plugin):
    name = "screen"

    @dialog
    def show(self, sdk, d: dict):
        if d["kind"] == "cancel":
            sdk.fs.write(f"cancelled-{d['id']}.txt", "x")
            return None
        if d["title"].startswith("slow"):
            time.sleep(1.0)
            return None
        if d["title"].startswith("pass"):
            return None
        if d["type"] == "choice":
            answers = [o["answer"] for o in d["options"]]
            return "always" if "always" in answers else answers[0]
        return {"text": "from screen", "boolean": True, "integer": 7, "number": 2.5}[d["type"]]

    @capability("screen")
    def ask_myself(self, sdk) -> object:
        return sdk.dialog.ask("a question of my own")
'''

ASKER = '''
from secondbrain import Plugin, capability

class Asker(Plugin):
    name = "asker"

    @capability("asker")
    def ask(self, sdk, title: str, type: str = "text", options: list = None, default: object = None) -> object:
        return sdk.dialog.ask(title, "more words", type=type, options=options, default=default)

    @capability("asker")
    def approve(self, sdk, reason: str) -> bool:
        return sdk.dialog.approve(reason)

    @capability("asker")
    def write(self, sdk, path: str) -> int:
        return sdk.fs.write(path, "hi")["bytes"]
'''


class Person:
    """A native answerer: answers in order, optionally after a delay; None = stays silent."""

    def __init__(self, *answers, delay=0.0):
        self.answers, self.delay, self.seen, self.cancelled = list(answers), delay, [], []

    def __call__(self, dialog):
        self.seen.append(dialog)
        time.sleep(self.delay)
        return self.answers.pop(0) if self.answers else None

    def cancel(self, dialog_id):
        self.cancelled.append(dialog_id)


def put(tree, name, source):
    folder = paths.tree(tree).path / "plugins"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.py").write_text(textwrap.dedent(source))
    return folder / f"{name}.py"


def floor(person=None, plugins=(("bundled", "screen", SCREEN), ("workspace", "asker", ASKER))):
    paths.ensure_layout()
    for tree, name, source in plugins:
        put(tree, name, source)
    life = Lifecycle(Dispatcher(answerer=person))
    life.start()
    return life


@pytest.fixture
def stop():
    made = []
    yield made.append
    for life in made:
        life.stop()
        life.dispatcher.close()


def call(life, method, *args, chain=None, **kwargs):
    return life.dispatcher.dispatch(chain or Chain("user"), method, list(args), kwargs)


def waits_for(check, seconds=5.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if check():
            return True
        time.sleep(0.05)
    return False


# --- the decorator and the attributes, read by the manifest ------------------------------------

def test_the_manifest_reads_the_dialog_method_and_the_attributes(tmp_path):
    p = tmp_path / "screen.py"
    p.write_text(textwrap.dedent(SCREEN))
    m = manifest.read(p)
    assert m.dialog == "show" and m.provides == ("screen",)
    assert (m.autoload, m.subprocess, m.timeout, m.memory_mb) == (True, False, 300.0, 4096)
    p.write_text("from secondbrain import Plugin\nclass S(Plugin):\n    name = 's'\n    autoload = False\n"
                 "    subprocess = True\n    timeout = 20\n    memory_mb = 512\n")
    m = manifest.read(p)
    assert (m.dialog, m.autoload, m.subprocess, m.timeout, m.memory_mb) == ("", False, True, 20.0, 512)


@pytest.mark.parametrize("body,error", [
    ("    @dialog\n    def a(self, sdk, d):\n        pass\n    @dialog\n    def b(self, sdk, d):\n        pass\n",
     "one @dialog"),
    ("    @dialog()\n    def a(self, sdk, d):\n        pass\n", "@dialog"),
    ("    @dialog\n    def a(self, sdk):\n        pass\n", "dialog"),
    ("    @dialog\n    def a(self, sdk, d, extra):\n        pass\n", "dialog"),
    ("    @dialog\n    @capability('c')\n    def a(self, sdk, d):\n        pass\n", "no other decorator"),
    ("    timeout = 0\n", "timeout"),
    ("    timeout = 4000\n", "timeout"),
    ("    memory_mb = 10\n", "memory_mb"),
    ("    memory_mb = 1.5\n", "memory_mb"),
    ("    autoload = 'no'\n", "autoload"),
    ("    subprocess = 1\n", "subprocess"),
])
def test_bad_dialogs_and_attributes_are_refused(tmp_path, body, error):
    p = tmp_path / "bad.py"
    p.write_text("from secondbrain import Plugin, capability, dialog\nclass B(Plugin):\n    name = 'b'\n" + body)
    with pytest.raises(ManifestError, match=error):
        manifest.read(p)


# --- the attributes at work ---------------------------------------------------------------------

SLOW = '''
import time
from secondbrain import Plugin, capability

class Slow(Plugin):
    name = "slow"
    subprocess = True
    timeout = 1
    memory_mb = 512

    @capability("slow")
    def wait(self, sdk, seconds: float) -> float:
        time.sleep(seconds)
        return seconds
'''

LATER = '''
from secondbrain import Plugin, capability

class Later(Plugin):
    name = "later"
    autoload = False

    @capability("later")
    def hello(self, sdk) -> str:
        return "hello"
'''


def test_subprocess_timeout_and_memory(stop):
    life = floor(plugins=[("bundled", "slow", SLOW)])
    stop(life)
    box = life.registry.records["slow"].box
    assert box.where == "process" and box.memory_mb == 512 and box.timeout == 1.0   # bundled, yet its own process
    assert call(life, "slow.wait", 0.1) == 0.1
    with pytest.raises(Failed) as err:
        call(life, "slow.wait", 3)
    assert err.value.code == "timeout"


def test_autoload_false_waits_to_be_asked(stop):
    life = floor(plugins=[("workspace", "later", LATER)])
    stop(life)
    (entry,) = life.list()
    assert entry["state"] == "pending" and entry["error"] == NOT_AUTOLOADED and entry["autoload"] is False
    assert life.load("later")["state"] == "active"
    assert call(life, "later.hello") == "hello"


# --- the broadcast ------------------------------------------------------------------------------

class FakeDispatcher:
    offering = ()


def test_the_first_answer_wins_and_the_others_are_cancelled():
    fast, slow = Person("fast"), Person("slow", delay=0.5)
    dialogs = Dialogs(FakeDispatcher())
    dialogs.add(slow)
    dialogs.add(fast)
    d = Dialog("Name?")
    assert dialogs.ask(d, Chain("user")) == "fast"
    assert waits_for(lambda: slow.cancelled == [d.id]) and fast.cancelled == []


def test_silence_and_wrong_answers_are_passed_over():
    dialogs = Dialogs(FakeDispatcher())
    silent, wrong, right = Person(None), Person("maybe"), Person("b", delay=0.2)
    for p in (silent, wrong, right):
        dialogs.add(p)
    d = Dialog("Pick", type="choice", options=[{"answer": "a", "label": "A"}, {"answer": "b", "label": "B"}])
    assert dialogs.ask(d, Chain("user")) == "b"
    assert not Dialog("n", type="integer").fits(True) and Dialog("n", type="number").fits(3)


def test_nobody_or_too_slow_means_no_answer():
    assert Dialogs(FakeDispatcher()).ask(Dialog("Anyone?")) is None
    dialogs = Dialogs(FakeDispatcher(), timeout=0.2)
    dialogs.add(Person("late", delay=1.0))
    started = time.monotonic()
    assert dialogs.ask(Dialog("Anyone?")) is None and time.monotonic() - started < 0.9


# --- sdk.dialog ---------------------------------------------------------------------------------

def test_a_plugin_asks_and_a_dialog_plugin_answers(stop):
    life = floor()
    stop(life)
    assert {p["name"]: p["answers_dialogs"] for p in life.list()} == {"asker": False, "screen": True}
    assert call(life, "asker.ask", "Name?") == "from screen"
    assert call(life, "asker.ask", "How many?", type="integer") == 7
    assert call(life, "asker.ask", "Format", type="choice", options=["md", "txt"]) == "md"
    assert call(life, "asker.approve", "Send it?") is True


def test_the_person_and_a_plugin_race(stop):
    person = Person("typed")
    life = floor(person)
    stop(life)
    assert call(life, "asker.ask", "slow: name?") == "typed"          # screen takes a second and says nothing
    assert waits_for(lambda: list(paths.WORKSPACE.path.glob("cancelled-*.txt")))   # screen heard it was answered
    assert person.seen[0].kind == "input" and person.seen[0].detail["who"] == "workspace:asker"


def test_asking_needs_someone_there(stop):
    life = floor()
    stop(life)
    with pytest.raises(Denied) as err:
        call(life, "asker.ask", "Name?", chain=Chain("floor"))         # not started by the person
    assert err.value.code == "unattended"
    assert call(life, "screen.ask_myself") == "from screen"             # its own question: it may be the person's channel


@pytest.mark.parametrize("kwargs,error", [
    ({"type": "colour"}, "type must be"),
    ({"type": "choice"}, "needs options"),
    ({"type": "choice", "options": ["a", "a"]}, "same answer"),
    ({"type": "text", "options": ["a"]}, "only for"),
    ({"type": "integer", "default": "7"}, "not a possible answer"),
])
def test_bad_questions_are_refused(stop, kwargs, error):
    life = floor()
    stop(life)
    with pytest.raises(Failed, match=error):
        call(life, "asker.ask", "Q", **kwargs)


# --- approvals through a dialog -----------------------------------------------------------------

def test_approvals_go_to_a_dialog_plugin(stop, tmp_path):
    life = floor()
    stop(life)
    target = tmp_path / "outside" / "a.md"
    target.parent.mkdir()
    assert call(life, "asker.write", str(target)) == 2                 # screen answered "always"
    assert policy.standing("fs.write") == {"allow": [str(target.parent)], "deny": []}


def test_an_approval_names_the_request(stop, tmp_path):
    person = Person("no")
    life = floor(person, plugins=[("workspace", "asker", ASKER)])
    stop(life)
    with pytest.raises(Denied) as err:
        call(life, "asker.write", str(tmp_path / "a.md"))
    assert err.value.code == "refused"
    (d,) = person.seen
    assert d.kind == "approval" and d.type == "choice" and d.question.call == "fs.write"
    assert d.detail["call"] == "fs.write" and [o["answer"] for o in d.options] == ["once", "always", "no", "never"]
    assert d.body.startswith("'asker' wants to write a file:") and "started by you, through asker" in d.body
    assert d.detail["text"] == d.body.splitlines()[0] and d.detail["label"] == "write a file" and d.detail["call"] == "fs.write"


def test_a_dialog_plugin_from_outside_the_app_answers_as_soon_as_it_runs(stop):
    person = Person(delay=0.3)                                          # slower than the plugin, and silent
    life = floor(person, plugins=[("workspace", "screen", SCREEN), ("workspace", "asker", ASKER)])
    stop(life)
    assert {p["name"]: p["state"] for p in life.list()}["screen"] == "active"
    assert call(life, "asker.ask", "Name?") == "from screen"


STUCK = '''
import time
from secondbrain import Plugin, dialog

class Stuck(Plugin):
    name = "stuck"
    subprocess = True

    @dialog
    def show(self, sdk, d: dict):
        time.sleep(60)                                   # never answers, and ignores the cancel too
'''


def test_a_dialog_plugin_that_never_returns_is_stopped(stop, monkeypatch):
    monkeypatch.setattr(dialogs, "DIALOG_GRACE", 0.5)
    life = floor(plugins=[("bundled", "stuck", STUCK), ("workspace", "asker", ASKER)])
    stop(life)
    life.dispatcher.dialogs.timeout = 0.3
    box = life.registry.records["stuck"].box
    assert box.where == "process"
    assert call(life, "asker.ask", "Name?") is None                   # nobody answered in time
    assert waits_for(lambda: box.dead)                                 # and the plugin's call did not hang for ever
    assert "ran longer than" in box.why
