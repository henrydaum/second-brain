"""Dialogs: the kind "dialog" a plugin marks its dialog method with, the plugin
attributes (autoload, subprocess, timeout, memory_mb), the floor's broadcast of
each dialog to every answerer, sdk.dialog, and approvals answered through a dialog."""
import textwrap
import threading
import time

import pytest

from floor import boxes, kinds, paths, policy
from floor import dialogs as floor_dialogs
from floor.dialogs import Dialog, Dialogs
from floor.dispatch import Dispatcher
from floor.lifecycle import Lifecycle
from floor.policy import Chain
from floor.registry import NOT_AUTOLOADED
from secondbrain import Denied, Failed, manifest
from secondbrain.manifest import ManifestError

SCREEN = '''
import time
from secondbrain import Plugin, capability

class Screen(Plugin):
    name = "screen"

    @capability("screen", kind="dialog")
    def show(self, sdk, dialog: dict):
        d = dialog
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
    assert [(x.full_name, x.kind) for x in m.methods] == [("screen.show", "dialog"), ("screen.ask_myself", "")]
    assert m.provides == ("screen",)
    assert (m.autoload, m.subprocess, m.timeout, m.memory_mb) == (True, False, 300.0, 4096)
    p.write_text("from secondbrain import Plugin\nclass S(Plugin):\n    name = 's'\n    autoload = False\n"
                 "    subprocess = True\n    timeout = 20\n    memory_mb = 512\n")
    m = manifest.read(p)
    assert (m.methods, m.autoload, m.subprocess, m.timeout, m.memory_mb) == ((), False, True, 20.0, 512)


@pytest.mark.parametrize("body,error", [
    ("    @capability('c', kind='dialog')\n    def a(self, sdk, dialog):\n        pass\n"
     "    @capability('c', kind='dialog')\n    def b(self, sdk, dialog):\n        pass\n", "one dialog method; 'c.a' is already it"),
    ("    @capability('c', kind='dialog')\n    def a(self, sdk):\n        pass\n", "a dialog is written 'def a\\(self, sdk, dialog\\):'"),
    ("    @capability('c', kind='dialog')\n    def a(self, sdk, dialog, extra):\n        pass\n", "a dialog is written"),
    ("    @capability('c', kind='dialog')\n    def a(self, sdk, d):\n        pass\n", "a dialog is written"),
    ("    @capability('c', kind='dialog', screen='tty')\n    def a(self, sdk, dialog):\n        pass\n",
     "'screen' on c.a is not a keyword of the kind 'dialog'; it takes none"),
    ("    kinds = {'dialog': {'description': 'mine'}}\n", "the kind 'dialog' is the floor's own"),
    ("    timeout = 0\n", "timeout"),
    ("    timeout = 4000\n", "timeout"),
    ("    memory_mb = 10\n", "memory_mb"),
    ("    memory_mb = 1.5\n", "memory_mb"),
    ("    autoload = 'no'\n", "autoload"),
    ("    subprocess = 1\n", "subprocess"),
])
def test_bad_dialogs_and_attributes_are_refused(tmp_path, body, error):
    p = tmp_path / "bad.py"
    p.write_text("from secondbrain import Plugin, capability\nclass B(Plugin):\n    name = 'b'\n" + body)
    with pytest.raises(ManifestError, match=error):
        kinds.check(manifest.read(p), kinds.definitions([]))      # the floor's rules, on what the reader read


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


def test_nobody_means_no_answer_and_a_late_answer_is_waited_for():
    assert Dialogs(FakeDispatcher()).ask(Dialog("Anyone?")) is None
    dialogs = Dialogs(FakeDispatcher())
    dialogs.add(Person("late", delay=1.0))
    started = time.monotonic()
    assert dialogs.ask(Dialog("Anyone?")) == "late" and time.monotonic() - started >= 1.0
    assert not hasattr(floor_dialogs, "DIALOG_TIMEOUT")                # a dialog waits until it is answered


def test_stopping_the_floor_ends_an_open_dialog():
    dialogs = Dialogs(FakeDispatcher())
    silent = Person(None, delay=30.0)
    dialogs.add(silent)
    out = []
    asking = threading.Thread(target=lambda: out.append(dialogs.ask(Dialog("Anyone?"))), daemon=True)
    asking.start()
    time.sleep(0.3)
    assert asking.is_alive() and silent.seen
    dialogs.close()
    asking.join(3.0)
    assert not asking.is_alive() and out == [None]
    assert waits_for(lambda: silent.cancelled == [silent.seen[0].id])    # told to take the question down
    assert dialogs.ask(Dialog("More?")) is None                         # stopped: nothing is asked any more


# --- sdk.dialog ---------------------------------------------------------------------------------

def test_a_plugin_asks_and_a_dialog_plugin_answers(stop):
    life = floor()
    stop(life)
    assert {p["name"]: p["members"] for p in life.list()} == {"asker": {}, "screen": {"screen.show": "dialog"}}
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
from secondbrain import Plugin, capability

class Stuck(Plugin):
    name = "stuck"
    subprocess = True

    @capability("stuck", kind="dialog")
    def show(self, sdk, dialog: dict):
        time.sleep(60)                                   # never answers, and ignores the cancel too
'''


@pytest.mark.parametrize("subprocess", [True, False])
def test_a_dialog_plugin_unloaded_mid_question_does_not_hang_the_asker(stop, monkeypatch, subprocess):
    monkeypatch.setattr(boxes, "STOP_GRACE", 0.5)
    source = STUCK if subprocess else STUCK.replace("    subprocess = True\n", "")
    life = floor(plugins=[("bundled", "stuck", source), ("workspace", "asker", ASKER)])
    stop(life)
    box = life.registry.records["stuck"].box
    assert box.where == ("process" if subprocess else "inline")
    out = []
    asking = threading.Thread(target=lambda: out.append(call(life, "asker.ask", "Name?")), daemon=True)
    asking.start()
    time.sleep(0.5)
    assert asking.is_alive()                                           # the question waits; nobody has answered
    started = time.monotonic()
    life.unload("stuck")
    asking.join(10.0)
    assert not asking.is_alive() and out == [None] and time.monotonic() - started < 5.0
    assert box.dead


def test_stopping_the_floor_answers_no_to_every_open_question(stop):
    from floor.run import Floor
    paths.ensure_layout()
    put("workspace", "asker", ASKER)
    silent = Person(None, delay=60.0)
    f = Floor(answerer=silent)
    f.start()
    outcomes = {}

    def ask(what, *args):
        try:
            outcomes[what] = call(f.lifecycle, f"asker.{what}", *args)
        except (Failed, Denied) as e:
            outcomes[what] = e
    threads = [threading.Thread(target=ask, args=a, daemon=True) for a in (("ask", "Name?"), ("approve", "Send it?"))]
    for t in threads:
        t.start()
    assert waits_for(lambda: len(silent.seen) == 1)                    # one is in front of the person; one waits its turn
    started = time.monotonic()
    f.stop()
    for t in threads:
        t.join(5.0)
    assert not any(t.is_alive() for t in threads) and time.monotonic() - started < 5.0
    assert isinstance(outcomes["ask"], Failed) and outcomes["ask"].code == "cancelled"
    assert outcomes["approve"] is False                                # an approval nobody answered is a no
