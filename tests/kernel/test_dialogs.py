"""Dialogs: the kind "dialog" a plugin marks its dialog method with, the plugin
attributes (subprocess, timeout, memory_mb), the kernel's broadcast of
each dialog to every answerer, sdk.dialog, and approvals answered through a dialog.

Tenets pinned: 11 (a dialog reaches every answerer, the first answer wins and the rest are
cancelled; it waits until answered; stopping the app ends it), 4 (nobody there means no; an "always" settles the same question
already in line) and
8 (the kind "dialog" is the kernel's own)."""
import textwrap
import threading
import time

import pytest

from kernel import boxes, kinds, paths, security, store
from kernel.dialogs import Dialog, Dialogs
from kernel.dispatch import Dispatcher
from kernel.lifecycle import Lifecycle
from kernel.security import Ask, Chain
from kernel import Denied, Failed, manifest
from kernel.manifest import ManifestError

SCREEN = '''
import time
from kernel import Plugin, capability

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
        if d["title"].startswith("thread"):          # a question from a thread started while answering
            done = sdk.threading.join([sdk.threading.start("_ask_inside")], 5)
            return "hung" if done is None else done[0]
        s = d["schema"]
        if "oneOf" in s or "enum" in s:
            answers = [o["const"] for o in s["oneOf"]] if "oneOf" in s else s["enum"]
            return "always" if "always" in answers else answers[0]
        return {"string": "from screen", "boolean": True, "integer": 7, "number": 2.5}[s["type"]]

    @capability("screen")
    def ask_myself(self, sdk) -> object:
        return sdk.dialog.ask("a question of my own")

    def _ask_inside(self, sdk) -> str:
        try:
            sdk.dialog.ask("inner")
            return "asked"
        except sdk.Denied as exc:
            return exc.code
'''

ASKER = '''
from kernel import Plugin, capability

class Asker(Plugin):
    name = "asker"

    @capability("asker")
    def ask(self, sdk, title: str, schema: dict = None) -> object:
        return sdk.dialog.ask(title, "more words", schema=schema)

    @capability("asker")
    def approve(self, sdk, reason: str) -> bool:
        return sdk.dialog.approve(reason)

    @capability("asker")
    def write(self, sdk, path: str) -> int:
        return sdk.fs.write(path, "hi")["bytes"]
'''


class Person:
    """A native answerer: answers in order, optionally after a delay; None = declines, an
    exception = it cannot ask."""

    def __init__(self, *answers, delay=0.0):
        self.answers, self.delay, self.seen, self.cancelled = list(answers), delay, [], []

    def __call__(self, dialog):
        self.seen.append(dialog)
        time.sleep(self.delay)
        answer = self.answers.pop(0) if self.answers else None
        if isinstance(answer, Exception):
            raise answer
        return answer

    def cancel(self, dialog_id):
        self.cancelled.append(dialog_id)


def put(tree, name, source):
    folder = paths.tree(tree).path / "plugins"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.py").write_text(textwrap.dedent(source))
    return folder / f"{name}.py"


def kernel(person=None, plugins=(("bundled", "screen", SCREEN), ("workspace", "asker", ASKER))):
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

@pytest.mark.parametrize("body,error", [
    ("    @capability('c', kind='dialog')\n    def a(self, sdk, dialog):\n        pass\n"
     "    @capability('c', kind='dialog')\n    def b(self, sdk, dialog):\n        pass\n", "one dialog method"),
    ("    @capability('c', kind='dialog')\n    def a(self, sdk):\n        pass\n", "a dialog is written"),
    ("    kinds = {'dialog': {'description': 'mine'}}\n", "kernel's own"),
    ("    timeout = 0\n", "timeout"),
])
def test_bad_dialogs_and_attributes_are_refused(tmp_path, body, error):
    p = tmp_path / "bad.py"
    p.write_text("from kernel import Plugin, capability\nclass B(Plugin):\n    name = 'b'\n" + body)
    with pytest.raises(ManifestError, match=error):
        kinds.check(manifest.read(p), kinds.definitions([]))      # the kernel's rules, on what the reader read


# --- the attributes at work ---------------------------------------------------------------------

SLOW = '''
import time
from kernel import Plugin, capability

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

def test_subprocess_timeout_and_memory(stop):
    life = kernel(plugins=[("bundled", "slow", SLOW)])
    stop(life)
    box = life.registry.records["slow"].box
    assert box.where == "process" and box.manifest.memory_mb == 512 and box.timeout == 1.0   # bundled, yet its own process
    assert call(life, "slow.wait", 0.1) == 0.1
    with pytest.raises(Failed) as err:
        call(life, "slow.wait", 3)
    assert err.value.code == "timeout"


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


def test_an_answerer_that_cannot_ask_is_passed_over():
    dialogs = Dialogs(FakeDispatcher())
    away, right = Person(Failed("no browser", "unavailable")), Person("b", delay=0.2)
    for p in (away, right):
        dialogs.add(p)
    d = Dialog("Pick", schema={"type": "string", "oneOf": [{"const": "a", "title": "A"}, {"const": "b", "title": "B"}]})
    assert dialogs.ask(d, Chain("user")) == "b"
    assert not Dialog("n", schema={"type": "integer"}).fits(True) and Dialog("n", schema={"type": "number"}).fits(3)


@pytest.mark.parametrize("first", [None, "maybe"])                     # closed (the X), or an answer that does not fit
def test_declining_or_a_wrong_answer_ends_it_for_everyone(first):
    dialogs = Dialogs(FakeDispatcher())
    quick, later = Person(first), Person("b", delay=0.5)
    for p in (quick, later):
        dialogs.add(p)
    d = Dialog("Pick", schema={"type": "string", "oneOf": [{"const": "a", "title": "A"}, {"const": "b", "title": "B"}]})
    assert dialogs.ask(d, Chain("user")) is None                        # not left waiting on the other screen
    assert waits_for(lambda: later.cancelled == [d.id])                 # which is told to take it down


def test_nobody_means_no_answer_and_a_late_answer_is_waited_for():
    assert Dialogs(FakeDispatcher()).ask(Dialog("Anyone?")) is None
    dialogs = Dialogs(FakeDispatcher())
    dialogs.add(Person("late", delay=1.0))
    started = time.monotonic()
    assert dialogs.ask(Dialog("Anyone?")) == "late" and time.monotonic() - started >= 1.0   # waited, however long


def test_a_question_for_another_computer_holds_up_none_here():
    answered = threading.Event()
    dialogs = Dialogs(Dispatcher())
    dialogs.add(lambda dialog: answered.wait(20) and "there" if dialog.title == "theirs" else "here")
    asked = threading.Thread(target=dialogs.ask, args=(Dialog("theirs"), Chain("the computer Mac Mini", ("network",))), daemon=True)
    asked.start()
    began = time.monotonic()
    assert dialogs.ask(Dialog("ours"), Chain("user")) == "here" and time.monotonic() - began < 10
    answered.set()
    asked.join(20)


@pytest.mark.parametrize("answer", ["always", "never"])
def test_an_always_settles_the_same_question_already_waiting_in_line(answer, monkeypatch):
    keep = security.remember                                            # on a busy computer, keeping it takes a while
    monkeypatch.setattr(security, "remember", lambda *a, **kw: time.sleep(0.3) or keep(*a, **kw))
    put_to_them, out, all_there = [], [], threading.Event()

    def person(dialog):
        put_to_them.append(dialog.detail["detail"])
        all_there.wait(20)
        return answer if "example.com" in dialog.detail["detail"] else "once"

    policy = Dispatcher(answerer=person).policy
    there, in_line = policy.someone_there, []                           # the last thing asked before a question gets in line
    monkeypatch.setattr(policy, "someone_there", lambda *a: in_line.append(a) or there(*a))

    def reach(site):
        try:
            out.append((site, policy.check(Chain("user", ("web",)), "bundled:web", "net.http", Ask("Reach a site", site, (site,)))))
        except Denied as e:
            out.append((site, e.code, "you chose to always deny" in str(e)))

    threads = [threading.Thread(target=reach, args=(site,), daemon=True) for site in ["example.com"] * 4 + ["other.org"]]
    for t in threads:
        t.start()
    assert waits_for(lambda: len(in_line) == 5)
    all_there.set()
    for t in threads:
        t.join(20)
    assert sorted(put_to_them) == ["example.com", "other.org"]          # once each: another site is still asked about
    first, rest = (("person",), ("standing",)) if answer == "always" else (("refused", True), ("refused", True))
    assert sorted(o[1:] for o in out if o[0] == "example.com") in ([first] + [rest] * 3, [rest] * 3 + [first])
    assert ("other.org", "person") in out


def test_stopping_the_kernel_ends_an_open_dialog():
    dialogs = Dialogs(FakeDispatcher())
    silent = Person(None, delay=30.0)
    dialogs.add(silent)
    out = []
    asking = threading.Thread(target=lambda: out.append(dialogs.ask(Dialog("Anyone?"))), daemon=True)
    asking.start()
    assert waits_for(lambda: silent.seen) and asking.is_alive()
    dialogs.close()
    asking.join(3.0)
    assert not asking.is_alive() and out == [None]
    assert waits_for(lambda: silent.cancelled == [silent.seen[0].id])    # told to take the question down
    assert dialogs.ask(Dialog("More?")) is None                         # stopped: nothing is asked any more


# --- sdk.dialog ---------------------------------------------------------------------------------

def test_a_plugin_asks_and_a_dialog_plugin_answers(stop):
    life = kernel()
    stop(life)
    assert {p["name"]: p["members"] for p in life.list()} == {"asker": {}, "screen": {"screen.show": "dialog"}}
    assert call(life, "asker.ask", "Name?") == "from screen"
    assert call(life, "asker.ask", "How many?", schema={"type": "integer"}) == 7
    assert call(life, "asker.ask", "Format", schema={"type": "string", "enum": ["md", "txt"]}) == "md"
    assert call(life, "asker.approve", "Send it?") is True


def test_the_person_and_a_plugin_race(stop):
    person = Person("typed")
    life = kernel(person)
    stop(life)
    assert call(life, "asker.ask", "slow: name?") == "typed"          # screen takes a second and says nothing
    assert waits_for(lambda: list(paths.WORKSPACE.path.glob("cancelled-*.txt")))   # screen heard it was answered
    assert person.seen[0].kind == "input" and person.seen[0].detail["who"] == "workspace:asker"


def test_asking_needs_someone_there(stop):
    life = kernel()
    stop(life)
    with pytest.raises(Denied) as err:
        call(life, "asker.ask", "Name?", chain=Chain("kernel"))         # not started by the person
    assert err.value.code == "unattended"
    assert call(life, "screen.ask_myself") == "from screen"             # its own question: it may be the person's channel
    assert call(life, "asker.ask", "thread: name?") == "unattended"     # answering, even from a thread: never queued (POLICY.md)


@pytest.mark.parametrize("kwargs,error", [
    ({"schema": {"type": "colour"}}, "'colour' is not a type"),
    ({"schema": {"type": "integer", "default": "7"}}, "does not fit: it must be a whole number"),
    ({"schema": {"type": "string", "enum": ["a", "b"], "default": "c"}}, "does not fit: it must be one of a, b"),
    ({"schema": {"type": "string", "items": {"type": "string"}}}, "'items' are for an array"),
    ({"schema": {"type": "string", "minLength": 3}}, "'minLength' is not one of"),
])
def test_bad_questions_are_refused(stop, kwargs, error):
    life = kernel()
    stop(life)
    with pytest.raises(Failed, match=error):
        call(life, "asker.ask", "Q", **kwargs)


# --- an answer put straight into a call (sdk.dialog.answer) -------------------------------------

KEEPER = """
from kernel import Plugin, capability

class Keeper(Plugin):
    name = "keeper"
    settings = {"secret_key": {"type": "string", "writeOnly": True, "default": ""}, "plain": {"type": "string", "default": ""},
                "count": {"type": "integer", "default": 1, "description": "How many."}}

    @capability("keeper")
    def echo(self, sdk, text: str) -> str:
        return f"you said {text}"

    @capability("keeper")
    def both(self, sdk, a: str, b: str) -> str:
        return [a, b] if isinstance(a, dict) else a + b
"""

FILLER = """
from kernel import Plugin, capability

class Filler(Plugin):
    name = "filler"

    @capability("filler")
    def fill(self, sdk):
        return sdk.config.write("keeper.secret_key", sdk.dialog.answer("Your key", "For the keeper."))

    @capability("filler")
    def echo(self, sdk):
        return sdk.keeper.echo(sdk.dialog.answer("Say something"))

    @capability("filler")
    def two(self, sdk):
        return sdk.keeper.both(sdk.dialog.answer("One"), b=sdk.dialog.answer("Two"))

    @capability("filler")
    def never(self, sdk):
        return sdk.config.write("kernel.standing", sdk.dialog.answer("Anything"))

    @capability("filler")
    def plain(self, sdk):
        return sdk.config.write("keeper.plain", sdk.dialog.answer("Your key", schema={"type": "string", "writeOnly": True}))

    @capability("filler")
    def login(self, sdk):
        return sdk.keeper.both(sdk.dialog.answer("Sign in", schema={"type": "object", "properties": {
            "user": {"type": "string"}, "password": {"type": "string", "writeOnly": True},
            "pin": {"type": "integer", "writeOnly": True}}}), b="!")

    @capability("filler")
    def folder(self, sdk):
        return sdk.config.write("keeper.plain", sdk.dialog.answer("Which name?", schema={"type": "string"}))

    @capability("filler")
    def count(self, sdk):
        return sdk.config.write("keeper.count", sdk.dialog.answer("How many?"))

    @capability("filler")
    def file(self, sdk):
        return sdk.fs.write(sdk.dialog.answer("Which file?", schema={"type": "string"}), "hi")

    @capability("filler")
    def nested(self, sdk):
        return sdk.keeper.both([sdk.dialog.answer("One")], "x")
"""


def test_an_answer_goes_into_its_call_never_to_the_asker(stop, tmp_path):
    denied = tmp_path / "denied" / "a.txt"
    person = Person("typed-secret-123", "hello-secret-99", None, {"user": "ann", "password": "pw-secret-77", "pin": 1234}, "notes", 7,
                    str(denied))
    life = kernel(person, plugins=(("bundled", "keeper", KEEPER), ("workspace", "filler", FILLER)))
    stop(life)
    call(life, "filler.fill")                            # needs approval: one question asks for it and approves
    [asked] = person.seen
    assert asked.kind == "input" and asked.title == "Your key" and asked.schema.get("writeOnly") is True
    assert "goes only to the setting keeper.secret_key, which only the plugin 'keeper' reads" in asked.body
    assert "which asks, is not given it" in asked.body
    assert "Answering also allows this, once" in asked.body
    assert store.read("settings")["keeper.secret_key"] == "typed-secret-123"
    assert call(life, "filler.echo") == "you said (secret)"      # free: asked alone; what comes back hides it
    assert "it comes with Second Brain" in person.seen[1].body
    with pytest.raises(Denied) as err:                   # closed: the call is not made
        call(life, "filler.fill")
    assert err.value.code == "refused" and store.read("settings")["keeper.secret_key"] == "typed-secret-123"
    with pytest.raises(Denied) as err:                   # nobody to ask
        call(life, "filler.fill", chain=Chain("user").tagged({"unattended": True}))
    assert err.value.code == "unattended"
    with pytest.raises(Denied) as err:                   # never allowed: refused before anyone is asked
        call(life, "filler.never")
    assert err.value.code == "never"
    with pytest.raises(Denied) as err:                   # a setting every plugin reads: refused, never asked
        call(life, "filler.plain")
    assert err.value.code == "never"
    with pytest.raises(Failed, match="one sdk.dialog.answer"):
        call(life, "filler.two")
    login = call(life, "filler.login")                    # only what is writeOnly is a secret
    assert login == [{"user": "ann", "password": "(secret)", "pin": "(secret)"}, "!"]
    assert "is not given the hidden fields" in person.seen[3].body
    call(life, "filler.folder")                           # no secret: a plain setting takes it
    assert store.read("settings")["keeper.plain"] == "notes" and "is not given" not in person.seen[4].body
    call(life, "filler.count")                            # no schema: the setting's own (an integer, not secret)
    assert person.seen[5].schema["type"] == "integer" and store.read("settings")["keeper.count"] == 7
    security.remember("fs.write", [str(denied.parent)], kind="deny")
    with pytest.raises(Denied) as err:                    # what they typed is in a folder they always deny: not made
        call(life, "filler.file")
    assert err.value.code == "refused" and not denied.exists()
    with pytest.raises(Failed, match="never inside a list"):
        call(life, "filler.nested")
    assert len(person.seen) == 7


# --- approvals through a dialog -----------------------------------------------------------------

def test_approvals_go_to_a_dialog_plugin(stop, tmp_path):
    life = kernel()
    stop(life)
    target = tmp_path / "outside" / "a.md"
    target.parent.mkdir()
    assert call(life, "asker.write", str(target)) == 2                 # screen answered "always"
    assert security.standing("fs.write") == {"allow": [str(target.parent)], "deny": []}


STUCK = '''
import time
from kernel import Plugin, capability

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
    life = kernel(plugins=[("bundled", "stuck", source), ("workspace", "asker", ASKER)])
    stop(life)
    box = life.registry.records["stuck"].box
    assert box.where == ("process" if subprocess else "inline")
    out = []
    asking = threading.Thread(target=lambda: out.append(call(life, "asker.ask", "Name?")), daemon=True)
    asking.start()
    time.sleep(0.5)
    assert asking.is_alive()                                           # the question waits: the plugin never answers
    started = time.monotonic()
    life.unload("stuck")
    asking.join(10.0)
    assert not asking.is_alive() and out == [None] and time.monotonic() - started < 5.0
    assert box.dead


def test_stopping_the_kernel_answers_no_to_every_open_question(stop):
    from kernel.run import Kernel
    paths.ensure_layout()
    put("workspace", "asker", ASKER)
    silent = Person(None, delay=60.0)
    f = Kernel(answerer=silent)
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


def test_check_agrees_with_what_the_kernel_takes(tmp_path):
    """A front end checks an answer with sdk.dialog.check on the dialog exactly as it received it:
    what passes there, the kernel takes; what fails, it says why."""
    from kernel.syscalls.dialog import DialogSyscall
    folder, file = tmp_path / "d", tmp_path / "f.txt"
    folder.mkdir()
    file.write_text("x")
    asked = [(Dialog("Name?"), "Ann", 3),
             (Dialog("Where?", schema={"type": "string", "format": "folder"}), str(folder), str(file)),
             (Dialog("Which?", schema={"type": "array", "items": {"type": "string", "format": "folder"}}), [str(folder)], str(folder)),
             (Dialog("Servers?", schema={"type": "object", "additionalProperties": {"type": "object", "properties": {
                 "url": {"type": "string"}}, "required": ["url"]}}), {"docs": {"url": "http://x"}}, {"docs": {}}),
             (Dialog("Allow?", schema={"type": "string", "oneOf": [{"const": "once", "title": "Allow once"}]}, kind="approval"),
              "once", "always")]
    for dialog, right, wrong in asked:
        assert DialogSyscall().check(None, dialog.data(), right) == "" and dialog.fits(right)
        assert DialogSyscall().check(None, dialog.data(), wrong) != "" and not dialog.fits(wrong)
