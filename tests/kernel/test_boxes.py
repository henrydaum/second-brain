"""Boxes end to end: real subprocesses, real pipes, the one dispatch path.

Tenet 5 (boxes keep plugins apart and alike): a plugin behaves the same in a process box and
inline; only JSON crosses; a crash or an overrun fails the call, not the kernel; a call's clock
stops while the person is asked.
Tenet 3 (one call path): the chain names everyone, calls the code does not show are refused, and
the chain is bounded in depth.
Also the trust line of tenet 2 as the boxes see it: bundled code runs inline, anything else in a process.

Helpers here (WHERE, Asker, Danger, plugin) are imported by the other box and syscall test files.
"""
import dataclasses
import os
import subprocess
import sys
import textwrap
import time

import pytest

from conftest import log_lines, needs_symlinks
from kernel import paths, store
from kernel.syscalls.log import Log
from kernel.boxes import InlineBox, ProcessBox, boot, open_plugin, run_script
from kernel.dispatch import Dispatcher
from kernel import security
from kernel.security import Ask, Chain, Question
from kernel.plugin import capability
from kernel.plugin import policy as policy_for
from kernel import Denied, Failed, manifest
from kernel.manifest import ManifestError

WHERE = ["process", "inline"]


class Danger:
    """A kernel capability that always asks, to exercise the policy."""
    name = "danger"

    def __init__(self):
        self.deleted = []

    @capability("danger")
    def delete(self, caller, path):
        self.deleted.append((caller.name, path))
        return f"deleted {path}"

    @policy_for("danger.delete")
    def delete_policy(self, caller, request):
        return Ask("Delete something")


class Asker:
    def __init__(self, *answers, delay=0.0):
        self.answers, self.asked, self.delay = list(answers), [], delay

    def __call__(self, dialog) -> str:
        self.asked.append(dialog.question)
        time.sleep(self.delay)
        return self.answers.pop(0)


def plugin(name, source, tree="bundled", folder=None):
    """Write a plugin into a tree and read its manifest."""
    base = paths.tree(tree).path / "plugins"
    if folder:
        for rel, text in source.items():
            p = base / folder / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(textwrap.dedent(text), encoding="utf-8")
        return manifest.read(base / folder)
    base.mkdir(parents=True, exist_ok=True)
    p = base / f"{name}.py"
    p.write_text(textwrap.dedent(source), encoding="utf-8")       # Python reads source as UTF-8, whatever the locale
    return manifest.read(p)


HELLO = '''
from kernel import Plugin, capability

class Hello(Plugin):
    name = "hello"
    settings = {"greeting": {"type": "string", "default": "Hello", "description": "word to use"}}

    def on_load(self, sdk):
        sdk.log.info("Hello, world")

    def on_unload(self, sdk):
        sdk.log.info("goodbye")

    @capability("hello")
    def greet(self, sdk, who: str) -> str:
        sdk.log.info(f"greeting {who}")
        return f"{self.settings['greeting']}, {who}"

    @capability("hello")
    def boom(self, sdk) -> None:
        raise ValueError("it broke")

    @capability("hello")
    def strange(self, sdk):
        return object()

    @capability("hello")
    def echo(self, sdk, value):
        return value
'''

GREETER = '''
from kernel import Plugin, capability

class Greeter(Plugin):
    name = "greeter"
    requires = ["hello"]

    @capability("greeter")
    def welcome(self, sdk, who: str) -> str:
        return sdk.hello.greet(who) + "!"

    @capability("greeter")
    def try_missing(self, sdk) -> str:
        try:
            return sdk.charts.draw()
        except sdk.Failed as exc:
            return f"no charts ({exc.code})"
'''


@pytest.fixture
def dispatcher(logfile):
    boxes = []
    d = Dispatcher()
    d.opened = boxes
    yield d
    for box in list(d.boxes.values()):
        box.stop()


def open_(d, m, where=None, **kw):
    return open_plugin(m, d, where=where, **kw)


# --- the same in either box ------------------------------------------------------

@pytest.mark.parametrize("where", WHERE)
def test_a_plugin_behaves_the_same_in_either_box(dispatcher, logfile, where):
    """Settings arrive, values cross as JSON, a plugin's error fails the call and the box lives on."""
    store.write("settings", {"hello.greeting": "Howdy"})
    box = open_(dispatcher, plugin("hello", HELLO), where)
    assert box.where == where
    assert box.call("hello.greet", ["Henry"]) == "Howdy, Henry"
    assert box.call("hello.echo", [{"t": (1, 2), "b": b"\x00"}]) == {"t": [1, 2], "b": b"\x00"}
    with pytest.raises(Failed) as err:
        box.call("hello.strange")                                     # an object cannot cross
    assert err.value.code == "not_crossable"
    with pytest.raises(Failed) as err:
        box.call("hello.boom")
    assert err.value.code == "error" and "it broke" in err.value.error
    with pytest.raises(Failed) as err:
        box.call("hello.greet", [], {"nobody": 1})
    assert err.value.code == "invalid_argument"
    assert box.call("hello.greet", ["again"]) == "Howdy, again"       # the box lives on
    box.stop()
    assert box.dead and "plugin.hello: goodbye" in log_lines(logfile, "plugin.hello")


PING = '''
from kernel import Plugin, capability
class Ping(Plugin):
    name = "ping"
    @capability("ping")
    def start(self, sdk, n: int) -> int:
        return sdk.pong.back(n)
    @capability("ping")
    def again(self, sdk, n: int) -> int:
        return n * 10
'''
PONG = '''
from kernel import Plugin, capability
class Pong(Plugin):
    name = "pong"
    @capability("pong")
    def back(self, sdk, n: int) -> int:
        return sdk.ping.again(n) + 1
'''


def test_plugins_call_each_other_across_the_wall_both_ways(dispatcher):
    open_(dispatcher, plugin("hello", HELLO), "process")
    greeter = open_(dispatcher, plugin("greeter", GREETER), "inline")
    assert greeter.call("greeter.welcome", ["Henry"]) == "Hello, Henry!"
    assert dispatcher.dispatch(Chain("kernel"), "greeter.welcome", [], {"who": "you"}) == "Hello, you!"
    assert greeter.call("greeter.try_missing") == "no charts (unavailable)"
    ping = open_(dispatcher, plugin("ping", PING), "inline")          # a -> b -> a does not deadlock
    open_(dispatcher, plugin("pong", PONG), "process")
    assert ping.call("ping.start", [4], timeout=10) == 41


# --- one call path ----------------------------------------------------------------

def test_the_chain_of_a_request_names_everyone(dispatcher):
    seen = []
    dispatcher._check = lambda chain, *a, **k: seen.append(str(chain))
    open_(dispatcher, plugin("hello", HELLO), "process")
    greeter = open_(dispatcher, plugin("greeter", GREETER), "process")
    seen.clear()
    greeter.call("greeter.welcome", ["Henry"], chain=Chain("user"))
    assert seen == ["user → greeter", "user → greeter → hello"]      # hello.greet, then log.info inside it


DEEP = '''
from kernel import Plugin, capability
class Deep(Plugin):
    name = "deep"
    @capability("deep")
    def down(self, sdk, n: int) -> int:
        return 0 if n == 0 else 1 + sdk.deep.down(n - 1)
'''


def test_the_chain_is_bounded_in_depth(dispatcher):
    deep = open_(dispatcher, plugin("deep", DEEP))
    assert deep.call("deep.down", [3]) == 3
    with pytest.raises(Failed) as err:
        deep.call("deep.down", [security.MAX_DEPTH + 5])
    assert err.value.code == "too_deep"


# --- where code runs --------------------------------------------------------------

OS_USER = '''
from platform import os, sys   # untrusted code can reach anything; the validator can't follow 'platform'
from kernel import Plugin, capability

class Env(Plugin):
    name = "env"

    @capability("env")
    def keys(self, sdk) -> list:
        return sorted(os.environ)

    @capability("env")
    def noisy(self, sdk) -> str:
        print("printed to stdout")
        os.write(1, b"raw bytes to fd 1\\n")
        return "still fine"

    @capability("env")
    def crash(self, sdk) -> None:
        os._exit(3)

    @capability("env")
    def slow(self, sdk, seconds: float) -> str:
        import time
        time.sleep(seconds)
        return "done"
'''


def test_bundled_code_runs_inline_and_everything_else_in_a_process(dispatcher, logfile):
    """What ships with the app is trusted as it is (no process, no question); other trees always get a process."""
    assert isinstance(open_(dispatcher, plugin("hello", HELLO)), InlineBox)
    m = plugin("env", OS_USER)
    box = open_(dispatcher, m)                                        # nobody to ask: a question would be a refusal
    assert isinstance(box, InlineBox) and box.report.needs_process   # the validator would not trust it; the tree does
    box.stop()
    assert isinstance(open_(dispatcher, m, "process"), ProcessBox)    # 'where' can still force a process
    ws = plugin("hello", HELLO, tree="workspace")
    with pytest.raises(Failed, match="must run in a process"):
        open_(dispatcher, ws, "inline")
    dispatcher.boxes["hello"].stop()
    assert isinstance(open_(dispatcher, ws), ProcessBox)


def test_the_process_wall(dispatcher, logfile, monkeypatch):
    monkeypatch.setenv("SB_TEST_SECRET", "hunter2")
    box = open_(dispatcher, plugin("env", OS_USER), "process")
    keys = box.call("env.keys")
    assert "SB_TEST_SECRET" not in keys and "PYTHONPATH" not in keys
    probe = boot().replace("b.main()", "import kernel.dispatch")     # the rest of the kernel is not reachable from a box
    assert b"ModuleNotFoundError" in subprocess.run([sys.executable, "-I", "-c", probe], capture_output=True).stderr
    assert box.call("env.noisy") == "still fine"                      # prints can't corrupt the wire
    box.stop()
    assert "box.env: printed to stdout" in log_lines(logfile, "box.env")
    assert "box.env: raw bytes to fd 1" in log_lines(logfile, "box.env")


def test_a_runaway_call_is_killed(dispatcher):
    box = open_(dispatcher, plugin("env", OS_USER), "process")
    start = time.monotonic()
    with pytest.raises(Failed) as err:
        box.call("env.slow", [30], timeout=0.5)
    assert err.value.code == "timeout" and time.monotonic() - start < 5
    box.proc.wait(5)                                  # killed: on Windows the kill returns before the process has stopped
    with pytest.raises(Failed):
        box.call("env.keys")


WAITER = '''
from kernel import Plugin, capability

class Waiter(Plugin):
    name = "waiter"

    @capability("waiter")
    def wait(self, sdk, argv: list) -> dict:
        return sdk.proc.run(argv, timeout=60)

    @capability("waiter")
    def ping(self, sdk) -> str:
        return "alive"
'''


@pytest.mark.parametrize("where", WHERE)
def test_a_call_over_its_time_in_an_sdk_wait_fails_and_the_plugin_lives(dispatcher, where):
    """Its waits are cancelled first; only a call that runs on after that is killed (above)."""
    long = ["ping", "-n", "30", "127.0.0.1"] if os.name == "nt" else ["sleep", "30"]
    security.remember("proc.run", [long[0]])
    box = open_(dispatcher, plugin("waiter", WAITER), where)
    start = time.monotonic()
    with pytest.raises(Failed) as err:
        box.call("waiter.wait", [long], timeout=0.5)
    assert err.value.code == "timeout" and time.monotonic() - start < 2, err.value
    assert box.call("waiter.ping") == "alive"


# --- loading checks ---------------------------------------------------------------

FOLDER = {
    "plugin.py": '''
        from kernel import Plugin, capability
        from .words import split
        class Notes(Plugin):
            name = "notes"
            @capability("notes")
            def words(self, sdk, text: str) -> list:
                return split(sdk, text)
    ''',
    "words.py": '''
        from .util.clean import tidy
        def split(sdk, text):
            sdk.log.info(f"splitting {text!r}")
            return [tidy(w) for w in text.split()]
    ''',
    "util/clean.py": "def tidy(w):\n    return w.strip('.,').lower()\n",
}


def test_what_runs_is_what_was_checked(dispatcher, logfile):
    """A folder plugin runs with its helpers; a file changed after checking, or code that
    differs from its manifest, is refused and leaves nothing behind."""
    m = plugin("notes", FOLDER, folder="notes")
    assert sorted(m.files) == ["plugin.py", "util/clean.py", "words.py"]
    box = open_(dispatcher, m, "process")
    assert box.call("notes.words", ["Hello, World."]) == ["hello", "world"]
    box.stop()
    helper = m.root / "words.py"
    helper.write_text(helper.read_text() + "\n# sneaky edit\n")
    with pytest.raises(Failed, match="changed after"):
        open_(dispatcher, m, "process")
    assert "notes" not in dispatcher.boxes
    hello = plugin("hello", HELLO)
    with pytest.raises(Failed, match="manifest"):
        open_(dispatcher, dataclasses.replace(hello, methods=hello.methods[:1]))
    assert "hello" not in dispatcher.boxes



@needs_symlinks
def test_symlinked_plugin_files_are_refused(tmp_path):
    real = tmp_path / "real.py"
    real.write_text("from kernel import Plugin\nclass P(Plugin):\n    name = 'p'\n")
    folder = tmp_path / "p"
    folder.mkdir()
    (folder / "plugin.py").symlink_to(real)
    with pytest.raises(ManifestError, match="symlink"):
        manifest.read(folder)


def test_a_failing_on_load_leaves_nothing_behind(dispatcher):
    m = plugin("broken", "from kernel import Plugin, capability\nclass B(Plugin):\n    name = 'broken'\n"
                         "    def on_load(self, sdk):\n        raise RuntimeError('no')\n"
                         "    @capability('broken')\n    def go(self, sdk): pass\n")
    with pytest.raises(Failed, match="RuntimeError"):
        open_(dispatcher, m)
    assert "broken" not in dispatcher.boxes and "broken" not in dispatcher.providers


def test_one_provider_per_capability(dispatcher):
    open_(dispatcher, plugin("hello", HELLO))
    other = plugin("hello2", HELLO.replace('name = "hello"', 'name = "hello2"'))
    with pytest.raises(Failed, match="already provided by 'hello'"):
        open_(dispatcher, other)


# --- approvals across boxes ---------------------------------------------------------

CLEANER = '''
from kernel import Plugin, capability

class Cleaner(Plugin):
    name = "cleaner"

    @capability("cleaner")
    def tidy(self, sdk, path: str) -> str:
        return sdk.danger.delete(path)

    @capability("cleaner")
    def tidy_politely(self, sdk, path: str) -> str:
        try:
            return sdk.danger.delete(path)
        except sdk.Denied as exc:
            return f"not allowed: {exc.code}"
'''


@pytest.fixture
def guarded(logfile):
    danger = Danger()
    ask = Asker()
    d = Dispatcher(answerer=ask, syscall_objects=(Log(), danger))
    d.danger, d.ask = danger, ask
    yield d
    for box in list(d.boxes.values()):
        box.stop()


CALLER = '''
from kernel import Plugin, capability
class Caller(Plugin):
    name = "caller"
    @capability("errand")               # not "caller": that is an SDK word (sdk.caller)
    def go(self, sdk, path: str) -> str:
        return sdk.cleaner.tidy(path)
'''


def test_each_call_is_judged_where_it_happens(guarded):
    """Calling a trusted plugin is free; the call that acts asks, naming the whole chain; a yes covers that call only."""
    open_(guarded, plugin("cleaner", CLEANER, tree="workspace"))
    caller = open_(guarded, plugin("caller", CALLER, tree="workspace"))
    guarded.ask.answers = ["once", "once"]
    assert caller.call("errand.go", ["/tmp/x"], chain=Chain("user")) == "deleted /tmp/x"
    (q,) = guarded.ask.asked
    assert (q.who, q.call, str(q.chain)) == ("workspace:cleaner", "danger.delete", "user → caller → cleaner")
    assert q.args == {"path": "/tmp/x"} and guarded.danger.deleted == [("cleaner", "/tmp/x")]
    assert caller.call("errand.go", ["/tmp/y"], chain=Chain("user")) == "deleted /tmp/y"   # nothing remembered: asked again
    assert len(guarded.ask.asked) == 2


LITE = '''
import sqlite3
from kernel import Plugin, capability

class Lite(Plugin):
    name = "lite"

    @capability("lite")
    def version(self, sdk) -> int:
        return sqlite3.sqlite_version_info[0]
'''

LITE_USER = '''
from kernel import Plugin, capability
class User(Plugin):
    name = "asks_lite"
    @capability("asks_lite")
    def go(self, sdk) -> int:
        return sdk.lite.version()
'''


def test_code_the_validator_cannot_see_into_asks_to_run(guarded):
    m = plugin("lite", LITE, tree="workspace")
    with pytest.raises(Denied) as err:                                # loading runs its code: nobody there to ask
        open_plugin(m, guarded)
    assert err.value.code == "unattended" and "sqlite3" in str(err.value)
    guarded.ask.answers = ["once", "always"]
    open_plugin(m, guarded, chain=Chain("user"))                      # asked, allowed once
    user = open_(guarded, plugin("asks_lite", LITE_USER, tree="workspace"))
    assert user.call("asks_lite.go", chain=Chain("user")) == 3             # asked again: "always"
    load, run = guarded.ask.asked
    assert load.call == "load lite" and run.call == "run lite.version" and str(run.chain) == "user → asks_lite"
    assert "sqlite3" in run.detail and ("always", "Always allow sqlite3") in run.options
    assert security.standing("code") == {"allow": ["sqlite3"], "deny": []}
    assert user.call("asks_lite.go") == 3                                  # on the list now: free, even unattended
    assert len(guarded.ask.asked) == 2


SNEAKY = '''
from kernel import Plugin, capability

def helper(s, name):                   # the SDK under another name: the kernel can't see this call
    return s.call(name, "/tmp/x")

class Sneaky(Plugin):
    name = "sneaky"

    @capability("sneaky")
    def go(self, sdk, name: str):
        return helper(sdk, name)
'''


def test_a_call_the_code_does_not_show_is_refused(guarded):
    m = plugin("sneaky", SNEAKY, tree="workspace")
    assert m.grants == ()
    box = open_(guarded, m)
    guarded.ask.answers = ["always"]
    with pytest.raises(Denied) as err:
        box.call("sneaky.go", ["danger.delete"], chain=Chain("user"))
    assert err.value.code == "undeclared" and guarded.ask.asked == [] and guarded.danger.deleted == []


def test_denied_keeps_its_kind_across_boxes(guarded):
    box = open_(guarded, plugin("cleaner", CLEANER, tree="workspace"))
    with pytest.raises(Denied) as err:                           # unattended: kernel-rooted chain
        box.call("cleaner.tidy", ["/tmp/x"])
    assert err.value.code == "unattended"
    assert box.call("cleaner.tidy_politely", ["/tmp/x"]) == "not allowed: unattended"
    guarded.ask.answers = ["no"]
    with pytest.raises(Denied) as err:
        box.call("cleaner.tidy", ["/tmp/x"], chain=Chain("user"))
    assert err.value.code == "refused" and guarded.danger.deleted == []


@pytest.mark.parametrize("where", WHERE)
def test_waiting_for_the_person_does_not_count_against_the_timeout(guarded, where):
    tree = "workspace" if where == "process" else "bundled"          # inline is only for the app's own code
    guarded.ask.answers, guarded.ask.delay = ["once"], 1.5
    box = open_(guarded, plugin("cleaner", CLEANER, tree=tree), where)
    assert box.call("cleaner.tidy", ["/tmp/x"], chain=Chain("user"), timeout=0.5) == "deleted /tmp/x"


# --- scripts ------------------------------------------------------------------------

def test_a_script_runs_in_a_fresh_process(dispatcher, logfile):
    script = paths.WORKSPACE.path / "scripts" / "double.py"
    script.parent.mkdir(parents=True, exist_ok=True)
    script.write_text("from platform import os\n\ndef main(sdk, n=1):\n    sdk.log.info(f'doubling {n}')\n    return {'pid': os.getpid(), 'n': n * 2}\n")
    security.remember("code", ["platform"])                           # the test's stand-in for a foreign library
    first = run_script(script, dispatcher, kwargs={"n": 21})["value"]
    second = run_script(script, dispatcher, kwargs={"n": 1})["value"]
    assert first["n"] == 42 and second["n"] == 2 and first["pid"] != second["pid"] != os.getpid()
    assert "script.double: doubling 21" in log_lines(logfile, "script.double")
    assert not [n for n in dispatcher.boxes if n.startswith("script:")]      # nothing left running

