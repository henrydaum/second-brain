"""Boxes end to end: real subprocesses, real pipes, the one dispatch path.

Most tests run twice — once in a process box and once inline — because a
plugin must behave the same wherever it runs.
"""
import dataclasses
import os
import textwrap
import threading
import time

import pytest

from conftest import log_lines
from floor import paths
from floor.syscalls.log import Log
from floor.boxes import InlineBox, ProcessBox, open_plugin, run_script
from floor.dispatch import Dispatcher
from floor import policy
from floor.policy import Ask, Chain, Question
from secondbrain.plugin import capability
from secondbrain.plugin import policy as policy_for
from secondbrain import Denied, Failed, manifest

WHERE = ["process", "inline"]


class Danger:
    """A floor capability that always asks, to exercise the policy."""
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
            p.write_text(textwrap.dedent(text))
        return manifest.read(base / folder)
    base.mkdir(parents=True, exist_ok=True)
    p = base / f"{name}.py"
    p.write_text(textwrap.dedent(source))
    return manifest.read(p)


HELLO = '''
from secondbrain import Plugin, capability

class Hello(Plugin):
    name = "hello"
    settings = {"greeting": {"default": "Hello", "description": "word to use"}}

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
from secondbrain import Plugin, capability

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


# --- hello world ----------------------------------------------------------------

@pytest.mark.parametrize("where", WHERE)
def test_hello_world(dispatcher, logfile, where):
    box = open_(dispatcher, plugin("hello", HELLO), where)
    assert box.where == where
    assert box.call("hello.greet", ["Henry"]) == "Hello, Henry"
    box.stop()
    assert log_lines(logfile, "plugin.hello") == [
        "plugin.hello: Hello, world", "plugin.hello: greeting Henry", "plugin.hello: goodbye"]
    assert box.dead


@pytest.mark.parametrize("a", WHERE)
@pytest.mark.parametrize("b", WHERE)
def test_a_plugin_calls_another(dispatcher, a, b):
    open_(dispatcher, plugin("hello", HELLO), a)
    greeter = open_(dispatcher, plugin("greeter", GREETER), b)
    assert greeter.call("greeter.welcome", ["Henry"]) == "Hello, Henry!"
    assert dispatcher.dispatch(Chain("floor"), "greeter.welcome", [], {"who": "you"}) == "Hello, you!"
    assert greeter.call("greeter.try_missing") == "no charts (unavailable)"


def test_the_chain_of_a_request_names_everyone(dispatcher):
    seen = []
    dispatcher._check = lambda chain, *a, **k: seen.append(str(chain))
    open_(dispatcher, plugin("hello", HELLO), "process")
    greeter = open_(dispatcher, plugin("greeter", GREETER), "process")
    seen.clear()
    greeter.call("greeter.welcome", ["Henry"], chain=Chain("user"))
    assert seen == ["user → greeter", "user → greeter → hello"]      # hello.greet, then log.info inside it


@pytest.mark.parametrize("where", WHERE)
def test_settings_reach_the_plugin(dispatcher, where):
    box = open_(dispatcher, plugin("hello", HELLO), where, settings={"greeting": "Howdy"})
    assert box.call("hello.greet", ["Henry"]) == "Howdy, Henry"


@pytest.mark.parametrize("where", WHERE)
def test_values_cross_the_same_way_in_both(dispatcher, where):
    box = open_(dispatcher, plugin("hello", HELLO), where)
    assert box.call("hello.echo", [{"t": (1, 2), "b": b"\x00"}]) == {"t": [1, 2], "b": b"\x00"}
    with pytest.raises(Failed) as err:
        box.call("hello.strange")
    assert err.value.code == "not_crossable"


@pytest.mark.parametrize("where", WHERE)
def test_a_plugin_error_is_failed_and_the_box_lives_on(dispatcher, where):
    box = open_(dispatcher, plugin("hello", HELLO), where)
    with pytest.raises(Failed) as err:
        box.call("hello.boom")
    assert "ValueError: it broke" in err.value.error and err.value.code == "error"
    with pytest.raises(Failed) as err:
        box.call("hello.greet", [], {"nobody": 1})
    assert err.value.code == "invalid_argument"
    assert box.call("hello.greet", ["again"]) == "Hello, again"


# --- where code runs ------------------------------------------------------------

def test_workspace_plugins_always_get_a_process(dispatcher):
    box = open_(dispatcher, plugin("hello", HELLO, tree="workspace"))
    assert isinstance(box, ProcessBox)


def test_bundled_stdlib_plugins_run_inline(dispatcher):
    assert isinstance(open_(dispatcher, plugin("hello", HELLO)), InlineBox)


OS_USER = '''
from platform import os, sys   # untrusted code can reach anything; the validator can't follow 'platform'
from secondbrain import Plugin, capability

class Env(Plugin):
    name = "env"

    @capability("env")
    def keys(self, sdk) -> list:
        return sorted(os.environ)

    @capability("env")
    def floor_importable(self, sdk) -> bool:
        return any(f.find_spec("floor", None) for f in sys.meta_path if hasattr(f, "find_spec"))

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


def test_code_outside_the_bundled_tree_must_run_in_a_process(dispatcher):
    m = plugin("hello", HELLO, tree="workspace")                      # clean, trusted code — and still not the app's own
    with pytest.raises(Failed, match="must run in a process: it lives in the workspace tree"):
        open_(dispatcher, m, "inline")
    assert isinstance(open_(dispatcher, m), ProcessBox)
    with pytest.raises(Failed, match="'env' must run in a process: .*imports 'platform'"):   # untrusted: the validator's reasons
        open_(dispatcher, plugin("env", OS_USER, tree="workspace"), "inline")


def test_bundled_code_runs_inline_whatever_it_imports(dispatcher, logfile):
    """What ships with the app is trusted as it is: no process, no question, no warning; 'where' can still force a process."""
    m = plugin("env", OS_USER)
    box = open_(dispatcher, m)                                        # a Dispatcher with nobody to ask: a question would be a refusal
    assert isinstance(box, InlineBox) and box.report.needs_process   # the validator would not trust it; the tree does
    assert box.call("env.slow", [0]) == "done"
    assert not [line for line in log_lines(logfile, "floor.boxes") if "isn't trusted" in line]
    box.stop()
    assert isinstance(open_(dispatcher, m, "process"), ProcessBox)


def test_the_validator_can_refuse(dispatcher):
    m = plugin("bad", "from secondbrain import Plugin\nclass B(Plugin):\n    name = 'bad'\n"
                      "    def on_load(self, sdk):\n        eval('1')\n")
    with pytest.raises(Failed, match="refused by the validator"):
        open_(dispatcher, m)


def test_the_process_wall(dispatcher, logfile, monkeypatch):
    monkeypatch.setenv("SB_TEST_SECRET", "hunter2")
    box = open_(dispatcher, plugin("env", OS_USER), "process")
    keys = box.call("env.keys")
    assert "SB_TEST_SECRET" not in keys and "PYTHONPATH" not in keys
    assert box.call("env.floor_importable") is False                 # floor code is not reachable from a box
    assert box.call("env.noisy") == "still fine"                      # prints can't corrupt the wire
    box.stop()
    assert "box.env: printed to stdout" in log_lines(logfile, "box.env")
    assert "box.env: raw bytes to fd 1" in log_lines(logfile, "box.env")


def test_a_crash_is_contained(dispatcher):
    box = open_(dispatcher, plugin("env", OS_USER), "process")
    with pytest.raises(Failed) as err:
        box.call("env.crash")
    assert err.value.code == "box_exited"
    with pytest.raises(Failed) as err:
        box.call("env.keys")
    assert err.value.code == "box_exited"


def test_a_runaway_call_is_killed(dispatcher):
    box = open_(dispatcher, plugin("env", OS_USER), "process")
    start = time.monotonic()
    with pytest.raises(Failed) as err:
        box.call("env.slow", [30], timeout=0.5)
    assert err.value.code == "timeout" and time.monotonic() - start < 5
    with pytest.raises(Failed):
        box.call("env.keys")


def test_one_box_serves_calls_at_the_same_time(dispatcher):
    box = open_(dispatcher, plugin("env", OS_USER), "process")
    results = []
    threads = [threading.Thread(target=lambda: results.append(box.call("env.slow", [0.5]))) for _ in range(4)]
    start = time.monotonic()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results == ["done"] * 4 and time.monotonic() - start < 1.5


# --- loading checks ---------------------------------------------------------------

FOLDER = {
    "plugin.py": '''
        from secondbrain import Plugin, capability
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


@pytest.mark.parametrize("where", WHERE)
def test_folder_plugin_with_helpers(dispatcher, logfile, where):
    m = plugin("notes", FOLDER, folder="notes")
    assert sorted(m.files) == ["plugin.py", "util/clean.py", "words.py"]
    box = open_(dispatcher, m, where)
    assert box.call("notes.words", ["Hello, World."]) == ["hello", "world"]
    assert "plugin.notes: splitting 'Hello, World.'" in log_lines(logfile, "plugin.notes")


@pytest.mark.parametrize("where", WHERE)
def test_a_file_changed_after_checking_is_refused(dispatcher, where):
    m = plugin("notes", FOLDER, folder="notes")
    helper = m.root / "words.py"
    helper.write_text(helper.read_text() + "\n# sneaky edit\n")
    with pytest.raises(Failed, match="words.py changed after the floor"):
        open_(dispatcher, m, where)
    assert "notes" not in dispatcher.boxes


@pytest.mark.parametrize("where", WHERE)
def test_code_that_differs_from_its_manifest_is_refused(dispatcher, where):
    m = plugin("hello", HELLO)
    wrong = dataclasses.replace(m, methods=m.methods[:1])
    with pytest.raises(Failed, match="its manifest says"):
        open_(dispatcher, wrong, where)
    assert "hello" not in dispatcher.boxes


@pytest.mark.parametrize("where", WHERE)
def test_a_failing_on_load_leaves_nothing_behind(dispatcher, where):
    m = plugin("broken", "from secondbrain import Plugin, capability\nclass B(Plugin):\n    name = 'broken'\n"
                         "    def on_load(self, sdk):\n        raise RuntimeError('no')\n"
                         "    @capability('broken')\n    def go(self, sdk): pass\n")
    with pytest.raises(Failed, match="RuntimeError: no"):
        open_(dispatcher, m, where)
    assert "broken" not in dispatcher.boxes and "broken" not in dispatcher.providers


def test_one_provider_per_capability(dispatcher):
    open_(dispatcher, plugin("hello", HELLO))
    other = plugin("hello2", HELLO.replace('name = "hello"', 'name = "hello2"'))
    with pytest.raises(Failed, match="already provided by 'hello'"):
        open_(dispatcher, other)


# --- approvals across boxes ---------------------------------------------------------

CLEANER = '''
from secondbrain import Plugin, capability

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
from secondbrain import Plugin, capability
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


def test_plugins_that_ship_with_the_app_are_judged_like_any_other(guarded):
    box = open_(guarded, plugin("cleaner", CLEANER))                  # bundled: its code runs freely...
    assert box.where == "inline"
    with pytest.raises(Denied) as err:                                # ...but what it does is still judged
        box.call("cleaner.tidy", ["/tmp/x"])
    assert err.value.code == "unattended" and guarded.danger.deleted == []


LITE = '''
import sqlite3
from secondbrain import Plugin, capability

class Lite(Plugin):
    name = "lite"

    @capability("lite")
    def version(self, sdk) -> int:
        return sqlite3.sqlite_version_info[0]
'''

LITE_USER = '''
from secondbrain import Plugin, capability
class User(Plugin):
    name = "user"
    @capability("user")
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
    user = open_(guarded, plugin("user", LITE_USER, tree="workspace"))
    assert user.call("user.go", chain=Chain("user")) == 3             # asked again: "always"
    load, run = guarded.ask.asked
    assert load.call == "load lite" and run.call == "run lite.version" and str(run.chain) == "user → user"
    assert "sqlite3" in run.detail and ("always", "Always allow sqlite3") in run.options
    assert policy.standing("code") == {"allow": ["sqlite3"], "deny": []}
    assert user.call("user.go") == 3                                  # on the list now: free, even unattended
    assert len(guarded.ask.asked) == 2


SNEAKY = '''
from secondbrain import Plugin, capability

def helper(s, name):                   # the SDK under another name: the floor can't see this call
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
    with pytest.raises(Denied) as err:                           # unattended: floor-rooted chain
        box.call("cleaner.tidy", ["/tmp/x"])
    assert err.value.code == "unattended"
    assert box.call("cleaner.tidy_politely", ["/tmp/x"]) == "not allowed: unattended"
    guarded.ask.answers = ["no"]
    with pytest.raises(Denied) as err:
        box.call("cleaner.tidy", ["/tmp/x"], chain=Chain("user"))
    assert err.value.code == "refused" and guarded.danger.deleted == []


def test_waiting_for_the_user_does_not_count_against_the_timeout(guarded):
    guarded.ask.answers, guarded.ask.delay = ["once"], 1.0
    box = open_(guarded, plugin("cleaner", CLEANER, tree="workspace"))
    assert box.call("cleaner.tidy", ["/tmp/x"], chain=Chain("user"), timeout=0.5) == "deleted /tmp/x"


# --- calling back in ----------------------------------------------------------------

PING = '''
from secondbrain import Plugin, capability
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
from secondbrain import Plugin, capability
class Pong(Plugin):
    name = "pong"
    @capability("pong")
    def back(self, sdk, n: int) -> int:
        return sdk.ping.again(n) + 1
'''


@pytest.mark.parametrize("where", WHERE)
def test_a_to_b_to_a_does_not_deadlock(dispatcher, where):
    ping = open_(dispatcher, plugin("ping", PING), where)
    open_(dispatcher, plugin("pong", PONG), where)
    assert ping.call("ping.start", [4], timeout=10) == 41


# --- scripts ------------------------------------------------------------------------

def test_a_script_runs_in_a_fresh_process(dispatcher, logfile):
    script = paths.WORKSPACE.path / "scripts" / "double.py"
    script.parent.mkdir(parents=True, exist_ok=True)
    script.write_text("from platform import os\n\ndef main(sdk, n=1):\n    sdk.log.info(f'doubling {n}')\n    return {'pid': os.getpid(), 'n': n * 2}\n")
    policy.remember("code", ["platform"])                           # the test's stand-in for a foreign library
    first = run_script(script, dispatcher, kwargs={"n": 21})
    second = run_script(script, dispatcher, kwargs={"n": 1})
    assert first["n"] == 42 and second["n"] == 2 and first["pid"] != second["pid"] != os.getpid()
    assert "script.double: doubling 21" in log_lines(logfile, "script.double")
    assert not [n for n in dispatcher.boxes if n.startswith("script:")]      # nothing left running


def test_a_script_needs_its_entry_function(dispatcher):
    script = paths.WORKSPACE.path / "scripts" / "x.py"
    script.parent.mkdir(parents=True, exist_ok=True)
    script.write_text("def helper(x):\n    return x\n")
    with pytest.raises(Failed, match="has no function 'main"):
        run_script(script, dispatcher)
