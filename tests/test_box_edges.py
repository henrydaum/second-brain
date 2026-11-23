"""Edge cases the verifiers found, pinned so they stay fixed."""
import os
import time

import pytest

from conftest import log_lines
from floor import paths
from floor.syscalls.log import Log
from floor.boxes import ProcessBox, open_plugin
from floor.dispatch import Dispatcher
from floor.handles import Handles
from floor.policy import Chain
from secondbrain import Denied, Failed, manifest, wire
from secondbrain.manifest import ManifestError
from test_boxes import WHERE, Asker, Danger, plugin


@pytest.fixture
def d(logfile):
    d = Dispatcher()
    yield d
    for box in list(d.boxes.values()):
        box.stop()


@pytest.fixture
def guarded(logfile):
    danger, ask = Danger(), Asker()
    d = Dispatcher(answerer=ask, syscall_objects=(Log(), danger))
    d.danger, d.ask = danger, ask
    yield d
    for box in list(d.boxes.values()):
        box.stop()


EDGY = '''
from platform import os, sys   # untrusted code can reach anything; the validator can't follow 'platform'
from secondbrain import Plugin, capability

class Edgy(Plugin):
    name = "edgy"

    @capability("edgy")
    def crash(self, sdk) -> None:
        sys.stderr.write("about to fall over\\n")
        sys.stderr.flush()
        os._exit(3)

    @capability("edgy")
    def surrogate(self, sdk) -> str:
        return "bad \\udc80 text"

    @capability("edgy")
    def ok(self, sdk) -> str:
        return "ok"
'''


def test_symlinked_plugin_files_are_refused(tmp_path):
    real = tmp_path / "real.py"
    real.write_text("from secondbrain import Plugin\nclass P(Plugin):\n    name = 'p'\n")
    folder = tmp_path / "p"
    folder.mkdir()
    (folder / "plugin.py").symlink_to(real)
    with pytest.raises(ManifestError, match="may not be symlinks"):
        manifest.read(folder)


def test_a_crashed_box_steps_aside_and_says_why(d):
    box = open_plugin(plugin("edgy", EDGY), d, where="process")         # bundled code runs inline unless told otherwise
    with pytest.raises(Failed) as err:
        box.call("edgy.crash")
    assert err.value.code == "box_exited"
    assert "exited with code 3" in err.value.error and "about to fall over" in err.value.error
    assert "edgy" not in d.providers                                     # callers now hear 'unavailable'
    with pytest.raises(Failed) as err:
        d.dispatch(Chain("floor"), "edgy.ok", [], {})
    assert err.value.code == "unavailable"
    again = open_plugin(plugin("edgy", EDGY), d, where="process")       # and it can be opened again
    assert again.call("edgy.ok") == "ok"


def test_text_that_cannot_be_encoded_is_refused_not_hung(d):
    box = open_plugin(plugin("edgy", EDGY), d, where="process")
    with pytest.raises(Failed) as err:
        box.call("edgy.surrogate", timeout=10)
    assert err.value.code == "not_crossable"
    with pytest.raises(Failed):
        wire.roundtrip("\udc80")


def test_a_hanging_on_load_times_out(d, monkeypatch):
    import floor.boxes
    monkeypatch.setattr(floor.boxes, "LOAD_TIMEOUT", 0.5)
    m = plugin("stuck", "import time\nfrom secondbrain import Plugin\nclass S(Plugin):\n    name = 'stuck'\n"
                        "    timeout = 1\n    def on_load(self, sdk):\n        time.sleep(60)\n")
    start = time.monotonic()
    with pytest.raises(Failed) as err:
        open_plugin(m, d)
    assert err.value.code == "timeout" and time.monotonic() - start < 10
    assert "stuck" not in d.boxes


def test_on_load_may_take_the_plugins_own_timeout(d, monkeypatch):
    """on_load gets LOAD_TIMEOUT or the plugin's own 'timeout', whichever is longer."""
    import floor.boxes
    monkeypatch.setattr(floor.boxes, "LOAD_TIMEOUT", 1.0)
    source = ("import time\nfrom secondbrain import Plugin\nclass S(Plugin):\n    name = 'patient'\n"
              "    timeout = 2\n    def on_load(self, sdk):\n        time.sleep(%s)\n")
    assert open_plugin(plugin("patient", source % 1.5), d).timeout == 2       # longer than LOAD_TIMEOUT: allowed
    d.boxes["patient"].stop()
    with pytest.raises(Failed) as err:
        open_plugin(plugin("patient", source % 3), d)                        # longer than its own timeout: not
    assert err.value.code == "timeout" and "patient" not in d.boxes


INLINE_ODD = '''
import time
from secondbrain import Plugin, capability

class Odd(Plugin):
    name = "odd"

    def on_unload(self, sdk):
        time.sleep(60)

    @capability("odd")
    def leave(self, sdk) -> None:
        raise SystemExit(1)
'''


def test_inline_system_exit_and_hanging_unload_are_contained(d, monkeypatch):
    import floor.boxes
    monkeypatch.setattr(floor.boxes, "STOP_GRACE", 0.5)
    box = open_plugin(plugin("odd", INLINE_ODD), d)
    assert box.where == "inline"
    with pytest.raises(Failed, match="SystemExit"):
        box.call("odd.leave")
    start = time.monotonic()
    box.stop()
    assert time.monotonic() - start < 5 and box.dead


STREAMER = '''
from secondbrain import Plugin, capability

class Streamer(Plugin):
    name = "streamer"

    @capability("streamer")
    def risky(self, sdk):
        yield 1
        yield 2
        raise ValueError("went wrong after two")

    @capability("streamer")
    def guarded(self, sdk):
        yield sdk.danger.delete("/tmp/s")

    @capability("streamer")
    def bundle(self, sdk):
        return {"numbers": self.count(sdk, 3)}

    def count(self, sdk, n):
        for i in range(n):
            yield i
'''

READER = '''
from secondbrain import Plugin, capability

class Reader(Plugin):
    name = "reader"

    @capability("reader")
    def collect(self, sdk) -> dict:
        got = []
        try:
            for x in sdk.streamer.risky():
                got.append(x)
        except sdk.Failed as exc:
            return {"got": got, "error": exc.error}
        return {"got": got}

    @capability("reader")
    def nested(self, sdk) -> list:
        return list(sdk.streamer.bundle()["numbers"])

    @capability("reader")
    def guarded(self, sdk) -> list:
        return list(sdk.streamer.guarded())
'''


@pytest.mark.parametrize("where", WHERE)
def test_stream_items_before_an_error_arrive(d, where):
    open_plugin(plugin("streamer", STREAMER), d, where=where)
    reader = open_plugin(plugin("reader", READER), d, where=where)
    out = reader.call("reader.collect")
    assert out["got"] == [1, 2] and "went wrong after two" in out["error"]
    assert reader.call("reader.nested") == [0, 1, 2]                  # a stream inside a returned dict


def test_a_stream_runs_as_part_of_the_callers_chain(guarded):
    open_plugin(plugin("streamer", STREAMER, tree="workspace"), guarded)
    reader = open_plugin(plugin("reader", READER, tree="workspace"), guarded)
    guarded.ask.answers = ["once"]
    assert reader.call("reader.guarded", chain=Chain("user")) == ["deleted /tmp/s"]
    assert [str(q.chain) for q in guarded.ask.asked] == ["user → reader → streamer"]


SLOW = '''
import time
from secondbrain import Plugin, capability
class Slow(Plugin):
    name = "slow"
    @capability("slow")
    def wait(self, sdk, seconds: float) -> str:
        time.sleep(seconds)
        return "done"
'''


def test_a_scripts_timeout_includes_the_plugins_it_calls(d):
    open_plugin(plugin("slow", SLOW), d, where="process")
    script = paths.BUNDLED.path / "scripts" / "patient.py"
    script.parent.mkdir(parents=True, exist_ok=True)
    script.write_text("def main(sdk):\n    for _ in range(3):\n        sdk.slow.wait(1)\n    return 'finished'\n")
    from floor.boxes import run_script
    start = time.monotonic()
    with pytest.raises(Failed) as err:
        run_script(script, d, timeout=1.5)
    assert err.value.code == "timeout" and time.monotonic() - start < 3


def test_handles_per_owner_are_limited(d, monkeypatch):
    monkeypatch.setattr(Handles, "LIMIT", 3)
    box = open_plugin(plugin("streamer", STREAMER), d, where="process")
    for _ in range(3):
        box.call("streamer.risky")
    with pytest.raises(Failed) as err:
        box.call("streamer.risky")
    assert err.value.code == "too_many_handles"


def test_a_process_box_leaves_no_temp_folder(d):
    box = open_plugin(plugin("edgy", EDGY), d, where="process")
    assert isinstance(box, ProcessBox) and box.cwd.is_dir()
    box.stop()
    assert not box.cwd.exists()


def test_discovery_reports_the_validator(data_dir):
    from floor import discovery
    folder = paths.WORKSPACE.path / "plugins"
    folder.mkdir(parents=True)
    (folder / "ev.py").write_text("from secondbrain import Plugin\nclass P(Plugin):\n    name = 'ev'\n"
                                  "    def on_load(self, sdk):\n        eval('1')\n")
    (folder / "osy.py").write_text("import os\nfrom secondbrain import Plugin\nclass P(Plugin):\n    name = 'osy'\n")
    (folder / "sq.py").write_text("import sqlite3\nfrom secondbrain import Plugin\nclass P(Plugin):\n    name = 'sq'\n")
    found = discovery.discover(paths.dirs("plugins"))
    assert list(found.plugins) == ["sq"]
    errors = sorted(map(str, found.errors))
    assert "eval()" in errors[0] and "imports 'os'" in errors[1] and "sdk.fs" in errors[1]
    assert "imports 'sqlite3'" in found.warnings["sq"][0]


SLEEPER = '''
import time
from secondbrain import Plugin, capability

class Sleeper(Plugin):
    name = "sleeper"
    memory_mb = 256

    @capability("sleeper")
    def nap(self, sdk, seconds: float) -> float:
        time.sleep(seconds)
        return seconds
'''


def test_too_many_calls_at_once_are_refused_as_busy_not_fatal(d, monkeypatch):
    import threading
    import floor.boxes
    box = open_plugin(plugin("sleeper", SLEEPER, tree="workspace"), d)
    monkeypatch.setattr(floor.boxes, "MAX_CALLS", 400)             # let the child itself run out of threads
    results = []
    def one():
        try:
            results.append(box.call("sleeper.nap", [0.5]))
        except Failed as e:
            results.append(e.code)
    threads = [threading.Thread(target=one) for _ in range(150)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print("first round:", results.count(0.5), "done,", results.count("busy"), "busy")
    assert "box_exited" not in results and not box.dead                  # the box lives on
    assert results.count(0.5) > 0 and set(results) <= {0.5, "busy"}
    monkeypatch.setattr(floor.boxes, "MAX_CALLS", 2)              # the floor's own cap
    threads = [threading.Thread(target=one) for _ in range(3)]
    results.clear()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(map(str, results)) == ["0.5", "0.5", "busy"]
    assert box.call("sleeper.nap", [0]) == 0


def test_an_inline_plugin_is_held_to_its_timeout_too(d):
    box = open_plugin(plugin("dawdler", '''
import time
from secondbrain import Plugin, capability

class Dawdler(Plugin):
    name = "dawdler"
    timeout = 1

    @capability("dawdler")
    def nap(self, sdk, seconds: float) -> float:
        time.sleep(seconds)
        return seconds
''', tree="bundled"), d)
    assert box.where == "inline"
    assert d.dispatch(Chain("user"), "dawdler.nap", [0.1], {}) == 0.1
    with pytest.raises(Failed) as err:
        d.dispatch(Chain("user"), "dawdler.nap", [3], {})
    assert err.value.code == "timeout"


def test_an_inline_plugins_clock_pauses_while_the_person_is_asked(logfile):
    """Waiting for an answer does not count against an inline plugin's timeout,
    just as it does not for a process box."""
    danger, ask = Danger(), Asker("once", delay=3.0)
    d = Dispatcher(answerer=ask, syscall_objects=(Log(), danger))
    box = open_plugin(plugin("risky", '''
from secondbrain import Plugin, capability

class Risky(Plugin):
    name = "risky"
    timeout = 2

    @capability("risky")
    def go(self, sdk) -> str:
        return sdk.danger.delete("the archive")
''', tree="bundled"), d)
    try:
        assert box.where == "inline"
        start = time.monotonic()
        assert d.dispatch(Chain("user"), "risky.go", [], {}) == "deleted the archive"
        assert time.monotonic() - start >= 3 and danger.deleted == [("risky", "the archive")]
    finally:
        box.stop()
