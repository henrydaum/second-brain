"""Containment edge cases: a crash, a hang or a flood fails the call, never the floor.

Tenet 5 (a crash or an overrun fails the call, not the floor), for both kinds of box.
"""
import time

import pytest

from floor import paths
from floor.boxes import open_plugin
from floor.dispatch import Dispatcher
from floor.policy import Chain
from secondbrain import Failed
from test_boxes import plugin


@pytest.fixture
def d(logfile):
    d = Dispatcher()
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
    def ok(self, sdk) -> str:
        return "ok"
'''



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
    with pytest.raises(Failed) as err:                                  # 3 s of calls against a 1.5 s clock
        run_script(script, d, timeout=1.5)
    assert err.value.code == "timeout"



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
    monkeypatch.setattr(floor.boxes, "MAX_CALLS", 2)
    results = []

    def one():
        try:
            results.append(box.call("sleeper.nap", [1.0]))
        except Failed as e:
            results.append(e.code)
    threads = [threading.Thread(target=one) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(map(str, results)) == ["1.0", "1.0", "busy"]
    assert not box.dead and box.call("sleeper.nap", [0]) == 0          # the box lives on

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

