"""timers: a plugin's periodic calls to its own methods (kernel/syscalls/timers.py).

Tenet 10 (timers): a timer runs your own methods only (by name, private ones included), and only you
can see or cancel it. Tenet 3/4: a tick is the plugin's own work, its calls asked or refused like any.
Timers end with their plugin and with the kernel.
"""
import threading
import time

import pytest

from kernel import paths
from kernel.boxes import open_plugin
from kernel.dispatch import Dispatcher
from kernel.security import Chain
from kernel.syscalls import standard
from kernel.syscalls import timers as timers_module
from kernel import Failed
from test_boxes import Asker, Danger, plugin

TICKER = '''
import time
from kernel import Plugin, capability

class Ticker(Plugin):
    name = "ticker"

    def on_load(self, sdk):
        self.seen = []

    @capability("ticker")
    def start(self, sdk, seconds: float = 1, method: str = "ticker.tick", args: dict = None) -> str:
        return sdk.timers.every(seconds, method, args)

    @capability("ticker")
    def cancel(self, sdk, id: str) -> bool:
        return sdk.timers.cancel(id)

    @capability("ticker")
    def timers(self, sdk) -> list:
        return sdk.timers.list()

    @capability("ticker")
    def tick(self, sdk, tag: str = "tick", hold: float = 0) -> None:
        self.seen.append(tag)
        time.sleep(hold)

    def _quiet(self, sdk) -> None:
        self.seen.append("private")

    @capability("ticker")
    def ticks(self, sdk) -> list:
        return list(self.seen)

    @capability("ticker")
    def boom(self, sdk) -> None:
        raise ValueError("kaboom")

    @capability("ticker")
    def risky(self, sdk) -> str:
        return sdk.danger.delete("the archive")
'''

OTHER = '''
from kernel import Plugin, capability

class Other(Plugin):
    name = "other"

    @capability("other")
    def cancel(self, sdk, id: str) -> bool:
        return sdk.timers.cancel(id)

    @capability("other")
    def timers(self, sdk) -> list:
        return sdk.timers.list()
'''


@pytest.fixture
def fast(monkeypatch):
    """Periods under a second, so the tests are quick."""
    monkeypatch.setattr(timers_module, "MIN_SECONDS", 0.05)


@pytest.fixture
def d(data_dir, fast):
    paths.ensure_layout()
    danger = Danger()
    d = Dispatcher(syscall_objects=(*standard(), danger))
    d.danger = danger
    yield d
    d.close()


def timers_of(d):
    return next(o for o in d.syscall_objects if o.name == "timers")


def call(d, method, *args, **kwargs):
    return d.dispatch(Chain("user"), method, list(args), kwargs)


def waits_for(check, seconds=5.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if check():
            return True
        time.sleep(0.02)
    return False



# --- every / cancel / list ---------------------------------------------------------------

def test_every_list_cancel(d):
    open_plugin(plugin("ticker", TICKER), d)
    tid = call(d, "ticker.start", 0.1, "ticker.tick", {"tag": "a"})
    (entry,) = call(d, "ticker.timers")
    assert (entry["id"], entry["method"], entry["args"]) == (tid, "ticker.tick", {"tag": "a"})
    assert waits_for(lambda: len(call(d, "ticker.ticks")) >= 2)
    assert call(d, "ticker.ticks")[:2] == ["a", "a"]                   # with its args
    assert call(d, "ticker.cancel", tid) is True and call(d, "ticker.timers") == []
    seen = len(call(d, "ticker.ticks"))
    time.sleep(0.5)
    assert len(call(d, "ticker.ticks")) <= seen + 1                    # cancelled: no more ticks (one may be under way)
    with pytest.raises(Failed) as err:
        call(d, "ticker.cancel", tid)
    assert err.value.code == "not_found"


def test_timers_run_your_own_methods_only(d):
    open_plugin(plugin("ticker", TICKER), d)
    open_plugin(plugin("other", OTHER), d)
    for method in ("fs.read", "other.timers", "ticker.nothing", "__init__"):
        with pytest.raises(Failed) as err:
            call(d, "ticker.start", 1, method)
        assert err.value.code == "invalid_argument", method
    with pytest.raises(Failed) as err:                                  # the kernel itself has none
        d.dispatch(Chain("kernel"), "timers.every", [1, "ticker.tick"], {})
    assert err.value.code == "invalid_argument"
    call(d, "ticker.start", 0.1, "_quiet")                              # a private method of its own: no capability needed
    assert waits_for(lambda: "private" in call(d, "ticker.ticks"))
    call(d, "ticker.start", 0.1, "_missing")                            # a name it does not have: each tick says so
    assert waits_for(lambda: "_missing" in (call(d, "ticker.timers")[-1]["last_error"] or ""))
    tid = call(d, "ticker.start", 1)
    with pytest.raises(Failed) as err:                                  # someone else's looks like no one's
        call(d, "other.cancel", tid)
    assert err.value.code == "not_found"
    assert call(d, "other.timers") == [] and len(call(d, "ticker.timers")) == 3


def test_a_tick_is_the_plugins_own_work(d):
    """A tick is a call into the plugin that nobody started: chain root 'plugin';
    what it does may ask the person when someone is there, and is refused
    'unattended' when nobody is."""
    open_plugin(plugin("ticker", TICKER), d)
    call(d, "ticker.start", 0.1, "ticker.risky")
    assert waits_for(lambda: call(d, "ticker.timers")[0]["last_error"])
    assert d.danger.deleted == [] and call(d, "ticker.timers")[0]["runs"] >= 1   # refused, kept, and the timer goes on
    asker = Asker(*["once"] * 50)
    d.dialogs.add(asker)
    assert waits_for(lambda: d.danger.deleted)
    assert d.danger.deleted[0] == ("ticker", "the archive")
    assert str(asker.asked[0].chain) == "plugin → ticker"
    assert waits_for(lambda: call(d, "ticker.timers")[0]["last_error"] is None)


def test_timers_end_with_their_plugin_and_with_the_kernel(d):
    box = open_plugin(plugin("ticker", TICKER), d)
    call(d, "ticker.start", 0.1, "ticker.tick", {"hold": 1.0})
    call(d, "ticker.start", 1000)
    assert waits_for(lambda: call(d, "ticker.ticks"))                   # a tick is under way, for a second
    began = time.monotonic()
    box.stop()
    assert time.monotonic() - began > 0.5                               # stopping waited for it, as for any call in flight
    assert timers_of(d)._timers.of() == []
    again = open_plugin(plugin("ticker", TICKER), d, where="process")   # a fresh start has none
    assert call(d, "ticker.timers") == []
    call(d, "ticker.start", 0.1)
    again.proc.kill()                                                   # a dead plugin loses its timers
    assert waits_for(lambda: again.dead)
    assert timers_of(d)._timers.of() == []
    open_plugin(plugin("ticker", TICKER), d)
    call(d, "ticker.start", 1000)
    d.close()
    assert waits_for(lambda: not [t for t in threading.enumerate() if t.name.startswith("timer-")])
