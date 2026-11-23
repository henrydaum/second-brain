"""timers: a plugin's periodic calls to its own methods (floor/syscalls/timers.py)."""
import threading
import time

import pytest

from floor import paths
from floor.boxes import open_plugin
from floor.dispatch import Dispatcher
from floor.policy import Chain
from floor.syscalls import standard
from floor.syscalls import timers as timers_module
from secondbrain import Failed
from test_boxes import Asker, Danger, plugin

TICKER = '''
import time
from secondbrain import Plugin, capability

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
from secondbrain import Plugin, capability

class Other(Plugin):
    name = "other"

    @capability("other")
    def cancel(self, sdk, id: str) -> bool:
        return sdk.timers.cancel(id)

    @capability("other")
    def timers(self, sdk) -> list:
        return sdk.timers.list()
'''

SHOWER = '''
from secondbrain import Plugin, capability

class Shower(Plugin):
    name = "shower"

    @capability("shower")
    def start(self, sdk, method: str) -> str:
        return sdk.timers.every(1, method)

    @capability("shower", kind="dialog")
    def show(self, sdk, dialog):
        return None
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
    started = time.monotonic()
    tid = call(d, "ticker.start", 0.2, "ticker.tick", {"tag": "a"})
    assert isinstance(tid, str)
    (entry,) = call(d, "ticker.timers")
    assert entry == {"id": tid, "method": "ticker.tick", "seconds": 0.2, "args": {"tag": "a"}, "runs": 0,
                     "last_started": None, "last_error": None}
    assert call(d, "ticker.ticks") == []                               # the first run is after the period, not at once
    assert waits_for(lambda: len(call(d, "ticker.ticks")) >= 2)
    assert time.monotonic() - started >= 0.4 and call(d, "ticker.ticks")[:2] == ["a", "a"]   # with its args
    (entry,) = call(d, "ticker.timers")
    assert entry["runs"] >= 2 and entry["last_started"] > started - 1 and entry["last_error"] is None
    assert call(d, "ticker.cancel", tid) is True
    assert call(d, "ticker.timers") == []
    seen = len(call(d, "ticker.ticks"))
    time.sleep(0.5)
    assert len(call(d, "ticker.ticks")) == seen                        # cancelled: no more ticks
    with pytest.raises(Failed) as err:
        call(d, "ticker.cancel", tid)
    assert err.value.code == "not_found"


def test_timers_run_your_own_methods_only(d):
    open_plugin(plugin("ticker", TICKER), d)
    open_plugin(plugin("other", OTHER), d)
    for method in ("fs.read", "other.timers", "ticker.nothing", "tick", 7):
        with pytest.raises(Failed) as err:
            call(d, "ticker.start", 1, method)
        assert err.value.code == "invalid_argument" and "timers run your own methods" in str(err.value), method
    with pytest.raises(Failed) as err:                                  # the floor itself provides none
        d.dispatch(Chain("floor"), "timers.every", [1, "ticker.tick"], {})
    assert err.value.code == "invalid_argument" and "provides none" in str(err.value)
    open_plugin(plugin("shower", SHOWER), d)
    with pytest.raises(Failed) as err:                                  # its own, but only the floor may call it
        call(d, "shower.start", "shower.show")
    assert err.value.code == "closed" and "only the floor calls it" in str(err.value)
    tid = call(d, "ticker.start", 1)
    with pytest.raises(Failed) as err:                                  # someone else's looks like no one's
        call(d, "other.cancel", tid)
    assert err.value.code == "not_found"
    assert call(d, "other.timers") == [] and len(call(d, "ticker.timers")) == 1


def test_bad_arguments(d):
    open_plugin(plugin("ticker", TICKER), d)
    for seconds in (0, 0.01, 86401, -5, "60", True, None):
        with pytest.raises(Failed) as err:
            call(d, "ticker.start", seconds)
        assert err.value.code == "invalid_argument", seconds
    for args in (["a"], "a", 3):
        with pytest.raises(Failed) as err:
            call(d, "ticker.start", 1, "ticker.tick", args)
        assert err.value.code == "invalid_argument", args
    assert timers_module.MAX_SECONDS == 86400 and call(d, "ticker.start", 86400, "ticker.tick", None)


def test_the_limit(d):
    open_plugin(plugin("ticker", TICKER), d)
    for _ in range(timers_module.MAX_TIMERS):
        call(d, "ticker.start", 1000)
    with pytest.raises(Failed) as err:
        call(d, "ticker.start", 1000)
    assert err.value.code == "too_many"
    assert len(call(d, "ticker.timers")) == timers_module.MAX_TIMERS == 32


# --- ticks ------------------------------------------------------------------------------

def test_ticks_do_not_overlap(d):
    open_plugin(plugin("ticker", TICKER), d)
    call(d, "ticker.start", 0.1, "ticker.tick", {"hold": 0.6})
    time.sleep(0.95)                                                   # eight periods; the first tick holds six of them
    (entry,) = call(d, "ticker.timers")
    assert 1 <= entry["runs"] <= 2 and len(call(d, "ticker.ticks")) == entry["runs"]


def test_an_error_is_kept_and_the_timer_goes_on(d, logfile):
    from conftest import log_lines
    open_plugin(plugin("ticker", TICKER), d)
    tid = call(d, "ticker.start", 0.1, "ticker.boom")
    assert waits_for(lambda: call(d, "ticker.timers")[0]["runs"] >= 2)
    (entry,) = call(d, "ticker.timers")
    assert "kaboom" in entry["last_error"] and entry["runs"] >= 2
    assert any(f"timer {tid}: ticker.boom failed" in line and "kaboom" in line
               for line in log_lines(logfile, "floor.timers"))


def test_a_tick_is_the_plugins_own_work(d):
    """A tick runs through the dispatcher as a call from the plugin's own thread:
    chain root 'plugin'; it may ask the person when someone is there, and is
    refused 'unattended' when nobody is."""
    open_plugin(plugin("ticker", TICKER), d)
    call(d, "ticker.start", 0.1, "ticker.risky")
    assert waits_for(lambda: call(d, "ticker.timers")[0]["last_error"])
    assert "nobody was there" in call(d, "ticker.timers")[0]["last_error"] and d.danger.deleted == []
    asker = Asker(*["once"] * 50)
    d.dialogs.add(asker)
    assert waits_for(lambda: d.danger.deleted)
    assert d.danger.deleted[0] == ("ticker", "the archive")
    assert str(asker.asked[0].chain) == "plugin → ticker"
    assert waits_for(lambda: call(d, "ticker.timers")[0]["last_error"] is None)


def test_unloading_cancels_its_timers(d):
    box = open_plugin(plugin("ticker", TICKER), d)
    call(d, "ticker.start", 0.1)
    call(d, "ticker.start", 1000)
    assert len(timers_of(d)._timers) == 2
    box.stop()
    assert timers_of(d)._timers == {}
    again = open_plugin(plugin("ticker", TICKER), d)                    # a fresh start has none
    assert call(d, "ticker.timers") == []
    time.sleep(0.3)
    assert call(d, "ticker.ticks") == [] and again.dispatcher is d


def test_a_dead_plugin_loses_its_timers(d):
    box = open_plugin(plugin("ticker", TICKER), d, where="process")
    call(d, "ticker.start", 0.1)
    box.proc.kill()
    assert waits_for(lambda: box.dead)
    assert timers_of(d)._timers == {}


def test_the_scheduler_stops_with_the_floor(d):
    open_plugin(plugin("ticker", TICKER), d)
    call(d, "ticker.start", 1000)
    thread = timers_of(d)._thread
    assert thread.is_alive() and thread.daemon
    d.close()
    thread.join(2)
    assert not thread.is_alive() and timers_of(d)._timers == {}
    assert "timers" not in [t.name for t in threading.enumerate()]
