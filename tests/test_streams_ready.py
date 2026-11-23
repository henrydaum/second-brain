"""Streams deliver what is ready: a slow generator's first item arrives at once,
a fast one still moves in batches, and closing never waits for a body that is busy."""
import threading
import time

import pytest

from conftest import log_lines
from floor.boxes import open_plugin
from floor.dispatch import Dispatcher
from floor.policy import Chain
from secondbrain import Failed
from secondbrain.box import Owned
from secondbrain.sdk import Stream
from test_boxes import WHERE, Asker, Danger, plugin
from floor.syscalls.log import Log


@pytest.fixture
def d(logfile):
    d = Dispatcher(syscall_objects=(Log(),))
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


SOURCE = '''
import time
from secondbrain import Plugin, capability

class Source(Plugin):
    name = "source"

    @capability("source")
    def slow(self, sdk, n: int, pause: float):
        for i in range(n):
            time.sleep(pause)
            yield i

    @capability("source")
    def fast(self, sdk, n: int):
        yield from range(n)

    @capability("source")
    def busy(self, sdk):
        try:
            yield 1
            time.sleep(1.5)                                  # the body is busy when the reader lets go
            yield 2
        finally:
            sdk.log.info("busy stream closed")

    @capability("source")
    def uncrossable(self, sdk):
        yield 1
        yield 2
        yield object()                                       # cannot cross the box boundary
        yield 4

    @capability("source")
    def later(self, sdk):
        yield "first"
        yield sdk.danger.delete("/tmp/later")               # an approval after the first batch went out
'''

READER = '''
import time
from secondbrain import Plugin, capability

class Reader(Plugin):
    name = "reader"

    @capability("reader")
    def first_of_slow(self, sdk) -> float:
        start = time.monotonic()
        for _ in sdk.source.slow(20, 0.05):
            return time.monotonic() - start

    @capability("reader")
    def one_of_busy(self, sdk) -> int:
        for x in sdk.source.busy():
            return x

    @capability("reader")
    def later(self, sdk) -> list:
        return list(sdk.source.later())
'''


@pytest.mark.parametrize("where", WHERE)
def test_the_first_item_of_a_slow_stream_arrives_at_once(d, where):
    open_plugin(plugin("source", SOURCE), d, where=where)
    reader = open_plugin(plugin("reader", READER), d, where=where)
    assert reader.call("reader.first_of_slow") < 0.2                  # 20 items 50 ms apart: not ~1 s


@pytest.mark.parametrize("where", WHERE)
def test_a_fast_stream_still_moves_in_batches(d, where):
    box = open_plugin(plugin("source", SOURCE), d, where=where)
    handle = box.call("source.fast", [1000])
    calls, items, done = 0, [], False
    while not done:
        batch = d.handles.next(Chain("floor"), handle, Stream.BATCH)
        calls += 1
        items.extend(batch["items"])
        done = batch["done"]
    assert items == list(range(1000)) and calls <= 16


@pytest.mark.parametrize("where", WHERE)
def test_closing_a_busy_stream_does_not_wait_for_its_body(d, logfile, where):
    open_plugin(plugin("source", SOURCE), d, where=where)
    reader = open_plugin(plugin("reader", READER), d, where=where)
    start = time.monotonic()
    assert reader.call("reader.one_of_busy") == 1
    assert time.monotonic() - start < 1.0                              # the close came back while the body slept
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline and "plugin.source: busy stream closed" not in log_lines(logfile, "plugin.source"):
        time.sleep(0.05)
    assert "plugin.source: busy stream closed" in log_lines(logfile, "plugin.source")   # its finally ran after


@pytest.mark.parametrize("where", WHERE)
def test_closing_wakes_a_reader_waiting_on_another_thread(d, where):
    box = open_plugin(plugin("source", SOURCE), d, where=where)
    handle = box.call("source.busy")
    assert d.dispatch(Chain("floor"), "stream.next", [handle], {"max_items": 1}) == {"items": [1], "done": False}
    got = {}

    def read():
        start = time.monotonic()
        got["batch"] = d.dispatch(Chain("floor"), "stream.next", [handle], {"max_items": 1})
        got["took"] = time.monotonic() - start
    t = threading.Thread(target=read)
    t.start()
    time.sleep(0.3)                                                   # the reader is waiting on the busy body
    d.dispatch(Chain("floor"), "stream.close", [handle], {})
    t.join(5)
    assert got == {"batch": {"items": [], "done": True}, "took": pytest.approx(0.3, abs=0.25)}   # not after the body's 1.5 s


@pytest.mark.parametrize("where", WHERE)
def test_an_item_that_cannot_cross_fails_the_stream_after_the_items_before_it(d, where):
    box = open_plugin(plugin("source", SOURCE), d, where=where)
    handle = box.call("source.uncrossable")
    assert d.dispatch(Chain("floor"), "stream.next", [handle], {"max_items": 64}) == {"items": [1, 2], "done": False}
    with pytest.raises(Failed) as err:
        d.dispatch(Chain("floor"), "stream.next", [handle], {"max_items": 64})
    assert err.value.code == "not_crossable"


@pytest.mark.parametrize("where", WHERE)
def test_a_streams_later_calls_still_run_as_the_readers_chain(guarded, where):
    tree = "workspace" if where == "process" else "bundled"           # inline is only for the app's own code
    open_plugin(plugin("source", SOURCE, tree=tree), guarded, where=where)
    reader = open_plugin(plugin("reader", READER, tree=tree), guarded, where=where)
    guarded.ask.answers = ["once"]
    assert reader.call("reader.later", chain=Chain("user")) == ["first", "deleted /tmp/later"]
    assert [str(q.chain) for q in guarded.ask.asked] == ["user → reader → source"]


def test_closing_after_the_end_and_closing_twice_are_harmless():
    closed = []

    def gen():
        try:
            yield 1
        finally:
            closed.append(True)
    owned = Owned()
    h = owned.export(gen())
    assert owned.next(h.token, 64) == {"items": [1], "done": True}
    assert closed == [True]
    owned.release(h.token)
    owned.release(h.token)
    with pytest.raises(Failed) as err:
        owned.next(h.token, 64)
    assert err.value.code == "unknown_handle"


def test_an_error_is_delivered_after_the_items_before_it():
    def gen():
        yield 1
        yield 2
        raise ValueError("after two")
    owned = Owned()
    h = owned.export(gen())
    time.sleep(0.0)
    assert owned.next(h.token, 1) == {"items": [1], "done": False}
    assert owned.next(h.token, 64)["items"] == [2]
    with pytest.raises(ValueError, match="after two"):
        owned.next(h.token, 64)


def test_closing_an_unread_stream_runs_nothing():
    ran = []

    def gen():
        ran.append(True)
        yield 1
    owned = Owned()
    h = owned.export(gen())
    owned.release(h.token)
    assert ran == []
