"""Streams deliver what is ready, and closing never waits for a busy body.

Tenet 5: generators become streams (items before an error or an uncrossable item still arrive;
closing a stream runs its finally without waiting on it). Tenet 3: a stream's later calls still
run as part of the reader's chain.
"""
import time

import pytest

from conftest import log_lines
from floor.boxes import open_plugin
from floor.dispatch import Dispatcher
from floor.policy import Chain
from secondbrain import Failed
from secondbrain.box import Owned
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
            time.sleep(2)                                    # the body is busy when the reader lets go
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



def test_the_first_item_of_a_slow_stream_arrives_at_once(d):
    open_plugin(plugin("source", SOURCE), d, where="process")
    reader = open_plugin(plugin("reader", READER), d, where="inline")
    assert reader.call("reader.first_of_slow") < 0.5                   # 20 items 50 ms apart: not ~1 s


@pytest.mark.parametrize("where", WHERE)
def test_closing_a_busy_stream_does_not_wait_for_its_body(d, logfile, where):
    open_plugin(plugin("source", SOURCE), d, where=where)
    reader = open_plugin(plugin("reader", READER), d, where=where)
    start = time.monotonic()
    assert reader.call("reader.one_of_busy") == 1
    assert time.monotonic() - start < 1.5                              # the close came back while the body slept 2 s
    deadline = time.monotonic() + 8
    while time.monotonic() < deadline and "plugin.source: busy stream closed" not in log_lines(logfile, "plugin.source"):
        time.sleep(0.05)
    assert "plugin.source: busy stream closed" in log_lines(logfile, "plugin.source")   # its finally ran after


def test_an_item_that_cannot_cross_fails_the_stream_after_the_items_before_it(d):
    box = open_plugin(plugin("source", SOURCE), d, where="process")
    handle = box.call("source.uncrossable")
    assert d.dispatch(Chain("floor"), "stream.next", [handle], {"max_items": 64}) == {"items": [1, 2], "done": False}
    with pytest.raises(Failed) as err:
        d.dispatch(Chain("floor"), "stream.next", [handle], {"max_items": 64})
    assert err.value.code == "not_crossable"


def test_a_streams_later_calls_still_run_as_the_readers_chain(guarded):
    open_plugin(plugin("source", SOURCE, tree="workspace"), guarded, where="process")
    reader = open_plugin(plugin("reader", READER, tree="workspace"), guarded, where="process")
    guarded.ask.answers = ["once"]
    assert reader.call("reader.later", chain=Chain("user")) == ["first", "deleted /tmp/later"]
    assert [str(q.chain) for q in guarded.ask.asked] == ["user → reader → source"]


def test_an_owned_stream_runs_only_when_read_delivers_errors_in_order_and_closes_once():
    ran, closed = [], []

    def gen():
        ran.append(True)
        try:
            yield 1
            yield 2
            raise ValueError("after two")
        finally:
            closed.append(True)
    owned = Owned()
    unread = owned.export(gen())
    owned.release(unread.token)
    assert ran == []                                                   # closing an unread stream runs nothing
    h = owned.export(gen())
    assert owned.next(h.token, 1) == {"items": [1], "done": False}
    assert owned.next(h.token, 64)["items"] == [2]
    with pytest.raises(ValueError, match="after two"):
        owned.next(h.token, 64)
    assert closed == [True]
    owned.release(h.token)
    owned.release(h.token)                                             # closing twice is harmless
    with pytest.raises(Failed) as err:
        owned.next(h.token, 64)
    assert err.value.code == "unknown_handle"
