"""A stream's body runs only while its reader asks, on the reader's own call.

Tenet 5: generators become streams — one item per read and nothing ahead of the reader; a read
may wait as long as the stream is quiet; closing runs the body's finally, wakes a body that is
waiting (when_closed) and closes the streams that body was reading; items before an error or an
uncrossable item still arrive. Tenet 3: the body's SDK calls are part of the reader's chain.
"""
import threading
import time

import pytest

from conftest import log_lines
from floor.boxes import open_plugin
from floor.dispatch import Dispatcher
from floor.policy import Chain
from secondbrain import Failed, Handle
from secondbrain.box import Owned
from secondbrain.sdk import SDK, Stream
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
from threading import Event
from secondbrain import Plugin, capability, when_closed

class Source(Plugin):
    name = "source"
    timeout = 1                                              # for a call; a read of a stream has no limit

    def on_load(self, sdk):
        self.steps, self.closed = 0, 0

    @capability("source")
    def counted(self, sdk):
        try:
            while True:
                self.steps += 1
                sdk.log.info(f"step {self.steps}")           # an SDK call for every item
                yield self.steps
        finally:
            self.closed += 1

    @capability("source")
    def state(self, sdk) -> list:
        return [self.steps, self.closed]

    @capability("source")
    def quiet(self, sdk):
        yield 1
        time.sleep(1.5)                                      # longer than this plugin's timeout
        yield 2

    @capability("source")
    def waits(self, sdk):
        gone = Event()
        when_closed(gone.set)                                # the reader let go while we wait: stop waiting
        try:
            yield "first"
            gone.wait(30)
            yield "never read"
        finally:
            sdk.log.info("waits closed")

    @capability("source")
    def uncrossable(self, sdk):
        yield 1
        yield 2
        yield object()                                       # cannot cross the box boundary
        yield 4

    @capability("source")
    def later(self, sdk):
        yield "first"
        yield sdk.danger.delete("/tmp/later")               # an approval after the first item went out
'''

READER = '''
from secondbrain import Plugin, capability

class Reader(Plugin):
    name = "reader"

    @capability("reader")
    def take(self, sdk, k: int) -> list:
        seen = []
        for item in sdk.source.counted():
            seen.append([item, sdk.source.state()])
            if len(seen) == k:
                break
        return [seen, sdk.source.state()]

    @capability("reader")
    def quiet(self, sdk) -> list:
        return list(sdk.source.quiet())

    @capability("reader")
    def relay(self, sdk):
        for item in sdk.source.waits():
            yield item

    @capability("reader")
    def later(self, sdk) -> list:
        return list(sdk.source.later())
'''


def read(d, handle):
    return d.dispatch(Chain("floor"), "stream.next", [handle], {})


def blocked_read(d, handle):
    """Read the first item, then start a second read on a thread: it waits inside the stream's body."""
    assert read(d, handle) == {"items": ["first"], "done": False}
    got = {}

    def second():
        try:
            got.update(read(d, handle))
        except Failed as e:
            got["error"] = e.code
    thread = threading.Thread(target=second, daemon=True)
    thread.start()
    time.sleep(0.3)
    return thread, got


def closed_soon(logfile):
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline and "plugin.source: waits closed" not in log_lines(logfile, "plugin.source"):
        time.sleep(0.02)
    return "plugin.source: waits closed" in log_lines(logfile, "plugin.source")


@pytest.mark.parametrize("where", WHERE)
def test_the_body_runs_one_step_per_read_and_its_finally_runs_when_the_reader_stops(d, where):
    open_plugin(plugin("source", SOURCE), d, where=where)
    reader = open_plugin(plugin("reader", READER), d, where=where)
    seen, after = reader.call("reader.take", [3])
    assert seen == [[1, [1, 0]], [2, [2, 0]], [3, [3, 0]]]            # holding item k, the body has made k steps
    assert after == [3, 1]                                             # break: no step more, and the finally has run


@pytest.mark.parametrize("where", WHERE)
def test_a_read_waits_as_long_as_the_stream_is_quiet(d, where):
    source = open_plugin(plugin("source", SOURCE), d, where=where)
    reader = open_plugin(plugin("reader", READER), d, where="inline")
    assert reader.call("reader.quiet") == [1, 2]                       # 1.5 s of silence, past the provider's 1 s
    assert not source.dead


@pytest.mark.parametrize("where", WHERE)
def test_closing_wakes_a_waiting_body_and_a_second_read_meanwhile_is_refused(d, logfile, where):
    handle = open_plugin(plugin("source", SOURCE), d, where=where).call("source.waits")
    thread, got = blocked_read(d, handle)
    with pytest.raises(Failed) as err:
        read(d, handle)
    assert err.value.code == "in_use"
    d.dispatch(Chain("floor"), "stream.close", [handle], {})          # from another thread than the read
    thread.join(3)
    assert got == {"items": [], "done": True} and closed_soon(logfile)


@pytest.mark.parametrize("outer, inner", [("process", "inline"), ("inline", "process")])
def test_closing_a_stream_closes_the_stream_its_body_is_reading(d, logfile, outer, inner):
    open_plugin(plugin("source", SOURCE), d, where=inner)
    handle = open_plugin(plugin("reader", READER), d, where=outer).call("reader.relay")
    thread, got = blocked_read(d, handle)
    d.dispatch(Chain("floor"), "stream.close", [handle], {})
    thread.join(3)
    assert got == {"items": [], "done": True} and closed_soon(logfile)
    assert d.handles._entries == {}


@pytest.mark.parametrize("where", WHERE)
def test_a_stopping_provider_closes_its_streams_first(d, logfile, where):
    source = open_plugin(plugin("source", SOURCE), d, where=where)
    handle = source.call("source.waits")
    thread, got = blocked_read(d, handle)
    start = time.monotonic()
    source.stop()
    assert time.monotonic() - start < 3                               # it did not wait out the read
    assert closed_soon(logfile)                                       # the finally ran, with a working SDK
    thread.join(3)
    assert got == {"error": "unknown_handle"}                         # the read it cut: an error, not a clean end
    with pytest.raises(Failed) as err:
        read(d, handle)
    assert err.value.code == "unknown_handle"


def test_a_reader_refused_because_another_is_reading_does_not_close_the_stream():
    asked = []

    def transport(method, args, kwargs):
        asked.append(method)
        raise Failed("an earlier read is still under way", "in_use")
    with pytest.raises(Failed):
        list(Stream(SDK("second", transport), Handle("token", True)))
    assert asked == ["stream.next"]                                    # no stream.close: the first reader keeps it


def test_an_item_that_cannot_cross_fails_the_stream_after_the_items_before_it(d):
    box = open_plugin(plugin("source", SOURCE), d, where="process")
    handle = box.call("source.uncrossable")
    assert [read(d, handle), read(d, handle)] == [{"items": [1], "done": False}, {"items": [2], "done": False}]
    with pytest.raises(Failed) as err:
        read(d, handle)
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
    assert owned.next(h.token) == {"items": [1], "done": False}
    assert owned.next(h.token)["items"] == [2]
    with pytest.raises(ValueError, match="after two"):
        owned.next(h.token)
    assert closed == [True]
    owned.release(h.token)
    owned.release(h.token)                                             # closing twice is harmless
    with pytest.raises(Failed) as err:
        owned.next(h.token)
    assert err.value.code == "unknown_handle"
