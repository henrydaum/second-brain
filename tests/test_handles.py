"""Handles and streams: live objects stay with their owner; references cross."""
import pytest

from conftest import log_lines
from floor.boxes import open_plugin
from floor.dispatch import Dispatcher
from floor.policy import Chain
from secondbrain import Failed, Handle
from test_boxes import WHERE, plugin

OWNER = '''
from secondbrain import Plugin, capability, handle

class Doc:
    def __init__(self, text):
        self.text = text
        self.closed = False
    def close(self):
        self.closed = True

class Docs(Plugin):
    name = "docs"

    @capability("docs")
    def open(self, sdk, text: str):
        return handle(Doc(text))

    @capability("docs")
    def length(self, sdk, doc) -> int:
        return len(doc.text)

    @capability("docs")
    def words(self, sdk, doc):
        try:
            for i, w in enumerate(doc.text.split()):
                yield {"i": i, "word": w}
        finally:
            sdk.log.info("words stream closed")

    @capability("docs")
    def count(self, sdk, n: int):
        for i in range(n):
            yield i
'''

USER = '''
from secondbrain import Plugin, capability

class Reader(Plugin):
    name = "reader"

    @capability("reader")
    def length_of(self, sdk, text: str) -> int:
        doc = sdk.docs.open(text)
        return sdk.docs.length(doc)

    @capability("reader")
    def all_numbers(self, sdk, n: int) -> list:
        return list(sdk.docs.count(n))

    @capability("reader")
    def first_words(self, sdk, text: str, k: int) -> list:
        out = []
        for item in sdk.docs.words(sdk.docs.open(text)):
            out.append(item["word"])
            if len(out) == k:
                break
        return out

    @capability("reader")
    def keep(self, sdk, text: str):
        return sdk.docs.open(text)

    @capability("reader")
    def use(self, sdk, doc) -> int:
        return sdk.docs.length(doc)

    @capability("reader")
    def start_stream(self, sdk, text: str) -> str:
        self.held = iter(sdk.docs.words(sdk.docs.open(text)))
        return next(self.held)["word"]
'''

THIRD = '''
from secondbrain import Plugin, capability

class Relay(Plugin):
    name = "relay"

    @capability("relay")
    def measure(self, sdk, doc) -> int:
        return sdk.docs.length(doc)
'''


@pytest.fixture
def d(logfile):
    d = Dispatcher()
    yield d
    for box in list(d.boxes.values()):
        box.stop()


@pytest.mark.parametrize("a", WHERE)
@pytest.mark.parametrize("b", WHERE)
def test_handle_goes_back_to_its_owner(d, a, b):
    open_plugin(plugin("docs", OWNER), d, where=a)
    reader = open_plugin(plugin("reader", USER), d, where=b)
    assert reader.call("reader.length_of", ["hello world"]) == 11


@pytest.mark.parametrize("a", WHERE)
@pytest.mark.parametrize("b", WHERE)
def test_streams_arrive_in_order_across_batches(d, a, b):
    open_plugin(plugin("docs", OWNER), d, where=a)
    reader = open_plugin(plugin("reader", USER), d, where=b)
    assert reader.call("reader.all_numbers", [150]) == list(range(150))


@pytest.mark.parametrize("where", WHERE)
def test_stopping_early_closes_the_providers_stream(d, logfile, where):
    open_plugin(plugin("docs", OWNER), d, where=where)
    reader = open_plugin(plugin("reader", USER), d, where=where)
    assert reader.call("reader.first_words", ["a b c d e f", 2]) == ["a", "b"]
    assert "plugin.docs: words stream closed" in log_lines(logfile, "plugin.docs")


@pytest.mark.parametrize("where", WHERE)
def test_a_handle_can_be_passed_on(d, where):
    open_plugin(plugin("docs", OWNER), d, where=where)
    reader = open_plugin(plugin("reader", USER), d, where=where)
    relay = open_plugin(plugin("relay", THIRD), d, where=where)
    doc = reader.call("reader.keep", ["four"])          # the floor, as caller, now holds it
    assert isinstance(doc, Handle) and not doc.token.startswith("local:")
    assert relay.call("relay.measure", [doc]) == 4     # floor -> relay -> docs
    assert reader.call("reader.use", [doc]) == 4


@pytest.mark.parametrize("where", WHERE)
def test_made_up_handles_are_refused(d, where):
    open_plugin(plugin("docs", OWNER), d, where=where)
    reader = open_plugin(plugin("reader", USER), d, where=where)
    for fake in (Handle("local:1"), Handle("guessed-token")):
        with pytest.raises(Failed) as err:
            reader.call("reader.use", [fake])
        assert err.value.code == "unknown_handle"


@pytest.mark.parametrize("where", WHERE)
def test_handles_die_with_their_owner(d, where):
    docs = open_plugin(plugin("docs", OWNER), d, where=where)
    reader = open_plugin(plugin("reader", USER), d, where=where)
    doc = reader.call("reader.keep", ["x"])
    docs.stop()
    with pytest.raises(Failed) as err:
        reader.call("reader.use", [doc])
    assert err.value.code in ("unknown_handle", "unavailable")


@pytest.mark.parametrize("where", WHERE)
def test_a_stopped_holders_streams_are_closed(d, logfile, where):
    open_plugin(plugin("docs", OWNER), d, where=where)
    reader = open_plugin(plugin("reader", USER), d, where=where)
    assert reader.call("reader.start_stream", ["one two three"]) == "one"
    reader.stop()
    assert "plugin.docs: words stream closed" in log_lines(logfile, "plugin.docs")


STALLS = '''
import time
from secondbrain import Plugin, capability

class Stalls(Plugin):
    name = "stalls"
    timeout = 1

    @capability("stalls")
    def ticks(self, sdk):
        yield 1
        time.sleep(10)                                   # hangs half way through the stream
        yield 2
'''

TICKS = '''
from secondbrain import Plugin, capability

class Counter(Plugin):
    name = "counter"

    @capability("counter")
    def read_all(self, sdk) -> list:
        return list(sdk.stalls.ticks())
'''


@pytest.mark.parametrize("where", WHERE)
def test_a_stream_that_hangs_is_cut_off_at_its_providers_timeout(d, where):
    open_plugin(plugin("stalls", STALLS), d, where=where)
    counter = open_plugin(plugin("counter", TICKS), d, where=where)
    with pytest.raises(Failed) as err:
        counter.call("counter.read_all")
    assert err.value.code == "timeout"
