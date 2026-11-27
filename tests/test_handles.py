"""Handles and streams: live objects stay with their owner; references cross.

Tenet 5: generators become streams and objects become handles owned by their maker, the same
whichever box each side is in; a handle is good only while its owner lives, and cannot be made up.
"""
import time

import pytest

from conftest import log_lines
from kernel.boxes import open_plugin
from kernel.dispatch import Dispatcher
from kernel.security import Chain
from kernel import Failed, Handle
from test_boxes import WHERE, plugin

OWNER = '''
from kernel import Plugin, capability, handle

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
import time

from kernel import Plugin, capability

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
    def drop_unread(self, sdk, n: int) -> int:
        for _ in range(n):
            sdk.docs.count(1)                      # a stream, dropped without a read
        for _ in range(100):                       # each is closed on a thread of its own: give them a moment
            try:
                return len(list(sdk.docs.count(1))) + n
            except sdk.Failed as exc:
                if exc.code != "too_many_handles":
                    raise
                time.sleep(0.05)
        raise sdk.Failed("the dropped streams were never given back", "too_many_handles")

    @capability("reader")
    def start_stream(self, sdk, text: str) -> str:
        self.held = iter(sdk.docs.words(sdk.docs.open(text)))
        return next(self.held)["word"]
'''

THIRD = '''
from kernel import Plugin, capability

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



@pytest.mark.parametrize("a, b", [("process", "inline"), ("inline", "process")])
def test_handles_and_streams_cross_between_boxes(d, logfile, a, b):
    open_plugin(plugin("docs", OWNER), d, where=a)
    reader = open_plugin(plugin("reader", USER), d, where=b)
    relay = open_plugin(plugin("relay", THIRD), d, where=b)
    assert reader.call("reader.length_of", ["hello world"]) == 11                 # the handle went back to its owner
    assert reader.call("reader.all_numbers", [150]) == list(range(150))         # in order
    doc = reader.call("reader.keep", ["four"])                                  # the kernel, as caller, now holds it
    assert isinstance(doc, Handle) and relay.call("relay.measure", [doc]) == 4  # and can pass it on
    assert reader.call("reader.first_words", ["a b c d e f", 2]) == ["a", "b"]
    assert "plugin.docs: words stream closed" in log_lines(logfile, "plugin.docs")  # stopping early closed it


def test_made_up_handles_are_refused_and_handles_die_with_their_owner(d):
    docs = open_plugin(plugin("docs", OWNER), d, where="process")
    reader = open_plugin(plugin("reader", USER), d, where="inline")
    for fake in (Handle("local:1"), Handle("guessed-token")):
        with pytest.raises(Failed) as err:
            reader.call("reader.use", [fake])
        assert err.value.code == "unknown_handle"
    doc = reader.call("reader.keep", ["x"])
    docs.stop()
    with pytest.raises(Failed) as err:
        reader.call("reader.use", [doc])
    assert err.value.code in ("unknown_handle", "unavailable")


def test_a_stream_dropped_unread_is_given_back(d):
    open_plugin(plugin("docs", OWNER), d, where="inline")
    reader = open_plugin(plugin("reader", USER), d, where="process")
    assert reader.call("reader.drop_unread", [1000]) == 1001      # one more than an owner may have out at once


@pytest.mark.parametrize("where", WHERE)
def test_a_stopped_holders_streams_are_closed(d, logfile, where):
    open_plugin(plugin("docs", OWNER), d, where=where)
    reader = open_plugin(plugin("reader", USER), d, where=where)
    assert reader.call("reader.start_stream", ["one two three"]) == "one"
    reader.stop()
    assert "plugin.docs: words stream closed" in log_lines(logfile, "plugin.docs")


def test_a_holder_that_dies_has_its_streams_closed_too(d, logfile):
    open_plugin(plugin("docs", OWNER), d, where="inline")
    reader = open_plugin(plugin("reader", USER), d, where="process")
    assert reader.call("reader.start_stream", ["one two three"]) == "one"
    reader.proc.kill()
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and "plugin.docs: words stream closed" not in log_lines(logfile, "plugin.docs"):
        time.sleep(0.05)
    assert "plugin.docs: words stream closed" in log_lines(logfile, "plugin.docs")
