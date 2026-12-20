"""net.http with stream=True and timeout=, against a loopback server that drips lines.

Tenet 5 (generators become streams, an overrun fails the call) as the network sees it: lines
arrive as they are sent, a stall times out, limits hold, and letting go closes the connection.
"""
import gzip
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from kernel.boxes import open_plugin
from kernel.dispatch import Dispatcher
from kernel.security import Chain
from kernel.syscalls import net
from kernel import Failed
from kernel.sdk import SDK, Stream
from test_boxes import plugin

SENT: dict[str, list] = {}                       # path -> when each line went out


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def drip(self, lines, pause, content_type="text/event-stream", encoding=None):
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        if encoding:
            self.send_header("Content-Encoding", encoding)
        self.send_header("X-Drip", "yes")
        self.end_headers()
        stamps = SENT.setdefault(urllib.parse.urlsplit(self.path).path, [])
        try:
            for line in lines:
                self.wfile.write(line)
                self.wfile.flush()
                stamps.append(time.monotonic())
                time.sleep(pause)
        except OSError:
            stamps.append("hung up")             # the client closed the stream

    def do_GET(self):
        path = urllib.parse.urlsplit(self.path).path
        if path == "/sse":
            self.drip([f"data: {i}\n\n".encode() for i in range(5)], 0.05)
        elif path == "/stall":
            self.drip([b"one\n", b"two\n", b"three\n"], 2.0, "text/plain")
        elif path == "/slow":
            time.sleep(2)
            self.send_response(200)
            self.end_headers()
        elif path == "/latin":
            self.drip(["caf\u00e9\n".encode("latin-1"), b"fin"], 0, "text/plain; charset=latin-1")
        elif path == "/long":
            self.drip([b"x" * 5000, b"\n", b"tail\n"], 0, "text/plain")
        elif path == "/gzlines":                    # inflates to far more than one read's worth
            body = gzip.compress(b"".join(b"%07d\n" % i for i in range(200_000))) + b"junk" * 1000   # past its end
            self.drip([body], 0, "text/plain", "gzip")
        elif path == "/longline":
            self.drip([b"x" * 5000 + b"\n", b"tail\n"], 0, "text/plain")    # the whole line in one read
        elif path == "/missing":
            self.send_response(404)
            self.end_headers()
            self.wfile.write(b"no such page\n")
        else:
            self.send_response(500)
            self.end_headers()


class Server(ThreadingHTTPServer):
    def handle_error(self, request, client_address):
        pass


@pytest.fixture(scope="module")
def server():
    s = Server(("127.0.0.1", 0), Handler)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{s.server_address[1]}"
    s.shutdown()


@pytest.fixture
def d():
    d = Dispatcher()
    d._check = lambda *a, **k: None
    yield d
    for box in list(d.boxes.values()):
        box.stop()


@pytest.fixture
def sdk(d):
    """An SDK as a plugin called 'tester' would have: streams arrive as iterators."""
    chain = Chain("kernel", ("tester",))
    return SDK("tester", lambda method, args, kwargs: d.dispatch(chain, method, args, kwargs))



def test_lines_arrive_as_they_are_sent_after_status_and_headers(sdk, server):
    SENT.pop("/sse", None)
    stream = sdk.net.http(f"{server}/sse", stream=True)
    assert isinstance(stream, Stream)
    items, arrived = [], []
    for item in stream:
        items.append(item)
        arrived.append(time.monotonic())
    assert items[0]["status"] == 200 and items[0]["headers"]["x-drip"] == "yes"
    assert items[1:] == [f"data: {i}\n" if j % 2 == 0 else "\n" for j, i in enumerate([0, 0, 1, 1, 2, 2, 3, 3, 4, 4])]
    assert arrived[1] < SENT["/sse"][-1]                 # the first line was in hand before the last went out



def test_timeout_is_per_call_and_applies_between_reads(sdk, server):
    with pytest.raises(Failed) as e:
        sdk.net.http(f"{server}/slow", timeout=0.5)                   # the server answers after 2 s
    assert e.value.code == "timeout"
    got = []
    with pytest.raises(Failed) as e:
        for item in sdk.net.http(f"{server}/stall", stream=True, timeout=0.5):
            got.append(item)
    assert e.value.code == "timeout" and e.value.retryable and got[1:] == ["one\n"]


def test_lines_and_bodies_have_limits(sdk, server, monkeypatch):
    monkeypatch.setattr(net, "MAX_LINE", 1000)
    for path in ("/long", "/longline"):              # a line still coming, and one that arrived complete
        with pytest.raises(Failed) as e:
            list(sdk.net.http(f"{server}{path}", stream=True))
        assert e.value.code == "too_large" and "line" in str(e.value)
    monkeypatch.setattr(net, "MAX_LINE", 1024 * 1024)
    monkeypatch.setattr(net, "MAX_BODY", 100)
    assert "".join(list(sdk.net.http(f"{server}/long", stream=True))[1:]) == "x" * 5000 + "\ntail\n"   # no total cap
    lines = list(sdk.net.http(f"{server}/gzlines", stream=True))[1:]
    assert lines == ["%07d\n" % i for i in range(200_000)]                      # and nothing inflated is lost
    got = []
    with pytest.raises(Failed) as e:
        for item in sdk.net.http(f"{server}/long", stream=True, max_bytes=100):
            got.append(item)
    assert e.value.code == "too_large" and got[1:] == []
    assert sdk.net.http(f"{server}/long", max_bytes=10)["body"] == "x" * 10   # the plain path is as before



def test_stopping_early_closes_the_connection(d, sdk, server):
    SENT.pop("/stall", None)
    start = time.monotonic()
    for item in sdk.net.http(f"{server}/stall", stream=True):
        if item == "one\n":
            break
    assert time.monotonic() - start < 1.8 and d.handles._entries == {}   # closed at once, not after 'two' (2 s later)
    deadline = time.monotonic() + 8                                   # the server finds nobody there
    while time.monotonic() < deadline and "hung up" not in SENT.get("/stall", []):
        time.sleep(0.05)
    assert "hung up" in SENT["/stall"]
    stream = sdk.net.http(f"{server}/stall", stream=True)
    items = iter(stream)
    assert [next(items)["status"], next(items)] == [200, "one\n"]      # the next read waits 2 s for 'two'
    threading.Timer(0.3, stream.close).start()                        # closed from another thread meanwhile
    start = time.monotonic()
    assert list(items) == [] and time.monotonic() - start < 1.5       # the waiting read ends there and then


FETCHER = '''
from kernel import Plugin, capability

class Fetcher(Plugin):
    name = "fetcher"

    @capability("fetcher")
    def lines(self, sdk, url: str) -> list:
        return [item for item in sdk.net.http(url, stream=True, timeout=5) if item != "\\n"]

    @capability("fetcher")
    def relay(self, sdk, url: str):
        for item in sdk.net.http(url, stream=True):
            if isinstance(item, str) and item.startswith("data: "):
                yield item[6:].strip()
'''


def test_a_stream_works_from_a_process_box_and_can_be_relayed(d, server):
    box = open_plugin(plugin("fetcher", FETCHER), d, where="process")
    items = box.call("fetcher.lines", [f"{server}/sse"])
    assert items[0]["status"] == 200 and items[1:] == [f"data: {i}\n" for i in range(5)]
    handle = box.call("fetcher.relay", [f"{server}/sse"])
    out, done = [], False
    while not done:
        batch = d.handles.next(Chain("kernel"), handle)
        out.extend(batch["items"])
        done = batch["done"]
    assert out == ["0", "1", "2", "3", "4"]
