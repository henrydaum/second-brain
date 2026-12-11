"""net.websocket and net.send, against a loopback WebSocket server.

Tenet 5 (generators become streams) and tenet 10 (network) as a live connection sees them:
messages arrive whole, a cut connection fails the read rather than ending it, letting go
closes the socket, only the opener may send, and a site is judged as net.http judges it.
"""
import base64
import hashlib
import socketserver
import threading
import types

import pytest

from kernel import Failed, security
from kernel.dispatch import Dispatcher
from kernel.sdk import SDK
from kernel.security import Ask, Chain
from kernel.rules import Refused
from kernel.syscalls import net
from kernel.syscalls.websocket import ACCEPT

SEEN: list = []                                   # what the server heard: messages, "pong", "close", "eof"


def frame(op, data, fin=True):
    n = len(data)
    size = bytes([n]) if n < 126 else bytes([126]) + n.to_bytes(2, "big") if n < 65536 else bytes([127]) + n.to_bytes(8, "big")
    return bytes([(0x80 if fin else 0) | op]) + size + data


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        head = b""
        while not head.endswith(b"\r\n\r\n"):
            head += self.rfile.read(1)
        lines = head.decode().split("\r\n")
        fields = {k.lower(): v.strip() for k, _, v in (l.partition(":") for l in lines[1:] if l)}
        if lines[0].split()[1] == "/nope":
            self.wfile.write(b"HTTP/1.1 403 Forbidden\r\nX-Why: no\r\n\r\n")
            return
        accept = base64.b64encode(hashlib.sha1((fields["sec-websocket-key"] + ACCEPT).encode()).digest())
        self.wfile.write(b"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                         b"Sec-WebSocket-Accept: " + accept + b"\r\n\r\n")
        while True:
            two = self.rfile.read(2)
            if len(two) < 2:
                SEEN.append("eof")
                return
            op, n = two[0] & 0x0F, two[1] & 0x7F
            if n == 126:
                n = int.from_bytes(self.rfile.read(2), "big")
            elif n == 127:
                n = int.from_bytes(self.rfile.read(8), "big")
            mask = self.rfile.read(4)
            data = bytes(b ^ mask[i % 4] for i, b in enumerate(self.rfile.read(n)))
            if op == 8:
                SEEN.append("close")
                return
            if op == 10:
                SEEN.append("pong:" + data.decode())
                continue
            SEEN.append(data)
            if data == b"pieces":                   # one message in three frames, with a ping between
                self.wfile.write(frame(1, b"one ", False) + frame(9, b"hi") + frame(0, b"two ", False) + frame(0, b"three"))
            elif data == b"bye":
                self.wfile.write(frame(8, b"\x03\xe8"))
            elif data == b"drop":
                return
            else:
                self.wfile.write(frame(op, data))


@pytest.fixture(scope="module")
def server():
    s = socketserver.ThreadingTCPServer(("127.0.0.1", 0), Handler)
    s.daemon_threads = True
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield f"ws://127.0.0.1:{s.server_address[1]}"
    s.shutdown()


@pytest.fixture
def d():
    d = Dispatcher()
    d._check = lambda *a, **k: None               # these tests are about net, not the policy
    yield d
    for box in list(d.boxes.values()):
        box.stop()


def sdk_as(d, name):
    chain = Chain("kernel", (name,))
    return SDK(name, lambda method, args, kwargs: d.dispatch(chain, method, args, kwargs))


@pytest.fixture(autouse=True)
def fresh():
    SEEN.clear()


def test_messages_go_both_ways_as_text_and_bytes(d, server):
    sdk = sdk_as(d, "tester")
    stream = iter(sdk.net.websocket(f"{server}/chat"))
    first = next(stream)
    assert first["status"] == 101 and first["headers"]["upgrade"] == "websocket"
    assert sdk.net.send(first["id"], "hello") is True
    assert next(stream) == "hello"
    for size in (200, 40000):                                               # the 16-bit length, then the 64-bit one
        assert sdk.net.send(first["id"], b"\x00\xff" * size) is True
        assert next(stream) == b"\x00\xff" * size
    assert sdk.net.send(first["id"], "pieces") and next(stream) == "one two three"
    for _ in range(50):                                                    # the server reads the pong a moment later
        if "pong:hi" in SEEN:
            break
        threading.Event().wait(0.02)
    assert "pong:hi" in SEEN                                               # the ping was answered as it was read


def test_a_close_ends_the_stream_and_a_drop_fails_it(d, server):
    sdk = sdk_as(d, "tester")
    stream = iter(sdk.net.websocket(server))
    sdk.net.send(next(stream)["id"], "bye")
    assert list(stream) == [{"closed": 1000, "reason": ""}]               # the server closed: why, then a clean end
    stream = iter(sdk.net.websocket(server))
    sdk.net.send(next(stream)["id"], "drop")
    with pytest.raises(Failed) as e:
        next(stream)
    assert e.value.code == "unreachable"                                   # a cut read never looks finished


def test_letting_go_closes_the_connection_and_send_then_answers_false(d, server):
    sdk = sdk_as(d, "tester")
    stream = sdk.net.websocket(server)
    for item in stream:
        id = item["id"]
        break
    for _ in range(50):
        if SEEN:
            break
        threading.Event().wait(0.02)
    assert SEEN and SEEN[-1] in ("close", "eof")
    assert sdk.net.send(id, "anyone?") is False


def test_only_the_opener_may_send(d, server):
    stream = iter(sdk_as(d, "tester").net.websocket(server))                 # kept: a dropped stream closes
    first = next(stream)
    assert sdk_as(d, "other").net.send(first["id"], "hi") is False        # someone else's looks like one that is over
    assert SEEN == []


def test_a_refusal_is_an_answer_and_bad_arguments_fail(d, server):
    sdk = sdk_as(d, "tester")
    assert [item["status"] for item in sdk.net.websocket(f"{server}/nope")] == [403]
    for url in ("http://example.com/", "ws://x@127.0.0.1/", "wss://%31%32%37.0.0.1/"):
        with pytest.raises(Failed) as e:
            sdk.net.websocket(url)
        assert e.value.code == "invalid_argument", url
    with pytest.raises(Failed) as e:
        sdk.net.websocket(server, headers={"Sec-WebSocket-Key": "mine"})
    assert e.value.code == "invalid_argument"
    with pytest.raises(Failed) as e:
        sdk.net.websocket(server, headers={"Authorization": "Bearer abc\n"})   # a token read from a file
    assert e.value.code == "invalid_argument"


def test_a_site_is_judged_as_net_http_judges_it():
    caller = types.SimpleNamespace(name="tester")
    judge = lambda url: net.Net().websocket_policy(caller, {"args": {"url": url}, "caller": caller, "context": {},
                                                            "standing": security.standing("net.websocket")})
    assert isinstance(judge("wss://stream.example.com/feed"), Ask)
    security.remember("net.http", ["example.com"])                         # allowed for net.http covers it here
    assert judge("wss://stream.example.com/feed") is None
    security.remember("net.http", ["stream.example.com"], kind="deny")
    assert isinstance(judge("wss://stream.example.com/feed"), Refused)       # and a site denied there is denied here
