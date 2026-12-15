"""Listening: inbound HTTP for plugins (kernel/syscalls/listen.py, sdk.net.listen / push / close).

Tenet 5 (boxes alike): a request is one more call into the plugin, the same in a process box and inline.
Tenet 3/4: that call is the person's own work (chain root 'user') for a plugin in the bundled or installed
tree, a front end, and the plugin's own (root 'plugin') for a workspace plugin; opening a port is the
person's decision, once per plugin and port. A listener ends with its plugin: the port is free when it has stopped.
"""
import http.client
import socket
import time

import pytest

from kernel import Denied, paths, security
from kernel.boxes import open_plugin
from kernel.dispatch import Dispatcher
from kernel.security import Chain
from kernel.syscalls import standard
from test_boxes import WHERE, Asker, Danger, plugin

SERVER = '''
import json
import time
from kernel import Plugin, capability

class Srv(Plugin):
    name = "srv"

    @capability("srv")
    def start(self, sdk, port: int = 0) -> int:
        self.streams, self.sockets, self.heard = [], [], []
        return sdk.net.listen(port, "_handle")

    def _handle(self, sdk, request):
        if "message" in request:                      # a WebSocket's: echoed, or it is closed from here
            message = request["message"]
            self.heard.append(message if isinstance(message, str) else "bytes " + message.hex())
            if message == "close it":
                sdk.net.close(request["id"])
            else:
                sdk.net.send(request["id"], message)
            return None
        if request.get("closed"):
            self.heard.append("closed")
            return None
        if request.get("opened"):                     # it may be written to from here
            self.heard.append("opened")
            sdk.net.send(request["id"], "welcome")
            return None
        path = request["path"]
        if path == "/socket":
            self.sockets.append(request["id"])
            return {"status": 101} if request.get("websocket") else {"status": 400, "body": "WebSockets only"}
        if path == "/not-a-socket":
            return {"status": 101}
        if path == "/echo":
            seen = {k: request[k] for k in ("method", "path", "query")} | {"body": request["body"].decode(), "type": request["headers"].get("content-type")}
            return {"status": 201, "headers": {"Content-Type": "application/json", "X-From": "srv"}, "body": json.dumps(seen)}
        if path == "/bytes":
            return {"body": bytes(range(256))}
        if path == "/risky":
            return {"body": sdk.danger.delete("the archive")}
        if path == "/slow":
            time.sleep(1.0)
            return {"body": "late"}
        if path == "/events":
            self.streams.append(request["id"])
            sdk.net.push(request["id"], "data: early\\n\\n")          # before the head: held, then sent after it
            return {"headers": {"Content-Type": "text/event-stream"}, "stream": True}
        if path == "/header":
            return {"headers": {"X-Title": "caf\u00e9"}, "body": "never sent"}
        if path == "/boom":
            raise ValueError("kaboom")
        return {"status": 404, "body": "no such page"}

    @capability("srv")
    def say(self, sdk, text: str) -> list:
        return [sdk.net.push(id, f"data: {text}\\n\\n") for id in self.streams]

    @capability("srv")
    def heard_so_far(self, sdk) -> list:
        return self.heard

    @capability("srv")
    def tell_sockets(self, sdk, text: str) -> list:
        return [sdk.net.send(id, text) for id in self.sockets]

    @capability("srv")
    def hang_up(self, sdk) -> list:
        return [sdk.net.close(id) for id in self.streams]
'''


@pytest.fixture
def d(data_dir):
    paths.ensure_layout()
    d = Dispatcher(syscall_objects=(*standard(), Danger()))
    yield d
    d.close()


def serve(d, where=None, allow=True):
    box = open_plugin(plugin("srv", SERVER), d, where=where)
    if allow:
        security.remember("net.listen", ["srv:0"])
    return box, d.dispatch(Chain("user"), "srv.start", [], {})


def ask(port, method, path, body=None, headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    conn.request(method, path, body=body, headers=headers or {})
    reply = conn.getresponse()
    return reply.status, dict(reply.getheaders()), reply.read()


def listening(port):
    with socket.socket() as s:
        s.settimeout(2)
        return s.connect_ex(("127.0.0.1", port)) == 0


@pytest.mark.parametrize("where", WHERE)
def test_a_request_is_a_call_into_the_plugin_and_its_answer_is_the_reply(d, where):
    _, port = serve(d, where)
    status, headers, body = ask(port, "POST", "/echo?a=1&b=two", body='{"x": "é"}'.encode(), headers={"Content-Type": "application/json"})
    assert status == 201 and headers["X-From"] == "srv"
    assert body.decode() == ('{"method": "POST", "path": "/echo", "query": "a=1&b=two", "body": "{\\"x\\": \\"\\u00e9\\"}", '
                             '"type": "application/json"}')
    assert ask(port, "GET", "/bytes")[2] == bytes(range(256))             # bytes cross as they are
    assert ask(port, "GET", "/nowhere")[::2] == (404, b"no such page")
    status, _, body = ask(port, "GET", "/boom")                            # a handler that fails is a 500, and the next request works
    assert status == 500 and b"kaboom" in body
    assert ask(port, "GET", "/header")[0] == 500                           # so is an answer that cannot be sent (a header beyond ASCII)
    with socket.create_connection(("127.0.0.1", port), timeout=10) as s:   # a body over the limit is refused unread
        s.sendall(b"POST /echo HTTP/1.1\r\nContent-Length: 4194305\r\n\r\n")
        assert s.recv(100).startswith(b"HTTP/1.1 413")
    assert ask(port, "GET", "/echo")[0] == 201


@pytest.mark.parametrize("where", WHERE)
def test_a_reply_left_open_takes_chunks_until_it_is_closed(d, where):
    _, port = serve(d, where)
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    conn.request("GET", "/events")
    reply = conn.getresponse()
    assert reply.status == 200 and reply.getheader("Content-Type") == "text/event-stream"
    assert reply.fp.readline() == b"data: early\n"                        # pushed before the handler returned
    assert d.dispatch(Chain("user"), "srv.say", ["hello"], {}) == [True]
    assert [reply.fp.readline() for _ in range(3)] == [b"\n", b"data: hello\n", b"\n"]
    assert ask(port, "GET", "/echo")[0] == 201                             # other requests are answered meanwhile
    assert d.dispatch(Chain("user"), "srv.hang_up", [], {}) == [True]
    assert reply.fp.read() == b""                                          # the connection ended
    assert d.dispatch(Chain("user"), "srv.say", ["anyone?"], {}) == [False]
    assert d.dispatch(Chain("user"), "srv.hang_up", [], {}) == [False]


def test_opening_a_port_is_asked_once_per_plugin_and_port(d):
    with pytest.raises(Denied) as err:                                     # nobody there to ask: no port
        serve(d, allow=False)
    assert err.value.code == "unattended"
    asker = Asker("always")
    d.dialogs.add(asker)
    port = d.dispatch(Chain("user"), "srv.start", [], {})
    (question,) = asker.asked
    assert question.text == "'srv' wants to listen for connections on this computer: port 0, reachable from this computer only"
    assert security.standing("net.listen")["allow"] == ["srv:0"]
    assert d.dispatch(Chain("user"), "srv.start", [], {}) != port and len(asker.asked) == 1    # the answer stands


def test_a_request_is_the_persons_work_for_a_front_end_and_the_plugins_own_for_a_workspace_one(d):
    box, port = serve(d)
    asker = Asker("once", "once", "once")
    d.dialogs.add(asker)
    assert ask(port, "GET", "/risky")[2] == b"deleted the archive"
    assert str(asker.asked[0].chain) == "user → srv"                       # bundled (or installed): a front end
    box.stop()
    box = open_plugin(plugin("srv", SERVER, tree="workspace"), d, chain=Chain("user"))    # (loading it asks)
    port = d.dispatch(Chain("user"), "srv.start", [], {})
    assert ask(port, "GET", "/risky")[2] == b"deleted the archive"
    assert str(asker.asked[-1].chain) == "plugin → srv"                     # a workspace plugin's own work
    box.stop()


def test_a_listener_ends_with_its_plugin(d):
    box, port = serve(d)
    assert listening(port)
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    conn.request("GET", "/events")
    reply = conn.getresponse()
    box.stop()
    assert not listening(port)                                             # the port is free the moment the stop returns
    assert reply.fp.read() == b"data: early\n\n"                         # and the reply left open is over
    box, port = serve(d, "process")
    assert listening(port)
    box.proc.kill()                                                        # a plugin that dies loses its port too
    end = time.monotonic() + 5
    while listening(port) and time.monotonic() < end:
        time.sleep(0.05)
    assert not listening(port)


def open_socket(port, path="/socket"):
    s = socket.create_connection(("127.0.0.1", port), timeout=10)
    s.sendall(f"GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
              "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n".encode())
    head = b""
    while not head.endswith(b"\r\n\r\n"):
        head += s.recv(1)
    return s, head.decode()


def send_frame(s, op, data):
    n, mask = len(data), b"\x01\x02\x03\x04"
    size = bytes([0x80 | n]) if n < 126 else bytes([0xFE]) + n.to_bytes(2, "big") if n < 65536 else bytes([0xFF]) + n.to_bytes(8, "big")
    s.sendall(bytes([0x80 | op]) + size + mask + bytes(b ^ mask[i % 4] for i, b in enumerate(data)))


def read_frame(s):
    def exactly(n):
        data = b""
        while len(data) < n:
            got = s.recv(n - len(data))
            if not got:
                raise EOFError
            data += got
        return data
    first, second = exactly(2)
    assert not second & 0x80                                               # a server's frames are never masked
    n = second & 0x7F
    if n >= 126:
        n = int.from_bytes(exactly(2 if n == 126 else 8), "big")
    return first & 0x0F, exactly(n)


def heard(d, *want):
    end = time.monotonic() + 5
    while time.monotonic() < end:
        got = d.dispatch(Chain("user"), "srv.heard_so_far", [], {})
        if got[-len(want):] == list(want):
            return got
        time.sleep(0.02)
    return got


@pytest.mark.parametrize("where", WHERE)
def test_a_websocket_the_plugin_takes_brings_each_message_to_it_in_order(d, where):
    _, port = serve(d, where)
    s, head = open_socket(port)
    assert head.startswith("HTTP/1.1 101") and "Sec-WebSocket-Accept: s3pPLMBiTxaQ9kYGzzhZRbK+xOo=" in head
    assert read_frame(s) == (1, b"welcome")                                # told it is open, the plugin writes first
    for text in ("one", "two", "three"):
        send_frame(s, 1, text.encode())
    send_frame(s, 2, bytes(range(200)))
    send_frame(s, 9, b"ping?")
    assert [read_frame(s) for _ in range(5)] == [(1, b"one"), (1, b"two"), (1, b"three"), (2, bytes(range(200))),
                                                 (10, b"ping?")]
    assert d.dispatch(Chain("user"), "srv.tell_sockets", ["from the plugin"], {}) == [True]
    assert read_frame(s) == (1, b"from the plugin")
    assert ask(port, "GET", "/echo")[0] == 201                             # other requests are answered meanwhile
    send_frame(s, 8, b"\x03\xe8")                                         # the client closes: the plugin hears it last
    assert read_frame(s)[0] == 8
    assert heard(d, "closed")[-6:] == ["opened", "one", "two", "three", "bytes " + bytes(range(200)).hex(), "closed"]
    assert d.dispatch(Chain("user"), "srv.tell_sockets", ["anyone?"], {}) == [False]


def test_a_websocket_ends_from_the_plugin_and_with_it_and_only_one_asked_for_opens(d):
    box, port = serve(d)
    s, head = open_socket(port)
    assert read_frame(s) == (1, b"welcome")
    send_frame(s, 1, b"close it")
    assert read_frame(s)[0] == 8 and s.recv(10) == b""                     # closed from the plugin's side
    assert heard(d, "closed")[-2:] == ["close it", "closed"]
    assert ask(port, "GET", "/not-a-socket")[0] == 500                     # a 101 to a plain request is not sent
    assert ask(port, "GET", "/socket")[0] == 400                           # the handler tells a WebSocket's request
    s, head = open_socket(port)
    assert read_frame(s) == (1, b"welcome")
    box.stop()
    with pytest.raises((EOFError, OSError)):                               # a socket ends with its plugin
        read_frame(s)
