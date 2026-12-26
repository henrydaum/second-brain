"""Listening: inbound HTTP for plugins, on this computer only.

sdk.net.listen(port, "handle") binds 127.0.0.1:port in the kernel; a plugin
never holds a socket. Each request is one more call into the plugin's box,
self.handle(sdk, request) -> {"status", "headers", "body"} or {"stream": True}
(left open: push(id, chunk)..., close(id), how server-sent events are served).
A WebSocket asked for (request["websocket"]) and answered {"status": 101} stays
open: {id, opened: True} comes to the same method once it may be written to
(send(id, message), websocket.py), then each message as {id, message}, in
order, and {id, closed: True} last.
A bundled or installed plugin's request is the person's own work, "user → name";
a workspace plugin's is "plugin → name". The threads are the kernel's; a
listener ends with its plugin (Net._drop). docs/SDK.md, "Listening".
"""
from __future__ import annotations

import base64
import hashlib
import logging
import os
import secrets
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from kernel.handles import call_limit
from kernel.sandbox import OWN
from kernel.sdk import Failed
from kernel.security import Chain
from kernel.syscalls.websocket import ACCEPT, _messages

logger = logging.getLogger("kernel.listen")

MAX_BODY = 4 * 1024 * 1024      # bytes of a request's body; more is answered 413
WAIT = 30.0                     # seconds a client may take to send a request, or to take what is written to it
MAX_OPEN = 64                   # requests being answered plus replies left open, per listener; more are answered 503
MAX_LISTENERS = 4               # ports one plugin may listen on
OURS = ("content-length", "connection", "transfer-encoding")    # headers the kernel writes itself


class _Reply:
    """One request's reply. 'held' keeps chunks pushed before the head was written."""

    def __init__(self, handler: "_Handler") -> None:
        self.handler, self.lock, self.done = handler, threading.Lock(), threading.Event()
        self.open, self.held = False, []

    def write(self, data: bytes) -> bool:
        with self.lock:
            if self.done.is_set():
                return False
            if not self.open:
                self.held.append(data)
                return True
            try:
                self.handler.wfile.write(data)
                self.handler.wfile.flush()
                return True
            except OSError:                      # the client left, or would not take it within WAIT
                self.done.set()
                return False

    def answer(self, value) -> bool:
        """Write the head and the body a handler returned; True if the reply stays open."""
        h = self.handler
        headers = value.get("headers") or {} if isinstance(value, dict) else None
        status, body = (value.get("status", 200), value.get("body")) if isinstance(value, dict) else (0, None)
        stream = isinstance(value, dict) and value.get("stream") is True
        if (type(status) is not int or not 100 <= status <= 599 or not isinstance(headers, dict)
                or not isinstance(body, (str, bytes, type(None)))
                or any(not isinstance(x, str) or "\r" in x or "\n" in x or not x.isascii() for kv in headers.items() for x in kv)):
            logger.warning("%s: its handler answered %.200r, which is not {status, headers, body}", h.server.box.name, value)
            status, headers, body, stream = 500, {}, "the plugin's answer was not {status, headers, body}", False
        data = body.encode("utf-8") if isinstance(body, str) else body or b""
        with self.lock:
            try:
                h.send_response(status)
                for key, text in headers.items():
                    if key.lower() not in OURS:
                        h.send_header(key, text)
                if not stream:                            # (an open reply ends when its connection does)
                    h.send_header("Content-Length", str(len(data)))
                h.send_header("Connection", "Upgrade" if status == 101 else "close")   # one request per connection: none sits idle
                h.end_headers()
                if h.command != "HEAD":
                    h.wfile.write(data + b"".join(self.held) if stream else data)
                h.wfile.flush()
            except OSError:
                self.done.set()
            self.open, self.held = stream, []
        return stream


class _Handler(BaseHTTPRequestHandler):
    protocol_version, server_version, sys_version = "HTTP/1.1", "SecondBrain", ""
    timeout = WAIT

    def log_message(self, fmt, *args) -> None:
        logger.debug("%s: " + fmt, self.server.box.name, *args)

    def _refuse(self, status: int, why: str) -> None:
        _Reply(self).answer({"status": status, "headers": {"Content-Type": "text/plain; charset=utf-8"}, "body": why})

    def _serve(self) -> None:
        server: "Listener" = self.server
        self.close_connection = True
        length = self.headers.get("Content-Length") or "0"
        if not length.isdigit() or self.headers.get("Transfer-Encoding"):
            return self._refuse(400, "send the body with a Content-Length")
        if int(length) > MAX_BODY:
            return self._refuse(413, f"the body is over {MAX_BODY} bytes")
        body = self.rfile.read(int(length))
        path, _, query = self.path.partition("?")
        id, reply = secrets.token_urlsafe(12), _Reply(self)
        with server.lock:
            full = server.closed or len(server.replies) >= MAX_OPEN
            if not full:
                server.replies[id] = reply
        if full:
            return self._refuse(503, "too many requests at once, or no longer listening; try again")
        request = {"id": id, "method": self.command, "path": path, "query": query,
                   "headers": {k.lower(): v for k, v in self.headers.items()}, "body": body}
        key = self.headers.get("Sec-WebSocket-Key") or ""
        if self.command == "GET" and (self.headers.get("Upgrade") or "").lower() == "websocket" and key:
            request["websocket"] = True
        try:
            value = self._call(request)
            if isinstance(value, dict) and value.get("status") == 101:
                if request.get("websocket"):
                    return self._socket(id, reply, key, value)
                value = {"status": 500, "body": "the plugin answered 101 to a request that is not a WebSocket's"}
            if reply.answer(value):
                reply.done.wait()                 # until close(id), the client leaving, or the plugin going
        finally:
            with server.lock:
                server.replies.pop(id, None)

    def _call(self, request: dict):
        """The plugin's handler, called with a request (or a WebSocket's opening, message or end); its answer."""
        server = self.server
        try:        # the box adds its own name; a workspace plugin's listener is its own work, as a timer's tick
            root = "user" if server.box.tree in ("bundled", "installed") else "plugin"
            return server.box.call(OWN + server.method, [], {"request": request}, Chain(root), timeout=call_limit(server.box))
        except Exception as e:  # noqa: BLE001 — a handler that fails is an answer to the client, and a line in the log
            what = "" if "path" in request else " (a WebSocket's %s)" % (
                "opening" if "opened" in request else "end" if "closed" in request else "message")
            logger.warning("%s: %s %s failed: %s", server.box.name, self.command, self.path.partition("?")[0] + what, e)
            code = getattr(e, "code", "")
            return {"status": 504 if code == "timeout" else 503 if code in ("busy", "box_exited") else 500,
                    "headers": {"Content-Type": "text/plain; charset=utf-8"}, "body": f"the plugin did not answer: {e}"}

    def _socket(self, id: str, reply: _Reply, key: str, value: dict) -> None:
        """A WebSocket the handler took: the handshake, {id, opened} (it may be written to from then on), then each
        message to the handler on this thread, in order, and {id, closed} last, unless the plugin is stopping. Once
        open, a read waits as long as it takes: whether the client is still there is the plugin's to ask, by its own
        messages, and net.close(id) ends it. push(id) does not reach it: unframed bytes would break it."""
        accept = base64.b64encode(hashlib.sha1((key + ACCEPT).encode()).digest()).decode()
        headers = {k: v for k, v in (value.get("headers") or {}).items() if k.lower() not in ("upgrade", "sec-websocket-accept")}
        reply.held = []
        if not reply.answer({"status": 101, "headers": {**headers, "Upgrade": "websocket", "Sec-WebSocket-Accept": accept},
                             "stream": True}):
            return                                # the head was refused: answered 500 instead
        reply.done.set()                          # (still counted in MAX_OPEN, and cut by a stop, until it ends)
        entry = self.server.sockets.serve(self.server.box, id, self.connection)
        try:
            if self.server.closed:                # the plugin stopped while it answered: nothing else would end this
                return
            self.connection.settimeout(None)
            self._call({"id": id, "opened": True})
            for message in _messages(self.rfile, entry):
                if isinstance(message, dict):     # the client's close
                    break
                self._call({"id": id, "message": message})
        except Failed:
            pass                                  # it dropped, or broke the protocol: either way it is over
        finally:
            self.server.sockets.end(entry)
            if not self.server.closed:            # a plugin that is stopping is not called into
                self._call({"id": id, "closed": True})

    do_GET = do_POST = do_PUT = do_PATCH = do_DELETE = do_OPTIONS = do_HEAD = _serve


class Listener(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = os.name != "nt"         # on Windows it lets a second program take a port that is in use
    request_queue_size = 128                      # a browser opens several connections at once; the default of 5 resets them

    def __init__(self, port: int, box, method: str, sockets) -> None:
        super().__init__(("127.0.0.1", port), _Handler)     # this computer only, and not for a plugin to choose
        self.box, self.method, self.lock, self.closed, self.sockets = box, method, threading.Lock(), False, sockets
        self.replies: dict[str, _Reply] = {}
        threading.Thread(target=self.serve_forever, args=(0.1,), name=f"listen-{box.name}", daemon=True).start()

    def stop(self) -> None:
        """Stop accepting, free the port, and end every reply left open."""
        with self.lock:
            self.closed, replies = True, list(self.replies.values())
        self.shutdown()
        self.server_close()
        for reply in replies:
            reply.done.set()
            try:
                if reply.open:                    # (a request still being answered gets its answer: a 503 or 504)
                    reply.handler.connection.shutdown(socket.SHUT_RDWR)    # wakes a write that is waiting on the client
            except OSError:
                pass

    def handle_error(self, request, client_address) -> None:
        logger.warning("%s: a connection failed", self.box.name, exc_info=True)     # to the log, never the person's terminal


class Listeners:
    """Every listener, by port; each belongs to the plugin that asked for it."""

    def __init__(self, sockets) -> None:
        self._by_port: dict[int, Listener] = {}
        self._sockets = sockets
        self._lock = threading.Lock()

    def listen(self, caller, port: int, method: str) -> int:
        box = caller.dispatcher.boxes.get(caller.name)
        if type(port) is not int or not (port == 0 or 1024 <= port <= 65535):
            raise Failed("port is a whole number from 1024 to 65535, or 0 for any free one", "invalid_argument")
        if box is None or not isinstance(method, str) or not method.isidentifier() or method.startswith("__"):
            raise Failed(f"requests go to one of your own methods by name, like 'handle'; not {method!r}", "invalid_argument")
        with self._lock:
            if sum(1 for s in self._by_port.values() if s.box is box) >= MAX_LISTENERS:
                raise Failed(f"'{caller.name}' already listens on {MAX_LISTENERS} ports", "too_many")
            try:
                server = Listener(port, box, method, self._sockets)
            except OSError as e:
                raise Failed(f"cannot listen on port {port}: {e.strerror or e}", "unavailable", True) from None
            self._by_port[server.server_address[1]] = server
        if box.dead:                              # it stopped while we were binding: nothing would ever take this down
            self.drop(box)
        return server.server_address[1]

    def reply(self, caller, id) -> "_Reply | None":
        """The reply 'id' names, if it is one of this plugin's and still there."""
        with self._lock:
            servers = [s for s in self._by_port.values() if s.box.key == caller.key]
        for server in servers:
            with server.lock:
                if id in server.replies:
                    return server.replies[id]
        return None

    def drop(self, box=None) -> None:
        """A box is going (or, with None, the kernel is): its listeners stop and their ports are free."""
        with self._lock:
            going = [p for p, s in self._by_port.items() if box is None or s.box is box]
            servers = [self._by_port.pop(p) for p in going]
        for server in servers:
            server.stop()
