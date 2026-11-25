"""Listening: inbound HTTP for plugins, on this computer only.

sdk.net.listen(port, "handle") binds 127.0.0.1:port here, in the kernel; a plugin
never holds a socket. Each request is one more call into the plugin's box,
self.handle(sdk, request), and what it returns is sent back. A bundled or installed
plugin's request is the person's own work, "user → name" (a front end speaks with the
person's authority: "started by you, through http"); a workspace plugin's is
"plugin → name", work nobody started, as for a timer's tick.

    request  {"id", "method", "path", "query" (as sent), "headers" (lower-case names), "body" (bytes)}
    return   {"status": 200, "headers": {...}, "body": text or bytes}
             {"status": 200, "headers": {...}, "stream": True}   # left open: push(id, chunk)..., close(id)

A reply left open is how server-sent events are served: the kernel writes the
chunks as they are pushed and knows nothing of their format. Threads: one per
listener accepting and one per connection (the standard library's), all the
kernel's. A listener ends with its plugin (Net._drop), and the port is free
when the unload returns. docs/SDK.md, "Listening".
"""
from __future__ import annotations

import logging
import secrets
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from kernel.handles import call_limit
from kernel.sandbox import OWN
from kernel.sdk import Failed
from kernel.security import Chain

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
                h.send_header("Connection", "close")          # one request per connection: none sits idle, to be cut at a stop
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
        try:
            try:        # the box adds its own name; a workspace plugin's listener is its own work, as a timer's tick
                root = "user" if server.box.tree in ("bundled", "installed") else "plugin"
                value = server.box.call(OWN + server.method, [], {"request": request}, Chain(root),
                                        timeout=call_limit(server.box))
            except Exception as e:  # noqa: BLE001 — a handler that fails is an answer to the client, and a line in the log
                logger.warning("%s: %s %s failed: %s", server.box.name, self.command, path, e)
                code = getattr(e, "code", "")
                value = {"status": 504 if code == "timeout" else 503 if code in ("busy", "box_exited") else 500,
                         "headers": {"Content-Type": "text/plain; charset=utf-8"}, "body": f"the plugin did not answer: {e}"}
            if reply.answer(value):
                reply.done.wait()                 # until close(id), the client leaving, or the plugin going
        finally:
            with server.lock:
                server.replies.pop(id, None)

    do_GET = do_POST = do_PUT = do_PATCH = do_DELETE = do_OPTIONS = do_HEAD = _serve


class Listener(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 128                      # a browser opens several connections at once; the default of 5 resets them

    def __init__(self, port: int, box, method: str) -> None:
        super().__init__(("127.0.0.1", port), _Handler)     # this computer only, and not for a plugin to choose
        self.box, self.method, self.lock, self.closed = box, method, threading.Lock(), False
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

    def __init__(self) -> None:
        self._by_port: dict[int, Listener] = {}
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
                server = Listener(port, box, method)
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
