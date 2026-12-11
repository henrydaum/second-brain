"""WebSockets: a live connection to a site, for plugins (RFC 6455, client side).

sdk.net.websocket(url) answers a stream: first {id, status, headers}, then each
message as it arrives, text as str and binary as bytes, and {closed, reason} last if
the server closes. sdk.net.send(id, message)
writes to it from any thread; closing the stream closes the connection. Pings are
answered as they are read. A connection ends with the plugin that opened it
(Net._drop). docs/SDK.md, "Live connections".
"""
from __future__ import annotations

import base64
import hashlib
import os
import secrets
import socket
import ssl
import threading
import urllib.parse

from kernel.sdk import Failed, when_closed

ACCEPT = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"      # RFC 6455's constant for the handshake
MAX_MESSAGE = 10 * 1024 * 1024                      # bytes of one message, as net.http's bodies; a bigger one ends the stream
TEXT, BINARY, CLOSE, PING, PONG = 1, 2, 8, 9, 10


class Sockets:
    """The connections open now, by id, each with the box that opened it."""

    def __init__(self) -> None:
        self._open: dict[str, dict] = {}
        self._lock = threading.Lock()

    def connect(self, caller, url: str, headers: dict, timeout: float):
        """The stream net.websocket answers. It connects when the first item is asked for."""
        parts = urllib.parse.urlsplit(url)
        key, sock = base64.b64encode(secrets.token_bytes(16)).decode(), None
        try:
            sock = socket.create_connection((parts.hostname, parts.port or (443 if parts.scheme == "wss" else 80)), timeout)
            when_closed(lambda: _hang_up(sock))         # a reader that lets go wakes the read under it, handshake too
            if parts.scheme == "wss":
                sock = ssl.create_default_context().wrap_socket(sock, server_hostname=parts.hostname)
            head = {"Host": parts.netloc, "Upgrade": "websocket", "Connection": "Upgrade", "Sec-WebSocket-Key": key,
                    "Sec-WebSocket-Version": "13", "User-Agent": "SecondBrain/1.0", **headers}
            target = (parts.path or "/") + (f"?{parts.query}" if parts.query else "")
            sock.sendall(f"GET {target} HTTP/1.1\r\n{''.join(f'{k}: {v}\r\n' for k, v in head.items())}\r\n".encode())
            reader = sock.makefile("rb")
            status, answer = _head(reader)
        except BaseException as e:
            if sock is not None:                        # a handshake that failed leaves nothing open
                sock.close()
            if isinstance(e, TimeoutError):
                raise Failed(f"no reply within {timeout:g} seconds", "timeout", retryable=True) from None
            if isinstance(e, OSError):
                raise Failed(f"could not reach the server ({e})", "unreachable", retryable=True) from None
            raise
        entry = {"id": secrets.token_urlsafe(12), "sock": sock, "owner": caller.key, "writing": threading.Lock()}
        with sock, reader:
            if status != 101:                           # an answer, as net.http's error statuses are: the stream ends
                yield {"status": status, "headers": answer}
                return
            if answer.get("sec-websocket-accept") != base64.b64encode(hashlib.sha1((key + ACCEPT).encode()).digest()).decode():
                raise Failed("the server did not open a WebSocket (its handshake does not match)", "bad_response")
            sock.settimeout(None)                       # open: a read waits as long as it takes
            with self._lock:
                self._open[entry["id"]] = entry
            try:
                yield {"id": entry["id"], "status": status, "headers": answer}
                yield from _messages(reader, entry)
            finally:
                with self._lock:
                    self._open.pop(entry["id"], None)
                _send(entry, CLOSE, b"", wait=1) or _hang_up(sock)

    def send(self, caller, id: str, message: str | bytes) -> bool:
        with self._lock:
            entry = self._open.get(id) if isinstance(id, str) else None
        if not isinstance(message, (str, bytes)):
            raise Failed("a message is text or bytes", "invalid_argument")
        if entry is None or entry["owner"] != caller.key:        # over, and someone else's, look the same
            return False
        if isinstance(message, str):
            return _send(entry, TEXT, message.encode("utf-8", errors="replace"))
        return _send(entry, BINARY, message)

    def drop(self, box=None) -> None:
        """Close the connections a box opened (every one, with no box): their streams then fail."""
        with self._lock:
            going = [e for e in self._open.values() if box is None or e["owner"] == box.key]
        for entry in going:
            _hang_up(entry["sock"])


def _head(reader) -> tuple[int, dict[str, str]]:
    """The handshake's reply: its status and headers (names in lower case)."""
    line = reader.readline(65536).decode("latin-1").split()
    if len(line) < 2 or not line[1].isdigit():
        raise Failed("the server's reply is not HTTP", "bad_response")
    headers: dict[str, str] = {}
    for _ in range(201):                                # 200 header lines, then the blank one
        if not (field := reader.readline(65536).decode("latin-1").strip()):
            break
        name, _, value = field.partition(":")
        headers[name.strip().lower()] = value.strip()
    else:
        raise Failed("the server's reply has over 200 header lines", "bad_response")
    return int(line[1]), headers


def _messages(reader, entry: dict):
    """Each message the server sends, put together from its frames. A close ends the stream;
    a connection that drops without one fails it, so a cut read never looks finished."""
    kind, parts = None, bytearray()
    while True:
        first, second = _exactly(reader, 2)
        n = second & 0x7F
        if n >= 126:
            n = int.from_bytes(_exactly(reader, 2 if n == 126 else 8), "big")
        if second & 0x80:
            raise Failed("the server sent a masked frame", "bad_response")
        if len(parts) + n > MAX_MESSAGE:
            raise Failed(f"a message ran past {MAX_MESSAGE} bytes", "too_large")
        op, data = first & 0x0F, _exactly(reader, n)
        if op == PING:                                  # answered now, or by whoever holds the connection: the reader
            entry["pong"] = data                        # never waits on a sender stuck on a server that is writing to it
            _send(entry, None, b"", wait=0)
        elif op == CLOSE:                               # the server's own close, why it closed included
            yield {"closed": int.from_bytes(data[:2], "big") or None, "reason": data[2:].decode("utf-8", errors="replace")}
            return
        elif op in (TEXT, BINARY) or (op == 0 and kind):
            if op:
                kind, parts = op, bytearray()
            parts += data                               # in place: a message in many pieces stays linear
            if first & 0x80:
                yield parts.decode("utf-8", errors="replace") if kind == TEXT else bytes(parts)
                kind = None
        elif op != PONG:
            raise Failed(f"the server sent a frame of unknown type {op}", "bad_response")


def _exactly(reader, n: int) -> bytes:
    try:
        data = reader.read(n)
    except OSError:
        data = b""
    if len(data) < n:
        raise Failed("the connection dropped", "unreachable", retryable=True)
    return data


def _send(entry: dict, op: int | None, data: bytes, wait: float = -1) -> bool:
    """One frame (none for op None), after a pong the reader left waiting; False once the
    connection is over (our close sent), or if another frame held the connection for 'wait' seconds."""
    sent = False
    while entry["writing"].acquire(timeout=wait):     # two threads' messages never interleave
        try:
            if entry.get("over"):                       # nothing may follow a close
                return False
            if (pong := entry.pop("pong", None)) is not None:
                entry["sock"].sendall(_frame(PONG, pong))
            if op is not None:
                entry["sock"].sendall(_frame(op, data))
                entry["over"] = op == CLOSE
            sent, op, wait = True, None, 0
        except OSError:
            return False
        finally:
            entry["writing"].release()
        if "pong" not in entry:                         # one left while this frame went out: send it, as no one else may come
            break
    return sent


def _frame(op: int, data: bytes) -> bytes:
    """A frame, masked as a client's must be."""
    n, mask = len(data), secrets.token_bytes(4)
    size = bytes([0x80 | n]) if n < 126 else bytes([0xFE]) + n.to_bytes(2, "big") if n < 65536 else \
        bytes([0xFF]) + n.to_bytes(8, "big")
    masked = (int.from_bytes(data, "big") ^ int.from_bytes((mask * (n // 4 + 1))[:n], "big")).to_bytes(n, "big")
    return bytes([0x80 | op]) + size + mask + masked


def _hang_up(sock) -> None:
    """End the connection under a read that is waiting on it (closing alone would not wake it)."""
    try:
        sock.shutdown(socket.SHUT_RDWR)
        if os.name == "nt":                             # Windows wakes the read only when the socket is really closed
            socket.close(sock.detach())
    except OSError:
        pass
