"""net — HTTP for plugins, through urllib.

An HTTP error status is an answer, not a failure; only a request that got no
reply raises. Redirects come back as answers, except that a download follows
hops within the same host. Secret handles are swapped for their values here,
on the way out, so the plugin never holds them.
"""
from __future__ import annotations

import http.client
import json as jsonlib
import os
import socket
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import zlib
from pathlib import Path
from typing import Any

from kernel import rules
from kernel.security import Ask, Verdict
from kernel.syscalls import Caller, resolve_path
from kernel.syscalls.listen import Listeners
from kernel.syscalls.config import KERNEL, KERNEL_SETTINGS, HANDLE_RE, reveal_handles, values
from kernel.plugin import capability, policy
from kernel.sdk import Failed, when_closed

TIMEOUT = 30.0                      # seconds, for connecting and for each read, unless the call says timeout=
MAX_TIMEOUT = 600.0                 # the most a call may ask for
MAX_BODY = 10 * 1024 * 1024         # text bodies are cut here ('truncated'); bigger things go to_file; a stream ends
MAX_LINE = 1024 * 1024              # one line of a streamed reply
CHUNK = 256 * 1024
MAX_HOPS = 5                        # same-host redirects a download follows
REDIRECTS = frozenset({301, 302, 303, 307, 308})


def host_of(url: Any) -> str:
    """The host a URL names — lower-cased, without a trailing dot — or '' if it
    names none, or names it in a way that could connect somewhere else
    (user@host, %-escapes, backslashes, spaces, non-ASCII). The policy judges
    this; http() refuses any URL it can't give a host for."""
    try:
        netloc = urllib.parse.urlsplit(str(url)).netloc
        host = urllib.parse.urlsplit(str(url)).hostname or ""
    except ValueError:
        return ""
    if any(c in netloc for c in "@%\\") or not netloc.isascii() or any(c.isspace() for c in netloc):
        return ""
    return host.lower().rstrip(".")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None                 # a 3xx then arrives as an HTTPError: an answer


def _opener() -> urllib.request.OpenerDirector:
    """http and https only — no file://, ftp:// or data: — and no redirects."""
    opener = urllib.request.OpenerDirector()
    for handler in (urllib.request.ProxyHandler(), urllib.request.HTTPHandler(), urllib.request.HTTPSHandler(),
                    _NoRedirect(), urllib.request.HTTPDefaultErrorHandler(), urllib.request.HTTPErrorProcessor()):
        opener.add_handler(handler)
    return opener


_OPENER = _opener()
FORBIDDEN_HEADERS = ("host", "content-length", "transfer-encoding")      # the kernel decides where a request goes and how long it is


class Net:
    name = "net"

    def __init__(self) -> None:
        self._listeners = Listeners()

    @capability("net", label="reach a website")
    def http(self, caller: Caller, url: str, method: str = "GET", headers: dict | None = None,
             body: str | bytes | None = None, params: dict | list | None = None, json: Any = None,
             parse: str | None = None, to_file: str | None = None, max_bytes: int | None = None,
             stream: bool = False, timeout: float | None = None) -> dict:
        """Send one HTTP request. Answers {status, body, headers, truncated}.
        params go in the query string (a list value repeats the key); json= sends
        a JSON body; parse="json" decodes the reply's body; to_file= streams the
        reply into that file instead, up to the kernel's max_download_mb (or
        max_bytes, if smaller). stream=True answers a stream instead: first
        {status, headers}, then each line of the body as text the moment it
        arrives (for SSE, NDJSON, a model's tokens). timeout= is the seconds to
        wait for the reply and between reads (30 by default, at most 600)."""
        if not isinstance(url, str) or not url:
            raise Failed("url must be a string like 'https://example.com/page'", "invalid_argument")
        host = host_of(url)         # judged as written: a secret handle never chooses the host
        scheme = urllib.parse.urlsplit(url).scheme.lower()
        if scheme not in ("http", "https") or not host:
            raise Failed(f"{url!r} is not an http:// or https:// URL with a plain host name "
                         "(no user@, %-escapes or spaces in the host; use sdk.fs to read local files)",
                         "invalid_argument")
        if not isinstance(method, str) or not method.isalpha():
            raise Failed(f"method {method!r} is not an HTTP method like 'GET' or 'POST'", "invalid_argument")
        if headers is not None and not isinstance(headers, dict):
            raise Failed("headers must be a dict of name -> value", "invalid_argument")
        if any(str(k).strip().lower() in FORBIDDEN_HEADERS for k in (headers or {})):
            raise Failed("headers may not set Host, Content-Length or Transfer-Encoding; they follow from the URL and body",
                         "invalid_argument")
        if body is not None and not isinstance(body, (str, bytes)):
            raise Failed("body must be text or bytes; to send data as JSON, pass json= instead", "invalid_argument")
        if json is not None and body is not None:
            raise Failed("pass body or json, not both", "invalid_argument")
        if parse not in (None, "json"):
            raise Failed(f"parse={parse!r}: the only choice is 'json'", "invalid_argument")
        if parse and to_file:
            raise Failed("parse='json' and to_file cannot be combined: a download has no body to parse",
                         "invalid_argument")
        if stream and (parse or to_file):
            raise Failed("stream=True cannot be combined with parse= or to_file=: a stream hands over the "
                         "body line by line, as it arrives", "invalid_argument")
        if timeout is None:
            timeout = TIMEOUT
        elif isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not 0 < timeout <= MAX_TIMEOUT:
            raise Failed(f"timeout must be a number of seconds between 0 and {MAX_TIMEOUT:g}", "invalid_argument")
        if max_bytes is not None and (type(max_bytes) is not int or max_bytes < 1):
            raise Failed("max_bytes must be a positive whole number of bytes", "invalid_argument")
        dest = resolve_path(to_file) if to_file is not None else None
        if dest is not None and dest.is_dir():
            raise Failed(f"to_file {str(dest)!r} is a folder; name the file to create", "invalid_argument")

        shown = _with_params(url, params)       # as the plugin wrote it: safe to hand back
        revealed = _revealed((url, headers, params, body, json), caller.dispatcher)   # value -> handle
        secret = bool(revealed)
        target = _with_params(reveal_handles(url, caller.dispatcher), reveal_handles(params, caller.dispatcher))
        if host_of(target) != host:
            raise Failed("a secret handle cannot change a URL's host; put secrets in headers, "
                         "the query or the body", "invalid_argument")
        headers = {str(k): str(v) for k, v in reveal_handles(headers or {}, caller.dispatcher).items()}
        if json is not None:
            try:
                body = jsonlib.dumps(reveal_handles(json, caller.dispatcher))
            except (TypeError, ValueError) as e:
                raise Failed(f"json= is not JSON-serializable: {e}", "invalid_argument") from None
            if not any(k.lower() == "content-type" for k in headers):
                headers["Content-Type"] = "application/json"
        body = reveal_handles(body, caller.dispatcher)
        request = urllib.request.Request(target, method=method.upper(), headers=headers,
                                         data=body.encode("utf-8") if isinstance(body, str) else body)

        if stream:
            return _stream(request, secret, timeout, min(MAX_BODY, max_bytes or MAX_BODY))
        if dest is not None:
            answer = _download(request, host, scheme, shown, dest, _ceiling(max_bytes), secret, timeout)
            if secret and answer["final_url"] != shown:       # a hop may echo a secret, in any encoding
                parts = urllib.parse.urlsplit(answer["final_url"])
                answer["final_url"] = urllib.parse.urlunsplit(parts._replace(query="", fragment=""))
            return answer
        try:
            with _open(request, secret, timeout) as response:
                answer = _answer(response, min(MAX_BODY, max_bytes or MAX_BODY), timeout)
        except urllib.error.HTTPError as e:
            with e:
                answer = _answer(e, min(MAX_BODY, max_bytes or MAX_BODY), timeout)
        if parse == "json":
            answer["body"] = _parsed(answer)
        return answer

    @policy("net.http")
    def http_policy(self, caller: Caller, request: dict) -> Verdict:
        """Free for a site you always allowed (and its subdomains); otherwise ask. A
        download must also be a free write; a secret in the request must be the caller's own."""
        return rules.reaches(caller, request)

    # --- inbound: kernel/syscalls/listen.py ---------------------------------------------
    @capability("net", label="listen for connections on this computer")
    def listen(self, caller: Caller, port: int, method: str) -> int:
        """Listen for HTTP on 127.0.0.1:port (1024 to 65535, or 0 for any free port) and
        answer the port. Each request runs one of your own methods ('handle':
        self.handle(sdk, request)) with {id, method, path, query, headers, body (bytes)};
        it returns {status, headers, body}, or {..., "stream": True} to leave the reply
        open for push(id, chunk) and close(id). Listening ends with the plugin."""
        return self._listeners.listen(caller, port, method)

    @policy("net.listen")
    def listen_policy(self, caller: Caller, request: dict) -> Verdict:
        """Ask, once per plugin and port if the person answers "always"."""
        port = request["args"].get("port")
        return Ask("Listen for connections on this computer", f"port {port}, reachable from this computer only",
                   (f"{caller.name}:{port}",))

    @capability("net", label="write to a reply left open")
    def push(self, caller: Caller, id: str, chunk: str | bytes) -> bool:
        """Write a chunk to one of your replies left open (text goes as UTF-8). False once
        the reply is over: closed, the client gone, or not taking what is written."""
        if not isinstance(chunk, (str, bytes)):
            raise Failed("a chunk is text or bytes", "invalid_argument")
        reply = self._listeners.reply(caller, id)
        return reply is not None and reply.write(chunk.encode("utf-8") if isinstance(chunk, str) else chunk)

    @capability("net", label="end a reply left open")
    def close(self, caller: Caller, id: str) -> bool:
        """End one of your replies left open; False if it was over already."""
        reply = self._listeners.reply(caller, id)
        if reply is None or reply.done.is_set():
            return False
        reply.done.set()
        return True

    def _drop(self, box) -> None:
        """A box is going: its listeners go with it (kernel/dispatch.py, withdraw)."""
        self._listeners.drop(box)

    def _close(self) -> None:
        self._listeners.drop()


def _with_params(url: str, params: Any) -> str:
    if params is None:
        return url
    try:
        encoded = urllib.parse.urlencode(params, doseq=True)
    except (TypeError, ValueError):
        raise Failed("params must be a dict (a list value repeats the key) or a list of (key, value) pairs",
                     "invalid_argument") from None
    parts = urllib.parse.urlsplit(url)
    query = "&".join(q for q in (parts.query, encoded) if q)
    return urllib.parse.urlunsplit(parts._replace(query=query))


def _ceiling(max_bytes: int | None) -> int:
    """The download limit: the kernel's max_download_mb, lowered (never raised) by max_bytes."""
    mb = values(KERNEL, KERNEL_SETTINGS)["max_download_mb"]
    if isinstance(mb, bool) or not isinstance(mb, (int, float)) or mb <= 0:
        mb = KERNEL_SETTINGS["max_download_mb"]["default"]
    cap = int(mb * 1024 * 1024)
    return min(cap, max_bytes) if max_bytes else cap


# --- talking to the server -------------------------------------------------------------

def _revealed(values, dispatcher) -> dict[str, str]:
    """value -> handle for every secret handle used in the request."""
    found = {m.group(0) for v in values for m in HANDLE_RE.finditer(repr(v))}
    return {reveal_handles(h, dispatcher): h for h in found}


def _no_reply(e: BaseException, secret: bool = False, timeout: float = TIMEOUT) -> Failed:
    """A request that got no answer: worth trying again later."""
    reason = getattr(e, "reason", e)
    if isinstance(reason, (TimeoutError, socket.timeout)):
        return Failed(f"no reply within {timeout:g} seconds", "timeout", retryable=True)
    why = "details hidden: they could show a secret" if secret else reason
    return Failed(f"could not reach the server ({why})", "unreachable", retryable=True)


def _open(request: urllib.request.Request, secret: bool, timeout: float = TIMEOUT):
    """The response (HTTPError for an error status or a redirect), or Failed if none came."""
    try:
        return _OPENER.open(request, timeout=timeout)
    except urllib.error.HTTPError:
        raise
    except (ValueError, http.client.InvalidURL) as e:   # a bad URL or header value, refused as it sends
        why = "details hidden: they would show a secret" if secret else e
        raise Failed(f"cannot send this request ({why}); a URL or header may not contain spaces "
                     "or control characters — put query values in params=", "invalid_argument") from None
    except (urllib.error.URLError, OSError, http.client.HTTPException) as e:
        raise _no_reply(e, secret, timeout) from None


def _read(response, n: int, timeout: float = TIMEOUT, some: bool = False) -> bytes:
    """Up to n bytes of the body; with 'some', whatever has arrived (at least one byte, unless it ended)."""
    try:
        return response.read1(n) if some else response.read(n)
    except (OSError, http.client.HTTPException) as e:
        raise _no_reply(e, timeout=timeout) from None


def _headers(response) -> dict[str, str]:
    return {k.lower(): v for k, v in (response.headers or {}).items()}


class _Inflater:
    """Undoes gzip or deflate a chunk at a time, never emitting more than asked:
    a small compressed reply can expand to gigabytes."""

    def __init__(self, encoding: str):
        self.encoding, self.first = encoding, True
        self.z = zlib.decompressobj(47)          # gzip or zlib header, detected

    def feed(self, chunk: bytes, limit: int) -> bytes:
        try:
            try:
                out = self.z.decompress(chunk, max(1, limit))
            except zlib.error:
                if not (self.first and self.encoding == "deflate"):
                    raise
                self.z = zlib.decompressobj(-15)  # raw deflate, no header
                out = self.z.decompress(chunk, max(1, limit))
            self.first = False
            return out
        except zlib.error as e:
            raise Failed(f"the server's {self.encoding} data is corrupt: {e}", "bad_response") from None

    def flush(self, limit: int) -> bytes:
        return self.z.flush(max(1, limit)) if not self.z.eof else b""


def _inflater(headers: dict[str, str]) -> _Inflater | None | bool:
    """An _Inflater, None for plain bytes, or False for an encoding we cannot undo."""
    encoding = headers.get("content-encoding", "").strip().lower()
    if encoding in ("", "identity"):
        return None
    return _Inflater(encoding) if encoding in ("gzip", "x-gzip", "deflate") else False


def _chunks(response, inflater: _Inflater | None, room, timeout: float = TIMEOUT, some: bool = False):
    """The body, decoded, chunk by chunk; room() says how much more is wanted."""
    while room() > 0 and not (inflater and inflater.z.eof):     # anything after the end is ignored
        chunk = _read(response, CHUNK, timeout, some)
        if not chunk:
            if inflater:
                yield inflater.flush(room())
            return
        yield inflater.feed(chunk, room()) if inflater else chunk


def _answer(response, cap: int, timeout: float = TIMEOUT) -> dict:
    """A reply as {status, body, headers, truncated}, its body read as text up to cap bytes."""
    headers = _headers(response)
    inflater = _inflater(headers)
    raw = bytearray()
    if inflater is not False:          # an encoding we cannot undo: empty body, the header says why
        for chunk in _chunks(response, inflater, lambda: cap + 1 - len(raw), timeout):
            raw += chunk
    return {"status": response.status, "body": bytes(raw[:cap]).decode("utf-8", errors="replace"),
            "headers": headers, "truncated": len(raw) > cap}


def _parsed(answer: dict) -> Any:
    text = answer["body"]
    if not text.strip():
        return None
    try:
        return jsonlib.loads(text)
    except ValueError as e:
        cut = " (the body was truncated; fetch it with to_file instead)" if answer["truncated"] else ""
        raise Failed(f"the HTTP {answer['status']} reply is not JSON{cut}: {e}; it begins {text[:200]!r}",
                     "bad_response") from None


# --- streams -------------------------------------------------------------------------------

def _stream(request, secret: bool, timeout: float, cap: int):
    """The reply as a stream: {status, headers} first, then the body line by
    line (each with its newline; the last may lack one) as it arrives. The
    request is sent when the first item is asked for; closing the stream
    closes the connection."""
    try:
        response = _open(request, secret, timeout)
    except urllib.error.HTTPError as e:
        response = e                                # an error status is an answer, with a body to stream too
    with response:
        when_closed(lambda: _hang_up(response))     # a reader that lets go mid-read is not kept waiting
        headers = _headers(response)
        yield {"status": response.status, "headers": headers}
        inflater = _inflater(headers)
        if inflater is False:                       # an encoding we cannot undo: the header says why, no body
            return
        charset = response.headers.get_content_charset() or "utf-8"
        try:
            "".encode(charset)
        except LookupError:
            charset = "utf-8"
        total, pending = 0, bytearray()
        for chunk in _chunks(response, inflater, lambda: cap + 1 - total, timeout, some=True):
            total += len(chunk)
            if total > cap:
                raise Failed(f"the reply ran past the {cap}-byte limit for a body", "too_large")
            pending += chunk
            while (cut := pending.find(b"\n")) >= 0:
                if cut > MAX_LINE:
                    raise Failed(f"a line of the reply ran past {MAX_LINE} bytes; net.http streams lines", "too_large")
                yield bytes(pending[:cut + 1]).decode(charset, errors="replace")
                del pending[:cut + 1]
            if len(pending) > MAX_LINE:                 # a line still on its way is cut short too
                raise Failed(f"a line of the reply ran past {MAX_LINE} bytes; net.http streams lines", "too_large")
        if pending:
            yield bytes(pending).decode(charset, errors="replace")


def _hang_up(response) -> None:
    """End the connection under a read that is waiting on it (closing alone would not wake it)."""
    sock = getattr(getattr(response.fp, "raw", None), "_sock", None)
    if sock is not None:
        sock.shutdown(socket.SHUT_RDWR)
        if os.name == "nt":                         # Windows wakes the read only when the socket is really closed,
            socket.close(sock.detach())             # and close() waits for the reader to let go of it first


# --- downloads ----------------------------------------------------------------------------

def _download(request, host: str, scheme: str, shown: str, dest: Path, cap: int, secret: bool,
              timeout: float = TIMEOUT) -> dict:
    """Stream the reply into dest, following redirects that stay on the same
    host over http(s) — never from https down to http."""
    final = shown
    for _ in range(MAX_HOPS + 1):
        try:
            response = _open(request, secret, timeout)
        except urllib.error.HTTPError as e:
            with e:
                location = e.headers.get("location", "")
                hop = urllib.parse.urljoin(request.full_url, location) if location else ""
                hop_scheme = urllib.parse.urlsplit(hop).scheme.lower() if hop else ""
                safe_scheme = hop_scheme == scheme or (scheme == "http" and hop_scheme == "https")
                if e.status in REDIRECTS and hop and host_of(hop) == host and safe_scheme:
                    request, final = _redirected(request, hop, e.status), hop
                    continue
                answer = _answer(e, MAX_BODY, timeout)   # an error, or a hop elsewhere: the plugin re-asks
            return {**answer, "path": "", "bytes": 0,
                    "content_type": answer["headers"].get("content-type", ""), "final_url": final}
        with response:
            return {**_save(response, dest, cap, timeout), "final_url": final}
    raise Failed(f"{shown} redirected more than {MAX_HOPS} times within {host}", "too_many_redirects")


def _redirected(request: urllib.request.Request, url: str, status: int) -> urllib.request.Request:
    """The same request aimed at url; a 301/302/303 turns a POST into a GET without a body."""
    method, data, headers = request.get_method(), request.data, dict(request.headers)
    if status in (301, 302, 303) and method not in ("GET", "HEAD"):
        method, data = "GET", None
        headers.pop("Content-type", None)
    return urllib.request.Request(url, method=method, data=data, headers=headers)


def _save(response, dest: Path, cap: int, timeout: float) -> dict:
    headers = _headers(response)
    inflater = _inflater(headers)
    if inflater is False:
        raise Failed(f"the server sent {headers['content-encoding']}-encoded data, which net.http cannot "
                     "decode; send the header 'Accept-Encoding: identity'", "unsupported")
    declared = headers.get("content-length", "")
    if inflater is None and declared.isdigit() and int(declared) > cap:
        raise _too_large(cap, f"the server says it is {int(declared)} bytes")
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        fd, part = tempfile.mkstemp(dir=dest.parent, prefix=f".{dest.name}.", suffix=".part")
    except OSError as e:
        raise Failed(f"cannot write to {dest}: {e.strerror}", "io_error") from None
    written = 0
    try:
        with os.fdopen(fd, "wb") as out:
            for chunk in _chunks(response, inflater, lambda: cap + 1 - written, timeout):
                written += len(chunk)
                if written > cap:
                    raise _too_large(cap, "the reply ran past it")
                out.write(chunk)
        os.replace(part, dest)
    except OSError as e:
        raise Failed(f"cannot write to {dest}: {e.strerror}", "io_error") from None
    finally:
        if os.path.exists(part):
            os.unlink(part)          # half a file is not a smaller answer
    return {"status": response.status, "headers": headers, "body": "", "truncated": False,
            "path": str(dest), "bytes": written, "content_type": headers.get("content-type", "")}


def _too_large(cap: int, why: str) -> Failed:
    return Failed(f"the download is over its {cap}-byte limit ({why}); raise the kernel setting "
                  "max_download_mb if the file is wanted", "too_large")
