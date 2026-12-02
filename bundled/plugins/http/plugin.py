"""The HTTP front end: Second Brain's web shell, its event stream and the kernel's own calls, over a port on this computer.

It requires nothing and knows no other plugin by name: it is the root of the web front end (docs/WEB_PLAN.md).
The kernel listens on 127.0.0.1 (sdk.net.listen) and calls _request for each request; everything here is routing.

The shell, which holds no secrets and needs no token:

    GET  /                          the shell (web/index.html); so is any other path outside /api, /shell and /kit,
                                    so a deep link or a reload lands in the shell, which routes it
    GET  /shell/<file>              the shell's own scripts and styles (web/shell/), checked with an ETag
    GET  /kit/v1/<file>             the kit pages use (web/kit/v1/): versioned, cached forever
    GET  /sw.js, /manifest.webmanifest, /icon.svg     the service worker and what makes the site installable

The API, JSON in and JSON out:

    GET  /api/health                            {ok, name}; HEAD too
    GET  /api/events                            the one event stream: see below
    GET  /api/dialogs                           the questions waiting for an answer
    POST /api/dialogs/<id>        {answer}      answer one: for a choice, one of its options' "const"
    POST /api/dialogs/<id>    {dismiss: true}   the person closed it (the X): no answer, closed everywhere
    POST /api/ask   {title, body?, schema?, approve?}   202: put a question to the person (sdk.dialog.ask, or
                                                dialog.approve), to try the dialogs; the answer goes to the log

The bridge is one SDK call per request, for the kernel's own calls a client needs:

    POST /api/<capability>/<method>      {arguments by name}   {"value": ...}
    GET  /api/<capability>/<method>                            the same, for a method that takes none

It offers exactly these (the code names each, so the kernel grants them; anything else is 404 "not offered"):
    config      read {key?}, write {key, value}
    approvals   mode, modes, set_mode {name}
    plugins     list, describe {name}, enable {name}, disable {name}
    kinds       defined, list {kind}
    info        list, describe {name}
    fs          list {path, ...} (the path picker)
    paths       get {name}
    app         restart, shutdown
A call that fails answers {"error": message, "code": code} with a fitting status: 400 for bad arguments, 403 when
the kernel refused it, 404 for what is not there, 409 busy, 503 unavailable. Every request counts as the person's own
work (the kernel roots it at "user"): what needs approval asks through the stream.

The event stream. Every event is one "id:" line and one "data:" line of JSON with a "type":
    snapshot      {"type": "snapshot", "dialogs": [...]}: what is open now; forget what you held
    dialog        {"type": "dialog", "dialog": {id, kind, title, body, schema, detail}}: draw it from its schema
                  (kernel/values.py), with an X
    dialog_closed {"type": "dialog_closed", "id"}: answered or closed, on this device or another
    notice        {"type": "notice", ...}: something for the person's attention
A line starting with ":" is a keep-alive. Ids are "<series>.<n>": a client that reconnects with the last one it saw
(the Last-Event-ID header, or ?after=) is sent what it missed, if the last 2,000 events still hold it, and a snapshot
otherwise. The series changes when the plugin loads, so a device always takes a snapshot then.

Who may call: any program on this computer, and pages served from localhost or 127.0.0.1 (or an origin in the setting
allowed_origins); a page from anywhere else is refused, so a site you visit cannot drive Second Brain. A request must
name this computer as its Host (127.0.0.1 or localhost).

Through a proxy (tailscale serve, Caddy): set http.public_url to the address the proxy answers at, such as
https://mini.tailnet.ts.net. Its host then passes the Host check and its origin the Origin check. Every /api request
whose Host is not this computer's came through the proxy and must carry the token, http.secret_token, as
"Authorization: Bearer <token>" or "?token=<token>" (a browser's EventSource cannot send headers); with no token set,
proxied /api requests are refused, since the plugin cannot tell a device on the tailnet from the person. A local
request needs the token only if one is set. Never publish the port to the open internet (tailscale funnel).

It listens on http://localhost:8765 from the start (the setting http.port; 0 turns it off). The first time it listens
on a port the kernel asks the person ("listen for connections on this computer"), and "always" settles it; at
startup nobody is there yet, so it waits, pending, and the console asks as soon as it runs. A new port is listened
on as soon as the setting names it (no reload needed). A port it no longer uses (the setting moved, or went to 0)
refuses every request until a reload or restart frees it.
"""

import json
import posixpath
import re
import secrets
from collections import deque
from threading import Event, Lock
from urllib.parse import parse_qs, unquote, urlsplit

from kernel import Plugin, capability, observe

LOCAL = re.compile(r"^https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$")
STATUS = {"not_found": 404, "invalid_argument": 400, "illegal": 409, "busy": 409, "unavailable": 503, "too_many": 503}
HERE = ("127.0.0.1", "localhost", "[::1]")       # the Host names that mean this computer
BEAT = 15                        # seconds between keep-alives, which is also how soon a closed tab is noticed
RING = 2000                      # events kept for a device that reconnects
MAX_FILE = 2 * 1024 * 1024       # bytes of one served file
SEGMENT = re.compile(r"^[A-Za-z0-9_-][A-Za-z0-9._-]*$")      # one part of a file's path: no "..", nothing hidden
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8",
         ".svg": "image/svg+xml", ".png": "image/png", ".json": "application/json",
         ".webmanifest": "application/manifest+json"}
AT_ROOT = ("sw.js", "manifest.webmanifest", "icon.svg")     # files served at / itself (a service worker's scope is its folder)
SHELL_CSP = ("default-src 'self'; img-src 'self' data: blob:; frame-src 'self'; object-src 'none'; base-uri 'none'; "
             "form-action 'none'")


class Refused(Exception):
    def __init__(self, status, text, code="refused"):
        self.status, self.text, self.code = status, text, code


class Http(Plugin):
    name = "http"
    description = "The web front end: the shell, the kernel's dialogs on every device, and the kernel's own calls, on 127.0.0.1."
    requires = []
    settings = {
        "port": {"type": "integer", "default": 8765, "description": "The port on 127.0.0.1 to listen on; 0 is off. A new port is listened on at once; the old one is freed at the next reload or restart."},
        "allowed_origins": {"type": "string", "default": "", "description": "Web origins besides localhost whose pages may call it, comma-separated (https://app.example.com)."},
        "public_url": {"type": "string", "default": "", "description": "The address a proxy in front answers at (https://mini.tailnet.ts.net): its host and origin are let in, with the token."},
        "secret_token": {"type": "string", "writeOnly": True, "default": "", "description": "Required on every /api request that came through a proxy; if set, on local ones too: 'Authorization: Bearer <token>' or ?token=<token>."},
    }

    def on_load(self, sdk):
        self._lock = Lock()                  # guards _dialogs
        self._streams = Lock()               # guards _subs, _seq and _ring, and keeps the events in order on every stream
        self._dialogs = {}                   # dialog id -> {"dialog", "done", "answer"}: asked here, not yet answered
        self._subs = set()                   # the ids of the replies left open as event streams
        self._series = secrets.token_hex(4)  # a new series each load: a device holding an id from another takes a snapshot
        self._seq = 0
        self._ring = deque(maxlen=RING)      # (n, frame) of the last events
        self._ports = set()                  # the ports listened on since loading (a listener stays until the plugin unloads)
        if self.settings.get("port"):        # 0: off
            self._listen(sdk, self.settings["port"])

    @observe("settings")
    def heard(self, sdk, event):
        """A new port is listened on now, which is when the kernel asks the person; an old one refuses requests (_check)."""
        name, value = event["setting"], event["value"]
        if name == "port" and value and value not in self._ports:
            try:
                self._listen(sdk, value)
            except (sdk.Failed, sdk.Denied) as exc:
                sdk.log.warning(f"http: could not listen on port {value}: {exc}")
        elif name == "port":
            sdk.log.info(f"http: port {'off' if not value else value}; a port no longer used is freed at the next reload or restart")

    def _listen(self, sdk, port):
        sdk.net.listen(port, "_request")
        if not self._ports:
            sdk.timers.every(BEAT, "_beat")
        self._ports.add(port)
        sdk.log.info(f"the HTTP front end listens on http://127.0.0.1:{port}")

    def on_unload(self, sdk):
        with self._lock:
            waiting, self._dialogs = list(self._dialogs.values()), {}
        for entry in waiting:
            entry["gone"] = True             # not answered here, and nobody can now: the kernel passes us over
            entry["done"].set()

    # --- one request ------------------------------------------------------------------------------

    def _request(self, sdk, request):
        origin, public = request["headers"].get("origin", ""), urlsplit(str(self.settings.get("public_url") or "").strip())
        allowed = [o.strip().rstrip("/") for o in str(self.settings.get("allowed_origins") or "").split(",") if o.strip()]
        if public.scheme and public.netloc:
            allowed.append(f"{public.scheme}://{public.netloc}")
        welcome = bool(LOCAL.match(origin)) or origin.lower() in [a.lower() for a in allowed]
        cors = {"Access-Control-Allow-Origin": origin, "Vary": "Origin",
                "Access-Control-Allow-Headers": "Content-Type, Authorization, Last-Event-ID",
                "Access-Control-Allow-Methods": "GET, POST, OPTIONS", "Access-Control-Max-Age": "600"} if welcome else {}
        api = request["path"] == "/api" or request["path"].startswith("/api/")
        try:
            if origin and not welcome:
                raise Refused(403, f"pages from {origin} may not call Second Brain; the setting http.allowed_origins names who may")
            self._check(request, public.hostname or "", api)
            if request["method"] == "OPTIONS":
                return {"status": 204, "headers": cors}
            if not api:
                return self._file(sdk, request)
            status, answer = self._route(sdk, request)
        except Refused as exc:
            status, answer = exc.status, {"error": exc.text, "code": exc.code}
        except sdk.Denied as exc:
            status, answer = 403, {"error": str(exc), "code": exc.code}
        except sdk.Failed as exc:
            status, answer = STATUS.get(exc.code, 500), {"error": str(exc), "code": exc.code}
        if isinstance(answer, bytes):        # a stream's first frames: the reply stays open
            return {"status": 200, "stream": True, "body": answer,
                    "headers": {**cors, "Content-Type": "text/event-stream", "Cache-Control": "no-cache"}}
        return {"status": status, "headers": {**cors, "Content-Type": "application/json"}, "body": json.dumps(answer)}

    def _check(self, request, public, api):
        """Refuse a Host that is neither this computer's nor the proxy's (a site that points its own name here); an /api
        request through the proxy must carry the token, a local one only if there is one. The shell's files are public."""
        host, _, port = request["headers"].get("host", "").rpartition(":")
        if not host or "]" in port:                       # no port in it ([::1] alone)
            host, port = request["headers"].get("host", ""), ""
        local = host.lower() in HERE
        if not local and host.lower() != public.lower():
            raise Refused(403, "call Second Brain as 127.0.0.1 or localhost, or as the address in the setting http.public_url")
        now = self.settings.get("port")
        if local and port.isdigit() and int(port) != now:  # a port it used to listen on, kept until a reload frees it
            raise Refused(503, f"Second Brain's HTTP front end is on port {now} now" if now else
                          "Second Brain's HTTP front end is turned off (the setting http.port is 0)", "unavailable")
        token = self.settings.get("secret_token") or ""
        if request["method"] == "OPTIONS" or not api or (local and not token):
            return
        if not token:
            raise Refused(401, "requests through the proxy need a token, and none is set: set http.secret_token", "unauthorized")
        if token not in (parse_qs(request["query"]).get("token", [""])[0], request["headers"].get("authorization", "")[7:]):
            raise Refused(401, "this needs the token: send 'Authorization: Bearer <token>'", "unauthorized")

    def _route(self, sdk, request):
        method, parts = request["method"], [unquote(p) for p in request["path"].strip("/").split("/")][1:]
        if method not in ("GET", "HEAD", "POST"):
            raise Refused(405, f"{method} is not used here; GET reads and POST acts", "invalid_argument")
        get = method != "POST"
        if not parts and get:
            return 200, {"name": "Second Brain", "see": ["/api/health", "/api/events", "/api/dialogs"]}
        if parts == ["health"] and get:
            return 200, {"ok": True, "name": "Second Brain"}
        if parts == ["events"] and get:
            return 200, self._open(sdk, request)
        if parts == ["dialogs"] and get:
            with self._lock:
                return 200, [entry["dialog"] for entry in self._dialogs.values()]
        if len(parts) == 2 and parts[0] == "dialogs" and not get:
            return 200, self._answer(sdk, parts[1], self._body(request))
        if parts == ["ask"] and not get:
            return 202, self._try(sdk, self._body(request))
        if len(parts) == 2 and f"{parts[0]}.{parts[1]}" in self._offered(sdk):
            return 200, {"value": self._bridge(sdk, f"{parts[0]}.{parts[1]}", {} if get else self._body(request))}
        if len(parts) == 2:
            raise Refused(404, f"{parts[0]}.{parts[1]} is not offered over HTTP; the http plugin's description lists what is "
                               "(sdk.plugins.describe('http'))", "not_found")
        raise Refused(404, f"there is no {method} {request['path']} here; the routes are in the http plugin's description "
                           "(sdk.plugins.describe('http'))", "not_found")

    # --- the shell's files -------------------------------------------------------------------------

    def _file(self, sdk, request):
        """One of the shell's files; any path that names none is the shell itself, which routes it in the browser."""
        if request["method"] not in ("GET", "HEAD"):
            raise Refused(405, f"{request['method']} is not used here; the API is under /api", "invalid_argument")
        parts, forever = [unquote(p) for p in request["path"].split("/")[1:]], False
        if parts[0] == "shell" and len(parts) > 1:
            folder, rest = "web/shell", parts[1:]
        elif parts[:2] == ["kit", "v1"] and len(parts) > 2:
            folder, rest, forever = "web/kit/v1", parts[2:], True
        elif parts[0] in ("shell", "kit"):
            raise Refused(404, f"there is no {request['path']} here", "not_found")
        elif len(parts) == 1 and parts[0] in AT_ROOT:
            folder, rest = "web", parts
        else:
            folder, rest = "web", ["index.html"]
        kind = TYPES.get(posixpath.splitext(rest[-1])[1].lower())
        if not kind or not all(SEGMENT.match(p) for p in rest):
            raise Refused(404, f"there is no {request['path']} here", "not_found")
        here = sdk.paths.get("self")
        path = f"{here}/{folder}/{'/'.join(rest)}"
        info = sdk.fs.stat(path)
        if not info["is_file"] or info["size"] > MAX_FILE:
            raise Refused(404, f"there is no {request['path']} here", "not_found")
        tag = f'"{info["mtime"]:x}-{info["size"]:x}"'
        headers = {"ETag": tag, "X-Content-Type-Options": "nosniff",
                   "Cache-Control": "public, max-age=31536000, immutable" if forever else "no-cache"}
        if rest == ["index.html"]:
            headers["Content-Security-Policy"] = SHELL_CSP
        if request["headers"].get("if-none-match") == tag:
            return {"status": 304, "headers": headers}
        return {"status": 200, "headers": {**headers, "Content-Type": kind}, "body": sdk.fs.read_bytes(path)}

    # --- the bridge: one SDK call per request --------------------------------------------------------

    @staticmethod
    def _offered(sdk):
        """Every call the bridge offers, each written out so the kernel sees it and the person's approval of
        the plugin covers it. A call the person has not allowed still asks them, as any plugin's would."""
        return {
            "config.read": lambda **kw: sdk.config.read(**kw),
            "config.write": lambda **kw: sdk.config.write(**kw),
            "approvals.mode": lambda **kw: sdk.approvals.mode(**kw),
            "approvals.modes": lambda **kw: sdk.approvals.modes(**kw),
            "approvals.set_mode": lambda **kw: sdk.approvals.set_mode(**kw),
            "plugins.list": lambda **kw: sdk.plugins.list(**kw),
            "plugins.describe": lambda **kw: sdk.plugins.describe(**kw),
            "plugins.enable": lambda **kw: sdk.plugins.enable(**kw),
            "plugins.disable": lambda **kw: sdk.plugins.disable(**kw),
            "kinds.defined": lambda **kw: sdk.kinds.defined(**kw),
            "kinds.list": lambda **kw: sdk.kinds.list(**kw),
            "info.list": lambda **kw: sdk.info.list(**kw),
            "info.describe": lambda **kw: sdk.info.describe(**kw),
            "fs.list": lambda **kw: sdk.fs.list(**kw),
            "paths.get": lambda **kw: sdk.paths.get(**kw),
            "app.restart": lambda **kw: sdk.app.restart(**kw),
            "app.shutdown": lambda **kw: sdk.app.shutdown(**kw),
        }

    def _bridge(self, sdk, name, kw):
        """Make the call 'name' with the arguments 'kw', as the person's own work in this front end."""
        try:
            value = self._offered(sdk)[name](**kw)
        except TypeError as exc:                      # the lambda took the arguments: the names did not fit
            raise Refused(400, f"{name} does not take these arguments: {exc}", "invalid_argument")
        try:
            json.dumps(value)
        except (TypeError, ValueError):
            if hasattr(value, "close"):
                value.close()
            raise Refused(400, f"{name} answers a stream or a handle, which cannot be sent as JSON", "invalid_argument") from None
        return value

    @staticmethod
    def _body(request):
        try:
            body = json.loads(request["body"] or b"{}")
        except ValueError:
            body = None
        if not isinstance(body, dict):
            raise Refused(400, "the body must be a JSON object, like {\"answer\": \"yes\"}", "invalid_argument")
        return body

    # --- trying the dialogs ----------------------------------------------------------------------------

    def _try(self, sdk, body):
        """Put a question to the person on a thread of ours, so the request does not wait for the answer."""
        title, schema = body.get("title"), body.get("schema")
        if not isinstance(title, str) or not title.strip() or (schema is not None and not isinstance(schema, dict)):
            raise Refused(400, 'send {"title": "...", "body"?: "...", "schema"?: {...}, "approve"?: true}', "invalid_argument")
        try:
            sdk.threading.start("_put", {"title": title, "body": str(body.get("body") or ""), "schema": schema,
                                         "approve": body.get("approve") is True})
        except sdk.Failed as exc:
            if exc.code != "too_many":
                raise
            raise Refused(503, "too many questions are waiting; answer one first", "busy") from None
        return {"asked": True}

    def _put(self, sdk, title, body, schema, approve):
        try:
            answer = sdk.dialog.approve(title) if approve else sdk.dialog.ask(title, body, schema)
        except sdk.Failed as exc:
            sdk.log.info(f"http: the question {title!r} could not be asked: {exc}")
            return
        shown = "(a secret)" if (schema or {}).get("writeOnly") and answer is not None else repr(answer)
        sdk.log.info(f"http: the question {title!r} was answered {shown}")

    # --- the event stream -------------------------------------------------------------------------------

    def _open(self, sdk, request):
        """Leave this request's reply open as the event stream; the first frames (as bytes) are what it missed, or a
        snapshot. Registered and built under the lock _emit holds, so no event falls between the two."""
        # The header first: EventSource sends it on its own reconnects, newer than the ?after= it was opened with.
        after = request["headers"].get("last-event-id", "") or parse_qs(request["query"]).get("after", [""])[0]
        series, _, n = after.partition(".")
        with self._streams:
            self._subs.add(request["id"])
            oldest = self._ring[0][0] if self._ring else self._seq + 1
            if series == self._series and n.isdigit() and oldest - 1 <= int(n) <= self._seq:
                first = [frame for seq, frame in self._ring if seq > int(n)]
            else:
                with self._lock:
                    dialogs = [entry["dialog"] for entry in self._dialogs.values()]
                first = [_frame(f"{self._series}.{self._seq}", {"type": "snapshot", "dialogs": dialogs})]
        return (": connected\n\n" + "".join(first)).encode("utf-8")

    def _emit(self, sdk, item):
        """Number an event, keep it for devices that reconnect, and send it to every stream; those gone are forgotten."""
        with self._streams:
            self._seq += 1
            frame = _frame(f"{self._series}.{self._seq}", item)
            self._ring.append((self._seq, frame))
            gone = [id for id in self._subs if not sdk.net.push(id, frame)]
            self._subs.difference_update(gone)

    def _beat(self, sdk):
        """A keep-alive to every stream, which is how one whose client has gone is noticed."""
        with self._streams:
            gone = [id for id in self._subs if not sdk.net.push(id, ": still here\n\n")]
            self._subs.difference_update(gone)

    # --- the kernel's dialogs, and notices ----------------------------------------------------------

    @capability("http", kind="dialog")
    def ask(self, sdk, dialog):
        """Put a question from the kernel (an approval, a plugin's question) on every stream, and wait for POST /dialogs/<id>."""
        if dialog.get("kind") == "cancel":
            with self._lock:
                entry = self._dialogs.pop(dialog.get("id"), None)
            if entry:
                entry["done"].set()
                self._emit(sdk, {"type": "dialog_closed", "id": dialog.get("id")})
            return None
        with self._streams:
            connected = bool(self._subs)
        if not connected:                                 # nobody is connected: leave it to the other front ends
            raise sdk.Failed("no browser is connected", "unavailable")
        entry = {"dialog": dialog, "done": Event(), "answer": None}
        with self._lock:
            self._dialogs[dialog["id"]] = entry
        self._emit(sdk, {"type": "dialog", "dialog": dialog})
        entry["done"].wait()
        if entry.get("gone"):
            raise sdk.Failed("the HTTP front end stopped before it was answered", "unavailable")
        return entry["answer"]                            # None: the person closed it

    def _answer(self, sdk, id, body):
        with self._lock:
            entry = self._dialogs.get(id)
            dialog, answer = (entry or {}).get("dialog"), body.get("answer")
            if entry is None:
                raise Refused(404, "that question is not open (any more); GET /api/dialogs lists the open ones", "not_found")
            if body.get("dismiss") is True:                # the X: declined
                answer = None
            elif "answer" not in body:
                raise Refused(400, 'send {"answer": ...}, or {"dismiss": true} for the X', "invalid_argument")
            elif sdk.dialog.check(dialog, answer):        # the kernel's own check: what fits, it takes
                raise Refused(400, f"that answer does not fit: {sdk.dialog.check(dialog, answer)}", "invalid_argument")
            del self._dialogs[id]
            entry["answer"] = answer
        entry["done"].set()
        self._emit(sdk, {"type": "dialog_closed", "id": id})
        return {"answered": body.get("dismiss") is not True}

    @capability("http", kind="frontend", display_name="HTTP", supports_streams=True)
    def show(self, sdk, event):
        """A notice for the person (a turn that ended unseen, say): to every device, as an event of the type "notice"."""
        self._emit(sdk, {**(event if isinstance(event, dict) else {"text": str(event)}), "type": "notice"})
        return None


def _frame(id, item):
    """One server-sent event, with its id, so a client that reconnects is sent what it missed."""
    return f"id: {id}\ndata: {json.dumps(item)}\n\n"
