"""The HTTP front end: Second Brain for a web or desktop client, over a port on this computer.

The kernel listens on 127.0.0.1 (sdk.net.listen) and calls _request for each request; everything
here is routing. JSON in, JSON out; what happens in a conversation arrives as server-sent events.
Every route is under /api; "/" is the web page in ui/ (index.html, and its files as /ui/<name>),
read afresh on each request, so an edit shows at the next reload. The curated routes do more than
one call each:

    GET  /api/health                                {ok, name}; HEAD too
    GET  /api/conversations                         [{id, title, created, parent, running}], oldest first
    POST /api/conversations              {title?}   201 {id, title}
    GET  /api/conversations/<id>                    {id, title, running, nodes: [...]}
    POST /api/conversations/<id>/messages  {text}   202 {node}: appended, and a turn started unless one is
                                                    running (a running turn reads it at its next step)
    POST /api/conversations/<id>/stop               {stopped}
    GET  /api/conversations/<id>/events             the stream: see below. ?after=<node id> (or the
                                                    Last-Event-ID header) first replays the nodes after it
    GET  /api/events                                the stream of dialogs and notices only
    GET  /api/dialogs                               the questions waiting for an answer
    POST /api/dialogs/<id>               {answer}   answer one: for a choice, one of its options' "answer"

The bridge is one SDK call per request, for everything else a client needs:

    POST /api/<capability>/<method>      {arguments by name}   {"value": ...}
    GET  /api/<capability>/<method>                            the same, for a method that takes none

It offers exactly these (the code names each, so the kernel grants them; anything else is 404
"not offered over HTTP"):
    conversations   create, act, read, phase, fork, undo, redo, list, title, showing, publish, notify, fire
                    (follow is a stream: use /api/conversations/<id>/events)
    kinds           list {kind}; call {kind, name, args} for the kinds "tool" and "command" (a
                    /command takes {"conversation", "args"}: kinds.list("command") shows each one)
    config          read {key?}, write {key, value}
    approvals       mode, modes, set_mode {name}
    plugins         list, describe {name}, validate {path}, load {name}, unload {name}, reload {name}
    info            list, describe {name}
    scripts         list
    timers          list
    app             restart
    files           list {conversation, turn?} (when the files plugin is loaded)
A call that fails answers {"error": message, "code": code} with a fitting status: 400 for bad
arguments, 403 when the kernel refused it, 404 for what is not there, 409 busy, 503 unavailable.
A value that cannot be sent as JSON (a stream, a handle) is a 400 that points at the event stream.
Every request counts as the person's own work (the kernel roots it at "user"): what needs approval
asks through the stream, and the answer goes to POST /api/dialogs/<id>.

Every frame of a stream is one "data:" line of JSON with a "type":
    node          {"type": "node", "node": {id, kind, body, ...}}: appended to the conversation
    text, reasoning, tool_call, tool_result, done, hook_failed, undo, redo: as the agent publishes them
    dialog        {"type": "dialog", "dialog": {id, kind, title, body, type, options, default, detail}}
    dialog_closed {"type": "dialog_closed", "id"}: answered, here or on another front end
    notice        a turn ended in a conversation nobody is showing (on /api/events only)
A line starting with ":" is a keep-alive. An error is {"error": text, "code": code} with a fitting status.

Who may call: any program on this computer, and pages served from localhost or 127.0.0.1 (or an
origin in the setting allowed_origins); a page from anywhere else is refused, so a site you visit
cannot drive the agent. A request must name this computer as its Host (127.0.0.1 or localhost).

Through a proxy (tailscale serve, Caddy): set http.public_url to the address the proxy answers at,
such as https://mini.tailnet.ts.net. Its host then passes the Host check and its origin the Origin
check. Every request whose Host is not this computer's came through the proxy and must carry the
token, http.secret_token, as "Authorization: Bearer <token>" or "?token=<token>" (a browser's
EventSource cannot send headers); with no token set, proxied requests are refused, since the
plugin cannot tell a device on the tailnet from the person. A local request needs the token only
if one is set. Never publish the port to the open internet (tailscale funnel).

It is off until the setting http.port names a port (8765, say). It listens as soon as the setting
names one (no reload needed); the first time it listens there the kernel asks the person ("listen
for connections on this computer"), and "always" settles it. A port it no longer uses (the setting
moved, or went back to 0) refuses every request until a reload or restart frees it.
"""

import json
import re
from threading import Event, Lock
from urllib.parse import parse_qs, unquote, urlsplit

from kernel import Plugin, capability, observe

LOCAL = re.compile(r"^https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$")
STATUS = {"not_found": 404, "invalid_argument": 400, "illegal": 409, "busy": 409, "unavailable": 503, "too_many": 503}
HERE = ("127.0.0.1", "localhost", "[::1]")       # the Host names that mean this computer
PAGES = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8",
         ".js": "text/javascript; charset=utf-8", ".svg": "image/svg+xml"}   # what ui/ may serve
BEAT = 15                        # seconds between keep-alives, which is also how soon a closed tab is noticed
EVERYTHING = ""                  # the key of the streams that follow no conversation (GET /events)


class Page(str):
    """A file of the web page, with its content type: sent as it is, not as JSON."""
    kind = "text/html; charset=utf-8"


class Refused(Exception):
    def __init__(self, status, text, code="refused"):
        self.status, self.text, self.code = status, text, code


class Http(Plugin):
    name = "http"
    description = "The HTTP front end: conversations, turns and dialogs as JSON on 127.0.0.1, events as SSE."
    requires = ["conversations", "agent"]
    settings = {
        "port": {"default": 0, "description": "The port on 127.0.0.1 to listen on, such as 8765; 0 is off. A new port is listened on at once; the old one is freed at the next reload or restart."},
        "allowed_origins": {"default": "", "description": "Web origins besides localhost whose pages may call it, comma-separated (https://app.example.com)."},
        "public_url": {"default": "", "description": "The address a proxy in front answers at (https://mini.tailnet.ts.net): its host and origin are let in, with the token."},
        "secret_token": {"default": "", "description": "Required on every request that came through a proxy; if set, on local ones too: 'Authorization: Bearer <token>' or ?token=<token>."},
    }

    def on_load(self, sdk):
        self._lock = Lock()
        self._subs = {}                      # conversation (or EVERYTHING) -> the ids of the replies left open for it
        self._follows = {}                   # conversation -> its follow stream (None while the relay thread starts)
        self._turning = {}                   # conversation -> the gate of our turn thread for it (set once its words are in)
        self._dialogs = {}                   # dialog id -> {"dialog", "done", "answer"}: asked here, not yet answered
        self._ports = set()                  # the ports listened on since loading (a listener stays until the plugin unloads)
        if self.settings.get("port"):        # off until the person names a port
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
            streams, self._follows = [s for s in self._follows.values() if s is not None], {}
        for entry in waiting:
            entry["done"].set()              # unanswered here: the kernel passes us over
        for stream in streams:
            stream.close()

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
        try:
            if origin and not welcome:
                raise Refused(403, f"pages from {origin} may not call Second Brain; the setting http.allowed_origins names who may")
            self._check(request, public.hostname or "")
            if request["method"] == "OPTIONS":
                return {"status": 204, "headers": cors}
            status, answer = self._route(sdk, request)
        except Refused as exc:
            status, answer = exc.status, {"error": exc.text, "code": exc.code}
        except sdk.Denied as exc:
            status, answer = 403, {"error": str(exc), "code": exc.code}
        except sdk.Failed as exc:
            status, answer = STATUS.get(exc.code, 500), {"error": str(exc), "code": exc.code}
        if isinstance(answer, Page):
            return {"status": status, "headers": {"Content-Type": answer.kind, "Cache-Control": "no-cache"}, "body": str(answer)}
        if isinstance(answer, bytes):        # a stream's first frames: the reply stays open
            return {"status": 200, "stream": True, "body": answer,
                    "headers": {**cors, "Content-Type": "text/event-stream", "Cache-Control": "no-cache"}}
        return {"status": status, "headers": {**cors, "Content-Type": "application/json"}, "body": json.dumps(answer)}

    def _check(self, request, public):
        """Refuse a Host that is neither this computer's nor the proxy's (a site that points its own name here); a request
        through the proxy must carry the token, a local one only if there is one."""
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
        if request["method"] == "OPTIONS" or (local and not token):
            return
        if not token:
            raise Refused(401, "requests through the proxy need a token, and none is set: set http.secret_token", "unauthorized")
        if token not in (parse_qs(request["query"]).get("token", [""])[0], request["headers"].get("authorization", "")[7:]):
            raise Refused(401, "this needs the token: send 'Authorization: Bearer <token>'", "unauthorized")

    def _route(self, sdk, request):
        method, parts = request["method"], [unquote(p) for p in request["path"].strip("/").split("/")]
        if method not in ("GET", "HEAD", "POST"):
            raise Refused(405, f"{method} is not used here; GET reads and POST acts", "invalid_argument")
        get = method != "POST"
        if get and (parts == [""] or parts[0] == "ui" and len(parts) == 2):
            return 200, self._page(sdk, parts[1] if parts[0] == "ui" else "index.html")
        if parts == ["api"] and get:
            return 200, {"name": "Second Brain", "see": ["/api/health", "/api/conversations", "/api/dialogs", "/api/events"]}
        if parts[0] != "api" or len(parts) == 1:
            raise Refused(404, f"there is no {method} {request['path']} here; the routes are under /api (sdk.plugins.describe('http'))", "not_found")
        parts = parts[1:]
        if parts == ["health"] and get:
            return 200, {"ok": True, "name": "Second Brain"}
        if len(parts) == 2 and f"{parts[0]}.{parts[1]}" in self._offered(sdk):
            return 200, {"value": self._bridge(sdk, f"{parts[0]}.{parts[1]}", {} if get else self._body(request))}
        if parts == ["conversations"]:
            if get:
                return 200, [self._listed(sdk, row) for row in sdk.conversations.list()]
            c = sdk.conversations.create(str(self._body(request).get("title") or ""))
            return 201, {"id": c, "title": self._row(sdk, c)["title"]}
        if parts == ["events"] and get:
            return 200, self._open(sdk, request, EVERYTHING)
        if parts == ["dialogs"] and get:
            with self._lock:
                return 200, [entry["dialog"] for entry in self._dialogs.values()]
        if len(parts) == 2 and parts[0] == "dialogs" and not get:
            return 200, self._answer(sdk, parts[1], self._body(request))
        if parts[0] == "conversations" and 2 <= len(parts) <= 3:
            c, what = parts[1], (parts[2] if len(parts) == 3 else "")
            row = self._row(sdk, c)                       # not_found for a conversation there is not
            if not what and get:
                return 200, {**self._listed(sdk, row), "nodes": sdk.conversations.read(c)}
            if what == "events" and get:
                return 200, self._open(sdk, request, c)
            if what == "messages" and not get:
                return 202, {"node": self._say(sdk, c, self._body(request).get("text"))}
            if what == "stop" and not get:
                return 200, {"stopped": bool(sdk.agent.stop(c))}
        if len(parts) == 2 and parts[0] not in ("conversations", "dialogs"):
            raise Refused(404, f"{parts[0]}.{parts[1]} is not offered over HTTP; the http plugin's description lists what is "
                               "(sdk.plugins.describe('http'))", "not_found")
        raise Refused(404, f"there is no {method} {request['path']} here; the routes are in the http plugin's description "
                           "(sdk.plugins.describe('http'))", "not_found")

    @staticmethod
    def _page(sdk, name):
        """One file of the web page in ui/, by its plain name (no folders)."""
        suffix = name[name.rfind("."):] if "." in name else ""
        if not re.fullmatch(r"[A-Za-z0-9_-]+\.[a-z]+", name) or suffix not in PAGES:
            raise Refused(404, f"there is no page file {name!r}", "not_found")
        try:
            page = Page(sdk.fs.read(f"{sdk.paths.get('self')}/ui/{name}"))
        except sdk.Failed:
            raise Refused(404, f"there is no page file {name!r}", "not_found") from None
        page.kind = PAGES[suffix]
        return page

    # --- the bridge: one SDK call per request --------------------------------------------------------

    @staticmethod
    def _offered(sdk):
        """Every call the bridge offers, each written out so the kernel sees it and the person's approval of
        the plugin covers it. A call the person has not allowed still asks them, as any plugin's would."""
        return {
            "conversations.create": lambda **kw: sdk.conversations.create(**kw),
            "conversations.act": lambda **kw: sdk.conversations.act(**kw),
            "conversations.read": lambda **kw: sdk.conversations.read(**kw),
            "conversations.phase": lambda **kw: sdk.conversations.phase(**kw),
            "conversations.fork": lambda **kw: sdk.conversations.fork(**kw),
            "conversations.undo": lambda **kw: sdk.conversations.undo(**kw),
            "conversations.redo": lambda **kw: sdk.conversations.redo(**kw),
            "conversations.list": lambda **kw: sdk.conversations.list(**kw),
            "conversations.title": lambda **kw: sdk.conversations.title(**kw),
            "conversations.follow": lambda **kw: sdk.conversations.follow(**kw),
            "conversations.showing": lambda **kw: sdk.conversations.showing(**kw),
            "conversations.publish": lambda **kw: sdk.conversations.publish(**kw),
            "conversations.notify": lambda **kw: sdk.conversations.notify(**kw),
            "conversations.fire": lambda **kw: sdk.conversations.fire(**kw),
            "kinds.list": lambda **kw: sdk.kinds.list(**kw),
            "kinds.call": lambda kind="", name="", args=None: (
                sdk.kinds.call("tool", name, args) if kind == "tool" else sdk.kinds.call("command", name, args)
                if kind == "command" else _not_here(f"kinds.call reaches the kinds 'tool' and 'command' over HTTP, not {kind!r}")),
            "config.read": lambda **kw: sdk.config.read(**kw),
            "config.write": lambda **kw: sdk.config.write(**kw),
            "approvals.mode": lambda **kw: sdk.approvals.mode(**kw),
            "approvals.modes": lambda **kw: sdk.approvals.modes(**kw),
            "approvals.set_mode": lambda **kw: sdk.approvals.set_mode(**kw),
            "plugins.list": lambda **kw: sdk.plugins.list(**kw),
            "plugins.describe": lambda **kw: sdk.plugins.describe(**kw),
            "plugins.validate": lambda **kw: sdk.plugins.validate(**kw),
            "plugins.load": lambda **kw: sdk.plugins.load(**kw),
            "plugins.unload": lambda **kw: sdk.plugins.unload(**kw),
            "plugins.reload": lambda **kw: sdk.plugins.reload(**kw),
            "plugins.enable": lambda **kw: sdk.plugins.enable(**kw),
            "plugins.disable": lambda **kw: sdk.plugins.disable(**kw),
            "info.list": lambda **kw: sdk.info.list(**kw),
            "info.describe": lambda **kw: sdk.info.describe(**kw),
            "scripts.list": lambda **kw: sdk.scripts.list(**kw),
            "timers.list": lambda **kw: sdk.timers.list(**kw),
            "app.restart": lambda **kw: sdk.app.restart(**kw),
            "files.list": lambda **kw: sdk.files.list(**kw),
        }

    def _bridge(self, sdk, name, kw):
        """Make the call 'name' with the arguments 'kw', as the person's own work in this front end."""
        tags = {"by": "user", "frontend": "http"}
        if isinstance(kw.get("conversation"), str):
            tags["conversation"] = kw["conversation"]
        try:
            with sdk.scope(**tags):
                value = self._offered(sdk)[name](**kw)
        except TypeError as exc:                      # the lambda took the arguments: the names did not fit
            raise Refused(400, f"{name} does not take these arguments: {exc}", "invalid_argument")
        try:
            json.dumps(value)
        except (TypeError, ValueError):
            if hasattr(value, "close"):
                value.close()
            raise Refused(400, f"{name} answers a stream or a handle, which cannot be sent as JSON; what happens in a "
                               "conversation is on GET /api/conversations/<id>/events", "invalid_argument") from None
        return value

    @staticmethod
    def _body(request):
        try:
            body = json.loads(request["body"] or b"{}")
        except ValueError:
            body = None
        if not isinstance(body, dict):
            raise Refused(400, "the body must be a JSON object, like {\"text\": \"hello\"}", "invalid_argument")
        return body

    def _row(self, sdk, c):
        for row in sdk.conversations.list():
            if row["conversation"] == c:
                return row
        raise Refused(404, "there is no such conversation; GET /conversations lists them", "not_found")

    @staticmethod
    def _listed(sdk, row):
        return {"id": row["conversation"], "title": row["title"], "created": row.get("created"),
                "parent": row.get("parent_conversation"), "running": bool(sdk.agent.status(row["conversation"])["running"])}

    # --- saying something, and the turn it starts ---------------------------------------------------

    def _say(self, sdk, c, text):
        if not isinstance(text, str) or not text.strip():
            raise Refused(400, "say something: {\"text\": \"hello\"}", "invalid_argument")
        with sdk.scope(by="user", frontend="http", conversation=c):
            with self._lock:                              # the turn's thread first, waiting at its gate: if there is
                gate = None if c in self._turning else self._turning.setdefault(c, Event())   # none to be had, nothing is recorded
            if gate:
                try:
                    self._thread(sdk, "_turns", c)
                except BaseException:
                    with self._lock:
                        del self._turning[c]              # no thread came of it: the next message starts one
                    raise
            try:
                return sdk.conversations.act(c, "UserSaid", {"text": text})
            finally:
                if gate:
                    gate.set()                            # (if the words were refused, the thread finds nothing to answer)

    @staticmethod
    def _thread(sdk, method, c):
        try:
            sdk.threading.start(method, {"c": c})
        except sdk.Failed as exc:
            if exc.code != "too_many":
                raise
            raise Refused(503, "too many conversations are being followed or answered at once; close a stream, "
                               "or wait for a turn to end", "busy") from None

    def _turns(self, sdk, c):
        """Drive turns on c until the person's last words are answered; the streams show them."""
        gate = self._turning.get(c)
        try:
            gate.wait()
            while True:
                with self._lock:                          # decided under the lock _say checks
                    if not self._unanswered(sdk, c):
                        return
                with sdk.scope(by="user", frontend="http", conversation=c):
                    try:
                        for _event in sdk.agent.turn(c):
                            pass
                    except sdk.Failed as exc:
                        if exc.code != "busy":            # busy: someone else (the console) is driving it, and reads our words
                            self._send(sdk, c, {"type": "done", "reason": "error", "detail": str(exc)})
                        return
        finally:
            with self._lock:
                if self._turning.get(c) is gate:
                    del self._turning[c]

    @staticmethod
    def _unanswered(sdk, c):
        """Whether the person spoke after the turn ended (words sent just as it closed)."""
        for node in reversed(sdk.conversations.read(c)):
            if node["kind"] == "TurnEnded":
                return False
            if node["kind"] == "UserSaid" and not node["body"].get("hook"):
                return True
        return False

    # --- the streams --------------------------------------------------------------------------------

    def _open(self, sdk, request, c):
        """Leave this request's reply open as a stream for c; the first frames (as bytes) are what it missed."""
        after = parse_qs(request["query"]).get("after", [""])[0] or request["headers"].get("last-event-id", "")
        with self._lock:
            self._subs.setdefault(c, set()).add(request["id"])
            start = c != EVERYTHING and c not in self._follows
            if start:
                self._follows[c] = None
            first = [{"type": "dialog", "dialog": entry["dialog"]} for entry in self._dialogs.values()]
        try:
            if start:
                self._thread(sdk, "_relay", c)
        except BaseException:                             # no follower came of it: leave nothing half-registered
            with self._lock:
                left = self._subs.pop(c, set()) - {request["id"]}
                self._follows.pop(c, None)
            for id in left:                               # (streams opened for c in the same instant: they reconnect)
                sdk.net.close(id)
            raise
        if after and c != EVERYTHING:                     # registered first, so nothing falls between the two; a node
            nodes = sdk.conversations.read(c)             # may arrive twice, and carries its id
            ids = [n["id"] for n in nodes]
            first = [{"type": "node", "node": n} for n in nodes[ids.index(after) + 1 if after in ids else 0:]] + first
        return (": connected\n\n" + "".join(_frame(item) for item in first)).encode("utf-8")

    def _relay(self, sdk, c):
        """Follow conversation c for as long as a stream wants it, and pass on what happens."""
        stream = None
        try:
            stream = sdk.conversations.follow(c)
            with self._lock:
                self._follows[c] = stream
            for item in stream:
                if "kind" in item:
                    self._send(sdk, c, {"type": "node", "node": item})
                elif item.get("type") != "node":          # the agent also publishes some of its nodes: once is enough
                    self._send(sdk, c, item)
                with self._lock:
                    if not self._subs.get(c):             # the last one left
                        self._follows.pop(c, None)
                        break
        except sdk.Failed as exc:
            sdk.log.debug(f"http: stopped following a conversation: {exc}")
        finally:
            with self._lock:
                cut = self._follows.get(c) is stream
                left = self._subs.pop(c, set()) if cut else ()
                if cut:
                    del self._follows[c]
            for id in left:                               # the follow was cut under them: they reconnect
                sdk.net.close(id)

    def _send(self, sdk, c, item, everywhere=False):
        """One frame to the streams of c (or of every conversation); those that have gone are forgotten."""
        chunk = item if isinstance(item, str) else _frame(item)
        with self._lock:
            ids = [(key, id) for key, ids in self._subs.items() if everywhere or key == c for id in ids]
        gone = [(key, id) for key, id in ids if not sdk.net.push(id, chunk)]
        with self._lock:
            for key, id in gone:
                self._subs.get(key, set()).discard(id)

    def _beat(self, sdk):
        """A keep-alive to every stream, which is how one whose client has gone is noticed; a
        conversation nobody watches any more is no longer followed (so it is no longer "shown")."""
        self._send(sdk, None, ": still here\n\n", everywhere=True)
        with self._lock:
            idle = [c for c, stream in self._follows.items() if stream is not None and not self._subs.get(c)]
            streams = [self._follows.pop(c) for c in idle]
        for stream in streams:
            stream.close()

    # --- the kernel's dialogs, and notices ----------------------------------------------------------

    @capability("http", kind="dialog")
    def ask(self, sdk, dialog):
        """Put a question from the kernel (an approval, a plugin's question) on every stream, and wait for POST /dialogs/<id>."""
        if dialog.get("kind") == "cancel":
            with self._lock:
                entry = self._dialogs.pop(dialog.get("id"), None)
            if entry:
                entry["done"].set()
                self._send(sdk, None, {"type": "dialog_closed", "id": dialog.get("id")}, everywhere=True)
            return None
        entry = {"dialog": dialog, "done": Event(), "answer": None}
        with self._lock:
            if not any(self._subs.values()):              # nobody is connected: leave it to the other front ends
                return None
            self._dialogs[dialog["id"]] = entry
        self._send(sdk, None, {"type": "dialog", "dialog": dialog}, everywhere=True)
        entry["done"].wait()
        return entry["answer"]

    def _answer(self, sdk, id, body):
        with self._lock:
            entry = self._dialogs.get(id)
            dialog, answer = (entry or {}).get("dialog"), body.get("answer")
            if entry is None:
                raise Refused(404, "that question is not open (any more); GET /dialogs lists the open ones", "not_found")
            kind = dialog.get("type")
            fits = (any(answer == o["answer"] and type(answer) is type(o["answer"]) for o in dialog.get("options") or [])
                    if kind == "choice" else isinstance(answer, bool) if kind == "boolean" else isinstance(answer, str)
                    if kind in ("text", "secret") else isinstance(answer, (int, float) if kind == "number" else int) and not isinstance(answer, bool))
            if not fits:
                raise Refused(400, f"{{\"answer\": ...}} must be a {kind} answer to this question"
                              + (": one of " + ", ".join(json.dumps(o["answer"]) for o in dialog["options"]) if kind == "choice" else ""),
                              "invalid_argument")
            del self._dialogs[id]
            entry["answer"] = answer
        entry["done"].set()
        self._send(sdk, None, {"type": "dialog_closed", "id": id}, everywhere=True)
        return {"answered": True}

    @capability("http", kind="frontend", display_name="HTTP", supports_streams=True)
    def show(self, sdk, event):
        """A notice for a conversation nobody is showing: to the streams of GET /events."""
        self._send(sdk, EVERYTHING, event)
        return None


def _not_here(text):
    raise Refused(404, text, "not_found")


def _frame(item):
    """One server-sent event: a node carries its id, so a client that reconnects is sent what it missed."""
    mark = f"id: {item['node']['id']}\n" if item.get("type") == "node" else ""
    return f"{mark}data: {json.dumps(item)}\n\n"
