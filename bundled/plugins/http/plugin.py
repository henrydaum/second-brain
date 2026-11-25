"""The HTTP front end: Second Brain for a web or desktop client on this computer.

The kernel listens on 127.0.0.1 (sdk.net.listen) and calls _request for each request; everything
here is routing. JSON in, JSON out; what happens in a conversation arrives as server-sent events.

    GET  /conversations                        [{id, title, created, parent, running}], oldest first
    POST /conversations             {title?}   201 {id, title}
    GET  /conversations/<id>                   {id, title, running, nodes: [...]}
    POST /conversations/<id>/messages  {text}  202 {node}: appended, and a turn started unless one is
                                               running (a running turn reads it at its next step)
    POST /conversations/<id>/stop              {stopped}
    GET  /conversations/<id>/events            the stream: see below. ?after=<node id> (or the
                                               Last-Event-ID header) first replays the nodes after it
    GET  /events                               the stream of dialogs and notices only
    GET  /dialogs                              the questions waiting for an answer
    POST /dialogs/<id>              {answer}   answer one: for a choice, one of its options' "answer"

Every frame of a stream is one "data:" line of JSON with a "type":
    node          {"type": "node", "node": {id, kind, body, ...}}: appended to the conversation
    text, reasoning, tool_call, tool_result, done, hook_failed, undo: as the agent publishes them
    dialog        {"type": "dialog", "dialog": {id, kind, title, body, type, options, default, detail}}
    dialog_closed {"type": "dialog_closed", "id"}: answered, here or on another front end
    notice        a turn ended in a conversation nobody is showing (on /events only)
A line starting with ":" is a keep-alive. An error is {"error": text, "code": code} with a fitting status.

Who may call: any program on this computer, and pages served from localhost or 127.0.0.1 (or an
origin in the setting allowed_origins); a page from anywhere else is refused, so a site you visit
cannot drive the agent. If the setting secret_token is set, every request must carry it, as
"Authorization: Bearer <token>" or "?token=<token>" (a browser's EventSource cannot send headers).

It is off until the setting http.port names a port (8765, say). The first time it listens there the
kernel asks the person ("listen for connections on this computer"); "always" settles it.
"""

import json
import re
from threading import Event, Lock
from urllib.parse import parse_qs, unquote

from kernel import Plugin, capability

LOCAL = re.compile(r"^https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$")
STATUS = {"not_found": 404, "invalid_argument": 400, "illegal": 409, "busy": 409, "unavailable": 503}
BEAT = 15                        # seconds between keep-alives, which is also how soon a closed tab is noticed
EVERYTHING = ""                  # the key of the streams that follow no conversation (GET /events)


class Refused(Exception):
    def __init__(self, status, text, code="refused"):
        self.status, self.text, self.code = status, text, code


class Http(Plugin):
    name = "http"
    description = "The HTTP front end: conversations, turns and dialogs as JSON on 127.0.0.1, events as SSE."
    requires = ["conversations", "agent"]
    settings = {
        "port": {"default": 0, "description": "The port on 127.0.0.1 to listen on, such as 8765; 0 is off. Reload the plugin (or restart) after a change."},
        "allowed_origins": {"default": "", "description": "Web origins besides localhost whose pages may call it, comma-separated (https://app.example.com)."},
        "secret_token": {"default": "", "description": "If set, every request must carry it: 'Authorization: Bearer <token>' or ?token=<token>."},
    }

    def on_load(self, sdk):
        self._lock = Lock()
        self._subs = {}                      # conversation (or EVERYTHING) -> the ids of the replies left open for it
        self._follows = {}                   # conversation -> its follow stream (None while the relay thread starts)
        self._turning = {}                   # conversation -> the gate of our turn thread for it (set once its words are in)
        self._dialogs = {}                   # dialog id -> {"dialog", "done", "answer"}: asked here, not yet answered
        port = self.settings.get("port")
        if not port:                         # off until the person names a port
            return
        sdk.net.listen(port, "_request")
        sdk.timers.every(BEAT, "_beat")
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
        origin = request["headers"].get("origin", "")
        allowed = [o.strip().rstrip("/") for o in str(self.settings.get("allowed_origins") or "").split(",") if o.strip()]
        welcome = bool(LOCAL.match(origin)) or origin in allowed
        cors = {"Access-Control-Allow-Origin": origin, "Vary": "Origin",
                "Access-Control-Allow-Headers": "Content-Type, Authorization, Last-Event-ID",
                "Access-Control-Allow-Methods": "GET, POST, OPTIONS", "Access-Control-Max-Age": "600"} if welcome else {}
        try:
            if origin and not welcome:
                raise Refused(403, f"pages from {origin} may not call Second Brain; the setting http.allowed_origins names who may")
            self._check(request)
            if request["method"] == "OPTIONS":
                return {"status": 204, "headers": cors}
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

    def _check(self, request):
        """Refuse a name that is not this computer's (a site that points its own name here), then ask for the token if one is set."""
        host = request["headers"].get("host", "").rpartition(":")[0] or request["headers"].get("host", "")
        if host not in ("127.0.0.1", "localhost", "[::1]"):
            raise Refused(403, "call Second Brain as 127.0.0.1 or localhost")
        token = self.settings.get("secret_token") or ""
        given = parse_qs(request["query"]).get("token", [""])[0]
        if token and request["method"] != "OPTIONS" and token not in (given, request["headers"].get("authorization", "")[7:]):
            raise Refused(401, "this needs the token: send 'Authorization: Bearer <token>'", "unauthorized")

    def _route(self, sdk, request):
        method, parts = request["method"], [unquote(p) for p in request["path"].strip("/").split("/")]
        if method not in ("GET", "POST"):
            raise Refused(405, f"{method} is not used here; GET reads and POST acts", "invalid_argument")
        get = method == "GET"
        if parts == [""] and get:
            return 200, {"name": "Second Brain", "see": ["/conversations", "/dialogs", "/events"]}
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
        raise Refused(404, f"there is no {method} {request['path']} here; the routes are in the http plugin's description "
                           "(sdk.plugins.describe('http'))", "not_found")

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
                    if kind == "text" else isinstance(answer, (int, float) if kind == "number" else int) and not isinstance(answer, bool))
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


def _frame(item):
    """One server-sent event: a node carries its id, so a client that reconnects is sent what it missed."""
    mark = f"id: {item['node']['id']}\n" if item.get("type") == "node" else ""
    return f"{mark}data: {json.dumps(item)}\n\n"
