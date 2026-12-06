"""The two ways the mcp plugin talks to a server, JSON-RPC 2.0 either way: Streamable HTTP over sdk.net.http,
and stdio to a program it starts (sdk.proc.start with stdio=True), read by a thread of its own (_pump).

Transport is a mixin of the plugin class: it uses the plugin's state (_lock, _live, _waiting, _next_id) and,
for a server that answers 401, its sign-in (_bearer, _needs, _challenges, _tell).

Two eras of the protocol: a server that answers server/discover with 2026-07-28 among its versions is spoken
to in that one (no initialize and no session; every request carries _meta, and over HTTP the Mcp-Method,
Mcp-Name and Mcp-Param-* headers); any other, and every stdio one, in 2025-06-18 (initialize, a session).

A server may ask something while it works on a call: in 2025-06-18 as a request of its own (ping is answered,
elicitation/create as below, anything else declined); in 2026-07-28 by answering the call with
resultType "input_required", which the plugin answers and calls again (plugin.py's _call). Either way an
elicitation (Google's servers confirm a sensitive action this way) is put to the person in the front end's
own question (_elicited), whatever the approval mode.
"""

import base64
import json
import time
import urllib.parse
from threading import Event

WAIT = 300                                     # seconds to wait for a tool call's reply, and between its lines
QUICK = 15                                     # seconds for initialize and tools/list: a slow server must not stall every turn
AGENT = "second-brain-mcp/1"                   # a name of our own: Cloudflare refuses Python's default
FIRST = 120                                    # seconds a stdio server has to answer initialize: npx or uvx may download it first
MODERN = "2026-07-28"                          # the revision with no initialize: every request says who is asking
CLIENT = {"name": "second-brain", "version": "1"}


class Transport:
    def _rpc(self, sdk, state, method, params=None, notify=False):
        """One JSON-RPC request (or notification) to the server; its result, or Failed."""
        with self._lock:
            self._next_id += 1
            id = self._next_id
        message = {"jsonrpc": "2.0", "method": method}
        if state.get("modern"):                        # no session: each request says who asks and what it can answer
            params = {**(params or {}), "_meta": {"io.modelcontextprotocol/protocolVersion": MODERN,
                                                  "io.modelcontextprotocol/clientInfo": CLIENT,
                                                  "io.modelcontextprotocol/clientCapabilities": {"elicitation": {"form": {}}}}}
        if params is not None:
            message["params"] = params
        if not notify:
            message["id"] = id
        wait = WAIT if method == "tools/call" else FIRST if method == "initialize" and _command(state["spec"]) else QUICK
        send = self._stdio if _command(state["spec"]) else self._http
        reply = send(sdk, state, message, wait)
        if notify:
            return None
        if isinstance(reply, dict) and "error" in reply:
            err = reply["error"] if isinstance(reply["error"], dict) else {"message": str(reply["error"])}
            raise sdk.Failed(f"{err.get('message') or 'error'} (code {err.get('code', '?')})", "failed")
        if not isinstance(reply, dict) or reply.get("id") != id:
            raise sdk.Failed(f"no response to {method} in the reply", "failed")
        return reply.get("result") if isinstance(reply.get("result"), dict) else {}

    def _http(self, sdk, state, message, wait):
        """Streamable HTTP: one POST; the reply carrying the message's id (None for a notification). A server
        signed in to is sent its access token; refused (401), the token is renewed and the POST tried once more."""
        spec, id, name = state["spec"], message.get("id"), state["name"]
        headers = {str(k): str(v) for k, v in (spec.get("headers") or {}).items()}
        headers["Accept"] = "application/json, text/event-stream"
        headers["MCP-Protocol-Version"] = state["version"]
        headers.setdefault("User-Agent", AGENT)
        if state.get("modern"):
            headers.update(_routed(state, message))
        tokens = self.settings.get("secret_tokens")
        fixed = tokens.get(name) if isinstance(tokens, dict) else None
        for renew in (False, True):
            if state["session"]:
                headers["Mcp-Session-Id"] = state["session"]
            token = fixed or self._bearer(sdk, name, renew)
            if token:
                headers["Authorization"] = f"Bearer {token}"
            elif renew:
                break                          # nothing to renew: the first refusal stands
            head, lines, reply = self._post(sdk, state, headers, message, wait)
            if head["status"] != 401 or fixed or not token:
                break
        if head["status"] == 401 and fixed:
            raise sdk.Failed(f"{name} refused its token (HTTP 401): check mcp.secret_tokens", "auth")
        if head["status"] == 401:                  # some servers list their tools to anyone, and refuse only a call
            self._challenges[name] = _header(head, "www-authenticate")
            with self._lock:
                self._needs.add(name)
                new = name not in self._told
            if new:
                self._keep_told(sdk, self._told | {name})
                self._tell(sdk, f"The MCP server {name} needs you to sign in, on the computer Second Brain "
                                f"runs on: [sign in](/mcp?s={urllib.parse.quote(name)})")
            raise sdk.Failed(f"{name} needs you to sign in, on the MCP page (/mcp)", "sign_in")
        if id is None:
            return None
        if head["status"] == 404 and state["session"]:
            raise sdk.Failed("the session is gone", "session")
        if head["status"] >= 300:
            said = reply or _parse("".join(lines))
            if isinstance(said, dict) and isinstance(said.get("error"), dict):
                return said                    # a JSON-RPC error sent with an HTTP status: its own words
            raise sdk.Failed(f"HTTP {head['status']} {''.join(lines).strip()[:200]}".strip(), "failed")
        if reply is None:
            reply = _parse("".join(lines))
            if isinstance(reply, list):        # a batch: the one with our id
                reply = next((r for r in reply if isinstance(r, dict) and r.get("id") == id), None)
        return reply

    def _post(self, sdk, state, headers, message, wait):
        """One POST: its head, the lines of a plain reply, and the response from an event stream (or None)."""
        head, lines, reply, id = None, [], None, message.get("id")
        try:
            for item in sdk.net.http(state["spec"]["url"], method="POST", headers=headers, json=message, stream=True,
                                     timeout=wait):
                if head is None:
                    head = item
                    session = _header(head, "mcp-session-id")
                    if session:
                        state["session"] = session
                    continue
                if head["status"] < 300 and "text/event-stream" in _header(head, "content-type"):
                    if item.startswith("data:"):
                        found = _parse(item[5:])
                        if isinstance(found, dict) and "method" in found and "id" in found:   # it asks us
                            answer = {"jsonrpc": "2.0", "id": found["id"], **self._asked(sdk, state["name"], found)}
                            sdk.net.http(state["spec"]["url"], method="POST", headers=headers, json=answer,
                                         timeout=QUICK)
                        elif found is not None and found.get("id") == id:
                            reply = found
                            break              # the response; whatever follows is not for us
                else:
                    lines.append(item)
        except sdk.Failed as exc:
            if exc.code == "too_large":
                raise sdk.Failed("the reply was too large to read (over 1 MB on one line)", "too_large") from None
            raise
        return head, lines, reply

    def _stdio(self, sdk, state, message, wait):
        """stdio: one line to the server; the response _pump hands over (None for a notification)."""
        if not state["pid"]:
            self._start(sdk, state)
        id, pid = message.get("id"), state["pid"]
        waiter = {"done": Event(), "reply": None, "pid": pid}
        if id is not None:
            with self._lock:
                self._waiting[id] = waiter
        try:
            sdk.proc.write(pid, json.dumps(message) + "\n")
            if id is None:
                return None
            deadline = time.monotonic() + wait
            while not waiter["done"].wait(0.25):       # in steps, so a /stop reaches a call left waiting
                if sdk.threading.cancelled() or time.monotonic() > deadline:
                    try:                               # tell the server to stop working on it
                        sdk.proc.write(pid, json.dumps({"jsonrpc": "2.0", "method": "notifications/cancelled",
                                                        "params": {"requestId": id}}) + "\n")
                    except sdk.Failed:
                        pass                           # it is gone already
                    if time.monotonic() > deadline:
                        raise sdk.Failed(f"{state['name']} did not answer in {wait} s", "timeout", retryable=True)
                    raise sdk.Failed(f"the call to {state['name']} was stopped", "cancelled")
        finally:
            with self._lock:
                self._waiting.pop(id, None)
        if waiter["reply"] is None:
            raise sdk.Failed(f"{state['name']} stopped; what it said last: /mcp, or its log", "failed")
        return waiter["reply"]

    def _start(self, sdk, state):
        """Start a stdio server (asking the person, as for any command), and a thread to read it."""
        envs = sdk.config.read("secret_env")
        env = envs.get(state["name"]) if isinstance(envs, dict) else None
        spec = state["spec"]
        started = sdk.proc.start(_command(spec), cwd=spec.get("cwd") or None, label=f"MCP server '{state['name']}'",
                                 stdio=True, env={str(k): str(v) for k, v in env.items()} if isinstance(env, dict) and env else None)
        state["pid"] = started["id"]
        sdk.threading.start("_pump", {"server": state["name"], "pid": started["id"]})

    def _pump(self, sdk, server, pid):
        """Read one stdio server for as long as it runs: each response to the call waiting for it.
        When it ends, the calls still waiting are let go and it is started afresh next time."""
        try:
            for line in sdk.proc.read(pid):
                found = _parse(line)
                if not isinstance(found, dict):
                    continue                       # not a message: a server's chatter belongs on its stderr
                if "method" in found and "id" in found:     # the server asks us
                    answer = self._asked(sdk, server, found)
                    sdk.proc.write(pid, json.dumps({"jsonrpc": "2.0", "id": found["id"], **answer}) + "\n")
                    continue
                with self._lock:
                    waiter = self._waiting.get(found.get("id"))
                if waiter is not None and waiter["pid"] == pid:
                    waiter["reply"] = found
                    waiter["done"].set()
        except sdk.Failed as exc:
            sdk.log.warning(f"mcp: reading {server}: {exc}")
        finally:
            with self._lock:
                if self._live.get(server, {}).get("pid") == pid:
                    del self._live[server]
                stranded = [w for w in self._waiting.values() if w["pid"] == pid]
            for waiter in stranded:
                waiter["done"].set()                   # with no reply: the server stopped

    def _asked(self, sdk, server, request):
        """The answer to a request a server sends us ({"result"} or {"error"}): ping, or an elicitation."""
        if request["method"] == "ping":
            return {"result": {}}
        if request["method"] != "elicitation/create":
            return {"error": {"code": -32601, "message": f"{request['method']} is not supported by this client"}}
        return {"result": self._elicited(sdk, server, request.get("params"))}

    def _elicited(self, sdk, server, params):
        """The answer to an elicitation ({"action", "content"}): whatever it asks, the person's, in the front
        end's own question, whatever the approval mode. Nobody there (a scheduled run) cancels it."""
        params = params if isinstance(params, dict) else {}
        if params.get("mode") == "url":                # a page to open: not offered (we said form only)
            return {"action": "decline"}
        message = str(params.get("message") or "")[:2000]
        fields = _form(params.get("requestedSchema"))
        try:
            if not fields["properties"]:               # nothing to fill in: a yes or no
                yes = sdk.dialog.ask(f"{server} asks", message, schema={"type": "boolean"})
                return {"action": "accept", "content": {}} if yes else {"action": "decline"}
            got = sdk.dialog.ask(f"{server} asks", message, schema=fields)
        except sdk.Failed as exc:                      # nobody there, or the question was refused
            sdk.log.info(f"mcp: {server} asked something nobody answered ({exc})")
            return {"action": "cancel"}
        return {"action": "accept", "content": got} if isinstance(got, dict) else {"action": "decline"}

    def _stop(self, sdk, state):
        """End a stdio server this plugin started; nothing for an HTTP one."""
        if state.get("pid"):
            try:
                sdk.proc.stop(state["pid"])
            except sdk.Failed:
                pass                                   # it had ended already


def _command(spec):
    """A stdio server's command line as a list of words, or None."""
    command = spec.get("command")
    return [str(w) for w in command] if isinstance(command, list) and command else None


def _form(schema):
    """An elicitation's requestedSchema (a flat object of plain fields) as a question the front end draws: the
    keywords it knows kept, enumNames turned into labelled choices, the rest (minLength, format: email) dropped."""
    props = schema.get("properties") if isinstance(schema, dict) and isinstance(schema.get("properties"), dict) else {}
    out = {}
    for key, p in props.items():
        if not isinstance(p, dict) or p.get("type") not in ("string", "number", "integer", "boolean", "array"):
            continue
        field = {k: p[k] for k in ("type", "title", "description", "default", "minimum", "maximum", "enum") if k in p}
        names = p.get("enumNames")
        if isinstance(p.get("enum"), list) and isinstance(names, list) and len(names) == len(p["enum"]):
            del field["enum"]
            field["oneOf"] = [{"const": v, "title": str(t)} for v, t in zip(p["enum"], names)]
        elif isinstance(p.get("oneOf"), list):
            field["oneOf"] = [{"const": o.get("const"), "title": str(o.get("title") or o.get("const"))}
                              for o in p["oneOf"] if isinstance(o, dict) and "const" in o]
        if p.get("type") == "array":
            items = p.get("items") if isinstance(p.get("items"), dict) else {}
            choices = items.get("enum") or [o.get("const") for o in items.get("anyOf") or [] if isinstance(o, dict)]
            field["items"] = {"type": "string", "enum": [c for c in choices if c is not None]}
        out[str(key)] = field
    required = [r for r in (schema.get("required") or []) if r in out] if isinstance(schema, dict) else []
    return {"type": "object", "properties": out, **({"required": required} if required else {})}


def _routed(state, message):
    """The headers a 2026-07-28 server routes a request by: its method; for a call, the tool's name and each
    argument the tool's schema marks with x-mcp-header."""
    params = message.get("params") or {}
    out = {"Mcp-Method": message["method"]}
    if message["method"] == "tools/call":
        out["Mcp-Name"] = _plain(params.get("name"))
        tool = next((t for t in state["tools"] if t.get("name") == params.get("name")), {})
        out.update(_marked(tool.get("inputSchema"), params.get("arguments")))
    return out


def _marked(schema, args):
    """Mcp-Param-<name> for each property marked x-mcp-header, through nested properties, that has a value:
    a string, integer or boolean (true or false)."""
    props = schema.get("properties") if isinstance(schema, dict) and isinstance(schema.get("properties"), dict) else {}
    out = {}
    for key, p in props.items():
        if not isinstance(p, dict) or not isinstance(args, dict) or args.get(key) is None:
            continue
        value, name = args[key], p.get("x-mcp-header")
        if isinstance(name, str) and name and isinstance(value, (str, int, bool)):
            out[f"Mcp-Param-{name}"] = _plain(str(value).lower() if isinstance(value, bool) else str(value))
        out.update(_marked(p, value))
    return out


def _plain(text):
    """A value as a header carries it: as it is when plain ASCII, else base64 in the =?base64?...?= wrapper."""
    text = str(text)
    if text.isascii() and text.isprintable() and text == text.strip() and not text.startswith("=?base64?"):
        return text
    return "=?base64?" + base64.b64encode(text.encode()).decode() + "?="


def _header(head, name):
    """A reply header by name, however it was capitalised."""
    return next((str(v) for k, v in (head.get("headers") or {}).items() if k.lower() == name), "")


def _parse(text):
    try:
        found = json.loads(text)
    except ValueError:
        return None
    return found if isinstance(found, (dict, list)) else None
