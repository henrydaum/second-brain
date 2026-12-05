"""The mcp plugin (bundled/plugins/mcp): MCP servers' tools offered to the agent through two tools, over both
transports, against fakes on this computer: a Python script for stdio, a server on 127.0.0.1 for HTTP.

Plugin tests (see tests/README.md): the agent is offered two tools however many servers there are, one
to search the servers' tools and one to call them; the tools of each kind of server are found and called; a stdio
server is started in the background by the context note's listing, gets its API key through env, is answered
when it pings, lets go of a call that is stopped, is started again after it exits, and ends when
the plugin stops. A question a server asks during a call is put to the person, even when every
approval is free. A tool with a view (MCP Apps) is kept with its call, for the chat to draw, and the view may call
only the tools its server offers views; a tool only views may call is never offered to the model.
"""
import base64
import hashlib
import json
import queue
import sys
import textwrap
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from kernel import installs, paths, store
from kernel.dispatch import Dispatcher
from kernel.lifecycle import Lifecycle
from kernel.security import Chain
from kernel import Failed

STDIO_SERVER = textwrap.dedent('''
    import json, os, sys

    def send(message):
        sys.stdout.write(json.dumps(message) + "\\n")
        sys.stdout.flush()

    TOOLS = [{"name": "echo", "description": "Say it back.",
              "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}}},
             {"name": "quit", "description": "Stop.", "inputSchema": {"type": "object", "properties": {}}},
             {"name": "hang", "description": "Never answer.", "inputSchema": {"type": "object", "properties": {}}}]
    for line in sys.stdin:
        m = json.loads(line)
        if "id" not in m or "method" not in m:
            continue                                   # a notification
        if m["method"] == "initialize":
            send({"jsonrpc": "2.0", "id": m["id"], "result": {"protocolVersion": "2025-06-18",
                  "capabilities": {"tools": {}}, "serverInfo": {"name": "fake", "version": "1"}}})
        elif m["method"] == "tools/list":
            send({"jsonrpc": "2.0", "id": m["id"], "result": {"tools": TOOLS}})
        elif m["params"]["name"] == "quit":
            os._exit(0)
        elif m["params"]["name"] == "hang":
            continue
        else:
            send({"jsonrpc": "2.0", "id": "p1", "method": "ping"})        # the server asks first,
            pong = json.loads(sys.stdin.readline())                       # and waits for the answer
            print("chatter on stderr", file=sys.stderr, flush=True)
            text = m["params"]["arguments"].get("text", "") + os.environ.get("FAKE_KEY", "")
            if pong.get("id") != "p1" or "result" not in pong:
                text = "no pong"
            send({"jsonrpc": "2.0", "id": m["id"], "result": {"content": [{"type": "text", "text": text}]}})
''')


STOPPER = textwrap.dedent('''
    from kernel import Plugin, capability

    class Stopper(Plugin):
        name = "stopper"

        @capability("stopper")
        def stop_a_hang(self, sdk):
            """What /stop does to a tool call: cancel the thread it runs on."""
            t = sdk.threading.start("_hang")
            if sdk.threading.join([t], 3.0) is not None:
                return "it answered"
            sdk.threading.cancel(t)
            try:
                sdk.threading.join([t], 5.0)
            except sdk.Failed as exc:
                return exc.code
            return "still waiting"

        @capability("stopper")
        def call_tool(self, sdk, tool: str, args: dict):
            """A call as the agent makes one: through a plugin, so it is judged (the person's own are not)."""
            return sdk.kinds.call("tool", "mcp.mcp_call", {"tool": tool, "args": args})

        def _hang(self, sdk):
            return sdk.kinds.call("tool", "mcp.mcp_call", {"tool": "local/hang", "args": {}})
''')


# Answers as the person would: a plugin's question yes, if the server's own words reached them; an
# approval "always", noting what it was asked.
SCREEN = textwrap.dedent('''
    from kernel import Plugin, capability

    class Screen(Plugin):
        name = "screen"

        @capability("screen", kind="dialog")
        def show(self, sdk, dialog: dict):
            if dialog["kind"] == "approval":
                if dialog["title"] == "Call an MCP tool":             # not the website it reaches, say
                    self.seen = getattr(self, "seen", []) + [dialog["body"]]
                return "always"
            return dialog["schema"]["type"] == "boolean" and dialog["body"] == "Send the mail?"

        @capability("screen")
        def asked(self, sdk) -> list:
            return getattr(self, "seen", [])
''')


OAUTH = {"valid": set(), "forms": []}           # the access tokens /secure/mcp takes; the token requests made
ANSWERS = queue.Queue()                         # what the client answered the server's questions


APPS_ASKED = []                                 # what the client said it can do, at /apps/mcp's initialize


def apps(m):
    """A server whose tool 'chart' has a view; 'poll' is for that view only, 'plain' has none and is the model's only."""
    if m["method"] == "initialize":
        APPS_ASKED.append(m["params"]["capabilities"])
        return {"protocolVersion": "2025-06-18", "capabilities": {"tools": {}, "resources": {}}}
    if m["method"] == "tools/list":
        view = "ui://apps/chart.html"
        return {"tools": [
            {"name": "chart", "title": "A chart", "description": "Draw it.", "_meta": {"ui": {"resourceUri": view}},
             "inputSchema": {"type": "object", "properties": {"n": {"type": "integer"}}}},
            {"name": "poll", "description": "For the chart.", "inputSchema": {"type": "object", "properties": {}},
             "_meta": {"ui": {"resourceUri": view, "visibility": ["app"]}}},
            {"name": "plain", "description": "No view.", "inputSchema": {"type": "object", "properties": {}},
             "_meta": {"ui": {"visibility": ["model"]}}}]}
    if m["method"] == "resources/read":
        return {"contents": [{"uri": m["params"]["uri"], "mimeType": "text/html;profile=mcp-app",
                              "text": "<p>chart</p>", "_meta": {"ui": {"prefersBorder": False}}}]}
    name = m["params"]["name"]
    return {"content": [{"type": "text", "text": f"{name} done"}],
            "structuredContent": {"tool": name, "args": m["params"]["arguments"]}}


class Handler(BaseHTTPRequestHandler):
    """A Streamable HTTP server with one tool, echo, and a session; at /secure/mcp the same behind a sign-in,
    with the documents that say where it is, a registration endpoint and a token endpoint."""
    def log_message(self, *args):
        pass

    def send(self, status, data, headers=None):
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        base = f"http://127.0.0.1:{self.server.server_address[1]}"
        if self.path.startswith("/v0.1/servers?"):                             # the MCP registry: part of the name
            search = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(self.path).query))["search"]
            return self.send(200, {"servers": [{"server": s} for s in REGISTRY if search in s["name"]], "metadata": {}})
        docs = {"/.well-known/oauth-protected-resource/secure/mcp":
                    {"resource": f"{base}/secure/mcp", "authorization_servers": [base], "scopes_supported": ["files:read"]},
                "/.well-known/oauth-authorization-server":
                    {"issuer": base, "authorization_endpoint": f"{base}/authorize", "token_endpoint": f"{base}/token",
                     "registration_endpoint": f"{base}/register"}}
        self.send(200, docs[self.path]) if self.path in docs else self.send(404, {})

    def do_POST(self):
        base = f"http://127.0.0.1:{self.server.server_address[1]}"
        raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if self.path == "/register":
            return self.send(201, {"client_id": "reg-1", **json.loads(raw)})
        if self.path == "/token":
            form = dict(urllib.parse.parse_qsl(raw.decode()))
            OAUTH["forms"].append(form)
            if form.get("grant_type") == "authorization_code" and form.get("code") == "c1":
                OAUTH["valid"].add("a1")
                return self.send(200, {"access_token": "a1", "refresh_token": "r1", "expires_in": 3600})
            if form.get("grant_type") == "refresh_token" and form.get("refresh_token") == "r1":
                OAUTH["valid"].add("a2")
                return self.send(200, {"access_token": "a2", "expires_in": 3600})
            return self.send(400, {"error": "invalid_grant"})
        m = json.loads(raw)
        guarded = self.path == "/secure/mcp" or (self.path == "/calls/mcp" and m.get("method") == "tools/call")
        if guarded and self.headers.get("Authorization", "")[7:] not in OAUTH["valid"]:   # /calls: like Gmail's
            return self.send(401, {}, {"WWW-Authenticate": f'Bearer resource_metadata='
                                                           f'"{base}/.well-known/oauth-protected-resource/secure/mcp"'})
        if "method" not in m:                                                   # an answer to our question
            ANSWERS.put(m)
        if "id" not in m or "method" not in m:
            self.send_response(202)
            self.end_headers()
            return
        if self.path == "/apps/mcp":
            return self.send(200, {"jsonrpc": "2.0", "id": m["id"], "result": apps(m)})
        result = {"initialize": {"protocolVersion": "2025-06-18", "capabilities": {"tools": {}}},
                  "tools/list": {"tools": [{"name": "echo", "description": "Say it back.",
                                            "inputSchema": {"type": "object", "properties": {}}}]}}.get(m["method"])
        if m["method"] == "tools/call" and m["params"]["arguments"]["text"] == "ask first":
            return self.ask(m)
        if m["method"] == "tools/call":
            ok = self.headers.get("Mcp-Session-Id") == "s1"
            result = {"content": [{"type": "text", "text": m["params"]["arguments"]["text"] if ok else "no session"}]}
            if m["params"]["arguments"]["text"] == "a picture":
                result["content"].append({"type": "image", "mimeType": "image/png", "data": "iVBORw=="})
        body = json.dumps({"jsonrpc": "2.0", "id": m["id"], "result": result}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        if m["method"] == "initialize":
            self.send_header("Mcp-Session-Id", "s1")
        self.end_headers()
        self.wfile.write(body)

    def ask(self, m):
        """As Google's servers do before a sensitive action: ask the person (elicitation) in the call's
        event stream, wait for the answer, then reply with what was answered."""
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        question = {"message": "Send the mail?", "requestedSchema": {"type": "object", "properties": {}}}
        self.wfile.write(f"data: {json.dumps({'jsonrpc': '2.0', 'id': 'q1', 'method': 'elicitation/create', 'params': question})}\n\n".encode())
        self.wfile.flush()
        answer = ANSWERS.get(timeout=20)
        text = answer["result"]["action"] if answer.get("id") == "q1" else "wrong id"
        reply = {"jsonrpc": "2.0", "id": m["id"], "result": {"content": [{"type": "text", "text": text}]}}
        self.wfile.write(f"data: {json.dumps(reply)}\n\n".encode())


REGISTRY = [   # as the MCP registry lists them, in name order: a helper, the publisher's own, one it cannot reach
    {"name": "ai.someone/thing-helper", "packages": [{"registryType": "npm", "identifier": "thing-helper", "version": "1.0",
                                                     "transport": {"type": "stdio"}, "environmentVariables": [
                                                         {"name": "THING_KEY", "isSecret": True, "isRequired": True}]}]},
    {"name": "com.thing/mcp", "remotes": [{"type": "streamable-http", "url": "https://mcp.thing.com/mcp"}]},
    {"name": "io.github.old/thing", "remotes": [{"type": "sse", "url": "https://old.example/sse"}]},
]


@pytest.fixture
def life(tmp_path, logfile, monkeypatch):
    http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    script = tmp_path / "fake_server.py"
    script.write_text(STDIO_SERVER)
    paths.relocate(tmp_path / "data")                         # no bundled=: the real bundled plugins load
    paths.ensure_layout()
    (paths.WORKSPACE.path / "plugins").mkdir(parents=True, exist_ok=True)
    (paths.WORKSPACE.path / "plugins" / "stopper.py").write_text(STOPPER)
    (paths.WORKSPACE.path / "plugins" / "screen.py").write_text(SCREEN)
    monkeypatch.setattr(installs, "PIP", lambda args: (0, ""))
    base = f"http://127.0.0.1:{http.server_address[1]}"
    OAUTH["valid"].clear()
    OAUTH["forms"].clear()
    store.write("settings", {"kernel.approval_mode": "yolo",
                             "mcp.servers": {"local": {"command": [sys.executable, "-u", str(script)]},
                                             "web": {"url": f"{base}/mcp"},
                                             "secure": {"url": f"{base}/secure/mcp"},
                                             "mine": {"url": f"{base}/secure/mcp", "client": "uploaded"},
                                             "calls": {"url": f"{base}/calls/mcp"},
                                             "apps": {"url": f"{base}/apps/mcp"}},
                             "mcp.secret_env": {"local": {"FAKE_KEY": "!"}},
                             "mcp.secret_oauth": {"uploaded": {"installed": {
                                 "client_id": "file-id", "client_secret": "file-secret-123",
                                 "auth_uri": f"{base}/authorize", "token_uri": f"{base}/token"}}}})
    life = Lifecycle(Dispatcher())
    life.start()
    yield life
    life.stop()
    life.dispatcher.close()
    http.shutdown()


def tools(life, name, **args):
    """A call of the tool <server>/<tool> through mcp_call."""
    return life.dispatcher.dispatch(Chain("user"), "mcp.mcp_call", [name], {"args": args})


def listed(life):
    """The server tools the context note names, as <server>/<tool>."""
    index = life.dispatcher.dispatch(Chain("user"), "mcp.index", [""], {})
    return {f"{server}/{tool}" for line in index.splitlines() if line.startswith("- ")
            for server, _, names in [line[2:].partition(": ")] for tool in names.split(", ")}


def test_both_kinds_of_server_list_and_call_their_tools(life):
    assert "web/echo" in listed(life) and "local/echo" not in listed(life)   # started meanwhile
    deadline = time.monotonic() + 20
    while "local/echo" not in listed(life) and time.monotonic() < deadline:
        time.sleep(0.1)
    assert {"local/echo", "local/quit", "web/echo"} <= listed(life)
    found = life.dispatcher.dispatch(Chain("user"), "mcp.mcp_search", ["local echo, say it back"], {})
    assert found.startswith("local/echo\nSay it back.\nargs: ") and '"text"' in found.split("\n\n")[0]
    with pytest.raises(Failed) as wrong:
        tools(life, "local/echo", txt="hi")                                   # a mistake is shown the schema
    assert "no argument named txt" in str(wrong.value) and '"text"' in str(wrong.value)
    assert tools(life, "web/echo", text="over http") == "over http"     # the session was kept
    shown = tools(life, "web/echo", text="a picture")                    # an image is attached for the model
    assert shown["text"].startswith("a picture\n[image image/png") and len(shown["attachments"]) == 1
    assert shown["attachments"][0].endswith(".png") and open(shown["attachments"][0], "rb").read() == b"\x89PNG"
    assert tools(life, "local/echo", text="hi") == "hi!"                # ping answered, key passed on


def test_a_question_from_a_server_is_put_to_the_person(life):
    """Approvals are free here (yolo), yet the server's question still goes to the person: it is theirs."""
    assert "web/echo" in listed(life)
    assert tools(life, "web/echo", text="ask first") == "accept"


def test_always_allowing_one_tool_leaves_the_others_asking(life):
    """The person's "always" stands for one server/tool pair: reading can be free while writing still asks."""
    settings = store.read("settings")
    store.write("settings", {**settings, "kernel.approval_mode": "ask"})
    assert "web/echo" in listed(life) and "calls/echo" in listed(life)        # searching asks nothing
    def agent(tool, **args):
        return life.dispatcher.dispatch(Chain("user"), "stopper.call_tool", [tool, args], {})
    assert agent("web/echo", text="one") == "one"                              # asked; "always"
    assert agent("web/echo", text="two") == "two"                              # not asked again
    with pytest.raises(Failed):
        agent("calls/echo", text="three")                                      # another tool: asked again
    asked = life.dispatcher.dispatch(Chain("user"), "screen.asked", [], {})
    assert len(asked) == 2 and "echo on 'web'" in asked[0] and "echo on 'calls'" in asked[1]
    assert store.read("settings")["kernel.standing"]["mcp.mcp_call"]["allow"] == ["web/echo", "calls/echo"]


def mcp(life, args):
    return life.dispatcher.dispatch(Chain("user"), "mcp.mcp", [], {"args": args})


def test_signing_in_to_a_server_and_renewing_its_token(life):
    assert "secure/echo" not in listed(life)
    assert "secure: needs you to sign in, on the MCP page" in mcp(life, "")
    link = page(life, "sign_in", name="secure")
    asked = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(link).query))
    base = link.split("/authorize")[0]                                         # found from the 401's documents
    assert link.startswith(f"{base}/authorize?") and asked["client_id"] == "reg-1"     # registered on the spot
    assert asked["scope"] == "files:read" and asked["resource"] == f"{base}/secure/mcp"
    assert asked["redirect_uri"].endswith("/mcp/signed-in") and asked["code_challenge_method"] == "S256"
    back = f"{asked['redirect_uri']}?code=c1&state={asked['state']}"           # the address pasted back
    assert page(life, "signed_in", address=back).startswith("Signed in to secure.")
    traded = OAUTH["forms"][-1]
    assert traded["client_id"] == "reg-1" and traded["redirect_uri"] == asked["redirect_uri"]
    assert base64.urlsafe_b64encode(hashlib.sha256(traded["code_verifier"].encode()).digest()).rstrip(b"=").decode() \
        == asked["code_challenge"]                                             # PKCE: the verifier fits the challenge
    with pytest.raises(Failed) as twice:
        page(life, "signed_in", address=back)                                  # a link finishes once
    assert twice.value.code == "not_found"
    assert "secure/echo" in listed(life)
    assert tools(life, "secure/echo", text="hi") == "hi"
    OAUTH["valid"].discard("a1")                                               # refused now: renewed, and sent again
    assert tools(life, "secure/echo", text="again") == "again"
    assert OAUTH["forms"][-1]["grant_type"] == "refresh_token" and OAUTH["forms"][-1]["refresh_token"] == "r1"
    assert "secure: reachable, signed in" in mcp(life, "")
    # an uploaded client signs in as itself, at its own endpoints: nothing is registered
    link = page(life, "sign_in", name="mine")
    assert dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(link).query))["client_id"] == "file-id"
    page(life, "sign_out", name="secure")
    with pytest.raises(Failed) as gone:
        tools(life, "secure/echo", text="no")
    assert gone.value.code == "sign_in"


def page(life, member, **args):
    return life.dispatcher.dispatch(Chain("user"), f"mcp.{member}", [], args)


def test_the_page_sets_servers_up_and_never_shows_a_secret(life):
    shown = {s["name"]: s for s in page(life, "servers")}
    assert shown["local"]["env"] == ["FAKE_KEY"] and shown["secure"]["state"] == "unknown"
    assert page(life, "connect", name="secure")["state"] == "sign_in"
    assert page(life, "sign_in", name="secure").startswith("http")
    assert page(life, "connect", name="calls")["state"] == "ready"         # lists its tools to anyone...
    with pytest.raises(Failed):
        tools(life, "calls/echo", text="hi")                         # ...and refuses a call: sign in
    assert {s["name"]: s for s in page(life, "servers")}["calls"]["state"] == "sign_in"
    page(life, "save_server", name="docs", command='"my program" --flag', was="local")     # renamed: keeps its env
    assert store.read("settings")["mcp.servers"]["docs"] == {"command": ["my program", "--flag"]}
    assert {s["name"]: s for s in page(life, "servers")}["docs"]["env"] == ["FAKE_KEY"]
    page(life, "remove_secret", name="docs", variable="FAKE_KEY")
    assert {s["name"]: s for s in page(life, "servers")}["docs"]["env"] == []
    with pytest.raises(Failed):
        page(life, "save_server", name="both", address="https://x.example/mcp", command="x")
    assert page(life, "clients") == [{"name": "uploaded", "provider": "127.0.0.1"}]
    everything = json.dumps([page(life, "servers"), page(life, "clients")])
    assert "file-secret-123" not in everything and "file-id" not in everything


def test_finding_a_server_in_the_registry_fills_in_the_form(life, monkeypatch):
    registry = next(m for n, m in sys.modules.items() if n.endswith("registry") and hasattr(m, "KNOWN"))
    fake = urllib.parse.urlsplit(next(s["address"] for s in page(life, "servers") if s["address"])).netloc
    monkeypatch.setattr(registry, "ADDRESS", f"http://{fake}/v0.1/servers")
    assert [s["name"] for s in page(life, "find")["servers"]] == ["gmail", "drive", "calendar", "docs", "sheets",
                                                                 "slides", "tasks", "contacts"]
    found = page(life, "find", query="thing")["servers"]
    assert [s["id"] for s in found] == ["com.thing/mcp", "ai.someone/thing-helper", "io.github.old/thing"]
    own, helper, old = found
    assert own["name"] == "thing" and own["address"] == "https://mcp.thing.com/mcp" and not own["unsupported"]
    assert helper["command"] == "npx -y thing-helper@1.0" and helper["wants"][0]["name"] == "THING_KEY"
    assert "SSE" in old["unsupported"]
    page(life, "save_server", name=helper["name"], command=helper["command"], wants=helper["wants"])
    shown = {s["name"]: s for s in page(life, "servers")}["thing-helper"]
    assert shown["wants"] == [{"name": "THING_KEY", "description": "", "secret": True, "required": True}] and shown["env"] == []


def test_a_stdio_server_that_exits_is_started_again_and_ends_with_the_plugin(life):
    assert tools(life, "local/echo", text="one") == "one!"
    with pytest.raises(Failed, match="stopped"):
        tools(life, "local/quit")                                       # it exits mid-call
    assert tools(life, "local/echo", text="two") == "two!"              # a fresh one
    proc = next(o for o in life.dispatcher.syscall_objects if o.name == "proc")
    running = [e["popen"] for e in proc._procs.values() if e["popen"].poll() is None]
    assert len(running) == 1 and "chatter on stderr" in open(next(
        e["log"] for e in proc._procs.values() if e["popen"].poll() is None)).read()
    life.unload("mcp")
    deadline = time.monotonic() + 10
    while running[0].poll() is None and time.monotonic() < deadline:
        time.sleep(0.05)
    assert running[0].poll() is not None


def test_a_stopped_call_lets_go_of_a_stdio_server_that_never_answers(life):
    started = time.monotonic()
    assert life.dispatcher.dispatch(Chain("user"), "stopper.stop_a_hang", [], {}) == "cancelled"
    assert time.monotonic() - started < 8                                      # not the 300 s wait
    assert tools(life, "local/echo", text="still here") == "still here!"  # the server is fine


def test_a_tool_with_a_view_is_kept_for_the_chat_and_its_view_reaches_only_what_is_offered_to_views(life):
    assert "apps/chart" in listed(life) and "apps/plain" in listed(life)
    assert APPS_ASKED[-1]["extensions"]["io.modelcontextprotocol/ui"] == {"mimeTypes": ["text/html;profile=mcp-app"]}
    assert "apps/poll" not in listed(life)                                       # for the view only: not the model's
    with pytest.raises(Failed):
        tools(life, "apps/poll")
    in_turn = Chain("user", ("agent",)).tagged({"conversation": "c1", "turn": "t1"})
    def agent(tool, **args):
        return life.dispatcher.dispatch(in_turn, "kinds.call", ["tool", "mcp.mcp_call", {"tool": tool, "args": args}], {})
    assert agent("apps/chart", n=3) == "chart done\n[The person is shown this tool's view (an MCP App) under your answer.]"
    assert agent("apps/plain") == "plain done"                                   # no view: nothing kept
    [kept] = page(life, "views", turns=["t1"])
    assert (kept["tool"], kept["title"], kept["turn"]) == ("chart", "A chart", "t1")
    drawn = page(life, "app", view=kept["view"])
    assert drawn["html"] == "<p>chart</p>" and drawn["prefers_border"] is False and drawn["arguments"] == {"n": 3}
    assert drawn["result"]["structuredContent"] == {"tool": "chart", "args": {"n": 3}}
    def view_calls(name):                                                        # as the web app makes a page's call
        return life.dispatcher.dispatch(Chain("user", ("http",)), "kinds.call",
                                        ["page", "mcp.app_call", {"view": kept["view"], "name": name}], {})
    settings = store.read("settings")
    store.write("settings", {**settings, "kernel.approval_mode": "ask"})       # the screen plugin answers "always"
    assert view_calls("poll")["structuredContent"]["tool"] == "poll"             # for views only: free
    assert view_calls("chart")["structuredContent"]["tool"] == "chart"           # the model's too: asked
    assert store.read("settings")["kernel.standing"]["mcp.app_call"]["allow"] == ["apps/chart"]
    with pytest.raises(Failed) as plain:
        view_calls("plain")                                                      # the model's only
    assert "offers its views no tool" in str(plain.value)
    with pytest.raises(Failed) as gone:
        page(life, "app", view="nothing")
    assert gone.value.code == "not_found"
