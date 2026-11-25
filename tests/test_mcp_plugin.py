"""The bundled mcp plugin (bundled/plugins/mcp): MCP over HTTP against a toy server on a free port, with
the agent's toolbox kind and the mock model. Plugin tests (see tests/README.md): the tools of an outside
server reach the model only through the toolbox (tenet 8), and a call asks once per server and tool, the
person's "always" standing after that (tenet 4).
"""
import json
import socket
import subprocess
import sys
import textwrap
import time
import urllib.request

import pytest

from kernel import Failed, installs, paths, store
from kernel.dispatch import Dispatcher
from kernel.lifecycle import Lifecycle
from kernel.security import Chain

# A toy MCP server (Streamable HTTP): initialize and tools/list answer JSON, tools/call answers an
# event stream with a progress notification before the result; a bearer token and a session id are required.
TOY = r'''
"""A toy MCP server (Streamable HTTP) for the plan's proof. POST /mcp, JSON-RPC 2.0.
initialize and tools/list answer application/json; tools/call answers text/event-stream
(a progress notification, then the result), to prove both reply shapes."""
import json, sys, time, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

TOOLS = [{"name": "add", "description": "Add two numbers.",
          "inputSchema": {"type": "object", "properties": {"a": {"type": "number"}, "b": {"type": "number"}},
                          "required": ["a", "b"]}},
         {"name": "echo", "description": "Say it back, slowly.",
          "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}}]
SESSIONS = set()

class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a):
        sys.stderr.write("%s %s\n" % (self.command, a[0] % a[1:])); sys.stderr.flush()
    def _json(self, status, obj, extra=None):
        data = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(data)))
        for k, v in (extra or {}).items(): self.send_header(k, v)
        self.send_header("Connection", "close"); self.end_headers(); self.wfile.write(data)
    def do_POST(self):
        if self.path != "/mcp": return self._json(404, {"error": "no such path"})
        if self.headers.get("Authorization") != "Bearer toy-token":
            return self._json(401, {"error": "bad token"})
        msg = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)))
        sys.stderr.write("  rpc %s session=%s\n" % (msg.get("method"), self.headers.get("Mcp-Session-Id"))); sys.stderr.flush()
        method, id = msg.get("method"), msg.get("id")
        if method == "initialize":
            sid = uuid.uuid4().hex; SESSIONS.add(sid)
            return self._json(200, {"jsonrpc": "2.0", "id": id, "result": {
                "protocolVersion": msg["params"]["protocolVersion"], "capabilities": {"tools": {}},
                "serverInfo": {"name": "toy", "version": "0.1"}, "instructions": "A toy."}}, {"Mcp-Session-Id": sid})
        if self.headers.get("Mcp-Session-Id") not in SESSIONS:
            return self._json(400, {"jsonrpc": "2.0", "id": id, "error": {"code": -32000, "message": "no session"}})
        if id is None:                                   # a notification
            self.send_response(202); self.send_header("Content-Length", "0"); self.send_header("Connection", "close"); self.end_headers(); return
        if method == "tools/list":
            return self._json(200, {"jsonrpc": "2.0", "id": id, "result": {"tools": TOOLS}})
        if method == "tools/call":
            name, args = msg["params"]["name"], msg["params"].get("arguments") or {}
            if name == "add" and not ("a" in args and "b" in args):   # a JSON-RPC error, as one JSON body
                return self._json(200, {"jsonrpc": "2.0", "id": id, "error": {"code": -32602, "message": "add needs a and b"}})
            self.send_response(200); self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close"); self.end_headers()
            def send(obj):
                self.wfile.write(("event: message\ndata: " + json.dumps(obj) + "\n\n").encode()); self.wfile.flush()
            send({"jsonrpc": "2.0", "method": "notifications/progress", "params": {"progress": 1, "total": 2}})
            time.sleep(float(args.get("wait", 0.3)))
            if name == "add":
                result = {"content": [{"type": "text", "text": str(args["a"] + args["b"])}], "isError": False}
            elif name == "echo":
                result = {"content": [{"type": "text", "text": args["text"]}], "isError": args["text"] == "boom"}
            else:
                result = {"content": [{"type": "text", "text": "no tool " + name}], "isError": True}
            send({"jsonrpc": "2.0", "id": id, "result": result}); return
        self._json(200, {"jsonrpc": "2.0", "id": id, "error": {"code": -32601, "message": "method not found"}})

ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
'''

DRIVER = '''
    from kernel import Plugin, capability

    class Driver(Plugin):
        name = "driver"
        requires = ["agent", "conversations"]

        @capability("driver")
        def run(self, sdk, text):
            c = sdk.conversations.create("")
            sdk.conversations.act(c, "UserSaid", {"text": text})
            return [e for e in sdk.agent.turn(c) if e["type"] == "tool_result"]
'''


class Person:
    def __init__(self):
        self.answers, self.asked = [], []

    def __call__(self, dialog):
        self.asked.append(dialog.question)
        return self.answers.pop(0) if self.answers else "no"


@pytest.fixture(scope="module")
def toy():
    """The toy server on a free localhost port, for the whole module."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    proc = subprocess.Popen([sys.executable, "-c", TOY, str(port)], stderr=subprocess.DEVNULL)
    url = f"http://127.0.0.1:{port}/mcp"
    for _ in range(100):
        try:
            urllib.request.urlopen(urllib.request.Request(url, data=b"{}", method="POST"), timeout=1)
            break
        except urllib.error.HTTPError:
            break                                                  # up (it refuses without a token)
        except OSError:
            time.sleep(0.05)
    yield url
    proc.kill()
    proc.wait()


def start(tmp_path, toy, mode, person=None):
    paths.relocate(tmp_path / "data")
    paths.ensure_layout()
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        dead = s.getsockname()[1]                                  # nobody listens here
    store.write("settings", {"kernel.approval_mode": mode, "agent.max_steps": 2,
                             "mcp.servers": {"toy": {"url": toy}, "dead": {"url": f"http://127.0.0.1:{dead}/mcp"}},
                             "mcp.secret_tokens": {"toy": "toy-token"}})
    folder = paths.WORKSPACE.path / "plugins"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "driver.py").write_text(textwrap.dedent(DRIVER))
    d = Dispatcher(answerer=person)
    life = Lifecycle(d)
    life.start()
    return life


@pytest.fixture
def life(tmp_path, toy, monkeypatch):
    monkeypatch.setattr(installs, "PIP", lambda args: (0, ""))
    life = start(tmp_path, toy, "yolo")
    yield life
    life.stop()
    life.dispatcher.close()


@pytest.fixture
def asking(tmp_path, toy, monkeypatch):
    monkeypatch.setattr(installs, "PIP", lambda args: (0, ""))
    person = Person()
    life = start(tmp_path, toy, "ask", person)
    life.person = person
    yield life
    life.stop()
    life.dispatcher.close()


def call(life, method, *args, **kwargs):
    return life.dispatcher.dispatch(Chain("user"), method, list(args), kwargs)


def test_the_toy_servers_tools_reach_the_model_through_the_toolbox(life):
    assert {p["name"]: p["state"] for p in life.list()}["mcp"] == "active"
    offered = call(life, "kinds.call", "toolbox", "mcp.tools")
    assert [t["name"] for t in offered] == ["mcp__toy__add", "mcp__toy__echo"]      # the dead server offers nothing
    assert offered[0]["description"].startswith("[MCP server 'toy'] Add two numbers.")
    assert offered[0]["parameters"]["required"] == ["a", "b"]
    # a call through the agent: the mock model asks for the tool, the event-stream reply is read to the result
    results = call(life, "driver.run", 'use mcp__toy__add args {"a": 2, "b": 40}')
    assert len(results) == 1 and results[0]["result"] == "42", results
    nodes = call(life, "conversations.read", call(life, "conversations.list")[0]["conversation"])
    called = [n for n in nodes if n["kind"] == "ToolCalled"][0]["body"]
    assert called["tool"] == "mcp__toy__add" and called["args"] == {"a": 2, "b": 40}
    # an error the tool reports, a JSON-RPC error, a server that is down and one that is not configured: readable failures
    results = call(life, "driver.run", 'use mcp__toy__echo args {"text": "boom"}')
    assert results[0]["error"] == "failed (failed): echo on toy reported an error: boom", results
    results = call(life, "driver.run", 'use mcp__toy__add args {"a": 1}')
    assert results[0]["error"] == "failed (failed): toy: add needs a and b (code -32602)", results
    with pytest.raises(Failed, match="dead could not be reached"):
        call(life, "kinds.call", "toolbox", "mcp.tools", {"name": "mcp__dead__x", "args": {}})
    with pytest.raises(Failed, match="no MCP server named 'other'"):
        call(life, "kinds.call", "toolbox", "mcp.tools", {"name": "mcp__other__x", "args": {}})
    # /mcp: every server, reachable or down, and the tools
    shown = call(life, "mcp.mcp", "", "")
    assert "toy: reachable, 2 tools" in shown and "  mcp__toy__add - Add two numbers." in shown, shown
    assert "dead: down (dead could not be reached" in shown, shown
    assert "toy: reachable" in call(life, "mcp.mcp", "", "refresh")


def test_a_tool_call_is_asked_once_per_server_and_tool(asking):
    person = asking.person
    person.answers = ["always", "always"]                            # the site (the kernel's question), then the tool
    results = call(asking, "driver.run", 'use mcp__toy__add args {"a": 2, "b": 40}')
    assert results[0]["result"] == "42", results
    tool = [q for q in person.asked if q.title == "Call an MCP tool"]
    assert len(tool) == 1 and tool[0].detail == "add on 'toy' with {\"a\": 2, \"b\": 40}", [q.detail for q in person.asked]
    assert tool[0].grant == ("mcp.tools", ("toy/add",))
    assert call(asking, "driver.run", 'use mcp__toy__add args {"a": 1, "b": 1}')[0]["result"] == "2"
    assert len([q for q in person.asked if q.title == "Call an MCP tool"]) == 1    # "always" stands: not asked again
    results = call(asking, "driver.run", 'use mcp__toy__echo args {"text": "hi"}')   # another tool: asked, and refused
    assert results[0]["error"].startswith("refused:"), results
    assert len([q for q in person.asked if q.title == "Call an MCP tool"]) == 2
