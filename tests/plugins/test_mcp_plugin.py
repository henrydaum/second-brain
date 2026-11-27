"""The mcp plugin (bundled/plugins/mcp): MCP servers' tools as the agent's toolbox, over both
transports, against fakes on this computer: a Python script for stdio, a server on 127.0.0.1 for HTTP.

Plugin tests (see tests/README.md): the tools of each kind of server are listed and called; a stdio
server is started in the background by the tool list, gets its API key through env, is answered
when it pings, lets go of a call that is stopped, is started again after it exits, and ends when
the plugin stops.
"""
import json
import sys
import textwrap
import threading
import time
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

        def _hang(self, sdk):
            return sdk.kinds.call("toolbox", "mcp.tools", {"name": "mcp__local__hang", "args": {}})
''')


class Handler(BaseHTTPRequestHandler):
    """A Streamable HTTP server with one tool, echo, and a session."""
    def log_message(self, *args):
        pass

    def do_POST(self):
        m = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)))
        if "id" not in m:
            self.send_response(202)
            self.end_headers()
            return
        result = {"initialize": {"protocolVersion": "2025-06-18", "capabilities": {"tools": {}}},
                  "tools/list": {"tools": [{"name": "echo", "description": "Say it back.",
                                            "inputSchema": {"type": "object", "properties": {}}}]}}.get(m["method"])
        if m["method"] == "tools/call":
            ok = self.headers.get("Mcp-Session-Id") == "s1"
            result = {"content": [{"type": "text", "text": m["params"]["arguments"]["text"] if ok else "no session"}]}
        body = json.dumps({"jsonrpc": "2.0", "id": m["id"], "result": result}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        if m["method"] == "initialize":
            self.send_header("Mcp-Session-Id", "s1")
        self.end_headers()
        self.wfile.write(body)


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
    monkeypatch.setattr(installs, "PIP", lambda args: (0, ""))
    store.write("settings", {"kernel.approval_mode": "yolo",
                             "mcp.servers": {"local": {"command": [sys.executable, "-u", str(script)]},
                                             "web": {"url": f"http://127.0.0.1:{http.server_address[1]}/mcp"}},
                             "mcp.secret_env": {"local": {"FAKE_KEY": "!"}}})
    life = Lifecycle(Dispatcher())
    life.start()
    yield life
    life.stop()
    life.dispatcher.close()
    http.shutdown()


def tools(life, name="", **args):
    return life.dispatcher.dispatch(Chain("user"), "mcp.tools", [name, args] if name else [], {})


def listed(life):
    return {t["name"] for t in tools(life)}


def test_both_kinds_of_server_list_and_call_their_tools(life):
    assert "mcp__web__echo" in listed(life) and "mcp__local__echo" not in listed(life)   # started meanwhile
    deadline = time.monotonic() + 20
    while "mcp__local__echo" not in listed(life) and time.monotonic() < deadline:
        time.sleep(0.1)
    assert {"mcp__local__echo", "mcp__local__quit", "mcp__web__echo"} <= listed(life)
    assert tools(life, "mcp__web__echo", text="over http") == "over http"     # the session was kept
    assert tools(life, "mcp__local__echo", text="hi") == "hi!"                # ping answered, key passed on


def test_a_stdio_server_that_exits_is_started_again_and_ends_with_the_plugin(life):
    assert tools(life, "mcp__local__echo", text="one") == "one!"
    with pytest.raises(Failed, match="stopped"):
        tools(life, "mcp__local__quit")                                       # it exits mid-call
    assert tools(life, "mcp__local__echo", text="two") == "two!"              # a fresh one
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
    assert tools(life, "mcp__local__echo", text="still here") == "still here!"  # the server is fine
