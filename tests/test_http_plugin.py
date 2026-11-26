"""The bundled HTTP front end (bundled/plugins/http), driven as a web client would: urllib against the
port the kernel listens on, over the real conversations, agent, llm, mock and tools plugins.

Plugin tests (see tests/README.md): a message becomes a turn whose events arrive on the stream, and an
approval reaches the person through it and is answered over HTTP (tenets 4 and 11). The bridge makes one
SDK call per request as the person's own work, and offers only the calls the plugin's code shows. A page
from another site is refused, and a request through a proxy needs the token. Waits poll (20 s), never
fixed sleeps.
"""
import json
import socket
import threading
import time
import urllib.error
import urllib.request

import pytest

from kernel import installs, paths, store
from kernel.dispatch import Dispatcher
from kernel.lifecycle import Lifecycle
from kernel.security import Chain


@pytest.fixture
def base(tmp_path, logfile, monkeypatch):
    paths.relocate(tmp_path / "data")                          # the real bundled plugins load
    paths.ensure_layout()
    monkeypatch.setattr(installs, "PIP", lambda args: (0, ""))
    with socket.socket() as s:                                 # a port that is free right now
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    store.write("settings", {"http.port": port, "agent.max_steps": 3, "kernel.standing": {
        "net.listen": {"allow": [f"http:{port}"]}, "proc.run": {"allow": ["git add", "git commit"]}}})   # (vcs checkpoints each turn)
    d = Dispatcher()
    life = Lifecycle(d)
    life.start()
    states = {p["name"]: p for p in life.list()}
    assert states["http"]["state"] == "active", states["http"]
    yield Base(f"http://127.0.0.1:{port}", d)
    life.stop()
    d.close()


class Base(str):
    """The front end's address; .d is the dispatcher behind it."""
    def __new__(cls, url, d):
        self = super().__new__(cls, url)
        self.d = d
        return self


def ask(url, body=None, headers=None):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url, data=data, headers=headers or {})
    try:
        with urllib.request.urlopen(request, timeout=20) as reply:
            return reply.status, json.loads(reply.read()), dict(reply.headers)
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read()), dict(e.headers)


class Stream:
    """An event stream read on a thread: .events is every frame's JSON so far."""

    def __init__(self, url):
        self.events, self.reply = [], urllib.request.urlopen(url, timeout=60)
        assert self.reply.headers["Content-Type"] == "text/event-stream"
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        try:
            for line in self.reply:
                if line.startswith(b"data: "):
                    self.events.append(json.loads(line[6:]))
        except (OSError, ValueError):
            pass

    def sees(self, check, seconds=20.0):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            found = [e for e in list(self.events) if check(e)]
            if found:
                return found[0]
            time.sleep(0.02)
        raise AssertionError(f"never saw it; the stream: {self.events}")


def test_a_message_becomes_a_turn_and_the_stream_shows_it(base):
    status, made, _ = ask(f"{base}/api/conversations", {"title": "Over HTTP"})
    assert status == 201 and made["title"] == "Over HTTP"
    c = made["id"]
    stream = Stream(f"{base}/api/conversations/{c}/events")
    status, said, _ = ask(f"{base}/api/conversations/{c}/messages", {"text": "say hello there"})
    assert status == 202 and said["node"]["kind"] == "UserSaid"
    done = stream.sees(lambda e: e["type"] == "done")
    assert done["reason"] == "completed"
    assert "".join(e["delta"] for e in stream.events if e["type"] == "text") == "hello there"
    kinds = [e["node"]["kind"] for e in stream.events if e["type"] == "node"]
    assert kinds == ["UserSaid", "TurnBegan", "ContextNoted", "ModelSaid", "TurnEnded"]       # each node once
    status, whole, _ = ask(f"{base}/api/conversations/{c}")
    assert [n["kind"] for n in whole["nodes"]] == kinds and whole["title"] == "Over HTTP"
    assert [r["id"] for r in ask(f"{base}/api/conversations")[1]] == [c]
    again = Stream(f"{base}/api/conversations/{c}/events?after={whole['nodes'][2]['id']}")        # a client that reconnects
    again.sees(lambda e: e["type"] == "node" and e["node"]["kind"] == "TurnEnded")
    assert [e["node"]["kind"] for e in again.events] == ["ModelSaid", "TurnEnded"]
    assert ask(f"{base}/api/conversations/nowhere")[0] == 404
    assert ask(f"{base}/api/conversations/{c}/messages", {"words": "x"})[0] == 400


def test_an_approval_is_put_on_the_stream_and_answered_over_http(base, tmp_path):
    c = ask(f"{base}/api/conversations", {})[1]["id"]
    stream = Stream(f"{base}/api/conversations/{c}/events")
    target = tmp_path / "outside.txt"
    ask(f"{base}/api/conversations/{c}/messages", {"text": 'use write_file args {"path": %s, "text": "x"}' % json.dumps(str(target))})
    dialog = stream.sees(lambda e: e["type"] == "dialog")["dialog"]
    assert dialog["kind"] == "approval" and str(target) in dialog["body"]
    assert {"once", "no"} <= {o["answer"] for o in dialog["options"]}
    assert [d["id"] for d in ask(f"{base}/api/dialogs")[1]] == [dialog["id"]]
    assert not target.exists()
    assert ask(f"{base}/api/dialogs/{dialog['id']}", {"answer": "maybe"})[0] == 400               # not one of its options: still open
    assert ask(f"{base}/api/dialogs/{dialog['id']}", {"answer": "once"})[:2] == (200, {"answered": True})
    stream.sees(lambda e: e["type"] == "dialog_closed" and e["id"] == dialog["id"])
    stream.sees(lambda e: e["type"] == "done")
    assert target.read_text() == "x" and ask(f"{base}/api/dialogs")[1] == []


def test_with_no_thread_to_be_had_a_message_is_refused_before_it_is_recorded(base, monkeypatch):
    from kernel.syscalls import threads
    c = ask(f"{base}/api/conversations", {})[1]["id"]
    monkeypatch.setattr(threads, "MAX_THREADS", 0)
    status, answer, _ = ask(f"{base}/api/conversations/{c}/messages", {"text": "say hello"})
    assert status == 503 and "too many" in answer["error"]
    assert ask(f"{base}/api/conversations/{c}")[1]["nodes"] == []
    assert ask(f"{base}/api/conversations/{c}/events")[0] == 503
    monkeypatch.undo()                                                     # and nothing is left half-started: both work again
    stream = Stream(f"{base}/api/conversations/{c}/events")
    assert ask(f"{base}/api/conversations/{c}/messages", {"text": "say hello"})[0] == 202
    assert stream.sees(lambda e: e["type"] == "done")["reason"] == "completed"


def test_a_page_from_another_site_is_refused_and_a_local_one_is_let_in(base):
    status, answer, _ = ask(f"{base}/api/conversations", headers={"Origin": "https://elsewhere.example"})
    assert status == 403 and "elsewhere.example" in answer["error"]
    status, _, headers = ask(f"{base}/api/conversations", headers={"Origin": "http://localhost:5173"})
    assert status == 200 and headers["Access-Control-Allow-Origin"] == "http://localhost:5173"
    base.d.dispatch(Chain("user"), "config.write", ["http.secret_token", "s3cret"], {})      # with a token set, it is needed
    assert ask(f"{base}/api/conversations")[0] == 401
    assert ask(f"{base}/api/conversations", headers={"Authorization": "Bearer s3cret"})[0] == 200
    assert ask(f"{base}/api/conversations?token=s3cret")[0] == 200


def test_the_bridge_makes_one_call_as_the_person_and_offers_only_what_it_shows(base, tmp_path):
    status, made, _ = ask(f"{base}/api/conversations/create", {"title": "Bridged"})
    c = made["value"]
    assert status == 200 and isinstance(c, str)
    assert ask(f"{base}/api/conversations/title", {"conversation": c, "text": "Renamed"})[0] == 200
    assert [r["title"] for r in ask(f"{base}/api/conversations/list")[1]["value"]] == ["Renamed"]      # GET, no arguments
    status, answer, _ = ask(f"{base}/api/conversations/read", {"conversation": c, "nowhere": 1})
    assert status == 400 and "argument" in answer["error"]
    status, answer, _ = ask(f"{base}/api/conversations/follow", {"conversation": c})                   # a stream cannot cross
    assert status == 400 and "/events" in answer["error"]
    status, answer, _ = ask(f"{base}/api/fs/read", {"path": "x"})                                      # not in the list
    assert status == 404 and "not offered over HTTP" in answer["error"]
    assert ask(f"{base}/api/conversations/nowhere")[0] == 404 and ask(f"{base}/conversations")[0] == 404
    stream = Stream(f"{base}/api/events")
    target, result = tmp_path / "outside.txt", []
    worker = threading.Thread(target=lambda: result.append(ask(f"{base}/api/kinds/call", {
        "kind": "tool", "name": "tools.write_file", "args": {"path": str(target), "text": "x"}})), daemon=True)
    worker.start()
    dialog = stream.sees(lambda e: e["type"] == "dialog")["dialog"]
    assert dialog["kind"] == "approval" and "started by you, through http" in dialog["body"]          # the person's own work
    assert ask(f"{base}/api/dialogs/{dialog['id']}", {"answer": "once"})[0] == 200
    worker.join(20)
    assert result and result[0][0] == 200 and target.read_text() == "x"
    assert ask(f"{base}/api/kinds/call", {"kind": "llm_backend", "name": "mock", "args": {}})[0] == 404


def test_through_a_proxy_the_public_address_is_let_in_and_the_token_is_required(base):
    base.d.dispatch(Chain("user"), "config.write", ["http.public_url", "https://mini.tailnet.ts.net/"], {})
    proxied = {"Host": "mini.tailnet.ts.net"}
    status, answer, _ = ask(f"{base}/api/health", headers={"Host": "other.example"})
    assert status == 403 and "public_url" in answer["error"]
    status, answer, _ = ask(f"{base}/api/health", headers=proxied)                                   # no token set: refused
    assert status == 401 and "secret_token" in answer["error"]
    assert ask(f"{base}/api/health")[0] == 200                                                        # local: still free
    base.d.dispatch(Chain("user"), "config.write", ["http.secret_token", "s3cret"], {})
    assert ask(f"{base}/api/health", headers=proxied)[0] == 401
    assert ask(f"{base}/api/health", headers={**proxied, "Authorization": "Bearer s3cret"})[0] == 200
    assert ask(f"{base}/api/health?token=s3cret", headers=proxied)[0] == 200
    status, _, headers = ask(f"{base}/api/health?token=s3cret", headers={"Origin": "https://mini.tailnet.ts.net"})
    assert status == 200 and headers["Access-Control-Allow-Origin"] == "https://mini.tailnet.ts.net"
    assert ask(f"{base}/api/health?token=s3cret", headers={"Origin": "https://other.example"})[0] == 403
