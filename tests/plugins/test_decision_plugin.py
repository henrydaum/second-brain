"""Decision models (bundled/plugins/decision, typesafe_compat), against a fake server on 127.0.0.1 that speaks
TypeSafe's System One API. Nothing here reaches the internet.

Plugin test (see tests/README.md): a profile's questions reach its server with the key and come back answered,
and a key the server refuses fails with auth.
"""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from conftest import only
from kernel import Failed, installs, paths, store
from kernel.dispatch import Dispatcher
from kernel.lifecycle import Lifecycle
from kernel.security import Chain

SEEN = []                                      # (headers, body) of every question request the server got


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, status, data):
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/v1/models":
            return self.send(200, {"data": [{"id": "jev-latest"}, {"id": "jev-1.14.0"}]})
        self.send(404, {"detail": "not found"})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)))
        if self.path != "/v1/systemone":
            return self.send(404, {"detail": "not found"})
        SEEN.append(({k.lower(): v for k, v in self.headers.items()}, body))
        if body["model"] == "refused-key":
            return self.send(401, {"detail": "invalid API key"})
        answers = {q: {"type": "noul", "noul": 0.5} for q in body["questions"]}
        self.send(200, {"model": "jev-1.14.0", "answers": answers, "usage": {"input_tokens": 100, "output_tokens": 5}})


@pytest.fixture(scope="module")
def server():
    s = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{s.server_address[1]}"
    s.shutdown()


@pytest.fixture
def life(tmp_path, logfile, monkeypatch, server):
    SEEN.clear()
    paths.relocate(tmp_path / "data")                         # the real bundled plugins load
    paths.ensure_layout()
    monkeypatch.setattr(installs, "PIP", lambda args: (0, ""))
    store.write("settings", {
        "kernel.standing": {"net.http": {"allow": ["127.0.0.1"], "deny": []}},     # the model's server: always allowed
        "typesafe_compat.secret_typesafe_key": "ts-key-123456",
        "models.profiles": {"decision": {"jev": {"backend": "typesafe_compat", "provider": "typesafe", "model": "jev-latest",
                                        "base_url": server},
                                "wrong": {"backend": "typesafe_compat", "provider": "typesafe", "model": "refused-key",
                                          "base_url": server}}},
        "models.defaults": {"decision": "jev"},
    })
    life = Lifecycle(Dispatcher())
    only("decision", "typesafe_compat")
    life.start()
    yield life
    life.stop()
    life.dispatcher.close()


def call(life, method, *args, **kwargs):
    return life.dispatcher.dispatch(Chain("user"), method, list(args), kwargs)


def test_a_profile_s_questions_reach_its_server_and_come_back_answered(life, server):
    got = call(life, "decision.answer", {"message": "hi"}, {"greets": {"type": "noul", "instructions": "Does `message` greet?"}})
    assert got["model"] == "jev-1.14.0" and got["profile"] == "jev" and got["answers"]["greets"]["noul"] == 0.5
    headers, body = SEEN[-1]
    assert headers["authorization"] == "Bearer ts-key-123456" and body["model"] == "jev-latest"
    assert body["state"] == {"message": "hi"} and body["questions"]["greets"]["type"] == "noul"
    with pytest.raises(Failed) as refused:
        call(life, "decision.answer", "x", {"q": {"type": "noul", "instructions": "?"}}, "wrong")
    assert refused.value.code == "auth" and "invalid API key" in str(refused.value)
    assert {"id": "jev-latest", "label": "TypeSafe"} in call(life, "models.catalog", "decision", "typesafe_compat", "typesafe")
