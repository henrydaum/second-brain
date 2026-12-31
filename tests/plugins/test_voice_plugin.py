"""Voice models (bundled/plugins/voice, whisper_compat), against a fake server on 127.0.0.1 that speaks OpenAI's
transcription API. Nothing here reaches the internet.

Plugin test (see tests/README.md): a profile's recording reaches its server as a multipart form with the key, and
comes back as text; a key the server refuses fails with auth; the Models page's Try it sends the bundled sample.
"""
import email
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from conftest import only
from kernel import Failed, installs, paths, store
from kernel.dispatch import Dispatcher
from kernel.lifecycle import Lifecycle
from kernel.security import Chain

SEEN = []                                      # (headers, {field: value}, (file name, type, bytes)) of each request


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        form = email.message_from_bytes(f"Content-Type: {self.headers['Content-Type']}\r\n\r\n".encode() + raw)
        fields, upload = {}, None
        for part in form.get_payload():
            if part.get_filename():
                upload = (part.get_filename(), part.get_content_type(), part.get_payload(decode=True))
            else:
                fields[part.get_param("name", header="content-disposition")] = part.get_payload()
        SEEN.append(({k.lower(): v for k, v in self.headers.items()}, fields, upload))
        status, data = (401, {"error": {"message": "Invalid API Key"}}) if fields.get("model") == "refused-key" \
            else (200, {"text": " Second Brain can hear you. "})
        body = json.dumps(data).encode()
        self.send_response(status if self.path == "/v1/audio/transcriptions" else 404)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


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
        "whisper_compat.secret_groq_key": "gsk-key-123456",
        "models.profiles": {"voice": {
            "turbo": {"backend": "whisper_compat", "provider": "groq", "model": "whisper-large-v3-turbo",
                      "base_url": f"{server}/v1", "params": {"language": "en"}},
            "wrong": {"backend": "whisper_compat", "provider": "groq", "model": "refused-key", "base_url": f"{server}/v1"}}},
    })
    (paths.WORKSPACE.path / "note.webm").write_bytes(b"\x1aE\xdf\xa3 not really opus")
    life = Lifecycle(Dispatcher())
    only("voice", "whisper_compat")
    life.start()
    yield life
    life.stop()
    life.dispatcher.close()


def call(life, method, *args, **kwargs):
    return life.dispatcher.dispatch(Chain("user"), method, list(args), kwargs)


def test_a_recording_reaches_its_server_and_comes_back_as_text(life):
    got = call(life, "voice.transcribe", "note.webm", prompt="Second Brain")
    assert got == {"text": "Second Brain can hear you.", "language": "", "duration": 0.0,
                   "model": "whisper-large-v3-turbo", "profile": "turbo"}
    headers, fields, upload = SEEN[-1]
    assert headers["authorization"] == "Bearer gsk-key-123456"
    assert fields == {"model": "whisper-large-v3-turbo", "response_format": "json", "language": "en", "prompt": "Second Brain"}
    assert upload == ("note.webm", "audio/webm", b"\x1aE\xdf\xa3 not really opus")
    with pytest.raises(Failed) as refused:
        call(life, "voice.transcribe", "note.webm", profile="wrong")
    assert refused.value.code == "auth" and "Invalid API Key" in str(refused.value)
    tried = call(life, "models.try_it", "voice", "turbo")
    assert tried["model"] == "whisper-large-v3-turbo" and "Second Brain can hear you." in tried["said"]
    assert SEEN[-1][2][0] == "sample.wav" and SEEN[-1][2][2][:4] == b"RIFF"
