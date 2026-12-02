"""The bundled HTTP front end (bundled/plugins/http), driven as a browser would: urllib against the port the
kernel listens on, with http the only plugin loaded (it requires nothing).

Plugin tests (see tests/README.md): a question from the kernel reaches every connected device through the one
event stream and closes on all of them when one answers (tenet 11), and a device that reconnects is sent what it
missed. The bridge offers only the kernel calls the plugin's code shows. A page from another site is refused, and an
/api request through a proxy needs the token; the shell's files are public, and no path reaches outside them.
Waits poll (20 s), never fixed sleeps.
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
    paths.relocate(tmp_path / "data")                          # the real bundled plugins load; http needs none of them
    paths.ensure_layout()
    monkeypatch.setattr(installs, "PIP", lambda args: (0, ""))
    with socket.socket() as s:                                 # a port that is free right now
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    store.write("settings", {"http.port": port, "kernel.standing": {"net.listen": {"allow": [f"http:{port}"]}}})
    d = Dispatcher()
    life = Lifecycle(d)
    life.start()
    states = {p["name"]: p for p in life.list()}
    assert states["http"]["state"] == "active" and states["http"]["requires"] == [], states["http"]
    yield Base(f"http://127.0.0.1:{port}", d)
    life.stop()
    d.close()


class Base(str):
    """The front end's address; .d is the dispatcher behind it."""
    def __new__(cls, url, d):
        self = super().__new__(cls, url)
        self.d = d
        return self


def fetch(url, body=None, headers=None):
    """(status, body bytes, headers) of one request; a JSON body is sent when one is given."""
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url, data=data, headers=headers or {})
    try:
        with urllib.request.urlopen(request, timeout=20) as reply:
            return reply.status, reply.read(), dict(reply.headers)
    except urllib.error.HTTPError as e:
        return e.code, e.read(), dict(e.headers)


def ask(url, body=None, headers=None):
    status, data, headers = fetch(url, body, headers)
    return status, json.loads(data), headers


class Stream:
    """An event stream read on a thread: .events is every frame so far, as (id, JSON)."""

    def __init__(self, url):
        self.events, self.reply = [], urllib.request.urlopen(url, timeout=60)
        assert self.reply.headers["Content-Type"] == "text/event-stream"
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        id = ""
        try:
            for line in self.reply:
                if line.startswith(b"id: "):
                    id = line[4:].strip().decode()
                elif line.startswith(b"data: "):
                    self.events.append((id, json.loads(line[6:])))
        except (OSError, ValueError):
            pass

    def sees(self, check, seconds=20.0):
        """The first (id, event) whose event passes the check."""
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            found = [(id, e) for id, e in list(self.events) if check(e)]
            if found:
                return found[0]
            time.sleep(0.02)
        raise AssertionError(f"never saw it; the stream: {self.events}")


def test_a_page_from_another_site_is_refused_and_a_proxied_api_call_needs_the_token(base):
    status, answer, _ = ask(f"{base}/api/health", headers={"Origin": "https://elsewhere.example"})
    assert status == 403 and "elsewhere.example" in answer["error"]
    status, _, headers = ask(f"{base}/api/health", headers={"Origin": "http://localhost:5173"})
    assert status == 200 and headers["Access-Control-Allow-Origin"] == "http://localhost:5173"
    base.d.dispatch(Chain("user"), "config.write", ["http.public_url", "https://mini.tailnet.ts.net/"], {})
    proxied = {"Host": "mini.tailnet.ts.net"}
    assert ask(f"{base}/api/health", headers={"Host": "other.example"})[0] == 403
    assert fetch(f"{base}/", headers={"Host": "other.example"})[0] == 403
    status, answer, _ = ask(f"{base}/api/health", headers=proxied)                       # no token set: refused
    assert status == 401 and "secret_token" in answer["error"]
    assert fetch(f"{base}/", headers=proxied)[0] == 200                                   # the shell is public
    assert ask(f"{base}/api/health")[0] == 200                                            # local: free while no token is set
    base.d.dispatch(Chain("user"), "config.write", ["http.secret_token", "s3cret"], {})
    assert ask(f"{base}/api/plugins/list", headers=proxied)[0] == 401
    assert ask(f"{base}/api/plugins/list")[0] == 401                                      # set: needed locally too
    assert ask(f"{base}/api/plugins/list", headers={**proxied, "Authorization": "Bearer s3cret"})[0] == 200
    assert ask(f"{base}/api/plugins/list?token=s3cret", headers=proxied)[0] == 200
    assert fetch(f"{base}/shell/main.js", headers=proxied)[0] == 200
    status, _, headers = ask(f"{base}/api/health?token=s3cret", headers={"Origin": "https://mini.tailnet.ts.net"})
    assert status == 200 and headers["Access-Control-Allow-Origin"] == "https://mini.tailnet.ts.net"


def test_the_bridge_offers_only_the_kernel_calls_it_shows(base):
    status, answer, _ = ask(f"{base}/api/plugins/list")                                   # GET, no arguments
    assert status == 200 and "http" in [p["name"] for p in answer["value"]]
    status, answer, _ = ask(f"{base}/api/plugins/describe", {"name": "http"})
    assert status == 200 and answer["value"]["name"] == "http"
    status, answer, _ = ask(f"{base}/api/plugins/list", {"nowhere": 1})
    assert status == 400 and "argument" in answer["error"]
    for call in ("conversations/list", "fs/read", "kinds/call"):                          # not in the list
        status, answer, _ = ask(f"{base}/api/{call}", {})
        assert status == 404 and "not offered over HTTP" in answer["error"], call
    assert ask(f"{base}/api/nowhere/at/all")[0] == 404


def test_a_question_reaches_every_device_closes_on_all_and_a_reconnect_catches_up(base):
    assert ask(f"{base}/api/ask", {"title": "Name?"})[0] == 202           # nobody connected: it is not put here
    phone, desk = Stream(f"{base}/api/events"), Stream(f"{base}/api/events")
    for device in (phone, desk):
        assert device.sees(lambda e: e["type"] == "snapshot")[1]["dialogs"] == []
    assert ask(f"{base}/api/ask", {"title": "Your name?", "schema": {"type": "string"}})[0] == 202
    seen, dialog = phone.sees(lambda e: e["type"] == "dialog" and e["dialog"]["title"] == "Your name?")
    assert desk.sees(lambda e: e["type"] == "dialog")[1]["dialog"]["id"] == dialog["dialog"]["id"]
    id = dialog["dialog"]["id"]
    assert [d["id"] for d in ask(f"{base}/api/dialogs")[1]] == [id]
    status, answer, _ = ask(f"{base}/api/dialogs/{id}", {"answer": 5})                    # the kernel's own check
    assert status == 400 and "text" in answer["error"]
    assert ask(f"{base}/api/dialogs/{id}", {"answer": "Ann"})[0] == 200
    for device in (phone, desk):
        device.sees(lambda e: e["type"] == "dialog_closed" and e["id"] == id)
    assert ask(f"{base}/api/dialogs")[1] == [] and ask(f"{base}/api/dialogs/{id}", {"answer": "Ann"})[0] == 404
    back = Stream(f"{base}/api/events?after={seen}")                                       # what it missed, no snapshot
    back.sees(lambda e: e["type"] == "dialog_closed" and e["id"] == id)
    assert [e["type"] for _, e in back.events] == ["dialog_closed"]
    request = urllib.request.Request(f"{base}/api/events", headers={"Last-Event-ID": "another.1"})
    stale = Stream(request)                                                                # another series: a snapshot
    assert stale.sees(lambda e: True)[1] == {"type": "snapshot", "dialogs": []}


def test_the_shell_is_served_for_any_address_and_nothing_outside_it(base):
    for path in ("/", "/vcs/history", "/some/deep/link?x=1"):
        status, body, headers = fetch(f"{base}{path}")
        assert status == 200 and headers["Content-Type"].startswith("text/html") and b"/shell/main.js" in body, path
        assert "default-src 'self'" in headers["Content-Security-Policy"]
    status, _, headers = fetch(f"{base}/shell/main.js")
    assert status == 200 and headers["Content-Type"].startswith("text/javascript")
    assert fetch(f"{base}/shell/main.js", headers={"If-None-Match": headers["ETag"]})[0] == 304
    assert fetch(f"{base}/sw.js")[0] == 200 and fetch(f"{base}/manifest.webmanifest")[0] == 200
    for path in ("/shell/../plugin.py", "/shell/%2e%2e/plugin.py", "/shell/.hidden.js", "/shell/nowhere.js",
                 "/kit/v1/../../plugin.py", "/kit/v2/x.js", "/shell/main.py"):
        assert fetch(f"{base}{path}")[0] == 404, path
    assert fetch(f"{base}/", {"x": 1})[0] == 405
