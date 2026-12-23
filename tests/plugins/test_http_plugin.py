"""The bundled HTTP front end (bundled/plugins/http), driven as a browser would: urllib against the port the
kernel listens on, with http the only plugin loaded (it requires nothing).

Plugin tests (see tests/README.md): a question from the kernel reaches every connected device through the one
event stream and closes on all of them when one answers (tenet 11), and a device that reconnects is sent what it
missed. The bridge offers only the kernel calls the plugin's code shows. A page from another site is refused, and an
/api request through a proxy needs the token; the shell's files are public, and no path reaches outside them. A
plugin's page is read only with the key the shell was given for it, and reaches only its own plugin's kind="page"
methods, for calls and for the bytes sb.url serves (whole, or a range); a change to its files is heard, and
every device told, and one made outside Second Brain changes its stamp. The settings page never receives a secret.
Keeping devices in step (docs/HTTP.md, §8): a plugin's write tells every device its
pages should read again ("used"), and a page's reads never do (they would echo for ever); a call sent again with the
same id is done once; and devices that drop and reconnect at random all end with the server's open questions.
A page's stream reaches only the connection reading it, item by item, a reader whose connection changed is sent
what it missed, and a shared one is read once for all its readers and closed when the last leaves. A page's socket
(sb.socket) is opened only with a ticket for its own plugin's methods, carries messages both ways in order, and closes
its method when it ends. A plugin that calls another is told to the devices as at work, both by name; a page asking its own
plugin is not.
Waits poll (20 s), never fixed sleeps.
"""
import json
import random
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


PAGEY = """
from threading import Event
from kernel import Plugin, capability, when_closed


class Pagey(Plugin):
    name = "pagey"
    description = "A plugin with a page, for the tests."

    @capability("pagey", kind="page")
    def hello(self, sdk, name: str) -> str:
        \"\"\"For its page.\"\"\"
        return f"hello {name}"

    @capability("pagey", kind="page")
    def edit(self, sdk) -> None:
        \"\"\"Change its own page, as the agent would.\"\"\"
        sdk.fs.write(sdk.paths.get("self") + "/pages/one/app.js", "sb.ready() // edited")

    @capability("pagey", kind="page")
    def bump(self, sdk) -> int:
        \"\"\"Count, and write the count down.\"\"\"
        self.n = getattr(self, "n", 0) + 1
        sdk.fs.write("count.txt", str(self.n))
        return self.n

    @capability("pagey", kind="page")
    def ticks(self, sdk, n: int):
        \"\"\"0 to n-1, a stream.\"\"\"
        yield from range(n)

    @capability("pagey", kind="page", shared=True)
    def news(self, sdk):
        \"\"\"News, until nobody reads it.\"\"\"
        gone, i = Event(), 0
        when_closed(gone.set)
        try:
            while not gone.wait(0.05):
                yield i
                i += 1
        finally:
            self.closed = getattr(self, "closed", 0) + 1

    @capability("pagey", kind="page")
    def chatter(self, sdk, socket: str, start: int = 0):
        \"\"\"A socket's method: hello, two bytes, then each message its receiver heard, until "stop" or the end.\"\"\"
        gone, self.said = Event(), {**getattr(self, "said", {}), socket: []}
        when_closed(gone.set)
        try:
            yield {"hello": start, "socket": bool(socket)}
            yield b"\\x00\\x01"
            while not gone.wait(0.02):
                while self.said[socket]:
                    message = self.said[socket].pop(0)
                    if message == "stop":
                        return
                    yield {"echo": message}
        finally:
            self.ended = getattr(self, "ended", 0) + 1

    @capability("pagey", kind="page")
    def chatter_heard(self, sdk, socket: str, message, start: int = 0) -> None:
        \"\"\"A socket's receiver.\"\"\"
        self.said[socket].append(message if not isinstance(message, bytes) else message.hex())

    @capability("pagey", kind="page")
    def chatters_ended(self, sdk) -> int:
        \"\"\"How many times chatter ended.\"\"\"
        return getattr(self, "ended", 0)

    @capability("pagey", kind="page")
    def closes(self, sdk) -> int:
        \"\"\"How many times news was closed.\"\"\"
        return getattr(self, "closed", 0)

    @capability("pagey", kind="page")
    def blob(self, sdk, offset: int = 0, length: int = 0) -> dict:
        \"\"\"Bytes, a window at a time (sb.url).\"\"\"
        data = bytes(range(256)) * 40
        return {"size": len(data), "data": data[offset:offset + length] if length else data[offset:]}

    @capability("pagey", kind="page")
    def ask_another(self, sdk) -> None:
        \"\"\"Use another plugin's tool.\"\"\"
        sdk.kinds.call("tool", "memory.recall", {"query": "bicycle"})

    @capability("pagey")
    def hidden(self, sdk) -> str:
        \"\"\"Not for pages.\"\"\"
        return "no"
"""


@pytest.fixture
def base(tmp_path, logfile, monkeypatch):
    paths.relocate(tmp_path / "data")                          # the real bundled plugins load; http needs none of them
    paths.ensure_layout()
    page = paths.WORKSPACE.path / "plugins" / "pagey"         # and one with a page, in the workspace
    (page / "pages" / "one").mkdir(parents=True)
    (page / "plugin.py").write_text(PAGEY, encoding="utf-8")
    (page / "pages" / "one" / "index.html").write_text('<title>One</title><p>one</p><script type="module" src="app.js"></script>',
                                                     encoding="utf-8")
    (page / "pages" / "one" / "app.js").write_text("sb.ready()", encoding="utf-8")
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
    ours = "http://localhost:" + base.rsplit(":", 1)[1]
    status, _, headers = ask(f"{base}/api/health", headers={"Origin": ours})
    assert status == 200 and headers["Access-Control-Allow-Origin"] == ours
    assert ask(f"{base}/api/health", headers={"Origin": "http://localhost:5173"})[0] == 403   # another program's page
    image = {"Sec-Fetch-Dest": "image", "Sec-Fetch-Site": "cross-site"}                 # <img src=".../api/...">: no Origin
    assert ask(f"{base}/api/health", headers=image)[0] == 403
    assert "frame-ancestors 'self'" in fetch(f"{base}/")[2]["Content-Security-Policy"]    # nobody else frames the shell
    base.d.dispatch(Chain("user"), "config.write", ["http.public_url", "https://mini.tailnet.ts.net/"], {})
    proxied = {"Host": "mini.tailnet.ts.net"}
    assert ask(f"{base}/api/health", headers={"Host": "other.example"})[0] == 403
    assert fetch(f"{base}/", headers={"Host": "other.example"})[0] == 403
    status, answer, _ = ask(f"{base}/api/health", headers=proxied)                       # no token set: refused
    assert status == 401 and "secret_token" in answer["error"]
    assert fetch(f"{base}/", headers=proxied)[0] == 200                                   # the shell is public
    assert ask(f"{base}/api/health")[0] == 200                                            # local: free while no token is set
    assert ask(f"{base}/api/health", headers={"X-Forwarded-For": "100.64.0.2"})[0] == 401     # a proxy that rewrote Host
    base.d.dispatch(Chain("user"), "config.write", ["http.secret_token", "s3cret"], {})
    assert ask(f"{base}/api/plugins/list", {}, proxied)[0] == 401
    assert ask(f"{base}/api/plugins/list", {})[0] == 401                                  # set: needed locally too
    assert ask(f"{base}/api/plugins/list", {}, {**proxied, "Authorization": "Bearer s3cret"})[0] == 200
    assert ask(f"{base}/api/plugins/list", {}, {**proxied, "Authorization": "s3cret"})[0] == 401
    assert ask(f"{base}/api/plugins/list?token=s3cret", {}, proxied)[0] == 200
    assert fetch(f"{base}/shell/main.js", headers=proxied)[0] == 200
    status, _, headers = ask(f"{base}/api/health?token=s3cret", headers={"Origin": "https://mini.tailnet.ts.net"})
    assert status == 200 and headers["Access-Control-Allow-Origin"] == "https://mini.tailnet.ts.net"


def test_the_bridge_offers_only_the_kernel_calls_it_shows(base):
    assert ask(f"{base}/api/plugins/list")[0] == 405                                      # a GET never acts
    status, answer, _ = ask(f"{base}/api/plugins/list", {})
    assert status == 200 and "http" in [p["name"] for p in answer["value"]]
    status, answer, _ = ask(f"{base}/api/plugins/describe", {"name": "http"})
    assert status == 200 and answer["value"]["name"] == "http"
    status, answer, _ = ask(f"{base}/api/plugins/list", {"nowhere": 1})
    assert status == 400 and "argument" in answer["error"]
    for call in ("conversations/list", "fs/read", "kinds/call"):                          # not in the list
        status, answer, _ = ask(f"{base}/api/{call}", {})
        assert status == 404 and "not offered over HTTP" in answer["error"], call
    assert ask(f"{base}/api/nowhere/at/all")[0] == 404
    agent = {"Cookie": "second_brain_agent=1"}                                            # the agent's browser reads,
    assert ask(f"{base}/api/plugins/list", {}, agent)[0] == 200
    assert ask(f"{base}/api/approvals/set_mode", {"name": "yolo"}, agent)[0] == 403         # but has none of the
    change = {"plugin": "http", "method": "change_setting", "args": {"plugin": "http", "name": "port", "value": 0}}
    assert ask(f"{base}/api/call", change, agent)[0] == 403                                # person's controls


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
    status, answer, _ = ask(f"{base}/api/dialogs/{id}", {"answer": "Ann"}, {"Cookie": "a=b; second_brain_agent=1"})
    assert status == 403 and "agent's browser" in answer["error"]                         # never answers for the person
    assert ask(f"{base}/api/dialogs/{id}", {"answer": "Ann"})[0] == 200
    for device in (phone, desk):
        device.sees(lambda e: e["type"] == "dialog_closed" and e["id"] == id)
    assert ask(f"{base}/api/dialogs")[1] == [] and ask(f"{base}/api/dialogs/{id}", {"answer": "Ann"})[0] == 404
    back = Stream(f"{base}/api/events?after={seen}")                                       # what it missed, no snapshot
    back.sees(lambda e: e["type"] == "dialog_closed" and e["id"] == id)
    missed = [e["type"] for _, e in back.events if not e.get("live")]       # (a start-up "pages" may come late too)
    assert "snapshot" not in missed and missed.count("dialog_closed") == 1
    request = urllib.request.Request(f"{base}/api/events", headers={"Last-Event-ID": "another.1"})
    stale = Stream(request)                                                                # another series: a snapshot
    assert stale.sees(lambda e: not e.get("live"))[1] == {"type": "snapshot", "dialogs": []}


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


def test_a_page_is_read_with_its_key_and_reaches_only_its_own_plugins_page_methods(base):
    status, found, _ = ask(f"{base}/api/pages")
    assert status == 200 and {"plugin": "pagey", "page": "one", "path": "/pagey/one", "title": "One"}.items() <=         next(p for p in found if p["plugin"] == "pagey").items()
    status, key, _ = ask(f"{base}/api/frames", {"plugin": "pagey", "page": "one"})
    assert status == 200 and key["base"].endswith("/pagey/one/")
    assert key["title"] == "One" and "<p>one</p>" in key["html"] and key["modules"] == ["app.js"]   # opened in one request
    status, body, headers = fetch(f"{base}{key['base']}app.js", headers={"Origin": "null"})   # a frame's module script
    assert status == 200 and body == b"sb.ready()" and "sandbox" in headers["Content-Security-Policy"]
    assert fetch(f"{base}/pages/wrongkey/pagey/one/app.js")[0] == 404
    assert fetch(f"{base}{key['base'].replace('/one/', '/two/')}index.html")[0] == 404       # the key is for one page
    assert fetch(f"{base}{key['base']}../../../plugin.py")[0] == 404
    assert ask(f"{base}/api/health", headers={"Origin": "null"})[0] == 403                    # a frame reaches no /api
    status, answer, _ = ask(f"{base}/api/call", {"plugin": "pagey", "method": "hello", "args": {"name": "Ann"}})
    assert status == 200 and answer == {"value": "hello Ann"}
    for method in ("hidden", "nowhere"):
        assert ask(f"{base}/api/call", {"plugin": "pagey", "method": method, "args": {}})[0] == 404, method
    assert ask(f"{base}/api/frames", {"plugin": "pagey", "page": "two"})[0] == 404
    device = Stream(f"{base}/api/events")
    device.sees(lambda e: e["type"] == "snapshot")
    assert ask(f"{base}/api/call", {"plugin": "pagey", "method": "edit", "args": {}})[0] == 200
    device.sees(lambda e: e == {"type": "page_changed", "plugin": "pagey", "page": "one"})
    device.sees(lambda e: e["type"] == "pages")
    status, before, _ = ask(f"{base}/api/pages/pagey/one")
    (page := paths.WORKSPACE.path / "plugins" / "pagey" / "pages" / "one" / "style.css").write_text("p{}")  # an editor
    assert status == 200 and ask(f"{base}/api/pages/pagey/one")[1]["stamp"] != before["stamp"]
    assert fetch(f"{base}/kit/v1/form.js", headers={"Origin": "null"})[0] == 200               # a page imports the kit
    assert fetch(f"{base}/shell/sb.js", headers={"Origin": "null"})[0] == 200                  # Chrome Incognito sends it
    assert fetch(f"{base}/shell/main.js", headers={"Origin": "null"})[0] == 403                # but no more of the shell


def test_a_pages_bytes_come_by_address_whole_or_in_ranges_and_only_from_its_own_plugins_page_methods(base):
    blob = bytes(range(256)) * 40
    status, made, _ = ask(f"{base}/api/urls", {"plugin": "pagey", "page": "one", "method": "blob", "args": {}})
    assert status == 200 and "/~url/" in made["url"]
    assert ask(f"{base}/api/urls", {"plugin": "pagey", "page": "one", "method": "blob", "args": {}})[1] == made
    status, body, headers = fetch(f"{base}{made['url']}", headers={"Origin": "null"})       # an <img> in the frame
    assert status == 200 and body == blob and headers["Content-Type"] == "application/octet-stream"
    status, body, headers = fetch(f"{base}{made['url']}", headers={"Range": "bytes=10-19"})   # a <video> seeking
    assert status == 206 and body == blob[10:20] and headers["Content-Range"] == f"bytes 10-19/{len(blob)}"
    status, text, _ = ask(f"{base}/api/urls", {"plugin": "pagey", "page": "one", "method": "hello", "args": {"name": "Ann"}})
    status, body, headers = fetch(f"{base}{text['url']}")
    assert status == 200 and body == b"hello Ann" and headers["Content-Type"].startswith("text/plain")
    for method in ("hidden", "nowhere"):
        assert ask(f"{base}/api/urls", {"plugin": "pagey", "page": "one", "method": method, "args": {}})[0] == 404, method
    key = made["url"].split("/")[2]
    assert fetch(f"{base}{made['url'].replace(key, 'wrongkey')}")[0] == 404
    assert fetch(f"{base}{made['url'].replace('/one/', '/two/')}")[0] == 404                   # the address is the page's


def test_the_settings_page_shows_every_setting_and_never_a_secret(base):
    base.d.dispatch(Chain("user"), "config.write", ["http.secret_token", "s3cret-token"], {})
    calling = {"Authorization": "Bearer s3cret-token"}
    status, answer, _ = ask(f"{base}/api/call", {"plugin": "http", "method": "all_settings", "args": {}}, calling)
    http = next(p for p in answer["value"] if p["plugin"] == "http")
    rows = {r["name"]: r for r in http["settings"]}
    assert status == 200 and rows["secret_token"]["value"] is None and rows["secret_token"]["set"] is True
    assert "s3cret-token" not in json.dumps(answer)
    status, answer, _ = ask(f"{base}/api/call", {"plugin": "http", "method": "change_setting",
                                                 "args": {"plugin": "http", "name": "allowed_origins", "value": "https://a.example"}}, calling)
    assert status == 200 and answer["value"]["value"] == "https://a.example"
    status, answer, _ = ask(f"{base}/api/call", {"plugin": "http", "method": "change_setting",
                                                 "args": {"plugin": "http", "name": "port", "value": "eighty"}}, calling)
    assert status == 400                                                                        # the kernel's check


def test_a_write_tells_every_device_a_read_never_echoes_and_a_call_sent_again_is_done_once(base):
    phone, desk = Stream(f"{base}/api/events"), Stream(f"{base}/api/events")
    for device in (phone, desk):
        device.sees(lambda e: e["type"] == "snapshot")
    used = {"type": "used", "plugin": "http"}

    def write(value):                                                                     # a write: http's pages
        counts = [[e for _, e in device.events].count(used) for device in (phone, desk)]
        status, _, _ = ask(f"{base}/api/call", {"plugin": "http", "method": "change_setting",
                                                "args": {"plugin": "http", "name": "allowed_origins", "value": value}})
        assert status == 200
        for device, count in zip((phone, desk), counts):
            device.sees(lambda e: [e for _, e in device.events].count(used) > count)

    write("https://a.example")
    seen = -1
    while seen != len(phone.events):                         # whatever loading the plugins told has been told: a
        seen = len(phone.events)                             # second with nothing new (under load it comes late)
        time.sleep(1)
    before = list(phone.events)
    for _ in range(3):                                                                    # reads: no news
        assert ask(f"{base}/api/call", {"plugin": "pagey", "method": "hello", "args": {"name": "Ann"}})[0] == 200
    write("https://b.example")
    assert {"type": "used", "plugin": "pagey"} not in [e for _, e in phone.events[len(before):]]
    bump, once = {"plugin": "pagey", "method": "bump", "args": {}}, {"Idempotency-Key": "a1"}
    assert ask(f"{base}/api/call", bump, once)[1] == {"value": 1}
    assert ask(f"{base}/api/call", bump, once)[1] == {"value": 1}                         # the answer was lost: again
    assert ask(f"{base}/api/call", bump, {"Idempotency-Key": "a2"})[1] == {"value": 2}
    for device in (phone, desk):
        device.sees(lambda e: e == {"type": "used", "plugin": "pagey"})


def test_a_plugin_that_calls_another_is_told_as_at_work_and_a_page_asking_its_own_is_not(base):
    device = Stream(f"{base}/api/events")
    device.sees(lambda e: e["type"] == "snapshot")
    for method in ("bump", "closes", "ask_another"):
        assert ask(f"{base}/api/call", {"plugin": "pagey", "method": method, "args": {}})[0] == 200
    device.sees(lambda e: e["type"] == "work" and "memory" in e["plugins"])
    told = [e["plugins"] for _, e in device.events if e["type"] == "work" and "pagey" in e["plugins"]]
    assert len(told) == 1 and told[0]["pagey"] is True, told                  # it called; its own page's calls say nothing


class Device:
    """A device keeping the open questions as the stream tells them. Offline, it stops reading (as a phone that
    changed networks: the server notices later); back online, it reconnects with the last id it saw."""

    def __init__(self, base):
        self.base, self.last, self.open, self.stream = base, "", {}, None
        self.online()

    def online(self):
        if self.stream is None:
            self.stream, self.read = Stream(f"{self.base}/api/events" + (f"?after={self.last}" if self.last else "")), 0

    def offline(self):
        self.catch_up()
        self.stream = None

    def catch_up(self):
        events = list(self.stream.events) if self.stream else []
        for id, e in events[self.read:]:
            if e["type"] == "snapshot":
                self.open = {d["id"]: d for d in e["dialogs"]}
            elif e["type"] == "dialog":
                self.open[e["dialog"]["id"]] = e["dialog"]
            elif e["type"] == "dialog_closed":
                self.open.pop(e["id"], None)
            self.last = id
        self.read = len(events)


def test_devices_that_drop_and_reconnect_at_random_all_end_with_the_servers_questions(base):
    luck = random.Random(7)
    devices = [Device(base) for _ in range(3)]
    for i in range(6):
        assert ask(f"{base}/api/ask", {"title": f"Question {i}?", "schema": {"type": "string"}})[0] == 202

    def asked(other=None):
        end = time.monotonic() + 20
        while time.monotonic() < end:
            open = [d for d in ask(f"{base}/api/dialogs")[1] if d["id"] != other]
            if open:
                return open[0]["id"]
            time.sleep(0.02)
        raise AssertionError("no question came")

    id = asked()
    for _ in range(5):                                       # the kernel shows one at a time: answer five of six
        away = [device for device in devices if luck.random() < 0.5]
        for device in away:                                  # these miss the answer and the next question
            device.offline()
        once = {"Idempotency-Key": f"answer-{id}"}
        assert ask(f"{base}/api/dialogs/{id}", {"answer": "yes"}, once)[0] == 200
        if luck.random() < 0.5:                              # the answer was lost on the way: sent again
            assert ask(f"{base}/api/dialogs/{id}", {"answer": "yes"}, once)[0] == 200
        id = asked(id)
        for device in away:
            device.online()
    end = time.monotonic() + 20
    while time.monotonic() < end:
        for device in devices:
            device.catch_up()
        if all(set(device.open) == {id} for device in devices):
            break
        time.sleep(0.02)
    assert [set(device.open) for device in devices] == [{id}] * 3


def test_a_stream_comes_item_by_item_and_a_shared_one_is_read_once_until_its_last_reader_leaves(base):
    device, other = Stream(f"{base}/api/events"), Stream(f"{base}/api/events")
    conn = device.sees(lambda e: e["type"] == "hello")[1]["connection"]

    def open(method, args, member):
        return ask(f"{base}/api/streams", {"plugin": "pagey", "method": method, "args": args, "connection": conn,
                                           "member": member})

    status, ticks, _ = open("ticks", {"n": 3}, "m1")
    assert status == 200
    device.sees(lambda e: e == {"type": "stream_end", "id": ticks["id"], "live": True})
    assert [i for _, e in device.events if e["type"] == "stream" and e["id"] == ticks["id"] for i in e["items"]] == [0, 1, 2]
    assert not [e for _, e in other.events if e["type"].startswith("stream")]              # only to its reader
    assert ask(f"{base}/api/call", {"plugin": "pagey", "method": "ticks", "args": {"n": 1}})[0] == 400
    assert open("hello", {"name": "Ann"}, "m2")[0] == 400                                   # not a stream
    first, second = open("news", {}, "a")[1], open("news", {}, "b")[1]
    assert first["id"] == second["id"]                                                      # one reading
    device.sees(lambda e: e["type"] == "stream" and e["id"] == first["id"] and e["n"] >= 3)
    moved = other.sees(lambda e: e["type"] == "hello")[1]["connection"]                    # a's device changed connection
    claimed = ask(f"{base}/api/streams/claim", {"connection": moved, "members": {"a": {"id": first["id"], "next": 1}}})
    assert claimed[0] == 200 and claimed[1] == {"streams": {"a": True}}
    other.sees(lambda e: e["type"] == "stream" and e["id"] == first["id"] and e["n"] >= 6)
    sent = {e["n"] + k for _, e in other.events if e["type"] == "stream" and e["id"] == first["id"] for k in range(len(e["items"]))}
    assert sent == set(range(1, max(sent) + 1))                                              # what it missed, then on: no gap
    closes = lambda: ask(f"{base}/api/call", {"plugin": "pagey", "method": "closes", "args": {}})[1]["value"]
    assert ask(f"{base}/api/streams/{first['id']}/leave", {"member": "a"})[0] == 200
    assert closes() == 0                                                                    # b still reads it
    assert ask(f"{base}/api/streams/{first['id']}/leave", {"member": "b"})[0] == 200
    end = time.monotonic() + 20
    while closes() != 1 and time.monotonic() < end:
        time.sleep(0.02)
    assert closes() == 1


class Socket:
    """A WebSocket from a device, read as frames: (opcode, data)."""

    def __init__(self, base, ticket, origin=""):
        host, port = base[len("http://"):].split(":")
        self.s = socket.create_connection((host, int(port)), timeout=20)
        extra = f"Origin: {origin}\r\n" if origin else ""
        self.s.sendall(f"GET /api/sockets/{ticket} HTTP/1.1\r\nHost: {host}:{port}\r\nUpgrade: websocket\r\n"
                       f"Connection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n"
                       f"Sec-WebSocket-Version: 13\r\n{extra}\r\n".encode())
        head = b""
        while not head.endswith(b"\r\n\r\n"):
            head += self.s.recv(1)
        self.status = int(head.split()[1])

    def send(self, op, data):
        n, mask = len(data), b"\x09\x08\x07\x06"
        size = bytes([0x80 | n]) if n < 126 else bytes([0xFE]) + n.to_bytes(2, "big")
        self.s.sendall(bytes([0x80 | op]) + size + mask + bytes(b ^ mask[i % 4] for i, b in enumerate(data)))

    def read(self):
        def exactly(n):
            data = b""
            while len(data) < n:
                got = self.s.recv(n - len(data))
                if not got:
                    raise EOFError
                data += got
            return data
        first, second = exactly(2)
        n = second & 0x7F
        if n >= 126:
            n = int.from_bytes(exactly(2 if n == 126 else 8), "big")
        op, data = first & 0x0F, exactly(n)
        return (op, json.loads(data)) if op == 1 else (op, data)


def test_a_pages_socket_needs_a_ticket_for_its_own_plugins_methods_and_carries_messages_both_ways_in_order(base):
    def ticket(method="chatter", receiver="chatter_heard", **more):
        return ask(f"{base}/api/sockets", {"plugin": "pagey", "method": method, "args": {"start": 3}, "receiver": receiver, **more})

    for method, receiver in (("hello", "chatter_heard"), ("chatter", "ticks"), ("hidden", ""), ("chatter", "hidden")):
        assert ticket(method, receiver)[0] in (400, 404), (method, receiver)   # a yielding method, a plain receiver, both pages'
    status, given, _ = ticket()
    assert status == 200
    assert Socket(base, given["ticket"], origin="https://elsewhere.example").status == 403   # another site's page
    status, given, _ = ticket()
    device = Socket(base, given["ticket"])
    assert device.status == 101
    assert Socket(base, given["ticket"]).status == 404                                       # a ticket opens one socket
    assert device.read() == (1, {"hello": 3, "socket": True})
    assert device.read() == (2, b"\x00\x01")                                              # bytes go as binary
    for word in ("one", "two", "three"):
        device.send(1, json.dumps(word).encode())
    device.send(2, b"\xff")
    assert [device.read() for _ in range(4)] == [(1, {"echo": "one"}), (1, {"echo": "two"}), (1, {"echo": "three"}),
                                                 (1, {"echo": "ff"})]
    device.send(1, b'"stop"')                                                                # the method ends: its end, then a close
    assert device.read() == (1, {"sb/end": {}})
    assert device.read()[0] == 8
    ended = lambda: ask(f"{base}/api/call", {"plugin": "pagey", "method": "chatters_ended", "args": {}})[1]["value"]
    assert ended() == 1
    other = Socket(base, ticket()[1]["ticket"])
    assert other.read()[0] == 1
    other.send(8, b"\x03\xe8")                                                              # the page closes it: the method ends
    end = time.monotonic() + 20
    while ended() != 2 and time.monotonic() < end:
        time.sleep(0.02)
    assert ended() == 2
