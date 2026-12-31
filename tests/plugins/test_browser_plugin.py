"""The browser plugin (bundled/plugins/browser), in a real headless browser (skipped when none is installed).

Plugin tests (see tests/README.md): the SDK drives a real page (an address asks once per site and tab,
filling and a click reach it, and an action returns without waiting for what it leads to), a named tab
is the same tab to every caller, and a file: address is refused. Only the person, on the browser page,
uses a tab unjudged, and a sign-in tab is private and free only when the person asked on a page.
"""
import os
import socket
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import MappingProxyType

import pytest

from conftest import only
from kernel import installs, paths, store
from kernel.dispatch import Dispatcher
from kernel.lifecycle import Lifecycle
from kernel.security import Chain

# --- in a real browser ------------------------------------------------------------------------

CANDIDATES = [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
              r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
              r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
              r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
              "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
              "/usr/bin/google-chrome", "/usr/bin/chromium", "/usr/bin/chromium-browser"]
BROWSER = next((p for p in CANDIDATES if os.path.exists(p)), None)

WRITES, COOKIES = [], []
PAGE = b"""<!doctype html><title>Notes</title>
<form action="/notes" method="post"><input name="text" value="hello"><button>Save note</button></form>
<a href="/more">More notes</a>"""


class Site(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        body = PAGE if self.path != "/field" else b"""<!doctype html>
        <input style="position:absolute;left:60px;top:60px;width:180px;height:40px"
               oninput="parent.postMessage(this.value, '*')">"""
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        WRITES.append(urllib.parse.urlsplit(self.path).path)
        COOKIES.append(self.headers.get("Cookie") or "")
        self.send_response(200)
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"ok")


@pytest.mark.skipif(BROWSER is None, reason="no Chrome, Edge or Chromium installed")
def test_the_sdk_drives_a_real_page_and_an_address_asks_once_per_site(tmp_path, logfile, monkeypatch):
    site = ThreadingHTTPServer(("127.0.0.1", 0), Site)
    threading.Thread(target=site.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{site.server_address[1]}/"
    asked = []

    def person(dialog):
        if dialog.kind != "approval":
            return None
        asked.append(dialog.title)
        return "once"                                         # starting the browser, reaching it, the site

    paths.relocate(tmp_path / "data")                         # the real bundled plugins load
    paths.ensure_layout()
    monkeypatch.setattr(installs, "PIP", lambda args: (0, ""))
    store.write("settings", {"browser.browser_path": BROWSER})
    life = Lifecycle(Dispatcher(answerer=person))
    only("browser", "http", "mcp")
    life.start()
    chain = Chain("user", tags=MappingProxyType({"conversation": "c1"}))     # the person: the layer below browse is theirs

    def browser(name, *args):
        return life.dispatcher.dispatch(chain, f"browser.{name}", list(args), {})

    def ref(page, role):
        return next(it["ref"] for it in page["items"] if it["role"] == role)

    visits = lambda: [t for t in asked if t.startswith("Let the browser go to")]
    try:
        WRITES.clear()
        tab = browser("page", "notes")
        browser("goto", tab, base)
        assert visits() == [f"Let the browser go to 127.0.0.1:{site.server_address[1]}"]
        browser("goto", browser("page", "notes"), base + "more")              # the same tab, the same site: asked once
        assert len(visits()) == 1 and browser("pages") == [{"name": "notes", "url": base + "more"}]

        browser("goto", tab, base)
        page = browser("snapshot", tab)
        browser("fill", tab, ref(page, "textbox"), "bought milk")
        assert any(it.get("value") == "bought milk" for it in browser("snapshot", tab)["items"])
        browser("click", tab, ref(page, "button"))                             # returns at once: the post follows
        end = time.monotonic() + 10
        while not WRITES and time.monotonic() < end:
            time.sleep(0.05)
        assert WRITES == ["/notes"]
        assert "second_brain_agent=1" in COOKIES[-1]          # on this computer, the browser says it is an agent's
        assert browser("evaluate", tab, "(n) => n * 2", 21) == 42
        browser("goto", tab, base)
        browser("evaluate", tab, "() => { document.querySelector('a').target = '_blank'; }")
        browser("click", tab, ref(browser("snapshot", tab), "link"))           # a new window: this tab goes there
        end = time.monotonic() + 10
        while browser("url", tab) != base + "more" and time.monotonic() < end:
            time.sleep(0.05)
        assert browser("pages") == [{"name": "notes", "url": base + "more"}]
        assert browser("close", "notes") is True and browser("pages") == []    # by its name
        tab = browser("page", "notes")
        with pytest.raises(Exception, match="http and https"):
            browser("goto", tab, "file:///C:/Windows/win.ini")
    finally:
        life.stop()
        life.dispatcher.close()
        site.shutdown()


@pytest.mark.skipif(BROWSER is None, reason="no Chrome, Edge or Chromium installed")
def test_only_the_person_uses_a_tab_unjudged_and_a_sign_in_tab_is_private(tmp_path, logfile, monkeypatch):
    site = ThreadingHTTPServer(("127.0.0.1", 0), Site)
    threading.Thread(target=site.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{site.server_address[1]}/"
    asked = []

    def person(dialog):
        if dialog.kind != "approval":
            return None
        asked.append(dialog.title)
        return "once"

    with socket.socket() as free:                             # http runs, on a port nobody else has
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    paths.relocate(tmp_path / "data")
    paths.ensure_layout()
    monkeypatch.setattr(installs, "PIP", lambda args: (0, ""))
    store.write("settings", {"browser.browser_path": BROWSER, "http.port": port, "kernel.approval_mode": "yolo"})
    life = Lifecycle(Dispatcher(answerer=person))
    only("browser", "http", "mcp")
    life.start()                                              # http loads (yolo lets it listen), then the person is asked
    life.dispatcher.dispatch(Chain("user"), "approvals.set_mode", ["ask"], {})

    def call(chain, name, *args):
        return life.dispatcher.dispatch(chain, f"browser.{name}", list(args), {})

    def from_page(chain, name, **args):                       # as http calls a page member
        return life.dispatcher.dispatch(chain, "kinds.call", ["page", f"browser.{name}", args], {})

    user = Chain("user")
    page = Chain("user", links=("http",))                     # the person, on a page of the web front end
    agents_browser = Chain("user", links=("http",), tags=MappingProxyType({"agent_browser": True}))
    try:
        tab = call(user, "page", "work")
        call(user, "goto", tab, base)
        call(user, "snapshot", tab)
        key = from_page(page, "view", tab="work")["key"]
        typed = {"t": "input", "events": [{"t": "text", "text": "x"}]}

        def say(socket, message):
            from_page(page, "watch_said", key=key, socket=socket, message=message)

        stream = from_page(page, "watch", key=key, socket="a view")
        life.dispatcher.dispatch(page, "stream.next", [stream], {})
        say("a view", typed)
        assert not any("own hands" in n for n in call(user, "snapshot", tab)["notes"])
        for kind in ("take", "media"):
            with pytest.raises(Exception, match="own hands"):
                from_page(agents_browser, "watch_said", key=key, socket="a view", message={"t": kind})
        # Add a cross-site frame after the view opens. The field must be where the picture shows it,
        # including on a phone whose screen density differs from the headless window's (KI-211).
        call(user, "evaluate", tab, """url => new Promise(resolve => {
            const frame = document.createElement('iframe');
            frame.style = 'position:absolute;left:80px;top:150px;width:500px;height:300px';
            frame.onload = () => resolve(true);
            window.onmessage = e => document.title = e.data;
            frame.src = url;
            document.body.append(frame);
        })""", base.replace("127.0.0.1", "localhost") + "field")
        other = from_page(page, "watch", key=key, socket="another")
        life.dispatcher.dispatch(page, "stream.next", [other], {})
        say("a view", {"t": "take"})
        say("another", {"t": "take"})
        say("another", typed)
        assert not any("own hands" in n for n in call(user, "snapshot", tab)["notes"])
        say("a view", {"t": "hello", "w": 388, "h": 680, "dpr": 2})
        say("a view", {"t": "fit", "seq": 1, "w": 388, "h": 680, "dpr": 2})
        say("another", {"t": "fit", "w": 900, "h": 600})
        call(user, "press", tab, "", "Tab")
        for _ in range(12):
            item = life.dispatcher.dispatch(page, "stream.next", [stream], {})["items"][0]
            if isinstance(item, dict) and item.get("t") == "frame":
                assert (item["w"], item["h"]) == (388, 680)
                life.dispatcher.dispatch(page, "stream.next", [stream], {})   # its JPEG
                break
        else:
            pytest.fail("no picture after taking control")
        say("a view", {"t": "input", "fw": 388, "fh": 680, "events": [
            {"t": t, "x": 175 / 388, "y": 235 / 680, "button": "left", "b": int(t == "down")}
            for t in ("down", "up")]})
        say("a view", typed)
        assert any("own hands" in n for n in call(user, "snapshot", tab)["notes"])    # the agent is told, once
        with pytest.raises(Exception, match="own hands"):     # the agent's browser does not pose as them
            from_page(agents_browser, "watch_said", key=key, socket="a view", message=typed)

        # Only a deliberate switch can displace the first viewer. Late input from it is ignored.
        say("another", {"t": "take", "transfer": True})
        say("a view", typed)
        say("another", {"t": "input", "events": [{"t": "text", "text": "y"}]})
        end = time.monotonic() + 3
        while call(user, "title", tab) != "xy" and time.monotonic() < end:
            time.sleep(0.05)
        assert call(user, "title", tab) == "xy"
        life.dispatcher.dispatch(page, "stream.close", [other], {})

        # Using the viewer leaves the SDK free to act in the very same tab.
        call(user, "evaluate", tab, "() => document.title = 'shared'")
        assert call(user, "title", tab) == "shared"
        call(user, "reload", tab)
        life.dispatcher.dispatch(page, "stream.close", [stream], {})
        call(user, "reload", tab)

        asked.clear()
        call(Chain("user", links=("http", "mcp")), "sign_in", base + "more", "sign in to notes")   # a Sign in button
        assert asked == [] and from_page(page, "view", tab="sign in to notes")["url"] == base + "more"
        private = call(user, "page", "sign in to notes")
        call(user, "evaluate", private, "() => { document.cookie = 'signed=in'; }")
        assert "signed=in" not in call(user, "evaluate", tab, "() => document.cookie")    # its own profile
        call(user, "close", private)
        assert from_page(page, "view", tab="sign in to notes") is None
        call(Chain("user", links=("agent", "mcp")), "sign_in", base, "sign in again")   # not from a page: asks
        assert [t for t in asked if "sign-in page" in t] == [f"Let mcp open a sign-in page on 127.0.0.1:{site.server_address[1]}"]
    finally:
        life.stop()
        life.dispatcher.close()
        site.shutdown()
