"""The browser plugin (bundled/plugins/browser): its guard, alone and in a real headless browser.

Plugin tests (see tests/README.md): what is judged never carries a secret; reads and noise go free,
and the decision model's answers become a question only when they should; in a real browser (skipped
when none is installed), a write after an action waits for its judgment, one the person refuses
never reaches the site, and typing a password asks with no "always" on offer. No decision model
profile is set up here, so every held write goes to the person: the plugin's fallback.
"""
import importlib.util
import os
import shutil
import sys
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import MappingProxyType

import pytest

from kernel import installs, paths, store
from kernel.dispatch import Dispatcher
from kernel.lifecycle import Lifecycle
from kernel.security import Chain

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("browser_guard", ROOT / "bundled" / "plugins" / "browser" / "guard.py")
guard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guard)


# --- the guard alone ------------------------------------------------------------------------

def test_what_is_judged_never_carries_a_secret():
    form = {"url": "https://shop.example/pay?session=s3cr3t&step=2", "method": "POST",
            "headers": {"Content-Type": "application/x-www-form-urlencoded"},
            "postData": "user=sam&password=hunter2&card=4242+4242+4242+4242&note=4111111111111111&pin=1234&typed=xyz-typed"}
    s = guard.summary(form, "Document", secrets=["xyz-typed"])
    assert s["fields"]["user"] == "sam" and s["fields"]["step"] == "2"
    for name in ("session", "password", "card", "note", "pin", "typed"):     # by name, as a card number, as typed
        assert s["fields"][name] == guard.HIDDEN, name
    as_json = {"url": "https://x.example/api", "method": "POST", "headers": {"content-type": "application/json"},
               "postData": '{"login": {"email": "a@b.c", "apiKey": "k-123"}, "token": "t"}'}
    fields = guard.summary(as_json, "Fetch")["fields"]
    assert fields["login.email"] == "a@b.c" and fields["login.apiKey"] == guard.HIDDEN and fields["token"] == guard.HIDDEN
    escaped = {"url": "https://x.example/save?q=pa%22ss-word", "method": "POST", "headers": {"content-type": "application/json"},
               "postData": '{"a": {"b": {"c": "pa\\"ss-word"}}}'}                   # URL-encoded, and escaped in JSON
    assert set(guard.summary(escaped, "Fetch", secrets=['pa"ss-word'])["fields"].values()) == {guard.HIDDEN}


def test_noise_goes_free_and_the_model_decides_what_is_asked():
    assert guard.noise({"url": "https://a.example/collect"}, "Ping")
    query = {"url": "https://a.example/graphql", "postData": '{"query": "query Feed { posts { id } }"}'}
    mutation = {"url": "https://a.example/graphql", "postData": '{"query": "mutation { delete(id: 1) }"}'}
    assert guard.noise(query, "Fetch") and not guard.noise(mutation, "Fetch")
    assert not guard.noise({"url": "https://a.example/comments", "postData": "body=hi"}, "Document")
    for url in ("http://127.0.0.1:8765/api/dialog/answer", "http://localhost:8765/x", "https://mini.ts.net/api",
                "http://sb.localhost:8765/x", "http://[::ffff:7f00:1]:8765/x"):
        assert guard.own(url, 8765, "https://mini.ts.net"), url                # Second Brain's own front end
    for url in ("http://127.0.0.1:8766/api", "https://example.com:8765/"):
        assert not guard.own(url, 8765, "https://mini.ts.net"), url
    calm = {"lasting": 0.05, "others": 0.02, "money": 0.01, "account": 0.01, "matches": 0.9}
    assert guard.change(calm) == ""
    assert guard.change({**calm, "money": 0.9, "lasting": 0.9}) == guard.CHANGES["money"]    # the specific risk wins
    assert guard.change({**calm, "lasting": 0.3}) == ""                                      # unsure, but it fits
    assert guard.change({**calm, "lasting": 0.3, "matches": 0.2}) == guard.CHANGES["lasting"]


# --- in a real browser ----------------------------------------------------------------------

CANDIDATES = [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
              r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
              r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
              r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
              "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
              "/usr/bin/google-chrome", "/usr/bin/chromium", "/usr/bin/chromium-browser"]
BROWSER = next((p for p in CANDIDATES if os.path.exists(p)), None)

WRITES = []
PAGE = b"""<!doctype html><title>Notes</title>
<script>navigator.sendBeacon('/beacon', 'seen')</script>
<form action="/notes" method="post"><input name="text" value="hello"><button>Save note</button></form>
<button onclick="fetch('/api/star', {method: 'POST', body: 'id=1'})">Star</button>
<form action="/login" method="post"><input name="password" type="password"><button>Sign in</button></form>"""


class Site(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.send_header("Content-Length", str(len(PAGE)))
        self.end_headers()
        self.wfile.write(PAGE)

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        WRITES.append(urllib.parse.urlsplit(self.path).path)
        self.send_response(200)
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"ok")


@pytest.mark.skipif(BROWSER is None, reason="no Chrome, Edge or Chromium installed")
def test_a_write_waits_for_its_judgment_and_a_refused_one_never_reaches_the_site(tmp_path, logfile, monkeypatch):
    site = ThreadingHTTPServer(("127.0.0.1", 0), Site)
    threading.Thread(target=site.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{site.server_address[1]}/"
    asked, reply = [], {"guard": "no"}

    def person(dialog):
        if dialog.kind != "approval":
            return None
        asked.append(dialog.question)
        return reply["guard"] if dialog.title.startswith("On ") else "once"   # starting the browser, reaching it

    paths.relocate(tmp_path / "data")                         # the real bundled plugins load
    paths.ensure_layout()
    monkeypatch.setattr(installs, "PIP", lambda args: (0, ""))
    store.write("settings", {"browser.browser_path": BROWSER})
    life = Lifecycle(Dispatcher(answerer=person))
    life.start()
    chain = Chain("user", links=("agent",), tags=MappingProxyType({"conversation": "c1"}))

    def tool(name, *args):
        return life.dispatcher.dispatch(chain, f"browser.{name}", list(args), {})

    def ref(page, words):                                     # "[e3] button "Save note"" -> "e3"
        return next(line[1:line.index("]")] for line in page.splitlines() if line.startswith("[") and words in line)

    try:
        WRITES.clear()
        page = tool("browse", base, "keep my notes")
        assert "Save note" in page and WRITES == ["/beacon"]           # a beacon is noise; going to a page is free
        guard_questions = lambda: [q for q in asked if q.title.startswith("On ")]
        assert guard_questions() == []

        out = tool("browser_act", "click", ref(page, "Save note"), "", "save the note")   # no model: the person decides
        assert "STOPPED" in out and "/notes" not in WRITES                       # refused: it never left the browser
        assert len(guard_questions()) == 1 and guard_questions()[0].grant      # an "always" is on offer for it

        reply["guard"] = "once"
        out = tool("browser_act", "click", ref(page, "Star"), "", "star the note")
        assert "/api/star" in WRITES and "STOPPED" not in out

        before = len(guard_questions())
        tool("browser_act", "type", ref(page, "password or card field"), "not-a-real-password", "sign in")
        typed = guard_questions()[before]
        assert typed.grant is None                                             # a password: asked every time
    finally:
        life.stop()
        life.dispatcher.close()
        site.shutdown()
