"""The web plugin (bundled/plugins/web): fetch_url and web_search, called the way the agent calls
tools (sdk.kinds.call("tool", ...)), against a fake server on 127.0.0.1. Nothing here reaches the
internet: the search providers' addresses point at the fake server through the plugin's settings.

Plugin tests (see tests/README.md): a page of each kind comes back readable; a long page is cut
and read on; each provider's reply shape becomes the same numbered list; the Brave key goes in its
header.
"""
import json
import textwrap
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from conftest import only
from kernel import installs, paths, store
from kernel.dispatch import Dispatcher
from kernel.lifecycle import Lifecycle
from kernel.security import Chain
from kernel import Failed

SEEN = []                                      # (method, path, headers, body) of every request

STANDIN = '''
    from kernel import Plugin, capability

    class StandIn(Plugin):
        name = "standin"
        requires = ["agent"]

        @capability("standin")
        def tools(self, sdk):
            return sdk.kinds.list("tool")

        @capability("standin")
        def call(self, sdk, name, args):
            return sdk.kinds.call("tool", name, args)
'''

PAGE = """<!doctype html><html><head><title>The  Garden
Guide</title><style>body { color: red }</style><script>alert("hi")</script></head>
<body><nav><a href="/">Home</a> <a href="/about">About</a></nav>
<h1>Growing tomatoes</h1>
<p>Tomatoes like <b>sun</b> and   warm
soil. Read the <a href="/watering">watering guide</a> or <a href="#top">go up</a>.</p>
<h2>You need</h2>
<ul><li>seeds</li><li>a pot</li></ul>
<footer>Copyright 2026 Garden Inc.</footer></body></html>"""

DDG_PAGE = """<html><body>
<div class="result results_links result--ad"><div class="links_main result__body">
  <h2 class="result__title"><a class="result__a" href="https://duckduckgo.com/y.js?ad_domain=x">Buy tomatoes</a></h2>
  <a class="result__snippet" href="#">An ad.</a></div></div>
<div class="result results_links results_links_deep web-result"><div class="links_main result__body">
  <h2 class="result__title"><a rel="nofollow" class="result__a"
     href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fgarden.example%2Ftomatoes&amp;rut=abc">Growing <b>Tomatoes</b></a></h2>
  <a class="result__snippet" href="//duckduckgo.com/l/?uddg=x">How to grow <b>tomatoes</b> &amp; peppers.</a></div></div>
<div class="result results_links results_links_deep web-result"><div class="links_main result__body">
  <h2 class="result__title"><a class="result__a" href="https://veg.example/">Veg</a></h2>
  <a class="result__snippet">All about vegetables.</a></div></div>
<div class="result results_links results_links_deep web-result"><div class="links_main result__body">
  <h2 class="result__title"><a class="result__a" href="https://third.example/">Third</a></h2></div></div>
</body></html>"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, status, body, ctype, headers=None):
        body = body.encode() if isinstance(body, str) else body
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0)).decode()
        SEEN.append(("POST", self.path, dict(self.headers), body))
        if self.path == "/html/":
            return self.reply(200, DDG_PAGE, "text/html; charset=utf-8")
        self.reply(404, "no", "text/plain")

    def do_GET(self):
        SEEN.append(("GET", self.path, dict(self.headers), ""))
        url = urllib.parse.urlsplit(self.path)
        query = urllib.parse.parse_qs(url.query)
        if url.path == "/page":
            return self.reply(200, PAGE, "text/html; charset=utf-8")
        if url.path == "/moved":
            return self.reply(302, "", "text/plain", {"Location": "/page"})
        if url.path == "/data":
            return self.reply(200, '{"name":"tomato","colors":["red","yellow"]}', "application/json")
        if url.path == "/notes.txt":
            return self.reply(200, "line one\n  line two\n", "text/plain")
        if url.path in ("/report.pdf", "/report"):
            return self.reply(200, b"%PDF-1.7" + bytes(range(256)) * 40, "application/pdf")
        if url.path == "/login.png":
            return self.reply(200, "<html><body><h1>Sign in first</h1></body></html>", "text/html")
        if url.path == "/gone":
            return self.reply(404, "<html><title>Not here</title><p>No such page.</p></html>", "text/html")
        if url.path == "/long":
            rows = "".join(f"<p>Paragraph {n} " + "words " * 30 + "</p>" for n in range(400))
            return self.reply(200, f"<html><title>Long</title><body>{rows}</body></html>", "text/html")
        if url.path == "/res/v1/web/search":
            if self.headers.get("X-Subscription-Token") != "brave-key-123":
                return self.reply(401, '{"error": "bad key"}', "application/json")
            rows = [{"title": f"Brave <strong>{query['q'][0]}</strong> {n}", "url": f"https://b.example/{n}",
                     "description": f"Result {n}"} for n in range(int(query["count"][0]))]
            return self.reply(200, json.dumps({"type": "search", "web": {"results": rows}}), "application/json")
        if url.path == "/searx/search":
            if query.get("format") != ["json"]:
                return self.reply(403, "Forbidden", "text/plain")
            rows = [{"title": "Searx one", "url": "https://s.example/1", "content": "First.", "engine": "x"},
                    {"title": "Searx dup", "url": "https://s.example/1", "content": "Again.", "engine": "y"},
                    {"title": "Searx two", "url": "https://s.example/2", "content": "", "engine": "x"}]
            return self.reply(200, json.dumps({"query": query["q"][0], "results": rows}), "application/json")
        self.reply(404, "no such page", "text/plain")


@pytest.fixture(scope="module")
def server():
    s = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{s.server_address[1]}"
    s.shutdown()


def start(tmp_path, monkeypatch, settings):
    paths.relocate(tmp_path / "data")                         # no bundled=: the real bundled plugins load
    paths.ensure_layout()
    monkeypatch.setattr(installs, "PIP", lambda args: (0, ""))
    store.write("settings", {"kernel.approval_mode": "yolo", **settings})
    folder = paths.WORKSPACE.path / "plugins"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "standin.py").write_text(textwrap.dedent(STANDIN))
    life = Lifecycle(Dispatcher())
    only("web", "agent")
    life.start()
    return life


@pytest.fixture
def life(tmp_path, logfile, monkeypatch, server):
    SEEN.clear()
    life = start(tmp_path, monkeypatch, {"web.base_url": server})
    yield life
    life.stop()
    life.dispatcher.close()


def tool(life, name, **args):
    """Call a tool the way the agent does: sdk.kinds.call("tool", name, args) from a plugin."""
    return life.dispatcher.dispatch(Chain("user"), "standin.call", [name, args], {})


def settings(**values):
    store.write("settings", {**store.read("settings"), **{f"web.{k}": v for k, v in values.items()}})


def test_the_web_tools_are_members_of_tool_with_their_docs(life):
    members = {m["name"]: m for m in life.dispatcher.dispatch(Chain("user"), "standin.tools", [], {})}
    for name in ("web.fetch_url", "web.web_search"):
        m = members[name]
        assert m["label"] and m["doc"].splitlines()[0].strip()
        assert all(f"    {p['name']}: " in m["doc"] for p in m["parameters"]), name
        assert "asked" in m["doc"]                             # the model knows the person may be asked
    assert [p["name"] for p in members["web.fetch_url"]["parameters"] if p["required"]] == ["url"]


def test_fetch_url_answers_each_kind_of_page_readably(life, server):
    page = tool(life, "web.fetch_url", url=f"{server}/moved")     # a redirect, followed
    lines = page.splitlines()
    assert lines[0] == "Title: The Garden Guide" and lines[1] == f"URL: {server}/page"
    assert "# Growing tomatoes" in lines and "## You need" in lines and "- seeds" in lines
    assert f"Tomatoes like sun and warm soil. Read the watering guide ({server}/watering) or go up." in lines
    for gone in ("alert", "color: red", "About", "Copyright"):    # script, style, nav, footer
        assert gone not in page
    assert tool(life, "web.fetch_url", url=f"{server}/data") == textwrap.dedent("""\
        {
          "name": "tomato",
          "colors": [
            "red",
            "yellow"
          ]
        }""")
    assert tool(life, "web.fetch_url", url=f"{server}/notes.txt") == "line one\n  line two"
    pdf = tool(life, "web.fetch_url", url=f"{server}/report")                    # no .pdf in the address: named
    assert "application/pdf (10.0 KB)" in pdf and "not text" in pdf
    pdf = tool(life, "web.fetch_url", url=f"{server}/report.pdf")                # .pdf: attached for the model
    assert pdf["text"].startswith(f"{server}/report.pdf is application/pdf (10.0 KB). It is attached")
    assert open(pdf["attachments"][0], "rb").read(8) == b"%PDF-1.7"
    assert "# Sign in first" in tool(life, "web.fetch_url", url=f"{server}/login.png")   # a page after all
    missing = tool(life, "web.fetch_url", url=f"{server}/gone")
    assert "HTTP 404 (not found)" in missing and "No such page." in missing


def test_fetch_url_cuts_a_long_page_and_reads_on(life, server):
    first = tool(life, "web.fetch_url", url=f"{server}/long", max_chars=5000)
    assert len(first) < 5300
    end = int(first.rsplit("start=", 1)[1].rstrip(".]"))
    assert first.endswith(f"call fetch_url again with start={end}.]") and 4000 < end <= 5000
    nxt = tool(life, "web.fetch_url", url=f"{server}/long", max_chars=5000, start=end)
    last_seen = first.split("\n\n[Cut")[0].splitlines()[-1].split()[1]
    assert f"Characters {end} to " in nxt and f"Paragraph {int(last_seen) + 1} " in nxt
    assert f"Paragraph {last_seen} " not in nxt                    # cut at a line end: nothing twice


def test_web_search_reads_each_provider_into_one_list(life, server):
    ddg = tool(life, "web.web_search", query="grow tomatoes", count=2)
    assert ddg == textwrap.dedent("""\
        Results for "grow tomatoes" from DuckDuckGo:

        1. Growing Tomatoes
           https://garden.example/tomatoes
           How to grow tomatoes & peppers.

        2. Veg
           https://veg.example/
           All about vegetables.""")
    post = [s for s in SEEN if s[0] == "POST"][-1]
    assert post[1] == "/html/" and urllib.parse.parse_qs(post[3])["q"] == ["grow tomatoes"]

    settings(provider="brave", secret_brave_key="brave-key-123")
    brave = tool(life, "web.web_search", query="basil", count=3)
    assert brave.splitlines()[2:5] == ["1. Brave basil 0", "   https://b.example/0", "   Result 0"]
    assert "3. Brave basil 2" in brave and "4." not in brave
    settings(secret_brave_key="")
    with pytest.raises(Failed) as err:
        tool(life, "web.web_search", query="basil")
    assert err.value.code == "auth" and "secret_brave_key" in str(err.value)

    settings(provider="searxng", searxng_url=f"{server}/searx")
    searx = tool(life, "web.web_search", query="mint")
    assert searx.splitlines()[2:] == ["1. Searx one", "   https://s.example/1", "   First.", "",
                                      "2. Searx two", "   https://s.example/2"]
    settings(searxng_url="")
    with pytest.raises(Failed) as err:
        tool(life, "web.web_search", query="mint")
    assert "searxng_url" in str(err.value)
