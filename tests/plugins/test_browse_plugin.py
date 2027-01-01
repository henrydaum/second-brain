"""The browse plugin (bundled/plugins/browse), in a real headless browser (skipped when none is installed),
with a decision model played by a fake TypeSafe server, in the auto approval mode.

Plugin test (see tests/README.md): an element is found by what it is in words; a link to another page of the
site is freed by the rules; a click auto finds harmless by browse's facts goes without a question, and one the
model finds spends money asks the person first, and the agent is told so; a password field is refused to
type and enter_secret has the person type it, hidden from what browse returns; and a raw browser action that
skips browse is judged by browser's own auto facts instead.
"""
import json
import re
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

from tests.plugins.test_browser_plugin import BROWSER

WRITES = []
PAGE = b"""<!doctype html><title>Shop</title><h1>Mugs</h1><a href="/more">More mugs</a>
<form action="/order" method="post"><input name="qty" value="1"><button>Place order</button></form>
<form action="/login" method="post"><input name="user" aria-label="User name">
<input type="password" name="pw" aria-label="Password"><button>Sign in</button></form>"""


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
        self.send_response(204)
        self.end_headers()


def words(text):
    return set(re.findall(r"[a-z]+", str(text).lower())) - {"the", "a", "button", "field", "link", "box"}


class Model(BaseHTTPRequestHandler):
    """Jev, as far as this test needs: a choice by the words in common, and "spends money" only for an order."""

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)))
        state, answers = body.get("state") or {}, {}
        for qid, q in body["questions"].items():
            if q["type"] == "noul":
                money = "spend money" in q["instructions"] and 'button "Place order"' in str((state.get("request") or {}).get("does"))
                answers[qid] = {"type": "noul", "noul": 0.95 if money else 0.05}
            else:
                options, wanted = q["criteria"], words(state.get("wanted"))
                best = max(options, key=lambda o: len(wanted & words(options[o])) if o != "none" else 0.5)
                answers[qid] = {"type": "choice", "choice": best, "confidence": 0.9, "probabilities": {best: 0.9}}
        reply = json.dumps({"model": "jev", "answers": answers, "usage": {}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(reply)))
        self.end_headers()
        self.wfile.write(reply)


@pytest.mark.skipif(BROWSER is None, reason="no Chrome, Edge or Chromium installed")
def test_actions_are_judged_before_they_happen_and_a_secret_is_typed_by_the_person(tmp_path, logfile, monkeypatch):
    servers = [ThreadingHTTPServer(("127.0.0.1", 0), handler) for handler in (Site, Model)]
    for server in servers:
        threading.Thread(target=server.serve_forever, daemon=True).start()
    site = f"127.0.0.1:{servers[0].server_address[1]}"
    asked = []

    def person(dialog):
        asked.append(dialog.title)
        return "once" if dialog.kind == "approval" else "hunter2-secret"

    paths.relocate(tmp_path / "data")
    paths.ensure_layout()
    monkeypatch.setattr(installs, "PIP", lambda args: (0, ""))
    store.write("settings", {"browser.browser_path": BROWSER, "typesafe_compat.secret_typesafe_key": "ts-key-123456",
                             "kernel.approval_mode": "auto", "kernel.approval_mode_from": "auto_approve",
                             "kernel.standing": {"net.http": {"allow": ["127.0.0.1"], "deny": []}},  # the model's server
                             "models.profiles": {"decision": {"jev": {"backend": "typesafe_compat", "provider": "typesafe",
                                                           "model": "jev-latest",
                                                           "base_url": f"http://127.0.0.1:{servers[1].server_address[1]}"}}}})
    life = Lifecycle(Dispatcher(answerer=person))
    only("browse", "typesafe_compat", "auto_approve", "mcp", "tools", "conversations", "agent")
    life.start()
    chain = Chain("user", ("agent",), tags=MappingProxyType({"conversation": "c1", "call": "n1"}))   # as in a tool call of the agent's

    def call(name, *args, **kwargs):
        return life.dispatcher.dispatch(chain, name, list(args), kwargs)

    def told(seconds=5.0):
        """The note the agent gets after the tool call, which browse hears of a moment after a yes (@observe)."""
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if notes := [r["note"] for r in call("conversations.fire", "after_tool", {"conversation": "c1", "node": "n1"}) if r]:
                return notes
            time.sleep(0.05)
        return []

    order = f'On {site}, let the browser click the button "Place order"'
    try:
        WRITES.clear()
        tab = call("browse.page", "shop")
        call("browse.navigate", tab, f"http://{site}/")
        call("browse.click", tab, "the More mugs link")                   # found by its words; the rules free it
        call("browse.wait_for", tab, url="/more")
        call("browse.back", tab)
        call("browse.click_at", tab, 20, 20)                             # the heading, by a point: the model finds it harmless
        assert not [q for q in asked if q.startswith(f"On {site}")]

        call("browse.click", tab, "the Place order button")              # the model finds it spends money: asked
        assert [q for q in asked if q.startswith(f"On {site}")] == [order]
        assert told() == [f'[browse] "{order}" needed approval, and it was given.']     # nothing about what auto let through
        end = time.monotonic() + 10
        while "/order" not in WRITES and time.monotonic() < end:
            time.sleep(0.05)
        assert WRITES == ["/order"]

        with pytest.raises(Exception, match="enter_secret"):
            call("browse.type", tab, "the password field", "hunter2-secret")
        assert call("browse.enter_secret", tab, "the password field") is True
        assert f"Your password for {site}" in asked
        assert told() == [f"[browse] The person typed their password for {site} into the page when asked. You never see it."]
        typed = call("browse.evaluate", tab, "() => document.querySelector('[name=pw]').value")
        assert typed == "(secret)"                                       # in the page, never in what comes back
        assert any(it.get("value") == "(secret)" for it in call("browser.snapshot", tab)["items"])  # nor a layer down

        shown = call("browse.browser", "snapshot", tab="shop")                # the agent's tool: the page as text
        assert shown.startswith("Shop\n") and 'link "More mugs"' in shown
        assert "more" in call("browse.browser", "click", tab="shop", target="the More mugs link").splitlines()[1]
        call("browse.browser", "navigate_back", tab="shop")
        ref = next(it["ref"] for it in call("browse.snapshot", tab)["items"] if it["name"] == "More mugs")
        assert not any("unjudged" in q for q in asked)                  # browse's own calls a layer down are free
        call("scripts.run_code", "def main(sdk, ref):\n    sdk.browser.click(sdk.browser.page('shop'), ref)\n", ref=ref)
        assert not any("unjudged" in q for q in asked)                  # browser's auto facts found the raw click harmless
    finally:
        life.stop()
        life.dispatcher.close()
        for server in servers:
            server.shutdown()
