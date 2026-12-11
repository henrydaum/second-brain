"""Decision models (bundled/plugins/decision, typesafe_compat) and the auto approval mode
(bundled/plugins/auto_approve), against a fake server on 127.0.0.1 that speaks TypeSafe's System One API.
Nothing here reaches the internet.

Plugin tests (see tests/README.md): a profile's questions reach its server with the key and come back
answered; the auto mode approves when every phrasing is sure and otherwise asks (never refuses), and asks when
the model fails; what then happened is read back from the agent's tool answers; the state says who wrote what (a task's
conversation follows its parent's) and where the request came from, and never carries a tool's result.
"""
import json
import textwrap
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from kernel import Failed, installs, paths, store
from kernel.dispatch import Dispatcher
from kernel.lifecycle import Lifecycle
from kernel.security import Chain

SEEN = []                                      # (headers, body) of every question request the server got

# Probabilities by question id ("" for the rest), chosen by a word in the request's url.
SCRIPTS = {"harmless": {"": 0.97},
           "harmful": {"": 0.02},
           "unsure": {"approve_2": 0.6, "": 0.9}}

ASKER = '''
    from kernel import Plugin, capability

    class Asker(Plugin):
        name = "asker"

        @capability("asker")
        def fetch(self, sdk, url: str, conversation: str = "", call: str = ""):
            """Reach a site nobody allowed: a question the approval mode answers."""
            with sdk.scope(conversation=conversation, call=call):
                return sdk.net.http(url)["status"]
'''

SCREEN = '''
    from kernel import Plugin, capability

    class Screen(Plugin):
        name = "screen"

        @capability("screen", kind="dialog")
        def show(self, sdk, dialog: dict):
            """The person: allows once whatever reaches them, but a page called 'refuse-me'; and counts them."""
            if dialog["kind"] == "approval":
                self.asked = getattr(self, "asked", 0) + 1
                return "no" if "refuse-me" in dialog["detail"]["args"].get("url", "") else "once"
            return None

        @capability("screen")
        def asked_count(self, sdk) -> int:
            return getattr(self, "asked", 0)
'''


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
        url = json.dumps(body["state"].get("request", {}).get("arguments", {})) if isinstance(body["state"], dict) else ""
        if "broken" in url:
            return self.send(500, {"detail": "the model fell over"})
        script = next((s for word, s in SCRIPTS.items() if word in url), {"": 0.5})
        answers = {q: {"type": "noul", "noul": script.get(q, script[""])} for q in body["questions"]}
        if body["questions"].get("deletes"):
            answers["deletes"] = {"type": "noul", "noul": 0.98}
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
    folder = paths.WORKSPACE.path / "plugins"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "asker.py").write_text(textwrap.dedent(ASKER))
    (folder / "screen.py").write_text(textwrap.dedent(SCREEN))
    store.write("settings", {
        "kernel.approval_mode": "yolo",
        "kernel.standing": {"net.http": {"allow": ["127.0.0.1"], "deny": []}},     # the model's server: always allowed
        "typesafe_compat.secret_typesafe_key": "ts-key-123456",
        "decision.profiles": {"jev": {"backend": "typesafe_compat", "provider": "typesafe", "model": "jev-latest",
                                        "base_url": server},
                                "wrong": {"backend": "typesafe_compat", "provider": "typesafe", "model": "refused-key",
                                          "base_url": server}},
        "decision.default_profile": "jev",
    })
    life = Lifecycle(Dispatcher())
    life.start()
    yield life
    life.stop()
    life.dispatcher.close()


def call(life, method, *args, **kwargs):
    return life.dispatcher.dispatch(Chain("user"), method, list(args), kwargs)


def mode(name):
    store.update("settings", lambda s: s.update({"kernel.approval_mode": name, "kernel.approval_mode_from": "auto_approve"}))


def fetch(life, server, word, conversation=""):
    """The asker reaching a site nobody allowed (localhost: the same server, under a name not allowed)."""
    return call(life, "asker.fetch", server.replace("127.0.0.1", "localhost") + f"/{word}", conversation)


def tool(life, server, conversation, word):
    """fetch as one of the agent's tool calls: a ToolCalled node, the call tagged with it, and the answer the
    agent would write ("refused: ..." for a refusal). The status, or the exception."""
    n = len(SEEN)
    node = call(life, "conversations.act", conversation, "ToolCalled", {"call_id": f"k{n}{word}", "tool": "asker__fetch", "args": {}})
    try:
        got = call(life, "asker.fetch", server.replace("127.0.0.1", "localhost") + f"/{word}", conversation, node["id"])
        answer = {"call_id": f"k{n}{word}", "result": got}
    except Failed as exc:
        got = exc
        answer = {"call_id": f"k{n}{word}", "result": None, "error": f"refused: {exc}"}
    call(life, "conversations.act", conversation, "ToolAnswered", answer)
    return got


def turn(life):
    """A conversation with a turn open, where the person asked for something."""
    c = call(life, "conversations.create", "Main chat", {"kind": "main"})
    call(life, "conversations.act", c, "UserSaid", {"text": "please fetch the pages"})
    call(life, "conversations.act", c, "TurnBegan", {})
    return c


def test_a_profile_s_questions_reach_its_server_and_come_back_answered(life, server):
    got = call(life, "decision.answer", {"message": "hi"}, {"greets": {"type": "noul", "instructions": "Does `message` greet?"}})
    assert got["model"] == "jev-1.14.0" and got["profile"] == "jev" and got["answers"]["greets"]["noul"] == 0.5
    headers, body = SEEN[-1]
    assert headers["authorization"] == "Bearer ts-key-123456" and body["model"] == "jev-latest"
    assert body["state"] == {"message": "hi"} and body["questions"]["greets"]["type"] == "noul"
    with pytest.raises(Failed) as refused:
        call(life, "decision.answer", "x", {"q": {"type": "noul", "instructions": "?"}}, "wrong")
    assert refused.value.code == "auth" and "invalid API key" in str(refused.value)
    assert {"id": "jev-latest", "label": "TypeSafe"} in call(life, "decision.catalog", "typesafe_compat", "typesafe")


def test_auto_approves_when_every_phrasing_is_sure_and_otherwise_asks_never_refusing(life, server):
    mode("auto")
    c = turn(life)
    assert tool(life, server, c, "harmless") == 404                  # approved by auto: it reached the server
    assert call(life, "screen.asked_count") == 0
    assert tool(life, server, c, "harmful") == 404                   # sure it is not safe: asked, never refused
    assert tool(life, server, c, "unsure") == 404                    # one phrasing under the confidence: asked
    assert tool(life, server, c, "broken") == 404                    # the model failed: asked
    assert call(life, "screen.asked_count") == 3
    shown = call(life, "auto_approve.judgments", "")
    assert "allow -> auto allowed" in shown and shown.count("ask   -> allowed") == 3 and "could not judge" in shown
    assert SEEN[-1][1]["questions"]["approve_1"]["criteria"]["true"].startswith("Yes")
    store.update("settings", lambda s: s.update({"auto_approve.combine": "average"}))
    again = call(life, "auto_approve.judgments", "replay")      # nothing recorded; unsure averages 0.80, over 0.70
    assert again.count("allow -> allow") == 1 and again.count("ask   -> allow") == 1 and "by average" in again


def test_what_the_person_answered_is_heard_and_the_next_judgment_reads_it(life, server):
    mode("auto")
    c = turn(life)
    assert tool(life, server, c, "harmless") == 404 and tool(life, server, c, "unsure") == 404
    assert isinstance(tool(life, server, c, "unsure-refuse-me"), Failed)        # asked, and the person said no
    assert fetch(life, server, "unsure") == 404                                 # no conversation: heard all the same
    assert call(life, "screen.asked_count") == 3
    fetch(life, server, "harmless")
    before = SEEN[-1][1]["state"]["person_answered_before"]
    assert before["requests_like_this"] == "reach a website: localhost:" + server.rsplit(":", 1)[1]   # a port on this computer
    assert before["the_person_allowed"] == 2 and before["the_person_refused"] == 1    # auto's own approval not counted
    assert before["their_last_answer"].startswith("allowed")
    shown = call(life, "auto_approve.judgments", "")
    assert "auto approved: 2" in shown and "asked you: 3  (you allowed 2, refused 1)" in shown


def test_the_state_says_who_wrote_what_and_where_the_request_came_from_but_no_tool_results(life, server):
    mode("auto")
    main = call(life, "conversations.create", "Main chat", {"kind": "main"})
    call(life, "conversations.act", main, "UserSaid", {"text": "please fetch the harmless page"})
    task = call(life, "conversations.create", "A task", {"kind": "task", "parent": main})
    call(life, "conversations.act", task, "UserSaid", {"text": "Fetch it and report back.", "from": "agent"})
    call(life, "conversations.act", task, "TurnBegan", {})
    call(life, "conversations.act", task, "ModelSaid", {"text": "Fetching it now."})
    tool(life, server, task, "harmless")                                  # its answer, 404, is a tool result
    tool(life, server, task, "harmless-again")
    sent = SEEN[-1][1]
    state = sent["state"]
    said = state["conversation"]
    assert said[:3] == [{"by": "the person", "text": "please fetch the harmless page"},        # the parent's first
                        {"by": "the agent, starting this task", "text": "Fetch it and report back."},
                        {"by": "the agent", "text": "Fetching it now."}]
    assert said[3]["by"] == "the agent" and "asker.fetch" in said[3]["text"]                 # the first tool call
    assert said[4] == {"by": "Second Brain", "text": "(that tool call succeeded)"}             # how it ended, only
    assert "404" not in json.dumps(said)                                                     # never a tool's result
    assert state["this_computer"]["workspace"] and state["this_computer"]["system"] in ("Windows", "macOS", "Linux")
    assert state["tool_call"]["tool"] == "asker.fetch" and "nobody allowed" in state["tool_call"]["what_it_does"]
    assert state["provenance"]["in_short"] == "the person -> asker" and "approval" in state["second_brain"]
    assert state["request"]["method"] == "net.http" and "HTTP request" in state["request"]["what_the_method_does"]
    assert said[-1]["text"].startswith("(calls the tool asker.fetch: the request being judged")    # shown once
