"""The bundled console plugin (bundled/plugins/console): the terminal, driven by a pretend person at a pipe.

Plugin tests (see tests/README.md): the console's two jobs end to end. Questions and approvals reach the person
through it and are answered by typing, checked by the kernel (tenets 4 and 11); one answered on another screen lets
go of the terminal, so the next line is a command again (KI-53). A command that asks something is answered here
too. A plugin that waited at startup for the person's yes is loaded from the console, which is how the web front
end comes up on a fresh install. Waits are generous (20 s) and poll for the screen, never fixed sleeps.
"""
import io
import os
import socket
import threading
import time
import urllib.request

import pytest

from conftest import only
from kernel import Failed, installs, kinds, paths, store
from kernel.dispatch import Dispatcher
from kernel.lifecycle import Lifecycle
from kernel.security import Chain
from kernel.syscalls import terminal


class Person:
    """The keyboard (a pipe into the terminal) and the screen (what the terminal wrote)."""

    def __init__(self, life):
        self.term = terminal.of(life.dispatcher)
        r, self.w = os.pipe()
        self.term.stdin, self.term.stdout = os.fdopen(r, encoding="utf-8"), io.StringIO()
        self.shown = []                                         # whether what is typed shows, each time that was set
        self.term._show = self.shown.append
        self.term.holder = "console"
        box, member = kinds.members(life.dispatcher, "repl")[0]
        self.done = threading.Event()

        def run():
            try:
                box.call(member.full_name, [], chain=Chain("user"))
            finally:
                self.done.set()
        threading.Thread(target=run, daemon=True).start()
        self.sees("/help lists the commands")

    def type(self, text):
        os.write(self.w, (text + "\n").encode())

    @property
    def screen(self):
        return self.term.stdout.getvalue()

    def sees(self, text, seconds=20.0, after=0):
        """Wait until 'text' is on the screen (past the first 'after' characters); where it ends."""
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            at = self.screen.find(text, after)
            if at >= 0:
                return at + len(text)
            time.sleep(0.02)
        raise AssertionError(f"never saw {text!r}; the screen:\n{self.screen}")


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start(tmp_path, settings):
    paths.relocate(tmp_path / "data")                          # the real bundled plugins load
    paths.ensure_layout()
    store.write("settings", settings)
    d = Dispatcher()
    life = Lifecycle(d)
    only("console", "http")
    life.start()
    return life


@pytest.fixture
def life(tmp_path, logfile, monkeypatch):
    monkeypatch.setattr(installs, "PIP", lambda args: (0, ""))
    made = start(tmp_path, {"http.port": 0})                    # http loads, and listens nowhere
    yield made
    made.stop()
    made.dispatcher.close()


def ask(life, *args, **kwargs):
    """Put a question to the person from a thread; .result holds the answer once there is one."""
    out = threading.Thread(daemon=True)
    out.result = []
    out.run = lambda: out.result.append(life.dispatcher.dispatch(Chain("user"), "dialog.ask", list(args), kwargs))
    out.start()
    return out


def test_a_question_is_answered_by_typing_and_checked_by_the_kernel(life):
    person = Person(life)
    asked = ask(life, "How many?", schema={"type": "integer", "maximum": 10})
    at = person.sees("(a whole number; empty line: no answer) > ")
    person.type("lots")
    at = person.sees("type a whole number", after=at)
    person.type("42")
    person.sees("at most 10", after=at)
    person.type("7")
    asked.join(20)
    assert asked.result == [7]
    approved = threading.Thread(daemon=True)
    approved.result = []
    approved.run = lambda: approved.result.append(
        life.dispatcher.dispatch(Chain("user"), "dialog.approve", ["Let the test go ahead"], {}))
    approved.start()
    person.sees("Let the test go ahead")
    person.type("")                                             # an empty line: declined
    approved.join(20)
    assert approved.result == [False]


def test_a_question_of_another_computers_work_is_left_to_that_computer(life):
    person = Person(life)
    asked = {"kind": "approval", "id": "d0", "title": "Run it?", "body": "", "schema": {"type": "string"},
             "detail": {"chain": {"root": "the computer Mac Mini"}, "context": {"from_node": "Mac Mini"}}}
    with pytest.raises(Failed, match="where the work started"):
        life.dispatcher.boxes["console"].call("console.ask", [asked], chain=Chain("kernel"))
    ask(life, "Your name?")
    person.sees("Your name?")
    person.type("Ann")


def test_a_question_answered_elsewhere_leaves_no_prompt_waiting(life):
    """KI-53: the terminal's next line is a command again, not swallowed by a question nobody needs."""
    person = Person(life)
    go = threading.Event()
    life.dispatcher.dialogs.add(lambda dialog: (go.wait(20), "Ann")[1])     # another screen, which answers first
    asked = ask(life, "Your name?")
    at = person.sees("Your name?")
    go.set()
    asked.join(20)
    assert asked.result == ["Ann"]
    at = person.sees("(answered elsewhere)", after=at)
    person.type("mode")                                         # the slash may be left out
    person.sees("approval mode: ask", after=at)


def test_a_command_that_asks_is_answered_here(life):
    person = Person(life)
    person.type("/config http.allowed_origins")
    at = person.sees("http.allowed_origins")
    at = person.sees("Answering also allows this", after=at)   # another plugin's setting: the answer is the approval
    person.type("https://app.example")
    at = person.sees("allowed_origins = https://app.example", after=at)
    assert store.read("settings")["http.allowed_origins"] == "https://app.example"
    person.type("/config http.secret_token")                    # a secret is asked for, and never shown
    at = person.sees("what you type does not show", after=at)
    while person.shown[-1]:                                     # the terminal hides what is typed next
        time.sleep(0.02)
    person.type("s3cret-token-value")
    at = person.sees("http.secret_token is stored", after=at)
    assert "s3cret-token-value" not in person.screen
    at = person.sees("> ", after=at)
    asked = ask(life, "Your key?", schema={"type": "string", "writeOnly": True})     # asked while a line is being read
    at = person.sees("press Enter", after=at)
    person.type("not taken: this line would show")
    at = person.sees("what you type does not show", after=at)
    while person.shown[-1]:
        time.sleep(0.02)
    person.type("another-secret")
    asked.join(20)
    assert asked.result == ["another-secret"]
    person.type("/nowhere")
    person.sees("/nowhere is not a command")
    person.type("/quit")
    assert person.done.wait(20)


def test_a_plugin_waiting_for_a_yes_at_startup_is_loaded_from_the_console(tmp_path, logfile, monkeypatch):
    """A fresh install: http waits to listen on its port, the console asks, and 'always' brings the web up."""
    monkeypatch.setattr(installs, "PIP", lambda args: (0, ""))
    port = free_port()
    life = start(tmp_path, {"http.port": port})
    try:
        http = {p["name"]: p for p in life.list()}["http"]
        assert http["state"] == "pending" and http["error"].endswith("nobody was there to give it"), http
        person = Person(life)
        at = person.sees("Listen for connections on this computer")
        person.type("always")
        person.sees("(loaded the plugin 'http')", after=at)
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=20) as reply:
            assert reply.status == 200
        assert store.read("settings")["kernel.standing"]["net.listen"]["allow"] == [f"http:{port}"]
    finally:
        life.stop()
        life.dispatcher.close()
