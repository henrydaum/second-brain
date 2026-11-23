"""The bundled console plugin (bundled/plugins/console): the REPL on the floor's terminal, driven by a
pretend person at a pipe, over the real conversations, agent, llm, mock and tools plugins."""
import io
import os
import re
import threading
import time

import pytest

from floor import installs, kinds, paths, store
from floor.dispatch import Dispatcher
from floor.lifecycle import Lifecycle
from floor.policy import Chain
from floor.syscalls import terminal

ANSI = re.compile(r"\x1b\[[0-9;]*m")


class Person:
    """The keyboard (a pipe into the terminal) and the screen (what the terminal wrote)."""

    def __init__(self, life):
        self.term = terminal.of(life.dispatcher)
        r, self.w = os.pipe()
        self.term.stdin, self.term.stdout = os.fdopen(r, encoding="utf-8"), io.StringIO()
        self.term.holder = "console"
        box, member = kinds.members(life.dispatcher, "repl")[0]
        self.done = threading.Event()
        self.error = []

        def run():
            try:
                box.call(member.full_name, [], chain=Chain("user"))
            except Exception as exc:  # noqa: BLE001
                self.error.append(exc)
            self.done.set()
        threading.Thread(target=run, daemon=True).start()

    def type(self, text):
        os.write(self.w, (text + "\n").encode())

    def end(self):
        os.close(self.w)

    @property
    def screen(self):
        return ANSI.sub("", self.term.stdout.getvalue())

    def sees(self, text, seconds=5.0):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if text in self.screen:
                return True
            time.sleep(0.02)
        raise AssertionError(f"never saw {text!r}; the screen:\n{self.screen}")


@pytest.fixture
def life(tmp_path, logfile, monkeypatch):
    paths.relocate(tmp_path / "data")                          # the real bundled plugins load
    paths.ensure_layout()
    monkeypatch.setattr(installs, "PIP", lambda args: (0, ""))
    store.write("settings", {"floor.approval_mode": "yolo", "agent.max_steps": 3, "console.color": False})
    d = Dispatcher()
    made = Lifecycle(d)
    made.start()
    yield made
    made.stop()
    d.close()


def call(life, method, *args, **kwargs):
    return life.dispatcher.dispatch(Chain("user"), method, list(args), kwargs)


def current(life):
    return store.read("settings").get("console.current")


def waits_for(check, seconds=5.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if check():
            return True
        time.sleep(0.02)
    return False


def test_the_console_loads_and_defines_command(life):
    states = {p["name"]: p for p in life.list()}
    assert states["console"]["state"] == "active", states["console"]
    kind = {k["name"]: k for k in call(life, "kinds.defined")}["command"]
    assert kind["definer"] == "console" and kind["meta"] == {"usage": "", "show_to_model": True}
    names = {m["method"] for m in call(life, "kinds.list", "command")}
    assert names == {"new", "list", "switch", "fork", "undo", "title", "stop", "mode", "plugins", "help", "quit"}


def test_a_line_becomes_a_turn(life):
    person = Person(life)
    person.sees("/help lists the commands")
    person.type("say hello")
    person.sees("hello\n")
    c = current(life)
    assert waits_for(lambda: [n["kind"] for n in call(life, "conversations.read", c)][-1] == "TurnEnded")
    nodes = call(life, "conversations.read", c)
    assert [n["kind"] for n in nodes] == ["UserSaid", "TurnBegan", "ModelSaid", "TurnEnded"]
    assert nodes[0]["body"]["text"] == "say hello" and nodes[2]["body"]["text"] == "hello"
    person.type("/quit")
    assert person.done.wait(5) and not person.error


def test_tool_calls_show_as_one_line_each(life):
    (paths.WORKSPACE.path / "hello.txt").write_text("hi\n")
    person = Person(life)
    person.sees("/help")
    person.type('use tools__list_files args {"path": "."}')
    person.sees("* tools.list_files(path='.')")
    person.sees("  -> ")
    person.type("/quit")
    assert person.done.wait(5)


def test_new_list_switch_and_the_setting(life):
    person = Person(life)
    person.sees("/help")
    first = current(life)
    person.type("/new Shopping")
    person.sees("started Shopping")
    second = current(life)
    assert second != first
    person.sees("Shopping > ")
    person.type("/list")
    person.sees("* 1. Shopping          (0 messages, just now)")
    assert "  2. New conversation  (0 messages, just now)" in person.screen
    person.type("/switch 2")
    person.sees("now in New conversation")
    assert current(life) == first
    person.type("/switch shop")                                 # a title's prefix, any case
    person.sees("now in Shopping")
    assert current(life) == second
    person.type("/switch 1")
    person.sees("now in Shopping")
    person.type("/switch 2")
    assert waits_for(lambda: current(life) == first)
    person.type("/switch 7")
    person.sees("there is no conversation 7")
    nodes = call(life, "conversations.read", first)
    runs = [n["body"] for n in nodes if n["kind"] == "CommandRun"]
    assert [r["command"] for r in runs][:2] == ["new", "switch"] and runs[0]["args"] == "Shopping"
    assert runs[0]["show_to_model"] is False
    person.type("/nonsense")
    person.sees("no command /nonsense")
    person.end()                                                # end of input leaves like /quit
    assert person.done.wait(5) and not person.error


def test_the_console_returns_to_the_current_conversation(life):
    c = call(life, "conversations.create", "Remembered")
    store.update("settings", lambda s: s.__setitem__("console.current", c))
    person = Person(life)
    person.sees("Second Brain - Remembered.")
    person.sees("Remembered > ")
    person.type("/quit")
    assert person.done.wait(5)


def test_an_approval_is_answered_through_the_console(life):
    call(life, "approvals.set_mode", "ask")
    person = Person(life)
    person.sees("/help")
    person.type('use tools__run_command args {"command": "echo approved-run"}')
    c = current(life)
    answered = 0                                  # the mock calls the tool at every step: one question each
    while [n["kind"] for n in call(life, "conversations.read", c)][-1:] != ["TurnEnded"]:
        asked = re.findall(r"^\s+(\d+)\. Allow once", person.screen, re.M)
        if len(asked) > answered:
            person.type(asked[answered])
            answered += 1
        time.sleep(0.05)
    assert answered >= 1 and "Run a command" in person.screen
    person.sees("approved-run")
    results = [n["body"] for n in call(life, "conversations.read", c) if n["kind"] == "ToolAnswered"]
    assert results, (person.screen, [n["kind"] for n in call(life, "conversations.read", c)])
    assert results[0]["error"] is None and "approved-run" in str(results[0]["result"])
    person.type("/quit")
    assert person.done.wait(5)


def test_a_line_typed_mid_turn_is_read_by_the_agent(life):
    person = Person(life)
    person.sees("/help")
    person.type("say one two three four five six seven eight nine ten")
    person.sees("one ")
    person.type("say later")
    c = current(life)
    assert waits_for(lambda: any(n["kind"] == "ModelSaid" and n["body"]["text"] == "later"
                                 for n in call(life, "conversations.read", c)), 10)
    person.type("/quit")
    assert person.done.wait(5)


def test_undo_goes_back_before_the_last_words_and_fork_switches(life):
    person = Person(life)
    person.sees("/help")
    c = current(life)
    person.type("say first")
    assert waits_for(lambda: [n["kind"] for n in call(life, "conversations.read", c)][-1:] == ["TurnEnded"])
    person.type("say second")
    assert waits_for(lambda: len(call(life, "conversations.read", c)) == 8)
    first_turn_end = call(life, "conversations.read", c)[3]["id"]
    person.type("/undo")
    person.sees("went back to before your last message")
    assert first_turn_end in call(life, "conversations.phase", c)["path"]
    kinds_now = [n["kind"] for n in call(life, "conversations.read", c)]
    assert kinds_now == ["UserSaid", "TurnBegan", "ModelSaid", "TurnEnded", "CommandRun"]
    undo = call(life, "conversations.read", c)[-1]["body"]
    assert undo["command"] == "undo" and undo["show_to_model"] is True
    person.type("/fork")
    person.sees("forked say first; now in say first (fork)")
    child = current(life)
    assert child != c
    assert [n["kind"] for n in call(life, "conversations.read", child)][:4] == ["UserSaid", "TurnBegan", "ModelSaid", "TurnEnded"]
    person.type("/quit")
    assert person.done.wait(5) and not person.error


def test_a_turn_ending_elsewhere_is_a_notice(life):
    person = Person(life)
    person.sees("/help")
    other = current(life)
    person.type("say one two three four five six seven eight nine ten done over there")
    person.sees("one ")
    person.type("/new Meanwhile")                            # the turn goes on where nobody looks
    assert other
    person.sees("[say one two three...] one two three", 10)
    person.type("/quit")
    assert person.done.wait(5)


def test_undo_n_goes_back_n_messages(life):
    person = Person(life)
    person.sees("/help")
    c = current(life)
    for word in ("one", "two", "three"):
        person.type(f"say {word}")
        assert waits_for(lambda: sum(n["kind"] == "TurnEnded" for n in call(life, "conversations.read", c))
                         == ["one", "two", "three"].index(word) + 1)
    person.type("/undo 2")
    person.sees("went back to before your last 2 messages")
    said = [n["body"]["text"] for n in call(life, "conversations.read", c) if n["kind"] == "UserSaid"]
    assert said == ["say one"]
    person.type("/undo 5")
    person.sees("you have said 1 thing here")
    person.type("/undo x")
    person.sees("/undo or /undo 2")
    person.type("/quit")
    assert person.done.wait(5) and not person.error


def test_a_session_shows_titles_not_ids_and_only_ascii(life):
    person = Person(life)
    person.sees("/help lists the commands")
    person.sees("New conversation > ")
    first = current(life)
    person.type("say hello \u2014 it\u2019s \u201cnice\u201d \u2026 \u2192 done")   # the model's text: dashes, quotes, arrows
    person.sees("hello - it's \"nice\" ... -> done")
    person.sees("say hello - it's... > ")                         # the title from the first words, in the prompt
    person.type("/new Weekend plans")
    person.sees("started Weekend plans")
    person.type("/list")
    person.sees("2. say hello")
    person.type("/switch 2")
    person.sees("now in say hello")
    assert current(life) == first
    person.type("/fork")
    person.sees("; now in say hello")
    person.type("/help")
    person.sees("/quit  - Leave Second Brain.")
    person.type("/switch nothing-like-it")
    person.sees("no conversation is called")
    person.type("/quit")
    assert person.done.wait(5) and not person.error
    raw = person.term.stdout.getvalue()
    assert all(ord(ch) < 128 for ch in raw), [ch for ch in raw if ord(ch) >= 128]
    ids = {r["conversation"] for r in call(life, "conversations.list")}
    assert not any(i in raw for i in ids) and not re.search(r"\b[cn]-[a-z0-9]{8}\b", raw), raw
