"""The bundled console plugin (bundled/plugins/console): the REPL on the kernel's terminal, driven by a
pretend person at a pipe, over the real conversations, agent, llm and tools plugins.

Plugin tests (see tests/README.md): the console's main paths end to end. Approvals reach the person
through it (tenets 4 and 11). Waits are generous (20 s) and poll for the screen, never fixed sleeps.
"""
import io
import os
import re
import threading
import time

import pytest

from kernel import installs, kinds, paths, store
from kernel.dispatch import Dispatcher
from kernel.lifecycle import Lifecycle
from kernel.security import Chain
from kernel.syscalls import terminal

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

    def sees(self, text, seconds=20.0):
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
    store.write("settings", {"kernel.approval_mode": "yolo", "agent.max_steps": 3, "console.color": False})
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


def waits_for(check, seconds=20.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if check():
            return True
        time.sleep(0.02)
    return False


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
    person.type("/config console.show_usage off")               # /config shows and changes a plugin's settings
    person.sees("show_usage = off")
    person.type("/config console")
    person.sees("current = (kept by the plugin)")               # and never shows an id
    person.type("/permissions")
    person.sees("no standing answers")
    from kernel import security                                 # a standing answer, then taken back by hand
    security.remember("proc.run", ["git push"])
    person.type("/permissions")
    person.sees("1. always allow: run the command git push")
    person.type("/permissions remove 1")
    person.sees("Take back a standing answer")                   # only you may, and it asks every time
    person.type("1")
    person.sees("taken back: always allow: run the command git push")
    assert security.standing("proc.run") == {"allow": [], "deny": []}
    person.type("/config agent.max_steps 30")                    # another plugin's setting: an approval like any
    person.sees("max_steps = 30")                                # (this fixture runs in yolo, so it is allowed)
    person.type("/switch shop")
    person.sees("now in Shopping")
    person.end()                                                # end of input leaves like /quit
    assert person.done.wait(20) and not person.error
    again = Person(life)                                        # the console returns to the current conversation
    again.sees("Second Brain - Shopping.")
    again.type("/quit")
    assert again.done.wait(20)


def test_reasoning_shows_as_one_dim_line(life):
    person = Person(life)
    person.sees("/help")
    c = current(life)
    assert waits_for(lambda: call(life, "conversations.showing", c))
    call(life, "conversations.publish", c, {"type": "reasoning", "delta": "The person wants a list. "})
    call(life, "conversations.publish", c, {"type": "reasoning", "delta": "I will look\nat the folder first."})
    call(life, "conversations.publish", c, {"type": "text", "delta": "Here it is."})
    person.sees("thinking... The person wants a list. I will look...\nHere it is.")
    assert "at the folder first" not in person.screen                             # only the first line, short
    person.type("/quit")
    assert person.done.wait(20)
