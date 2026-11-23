"""The terminal: the floor's kind "repl", and sdk.terminal.read / write for the one plugin holding it."""
import io
import os
import textwrap
import threading
import time

import pytest

import main
from floor import paths
from floor.dispatch import Dispatcher
from floor.lifecycle import Lifecycle
from floor.policy import Chain
from floor.run import Floor
from floor.syscalls import terminal
from secondbrain import Denied, Failed

CONSOLE = '''
from secondbrain import Plugin, capability

class Console(Plugin):
    name = "console"
    timeout = 1

    @capability("console", kind="repl")
    def run(self, sdk):
        sdk.terminal.write("started")
        line = sdk.terminal.read("> ")
        sdk.terminal.write(f"{sdk.caller} said {line}")

    @capability("console")
    def echo(self, sdk, prompt: str) -> str:
        line = sdk.terminal.read(prompt)
        sdk.terminal.write(f"[{line}]")
        return line
'''

INTRUDER = '''
from secondbrain import Plugin, capability

class Intruder(Plugin):
    name = "intruder"

    @capability("intruder")
    def shout(self, sdk) -> None:
        sdk.terminal.write("boo")

    @capability("intruder")
    def listen(self, sdk) -> str:
        return sdk.terminal.read()
'''


def put(tree, name, source):
    folder = paths.tree(tree).path / "plugins"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.py").write_text(textwrap.dedent(source))


class Keys:
    """The person at the keyboard: a pipe for stdin, a StringIO for stdout."""

    def __init__(self, term):
        r, self.w = os.pipe()
        term.stdin, term.stdout = os.fdopen(r, encoding="utf-8"), io.StringIO()
        self.term = term

    def type(self, text):
        os.write(self.w, text.encode())

    def end(self):
        os.close(self.w)

    @property
    def screen(self):
        return self.term.stdout.getvalue()


@pytest.fixture
def life():
    paths.ensure_layout()
    put("bundled", "console", CONSOLE)
    put("workspace", "intruder", INTRUDER)
    made = Lifecycle(Dispatcher())
    made.start()
    yield made
    made.stop()
    made.dispatcher.close()


def held(life):
    term = terminal.of(life.dispatcher)
    term.holder = "console"
    return term, Keys(term)


def call(life, method, *args):
    return life.dispatcher.dispatch(Chain("user"), method, list(args), {})


def reading(life, method, *args):
    out = []
    t = threading.Thread(target=lambda: out.append(_try(call, life, method, *args)), daemon=True)
    t.start()
    time.sleep(0.3)
    return t, out


def _try(fn, *args):
    try:
        return fn(*args)
    except Failed as e:
        return e.code


def test_the_holder_reads_and_writes_and_no_one_else_may(life):
    term, keys = held(life)
    keys.type("hello\n")
    assert call(life, "console.echo", "name? ") == "hello"
    assert keys.screen == "name? [hello]\n"
    for method in ("intruder.shout", "intruder.listen"):
        with pytest.raises(Denied, match="only the plugin holding the terminal may use it"):
            call(life, method)
    assert keys.screen == "name? [hello]\n"


def test_the_newest_read_gets_the_line_then_the_older_resumes(life):
    term, keys = held(life)
    first, out1 = reading(life, "console.echo", "a> ")
    second, out2 = reading(life, "console.echo", "b> ")
    keys.type("one\n")
    second.join(5)
    assert out2 == ["one"] and first.is_alive()
    keys.type("two\n")
    first.join(5)
    assert out1 == ["two"]
    assert keys.screen.startswith("a> b> ") and keys.screen.count("a> ") == 2     # its prompt again


@pytest.mark.parametrize("how", ["end of input", "stop"])
def test_end_of_input_and_stopping_close_the_terminal(life, how):
    term, keys = held(life)
    t, out = reading(life, "console.echo", "")
    keys.end() if how == "end of input" else term.close()
    t.join(5)
    assert out == ["closed"]
    assert _try(call, life, "console.echo", "") == "closed"                   # and it stays closed


def test_waiting_for_the_person_does_not_count_against_the_timeout(life):
    term, keys = held(life)
    assert life.registry.records["console"].box.timeout == 1.0
    t, out = reading(life, "console.echo", "")
    time.sleep(1.8)
    keys.type("late\n")
    t.join(5)
    assert out == ["late"]


def test_main_hands_the_terminal_to_the_repl_member_on_the_persons_chain(life, monkeypatch):
    floor = Floor(watch_interval=3600)
    floor.start()
    try:
        term = terminal.of(floor.dispatcher)
        keys = Keys(term)
        t = threading.Thread(target=main.hand_over, args=(floor,), daemon=True)
        t.start()
        time.sleep(0.5)
        assert term.holder == "console"
        floor.lifecycle.reload("console")                                 # run() is called again
        time.sleep(0.5)
        keys.type("hi\n")
        t.join(5)
        assert not t.is_alive() and floor.stop_requested
        assert keys.screen == "started\n> started\n> user said hi\n"
    finally:
        floor.stop()


def test_no_repl_plugin_means_headless(monkeypatch, capsys):
    monkeypatch.setattr(main, "REPL_WAIT", 0.3)
    paths.ensure_layout()
    floor = Floor(watch_interval=3600)
    floor.start()
    try:
        main.hand_over(floor)
        assert "runs headless" in capsys.readouterr().out and not floor.stop_requested
    finally:
        floor.stop()
