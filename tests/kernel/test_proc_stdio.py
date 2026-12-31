"""Talking to a program: proc.start(stdio=True), proc.write, proc.read, and env. On every platform.

Tenet 10 (commands): a caller touches only its own processes; a start that adds variables may only
add them. KERNEL.md §7: what a plugin sets up through the kernel goes when it unloads, so a program
it starts ends with it, a background one as much as one it talks to. (Whether a start asks is the command rule's: test_commands.py.)
"""
import textwrap
import time

import pytest

from kernel import Failed
from test_installs import asker, call, life, pip, write  # noqa: F401 — the fixtures, a real lifecycle

ECHO = ("import os, sys\n"
        "for line in sys.stdin:\n"
        "    print(line.strip().upper() + os.environ.get('MY_KEY', ''), flush=True)\n"
        "    print('seen ' + line.strip(), file=sys.stderr, flush=True)\n")

TALKER = textwrap.dedent(f'''
    from kernel import Plugin, capability

    class Talker(Plugin):
        name = "talker"

        @capability("talker")
        def begin(self, sdk, env: dict | None = None):
            return sdk.proc.start([sdk.paths.get("python"), "-u", "-c", {ECHO!r}], stdio=True, env=env)["id"]

        @capability("talker")
        def say(self, sdk, pid: str, words: list) -> list:
            lines = iter(sdk.proc.read(pid))
            out = []
            for word in words:
                sdk.proc.write(pid, word + chr(10))
                out.append(next(lines))
            return out

        @capability("talker")
        def background(self, sdk) -> str:
            return sdk.proc.start([sdk.paths.get("python"), "-c", "import time; time.sleep(120)"])["id"]

        @capability("talker")
        def log(self, sdk, pid: str) -> str:
            return sdk.proc.status(pid)["output"]
''')

OTHER = textwrap.dedent('''
    from kernel import Plugin, capability

    class Other(Plugin):
        name = "other"

        @capability("other")
        def poke(self, sdk, pid: str):
            sdk.proc.write(pid, "hello" + chr(10))
''')


def test_a_plugin_talks_to_its_program_alone_and_the_program_ends_with_it(life, asker):
    write("talker", TALKER)
    write("other", OTHER)
    life.start()
    asker.answers = ["once"] * 4                                       # an interpreter always asks
    pid = call(life, "talker.begin")
    assert call(life, "talker.say", pid, ["hello", "world"]) == ["HELLO", "WORLD"]
    assert call(life, "talker.say", pid, ["again"]) == ["AGAIN"]      # a second stream reads on
    with pytest.raises(Failed) as err:
        call(life, "other.poke", pid)                                  # someone else's looks like no one's
    assert err.value.code == "not_found"
    time.sleep(0.3)
    assert "seen hello" in call(life, "talker.log", pid)               # its errors go to the log
    keyed = call(life, "talker.begin", {"MY_KEY": "!"})
    assert call(life, "talker.say", keyed, ["k"]) == ["K!"]            # a variable it adds arrives
    with pytest.raises(Failed, match="only add variables"):
        call(life, "talker.begin", {"PATH": "elsewhere"})               # one it would change is refused
    proc = next(o for o in life.dispatcher.syscall_objects if o.name == "proc")
    quiet = call(life, "talker.background")                            # one with no stdio: KI-13
    popens = [e["popen"] for e in proc._procs.of() if e["id"] in (pid, keyed, quiet)]
    life.unload("talker")
    deadline = time.monotonic() + 10
    while any(p.poll() is None for p in popens) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert all(p.poll() is not None for p in popens)                   # gone with the plugin
