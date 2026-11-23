"""terminal — the person's terminal, lent to one plugin.

When Second Brain starts on a terminal, main.py lends it to the running plugin
with a member of the floor's kind "repl": the floor calls its run(self, sdk)
once, on a chain rooted at the person, and only that plugin may then use

    line = sdk.terminal.read("> ")     # the next line typed; Failed "closed" at end of input
    sdk.terminal.write("hello")

Several reads may wait at once (the main loop's, and a dialog's): the newest
gets the next line, then the older one resumes and its prompt is printed again.
A waiting read stops the caller's clocks, as a dialog does.
"""
from __future__ import annotations

import sys
import threading
from typing import Any

from floor.policy import Never
from floor.syscalls import Caller
from secondbrain.plugin import capability, policy
from secondbrain.sdk import Failed


class Terminal:
    name = "terminal"
    # The kind the plugin holding the terminal marks its main loop with (floor/kinds.py). Only the floor calls it.
    kinds = {"repl": {"description": "Owns the terminal: run(self, sdk) is called once when Second Brain starts on a "
                                     "terminal, on a chain rooted at the person; it reads and writes through "
                                     "sdk.terminal.",
                      "params": [], "closed": True}}

    def __init__(self, stdin: Any = None, stdout: Any = None) -> None:
        self.stdin, self.stdout = stdin or sys.stdin, stdout or sys.stdout
        self.holder = ""                        # the plugin it is lent to; set by main.py
        self._out = threading.Lock()
        self._changed = threading.Condition()
        self._reads: list[dict] = []            # the reads waiting, oldest first: {"prompt", "line", "dropped"}
        self._closed = False
        self._reader: threading.Thread | None = None

    @capability("terminal", label="read what you type")
    def read(self, caller: Caller, prompt: str = "") -> str:
        """Print the prompt and return the next line typed, without its newline.
        Waits as long as it takes, and the caller's time stops meanwhile. At the
        end of input, or when Second Brain stops: Failed, code "closed"."""
        if not isinstance(prompt, str):
            raise Failed("the prompt must be text", "invalid_argument")
        me = {"prompt": prompt, "line": None, "dropped": False}
        with self._changed:
            if self._closed:
                raise Failed("the terminal is closed", "closed")
            self._reads.append(me)
            if self._reader is None:            # one thread reads every line
                self._reader = threading.Thread(target=self._read_lines, name="terminal", daemon=True)
                self._reader.start()
            self._changed.notify_all()
        self.write(caller, prompt, end="")
        for clock in caller.chain.clocks:
            clock.pause()
        try:
            with self._changed:
                self._changed.wait_for(lambda: me["line"] is not None or me["dropped"] or self._closed)
                self._reads.remove(me)
                older = self._waiting()[-1]["prompt"] if self._waiting() and me["line"] is not None else ""
        finally:
            for clock in caller.chain.clocks:
                clock.resume()
        if me["line"] is None:
            raise Failed("the terminal is closed", "closed")
        self.write(caller, older, end="")
        return me["line"]

    @capability("terminal", label="write on your terminal")
    def write(self, caller: Caller, text: str, end: str = "\n") -> None:
        """Print text, then 'end' (a newline unless given)."""
        if not isinstance(text, str) or not isinstance(end, str):
            raise Failed("text and end must be text", "invalid_argument")
        with self._out:
            self.stdout.write(text + end)
            self.stdout.flush()

    @policy("terminal.read")
    def _read_rule(self, caller: Caller, request: dict) -> Never | None:
        return self._write_rule(caller, request)

    @policy("terminal.write")
    def _write_rule(self, caller: Caller, request: dict) -> Never | None:
        """Only the holder — its calls, threads and timers alike — uses the terminal."""
        return None if caller.name == self.holder else Never("only the plugin holding the terminal may use it")

    # --- the floor's side ----------------------------------------------------------
    def close(self) -> None:
        """Every read waiting, and every read after, fails "closed" (the floor is stopping)."""
        with self._changed:
            self._closed = True
            self._changed.notify_all()

    _close = close                              # Dispatcher.close calls it too

    def _drop(self, box: Any) -> None:
        """The holder stopped (unloaded, reloaded, died): its waiting reads fail."""
        with self._changed:
            for r in self._reads if box.name == self.holder else ():
                r["dropped"] = True
            self._changed.notify_all()

    def _waiting(self) -> list[dict]:
        return [r for r in self._reads if r["line"] is None and not r["dropped"]]

    def _read_lines(self) -> None:
        """Read a line whenever some read waits for one, and give it to the newest."""
        while True:
            with self._changed:
                self._changed.wait_for(lambda: self._waiting() or self._closed)
                if self._closed:
                    return
            line = self.stdin.readline()
            with self._changed:
                self._closed = self._closed or not line          # "" is the end of input
                for r in self._waiting()[-1:] if line else ():   # nobody waits any more: the line is lost
                    r["line"] = line.removesuffix("\n").removesuffix("\r")
                self._changed.notify_all()


def of(dispatcher: Any) -> Terminal:
    """The dispatcher's terminal."""
    return next(o for o in dispatcher.syscall_objects if o.name == "terminal")
