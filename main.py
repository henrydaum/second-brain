"""Start Second Brain's kernel: load every plugin, watch the plugin folders, run
until asked to stop.

Run:  python main.py           load plugins and keep running (Ctrl-C to stop); on a
                               terminal, lend it to the plugin with a "repl" member
      python main.py --no-repl don't: run headless, as a service does
(data folder: see kernel/paths.py, or set $SECOND_BRAIN_DATA)
"""
from __future__ import annotations

import logging
import os
import signal
import subprocess
import sys
import threading
import time
from typing import IO

from kernel import kinds, log, paths, update
from kernel.security import Chain
from kernel.run import Kernel
from kernel.syscalls import terminal

logger = logging.getLogger("kernel.main")

REPL_WAIT = 5.0            # seconds after start for a plugin with a "repl" member to be running


def hand_over(kernel: Kernel) -> None:
    """Lend the terminal to the running plugin with a "repl" member (the first by
    name, from the bundled or installed tree: a plugin in the workspace, which the
    agent can write, never gets it) and call its run() on a chain rooted at the
    person; when it returns or fails, stop the app. If its plugin reloads
    meanwhile, call run() again once it is back. With no such plugin, the app
    runs headless."""
    term = terminal.of(kernel.dispatcher)
    deadline = time.monotonic() + REPL_WAIT
    while not kernel.stop_requested:
        found = [(b, m) for b, m in kinds.members(kernel.dispatcher, "repl") if b.tree in ("bundled", "installed")]
        if not found:
            if not term.holder and time.monotonic() > deadline:
                log.setup(console=True)
                print("no REPL plugin is running; Second Brain runs headless - Ctrl-C to stop")
                return
            kernel.wait(timeout=0.2)
            continue
        box, member = found[0]
        term.holder = box.name
        error = None
        try:
            box.call(member.full_name, [], chain=Chain("user"))      # no time limit
        except Exception as e:  # noqa: BLE001 — whatever it raised, the app stops (or run() starts again)
            error = e
        if kernel.stop_requested:
            return                                     # someone else stopped the app (maybe asking for a restart)
        if box.dead or box not in kernel.dispatcher.offering:
            continue                                   # reloaded or died: wait for it to be back
        if error:
            logger.error("%s failed: %s", member.full_name, error)
        break
    if not kernel.stop_requested:
        kernel.request_stop()


def hold() -> IO | None:
    """Lock the data folder for this process, which lets go when it ends; None if another copy has it."""
    file = open(paths.DATA_DIR / "running.lock", "w")
    try:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        file.close()
        return None
    return file


def main(argv: list[str]) -> int:
    paths.ensure_layout()
    if (lock := hold()) is None:                       # two would run every timer twice and overwrite each other's records
        print(f"Second Brain is already running with the data folder {paths.DATA_DIR}")
        return 1
    for stream in filter(None, (sys.stdin, sys.stdout)):   # None under pythonw; a byte that cannot be read or shown is replaced
        stream.reconfigure(errors="replace")
    repl = bool(sys.stdin) and sys.stdin.isatty() and "--no-repl" not in argv
    log.setup(console=not repl)                        # on a terminal the REPL owns the screen; the log file stays
    logger.info("starting; data folder %s", paths.DATA_DIR)
    kernel = Kernel()
    kernel.start()
    for p in kernel.lifecycle.list():
        print(f"  {p['name']:<20} {p['state']:<8} {p['tree']:<10} {p['error']}")
    print(f"watching {paths.WORKSPACE.path / 'plugins'} - Ctrl-C to stop")
    for sig in (signal.SIGINT, signal.SIGTERM, getattr(signal, "SIGHUP", signal.SIGTERM)):
        signal.signal(sig, lambda *_: kernel.request_stop())   # Ctrl-C, 'kill' and a closed terminal all shut down gracefully
    if repl:
        threading.Thread(target=hand_over, args=(kernel,), name="repl", daemon=True).start()
    while not kernel.stop_requested:                    # short waits, so signals are noticed on every platform
        kernel.wait(timeout=0.5)
    terminal.of(kernel.dispatcher).close()              # a read waiting on the person fails "ended" now
    restart = kernel.restart
    kernel.stop()
    if kernel.update:
        update.apply(kernel.update)                    # nothing runs now: the kernel and its plugins change together
    lock.close()                                       # for the copy a restart starts
    if restart and os.name == "nt":                    # execv there leaves the old process beside the new one
        return subprocess.call([sys.executable, *sys.argv])
    if restart:
        os.execv(sys.executable, [sys.executable, *sys.argv])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
