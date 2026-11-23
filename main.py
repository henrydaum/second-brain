"""Start Second Brain's floor: load every plugin, watch the plugin folders, run
until asked to stop.

Run:  python main.py           load plugins and keep running (Ctrl-C to stop); on a
                               terminal, lend it to the plugin with a "repl" member
      python main.py --no-repl don't: run headless, as a service does
      python main.py --check   only report what is in the plugin folders, then exit
(data folder: see floor/paths.py, or set $SECOND_BRAIN_DATA)
"""
from __future__ import annotations

import logging
import os
import signal
import sys
import threading
import time

from floor import discovery, kinds, log, paths
from floor.policy import Chain
from floor.run import Floor
from floor.syscalls import terminal

logger = logging.getLogger("floor.main")

REPL_WAIT = 5.0            # seconds after start for a plugin with a "repl" member to be running


def boot(console: bool = True) -> discovery.Discovery:
    """Set up the folders and logging, and report what the plugin folders hold."""
    paths.ensure_layout()
    log.setup(console=console)
    logger.info("starting; data folder %s", paths.DATA_DIR)
    found = discovery.discover(paths.dirs("plugins"))
    logger.info("found %d plugin(s): %s", len(found.plugins), ", ".join(found.plugins) or "none")
    for cap, names in found.providers().items():
        if len(names) > 1:
            logger.warning("capability '%s' is provided by more than one plugin: %s", cap, ", ".join(names))
    for loser, winner in found.shadowed:
        logger.info("%s is shadowed by %s", loser.path, winner.path)
    for name, warnings in found.warnings.items():
        for w in warnings:
            logger.warning("%s: %s", name, w)
    for e in found.errors:
        logger.error("%s", e)
    return found


def check() -> int:
    found = boot()
    print(f"data: {paths.DATA_DIR}")
    print(f"log: {log.log_file()}")
    print(f"plugins: {len(found.plugins)}")
    for m in found.plugins.values():
        print(f"  {m.name}  ({m.path})")
        print(f"      provides {list(m.provides)}  requires {list(m.requires)}  grants {list(m.grants)}")
    return 0


def hand_over(floor: Floor) -> None:
    """Lend the terminal to the running plugin with a "repl" member (the first by
    name, from the bundled or installed tree: a plugin in the workspace, which the
    agent can write, never gets it) and call its run() on a chain rooted at the
    person; when it returns or fails, stop the app. If its plugin reloads
    meanwhile, call run() again once it is back. With no such plugin, the app
    runs headless."""
    term = terminal.of(floor.dispatcher)
    deadline = time.monotonic() + REPL_WAIT
    while not floor.stop_requested:
        found = [(b, m) for b, m in kinds.members(floor.dispatcher, "repl") if b.tree in ("bundled", "installed")]
        if not found:
            if not term.holder and time.monotonic() > deadline:
                log.setup(console=True)
                print("no REPL plugin is running; Second Brain runs headless - Ctrl-C to stop")
                return
            floor.wait(timeout=0.2)
            continue
        box, member = found[0]
        term.holder = box.name
        error = None
        try:
            box.call(member.full_name, [], chain=Chain("user"))      # no time limit
        except Exception as e:  # noqa: BLE001 — whatever it raised, the app stops (or run() starts again)
            error = e
        if floor.stop_requested:
            return                                     # someone else stopped the app (maybe asking for a restart)
        if box.dead or box not in floor.dispatcher.offering:
            continue                                   # reloaded or died: wait for it to be back
        if error:
            logger.error("%s failed: %s", member.full_name, error)
        break
    if not floor.stop_requested:
        floor.request_stop()


def run(argv: list[str] = ()) -> int:
    paths.ensure_layout()
    repl = sys.stdin.isatty() and "--no-repl" not in argv
    log.setup(console=not repl)                        # on a terminal the REPL owns the screen; the log file stays
    logger.info("starting; data folder %s", paths.DATA_DIR)
    floor = Floor()
    floor.start()
    for p in floor.lifecycle.list():
        print(f"  {p['name']:<20} {p['state']:<8} {p['tree']:<10} {p['error']}")
    print(f"watching {paths.WORKSPACE.path / 'plugins'} - Ctrl-C to stop")
    for sig in (signal.SIGINT, signal.SIGTERM):        # Ctrl-C and 'kill' both shut down gracefully
        signal.signal(sig, lambda *_: floor.request_stop())
    if repl:
        threading.Thread(target=hand_over, args=(floor,), name="repl", daemon=True).start()
    while not floor.stop_requested:                    # short waits, so signals are noticed on every platform
        floor.wait(timeout=0.5)
    terminal.of(floor.dispatcher).close()              # a read waiting on the person fails "closed" now
    restart = floor.restart
    floor.stop()
    if restart:
        os.execv(sys.executable, [sys.executable, *sys.argv])
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    return check() if "--check" in argv else run(argv)


if __name__ == "__main__":
    sys.exit(main())
