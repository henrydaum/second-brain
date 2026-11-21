"""Start Second Brain's floor: load every plugin, watch the plugin folders, run
until asked to stop.

Run:  python main.py           load plugins and keep running (Ctrl-C to stop)
      python main.py --check   only report what is in the plugin folders, then exit
(data folder: see floor/paths.py, or set $SECOND_BRAIN_DATA)
"""
from __future__ import annotations

import logging
import os
import signal
import sys

from floor import discovery, log, paths
from floor.run import Floor

logger = logging.getLogger("floor.main")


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


def run() -> int:
    paths.ensure_layout()
    log.setup()
    logger.info("starting; data folder %s", paths.DATA_DIR)
    floor = Floor()
    floor.start()
    for p in floor.lifecycle.list():
        print(f"  {p['name']:<20} {p['state']:<8} {p['tree']:<10} {p['error']}")
    print(f"watching {paths.WORKSPACE.path / 'plugins'} — Ctrl-C to stop")
    for sig in (signal.SIGINT, signal.SIGTERM):        # Ctrl-C and 'kill' both shut down gracefully
        signal.signal(sig, lambda *_: floor.request_stop())
    while not floor.stop_requested:                    # short waits, so signals are noticed on every platform
        floor.wait(timeout=0.5)
    restart = floor.restart
    floor.stop()
    if restart:
        os.execv(sys.executable, [sys.executable, *sys.argv])
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    return check() if "--check" in argv else run()


if __name__ == "__main__":
    sys.exit(main())
