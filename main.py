"""Bootstrap: set up the folders and logging, find the plugins, report.

Run:  python main.py     (data folder: see floor/paths.py, or set $SECOND_BRAIN_DATA)
"""
from __future__ import annotations

import logging
import sys

from floor import discovery, log, paths

logger = logging.getLogger("floor.main")


def boot(console: bool = True) -> discovery.Discovery:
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


def main() -> int:
    found = boot()
    print(f"data: {paths.DATA_DIR}")
    print(f"log: {log.log_file()}")
    print(f"plugins: {len(found.plugins)}")
    for m in found.plugins.values():
        print(f"  {m.name}  ({m.path})")
        print(f"      provides {list(m.provides)}  requires {list(m.requires)}  grants {list(m.grants)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
