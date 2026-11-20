"""Bootstrap: set up the folders, logging and database, find the plugins, report.

Run:  python main.py     (data folder: see floor/paths.py, or set $SECOND_BRAIN_DATA)
"""
from __future__ import annotations

import json
import logging
import sys

from floor import database, discovery, log, paths

logger = logging.getLogger("floor.main")


def boot(console: bool = True) -> discovery.Discovery:
    paths.ensure_layout()
    log.setup(console=console)
    logger.info("starting; data folder %s", paths.DATA_DIR)
    conn = database.connect(paths.DATABASE)
    found = discovery.discover(paths.dirs("plugins"))
    with conn:
        for m in found.plugins.values():
            conn.execute(
                "INSERT INTO plugins(name, path, digest, requires, provides, grants) VALUES (?,?,?,?,?,?) "
                "ON CONFLICT(name) DO UPDATE SET path=excluded.path, digest=excluded.digest, "
                "requires=excluded.requires, provides=excluded.provides, grants=excluded.grants, seen_at=datetime('now')",
                (m.name, str(m.path), m.digest, json.dumps(list(m.requires)),
                 json.dumps(list(m.provides)), json.dumps(list(m.grants))),
            )
    conn.close()
    logger.info("found %d plugin(s): %s", len(found.plugins), ", ".join(found.plugins) or "none")
    for cap, names in found.providers().items():
        if len(names) > 1:
            logger.warning("capability '%s' is provided by more than one plugin: %s", cap, ", ".join(names))
    for loser, winner in found.shadowed:
        logger.info("%s is shadowed by %s", loser.path, winner.path)
    for e in found.errors:
        logger.error("%s", e)
    return found


def main() -> int:
    found = boot()
    print(f"data: {paths.DATA_DIR}")
    print(f"log: {log.log_file()}")
    print(f"database: {paths.DATABASE}")
    print(f"plugins: {len(found.plugins)}")
    for m in found.plugins.values():
        print(f"  {m.name}  ({m.path})")
        print(f"      provides {list(m.provides)}  requires {list(m.requires)}  grants {list(m.grants)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
