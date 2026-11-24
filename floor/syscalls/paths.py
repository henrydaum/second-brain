"""paths — where things are, as far as a plugin needs to know."""
from __future__ import annotations

import sys

from floor import paths
from floor.syscalls import Caller
from secondbrain.plugin import capability
from secondbrain.sdk import Failed


class Paths:
    name = "paths"

    @capability("paths", label="look up a folder")
    def get(self, caller: Caller, name: str) -> str:
        """self (the calling plugin's own folder), workspace, scripts, plugins (the
        agent's), temp, data, installed, bundled, python (the interpreter running Second Brain — use it for pip),
        platform (sys.platform)."""
        box = caller.dispatcher.boxes.get(caller.name)
        known = {
            **({"self": box.root} if box is not None else {}),     # a plugin's own folder (a single-file plugin: the one it is in)
            "workspace": paths.WORKSPACE.path,
            "scripts": paths.WORKSPACE.path / "scripts",
            "plugins": paths.WORKSPACE.path / "plugins",
            "temp": paths.TEMP,
            "data": paths.DATA_DIR,
            "installed": paths.INSTALLED.path,
            "bundled": paths.BUNDLED.path,
            "python": sys.executable,
            "platform": sys.platform,
        }
        if name not in known:
            raise Failed(f"no path named {name!r}; known: {', '.join(known)}", "invalid_argument")
        return str(known[name])
