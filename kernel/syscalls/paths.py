"""paths — where things are, as far as a plugin needs to know."""
from __future__ import annotations

import sys

from kernel import paths
from kernel.security import Caller
from kernel.plugin import capability
from kernel.sdk import Failed


class Paths:
    name = "paths"

    @capability("paths", label="look up a folder")
    def get(self, caller: Caller, name: str) -> str:
        """self (the calling plugin's own folder), storage (its own data folder, if it declares storage = True),
        workspace, scripts, plugins (the agent's), temp, data, installed, bundled, python (the interpreter
        running Second Brain — use it for pip), platform (sys.platform)."""
        box = caller.dispatcher.boxes.get(caller.name)
        if name == "storage" and not (box is not None and box.manifest.storage):
            raise Failed(f"'{caller.name}' has no storage folder: declare storage = True in its class", "invalid_argument")
        known = {
            # a plugin's or script's own folder (a single file's: the one it is in), as a folder script's root is the scripts folder
            **({"self": (box.manifest.root / box.manifest.entry).parent, "storage": paths.STORAGE / caller.name} if box is not None else {}),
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
