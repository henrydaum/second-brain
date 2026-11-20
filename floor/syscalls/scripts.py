"""scripts — run a file of SDK code in a fresh process box."""
from __future__ import annotations

from typing import Any

from floor import paths
from floor.policy import Rating
from floor.syscalls import Caller, resolve_path
from secondbrain.manifest import ManifestError
from secondbrain.sdk import Failed


class Scripts:
    name = "scripts"
    rating = Rating.SAFE                    # placeholder: free unless it imports foreign code (policy step)

    def run(self, caller: Caller, path: str, /, entry: str = "main", **kwargs: Any) -> Any:
        """Run entry(sdk, **kwargs) from the .py script at 'path' (relative paths
        are in the workspace's scripts folder) and return what it returns.
        Everything the script does through its SDK is checked on its own, as part
        of the caller's chain."""
        from floor.boxes import run_script
        target = resolve_path(path, base=paths.WORKSPACE.path / "scripts")
        located = paths.locate(target, resolve=False)
        if target.suffix != ".py" or located is None or located.root != "scripts" or len(located.rel.parts) != 1:
            raise Failed(f"{path}: a script is a .py file directly inside a scripts folder "
                         f"(e.g. {paths.WORKSPACE.path / 'scripts' / 'tidy.py'})", "invalid_argument")
        if not target.is_file():
            raise Failed(f"no script at {target}", "not_found")
        try:
            return run_script(target, caller.dispatcher, entry=entry, chain=caller.chain, kwargs=kwargs)
        except ManifestError as e:
            raise Failed(str(e), "invalid") from None
