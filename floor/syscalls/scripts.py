"""scripts — run a file of SDK code in a fresh process box.

run() waits for the script and returns its value; list() says what there is to
run. A script's calls carry the chain of the call that ran it, so the security
policy judges each one as part of that chain.
"""
from __future__ import annotations

from typing import Any

from floor import paths, validator
from floor.syscalls import Caller, resolve_path
from secondbrain.manifest import SCRIPT_ENTRY, ManifestError, read_script
from secondbrain.plugin import capability
from secondbrain.sdk import Failed


class Scripts:
    name = "scripts"            # every method is free: what a script does is judged call by call as it runs

    @capability("scripts", label="run a script")
    def run(self, caller: Caller, path: str, /, entry: str = "main", **kwargs: Any) -> Any:
        """Run entry(sdk, **kwargs) from the script at 'path' — a .py file in a
        scripts folder, or a folder there holding main.py and its helpers (name
        it as "tidy.py", "tidy/" or "tidy/main.py"; relative paths are in the
        workspace's scripts folder) — and return what it returns.
        Everything the script does through its SDK is checked on its own, as part
        of the caller's chain. The script's own 'timeout = ...' line says how long
        it may run (60 s if it has none).

        'entry' is this method's own word, so a script cannot be passed a
        keyword argument of that name; every other keyword goes to the script."""
        from floor.boxes import run_script
        target = resolve_path(path, base=paths.WORKSPACE.path / "scripts")
        if target.name == SCRIPT_ENTRY:
            target = target.parent
        located = paths.locate(target, resolve=False)
        example = paths.WORKSPACE.path / "scripts" / "tidy"
        if located is None or located.root != "scripts" or len(located.rel.parts) != 1 or (
                target.suffix != ".py" and target.is_file()):
            raise Failed(f"{path}: a script is a .py file directly inside a scripts folder, or a folder there "
                         f"holding {SCRIPT_ENTRY} (e.g. {example}.py or {example}/{SCRIPT_ENTRY})", "invalid_argument")
        if not target.exists():
            raise Failed(f"no script at {target}", "not_found")
        try:                                    # a script the floor can't read is the caller's mistake
            return run_script(target, caller.dispatcher, entry=entry, chain=caller.chain, kwargs=kwargs)
        except ManifestError as e:
            raise Failed(str(e), "invalid") from None

    @capability("scripts", label="list the scripts")
    def list(self, caller: Caller) -> list[dict]:
        """Every script there is to run: {name, tree, path, functions, doc, error}
        for each .py file and each folder in the scripts folders, the workspace's
        first. 'functions' are the entries it offers, 'doc' is the first line of
        its docstring, and 'error' says why it can't be run ("" when it can); a
        folder script also lists its 'files' (main.py first)."""
        out = []
        for tree, folder in zip(paths.TREES, paths.dirs("scripts")):
            if not folder.is_dir():
                continue
            for file in sorted(folder.iterdir()):
                if not (file.suffix == ".py" or (file.is_dir() and file.name[0] not in "._")):
                    continue                    # not a script: a note, a .pyc cache, a hidden folder
                entry = {"name": file.name, "tree": tree.name, "path": str(file), "functions": [], "doc": "", "error": ""}
                if file.is_dir():
                    entry["files"] = []
                try:
                    if file.name == SCRIPT_ENTRY:       # run() refuses it the same way
                        raise ManifestError(f"{file}: {SCRIPT_ENTRY} alone is a folder script's entry file, not a "
                                            f"script; put it in a folder: scripts/<name>/{SCRIPT_ENTRY}")
                    sm = read_script(file)
                    entry |= {"functions": list(sm.functions), "doc": (sm.doc.splitlines() or [""])[0]}
                    if file.is_dir():
                        entry["files"] = list(sm.files)
                    report = validator.validate({rel: sm.root / rel for rel in sm.files})
                    if not report.ok:
                        raise ManifestError(f"{file}: refused by the validator: " + "; ".join(map(str, report.errors)))
                except ManifestError as e:
                    entry["error"] = str(e)
                out.append(entry)
        return out
