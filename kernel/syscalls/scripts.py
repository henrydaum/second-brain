"""scripts — run a file of SDK code in a fresh process box.

run() waits for the script and returns {"value": what its function returned,
"printed": what it printed}; run_code() does the same for source text, with no
file of the caller's; list() says what there is to run. A script's calls carry
the chain of the call that ran it, so the security policy judges each one as
part of that chain.
"""
from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Any

from kernel import paths, security, validator
from kernel.syscalls import Caller, resolve_path
from kernel.manifest import SCRIPT_ENTRY, ManifestError, read_script
from kernel.plugin import capability
from kernel.sdk import Failed


class Scripts:
    name = "scripts"            # every method is free: what a script does is judged call by call as it runs

    @capability("scripts", label="run a script")
    def run(self, caller: Caller, path: str, /, entry: str = "main", **kwargs: Any) -> Any:
        """Run entry(sdk, **kwargs) from the script at 'path' — a .py file anywhere,
        or a folder holding main.py and its helpers (name it as "tidy.py", "tidy/"
        or "tidy/main.py"; relative paths are in the workspace's scripts folder,
        where scripts.list finds them) — and return {"value": what it returns,
        "printed": what it printed}.
        Everything the script does through its SDK is checked on its own, as part
        of the caller's chain. The script's own 'timeout = ...' line says how long
        it may run (60 s if it has none).

        'entry' is this method's own word, so a script cannot be passed a
        keyword argument of that name; every other keyword goes to the script."""
        from kernel.boxes import run_script
        target = resolve_path(path, base=paths.WORKSPACE.path / "scripts")
        if not target.exists() and target.with_name(target.name + ".py").is_file():      # "count" for count.py
            target = target.with_name(target.name + ".py")
        if target.name == SCRIPT_ENTRY:
            target = target.parent
        if target in {d.resolve() for d in paths.dirs("scripts")}:       # as list() says it
            raise Failed(f"{path}: {SCRIPT_ENTRY} alone is a folder script's entry file, not a script; put it in a "
                         f"folder: scripts/<name>/{SCRIPT_ENTRY}", "invalid_argument")
        if target.is_file() and target.suffix != ".py":
            raise Failed(f"{path}: a script is a .py file, or a folder holding {SCRIPT_ENTRY}", "invalid_argument")
        if not target.exists():
            raise Failed(f"no script at {target}", "not_found")
        try:                                    # a script the kernel can't read is the caller's mistake
            return run_script(target, caller.dispatcher, entry=entry, chain=caller.chain, kwargs=kwargs)
        except ManifestError as e:
            raise Failed(str(e), "invalid") from None

    @capability("scripts", label="run code")
    def run_code(self, caller: Caller, source: str, /, entry: str = "main", **kwargs: Any) -> Any:
        """Run source text as a script, with no file of the caller's: the same
        contract as run() — it defines entry(sdk, **kwargs), may say 'timeout = ...',
        is read by the same validator, judged on the caller's chain, and answers
        {"value", "printed"}. (The kernel keeps the text in its temp folder for the run.)"""
        from kernel.boxes import run_script
        if not isinstance(source, str):
            raise Failed("source must be the script's text", "invalid_argument")
        paths.TEMP.mkdir(parents=True, exist_ok=True)
        folder = Path(tempfile.mkdtemp(prefix="code_", dir=paths.TEMP))
        try:
            (folder / "code.py").write_text(source, encoding="utf-8")
            return run_script(folder / "code.py", caller.dispatcher, entry=entry, chain=caller.chain, kwargs=kwargs,
                              shown="Python code")
        except (ManifestError, UnicodeError) as e:         # UnicodeError: text that cannot be saved (a lone surrogate)
            raise Failed(str(e), "invalid") from None
        finally:
            shutil.rmtree(folder, ignore_errors=True)

    @capability("scripts", label="list the scripts")
    def list(self, caller: Caller) -> list[dict]:
        """Every script there is to run: {name, tree, path, functions, doc, error}
        for each .py file and each folder in the scripts folders, the workspace's
        first. 'functions' are the entries it offers, 'doc' is the first line of
        its docstring, and 'error' says why it can't be run ("" when it can); a
        folder script also lists its 'files', from the scripts folder (<name>/main.py first).
        'pre_approve' is what it asks to be always allowed, 'unapproved' what of that is not yet."""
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
                    entry |= {"functions": list(sm.functions), "doc": (sm.doc.splitlines() or [""])[0],
                              "pre_approve": {k: list(v) for k, v in sm.pre_approve.items()},
                              "unapproved": {k: list(v) for k, v in security.unapproved(sm.pre_approve).items()}}
                    if file.is_dir():
                        entry["files"] = list(sm.files)
                    report = validator.validate({rel: sm.root / rel for rel in sm.files})
                    if not report.ok:
                        raise ManifestError(f"{file}: refused by the validator: " + "; ".join(map(str, report.errors)))
                except ManifestError as e:
                    entry["error"] = str(e)
                out.append(entry)
        return out
