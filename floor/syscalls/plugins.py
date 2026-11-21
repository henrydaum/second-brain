"""plugins — what is installed, what is running, and checking a plugin's code."""
from __future__ import annotations

from typing import Any

from floor import discovery, paths, validator
from floor import rules
from floor.syscalls import Caller, resolve_path
from floor.syscalls.fs import _protected
from secondbrain import manifest
from secondbrain.manifest import ManifestError
from secondbrain.sdk import Failed


class Plugins:
    name = "plugins"
    rules = {"load": rules.asks("Load a plugin"), "unload": rules.asks("Unload a plugin")}   # plugin manager: to be judged like running code

    def list(self, caller: Caller) -> list[dict]:
        """Every plugin found in the three trees, and whether it is running."""
        found = discovery.discover(paths.dirs("plugins"))
        running = caller.dispatcher.boxes
        out = []
        for m in found.plugins.values():
            located = paths.locate(m.path, resolve=False)
            box = running.get(m.name)
            out.append({"name": m.name, "description": m.description, "provides": list(m.provides),
                        "requires": list(m.requires), "tree": located.tree.name if located else "elsewhere",
                        "path": str(m.path), "running": bool(box and not box.dead),
                        "where": box.where if box and not box.dead else None})
        return out

    def describe(self, caller: Caller, name: str) -> dict:
        """One plugin's declarations and the methods it provides, with their parameters."""
        found = discovery.discover(paths.dirs("plugins"))
        m = found.plugins.get(name)
        if m is None:
            raise Failed(f"no plugin named '{name}'", "not_found")
        return _describe(m)

    def validate(self, caller: Caller, path: str) -> dict:
        """Check a plugin file or folder the way the floor will before loading it.
        Changes nothing. Relative paths are in the workspace's plugins folder."""
        target = resolve_path(path, base=paths.WORKSPACE.path / "plugins")
        if _protected(target):
            raise Failed(f"{path} is one of the floor's own records, not a plugin", "protected")
        try:
            m = manifest.read(target)
        except ManifestError as e:
            return {"ok": False, "errors": [str(e)], "warnings": []}
        report = validator.validate({rel: m.root / rel for rel in m.files})
        return {"ok": report.ok, "trusted": report.trusted, "verdict": report.render(),
                "errors": [str(f) for f in report.errors], "warnings": [str(f) for f in report.warnings],
                "needs_process": report.needs_process, **_describe(m)}

    def load(self, caller: Caller, name: str) -> None:
        raise Failed("loading plugins arrives with the plugin manager (checkpoints 3–5)", "unavailable")

    def unload(self, caller: Caller, name: str) -> None:
        raise Failed("unloading plugins arrives with the plugin manager (checkpoints 3–5)", "unavailable")


def _describe(m: manifest.Manifest) -> dict[str, Any]:
    return {
        "name": m.name, "description": m.description, "requires": list(m.requires),
        "provides": list(m.provides), "grants": list(m.grants), "pip": list(m.pip),
        "settings": m.settings, "files": list(m.files),
        "methods": [{"name": x.full_name, "doc": x.doc, "returns": x.returns,
                     "parameters": [{"name": p.name, "annotation": p.annotation, "default": p.default,
                                     "required": not p.has_default and not p.name.startswith("**")}
                                    for p in x.parameters]} for x in m.methods],
    }
