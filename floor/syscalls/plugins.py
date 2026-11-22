"""plugins — what is there, what state each plugin is in, loading and unloading
them, and checking a plugin's code. All free: whether a plugin's *code* may run
is judged when it loads (docs/POLICY.md §3), not here."""
from __future__ import annotations

from typing import Any

from floor import discovery, paths, validator
from floor.syscalls import Caller, resolve_path
from floor.syscalls.fs import _protected
from secondbrain import manifest
from secondbrain.manifest import ManifestError
from secondbrain.plugin import capability
from secondbrain.sdk import Failed


class Plugins:
    name = "plugins"

    @capability("plugins", label="list the plugins")
    def list(self, caller: Caller) -> list[dict]:
        """Every plugin found in the three trees, with its state (pending, loading,
        active, unloading, failed) and, if it is not running, why."""
        if caller.dispatcher.lifecycle is not None:
            return caller.dispatcher.lifecycle.list()
        found = discovery.discover(paths.dirs("plugins"))
        running = caller.dispatcher.boxes
        out = []
        for m in found.plugins.values():
            located = paths.locate(m.path, resolve=False)
            box = running.get(m.name)
            out.append({"name": m.name, "description": m.description, "provides": list(m.provides),
                        "requires": list(m.requires), "tree": located.tree.name if located else "elsewhere",
                        "path": str(m.path), "running": bool(box and not box.dead),
                        "state": "active" if box and not box.dead else "pending",
                        "where": box.where if box and not box.dead else None, "error": ""})
        return out

    @capability("plugins", label="describe a plugin")
    def describe(self, caller: Caller, name: str) -> dict:
        """One plugin's declarations and the methods it provides, with their parameters."""
        found = discovery.discover(paths.dirs("plugins"))
        m = found.plugins.get(name)
        if m is None:
            raise Failed(f"no plugin named '{name}'", "not_found")
        return _describe(m)

    @capability("plugins", label="check a plugin's code")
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

    @capability("plugins", label="load a plugin")
    def load(self, caller: Caller, name: str) -> dict:
        """Load a plugin that is pending or failed. Answers its entry from list()."""
        return self._order(caller, "load", name)

    @capability("plugins", label="unload a plugin")
    def unload(self, caller: Caller, name: str) -> dict:
        """Unload a plugin (the plugins that need it unload first). It stays
        unloaded until load() or until its file changes."""
        return self._order(caller, "unload", name)

    @capability("plugins", label="reload a plugin")
    def reload(self, caller: Caller, name: str) -> dict:
        """Unload and load a plugin again, with whatever depends on it."""
        return self._order(caller, "reload", name)

    @staticmethod
    def _order(caller: Caller, what: str, name: str) -> dict:
        life = caller.dispatcher.lifecycle
        if life is None:
            raise Failed("nothing here is managing plugins", "unavailable")
        if life.get(name) is None:
            raise Failed(f"no plugin named '{name}'", "not_found")
        # A plugin can't wait for its own stop (or for a stop it is in the middle of
        # causing): such an order is taken and carried out once the call returns.
        wait = life.can_wait(caller.chain.links, name, stops=what != "load")
        kwargs = {"wait": wait} if what == "unload" else {"wait": wait, "chain": caller.chain}
        done = getattr(life, what)(name, **kwargs)
        return done or {**life.registry.describe(life.get(name)), "scheduled": what}


def _policy_doc(m: manifest.Manifest, method: str) -> Any:
    """What the plugin's @policy for a method says of itself: its docstring, True if
    it has none, False if the method has no policy."""
    return next((p.doc or True for p in m.policies if p.method == method), False)


def _describe(m: manifest.Manifest) -> dict[str, Any]:
    return {
        "name": m.name, "description": m.description, "requires": list(m.requires),
        "provides": list(m.provides), "grants": list(m.grants), "pip": list(m.pip),
        "settings": m.settings, "files": list(m.files),
        "policies": [{"method": p.method, "doc": p.doc} for p in m.policies],    # its own rules for its methods
        "methods": [{"name": x.full_name, "label": x.label, "doc": x.doc, "returns": x.returns,
                     "policy": _policy_doc(m, x.full_name),
                     "parameters": [{"name": p.name, "annotation": p.annotation, "default": p.default,
                                     "required": not p.has_default and not p.name.startswith("**")}
                                    for p in x.parameters]} for x in m.methods],
    }
