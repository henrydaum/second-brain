"""The registry: what the kernel knows about every plugin, one record per name (kernel/discovery.py).

It answers who provides a capability and who depends on a plugin, lives in
memory and is rebuilt from the plugin folders at every start. It never loads or
stops anything; only the lifecycle changes a record's state.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from kernel import discovery, installs, kinds, paths, syscalls
from kernel.discovery import Record, State
from kernel.manifest import ManifestError

DISABLED = "turned off; plugins.enable turns it on"


@dataclass
class Changes:
    added: list[str] = field(default_factory=list)
    changed: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)

    def __bool__(self) -> bool:
        return bool(self.added or self.changed or self.removed)


class Registry:
    def __init__(self) -> None:
        self.records: dict[str, Record] = {}
        self.found: list[Record] | None = None   # every plugin file the last scan found (the install sweep reads it)

    # --- reading the folders -----------------------------------------------------------
    def scan(self) -> dict[str, Record]:
        """What the plugin folders hold right now: one fresh record per plugin name. The most specific tree
        that has the name wins, and in that tree a good plugin. A broken draft hides a good plugin in a less
        specific tree, and says so: the breakage shows, instead of the shipped copy quietly taking over."""
        self.found = discovery.discover()
        off, fresh = installs.disabled(), {}
        for r in self.found:
            fresh.setdefault(r.name, r)
        # Members are checked against the kinds every plugin found defines (and the
        # kernel's), so a definer later in the folders or not running still counts.
        known = kinds.definitions(r.manifest for r in fresh.values() if r.manifest)
        for r in fresh.values():
            r.held = DISABLED if r.name in off else ""
            hidden = next((o for o in self.found if o.name == r.name and o.manifest), None)
            if r.manifest is None and hidden:
                r.error += (f"\nThis broken copy hides the {hidden.tree} plugin '{r.name}' ({hidden.path}), "
                            "which is not loaded until this copy is fixed or removed.")
            elif r.manifest:
                try:
                    kinds.check(r.manifest, known)
                except ManifestError as e:
                    r.manifest, r.state, r.error = None, State.FAILED, str(e)
        return fresh

    def diff(self, fresh: dict[str, Record]) -> Changes:
        """How the folders differ from what is registered."""
        changes = Changes()
        for name, record in fresh.items():
            old = self.records.get(name)
            if old is None:
                changes.added.append(name)
            elif not old.same_code(record):
                changes.changed.append(name)
        changes.removed = [name for name in self.records if name not in fresh]
        return changes

    def replaces(self, name: str, path: Path) -> list[str]:
        """A note for each plugin in a less specific tree that the one at 'path' runs instead of, for having its name."""
        order = [t.name for t in paths.TREES]
        mine = order.index(paths.tree_of(path)) if paths.tree_of(path) in order else -1        # a draft elsewhere: once it is moved in
        others = {r.path for r in self.found or () if r.name == name and r.manifest}
        if name in self.records:                       # the one running before a file just written is found
            others.add(self.records[name].path)
        return [f"runs instead of the {paths.tree_of(p)} plugin '{name}', because it has the same name (rename it if that is not meant)"
                for p in sorted(others - {path}) if paths.tree_of(p) in order[mine + 1:]]

    # --- the questions that order everything ----------------------------------------------
    def provider(self, capability: str) -> Record | None:
        """The ACTIVE plugin providing a capability, if any (not one whose box just died: the lifecycle hears soon)."""
        for record in self.records.values():
            if record.state is State.ACTIVE and capability in record.provides and not record.box.dead:
                return record
        return None

    def missing(self, record: Record) -> list[str]:
        """The capabilities a plugin requires that nothing ACTIVE provides (the kernel's own always are)."""
        return [cap for cap in record.requires if cap not in syscalls.NAMES and self.provider(cap) is None]

    def dependents(self, record: Record) -> list[Record]:
        """The running plugins that loaded against this one: they stop before it does."""
        return [r for r in self.records.values()
                if r.state in (State.ACTIVE, State.LOADING) and record.name in r.against.values()]

    def stops(self, name: str) -> list[str]:
        """The running plugins that stop when this one does: its dependents, theirs, and so on."""
        out: list[str] = []
        todo = [name]
        while todo:
            record = self.records.get(todo.pop())
            for d in self.dependents(record) if record else []:
                if d.name != name and d.name not in out:
                    out.append(d.name)
                    todo.append(d.name)
        return out

    def needs(self, name: str) -> list[str]:
        """The plugins the person turned off that must come on for this one to load, each after those it needs.
        A capability that a plugin still on could provide is left to it; of several off, the one ready() takes."""
        off, out, seen = installs.disabled(), [], {name}
        def walk(record: Record) -> None:
            for cap in self.missing(record):
                found = sorted((r for r in self.records.values() if cap in r.provides and r.manifest),
                               key=lambda r: (r.tree != "bundled", r.clashed, r.name))
                if found and not any((r.name not in off and r.state is not State.FAILED) or r.name in seen for r in found):
                    seen.add(found[0].name)
                    walk(found[0])
                    out.append(found[0].name)
        if name in self.records:
            walk(self.records[name])
        return out

    def stale(self) -> list[Record]:
        """ACTIVE plugins whose requirements are no longer met by the providers they loaded against."""
        out = []
        for record in self.records.values():
            if record.state is State.ACTIVE:
                for cap, name in record.against.items():
                    provider = self.provider(cap)
                    if provider is None or provider.name != name:
                        out.append(record)
                        break
        return out

    def ready(self) -> list[Record]:
        """PENDING plugins that can load now: the bundled first, one that lost a clash last, then by name."""
        return [r for _, r in sorted(self.records.items(), key=lambda i: (i[1].tree != "bundled", i[1].clashed, i[0]))
                if r.state is State.PENDING and not r.held and r.manifest and not self.missing(r)]

    def waiting(self, record: Record) -> str:
        """Why a PENDING plugin is not loading, in words."""
        if record.held:
            return record.held
        parts = []
        for cap in self.missing(record):
            owners = [r for r in self.records.values() if cap in r.provides]
            if not owners:
                parts.append(f"'{cap}' (no plugin provides it)")
            else:
                o = owners[0]
                parts.append(f"'{cap}' (provided by '{o.name}', which is {o.state.value})")
        return "waiting for " + ", ".join(parts) if parts else record.error

    def definitions(self, running=()) -> dict[str, dict]:
        """Every kind defined by a plugin on disk, or by the kernel (kernel/kinds.py);
        'running' are the manifests of the plugins on offer now, whose kinds stay theirs."""
        return kinds.definitions((r.manifest for r in self.records.values() if r.manifest), running)

    def describe(self, record: Record, installed: dict | None = None, off: list | None = None) -> dict:
        m = record.manifest
        box = record.box if record.box and not record.box.dead else None
        return {"name": record.name, "description": m.description if m else "", "state": record.state.value,
                "tree": record.tree, "trusted": record.trusted, "path": str(record.path), "provides": list(record.provides),
                "requires": list(record.requires), "running": record.state is State.ACTIVE,
                "kinds": list(m.kinds) if m else [],                             # the kinds it defines
                "members": {x.full_name: x.kind for x in m.methods if x.kind} if m else {},   # its methods that have a kind
                "notes": kinds.notes(m, self.definitions()) + self.replaces(record.name, record.path) if m else [],
                "policies": [p.method for p in m.policies] if m else [],       # the methods it has its own rules for
                "enabled": record.name not in (installs.disabled() if off is None else off),
                "where": box.where if box else None,
                "installed": bool((installed if installed is not None else installs.entries()).get(record.name, {}).get("installed")),
                "error": self.waiting(record) if record.state is State.PENDING else
                         f"still running the last good copy; {record.broken}" if record.broken and record.state is State.ACTIVE
                         else record.error}
