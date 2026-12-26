"""The registry: what the kernel knows about every plugin.

One record per plugin name: where it lives, its manifest, its state, its box
while it runs, its last error and, while ACTIVE, which plugin it loaded against
for each capability it requires. It answers who provides a capability and who
depends on a plugin, lives in memory and is rebuilt from the plugin folders at
every start. It never loads or stops anything; only the lifecycle changes a
record's state. The states (docs/KERNEL.md §6): PENDING, LOADING, ACTIVE,
UNLOADING, FAILED (left alone until the file changes), DISPOSED (file gone).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING

from kernel import discovery, installs, kinds, paths, store, syscalls
from kernel.manifest import Manifest

if TYPE_CHECKING:
    from kernel.boxes import Box

DISABLED = "turned off; plugins.enable turns it on"


class State(str, Enum):
    PENDING = "pending"
    LOADING = "loading"
    ACTIVE = "active"
    UNLOADING = "unloading"
    FAILED = "failed"
    DISPOSED = "disposed"


@dataclass
class Record:
    name: str
    path: Path                              # the file, or the folder
    tree: str                               # "workspace" | "installed" | "bundled"
    manifest: Manifest | None = None        # None: the file could not be read as a plugin (see error)
    trusted: bool = False                   # the validator vouches for its code (everything it does goes through the SDK)
    state: State = State.PENDING
    box: "Box | None" = None
    error: str = ""                         # why it is FAILED, or why it is still PENDING
    held: str = ""                          # why it stays PENDING until asked to load ("unloaded on request", "needs your approval: ...")
    against: dict[str, str] = field(default_factory=dict)   # while ACTIVE: capability -> the provider it loaded against
    crashes: int = 0                        # times its box died while running, since it was last read
    clashed: bool = False                   # its last load lost a clash over a capability or kind: tried again, last, when a plugin stops
    broken: str = ""                        # while ACTIVE: why its file, saved since, does not read (the last good copy runs)

    @property
    def requires(self) -> tuple[str, ...]:
        return self.manifest.requires if self.manifest else ()

    @property
    def provides(self) -> tuple[str, ...]:
        return self.manifest.provides if self.manifest else ()

    @property
    def grants(self) -> tuple[str, ...]:
        return self.manifest.grants if self.manifest else ()

    def same_code(self, other: "Record") -> bool:
        return self.path == other.path and (self.manifest.digest if self.manifest else self.error) == \
            (other.manifest.digest if other.manifest else other.error)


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
        self.found: discovery.Discovery | None = None   # the last scan's discovery (the install sweep reads it)

    # --- reading the folders -----------------------------------------------------------
    def scan(self) -> dict[str, Record]:
        """What the plugin folders hold right now: one fresh record per plugin name,
        the most specific tree winning; a file that is not a loadable plugin gets a
        FAILED record under its file name, unless a good plugin in the same or a more
        specific tree has that name. A broken draft that hides a good plugin in a less
        specific tree says so: the good one is not loaded until the draft is fixed or removed."""
        found = self.found = discovery.discover(paths.dirs("plugins"))
        off = installs.disabled()
        fresh = {name: Record(name, m.path, _tree(m.path), m, trusted=found.trusted.get(name, False) or _tree(m.path) == "bundled",
                              held=DISABLED if name in off else "")
                 for name, m in found.plugins.items()}
        for path, why in found.broken.items():
            if path.stem in fresh:             # a good plugin of that name wins, or a broken file found first
                continue
            hidden = found.hidden.get(path.stem)
            if hidden:
                why += (f"\nThis broken copy hides the {_tree(hidden.path)} plugin '{path.stem}' ({hidden.path}), "
                        "which is not loaded until this copy is fixed or removed.")
            fresh[path.stem] = Record(path.stem, path, _tree(path), None, state=State.FAILED, error=why)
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
        mine = order.index(_tree(path)) if _tree(path) in order else -1        # a draft elsewhere: once it is moved in
        others = {m.path for m, _ in self.found.shadowed if m.name == name} if self.found else set()
        if name in self.records:                       # the one running before a file just written is found
            others.add(self.records[name].path)
        return [f"runs instead of the {_tree(p)} plugin '{name}', because it has the same name (rename it if that is not meant)"
                for p in sorted(others - {path}) if _tree(p) in order[mine + 1:]]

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


def _tree(path: Path) -> str:
    located = paths.locate(path, resolve=False)
    return located.tree.name if located else "elsewhere"
