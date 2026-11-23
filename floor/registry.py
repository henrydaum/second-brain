"""The registry: what the floor knows about every plugin.

One record per plugin name: where it lives, its manifest (files and hashes,
provides, requires, settings, grants), its state, its box while it runs, its
last error, and — while ACTIVE — which plugin it loaded against for each
capability it requires. It answers the two questions that order loading and
unloading: who provides a capability, and who depends on a plugin.

It lives in memory and is rebuilt from the plugin folders at every start: the
folders are the truth. The registry never loads or stops anything; only the
lifecycle (floor/lifecycle.py) changes a record's state.

States, after Cordis:

  PENDING    known, not running: waiting for a requirement, for the user's
             approval to run its code, or held back (on request, or because
             it says autoload = False)
  LOADING    its box is starting and on_load is running
  ACTIVE     callable; its capabilities are in the SDK
  UNLOADING  withdrawn; calls in flight finish, on_unload runs, the box stops
  FAILED     the file is not a loadable plugin, or its last load failed; left
             alone until the file changes or someone asks to load it again
  DISPOSED   the file is gone; the record is dropped
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING

from floor import discovery, kinds, paths, policy, store, syscalls
from secondbrain.manifest import Manifest

if TYPE_CHECKING:
    from floor.boxes import Box

NOT_AUTOLOADED = "not loaded at startup (it says autoload = False); load it with plugins.load"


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
        fresh = {name: Record(name, m.path, _tree(m.path), m, trusted=found.trusted.get(name, False) or _tree(m.path) == "bundled",
                              held="" if m.autoload else NOT_AUTOLOADED)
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

    # --- the questions that order everything ----------------------------------------------
    def provider(self, capability: str) -> Record | None:
        """The ACTIVE plugin providing a capability, if any."""
        for record in self.records.values():
            if record.state is State.ACTIVE and capability in record.provides:
                return record
        return None

    def missing(self, record: Record) -> list[str]:
        """The capabilities a plugin requires that nothing ACTIVE provides (the floor's own always are)."""
        return [cap for cap in record.requires if cap not in syscalls.NAMES and self.provider(cap) is None]

    def dependents(self, record: Record) -> list[Record]:
        """The running plugins that loaded against this one: they stop before it does."""
        return [r for r in self.records.values()
                if r.state in (State.ACTIVE, State.LOADING) and record.name in r.against.values()]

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
        """PENDING plugins that can load now, in name order."""
        return [r for _, r in sorted(self.records.items())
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
        """Every kind defined by a plugin on disk, or by the floor (floor/kinds.py);
        'running' are the manifests of the plugins on offer now, whose kinds stay theirs."""
        return kinds.definitions((r.manifest for r in self.records.values() if r.manifest), running)

    def describe(self, record: Record, installed: dict | None = None) -> dict:
        m = record.manifest
        box = record.box if record.box and not record.box.dead else None
        return {"name": record.name, "description": m.description if m else "", "state": record.state.value,
                "tree": record.tree, "trusted": record.trusted, "path": str(record.path), "provides": list(record.provides),
                "requires": list(record.requires), "running": record.state is State.ACTIVE,
                "kinds": list(m.kinds) if m else [],                             # the kinds it defines
                "members": {x.full_name: x.kind for x in m.methods if x.kind} if m else {},   # its methods that have a kind
                "notes": kinds.notes(m, self.definitions()) if m else [],
                "policies": [p.method for p in m.policies] if m else [],       # the methods it has its own rules for
                "autoload": m.autoload if m else True,
                "min_approval_mode": m.min_approval_mode if m else "",
                "where": box.where if box else None,
                "installed": record.name in (installed if installed is not None else store.read("installed")),
                "error": self.waiting(record) if record.state is State.PENDING else record.error}


def _tree(path: Path) -> str:
    located = paths.locate(path, resolve=False)
    return located.tree.name if located else "elsewhere"
