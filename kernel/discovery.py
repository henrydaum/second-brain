"""Find the plugins in the folders, and read each as the kernel does before loading it.

A plugin is a *.py file directly inside <tree>/plugins/, or a folder there
holding plugin.py (its helpers live beside it in the folder). Each one becomes a
Record: what the kernel knows about it, from here on. The states (docs/KERNEL.md
§6): PENDING, LOADING, ACTIVE, UNLOADING, FAILED (left alone until the file
changes), DISPOSED (file gone).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING

from kernel import manifest, paths, syscalls, validator
from kernel.manifest import Manifest, ManifestError

if TYPE_CHECKING:
    from kernel.boxes import Box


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

    def same_code(self, other: "Record") -> bool:
        return self.path == other.path and (self.manifest.digest if self.manifest else self.error) == \
            (other.manifest.digest if other.manifest else other.error)


def discover() -> list[Record]:
    """Every plugin in the folders: the most specific tree's first, and there the good ones first, by path."""
    found = []
    for tree in paths.TREES:
        folder = tree.path / "plugins"
        if folder.is_dir():
            candidates = [*folder.glob("*.py"), *(d for d in folder.iterdir() if (d / manifest.ENTRY).is_file())]
            records = [_read(path, tree.name) for path in candidates if not path.name.startswith(("_", "."))]
            found += sorted(records, key=lambda r: (r.manifest is None, r.path))
    return found


def _read(path: Path, tree: str) -> Record:
    """One plugin's record: a file that is not a loadable plugin is FAILED, under the file's name, saying why."""
    try:
        m = manifest.read(path)
        for cap in m.provides:
            if cap in syscalls.NAMES:
                raise ManifestError(f"{path}: '{cap}' is provided by the kernel; a plugin cannot provide it")
        report = validator.validate({rel: m.root / rel for rel in m.files})
        if not report.ok:
            raise ManifestError(f"{path}: refused by the validator: " + "; ".join(map(str, report.errors)))
        return Record(m.name, path, tree, m, trusted=report.trusted or tree == "bundled")
    except (ManifestError, OSError) as e:              # OSError: the file went away or changed while being read
        why = str(e) if isinstance(e, ManifestError) else f"{path}: could not be read ({e})"
        return Record(path.stem, path, tree, None, state=State.FAILED, error=why)
