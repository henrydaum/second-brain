"""Find plugin files and read their manifests.

A plugin is a *.py file directly inside <tree>/plugins/, or a folder there
holding plugin.py (its helpers live beside it in the folder). Trees are searched most specific first and
the first plugin with a given name wins; a shadowed one is reported, not loaded. That holds for a broken
file too: a broken draft named like a plugin in a less specific tree (workspace/plugins/notes.py over the
bundled notes) hides that plugin, so the breakage shows instead of the shipped copy quietly taking over.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from floor import kinds, syscalls, validator
from secondbrain import manifest
from secondbrain.manifest import Manifest, ManifestError


@dataclass
class Discovery:
    plugins: dict[str, Manifest] = field(default_factory=dict)
    shadowed: list[tuple[Manifest, Manifest]] = field(default_factory=list)   # (loser, winner)
    errors: list[ManifestError] = field(default_factory=list)
    broken: dict[Path, str] = field(default_factory=dict)          # file or folder -> why it is not a loadable plugin
    warnings: dict[str, list[str]] = field(default_factory=dict)   # plugin name -> validator warnings
    trusted: dict[str, bool] = field(default_factory=dict)         # plugin name -> the validator trusts its code
    hidden: dict[str, Manifest] = field(default_factory=dict)      # plugin name -> a good plugin a broken file of that name hides

    def providers(self) -> dict[str, list[str]]:
        """capability -> names of the plugins that provide it (more than one = a conflict
        the plugin manager must resolve: only one provider of a capability can be active)."""
        out: dict[str, list[str]] = {}
        for m in self.plugins.values():
            for cap in m.provides:
                out.setdefault(cap, []).append(m.name)
        return out


def discover(plugin_dirs: list[Path]) -> Discovery:
    found = Discovery()
    broken_in: dict[str, int] = {}                     # a broken file's name -> the first tree it is in (0 = most specific)
    for rank, folder in enumerate(plugin_dirs):
        if not folder.is_dir():
            continue
        candidates = [p for p in folder.glob("*.py")] + [d for d in folder.iterdir() if d.is_dir() and (d / manifest.ENTRY).is_file()]
        for path in sorted(candidates):
            if path.name.startswith(("_", ".")):
                continue
            try:
                m = manifest.read(path)
                taken = [cap for cap in m.provides if cap in syscalls.NAMES]
                if taken:
                    raise ManifestError(f"{path}: '{taken[0]}' is provided by the floor; a plugin cannot provide it")
                report = validator.validate({rel: m.root / rel for rel in m.files})
                if not report.ok:
                    raise ManifestError(f"{path}: refused by the validator: " + "; ".join(map(str, report.errors)))
            except ManifestError as e:
                found.errors.append(e)
                found.broken[path] = str(e)
                broken_in.setdefault(path.stem, rank)
                continue
            except OSError as e:                       # the file went away or changed while being read
                found.broken[path] = f"{path}: could not be read ({e})"
                broken_in.setdefault(path.stem, rank)
                continue
            if m.name in found.plugins:
                found.shadowed.append((m, found.plugins[m.name]))
            elif broken_in.get(m.name, rank) < rank:   # a broken file of that name in a more specific tree
                found.hidden.setdefault(m.name, m)
            else:
                found.plugins[m.name] = m
                found.trusted[m.name] = report.trusted
                if report.warnings:
                    found.warnings[m.name] = [str(w) for w in report.warnings]
    # Members are checked against the kinds every plugin found defines (and the
    # floor's), so a definer later in the folders or not running still counts.
    known = kinds.definitions(found.plugins.values())
    for name, m in list(found.plugins.items()):
        try:
            kinds.check(m, known)
        except ManifestError as e:
            found.errors.append(e)
            found.broken[m.path] = str(e)
            del found.plugins[name]
    return found
