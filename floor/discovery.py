"""Find plugin files and read their manifests.

A plugin is any *.py file directly inside <tree>/plugins/ (helpers go in
subfolders, which are not scanned). Trees are searched most specific first and
the first plugin with a given name wins; a shadowed one is reported, not loaded.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from floor import core
from secondbrain import manifest
from secondbrain.manifest import Manifest, ManifestError


@dataclass
class Discovery:
    plugins: dict[str, Manifest] = field(default_factory=dict)
    shadowed: list[tuple[Manifest, Manifest]] = field(default_factory=list)   # (loser, winner)
    errors: list[ManifestError] = field(default_factory=list)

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
    for folder in plugin_dirs:
        if not folder.is_dir():
            continue
        for path in sorted(folder.glob("*.py")):
            if path.name.startswith("_"):
                continue
            try:
                m = manifest.read(path)
            except ManifestError as e:
                found.errors.append(e)
                continue
            taken = [cap for cap in m.provides if cap in core.CAPABILITIES]
            if taken:
                found.errors.append(ManifestError(f"{path}: '{taken[0]}' is provided by the floor; a plugin cannot provide it"))
                continue
            if m.name in found.plugins:
                found.shadowed.append((m, found.plugins[m.name]))
            else:
                found.plugins[m.name] = m
    return found
