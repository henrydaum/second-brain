"""Where things live. The one place a path is spelled out.

ROOT_DIR is the checkout (code and bundled plugins; never written at run time).
DATA_DIR is everything mutable, never inside the checkout: the platform's
app-data folder, or $SECOND_BRAIN_DATA. Three *trees* hold extension code —
workspace (DATA_DIR/workspace, the agent's), installed (DATA_DIR/installed, the
plugin store's), bundled (ROOT_DIR/bundled) — each with the same *roots*
inside: plugins (scanned) and scripts (run by name). The most specific tree
wins, workspace > installed > bundled; everything reads TREES in that order.

Import the module, not the names ('from kernel import paths; paths.TEMP'):
relocate() rebinds them, and a copied name goes stale.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

ROOT_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Tree:
    name: str          # "workspace" | "installed" | "bundled"
    path: Path


ROOTS = ("plugins", "scripts")
FOLD_CASE = os.name == "nt" or sys.platform == "darwin"    # the disk ignores case, so a second spelling names the same file


def fold(p: Path) -> Path:
    """'p' as compared: case-folded where the disk ignores case."""
    return Path(str(p).casefold()) if FOLD_CASE else p


def default_data_dir() -> Path:
    def base(var: str, default: Path) -> Path:       # an empty or relative value is ignored, as the XDG spec says
        value = os.environ.get(var, "")
        return Path(value) if os.path.isabs(value) else default
    if sys.platform == "win32":
        return base("LOCALAPPDATA", Path.home() / "AppData" / "Local") / "Second Brain"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "Second Brain"
    return base("XDG_DATA_HOME", Path.home() / ".local" / "share") / "second-brain"


# Everything below is (re)bound by relocate(); see the rule above.
DATA_DIR: Path
LOGS: Path         # DATA_DIR/logs — log files
TEMP: Path         # DATA_DIR/temp — scratch files; safe to empty when nothing is running
STORAGE: Path      # DATA_DIR/storage — one folder per plugin that declares storage = True
WORKSPACE: Tree
INSTALLED: Tree
BUNDLED: Tree
TREES: tuple[Tree, ...]


def relocate(data_dir: str | Path | None = None, bundled: str | Path | None = None) -> None:
    """Point every path at a data folder (default: $SECOND_BRAIN_DATA or the platform folder).
    Tests call this with a temporary folder."""
    global DATA_DIR, LOGS, TEMP, STORAGE, WORKSPACE, INSTALLED, BUNDLED, TREES
    DATA_DIR = Path(data_dir or os.environ.get("SECOND_BRAIN_DATA") or default_data_dir()).resolve()
    LOGS = DATA_DIR / "logs"
    TEMP = DATA_DIR / "temp"
    STORAGE = DATA_DIR / "storage"
    WORKSPACE = Tree("workspace", DATA_DIR / "workspace")
    INSTALLED = Tree("installed", DATA_DIR / "installed")
    BUNDLED = Tree("bundled", Path(bundled).resolve() if bundled else ROOT_DIR / "bundled")
    TREES = (WORKSPACE, INSTALLED, BUNDLED)


relocate()


def use_workspace(folder: str | Path | None) -> bool:
    """Make 'folder' the active workspace — the tree the agent writes and the
    watcher watches (None: the default, DATA_DIR/workspace). Says whether it changed."""
    global WORKSPACE, TREES
    path = Path(folder).expanduser().resolve() if folder else DATA_DIR / "workspace"
    if path == WORKSPACE.path:
        return False
    for own in (DATA_DIR, ROOT_DIR):                 # the workspace is written freely: keep Second Brain's own out of it
        p, o = fold(path), fold(own)
        if path != DATA_DIR / "workspace" and (p == o or o in p.parents or p in o.parents):
            raise OSError(f"{path} would put Second Brain's own files ({own}) inside the workspace")
    for r in ROOTS:                                  # first: a folder that can't be made leaves the workspace as it was
        (path / r).mkdir(parents=True, exist_ok=True)
    WORKSPACE = Tree("workspace", path)
    TREES = (WORKSPACE, INSTALLED, BUNDLED)
    return True


def dirs(root: str) -> list[Path]:
    """<tree>/<root> for every tree, most specific first."""
    _check_root(root)
    return [tree.path / root for tree in TREES]


def tree(name: str) -> Tree:
    for t in TREES:
        if t.name == name:
            return t
    raise KeyError(f"no tree named {name!r}")


class Located(NamedTuple):
    tree: Tree
    root: str | None   # None if the path is in a tree but not under a known root
    rel: Path          # the rest of the path, below the root (or the tree)


def locate(path: str | Path, resolve: bool = True) -> Located | None:
    """Which tree and root a path is in, or None if it is in no tree.
    The kernel uses this to decide how to treat a file (e.g. workspace code is
    always boxed). resolve=False judges the path as written, without following
    symlinks — what trust decisions need, so a link in the workspace pointing at
    bundled code still counts as the workspace's."""
    p = Path(path).resolve() if resolve else Path(os.path.abspath(path))
    for t in TREES:
        try:
            rel = p.relative_to(t.path)
        except ValueError:
            continue
        if rel.parts and rel.parts[0] in ROOTS:
            return Located(t, rel.parts[0], Path(*rel.parts[1:]))
        return Located(t, None, rel)
    return None


def ensure_layout() -> None:
    """Create the data folder's directories. Never touches the checkout except
    bundled/<root>, which is part of the repo."""
    for d in (DATA_DIR, LOGS, TEMP):
        d.mkdir(parents=True, exist_ok=True)
    for t in TREES:
        for r in ROOTS:
            (t.path / r).mkdir(parents=True, exist_ok=True)


def _check_root(root: str) -> None:
    if root not in ROOTS:
        raise KeyError(f"no root named {root!r}; roots are {ROOTS}")
