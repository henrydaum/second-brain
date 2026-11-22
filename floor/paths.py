"""Where things live. The one place a path is spelled out.

Two places on disk:

  ROOT_DIR  the checkout: code and bundled plugins. Never written at run time.
  DATA_DIR  everything mutable. Never inside the checkout. Defaults to the
            platform app-data folder — ~/.local/share/second-brain on Linux,
            ~/Library/Application Support/Second Brain on macOS,
            %LOCALAPPDATA%/Second Brain on Windows — or $SECOND_BRAIN_DATA.

Three *trees* hold extension code, each with the same *roots* (folders) inside:

  tree        where                 who writes it
  workspace   DATA_DIR/workspace    the agent
  installed   DATA_DIR/installed    the plugin store
  bundled     ROOT_DIR/bundled      ships with the app

  root        what is in it
  plugins     one plugin per .py file, found by scanning; subfolders are helpers, not scanned
  scripts     .py files run by name, never scanned (same contract as the old Second Brain)

Precedence is workspace > installed > bundled: the most specific tree wins,
so the agent's draft overrides the package it is a draft of. Everything reads
TREES in that one order.

Rules that keep this file useful for the life of the project:
  * Import the module, not the names: 'from floor import paths; paths.TEMP'.
    relocate() rebinds the names (tests do this), and a copied name goes stale.
  * A new folder gets a name here before any code uses it.
  * A root is listed only if the floor itself routes files in it.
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
    writer: str        # who puts files here: "agent" | "store" | "app"


ROOTS = ("plugins", "scripts")


def default_data_dir() -> Path:
    if sys.platform == "win32":
        return Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local")) / "Second Brain"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "Second Brain"
    return Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")) / "second-brain"


# Everything below is (re)bound by relocate(); see the rule above.
DATA_DIR: Path
LOGS: Path         # DATA_DIR/logs — log files
TEMP: Path         # DATA_DIR/temp — scratch files; safe to empty when nothing is running
WORKSPACE: Tree
INSTALLED: Tree
BUNDLED: Tree
TREES: tuple[Tree, ...]


def relocate(data_dir: str | Path | None = None, bundled: str | Path | None = None) -> None:
    """Point every path at a data folder (default: $SECOND_BRAIN_DATA or the platform folder).
    Tests call this with a temporary folder."""
    global DATA_DIR, LOGS, TEMP, WORKSPACE, INSTALLED, BUNDLED, TREES
    DATA_DIR = Path(data_dir or os.environ.get("SECOND_BRAIN_DATA") or default_data_dir()).resolve()
    LOGS = DATA_DIR / "logs"
    TEMP = DATA_DIR / "temp"
    WORKSPACE = Tree("workspace", DATA_DIR / "workspace", "agent")
    INSTALLED = Tree("installed", DATA_DIR / "installed", "store")
    BUNDLED = Tree("bundled", Path(bundled).resolve() if bundled else ROOT_DIR / "bundled", "app")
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
        if path != DATA_DIR / "workspace" and (path == own or own in path.parents or path in own.parents):
            raise OSError(f"{path} would put Second Brain's own files ({own}) inside the workspace")
    WORKSPACE = Tree("workspace", path, "agent")
    TREES = (WORKSPACE, INSTALLED, BUNDLED)
    for r in ROOTS:
        (path / r).mkdir(parents=True, exist_ok=True)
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
    The floor uses this to decide how to treat a file (e.g. workspace code is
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
