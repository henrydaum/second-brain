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
from typing import Any

from kernel.sdk import Failed

ROOT_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Tree:
    name: str          # "workspace" | "installed" | "bundled"
    path: Path


ROOTS = ("plugins", "scripts")
WINDOWS = os.name == "nt"
FOLD_CASE = WINDOWS or sys.platform == "darwin"    # the disk ignores case, so a second spelling names the same file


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
    return [tree.path / root for tree in TREES]


def tree(name: str) -> Tree:
    for t in TREES:
        if t.name == name:
            return t
    raise KeyError(f"no tree named {name!r}")


def tree_of(path: str | Path) -> str:
    """The name of the tree a path is in, or "elsewhere". The kernel uses this to
    decide how to treat a file (e.g. workspace code is always boxed). The path is
    judged as written, without following symlinks — what trust decisions need, so a
    link in the workspace pointing at bundled code still counts as the workspace's."""
    p = Path(os.path.abspath(path))
    return next((t.name for t in TREES if p.is_relative_to(t.path)), "elsewhere")


def ensure_layout() -> None:
    """Create the data folder's directories. Never touches the checkout except
    bundled/<root>, which is part of the repo."""
    for d in (DATA_DIR, LOGS, TEMP):
        d.mkdir(parents=True, exist_ok=True)
    for t in TREES:
        for r in ROOTS:
            (t.path / r).mkdir(parents=True, exist_ok=True)


# --- the paths a call names ------------------------------------------------------------

def resolve(path: Any, base: Path | None = None, link: bool = False) -> Path:
    """The real path a plugin's path points at: '~' expanded, relative paths
    taken from 'base' (default: the agent workspace — never the box's working
    folder), and symlinks followed, so what the policy judges is what the act
    touches. link=True keeps the last part unresolved, for acts on a link
    itself (delete it, move it)."""
    if not isinstance(path, str) or not path or "\x00" in path:
        raise Failed(f"{path!r} is not a path", "invalid_argument")
    if WINDOWS and path.startswith("\\\\?\\"):   # Windows: the '\\?\' spelling names the same file; judge the plain one
        path = "\\\\" + path[8:] if path[4:8].upper() == "UNC\\" else path[4:]
    p = Path(os.path.expanduser(path))
    if not p.is_absolute():
        p = (base or WORKSPACE.path) / p
    p = Path(os.path.normpath(p))
    if link:
        if WINDOWS and p.name[-1:] in ". ":      # Windows drops a trailing dot or space: a second spelling of any name
            raise Failed(f"{path!r} ends in a dot or a space", "invalid_argument")
        if WINDOWS and os.path.lexists(p) and not (os.path.islink(p) or os.path.isjunction(p)):
            return Path(os.path.realpath(p))              # a short name (SETTIN~1.JSO) is judged by its real name
        return Path(os.path.realpath(p.parent)) / p.name
    return Path(os.path.realpath(p))


def protected(p: Path, follow: bool = True, writing: bool = False) -> str:
    """Why the kernel keeps this path to itself, or "" — by real path, folded
    (a Mac's disk ignores case). Its own records (settings.json, installed.json
    and their temp files) are never read or written through the SDK; the app's
    code, the data folder itself, its logs, the installed plugins and the
    uninstall copies are never written ('writing'), nor is a folder that holds
    the code or the data: deleting it takes them with it. The rest of the data folder
    is a folder like any other. follow=False judges a link itself."""
    def low(q: Path) -> Path:
        return Path(str(q).casefold())
    real = Path(os.path.realpath(p)) if follow else Path(os.path.realpath(p.parent)) / p.name
    target, data = low(real), low(Path(os.path.realpath(DATA_DIR)))
    if target.parent == data and target.suffix in (".json", ".tmp"):
        return "it is one of the kernel's own records"
    own = (ROOT_DIR, LOGS, INSTALLED.path, DATA_DIR / "uninstall")
    if writing and (target == data or any(target.is_relative_to(low(place)) for place in own)):
        return "it belongs to Second Brain itself"
    if writing and any(target in low(place).parents for place in (ROOT_DIR, data)):
        return "it holds Second Brain's own files"
    return ""


def holds_records(folder: Path) -> bool:
    """Whether the kernel's own records are somewhere under this folder: the data folder, or one above it."""
    return Path(os.path.realpath(DATA_DIR).casefold()).is_relative_to(os.path.realpath(folder).casefold())
