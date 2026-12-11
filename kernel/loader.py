"""Load a plugin's (or script's) files into their own package, checking every byte.

The files become a synthetic package, box_<name>, so 'from .helper import x'
in a folder plugin finds its siblings and nothing else: no relative path climbs
out, and the package has no search path of its own, so only the files the
kernel listed can be imported as part of it. Each file's bytes are read once,
checked against the sha256 the kernel computed when it read the manifest, and
those same bytes are executed — a file edited after it was checked is refused.

Used by the process box (kernel/sandbox.py) and by inline boxes in the kernel,
so both load code the same way.
"""
from __future__ import annotations

import hashlib
import importlib.abc
import importlib.machinery
import importlib.util
import sys
import threading
from pathlib import Path
from types import ModuleType

PREFIX = "box_"


class StaleSource(ImportError):
    """A file's bytes are not the bytes the kernel checked."""


class _Package:
    def __init__(self, root: Path, files: dict[str, str]):
        self.root = root
        self.modules: dict[str, tuple[Path, str, bool]] = {}     # dotted -> (path, sha256, is_package)
        self.dirs: set[str] = set()
        for rel, sha in files.items():
            parts = Path(rel).with_suffix("").parts
            is_pkg = parts[-1] == "__init__"
            dotted = ".".join(parts[:-1] if is_pkg else parts)
            self.modules[dotted] = (root / rel, sha, is_pkg)
            mod_parts = dotted.split(".")
            for i in range(1, len(mod_parts)):                   # the folders above it
                self.dirs.add(".".join(mod_parts[:i]))


class _Finder(importlib.abc.MetaPathFinder):
    packages: dict[str, _Package] = {}

    def find_spec(self, fullname, path=None, target=None):
        top, _, rest = fullname.partition(".")
        pkg = self.packages.get(top)
        if pkg is None or not rest:
            return None
        if rest in pkg.modules:
            file, sha, is_pkg = pkg.modules[rest]
            spec = importlib.util.spec_from_loader(fullname, _Loader(file, sha), origin=str(file), is_package=is_pkg)
            spec.has_location = True
            if is_pkg:
                spec.submodule_search_locations = []
            return spec
        if rest in pkg.dirs:                                     # a folder with no __init__.py
            spec = importlib.machinery.ModuleSpec(fullname, _Loader(None, ""), is_package=True)
            spec.submodule_search_locations = []
            return spec
        return None


class _Loader(importlib.abc.Loader):
    def __init__(self, path: Path | None, sha: str):
        self.path, self.sha = path, sha

    def create_module(self, spec):
        return None

    def exec_module(self, module: ModuleType) -> None:
        if self.path is None:
            return
        data = self.path.read_bytes()
        if hashlib.sha256(data).hexdigest() != self.sha:
            raise StaleSource(f"{self.path.name} changed after the kernel checked it; it was not loaded")
        module.__file__ = str(self.path)
        exec(compile(data, str(self.path), "exec"), module.__dict__)


_finder = _Finder()
_lock = threading.Lock()


def load(package: str, root: str | Path, files: dict[str, str], entry: str) -> ModuleType:
    """Register package 'package' over 'files' (relative path -> sha256) under
    'root' and import 'entry'. Returns the entry module."""
    if not (package.startswith(PREFIX) or package == "scripts") or "." in package:      # scripts: a script's own process
        raise ValueError(f"package name must look like '{PREFIX}name', got {package!r}")
    with _lock:
        if _finder not in sys.meta_path:
            sys.meta_path.insert(0, _finder)
        if package in sys.modules:
            raise ImportError(f"{package} is already loaded")
        _Finder.packages[package] = _Package(Path(root), files)
        spec = importlib.machinery.ModuleSpec(package, None, is_package=True)
        spec.submodule_search_locations = []
        module = importlib.util.module_from_spec(spec)
        sys.modules[package] = module
    dotted = ".".join(Path(entry).with_suffix("").parts)
    try:
        return importlib.import_module(f"{package}.{dotted}")
    except BaseException:
        unload(package)
        raise


def unload(package: str) -> None:
    """Forget every module of the package, so a reload starts clean."""
    with _lock:
        _Finder.packages.pop(package, None)
        for name in [n for n in sys.modules if n == package or n.startswith(package + ".")]:
            del sys.modules[name]
