"""Installs: which plugins are installed, and what installing each one did.

A plugin in a folder is only found; it is installed once the kernel has put in
its pip packages, written its settings' defaults and run its on_install. The
record is installed.json in the data folder, one entry per plugin name:
{"tree", "path", "pip": {spec: True if this install put it there},
"settings": {key: default at install}, "uninstall_hook": bool, "installed": iso time}.

The lifecycle installs a plugin at its first load, reconciles it with its
manifest at every later one, and uninstalls when its files are gone. Nothing
is uninstalled on a guess (unsafe()); uninstalling removes only what an install
put there and nothing else still needs. docs/KERNEL.md §6.
"""
from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import logging
import os
import re
import shutil
import subprocess
import sys
import tomllib
from datetime import datetime, timezone
from pathlib import Path

from kernel import discovery, paths, security, store
from kernel.security import Ask, Chain
from kernel import manifest
from kernel.manifest import Manifest
from kernel.sdk import Failed

logger = logging.getLogger("kernel.installs")

RECORD = "installed"
DISABLED = "kernel.disabled"    # in settings.json: the plugins the person turned off (plugins.disable), by name
PIP_TIMEOUT = 900.0


def _run_pip(args: list[str]) -> tuple[int, str]:
    """Run pip: its exit code and its output."""
    try:
        done = subprocess.run(args, capture_output=True, text=True, timeout=PIP_TIMEOUT)
        return done.returncode, done.stdout + done.stderr
    except (OSError, subprocess.TimeoutExpired) as e:
        return 1, str(e)


PIP = _run_pip          # replaced by tests: they never run the real pip


# --- reading --------------------------------------------------------------------------
def entries() -> dict[str, dict]:
    return store.read(RECORD)


def entry(name: str) -> dict | None:
    return entries().get(name)


def _off(s: dict) -> list[str]:
    value = s.get(DISABLED)                     # a hand-edited value may be anything: only names count
    return [n for n in value if isinstance(n, str)] if isinstance(value, list) else []


def disabled() -> list[str]:
    """The plugins the person turned off: they stay unloaded at every start and through edits."""
    return _off(store.read("settings"))


def turn_off(name: str, off: bool) -> None:
    """Add a plugin to the list turned off, or take it out (the key goes with the last name)."""
    if (name in disabled()) is off:
        return
    def put(s: dict) -> None:
        left = sorted({*_off(s), name} if off else set(_off(s)) - {name})
        s.update({DISABLED: left}) if left else s.pop(DISABLED, None)
    store.update("settings", put)


def dist(spec: str) -> str:
    """The distribution a pip spec names, normalized: 'Foo_Bar[x]>=2' -> 'foo-bar'."""
    found = re.match(r"[A-Za-z0-9][A-Za-z0-9._-]*", spec.strip())
    return re.sub(r"[-_.]+", "-", found.group() if found else spec).lower()


def present(spec: str) -> bool:
    try:
        importlib.metadata.distribution(dist(spec))
        return True
    except importlib.metadata.PackageNotFoundError:
        return False


def kernel_needs() -> set[str]:
    """Distributions the kernel itself depends on: never uninstalled."""
    try:
        project = tomllib.loads((paths.ROOT_DIR / "pyproject.toml").read_text(encoding="utf-8")).get("project", {})
    except (OSError, ValueError):
        project = {}
    specs = [*project.get("dependencies", []), *sum(project.get("optional-dependencies", {}).values(), [])]
    return {"pip", "setuptools", "wheel"} | {dist(s) for s in specs}


# --- installing -------------------------------------------------------------------------
def prepare(m: Manifest, dispatcher, chain: Chain | None) -> dict[str, bool] | None:
    """Before a plugin's box starts: install it (pip, then settings) and answer its
    pip map for record(), or, if it is installed already, reconcile it and answer None.
    Raises Denied if pip needs a yes nobody gave, Failed if pip fails."""
    old = entry(m.name) or _renamed_from(m)
    if m.storage:                                    # made at install, or when an edit first declares it
        (paths.STORAGE / m.name).mkdir(parents=True, exist_ok=True)
    if old is not None:
        reconcile(m, old, dispatcher, chain)
        return None
    pip = add_pip(m, list(m.pip), dispatcher, chain)
    add_settings(m.name, m.defaults())
    return pip


def record(m: Manifest, pip: dict[str, bool]) -> dict:
    """After on_install ran: keep the uninstall copy and write the entry."""
    e = {"tree": _tree(m), "path": str(m.path), "pip": pip, "settings": m.defaults(),
         "uninstall_hook": keep_copy(m), "installed": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    store.update(RECORD, lambda d: d.__setitem__(m.name, e))
    logger.info("%s: installed", m.name)
    return e


def _renamed_from(m: Manifest) -> dict | None:
    """The entry of the plugin this file was before its 'name' changed, moved to the
    new name (settings and the uninstall copy with it); None if it is new."""
    old = next((n for n, e in entries().items() if e.get("path") == str(m.path) and n != m.name), None)
    if old is None:
        return None
    rename(old, m.name)
    return entry(m.name)


def rename(old: str, new: str) -> None:
    """Carry an installed plugin over to its new name: entry, settings, uninstall copy."""
    e = entry(old) or {}

    def move(s: dict) -> None:
        for k in e.get("settings", {}):
            if f"{old}.{k}" in s and f"{new}.{k}" not in s:
                s[f"{new}.{k}"] = s.pop(f"{old}.{k}")
    store.update("settings", move)
    if old in disabled():
        turn_off(new, True), turn_off(old, False)
    for a, b in ((_copy(old), _copy(new)), (paths.STORAGE / old, paths.STORAGE / new)):
        if a.is_dir() and not b.exists():
            store.replace(a, b)
    store.update(RECORD, lambda d: d.__setitem__(new, d.pop(old)) if old in d else None)
    logger.info("%s: renamed to %s; kept installed", old, new)


def add_pip(m: Manifest, specs: list[str], dispatcher, chain: Chain | None) -> dict[str, bool]:
    """Install the specs the interpreter lacks, after one approval question:
    {spec: whether this install put it there}."""
    missing = [s for s in specs if not present(s)]
    if missing:
        chain = chain or Chain("kernel")
        dispatcher.policy.check(chain, dispatcher.caller(chain).key, f"install Python packages for {m.name}",
                                Ask(f"Install Python packages for '{m.name}'", ", ".join(missing)),   # "always" covers the act
                                key="pip", label=f"install Python packages for '{m.name}'")
        code, out = PIP([sys.executable, "-m", "pip", "install", *missing])
        importlib.invalidate_caches()
        if code:
            tail = "\n".join(out.strip().splitlines()[-5:])
            raise Failed(f"pip could not install {', '.join(missing)} for '{m.name}':\n{tail}", "pip_failed")
        logger.info("%s: pip installed %s", m.name, ", ".join(missing))
    return {s: s in missing for s in specs}


def add_settings(name: str, defaults: dict) -> None:
    """Store each default unless a value is stored already (the person's value stays)."""
    stored = store.read("settings")
    if any(f"{name}.{k}" not in stored for k in defaults):
        store.update("settings", lambda s: [s.setdefault(f"{name}.{k}", d) for k, d in defaults.items()])


def reconcile(m: Manifest, old: dict, dispatcher, chain: Chain | None) -> None:
    """Bring an installed plugin's entry in line with its edited manifest. on_install does not run again."""
    old_pip, old_settings = old.get("pip", {}), old.get("settings", {})
    ours = {dist(s): v for s, v in old_pip.items()}           # 'six>=1.0' edited to 'six>=1.1' is the same package
    pip = {s: ours[dist(s)] for s in m.pip if dist(s) in ours and present(s)}
    new = [s for s in m.pip if s not in pip]                  # new, or gone missing since
    if new:
        pip.update({s: v or ours.get(dist(s), False) for s, v in add_pip(m, new, dispatcher, chain).items()})
    defaults = m.defaults()
    add_settings(m.name, {k: d for k, d in defaults.items() if k not in old_settings})
    moved = {k: d for k, d in defaults.items() if k in old_settings and old_settings[k] != d}
    if moved:
        def follow(s: dict) -> None:
            for k, d in moved.items():                      # only values the person left at the old default
                if s.get(f"{m.name}.{k}", old_settings[k]) == old_settings[k]:
                    s[f"{m.name}.{k}"] = d
        store.update("settings", follow)
    e = {**old, "tree": _tree(m), "path": str(m.path), "pip": pip, "settings": defaults, "uninstall_hook": keep_copy(m)}
    if e != old:
        store.update(RECORD, lambda d: d.__setitem__(m.name, e))
        logger.info("%s: install record updated", m.name)
    remove_settings(m.name, [k for k in old_settings if k not in defaults], m.path)
    remove_pip(m.name, [s for s, v in old_pip.items() if v and dist(s) not in {dist(t) for t in m.pip}])


def keep_copy(m: Manifest) -> bool:
    """Keep the plugin's files for its on_uninstall (which runs after they are gone)."""
    dest = _copy(m.name)
    if "on_uninstall" not in m.hooks:
        shutil.rmtree(dest, ignore_errors=True)
        return False
    if _copied(dest) == m.files:
        return True
    tmp = dest.with_name(f".{m.name}.tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    for rel in m.files:
        (tmp / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(m.root / rel, tmp / rel)
    shutil.rmtree(dest, ignore_errors=True)
    if dest.exists():                            # not cleared: retrying cannot help; fail at once, saying so
        tmp.rename(dest)
    else:
        store.replace(tmp, dest)
    return True


def moved(m: Manifest) -> None:
    """The plugin now lives somewhere else (a same-named copy in another tree took over)."""
    old = entry(m.name)
    if old is not None and old.get("path") != str(m.path):
        store.update(RECORD, lambda d: d[m.name].update(tree=_tree(m), path=str(m.path)))


# --- uninstalling ---------------------------------------------------------------------------
def uninstall(name: str, dispatcher) -> bool:
    """Undo an install (the caller has unloaded the plugin): on_uninstall, settings,
    pip, the copy, the entry and its place on the disabled list. Each step is best-effort. False if not installed."""
    e = entry(name)
    if e is None:
        return False
    if e.get("uninstall_hook"):
        try:
            run_uninstall_hook(name, e, dispatcher)
        except Exception as ex:  # noqa: BLE001 — cleanup carries on
            logger.warning("%s: on_uninstall: %s", name, ex)
    for step in (lambda: remove_settings(name, list(e.get("settings", {})), Path(e.get("path", ""))),
                 lambda: remove_pip(name, [s for s, ours in e.get("pip", {}).items() if ours]),
                 lambda: shutil.rmtree(_copy(name), ignore_errors=True),
                 lambda: any(o.storage for o in same_named(name, Path(e.get("path", ""))))    # a copy in another tree keeps it
                 or shutil.rmtree(paths.STORAGE / name, ignore_errors=True),
                 lambda: turn_off(name, False),
                 lambda: store.update(RECORD, lambda d: d.pop(name, None))):
        try:
            step()
        except Exception:  # noqa: BLE001
            logger.exception("%s: while uninstalling", name)
    logger.info("%s: uninstalled", name)
    return True


def run_uninstall_hook(name: str, e: dict, dispatcher) -> None:
    """on_uninstall in a fresh process box on the kernel's chain, from the copy
    (or the plugin's own files, if still there); on_load is not run."""
    from kernel.boxes import LOAD_TIMEOUT, LOAD_TIMEOUT_MAX, ProcessBox, _where
    from kernel.syscalls.config import values
    copy = _copy(name)
    from_copy = copy.is_dir()                   # the copy is the code that was approved when it loaded
    if from_copy:
        m = manifest.read(copy if (copy / manifest.ENTRY).is_file() else next(copy.glob("*.py")))
    else:
        m = manifest.read(Path(e["path"]))
    if "on_uninstall" not in m.hooks:
        return
    if name in dispatcher.boxes:
        raise Failed(f"not run: a box named '{name}' is running", "busy", True)
    tree, _, report = _where(name, m.root, m.files)
    chain = Chain("kernel")
    if not from_copy:                           # code nobody approved to load: judge it like any code
        dispatcher.policy.check(chain, dispatcher.caller(chain).key, f"run {name}'s on_uninstall",
                                security.code(name, tree, report), label=f"run the on_uninstall of '{name}'")
    box = ProcessBox(name, dispatcher, tree=tree, root=m.root, files=m.files, entry=m.entry, class_name=m.class_name,
                     methods=tuple(x.full_name for x in m.methods), provides=m.provides, grants=m.grants, declared=m.settings, report=report,
                     settings=values(name, m.settings), memory_mb=m.memory_mb)
    box.manifest = m
    dispatcher.enlist(box)
    try:
        box.start()
        box.call("on_uninstall", chain=chain, timeout=max(LOAD_TIMEOUT, min(m.timeout or 0, LOAD_TIMEOUT_MAX)))
    finally:
        box.stop(unload=False)


def remove_settings(name: str, keys: list[str], path: Path) -> None:
    """Remove '<name>.<key>' unless another plugin of that name (another tree) still declares it."""
    if not keys:
        return
    keep = {k for o in same_named(name, path) for k in o.settings}
    drop = [f"{name}.{k}" for k in keys if k not in keep]
    if drop and any(k in store.read("settings") for k in drop):
        store.update("settings", lambda s: [s.pop(k, None) for k in drop])


def remove_pip(name: str, specs: list[str]) -> None:
    """pip uninstall what we installed, unless another entry still declares it or the kernel needs it."""
    keep = kernel_needs() | {dist(s) for n, e in entries().items() if n != name for s in e.get("pip", {})}
    drop = sorted({dist(s) for s in specs} - keep)
    if drop:
        code, out = PIP([sys.executable, "-m", "pip", "uninstall", "-y", *drop])
        importlib.invalidate_caches()
        if code:
            logger.warning("%s: pip could not uninstall %s: %s", name, ", ".join(drop), out.strip()[-300:])
        else:
            logger.info("%s: pip uninstalled %s", name, ", ".join(drop))


def same_named(name: str, path: Path) -> list[Manifest]:
    """The discovered plugins called 'name' other than the one at 'path', shadowed ones included."""
    found = discovery.discover(paths.dirs("plugins"))
    ms = list(found.plugins.values()) + [loser for loser, _ in found.shadowed]
    return [m for m in ms if m.name == name and m.path != path]


# --- when the files are gone -----------------------------------------------------------------
def unsafe(name: str, e: dict, found: discovery.Discovery | None) -> str:
    """Why an entry whose plugin was not found must NOT be uninstalled ('' = it may be).
    A false positive loses the person's settings, so anything doubtful keeps it."""
    try:
        folder = paths.tree(e.get("tree", "")).path / "plugins"
    except KeyError:
        return f"it was installed from an unknown tree ({e.get('tree')!r})"
    path = Path(e.get("path", ""))
    try:
        os.listdir(folder)
    except OSError as ex:
        return f"its plugin folder {folder} is missing or unreadable ({ex.strerror or ex})"
    if folder not in path.parents:
        return f"{path} is not in the {e.get('tree')} plugin folder {folder} (was the workspace moved?)"
    if found is None:
        return "the plugin folders were not read"
    broken = [p for p in found.broken if p.parent == folder]
    if broken:
        return f"{len(broken)} plugin file(s) in {folder} could not be read as plugins; one may be this one"
    if os.path.lexists(path):
        other = next((m for m in found.plugins.values() if m.path == path), None)
        if other is None or other.name == name:
            return f"{path} is still there"
    return ""


def _tree(m: Manifest) -> str:
    located = paths.locate(m.path, resolve=False)
    return located.tree.name if located else "elsewhere"


def _copy(name: str) -> Path:
    return paths.DATA_DIR / "uninstall" / name


def _copied(folder: Path) -> dict[str, str]:
    if not folder.is_dir():
        return {}
    return {p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in folder.rglob("*") if p.is_file()}
