import functools
import importlib
import logging
import os
import sys
import tempfile
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kernel import installs, log, manifest, paths, store, validator  # noqa: E402

BUNDLED = paths.ROOT_DIR / "bundled" / "plugins"

# Most plugin tests start the real bundled plugins, each time in a kernel of their own. Their code does not change
# during a run, so each worker reads and checks a bundled plugin once. Any other plugin is read as always.
_read, _validate = manifest.read, validator.validate
_read_bundled, _validate_bundled = functools.cache(_read), functools.cache(lambda files: _validate(dict(files)))
manifest.read = lambda path: (_read_bundled if Path(path).parent == BUNDLED else _read)(Path(path))
validator.validate = lambda files: _validate_bundled(tuple(files.items())) \
    if all(isinstance(f, bytes) or f.is_relative_to(BUNDLED) for f in files.values()) else _validate(files)


def only(*names):
    """Leave every bundled plugin off but these and what they require. Call it before the lifecycle starts: a kernel
    with three plugins starts several times faster than one with all of them (test_every_bundled_plugin_loads)."""
    found = {m.name: m for m in (manifest.read(f) for f in BUNDLED.iterdir() if (f / manifest.ENTRY).is_file())}
    provider = {cap: m.name for m in found.values() for cap in m.provides}
    wanted, todo = set(), list(names)
    while todo:
        if (name := todo.pop()) not in wanted:
            wanted.add(name)
            todo += [provider[cap] for cap in found[name].requires]
    store.update("settings", lambda s: s.update({installs.DISABLED: sorted(set(found) - wanted)}))


def _symlinks_work() -> bool:
    """Windows lets an account make symlinks only with Developer Mode on, or as an administrator."""
    with tempfile.TemporaryDirectory() as d:
        try:
            os.symlink(d, os.path.join(d, "link"))
            return True
        except OSError:
            return False


SYMLINKS = _symlinks_work()
needs_symlinks = pytest.mark.skipif(not SYMLINKS, reason="this account may not make symlinks (Windows without Developer Mode)")


@pytest.fixture(autouse=True)
def data_dir(tmp_path):
    """Every test gets its own data folder and bundled tree; nothing touches the real ones."""
    paths.relocate(tmp_path / "data", bundled=tmp_path / "bundled")
    yield paths.DATA_DIR
    paths.relocate()


@pytest.fixture
def logfile(data_dir):
    """Logging into this test's own log file; read it back with log_lines()."""
    path = log.setup(level=logging.DEBUG, console=False)
    yield path
    logging.getLogger().setLevel(logging.WARNING)


def log_lines(path, prefix=""):
    """The log file's lines from the logger name on ('plugin.hello: Hello'), optionally filtered."""
    for h in logging.getLogger().handlers:
        h.flush()
    out = []
    for line in path.read_text().splitlines():
        rest = line.split(" ", 3)[3] if line.count(" ") >= 3 else line
        rest = rest.lstrip()
        if rest.startswith(prefix):
            out.append(rest)
    return out


def bundled_module(plugin, module):
    """One of a bundled plugin's own files ("agent", "compose"), with the files beside it in reach, as its box has it."""
    package = types.ModuleType(f"bundled_{plugin}")
    package.__path__ = [str(Path(__file__).resolve().parent.parent / "bundled" / "plugins" / plugin)]
    sys.modules[package.__name__] = package
    return importlib.import_module(f"{package.__name__}.{module}")
