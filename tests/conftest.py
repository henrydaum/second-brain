import logging
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kernel import log, paths  # noqa: E402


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
