import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from floor import paths  # noqa: E402


@pytest.fixture(autouse=True)
def data_dir(tmp_path):
    """Every test gets its own data folder and bundled tree; nothing touches the real ones."""
    paths.relocate(tmp_path / "data", bundled=tmp_path / "bundled")
    yield paths.DATA_DIR
    paths.relocate()
