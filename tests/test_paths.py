"""paths.py: one table of where things live."""
import os
from pathlib import Path

import pytest

from floor import paths


def test_data_folder_is_never_inside_the_checkout():
    paths.relocate()
    assert paths.ROOT_DIR not in paths.DATA_DIR.parents and paths.DATA_DIR != paths.ROOT_DIR


def test_env_variable_overrides_the_data_folder(tmp_path, monkeypatch):
    monkeypatch.setenv("SECOND_BRAIN_DATA", str(tmp_path / "elsewhere"))
    paths.relocate()
    assert paths.DATA_DIR == (tmp_path / "elsewhere").resolve()
    assert paths.DATABASE == paths.DATA_DIR / "database.db"


def test_trees_in_precedence_order(data_dir):
    assert [t.name for t in paths.TREES] == ["workspace", "installed", "bundled"]
    assert [t.writer for t in paths.TREES] == ["agent", "store", "app"]
    assert paths.dirs("plugins") == [t.path / "plugins" for t in paths.TREES]
    with pytest.raises(KeyError, match="no root named 'tools'"):
        paths.dirs("tools")
    assert paths.tree("installed") is paths.INSTALLED


def test_locate(data_dir):
    f = paths.WORKSPACE.path / "plugins" / "helpers" / "x.py"
    assert paths.locate(f) == (paths.WORKSPACE, "plugins", Path("helpers/x.py"))
    assert paths.locate(paths.INSTALLED.path / "notes.txt") == (paths.INSTALLED, None, Path("notes.txt"))
    assert paths.locate(paths.BUNDLED.path / "scripts" / "s.py").root == "scripts"
    assert paths.locate("/etc/passwd") is None


def test_ensure_layout_creates_everything(data_dir):
    paths.ensure_layout()
    for d in [paths.LOGS, paths.TEMP] + [t.path / r for t in paths.TREES for r in paths.ROOTS]:
        assert d.is_dir(), d
