"""Where things live: data outside the checkout, and the three trees in the order that shadows
(tenet 6: the workspace shadows installed, which shadows bundled)."""
import os
from pathlib import Path

import pytest

from kernel import paths


def test_data_folder_is_never_inside_the_checkout_and_can_be_moved(tmp_path, monkeypatch):
    paths.relocate()
    assert paths.ROOT_DIR not in paths.DATA_DIR.parents and paths.DATA_DIR != paths.ROOT_DIR
    monkeypatch.setenv("SECOND_BRAIN_DATA", str(tmp_path / "elsewhere"))
    paths.relocate()
    assert paths.DATA_DIR == (tmp_path / "elsewhere").resolve()


def test_trees_in_precedence_order(data_dir):
    assert [t.name for t in paths.TREES] == ["workspace", "installed", "bundled"]
    assert paths.dirs("plugins") == [t.path / "plugins" for t in paths.TREES]
    f = paths.WORKSPACE.path / "plugins" / "helpers" / "x.py"
    assert paths.locate(f) == (paths.WORKSPACE, "plugins", Path("helpers/x.py"))
    assert paths.locate("/etc/passwd") is None
    paths.ensure_layout()
    for d in [paths.LOGS, paths.TEMP] + [t.path / r for t in paths.TREES for r in paths.ROOTS]:
        assert d.is_dir(), d


@pytest.mark.skipif(os.name == "nt", reason="'/srv/data' is not an absolute path on Windows")
def test_an_empty_or_relative_xdg_data_home_is_ignored(monkeypatch):
    monkeypatch.setattr(paths.sys, "platform", "linux")
    monkeypatch.delenv("SECOND_BRAIN_DATA", raising=False)
    for value in ("", "relative/place"):
        monkeypatch.setenv("XDG_DATA_HOME", value)
        assert paths.default_data_dir() == Path.home() / ".local" / "share" / "second-brain"
    monkeypatch.setenv("XDG_DATA_HOME", "/srv/data")
    assert paths.default_data_dir() == Path("/srv/data/second-brain")
