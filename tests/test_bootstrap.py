"""Checkpoint 1: main.py sets up the layout, the database, and finds plugins."""
import json
import sqlite3

import main
from floor import paths


def plugin(folder, name, *body):
    folder.mkdir(parents=True, exist_ok=True)
    lines = ["from secondbrain import Plugin, capability", "class P(Plugin):", f"    name = '{name}'"]
    lines += ["    " + line for line in body]
    (folder / f"{name}.py").write_text("\n".join(lines) + "\n")


def test_boot_creates_layout_and_database():
    found = main.boot()
    assert found.plugins == {}
    for t in paths.TREES:
        assert (t.path / "plugins").is_dir() and (t.path / "scripts").is_dir()
    tables = {r[0] for r in sqlite3.connect(paths.DATABASE).execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"plugins", "settings"} <= tables


def test_boot_discovers_with_precedence_and_records():
    plugin(paths.BUNDLED.path / "plugins", "clock", "@capability('time')", "def now(self): return 1")
    plugin(paths.INSTALLED.path / "plugins", "notes", "requires = ['time']", "def on_load(self): self.sdk.time.now()")
    plugin(paths.WORKSPACE.path / "plugins", "clock")           # the agent's copy wins over bundled
    plugin(paths.INSTALLED.path / "plugins", "other_clock", "@capability('time')", "def now(self): return 2")
    (paths.WORKSPACE.path / "plugins" / "broken.py").write_text("class Nope(Plugin): name = 'x'\n  bad indent")
    (paths.WORKSPACE.path / "plugins" / "_helper.py").write_text("raise RuntimeError('never parsed as a plugin')")

    found = main.boot()
    assert set(found.plugins) == {"clock", "notes", "other_clock"}
    assert found.providers()["time"] == ["other_clock"]
    assert found.plugins["clock"].path == paths.WORKSPACE.path / "plugins" / "clock.py"
    assert [(paths.locate(l.path).tree.name, paths.locate(w.path).tree.name) for l, w in found.shadowed] == [("bundled", "workspace")]
    assert len(found.errors) == 1 and "broken.py" in str(found.errors[0])

    conn = sqlite3.connect(paths.DATABASE); conn.row_factory = sqlite3.Row
    rows = {r["name"]: r for r in conn.execute("SELECT * FROM plugins")}
    assert json.loads(rows["notes"]["requires"]) == ["time"]
    assert json.loads(rows["notes"]["grants"]) == ["time.now"]
    assert json.loads(rows["clock"]["provides"]) == []
    main.boot()                                             # second boot upserts, no duplicate rows
    assert conn.execute("SELECT count(*) FROM plugins").fetchone()[0] == 3


def test_main_prints_a_report(capsys):
    plugin(paths.BUNDLED.path / "plugins", "clock")
    assert main.main() == 0
    out = capsys.readouterr().out
    assert "plugins: 1" in out and "clock" in out
