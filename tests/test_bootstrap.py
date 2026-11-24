"""Boot: main.py sets up the layout and finds plugins by reading them (tenet 1), the workspace
shadowing installed shadowing bundled (tenet 6); a broken file is reported, not fatal."""

import main
from floor import paths


def plugin(folder, name, *body):
    folder.mkdir(parents=True, exist_ok=True)
    lines = ["from secondbrain import Plugin, capability", "class P(Plugin):", f"    name = '{name}'"]
    lines += ["    " + line for line in body]
    (folder / f"{name}.py").write_text("\n".join(lines) + "\n")


def test_boot_discovers_with_precedence_and_records():
    assert main.boot().plugins == {}                              # a fresh layout
    assert all((t.path / "plugins").is_dir() for t in paths.TREES)
    plugin(paths.BUNDLED.path / "plugins", "clock", "@capability('time')", "def now(self, sdk): return 1")
    plugin(paths.INSTALLED.path / "plugins", "notes", "requires = ['time']", "def on_load(self, sdk): sdk.time.now()")
    plugin(paths.WORKSPACE.path / "plugins", "clock")           # the agent's copy wins over bundled
    plugin(paths.INSTALLED.path / "plugins", "other_clock", "@capability('time')", "def now(self, sdk): return 2")
    (paths.WORKSPACE.path / "plugins" / "broken.py").write_text("class Nope(Plugin): name = 'x'\n  bad indent")
    (paths.WORKSPACE.path / "plugins" / "_helper.py").write_text("raise RuntimeError('never parsed as a plugin')")

    found = main.boot()
    assert set(found.plugins) == {"clock", "notes", "other_clock"}
    assert found.providers()["time"] == ["other_clock"]
    assert found.plugins["clock"].path == paths.WORKSPACE.path / "plugins" / "clock.py"
    assert [(paths.locate(l.path).tree.name, paths.locate(w.path).tree.name) for l, w in found.shadowed] == [("bundled", "workspace")]
    assert len(found.errors) == 1 and "broken.py" in str(found.errors[0])

    assert found.plugins["notes"].grants == ("time.now",)


def test_main_prints_a_report(capsys):
    plugin(paths.BUNDLED.path / "plugins", "clock")
    assert main.main(["--check"]) == 0
    out = capsys.readouterr().out
    assert "plugins: 1" in out and "clock" in out
