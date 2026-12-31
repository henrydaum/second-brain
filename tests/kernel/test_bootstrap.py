"""Discovery: the layout is set up and plugins are found by reading them (tenet 1), the workspace
shadowing installed shadowing bundled (tenet 6); a broken file is reported, not fatal."""

from kernel import paths
from kernel.registry import Registry


def found_now():
    paths.ensure_layout()
    registry = Registry()
    return registry.scan(), registry.found


def plugin(folder, name, *body):
    folder.mkdir(parents=True, exist_ok=True)
    lines = ["from kernel import Plugin, capability", "class P(Plugin):", f"    name = '{name}'"]
    lines += ["    " + line for line in body]
    (folder / f"{name}.py").write_text("\n".join(lines) + "\n")


def test_discovery_finds_plugins_with_precedence_and_records():
    assert found_now() == ({}, [])                                # a fresh layout
    assert all((t.path / "plugins").is_dir() for t in paths.TREES)
    plugin(paths.BUNDLED.path / "plugins", "clock", "@capability('time')", "def now(self, sdk): return 1")
    plugin(paths.INSTALLED.path / "plugins", "notes", "requires = ['time']", "def on_load(self, sdk): sdk.time.now()")
    plugin(paths.WORKSPACE.path / "plugins", "clock")           # the agent's copy wins over bundled
    plugin(paths.INSTALLED.path / "plugins", "other_clock", "@capability('time')", "def now(self, sdk): return 2")
    (paths.WORKSPACE.path / "plugins" / "broken.py").write_text("class Nope(Plugin): name = 'x'\n  bad indent")
    (paths.WORKSPACE.path / "plugins" / "_helper.py").write_text("raise RuntimeError('never parsed as a plugin')")

    fresh, found = found_now()
    assert set(fresh) == {"clock", "notes", "other_clock", "broken"}
    assert fresh["clock"].path == paths.WORKSPACE.path / "plugins" / "clock.py"
    assert [r.tree for r in found if r.name == "clock"] == ["workspace", "bundled"]
    assert [r.name for r in found if r.manifest is None] == ["broken"] and fresh["broken"].state == "failed"
    assert fresh["notes"].manifest.grants == ("time.now",)

