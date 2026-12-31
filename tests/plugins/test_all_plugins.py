"""Every bundled plugin together, as a person starts them. The other files start only the ones they test (conftest.only),
so this is where a clash between two of them shows: one name, capability or kind twice, or a plugin that will not load."""
from conftest import BUNDLED
from kernel import installs, paths, store
from kernel.dispatch import Dispatcher
from kernel.lifecycle import Lifecycle


def test_every_bundled_plugin_loads(tmp_path, monkeypatch):
    paths.relocate(tmp_path / "data")
    paths.ensure_layout()
    monkeypatch.setattr(installs, "PIP", lambda args: (0, ""))
    store.write("settings", {"kernel.approval_mode": "yolo", "http.port": 0})
    life = Lifecycle(Dispatcher())
    try:
        life.start()
        states = {p["name"]: (p["state"], p["error"]) for p in life.list()}
        assert len(states) == sum((f / "plugin.py").is_file() for f in BUNDLED.iterdir())
        assert {n: s for n, s in states.items() if s[0] != "active"} == {}
    finally:
        life.stop()
        life.dispatcher.close()
