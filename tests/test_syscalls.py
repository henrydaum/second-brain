"""Syscalls: what the floor itself provides. log, config, secrets, paths, plugins, app, scripts.
(fs, net and proc have their own test files.)"""
import logging
import sys

import pytest

from conftest import log_lines
from floor import paths, store, syscalls
from floor.boxes import open_plugin
from floor.dispatch import Dispatcher
from floor.policy import Chain
from secondbrain import Denied, Failed, manifest
from test_boxes import WHERE, plugin


@pytest.fixture
def d(logfile):
    d = Dispatcher()
    yield d
    for box in list(d.boxes.values()):
        box.stop()


def as_plugin(name):
    return Chain("floor", (name,))


# --- the registry -----------------------------------------------------------------

def test_every_syscall_is_registered_with_its_policy():
    d = Dispatcher()
    for method, (fn, policy_fn) in d.syscalls.items():
        assert callable(fn) and (policy_fn is None or callable(policy_fn)), method
    assert set(syscalls.NAMES) == set(syscalls.names(d.syscall_objects))
    assert {m for m, (_, p) in d.syscalls.items() if p} == {
        "fs.write", "fs.write_bytes", "fs.mkdir", "fs.move", "fs.delete", "net.http", "proc.run", "proc.start",
        "config.write", "secrets.reveal", "app.shutdown", "app.restart", "approvals.set_mode", "plugins.uninstall",
        "terminal.read", "terminal.write"}
    assert not [m for m in d.syscalls if m.endswith("_policy") or "._" in m]     # policies and helpers are not SDK methods
    assert {"log.info", "config.read", "config.write", "secrets.reveal", "paths.get", "plugins.list",
            "plugins.describe", "plugins.validate", "scripts.run", "app.shutdown", "app.restart", "plugins.load", "plugins.unload", "plugins.reload", "info.list", "info.describe"} <= set(d.syscalls)


def test_a_builtin_written_wrong_fails_at_startup():
    """A @capability under the wrong name, or a @policy for a method the class
    doesn't have, is a slip in the floor's own code: methods() says so."""
    from secondbrain.plugin import capability, policy

    class Odd:
        name = "odd"

        @capability("other")
        def go(self, caller):
            """..."""

    class Stray:
        name = "stray"

        @policy("stray.gone")
        def gone_policy(self, caller, request):
            return None

    with pytest.raises(TypeError, match="@capability"):
        syscalls.methods([Odd()])
    with pytest.raises(TypeError, match="stray.gone"):
        syscalls.methods([Stray()])


def test_a_plugin_cannot_provide_a_syscall_capability(data_dir):
    from floor import discovery
    folder = paths.WORKSPACE.path / "plugins"
    folder.mkdir(parents=True)
    for cap in ("log", "fs", "config"):
        (folder / f"fake_{cap}.py").write_text(
            "from secondbrain import Plugin, capability\n"
            f"class P(Plugin):\n    name = 'fake_{cap}'\n    @capability('{cap}')\n    def info(self, sdk, message): pass\n")
    found = discovery.discover(paths.dirs("plugins"))
    assert found.plugins == {} and len(found.errors) == 3
    assert all("is provided by the floor" in str(e) for e in found.errors)


# --- log ------------------------------------------------------------------------------

def test_log_file_is_in_the_data_folder(logfile):
    assert logfile == paths.LOGS / "second-brain.log"
    logging.getLogger("floor.test").info("from the floor")
    assert log_lines(logfile) == ["floor.test: from the floor"]


def test_setup_twice_does_not_double_lines(logfile):
    from floor import log
    log.setup(console=False)
    logging.getLogger("floor.test").warning("once")
    assert len(log_lines(logfile)) == 1


def test_plugin_logs_through_dispatch(d, logfile):
    d.dispatch(as_plugin("hello"), "log.info", ["Hello, world"], {})
    d.dispatch(as_plugin("hello"), "log.debug", [], {"message": "keyword works too"})
    d.dispatch(as_plugin("script:tidy"), "log.error", ["from a script"], {})
    assert log_lines(logfile, "plugin.") + log_lines(logfile, "script.") == [
        "plugin.hello: Hello, world", "plugin.hello: keyword works too", "script.tidy: from a script"]


def test_the_floor_names_the_caller_not_the_plugin(d):
    with pytest.raises(Failed) as err:
        d.dispatch(as_plugin("alpha"), "log.info", ["x"], {"caller": "beta"})
    assert err.value.code == "invalid_argument"


# --- config and secrets --------------------------------------------------------------

SETTINGS = '''
from secondbrain import Plugin, capability

class Notes(Plugin):
    name = "notes"
    settings = {
        "max_results": {"default": 10, "description": "how many"},
        "secret_api_key": {"default": "", "description": "the key"},
    }

    @capability("notes")
    def limit(self, sdk) -> int:
        return self.settings["max_results"]

    @capability("notes")
    def read(self, sdk, key=None):
        return sdk.config.read(key)

    @capability("notes")
    def write(self, sdk, key: str, value):
        sdk.config.write(key, value)

    @capability("notes")
    def reveal(self, sdk, key: str):
        return sdk.secrets.reveal(key)
'''


@pytest.mark.parametrize("where", WHERE)
def test_settings_read_write_and_secrets(d, where):
    box = open_plugin(plugin("notes", SETTINGS), d, where=where)
    assert box.call("notes.read", ["max_results"]) == 10
    assert box.call("notes.read") == {"max_results": 10, "secret_api_key": "<secret:notes.secret_api_key>"}
    box.call("notes.write", ["max_results", 25])
    box.call("notes.write", ["secret_api_key", "hunter2"])
    assert box.call("notes.read", ["notes.max_results"]) == 25
    assert box.call("notes.read", ["secret_api_key"]) == "<secret:notes.secret_api_key>"   # never the value
    assert box.call("notes.reveal", ["secret_api_key"]) == "hunter2"
    assert box.call("notes.read", ["floor.max_download_mb"]) == 200
    assert store.read("settings") == {"notes.max_results": 25, "notes.secret_api_key": "hunter2"}
    for bad, code in ((["nope"], "not_found"), (["Bad Key"], "invalid_argument"), (["ghost.x"], "not_found")):
        with pytest.raises(Failed) as err:
            box.call("notes.read", bad)
        assert err.value.code == code
    with pytest.raises(Failed) as err:
        box.call("notes.reveal", ["max_results"])
    assert err.value.code == "invalid_argument"


VAULT = '''
from secondbrain import Plugin, capability

class Vault(Plugin):
    name = "vault"
    settings = {"secret_key": {"default": "", "description": "the key"}}

    @capability("vault")
    def lend(self, sdk):
        return sdk.helper.peek("vault.secret_key")
'''

HELPER = '''
from secondbrain import Plugin, capability

class Helper(Plugin):
    name = "helper"

    @capability("helper")
    def peek(self, sdk, key: str):
        return sdk.secrets.reveal(key)
'''


@pytest.mark.parametrize("where", WHERE)
def test_a_secret_is_revealed_to_its_owner_only_not_to_a_plugin_it_calls(d, where):
    open_plugin(plugin("vault", VAULT), d, where=where)
    open_plugin(plugin("helper", HELPER), d, where=where)
    store.write("settings", {"vault.secret_key": "hunter2"})
    with pytest.raises(Denied) as err:
        d.dispatch(Chain("user"), "vault.lend", [], {})               # user -> vault -> helper: helper may not see it
    assert err.value.code == "never" and "belongs to 'vault'" in str(err.value)


def test_stored_settings_reach_the_plugin_when_it_loads(d):
    store.write("settings", {"notes.max_results": 3})
    box = open_plugin(plugin("notes", SETTINGS), d)
    assert box.call("notes.limit") == 3


def test_store_writes_whole_files_atomically(data_dir):
    store.write("settings", {"a": 1})
    store.update("settings", lambda s: s.__setitem__("b", 2))
    assert store.read("settings") == {"a": 1, "b": 2}
    assert [p.name for p in data_dir.iterdir() if p.name.endswith(".tmp")] == []
    assert store.read("nothing_yet") == {}


def test_secret_handles_are_revealed_only_by_the_floor(d):
    from floor.syscalls.config import reveal_handles
    open_plugin(plugin("notes", SETTINGS), d)
    store.write("settings", {"notes.secret_api_key": "k-123"})
    assert reveal_handles({"h": ["Bearer <secret:notes.secret_api_key>"]}, d) == {"h": ["Bearer k-123"]}
    with pytest.raises(Failed):
        reveal_handles("<secret:ghost.secret_x>", d)


# --- paths, plugins, app -----------------------------------------------------------------

def test_paths(d):
    get = lambda name: d.dispatch(as_plugin("p"), "paths.get", [name], {})
    assert get("workspace") == str(paths.WORKSPACE.path)
    assert get("scripts") == str(paths.WORKSPACE.path / "scripts")
    assert get("temp") == str(paths.TEMP)
    assert get("python") == sys.executable and get("platform") == sys.platform
    with pytest.raises(Failed, match="known: workspace"):
        get("nowhere")


def test_plugins_list_describe_validate(d):
    open_plugin(plugin("notes", SETTINGS), d)
    plugin("idle", "from secondbrain import Plugin\nclass I(Plugin):\n    name = 'idle'\n", tree="workspace")
    listed = {p["name"]: p for p in d.dispatch(Chain("floor"), "plugins.list", [], {})}
    assert listed["notes"]["running"] and listed["notes"]["where"] == "inline" and listed["notes"]["tree"] == "bundled"
    assert not listed["idle"]["running"] and listed["idle"]["tree"] == "workspace"
    desc = d.dispatch(Chain("floor"), "plugins.describe", ["notes"], {})
    limit = next(m for m in desc["methods"] if m["name"] == "notes.write")
    assert [(p["name"], p["required"]) for p in limit["parameters"]] == [("key", True), ("value", True)]
    assert desc["grants"] == ["config.read", "config.write", "secrets.reveal"]
    bad = paths.WORKSPACE.path / "plugins" / "bad.py"
    bad.write_text("from secondbrain import Plugin\nclass B(Plugin):\n    name = 'bad'\n    def on_load(self, sdk):\n        eval('1')\n")
    report = d.dispatch(Chain("floor"), "plugins.validate", ["bad.py"], {})
    assert report["ok"] is False and "eval()" in report["errors"][0]
    report = d.dispatch(Chain("floor"), "plugins.validate", ["nothere.py"], {})
    assert report["ok"] is False and "cannot read" in report["errors"][0]
    with pytest.raises(Failed) as err:
        d.dispatch(Chain("floor"), "plugins.load", ["idle"], {})
    assert err.value.code == "unavailable"


def test_the_same_script_can_run_twice_at_once(d):
    import threading
    (paths.WORKSPACE.path / "scripts").mkdir(parents=True, exist_ok=True)
    (paths.WORKSPACE.path / "scripts" / "nap.py").write_text("import time\ndef main(sdk):\n    time.sleep(0.5)\n    return 'ok'\n")
    d._check = lambda *a, **k: None
    out = []
    runs = [threading.Thread(target=lambda: out.append(d.dispatch(Chain("floor"), "scripts.run", ["nap.py"], {})))
            for _ in range(2)]
    for t in runs:
        t.start()
    for t in runs:
        t.join()
    assert out == ["ok", "ok"]


def test_floor_settings_keep_their_type(d):
    d._check = lambda *a, **k: None
    with pytest.raises(Failed) as err:
        d.dispatch(Chain("floor"), "config.write", ["floor.max_download_mb", "lots"], {})
    assert err.value.code == "invalid_argument"
    with pytest.raises(Failed):
        d.dispatch(Chain("floor"), "config.write", ["floor.max_download_mb", -5], {})
    d.dispatch(Chain("floor"), "config.write", ["floor.max_download_mb", 50], {})
    assert store.read("settings") == {"floor.max_download_mb": 50}


def test_a_damaged_settings_file_is_named(d):
    store.path("settings").parent.mkdir(parents=True, exist_ok=True)
    store.path("settings").write_text("{not json")
    with pytest.raises(Failed, match="settings.json is damaged"):
        d.dispatch(Chain("floor"), "config.read", ["floor.max_download_mb"], {})


def test_app_shutdown_and_restart(d):
    with pytest.raises(Failed) as err:
        d.dispatch(Chain("floor"), "app.shutdown", [], {})
    assert err.value.code == "unavailable"
    asked = []
    d.on_stop = asked.append
    assert d.dispatch(Chain("floor"), "app.restart", [], {}) == "Restarting."
    assert d.dispatch(Chain("floor"), "app.shutdown", [], {}) == "Shutting down."
    assert asked == [True, False]


# --- scripts ------------------------------------------------------------------------------

RUNNER = '''
from secondbrain import Plugin, capability

class Runner(Plugin):
    name = "runner"

    @capability("runner")
    def go(self, sdk, path: str, **kwargs):
        return sdk.scripts.run(path, **kwargs)
'''


@pytest.mark.parametrize("where", WHERE)
def test_a_plugin_runs_a_script(d, logfile, where):
    (paths.WORKSPACE.path / "scripts").mkdir(parents=True, exist_ok=True)
    (paths.WORKSPACE.path / "scripts" / "double.py").write_text(
        "def main(sdk, n=1):\n    sdk.log.info(f'doubling {n}')\n    return n * 2\n\ndef other(sdk):\n    return 'other'\n")
    box = open_plugin(plugin("runner", RUNNER), d, where=where)
    assert box.call("runner.go", ["double.py"], {"n": 21}) == 42
    assert box.call("runner.go", ["double.py"], {"entry": "other"}) == "other"
    (paths.WORKSPACE.path / "scripts" / "echo.py").write_text("def main(sdk, **kw):\n    return kw\n")
    odd = {"timeout": None, "chain": 1, "dispatcher": 2, "kwargs": 3}          # names run_script uses itself
    assert box.call("runner.go", ["echo.py"], odd) == odd
    assert "script.double: doubling 21" in log_lines(logfile, "script.double")
    (paths.WORKSPACE.path / "scripts" / "notes.txt").write_text("def main(sdk): return 1\n")
    for bad, code in (("missing.py", "not_found"), ("../plugins/x.py", "invalid_argument"),
                      ("/etc/passwd", "invalid_argument"), ("notes.txt", "invalid_argument")):
        with pytest.raises(Failed) as err:
            box.call("runner.go", [bad])
        assert err.value.code == code, bad
