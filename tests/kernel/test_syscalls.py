"""Syscalls: what the kernel itself provides (log, config, plugins, app, scripts).
fs, net and proc have their own test files.

Tenet 10: the kernel's syscalls are its own (a plugin cannot provide one) and every one that acts
carries a policy; settings: your own are free and a secret is read by its owner only.
Tenet 9: the kernel names the caller; it cannot be passed in.
"""

import time

import pytest

from conftest import log_lines
from kernel import paths, store, syscalls
from kernel.boxes import open_plugin
from kernel.dispatch import Dispatcher
from kernel.lifecycle import Lifecycle
from kernel.security import Chain
from kernel import Failed
from test_boxes import plugin


@pytest.fixture
def d(logfile):
    d = Dispatcher()
    yield d
    for box in list(d.boxes.values()):
        box.stop()


def as_plugin(name):
    return Chain("kernel", (name,))



# --- the registry -----------------------------------------------------------------

def test_every_syscall_that_acts_carries_a_policy():
    d = Dispatcher()
    assert set(syscalls.NAMES) == set(syscalls.names(d.syscall_objects))
    judged = {m for m, (_, p) in d.syscalls.items() if p}
    assert {"fs.write", "fs.delete", "net.http", "proc.run", "proc.start", "config.write",
            "app.shutdown", "terminal.write"} <= judged
    assert not [m for m in d.syscalls if m.endswith("_policy") or "._" in m]     # policies and helpers are not SDK methods


def test_a_plugin_cannot_provide_a_syscall_capability(data_dir):
    from kernel import discovery
    folder = paths.WORKSPACE.path / "plugins"
    folder.mkdir(parents=True)
    for cap in ("log", "fs", "config"):
        (folder / f"fake_{cap}.py").write_text(
            "from kernel import Plugin, capability\n"
            f"class P(Plugin):\n    name = 'fake_{cap}'\n    @capability('{cap}')\n    def info(self, sdk, message): pass\n")
    found = discovery.discover(paths.dirs("plugins"))
    assert found.plugins == {} and len(found.errors) == 3
    assert all("kernel" in str(e) for e in found.errors)


# --- log ------------------------------------------------------------------------------

def test_a_plugin_logs_under_its_own_name_which_the_kernel_supplies(d, logfile):
    assert logfile == paths.LOGS / "second-brain.log"
    d.dispatch(as_plugin("hello"), "log.info", ["Hello, world"], {})
    d.dispatch(as_plugin("script:tidy"), "log.error", ["from a script"], {})
    assert log_lines(logfile, "plugin.") + log_lines(logfile, "script.") == [
        "plugin.hello: Hello, world", "script.tidy: from a script"]
    with pytest.raises(Failed) as err:
        d.dispatch(as_plugin("alpha"), "log.info", ["x"], {"caller": "beta"})
    assert err.value.code == "invalid_argument"


# --- config and secrets --------------------------------------------------------------

SETTINGS = '''
from kernel import Plugin, capability, observe

class Notes(Plugin):
    name = "notes"
    settings = {
        "max_results": {"type": "integer", "minimum": 1, "default": 10, "description": "how many"},
        "secret_api_key": {"type": "string", "writeOnly": True, "default": "", "description": "the key"},
    }

    @observe("settings")
    def heard(self, sdk, event):
        sdk.log.info(f"heard {event['setting']}={event['value']} now {self.settings[event['setting']]}")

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
    def freeze(self, sdk) -> None:
        self.settings = tuple(self.settings)                 # a plugin that replaced its dict with something else

    @capability("notes")
    def home(self, sdk) -> str:
        return sdk.paths.get("self")
'''


@pytest.mark.parametrize("where", ("process", "inline"))
def test_settings_read_write_and_secrets(d, where, logfile):
    store.write("settings", {"notes.max_results": 3})
    box = open_plugin(plugin("notes", SETTINGS), d, where=where)
    assert box.call("notes.limit") == 3                                          # stored settings reach the plugin
    assert box.call("notes.read") == {"max_results": 3, "secret_api_key": ""}    # an unset secret reads as empty
    box.call("notes.write", ["max_results", 25])
    assert box.call("notes.limit") == 25                                         # self.settings follows a write, no reload
    d.dispatch(Chain("user"), "config.write", ["notes.max_results", 26], {})     # changed from outside: its hook hears it
    for _ in range(200):
        if "heard max_results=26 now 26" in logfile.read_text():
            break
        time.sleep(0.05)
    assert "heard max_results=26 now 26" in logfile.read_text()
    assert "heard max_results=25" not in logfile.read_text()                     # not for its own write
    box.call("notes.write", ["max_results", 25])
    with pytest.raises(Failed) as err:                                           # a value is of its default's type
        box.call("notes.write", ["max_results", "many"])
    assert err.value.code == "invalid_argument"
    box.call("notes.write", ["secret_api_key", "hunter2"])
    assert box.call("notes.read", ["notes.max_results"]) == 25
    assert box.call("notes.read", ["secret_api_key"]) == "hunter2"               # its own secret: the value
    assert store.read("settings") == {"notes.max_results": 25, "notes.secret_api_key": "hunter2"}
    with pytest.raises(Failed):                                                  # below its minimum
        box.call("notes.write", ["max_results", 0])
    box.call("notes.write", ["max_results", 10])                                 # the default is not stored
    assert "notes.max_results" not in store.read("settings")
    store.update("settings", lambda s: s.__setitem__("notes.max_results", "many"))   # edited by hand to a misfit:
    assert box.call("notes.read", ["max_results"]) == 10                         # it reads as the default, and the log says so
    assert "notes.max_results in settings.json does not fit" in logfile.read_text()
    assert box.call("notes.home") == str(paths.BUNDLED.path / "plugins")        # its own folder (a single file's: where it is)
    box.call("notes.freeze")
    box.call("notes.write", ["max_results", 7])                                  # the write stands, and the plugin lives,
    assert box.call("notes.read", ["max_results"]) == 7                          # though its own copy could not follow


VAULT = '''
from kernel import Plugin, capability

class Vault(Plugin):
    name = "vault"
    settings = {"secret_key": {"type": "string", "writeOnly": True, "default": "", "description": "the key"}}

    @capability("vault")
    def lend(self, sdk):
        return sdk.helper.peek("vault.secret_key")
'''

HELPER = '''
from kernel import Plugin, capability

class Helper(Plugin):
    name = "helper"

    @capability("helper")
    def peek(self, sdk, key: str):
        return sdk.config.read(key)
'''


def test_a_secret_is_read_by_its_owner_only_not_by_a_plugin_it_calls(d):
    open_plugin(plugin("vault", VAULT), d, where="process")
    open_plugin(plugin("helper", HELPER), d, where="inline")
    assert d.dispatch(Chain("user"), "vault.lend", [], {}) == ""      # unset: its empty default
    store.write("settings", {"vault.secret_key": "hunter2"})
    assert d.dispatch(Chain("user"), "vault.lend", [], {}) == "(set)"  # user -> vault -> helper: helper may not see it


# --- plugins and app -----------------------------------------------------------------

def test_plugins_and_app_syscalls(d):
    plugin("notes", SETTINGS)
    plugin("idle", "from kernel import Plugin\nclass I(Plugin):\n    name = 'idle'\n", tree="workspace")
    store.update("settings", lambda s: s.__setitem__("kernel.disabled", ["idle"]))
    life = Lifecycle(d)                                                  # plugins.list is the lifecycle's answer
    life.start()
    listed = {p["name"]: p for p in d.dispatch(Chain("kernel"), "plugins.list", [], {})}
    assert listed["notes"]["running"] and not listed["idle"]["running"]
    life.stop()
    desc = d.dispatch(Chain("kernel"), "plugins.describe", ["notes"], {})
    assert desc["grants"] == ["config.read", "config.write", "log.info", "paths.get"]
    bad = paths.WORKSPACE.path / "plugins" / "bad.py"
    bad.write_text("from kernel import Plugin\nclass B(Plugin):\n    name = 'bad'\n    def on_load(self, sdk):\n        eval('1')\n")
    assert d.dispatch(Chain("kernel"), "plugins.validate", ["bad.py"], {})["ok"] is False
    with pytest.raises(Failed) as err:                                # no lifecycle here: nothing to ask
        d.dispatch(Chain("kernel"), "app.shutdown", [], {})
    assert err.value.code == "unavailable"
    asked = []
    d.on_stop = asked.append
    d.dispatch(Chain("kernel"), "app.restart", [], {})
    d.dispatch(Chain("kernel"), "app.shutdown", [], {})
    assert asked == [True, False]


# --- scripts ------------------------------------------------------------------------------

RUNNER = '''
from kernel import Plugin, capability

class Runner(Plugin):
    name = "runner"

    @capability("runner")
    def go(self, sdk, path: str, **kwargs):
        return sdk.scripts.run(path, **kwargs)["value"]
'''


def test_a_plugin_runs_a_script_by_name_or_by_path(d, logfile):
    ws = paths.WORKSPACE.path
    (ws / "scripts").mkdir(parents=True, exist_ok=True)
    (ws / "scripts" / "double.py").write_text(
        "def main(sdk, n=1):\n    sdk.log.info(f'doubling {n}')\n    return n * 2\n\ndef other(sdk):\n    return 'other'\n")
    (ws / "notes.txt").write_text("not code")
    (ws / "scripts" / "main.py").write_text("def main(sdk):\n    return 'the whole scripts folder'\n")
    box = open_plugin(plugin("runner", RUNNER), d, where="process")
    assert box.call("runner.go", ["double.py"], {"n": 21}) == 42
    assert box.call("runner.go", ["double.py"], {"entry": "other"}) == "other"
    assert "script.double: doubling 21" in log_lines(logfile, "script.double")
    (ws / "tools").mkdir()
    (ws / "tools" / "double.py").write_bytes((ws / "scripts" / "double.py").read_bytes())
    assert box.call("runner.go", [str(ws / "tools" / "double.py")], {"n": 2}) == 4     # any folder, by its path
    for bad, code in (("missing.py", "not_found"), (str(ws / "notes.txt"), "invalid_argument"),
                      ("main.py", "invalid_argument")):                    # not a .py file; the scripts folder itself
        with pytest.raises(Failed) as err:
            box.call("runner.go", [bad])
        assert err.value.code == code, bad
