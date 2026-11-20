"""The core SDK: what the floor itself provides. First method: log."""
import logging

import pytest

from floor import core, log, paths
from secondbrain import SDK, Plugin, capability, manifest


@pytest.fixture
def logfile(data_dir):
    path = log.setup(level=logging.DEBUG, console=False)
    yield path
    logging.getLogger().setLevel(logging.WARNING)


def lines(path):
    for h in logging.getLogger().handlers:
        h.flush()
    return path.read_text().splitlines()


def test_log_file_is_in_the_data_folder(logfile):
    assert logfile == paths.LOGS / "second-brain.log"
    logging.getLogger("floor.test").info("from the floor")
    (line,) = lines(logfile)
    assert line.endswith("INFO    floor.test: from the floor")


def test_setup_twice_does_not_double_lines(logfile):
    log.setup(console=False)
    logging.getLogger("floor.test").warning("once")
    assert len(lines(logfile)) == 1


def test_core_table_has_the_log_methods():
    assert sorted(core.table("hello")) == ["log.debug", "log.error", "log.info", "log.warning"]
    assert core.CAPABILITIES == ("log",)


def test_plugin_logs_through_the_sdk(logfile):
    sdk = SDK("hello", core.table("hello"))
    sdk.log.info("Hello, world")
    sdk.log.debug(message="keyword works too")
    sdk.log.warning({"not": "a string"})
    sdk.call("log.error", "by name")
    got = [l.split(" ", 2)[2] for l in lines(logfile)]
    assert got == [
        "INFO    plugin.hello: Hello, world",
        "DEBUG   plugin.hello: keyword works too",
        "WARNING plugin.hello: {'not': 'a string'}",
        "ERROR   plugin.hello: by name",
    ]


def test_the_floor_names_the_caller_not_the_plugin(logfile):
    a, b = SDK("alpha", core.table("alpha")), SDK("beta", core.table("beta"))
    a.log.info("one")
    b.log.info("two")
    assert [l[l.index("plugin."):] for l in lines(logfile)] == ["plugin.alpha: one", "plugin.beta: two"]
    with pytest.raises(SDK.Failed):                    # no way to pass a caller of your own
        a.log.info("x", caller="beta")


def test_core_and_plugin_methods_share_one_table(logfile):
    """The Hello World: a plugin's method and a core method, called the same way."""
    class Hello(Plugin):
        name = "hello"

        def on_load(self):
            self.sdk.log.info("Hello, world")

        @capability("hello")
        def greet(self, who: str) -> str:
            self.sdk.log.info(f"greeting {who}")
            return f"Hello, {who}"

    hello = Hello(SDK("hello", core.table("hello")))
    hello.on_load()
    greeter = SDK("greeter", {**core.table("greeter"), "hello.greet": hello.greet})
    assert greeter.hello.greet("Henry") == "Hello, Henry"
    greeter.log.info("done")
    assert [l[l.index("plugin."):] for l in lines(logfile)] == [
        "plugin.hello: Hello, world", "plugin.hello: greeting Henry", "plugin.greeter: done"]


def test_a_plugin_cannot_provide_a_core_capability(data_dir):
    from floor import discovery
    folder = paths.WORKSPACE.path / "plugins"
    folder.mkdir(parents=True)
    (folder / "fake_log.py").write_text(
        "from secondbrain import Plugin, capability\n"
        "class P(Plugin):\n    name = 'fake_log'\n    @capability('log')\n    def info(self, message): pass\n")
    found = discovery.discover(paths.dirs("plugins"))
    assert found.plugins == {}
    assert "'log' is provided by the floor" in str(found.errors[0])


def test_grants_see_core_calls_like_any_other(tmp_path):
    p = tmp_path / "p.py"
    p.write_text("from secondbrain import Plugin\nclass P(Plugin):\n    name = 'p'\n"
                 "    def on_load(self):\n        self.sdk.log.info('hi')\n")
    assert manifest.read(p).grants == ("log.info",)
