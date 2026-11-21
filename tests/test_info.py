"""sdk.info: what can be called, and how."""
import textwrap

import pytest

from floor import paths
from floor.dispatch import Dispatcher
from floor.lifecycle import Lifecycle
from floor.policy import Chain
from secondbrain import Failed

INFO = '''
from secondbrain import Plugin, capability

class Asker(Plugin):
    name = "asker"

    @capability("asker")
    def everything(self, sdk) -> list:
        """Everything the SDK offers."""
        return sdk.info.list()

    @capability("asker")
    def about(self, sdk, name: str, verbose: bool = False) -> list:
        return sdk.info.describe(name)
'''


@pytest.fixture
def life(logfile):
    paths.ensure_layout()
    (paths.WORKSPACE.path / "plugins" / "asker.py").write_text(textwrap.dedent(INFO))
    life = Lifecycle(Dispatcher())
    life.start()
    yield life
    life.stop()
    life.dispatcher.close()


def call(life, method, *args):
    return life.dispatcher.dispatch(Chain("user"), method, list(args), {})


def test_info_lists_every_method(life):
    listed = {m["name"]: m for m in call(life, "asker.everything")}
    assert listed["fs.read"]["provider"] == "floor" and listed["stream.next"]["provider"] == "floor"
    assert listed["asker.everything"] == {"name": "asker.everything", "provider": "asker",
                                          "summary": "Everything the SDK offers."}
    assert "info.describe" in listed and "net.http" in listed


def test_info_describes_parameters_and_docs(life):
    (read,) = call(life, "asker.about", "fs.read")
    assert read["parameters"] == [{"name": "path", "annotation": "str", "default": None, "required": True}]
    assert read["returns"] == "str" and read["provider"] == "floor"
    http = call(life, "asker.about", "net.http")[0]
    assert {"name": "method", "annotation": "str", "default": "GET", "required": False} in http["parameters"]
    assert http["doc"].startswith("Send one HTTP request.")
    about = call(life, "asker.about", "asker.about")[0]
    assert about["parameters"] == [{"name": "name", "annotation": "str", "default": None, "required": True},
                                   {"name": "verbose", "annotation": "bool", "default": False, "required": False}]
    assert [m["name"] for m in call(life, "asker.about", "asker")] == ["asker.about", "asker.everything"]   # sorted
    assert len(call(life, "asker.about", "fs")) >= 10
    with pytest.raises(Failed) as err:
        call(life, "asker.about", "nothing.here")
    assert err.value.code == "not_found"
