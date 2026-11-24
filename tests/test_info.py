"""sdk.info: what can be called, and how — the floor's methods and plugins' alike, read from their
declarations (tenet 1)."""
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


def test_info_lists_and_describes_every_method(life):
    listed = {m["name"]: m for m in call(life, "asker.everything")}
    assert listed["fs.read"]["provider"] == "floor" and "net.http" in listed
    assert listed["asker.everything"]["provider"] == "asker" and listed["asker.everything"]["summary"] == "Everything the SDK offers."
    (read,) = call(life, "asker.about", "fs.read")
    assert read["parameters"] == [{"name": "path", "annotation": "str", "default": None, "required": True}]
    about = call(life, "asker.about", "asker.about")[0]
    assert about["parameters"][1] == {"name": "verbose", "annotation": "bool", "default": False, "required": False}
    assert [m["name"] for m in call(life, "asker.about", "asker")] == ["asker.about", "asker.everything"]   # a whole capability
    with pytest.raises(Failed) as err:
        call(life, "asker.about", "nothing.here")
    assert err.value.code == "not_found"
