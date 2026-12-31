"""The bundled code plugin (bundled/plugins/code): run_python, end to end on the real bundled tree.

Plugin test (see tests/README.md): the model's lines run as a script through scripts.run_code — what
they print and the last line's value come back, state carries over, an error points at the model's
own line, and nothing is written among the person's scripts.
"""
import pytest

from conftest import only
from kernel import installs, paths, store
from kernel.dispatch import Dispatcher
from kernel.lifecycle import Lifecycle
from kernel.security import Chain
from kernel import Failed


@pytest.fixture
def life(tmp_path, logfile, monkeypatch):
    paths.relocate(tmp_path / "data")                         # no bundled=: the real bundled plugins load
    paths.ensure_layout()
    monkeypatch.setattr(installs, "PIP", lambda args: (0, ""))
    store.write("settings", {"kernel.approval_mode": "yolo"})
    d = Dispatcher()
    life = Lifecycle(d)
    only("code")
    life.start()
    yield life
    life.stop()
    d.close()


def run(life, code):
    return life.dispatcher.dispatch(Chain("user").tagged({"conversation": "c1"}), "code.run_python", [code], {})


def test_run_python_returns_print_and_value_keeps_state_and_names_the_models_line(life):
    out = run(life, "print('hi', sdk.fs.exists('nothing.md'))\nstate['n'] = state.get('n', 0) + 1\nstate['n'] * 10")
    assert out == "hi False\n[result: 10]\n[state keys: n]"
    assert "[result: 2]" in run(life, "state['n'] + 1")                  # the state of the run before
    assert "[result: 5]" in run(life, "return 5")                        # a 'return' of the model's own is the result
    with pytest.raises(Failed) as err:
        run(life, "x = 1\nimport os\nos.getcwd()")
    assert "refused: line 2: imports 'os'" in str(err.value)             # the model's line 2, not the script's
    assert not list((paths.WORKSPACE.path / "scripts").glob("*"))        # nothing put among the person's scripts
