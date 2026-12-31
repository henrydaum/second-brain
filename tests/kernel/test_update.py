"""sdk.app.update (kernel/update.py).

Tenet 4 (the policy decides): an update asks the person, never a mode, and the question names everything it throws
away. The files change only in apply(), which main.py calls once every plugin has stopped.
"""
import subprocess

import pytest

from kernel import Failed, paths, security, update
from kernel.dispatch import Dispatcher
from kernel.security import Chain


def git(folder, *args):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false", *args], cwd=folder, check=True,
                   capture_output=True)


def commit(folder, name, text, says):
    (folder / name).write_text(text)
    git(folder, "add", "-A")
    git(folder, "commit", "-qm", says)


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    hub, mine = tmp_path / "hub", tmp_path / "mine"
    hub.mkdir()
    git(hub, "init", "-q")
    commit(hub, "a.txt", "one", "first")
    git(tmp_path, "clone", "-q", str(hub), str(mine))
    monkeypatch.setattr(paths, "ROOT_DIR", mine)
    return hub, mine


def test_an_update_names_what_it_throws_away_and_waits_for_the_stop(checkout):
    hub, mine = checkout
    d, stops = Dispatcher(), []
    d.on_stop = lambda *a: stops.append(a)
    fn, rule = d.syscalls["app.update"]
    caller = d.caller(Chain("kernel"))
    (mine / "a.txt").write_text("my work")
    assert rule(caller, {}) is security.FREE and fn(caller) == {"restarting": False, "changes": []}    # nothing new
    assert stops == [] and (mine / "a.txt").read_text() == "my work"                                   # so nothing is lost
    commit(hub, "b.txt", "two", "a new thing")
    (mine / "notes.txt").write_text("mine too")
    asked = rule(caller, {})
    assert asked.person and all(w in asked.detail for w in ("a new thing", "a.txt", "notes.txt", "throws away"))
    (mine / "later.txt").write_text("written while the question was open")
    with pytest.raises(Failed) as err:
        fn(caller)
    assert err.value.code == "conflict" and stops == []
    rule(caller, {})
    assert fn(caller) == {"restarting": True, "changes": ["a new thing"]}
    assert (mine / "a.txt").read_text() == "my work" and not (mine / "b.txt").exists()                  # not before the stop
    update.apply(stops[0][1])
    commit(hub, "c.txt", "three", "another")
    assert rule(caller, {}).grant == (security.WHOLE,)                    # nothing to lose now: "always" may cover it
    (mine / "a.txt").write_text("my work again")
    assert rule(caller, {}).grant is None                                 # but never what throws work away
    git(mine, "checkout", "a.txt")
    assert (mine / "a.txt").read_text() == "one" and (mine / "b.txt").exists() and not (mine / "notes.txt").exists()
