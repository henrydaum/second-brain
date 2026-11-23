"""Installing and uninstalling plugins (floor/installs.py), with a fake pip."""
import json
import shutil
import textwrap

import pytest

from conftest import log_lines
from floor import installs, paths, store
from floor.dispatch import Dispatcher
from floor.lifecycle import Lifecycle
from floor.policy import Chain
from secondbrain import Denied


class Asker:
    def __init__(self, *answers):
        self.answers, self.asked = list(answers), []

    def __call__(self, dialog):
        self.asked.append(dialog.question)
        return self.answers.pop(0)


class Pip:
    """Stands in for pip: records each run; 'present' are the distributions the interpreter has."""
    def __init__(self, *present):
        self.present, self.runs, self.fail = {installs.dist(p) for p in present}, [], ""

    def __call__(self, args):
        self.runs.append(args[3:])
        if self.fail:
            return 1, "Collecting x\n" + self.fail
        names = {installs.dist(s) for s in args[4:] if not s.startswith("-")}
        self.present = self.present | names if args[3] == "install" else self.present - names
        return 0, ""


@pytest.fixture
def pip(monkeypatch):
    fake = Pip("already-here")
    monkeypatch.setattr(installs, "PIP", fake)
    monkeypatch.setattr(installs, "present", lambda spec: installs.dist(spec) in fake.present)
    return fake


@pytest.fixture
def asker():
    return Asker()


@pytest.fixture
def life(logfile, pip, asker):
    paths.ensure_layout()
    d = Dispatcher(answerer=asker)
    life = Lifecycle(d)
    yield life
    life.stop()
    d.close()


def source(name, pip=(), settings=None, hooks=True, extra=""):
    settings = settings if settings is not None else {"trace": {"default": ""}}
    body = f'''
        from secondbrain import Plugin, capability

        class P(Plugin):
            name = "{name}"
            pip = {list(pip)!r}
            settings = {settings!r}

            @capability("{name}")
            def ping(self, sdk):
                return "pong"
        '''
    if hooks:
        body += '''
            def on_install(self, sdk):
                sdk.config.write("trace", sdk.config.read("trace") + "i")

            def on_load(self, sdk):
                sdk.config.write("trace", sdk.config.read("trace") + "l")

            def on_uninstall(self, sdk):
                sdk.log.info("goodbye from on_uninstall")
        '''
    return textwrap.dedent(body) + textwrap.indent(textwrap.dedent(extra), "    ")


def write(name, text, tree="workspace"):
    folder = paths.tree(tree).path / "plugins"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.py").write_text(text)
    return folder / f"{name}.py"


def state(life, name):
    return next(p for p in life.list() if p["name"] == name)


def settings():
    return store.read("settings")


def call(life, method, *args, chain=None):
    return life.dispatcher.dispatch(chain or Chain("user"), method, list(args), {})


ADMIN = textwrap.dedent('''
    from secondbrain import Plugin, capability

    class Admin(Plugin):
        name = "admin"

        @capability("admin")
        def install(self, sdk, name):
            return sdk.plugins.install(name)

        @capability("admin")
        def uninstall(self, sdk, name):
            return sdk.plugins.uninstall(name)
''')


# --- installing ------------------------------------------------------------------------

def test_first_load_installs_and_a_second_does_nothing(life, pip, asker):
    write("tool", source("tool", pip=["already-here", "newpkg>=1"], settings={"trace": {"default": ""}, "n": {"default": 3}}))
    store.update("settings", lambda s: s.__setitem__("tool.n", 7))          # the person's value is kept
    life.start()
    p = state(life, "tool")                       # unattended: pip needs a yes nobody could give
    assert p["state"] == "pending" and p["error"].startswith("needs your approval: install Python packages for tool")
    assert not p["installed"] and pip.runs == [] and installs.entry("tool") is None
    asker.answers = ["once"]
    life.load("tool", chain=Chain("user"))
    assert asker.asked[0].title == "Install Python packages for 'tool'" and "newpkg>=1" in asker.asked[0].detail
    assert [o[0] for o in asker.asked[0].options] == ["once", "always", "no", "never"]   # "always" covers the act
    assert pip.runs == [["install", "newpkg>=1"]]                                    # only the missing spec
    assert settings()["tool.trace"] == "il" and settings()["tool.n"] == 7            # on_install ran before on_load
    e = installs.entry("tool")
    assert e["pip"] == {"already-here": False, "newpkg>=1": True} and e["settings"] == {"trace": "", "n": 3}
    assert e["tree"] == "workspace" and e["path"].endswith("tool.py") and e["uninstall_hook"] is True
    assert (paths.DATA_DIR / "uninstall" / "tool" / "tool.py").is_file()
    assert state(life, "tool")["installed"] is True
    life.reload("tool")
    assert pip.runs == [["install", "newpkg>=1"]] and settings()["tool.trace"] == "ill"
    assert installs.entry("tool") == e


def test_pip_failure_fails_the_load_with_pips_last_lines(life, pip):
    pip.fail = "ERROR: No matching distribution found for nosuch"
    write("bad", source("bad", pip=["nosuch"], hooks=False))
    store.write("settings", {"floor.approval_mode": "yolo"})
    life.start()
    p = state(life, "bad")
    assert p["state"] == "failed" and "No matching distribution found for nosuch" in p["error"]
    assert installs.entry("bad") is None


def test_a_failing_on_install_records_nothing(life):
    write("oops", source("oops", hooks=False, extra='''
        def on_install(self, sdk):
            raise RuntimeError("no")
    '''))
    life.start()
    assert state(life, "oops")["state"] == "failed" and installs.entry("oops") is None


def test_edits_follow_pip_and_settings(life, pip, asker):
    store.write("settings", {"floor.approval_mode": "yolo"})
    write("ed", source("ed", pip=["one", "two"], settings={"a": {"default": 1}, "b": {"default": 2}, "c": {"default": 3}, "trace": {"default": ""}}))
    life.start()
    assert pip.runs == [["install", "one", "two"]]
    store.update("settings", lambda s: s.__setitem__("ed.b", 20))            # the person changed b, not a
    write("ed", source("ed", pip=["two", "three"], settings={"a": {"default": 10}, "b": {"default": 5}, "d": {"default": 4}, "trace": {"default": ""}}))
    life.sync()
    assert pip.runs[1:] == [["install", "three"], ["uninstall", "-y", "one"]]
    s = settings()
    assert s["ed.a"] == 10 and s["ed.b"] == 20 and s["ed.d"] == 4 and "ed.c" not in s
    assert s["ed.trace"] == "ill"                                            # not installed again
    e = installs.entry("ed")
    assert e["pip"] == {"two": True, "three": True} and e["settings"] == {"a": 10, "b": 5, "d": 4, "trace": ""}


# --- uninstalling ------------------------------------------------------------------------

def test_deleting_the_file_uninstalls(life, pip, logfile):
    store.write("settings", {"floor.approval_mode": "yolo"})
    write("other", source("other", pip=["shared"], hooks=False))
    path = write("gone", source("gone", pip=["shared", "mine", "already-here"]))
    life.start()
    assert settings()["gone.trace"] == "il"
    path.unlink()
    life.sync()
    assert installs.entry("gone") is None and "gone.trace" not in settings()
    assert pip.runs[-1] == ["uninstall", "-y", "mine"]          # not 'shared' (other declares it), not the preinstalled one
    assert any("goodbye from on_uninstall" in line for line in log_lines(logfile))
    assert not (paths.DATA_DIR / "uninstall" / "gone").exists()
    assert installs.entry("other") is not None


def test_the_floors_own_distributions_are_never_uninstalled(life, pip, monkeypatch):
    monkeypatch.setattr(installs, "floor_needs", lambda: {"pytest"})
    store.write("settings", {"floor.approval_mode": "yolo"})
    path = write("t", source("t", pip=["pytest"], hooks=False))
    life.start()
    assert installs.entry("t")["pip"] == {"pytest": True}
    path.unlink()
    life.sync()
    assert installs.entry("t") is None and pip.runs == [["install", "pytest"]]


def test_a_same_named_plugin_in_another_tree_keeps_shared_settings(life, asker):
    write("dup", source("dup", settings={"shared": {"default": 1}}, hooks=False), tree="bundled")
    write("dup", source("dup", settings={"shared": {"default": 1}, "own": {"default": 2}}, hooks=False))
    write("admin", ADMIN)
    life.start()
    assert installs.entry("dup")["tree"] == "workspace"
    asker.answers = ["once"]
    assert call(life, "admin.uninstall", "dup") == {"name": "dup", "uninstalled": True}
    assert asker.asked[-1].title == "Uninstall 'dup'"
    assert settings().get("dup.shared") == 1 and "dup.own" not in settings()
    p = state(life, "dup")
    assert p["state"] == "pending" and not p["installed"] and "uninstalled on request" in p["error"]


def test_moving_to_a_same_named_copy_only_updates_the_entry(life):
    write("mv", source("mv", hooks=False), tree="bundled")
    path = write("mv", source("mv", hooks=False))
    life.start()
    path.unlink()
    life.sync()
    e = installs.entry("mv")
    assert e["tree"] == "bundled" and "mv.trace" in settings()


def test_uninstall_is_refused_without_a_yes(life, asker):
    write("keep", source("keep", hooks=False))
    write("admin", ADMIN)
    life.start()
    asker.answers = ["no"]
    with pytest.raises(Denied):
        call(life, "admin.uninstall", "keep")
    assert installs.entry("keep") is not None and state(life, "keep")["state"] == "active"


def test_plugins_install_returns_the_entry(life, asker):
    write("lazy", source("lazy", hooks=False, extra="autoload = False\n"))
    write("admin", ADMIN)
    life.start()
    assert state(life, "lazy")["installed"] is False
    e = call(life, "admin.install", "lazy")
    assert e["path"].endswith("lazy.py") and state(life, "lazy")["installed"] is True
    assert call(life, "admin.install", "lazy") == e          # installed: reconciled, nothing changes


# --- the startup sweep ------------------------------------------------------------------------

def restart(life):
    life.stop()
    life.start()


def test_startup_sweep_uninstalls_a_plugin_removed_while_away(life):
    path = write("away", source("away", hooks=False))
    life.start()
    life.stop()
    path.unlink()
    life.start()
    assert installs.entry("away") is None and "away.trace" not in settings()


@pytest.mark.parametrize("how", ["moved", "missing", "outside", "broken_same", "broken_other"])
def test_startup_sweep_refuses_when_in_doubt(life, logfile, how):
    path = write("doubt", source("doubt", hooks=False))
    life.start()
    life.stop()
    if how == "moved":                                 # recorded in a workspace that is not the current one
        store.update("installed", lambda d: d["doubt"].update(path="/somewhere/else/plugins/doubt.py"))
        path.unlink()
    elif how == "missing":                             # the tree's plugin folder is gone
        store.update("installed", lambda d: d["doubt"].update(tree="installed",
                     path=str(paths.INSTALLED.path / "plugins" / "doubt.py")))
        shutil.rmtree(paths.INSTALLED.path / "plugins")
        path.unlink()
    elif how == "outside":
        store.update("installed", lambda d: d["doubt"].update(path=str(paths.DATA_DIR / "doubt.py")))
        path.unlink()
    elif how == "broken_same":                         # a broken file is present, not gone
        path.write_text("this is not python (")
    else:                                              # a broken file of another name may be this plugin, renamed
        path.unlink()
        write("renamed", "this is not python (")
    life.start()
    assert installs.entry("doubt") is not None and "doubt.trace" in settings()
    if how != "broken_same":
        assert any("keeping 'doubt' installed" in line for line in log_lines(logfile))


def test_renaming_a_plugin_uninstalls_the_old_name(life):
    path = write("first", source("first", hooks=False))
    life.start()
    path.write_text(source("second", hooks=False))
    life.sync()
    assert installs.entry("first") is None and installs.entry("second") is not None


def test_uninstall_of_a_plugin_whose_files_are_gone(life, asker):
    store.write("installed", {"ghost": {"tree": "workspace", "path": "/nowhere/ghost.py", "pip": {}, "settings": {"x": 1},
                                        "uninstall_hook": False, "installed": ""}})
    store.update("settings", lambda s: s.__setitem__("ghost.x", 1))
    write("admin", ADMIN)
    life.start()                                       # the sweep refuses: the path is outside the workspace
    assert installs.entry("ghost") is not None
    asker.answers = ["once"]
    call(life, "admin.uninstall", "ghost")
    assert installs.entry("ghost") is None and "ghost.x" not in settings()


def test_a_renamed_plugin_stays_installed_under_its_new_name(life, pip, asker):
    path = write("alpha", source("alpha", pip=["left-pad"], settings={"color": {"default": "red"}, "trace": {"default": ""}}))
    life.start()
    asker.answers = ["once"]
    life.load("alpha", chain=Chain("user"))
    assert state(life, "alpha")["state"] == "active"
    store.update("settings", lambda s: s.__setitem__("alpha.color", "blue"))         # the person's value
    runs = len(pip.runs)
    path.write_text(source("beta", pip=["left-pad"], settings={"color": {"default": "red"}, "trace": {"default": ""}}))
    life.sync()
    assert state(life, "beta")["state"] == "active"
    assert "alpha" not in installs.entries() and "beta" in installs.entries()
    assert settings()["beta.color"] == "blue" and "alpha.color" not in settings()
    assert len(pip.runs) == runs                                                  # nothing uninstalled, nothing installed
    assert settings()["beta.trace"].count("i") == 1                               # on_install did not run again


def test_always_allowing_pip_installs_covers_the_next_plugin(logfile, pip):
    paths.ensure_layout()
    asker = Asker("always")
    d = Dispatcher(answerer=asker)
    life = Lifecycle(d)
    try:
        write("one", source("one", pip=["left-pad"], hooks=False))
        life.start()
        life.load("one", chain=Chain("user"))
        assert state(life, "one")["state"] == "active" and len(asker.asked) == 1
        write("two", source("two", pip=["other-pkg"], hooks=False))                # a different package: no question either
        life.sync()
        life.load("two", chain=Chain("user"))
        assert state(life, "two")["state"] == "active" and len(asker.asked) == 1  # no second question
    finally:
        life.stop()
        d.close()
