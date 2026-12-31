"""Installing and uninstalling (tenet 7), with a fake pip.

The first load installs (pip after a yes, setting defaults, on_install); edits follow pip and settings;
deleting uninstalls (on_uninstall, settings, the packages only it added); nothing is uninstalled on a
guess. This is the newest part of the kernel, so it keeps broader coverage than the rest.
"""
import shutil
import textwrap

import pytest

from conftest import log_lines
from kernel import installs, paths, store
from kernel.dispatch import Dispatcher
from kernel.lifecycle import Lifecycle
from kernel.security import Chain
from kernel.syscalls import config
from kernel import Denied, Failed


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
    settings = settings if settings is not None else {"trace": {"type": "string", "default": ""}}
    body = f'''
        from kernel import Plugin, capability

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
    from kernel import Plugin, capability

    class Admin(Plugin):
        name = "admin"

        @capability("admin")
        def load(self, sdk, name):
            return sdk.plugins.load(name)

        @capability("admin")
        def uninstall(self, sdk, name):
            return sdk.plugins.uninstall(name)

        @capability("admin")
        def enable(self, sdk, name):
            return sdk.plugins.enable(name)

        @capability("admin")
        def disable(self, sdk, name):
            return sdk.plugins.disable(name)
''')


# --- installing ------------------------------------------------------------------------

def test_first_load_installs_and_a_second_does_nothing(life, pip, asker):
    write("tool", source("tool", pip=["already-here", "newpkg>=1"], settings={"trace": {"type": "string", "default": ""}, "n": {"type": "integer", "default": 3}}))
    store.update("settings", lambda s: s.__setitem__("tool.n", 7))          # the person's value is kept
    life.start()
    p = state(life, "tool")                       # unattended: pip needs a yes nobody could give
    assert p["state"] == "pending" and "approval" in p["error"]
    assert not p["installed"] and pip.runs == [] and installs.entry("tool") is None
    asker.answers = ["once"]
    life.load("tool", chain=Chain("user"))
    assert "tool" in asker.asked[0].title and "newpkg>=1" in asker.asked[0].detail
    assert [o[0] for o in asker.asked[0].options] == ["once", "always", "no", "never"]   # "always" covers the act
    assert pip.runs == [["install", "newpkg>=1"]]                                    # only the missing spec
    assert settings()["tool.trace"] == "il" and settings()["tool.n"] == 7            # on_install ran before on_load
    e = installs.entry("tool")
    assert e["pip"] == {"already-here": False, "newpkg>=1": True} and e["settings"] == ["trace", "n"]
    assert e["tree"] == "workspace" and e["path"].endswith("tool.py") and e["uninstall_hook"] is True
    assert (paths.DATA_DIR / "uninstall" / "tool" / "tool.py").is_file()
    assert state(life, "tool")["installed"] is True
    life.reload("tool")
    assert pip.runs == [["install", "newpkg>=1"]] and settings()["tool.trace"] == "ill"
    assert installs.entry("tool") == e


def test_a_failed_install_fails_the_load_and_does_not_count_as_installed(life, pip):
    pip.fail = "ERROR: No matching distribution found for nosuch"
    write("bad", source("bad", pip=["nosuch"], hooks=False))
    write("oops", source("oops", hooks=False, extra='''
        def on_install(self, sdk):
            raise RuntimeError("no")
    '''))
    store.write("settings", {"kernel.approval_mode": "yolo"})
    life.start()
    p = state(life, "bad")
    assert p["state"] == "failed" and "No matching distribution" in p["error"]     # pip's own last lines
    assert state(life, "oops")["state"] == "failed"
    assert not p["installed"] and not state(life, "oops")["installed"]


def test_an_install_that_fails_half_way_goes_on_from_there_and_leaves_nothing_behind(life, pip):
    store.write("settings", {"kernel.approval_mode": "yolo"})
    bad = "\ndef on_load(self, sdk):\n    raise RuntimeError('not yet')\n"
    write("late", source("late", pip=["one"], extra=bad))                     # installed; its on_load fails
    half = write("half", source("half", pip=["two"], extra=bad.replace("on_load", "on_install")))
    life.start()
    assert state(life, "late")["state"] == state(life, "half")["state"] == "failed"
    assert state(life, "late")["installed"] and not state(life, "half")["installed"]
    write("late", source("late", pip=["one"]))
    life.sync()
    assert state(life, "late")["state"] == "active" and settings()["late.trace"] == "il"    # on_install ran once
    write("half", source("half", pip=["two"]))
    life.sync()
    assert state(life, "half")["installed"] and settings()["half.trace"] == "il"            # it had not finished: run again
    assert sorted(pip.runs) == [["install", "one"], ["install", "two"]]
    write("half", source("half", pip=["two"], extra=bad))
    gone = write("gone", source("gone", pip=["three"], extra=bad.replace("on_load", "on_install")))
    life.sync()
    gone.unlink(), half.unlink()                                               # never got to run, yet cleaned up after
    life.sync()
    assert ["uninstall", "-y", "three"] in pip.runs and ["uninstall", "-y", "two"] in pip.runs
    assert installs.entry("gone") is None and "half.trace" not in settings()


def test_edits_follow_pip_and_settings(life, pip, asker):
    store.write("settings", {"kernel.approval_mode": "yolo"})
    write("ed", source("ed", pip=["one", "two"], settings={"a": {"type": "integer", "default": 1}, "b": {"type": "integer", "default": 2}, "c": {"type": "integer", "default": 3}, "trace": {"type": "string", "default": ""}}))
    life.start()
    assert pip.runs == [["install", "one", "two"]]
    store.update("settings", lambda s: s.update({"ed.b": 20, "ed.c": 30}))   # the person changed b and c, not a
    write("ed", source("ed", pip=["two", "three"], settings={"a": {"type": "integer", "default": 10}, "b": {"type": "integer", "default": 5}, "d": {"type": "integer", "default": 4}, "trace": {"type": "string", "default": ""}}))
    life.sync()
    assert pip.runs[1:] == [["install", "three"], ["uninstall", "-y", "one"]]
    s = settings()
    assert "ed.a" not in s and s["ed.b"] == 20 and "ed.d" not in s                       # only what someone changed
    assert s["ed.c"] == 30                                                   # left out by an edit: its value waits for uninstall
    assert config.values("ed", life.get("ed").manifest.settings) == {"a": 10, "b": 20, "d": 4, "trace": "ill"}
    assert s["ed.trace"] == "ill"                                            # not installed again
    e = installs.entry("ed")
    assert e["pip"] == {"two": True, "three": True} and e["settings"] == ["a", "b", "d", "trace", "c"]
    write("ed", source("ed", pip=["two>=2", "three"], settings={"a": {"type": "integer", "default": 10}, "b": {"type": "integer", "default": 5}, "d": {"type": "integer", "default": 4}, "trace": {"type": "string", "default": ""}}))
    life.sync()                                                              # a new version of the same package
    assert len(pip.runs) == 3 and installs.entry("ed")["pip"] == {"two>=2": True, "three": True}


# --- uninstalling ------------------------------------------------------------------------

def test_deleting_the_file_uninstalls_only_what_nobody_else_needs(life, pip, logfile, monkeypatch):
    monkeypatch.setattr(installs, "kernel_needs", lambda: {"pytest"})
    store.write("settings", {"kernel.approval_mode": "yolo"})
    write("other", source("other", pip=["shared"], hooks=False))
    path = write("gone", source("gone", pip=["shared", "mine", "already-here", "pytest"]))
    life.start()
    assert settings()["gone.trace"] == "il"
    path.unlink()
    life.sync()
    assert installs.entry("gone") is None and "gone.trace" not in settings()
    # not 'shared' (other declares it), not the preinstalled one, not the kernel's own
    assert pip.runs[-1] == ["uninstall", "-y", "mine"]
    assert any("goodbye from on_uninstall" in line for line in log_lines(logfile))
    assert not (paths.DATA_DIR / "uninstall" / "gone").exists()
    assert installs.entry("other") is not None


def test_a_same_named_copy_in_another_tree_keeps_what_they_share(life, asker):
    write("dup", source("dup", settings={"shared": {"type": "integer", "default": 1}}, hooks=False), tree="bundled")
    write("dup", source("dup", settings={"shared": {"type": "integer", "default": 1}, "own": {"type": "integer", "default": 2}}, hooks=False))
    write("mv", source("mv", hooks=False), tree="bundled")
    mv = write("mv", source("mv", hooks=False))
    write("admin", ADMIN)
    life.start()
    store.update("settings", lambda s: s.update({"mv.trace": "kept", "dup.shared": 5, "dup.own": 6}))
    mv.unlink()                                          # moving to the bundled copy only updates the entry
    life.sync()
    assert installs.entry("mv")["tree"] == "bundled" and settings()["mv.trace"] == "kept"
    assert installs.entry("dup")["tree"] == "workspace"
    asker.answers = ["once"]
    assert call(life, "admin.uninstall", "dup") == {"name": "dup", "uninstalled": True}
    assert settings().get("dup.shared") == 5 and "dup.own" not in settings()
    p = state(life, "dup")
    assert p["state"] == "pending" and not p["installed"]


def test_a_storage_folder_is_made_at_install_written_freely_by_its_owner_and_removed_at_uninstall(life, asker):
    f = write("keeper", source("keeper", hooks=False, extra='''
        storage = True

        @capability("keeper")
        def save(self, sdk, text):
            folder = sdk.paths.get("storage")
            sdk.fs.write(folder + "/note.txt", text)
            return folder
        '''))
    write("other", source("other", hooks=False, extra='''
        @capability("other")
        def poke(self, sdk, folder):
            sdk.fs.write(folder + "/x.txt", "x")
        '''))
    life.start()
    assert (paths.STORAGE / "keeper").is_dir()
    folder = call(life, "keeper.save", "hi")                       # its own: free, nobody asked
    assert (paths.STORAGE / "keeper" / "note.txt").read_text() == "hi" and asker.asked == []
    asker.answers = ["no"]
    with pytest.raises(Denied):
        call(life, "other.poke", folder)                           # another plugin's: asks, like any folder outside the workspace
    assert len(asker.asked) == 1
    f.unlink()
    life.sync()
    assert installs.entry("keeper") is None and not (paths.STORAGE / "keeper").exists()


def test_install_and_uninstall_on_request(life, asker):
    write("lazy", source("lazy", hooks=False))
    store.update("settings", lambda s: s.__setitem__("kernel.disabled", ["lazy"]))      # turned off: not loaded at startup
    write("keep", source("keep", hooks=False))
    store.write("installed", {"ghost": {"tree": "workspace", "path": "/nowhere/ghost.py", "pip": {}, "settings": {"x": 1},
                                        "uninstall_hook": False, "installed": ""}})
    store.update("settings", lambda s: s.__setitem__("ghost.x", 1))
    write("admin", ADMIN)
    life.start()
    assert state(life, "lazy")["installed"] is False
    with pytest.raises(Failed) as err:
        call(life, "admin.load", "lazy")                     # turned off: loading would run it
    assert err.value.code == "unavailable" and "turned off" in str(err.value)
    call(life, "admin.enable", "lazy")                         # turned on: its first load installs it
    e = installs.entry("lazy")
    assert e["path"].endswith("lazy.py") and state(life, "lazy")["installed"] is True
    call(life, "admin.load", "lazy")
    assert installs.entry("lazy") == e                         # installed already: nothing changes
    asker.answers = ["no"]                                     # uninstalling needs a yes
    with pytest.raises(Denied):
        call(life, "admin.uninstall", "keep")
    assert installs.entry("keep") is not None and state(life, "keep")["state"] == "active"
    assert installs.entry("ghost") is not None                 # the sweep refused: its path is outside the workspace
    asker.answers = ["once"]                                   # ...but the person can uninstall it, files gone or not
    call(life, "admin.uninstall", "ghost")
    assert installs.entry("ghost") is None and "ghost.x" not in settings()


def test_turned_off_stays_off_through_restarts_and_edits_and_leaves_no_trace(life, asker):
    quiet = write("quiet", source("quiet", hooks=False))
    draft = write("draft", source("draft", hooks=False))
    write("admin", ADMIN)
    store.update("settings", lambda s: s.__setitem__("kernel.disabled", ["draft"]))     # off before it ever ran
    life.start()
    assert state(life, "draft")["state"] == "pending" and installs.entry("draft") is None
    asker.answers = ["once"]                                   # turning off another plugin asks
    call(life, "admin.disable", "quiet")
    life.stop()                                                # (the fixture closes this one's dispatcher)
    life = Lifecycle(Dispatcher(answerer=asker))               # a restart is a new process: the list is read afresh
    life.start()
    write("quiet", source("quiet", hooks=False, extra="# edited\n"))
    life.sync()
    assert state(life, "quiet")["state"] == "pending" and state(life, "quiet")["enabled"] is False
    with pytest.raises(Failed):
        life.load("quiet")                                     # off means off: only enable turns it on
    assert call(life, "admin.enable", "quiet")["state"] == "active" and settings()["kernel.disabled"] == ["draft"]
    asker.answers = ["once"]
    call(life, "admin.disable", "quiet")
    quiet.unlink()                                             # installed: uninstalled, and forgotten with it
    draft.unlink()                                             # never installed: only its place on the list was left
    life.sync()
    assert "kernel.disabled" not in settings()
    life.stop()
    life.dispatcher.close()


def test_on_and_off_carry_what_depends_and_say_so(life, asker):
    write("base", source("base", hooks=False))
    write("mid", source("mid", hooks=False, extra="requires = ['base']\n"))
    write("top", source("top", hooks=False, extra="requires = ['mid']\n"))
    write("admin", ADMIN)
    life.start()
    asker.answers = ["once"]
    assert sorted(call(life, "admin.disable", "base")["also"]) == ["mid", "top"]
    assert "'mid' and 'top'" in asker.asked[-1].detail          # the person is told what stops with it
    assert state(life, "top")["state"] == "pending" and state(life, "top")["enabled"]   # stopped, not turned off
    asker.answers = ["once"]
    call(life, "admin.disable", "mid")
    asker.answers = ["no"]
    with pytest.raises(Denied):
        call(life, "admin.enable", "top")
    assert installs.disabled() == ["base", "mid"]               # a no turns nothing on
    asker.answers = ["once"]
    assert call(life, "admin.enable", "top")["also"] == ["base", "mid"]    # what it needs, needed first
    assert "'base' and 'mid'" in asker.asked[-1].detail
    assert all(state(life, n)["state"] == "active" for n in ("base", "mid", "top")) and installs.disabled() == []
    asked = len(asker.asked)
    call(life, "admin.enable", "top")                           # nothing to bring: no question
    assert len(asker.asked) == asked


# --- the startup sweep ------------------------------------------------------------------------

def test_startup_sweep_uninstalls_a_plugin_removed_while_away(life):
    path = write("away", source("away", hooks=False))
    life.start()
    life.stop()
    path.unlink()
    life.start()
    assert installs.entry("away") is None and "away.trace" not in settings()


@pytest.mark.parametrize("how", ["moved", "missing", "broken_same", "broken_other"])
def test_startup_sweep_refuses_when_in_doubt(life, logfile, how):
    path = write("doubt", source("doubt", hooks=False))
    life.start()
    store.update("settings", lambda s: s.__setitem__("doubt.trace", "kept"))
    life.stop()
    if how == "moved":                                 # recorded in a workspace that is not the current one
        store.update("installed", lambda d: d["doubt"].update(path="/somewhere/else/plugins/doubt.py"))
        path.unlink()
    elif how == "missing":                             # the tree's plugin folder is gone
        store.update("installed", lambda d: d["doubt"].update(tree="installed",
                     path=str(paths.INSTALLED.path / "plugins" / "doubt.py")))
        shutil.rmtree(paths.INSTALLED.path / "plugins")
        path.unlink()
    elif how == "broken_same":                         # a broken file is present, not gone
        path.write_text("this is not python (")
    else:                                              # a broken file of another name may be this plugin, renamed
        path.unlink()
        write("renamed", "this is not python (")
    life.start()
    assert installs.entry("doubt") is not None and settings()["doubt.trace"] == "kept"
    if how != "broken_same":
        assert any("keeping 'doubt' installed" in line for line in log_lines(logfile))


def test_a_renamed_plugin_stays_installed_under_its_new_name(life, pip, asker):
    path = write("alpha", source("alpha", pip=["left-pad"], settings={"color": {"type": "string", "default": "red"}, "trace": {"type": "string", "default": ""}}))
    life.start()
    asker.answers = ["once"]
    life.load("alpha", chain=Chain("user"))
    assert state(life, "alpha")["state"] == "active"
    store.update("settings", lambda s: s.__setitem__("alpha.color", "blue"))         # the person's value
    runs = len(pip.runs)
    path.write_text(source("beta", pip=["left-pad"], settings={"color": {"type": "string", "default": "red"}, "trace": {"type": "string", "default": ""}}))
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
