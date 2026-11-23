"""Loading and unloading plugins: the registry, the lifecycle's settle rule, the watcher."""
import textwrap
import threading
import time

import pytest

from conftest import log_lines
from floor import paths, policy, store, watcher
from floor.lifecycle import Lifecycle
from floor.dispatch import Dispatcher
from floor.policy import Chain
from floor.registry import State
from floor.run import Floor
from floor.watcher import Watcher
from secondbrain import Failed


def source(name, provides=(), requires=(), body="", extra=""):
    methods = "".join(f'''
    @capability("{cap}")
    def get(self, sdk):
        return {body or repr(name + " v1")}
''' if i == 0 else f'''
    @capability("{cap}")
    def also(self, sdk):
        return "{cap}"
''' for i, cap in enumerate(provides))
    return textwrap.dedent(f'''
        from secondbrain import Plugin, capability

        class P(Plugin):
            name = "{name}"
            requires = {list(requires)!r}
        ''') + methods + textwrap.indent(textwrap.dedent(extra), "    ")


def write(name, text, tree="workspace"):
    folder = paths.tree(tree).path / "plugins"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.py").write_text(text)
    return folder / f"{name}.py"


class Asker:
    def __init__(self, *answers):
        self.answers, self.asked = list(answers), []

    def __call__(self, dialog):
        self.asked.append(dialog.question)
        return self.answers.pop(0)


@pytest.fixture
def life(logfile):
    paths.ensure_layout()
    d = Dispatcher(answerer=Asker())
    life = Lifecycle(d)
    yield life
    life.stop()
    d.close()


def states(life):
    return {p["name"]: p["state"] for p in life.list()}


def call(life, method, *args, chain=None):
    return life.dispatcher.dispatch(chain or Chain("floor"), method, list(args), {})


# --- startup ----------------------------------------------------------------------------

def test_startup_loads_providers_before_the_plugins_that_need_them(life, logfile):
    write("a_report", source("a_report", ["report"], ["notes"], body="sdk.notes.get() + '!'"))
    write("m_notes", source("m_notes", ["notes"], ["db"], body="sdk.db.get().upper()"))
    write("z_db", source("z_db", ["db"]))
    life.start()
    assert states(life) == {"a_report": "active", "m_notes": "active", "z_db": "active"}
    assert call(life, "report.get") == "Z_DB V1!"
    loaded = [l.split("loaded ")[1].split()[0] for l in log_lines(logfile, "floor.boxes: loaded")]
    assert loaded == ["z_db", "m_notes", "a_report"]
    assert life.get("a_report").against == {"notes": "m_notes"}


def test_a_plugin_waits_for_what_it_requires(life):
    write("notes", source("notes", ["notes"], ["db"]))
    life.start()
    (entry,) = life.list()
    assert entry["state"] == "pending" and entry["error"] == "waiting for 'db' (no plugin provides it)"
    with pytest.raises(Failed, match="plugin 'notes' is pending \\(waiting for 'db'"):   # the caller is told why
        call(life, "notes.get")
    write("db", source("db", ["db"]))
    changes = life.sync()
    assert changes.added == ["db"] and states(life) == {"db": "active", "notes": "active"}


def test_plugins_that_require_each_other_stay_pending(life):
    write("a", source("a", ["a"], ["b"]))
    write("b", source("b", ["b"], ["a"]))
    life.start()
    assert states(life) == {"a": "pending", "b": "pending"}
    assert "provided by 'b', which is pending" in life.list()[0]["error"]


def test_a_file_that_is_not_a_loadable_plugin_is_listed_with_the_reason(life):
    bad = write("broken", "from secondbrain import Plugin\nclass P(Plugin):\n    name = 'broken'\n    def on_load(self, sdk):\n        eval('1')\n")
    write("nonsense", "def (:\n")
    life.start()
    listed = {p["name"]: p for p in life.list()}
    assert listed["broken"]["state"] == "failed" and "eval()" in listed["broken"]["error"]
    assert listed["nonsense"]["state"] == "failed" and "nonsense.py" in listed["nonsense"]["error"]
    bad.write_text(source("broken", ["fixed"]))
    life.sync()
    assert states(life)["broken"] == "active"


def test_an_edit_that_breaks_a_running_plugin_stops_it(life):
    db = write("db", source("db", ["db"]))
    write("notes", source("notes", ["notes"], ["db"]))
    life.start()
    db.write_text("import os\n" + source("db", ["db"]))
    life.sync()
    listed = {p["name"]: p for p in life.list()}
    assert listed["db"]["state"] == "failed" and "sdk.fs" in listed["db"]["error"] and listed["notes"]["state"] == "pending"
    db.write_text(source("db", ["db"]))
    life.sync()
    assert states(life) == {"db": "active", "notes": "active"}


def test_a_failed_load_is_left_alone_until_the_file_changes(life):
    path = write("shaky", source("shaky", ["shaky"], extra='''
        def on_load(self, sdk):
            raise RuntimeError("not today")
        '''))
    write("user", source("user", ["user"], ["shaky"]))
    life.start()
    listed = {p["name"]: p for p in life.list()}
    assert listed["shaky"]["state"] == "failed" and "not today" in listed["shaky"]["error"]
    assert listed["user"]["state"] == "pending" and "which is failed" in listed["user"]["error"]
    assert not life.sync()                                       # nothing changed: not retried
    path.write_text(source("shaky", ["shaky"]))
    life.sync()
    assert states(life) == {"shaky": "active", "user": "active"}


def test_two_plugins_cannot_provide_the_same_capability(life):
    write("one", source("one", ["db"]))
    write("two", source("two", ["db"]))
    life.start()
    listed = {p["name"]: p for p in life.list()}
    assert listed["one"]["state"] == "active"
    assert listed["two"]["state"] == "failed" and "already provided by 'one'" in listed["two"]["error"]


# --- edits and removals ---------------------------------------------------------------------

def test_an_edit_reloads_the_plugin_and_what_depends_on_it(life):
    db = write("db", source("db", ["db"]))
    write("notes", source("notes", ["notes"], ["db"], body="sdk.db.get()"))
    write("other", source("other", ["other"]))
    life.start()
    boxes = {n: life.get(n).box for n in ("db", "notes", "other")}
    db.write_text(source("db", ["db"], body="'db v2'"))
    changes = life.sync()
    assert changes.changed == ["db"] and states(life) == {"db": "active", "notes": "active", "other": "active"}
    assert call(life, "notes.get") == "db v2"
    assert life.get("db").box is not boxes["db"] and life.get("notes").box is not boxes["notes"]
    assert life.get("other").box is boxes["other"]                # untouched
    assert boxes["db"].dead and boxes["notes"].dead


def test_an_edit_can_add_and_remove_capabilities(life):
    db = write("db", source("db", ["db"]))
    write("sums", source("sums", ["sums"], ["calc"]))
    life.start()
    assert states(life) == {"db": "active", "sums": "pending"}
    db.write_text(source("db", ["db", "calc"]))
    life.sync()
    assert states(life) == {"db": "active", "sums": "active"} and call(life, "calc.also") == "calc"
    db.write_text(source("db", ["db"]))
    life.sync()
    assert states(life) == {"db": "active", "sums": "pending"}
    with pytest.raises(Failed) as err:
        call(life, "calc.also")
    assert err.value.code == "unavailable"


def test_removing_a_plugin_unloads_its_dependents_first(life, logfile):
    db = write("db", source("db", ["db"]))
    write("notes", source("notes", ["notes"], ["db"]))
    write("report", source("report", ["report"], ["notes"]))
    life.start()
    db.unlink()
    changes = life.sync()
    assert changes.removed == ["db"] and states(life) == {"notes": "pending", "report": "pending"}
    unloaded = [l.rsplit(" ", 1)[1] for l in log_lines(logfile, "floor.lifecycle: unloaded")]
    assert unloaded == ["report", "notes", "db"]
    assert "db" not in life.dispatcher.boxes and life.dispatcher.providers == {}


def test_a_workspace_draft_shadows_a_bundled_plugin_and_deleting_it_reveals_it(life):
    write("db", source("db", ["db"], body="'bundled'"), tree="bundled")
    life.start()
    assert call(life, "db.get") == "bundled" and life.get("db").tree == "bundled"
    draft = write("db", source("db", ["db"], body="'draft'"))
    life.sync()
    assert call(life, "db.get") == "draft" and life.get("db").tree == "workspace"
    draft.unlink()
    life.sync()
    assert call(life, "db.get") == "bundled" and life.get("db").tree == "bundled"


def test_a_broken_workspace_draft_still_shadows_the_bundled_plugin_and_says_so(life):
    write("db", source("db", ["db"], body="'bundled'"), tree="bundled")
    life.start()
    assert call(life, "db.get") == "bundled"
    draft = write("db", "import os\n" + source("db", ["db"], body="'draft'"))
    life.sync()
    listed = {p["name"]: p for p in life.list()}
    assert listed["db"]["state"] == "failed" and listed["db"]["tree"] == "workspace"
    assert "sdk.fs" in listed["db"]["error"] and "bundled" in listed["db"]["error"] and "not loaded" in listed["db"]["error"]
    with pytest.raises(Failed):
        call(life, "db.get")
    draft.write_text(source("db", ["db"], body="'draft'"))
    life.sync()
    assert call(life, "db.get") == "draft"
    draft.unlink()
    life.sync()
    assert call(life, "db.get") == "bundled" and life.get("db").tree == "bundled"


def test_a_broken_bundled_copy_does_not_hide_a_good_workspace_plugin(life):
    write("db", "def (:\n", tree="bundled")
    write("db", source("db", ["db"], body="'draft'"))
    life.start()
    assert call(life, "db.get") == "draft" and life.get("db").tree == "workspace"


# --- on request ----------------------------------------------------------------------------

def test_unload_on_request_holds_until_load(life):
    write("db", source("db", ["db"]))
    write("notes", source("notes", ["notes"], ["db"]))
    life.start()
    entry = life.unload("db")
    assert entry["state"] == "pending" and entry["error"] == "unloaded on request"
    assert states(life) == {"db": "pending", "notes": "pending"}
    life.sync()
    assert states(life)["db"] == "pending"                        # held: settling doesn't bring it back
    assert life.load("db")["state"] == "active"
    assert states(life) == {"db": "active", "notes": "active"}
    with pytest.raises(Failed) as err:
        life.load("nobody")
    assert err.value.code == "not_found"


CONTROL = '''
    @capability("control")
    def do(self, sdk, what: str, name: str):
        if what == "load":
            return sdk.plugins.load(name)
        if what == "unload":
            return sdk.plugins.unload(name)
        return sdk.plugins.reload(name)

    @capability("control")
    def seen(self, sdk):
        return [p["name"] + ":" + p["state"] for p in sdk.plugins.list()], sdk.available()
'''


def test_plugins_manage_plugins_through_the_sdk(life):
    write("db", source("db", ["db"]))
    write("control", source("control", [], extra=CONTROL))
    life.start()
    assert call(life, "control.do", "unload", "db")["state"] == "pending"
    listed, available = call(life, "control.seen")
    assert "db:pending" in listed and "db.get" not in available       # its SDK table was updated
    assert call(life, "control.do", "load", "db")["state"] == "active"
    assert "db.get" in call(life, "control.seen")[1]
    old = life.get("control").box
    answer = call(life, "control.do", "reload", "control")             # a plugin can't wait for its own stop
    assert answer["scheduled"] == "reload"
    deadline = time.monotonic() + 10
    while life.get("control").box is old or states(life)["control"] != "active":
        assert time.monotonic() < deadline
        time.sleep(0.05)


def test_code_that_needs_a_yes_waits_for_it(life):
    write("lite", "import sqlite3\n" + source("lite", ["lite"]))
    life.start()
    (entry,) = life.list()
    assert entry["state"] == "pending" and entry["error"].startswith("needs your approval") and "sqlite3" in entry["error"]
    person = life.dispatcher.dialogs.native[0]
    person.answers = ["once"]
    assert life.load("lite", chain=Chain("user"))["state"] == "active"
    assert person.asked[0].call == "load lite"


LITE = '''
import sqlite3
import threading
from secondbrain import Plugin, capability

class Lite(Plugin):
    name = "lite"

    @capability("lite")
    def answer(self, sdk) -> int:
        out = []
        ask = lambda: out.append(sqlite3.connect(":memory:").execute("select 40 + 2").fetchone()[0])
        worker = threading.Thread(target=ask)
        worker.start()
        worker.join()
        return out[0]
'''


def test_what_ships_with_the_app_is_trusted_as_it_is(life, logfile):
    """A bundled plugin is trusted and runs inline whatever it imports: nobody is asked, nothing is warned."""
    write("lite", LITE, tree="bundled")
    life.start()
    (entry,) = call(life, "plugins.list")
    assert entry["state"] == "active" and not entry["error"]
    assert (entry["tree"], entry["trusted"], entry["where"]) == ("bundled", True, "inline")
    assert life.dispatcher.dialogs.native[0].asked == []               # no approval question
    assert call(life, "lite.answer") == 42
    assert "floor.boxes: loaded lite (inline, bundled)" in log_lines(logfile, "floor.boxes")
    assert not [line for line in log_lines(logfile) if "isn't trusted" in line]


def test_the_same_code_in_the_workspace_is_untrusted_and_gets_a_process(life, logfile):
    write("lite", LITE)                                                # the same file, outside the bundled tree
    life.start()
    (entry,) = call(life, "plugins.list")
    assert (entry["tree"], entry["trusted"], entry["state"], entry["where"]) == ("workspace", False, "pending", None)
    assert entry["error"].startswith("needs your approval") and "sqlite3" in entry["error"] and "threading" in entry["error"]
    person = life.dispatcher.dialogs.native[0]
    person.answers = ["once"]
    assert life.load("lite", chain=Chain("user"))["state"] == "active"
    assert person.asked[0].call == "load lite"
    (entry,) = call(life, "plugins.list")
    assert (entry["tree"], entry["trusted"], entry["where"]) == ("workspace", False, "process")
    assert call(life, "lite.answer") == 42
    assert "floor.boxes: loaded lite (process, workspace)" in log_lines(logfile, "floor.boxes")
    assert [line for line in log_lines(logfile) if "lite: " in line and "isn't trusted" in line]


def test_a_crashed_plugin_fails_and_its_dependents_wait(life):
    write("db", "from platform import os\n" + source("db", ["db"], extra='''
        @capability("db")
        def crash(self, sdk):
            os.kill(os.getpid(), 9)
        '''))
    write("notes", source("notes", ["notes"], ["db"]))
    policy.remember("code", ["platform"])
    life.start()
    assert states(life) == {"db": "active", "notes": "active"}
    with pytest.raises(Failed):
        call(life, "db.crash")
    deadline = time.monotonic() + 10
    while states(life) != {"db": "failed", "notes": "pending"}:
        assert time.monotonic() < deadline, states(life)
        time.sleep(0.05)
    assert "exited with code" in life.list()[0]["error"]
    assert life.reload("db")["state"] == "active" and states(life)["notes"] == "active"


# --- shutdown -----------------------------------------------------------------------------

def test_stop_unloads_everything_dependents_first(life, logfile):
    write("db", source("db", ["db"]))
    write("notes", source("notes", ["notes"], ["db"]))
    write("alone", source("alone", ["alone"]))
    life.start()
    life.stop()
    unloaded = [l.rsplit(" ", 1)[1] for l in log_lines(logfile, "floor.lifecycle: unloaded")]
    assert set(unloaded) == {"db", "notes", "alone"} and unloaded.index("notes") < unloaded.index("db")
    assert life.dispatcher.boxes == {} and all(r.state is State.PENDING for r in life.registry.records.values())


@pytest.mark.parametrize("tree", ["workspace", "bundled"])      # a process box, and an inline one
def test_stop_does_not_wait_out_a_hanging_on_load(life, monkeypatch, tree):
    import floor.boxes
    monkeypatch.setattr(floor.boxes, "LOAD_TIMEOUT", 30.0)
    write("stuck", "import time\n" + source("stuck", ["stuck"], extra="def on_load(self, sdk):\n    time.sleep(60)\n"), tree)
    write("after", source("after", ["after"]), tree)
    write("quick", source("quick", ["quick"]), tree)
    life._thread = threading.Thread(target=life._work, name="lifecycle", daemon=True)    # start() would wait for the load
    life._thread.start()
    life.sync(wait=False)
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and not (states(life).get("stuck") == "loading" and "stuck" in life.dispatcher.boxes):
        time.sleep(0.05)                            # its box is up (before that there is nothing to cut short)
    assert states(life)["stuck"] == "loading"
    start = time.monotonic()
    life.stop()
    assert time.monotonic() - start < 10
    assert life.dispatcher.boxes == {} and states(life)["stuck"] == "failed"
    assert "cut short" in life.registry.records["stuck"].error


# --- the watcher ------------------------------------------------------------------------------

def test_the_watcher_reports_a_plugin_once_it_is_quiet(data_dir):
    paths.ensure_layout()
    seen = []
    w = Watcher(seen.append)
    w._previous = watcher.look()
    w._reported = dict(w._previous)
    assert w.check() is None and seen == []                       # nothing changed
    path = write("new", "x = 1\n")
    assert w.check() is None                                      # changed, but maybe still being written
    assert w.check() == {"added": [str(path)], "changed": [], "removed": [], "changing": []}
    assert w.check() is None                                      # reported once
    path.write_text("x = 22\n")
    w.check()
    assert w.check()["changed"] == [str(path)]
    path.unlink()
    w.check()
    assert w.check()["removed"] == [str(path)] and len(seen) == 3
    assert w.check(force=True) == {"added": [], "changed": [], "removed": [], "changing": []}


def test_a_plugin_that_keeps_changing_does_not_hold_up_the_others(life):
    paths.ensure_layout()
    reports = []
    w = Watcher(reports.append)
    w._previous = watcher.look()
    w._reported = dict(w._previous)
    life.start()
    busy = write("busy", source("busy", ["busy"]))
    calm = write("calm", source("calm", ["calm"]))
    for i in range(3):
        busy.write_text(source("busy", ["busy"]) + "#" * (i + 1))  # still being written at every look
        found = w.check()
        if found:
            life.sync(hold=tuple(found["changing"]))
    assert reports == [{"added": [str(calm)], "changed": [], "removed": [], "changing": [str(busy)]}]
    assert states(life) == {"calm": "active"}                      # busy is left alone until it is quiet
    found = w.check()                                              # quiet now: the same on two looks
    assert found["added"] == [str(busy)] and found["changing"] == []
    life.sync(hold=tuple(found["changing"]))
    assert states(life) == {"busy": "active", "calm": "active"}


def answer(life, method):
    """What a call answers, or None while its plugin is between unload and load."""
    try:
        return call(life, method)
    except Failed:
        return None


def wait_for(check, seconds=15):
    deadline = time.monotonic() + seconds
    while not check():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.05)


def test_the_running_floor_follows_the_folders(logfile):
    floor = Floor(watch_interval=0.1)
    db = write("db", source("db", ["db"]))
    floor.start()
    try:
        assert states(floor.lifecycle) == {"db": "active"}
        write("notes", source("notes", ["notes"], ["db"], body="sdk.db.get()"))       # created
        wait_for(lambda: states(floor.lifecycle).get("notes") == "active")
        db.write_text(source("db", ["db"], body="'edited'"))                          # edited
        wait_for(lambda: answer(floor.lifecycle, "notes.get") == "edited")
        folder = paths.WORKSPACE.path / "plugins" / "pack"                            # a folder plugin
        folder.mkdir()
        (folder / "helper.py").write_text("WORD = 'packed'\n")
        (folder / "plugin.py").write_text("from .helper import WORD\n" + source("pack", ["pack"], body="WORD"))
        wait_for(lambda: states(floor.lifecycle).get("pack") == "active")
        (folder / "helper.py").write_text("WORD = 'repacked'\n")                     # editing a helper reloads it
        wait_for(lambda: answer(floor.lifecycle, "pack.get") == "repacked")
        db.unlink()                                                                  # deleted
        wait_for(lambda: states(floor.lifecycle) == {"notes": "pending", "pack": "active"})
    finally:
        floor.stop()
    assert floor.dispatcher.boxes == {}


def test_the_active_workspace_is_a_setting(tmp_path, logfile):
    floor = Floor(watch_interval=0.1)
    write("old", source("old", ["old"]))
    floor.start()
    try:
        other = tmp_path / "elsewhere"
        (other / "plugins").mkdir(parents=True)
        (other / "plugins" / "new.py").write_text(source("new", ["new"]))
        store.update("settings", lambda s: s.__setitem__("floor.workspace", str(other)))
        wait_for(lambda: states(floor.lifecycle) == {"new": "active"})
        assert paths.WORKSPACE.path == other and floor.lifecycle.get("new").tree == "workspace"
    finally:
        floor.stop()


def test_shutdown_and_restart_ask_the_floor_to_stop(logfile):
    floor = Floor()
    floor.start()
    try:
        assert floor.wait(timeout=0.01) is False
        assert call(floor.lifecycle, "app.restart") == "Restarting."
        assert floor.wait(timeout=1) is True
    finally:
        floor.stop()
