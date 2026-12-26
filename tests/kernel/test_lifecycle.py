"""The lifecycle's settle rule (tenet 6), shutdown order, and trust at load time (tenet 2).

A plugin runs only while everything it requires is provided by an active plugin; an edit reloads it and
its dependents; a deletion unloads dependents first; workspace shadows bundled; stop unloads dependents
first and does not hang. One or a few tripwires per promise — the kernel here is stable.
"""
import textwrap
import threading
import time

import pytest

from conftest import log_lines
from kernel import paths, security
from kernel.lifecycle import Lifecycle
from kernel.dispatch import Dispatcher
from kernel.security import Chain
from kernel.registry import State
from kernel.run import Kernel
from kernel import Failed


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
        from kernel import Plugin, capability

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
    return life.dispatcher.dispatch(chain or Chain("kernel"), method, list(args), {})


# --- the settle rule -------------------------------------------------------------------------

def test_a_plugin_runs_only_while_what_it_requires_is_provided(life, logfile):
    write("a_report", source("a_report", ["report"], ["notes"], body="sdk.notes.get() + '!'"))
    write("m_notes", source("m_notes", ["notes"], ["db"], body="sdk.db.get().upper()"))
    write("z_db", source("z_db", ["db"]))
    write("waits", source("waits", ["waits"], ["missing"]))
    write("cyc_a", source("cyc_a", ["cyc_a"], ["cyc_b"]))                  # requiring each other: neither runs
    write("cyc_b", source("cyc_b", ["cyc_b"], ["cyc_a"]))
    write("zz_dup", source("zz_dup", ["db"]))                                     # a capability has one provider
    life.start()
    assert states(life) == {"a_report": "active", "m_notes": "active", "z_db": "active", "waits": "pending",
                            "cyc_a": "pending", "cyc_b": "pending", "zz_dup": "failed"}
    assert call(life, "report.get") == "Z_DB V1!"
    loaded = [l.split("loaded ")[1].split()[0] for l in log_lines(logfile, "kernel.boxes: loaded")]
    assert loaded.index("z_db") < loaded.index("m_notes") < loaded.index("a_report")   # providers first
    assert life.get("a_report").against == {"notes": "m_notes"}
    with pytest.raises(Failed, match="pending"):                           # the caller is told why
        call(life, "waits.get")
    write("missing", source("missing", ["missing"]))
    changes = life.sync()
    assert changes.added == ["missing"] and states(life)["waits"] == "active"


def test_a_broken_plugin_fails_its_dependents_wait_and_fixing_the_file_brings_them_back(life):
    bad = write("broken", "from kernel import Plugin\nclass P(Plugin):\n    name = 'broken'\n    def on_load(self, sdk):\n        eval('1')\n")
    write("nonsense", "def (:\n")
    shaky = write("shaky", source("shaky", ["shaky"], extra='''
        def on_load(self, sdk):
            raise RuntimeError("not today")
        '''))
    write("needy", source("needy", ["needy"], ["shaky"]))
    life.start()
    listed = {p["name"]: p for p in life.list()}
    assert listed["broken"]["state"] == "failed" and "eval()" in listed["broken"]["error"]
    assert listed["nonsense"]["state"] == "failed" and "nonsense.py" in listed["nonsense"]["error"]
    assert listed["shaky"]["state"] == "failed" and listed["needy"]["state"] == "pending"
    assert not life.sync()                                                 # nothing changed: not retried
    bad.write_text(source("broken", ["fixed"]))
    shaky.write_text(source("shaky", ["shaky"]))
    life.sync()
    assert states(life) == {"broken": "active", "nonsense": "failed", "shaky": "active", "needy": "active"}
    shaky.write_text("import os\n" + source("shaky", ["shaky"]))          # an edit that breaks a running plugin:
    life.sync()                                                            # the last good copy keeps running
    assert states(life)["shaky"] == "active" and states(life)["needy"] == "active"
    assert "last good copy" in {p["name"]: p for p in life.list()}["shaky"]["error"]
    life.reload("shaky")                                                   # until it stops: then it fails, and its dependents wait
    assert states(life)["shaky"] == "failed" and states(life)["needy"] == "pending"


def test_a_plugin_that_failed_on_its_provider_is_tried_again_when_the_provider_is_back(life):
    write("db", source("db", ["db"], body="1 / 0"))
    write("notes", source("notes", ["notes"], ["db"], extra='''
        def on_load(self, sdk):
            sdk.db.get()
        '''))
    write("report", source("report", ["report"], ["notes"]))
    life.start()
    assert states(life) == {"db": "active", "notes": "failed", "report": "pending"}
    write("db", source("db", ["db"]))
    life.sync()
    assert states(life) == {"db": "active", "notes": "active", "report": "active"}


def test_a_crashed_plugin_fails_and_its_dependents_wait(life):
    write("db", "from platform import os\n" + source("db", ["db"], extra='''
        @capability("db")
        def crash(self, sdk):
            os.kill(os.getpid(), 9)
        '''))
    write("notes", source("notes", ["notes"], ["db"]))
    security.remember("code", ["platform"])
    life.start()
    assert states(life) == {"db": "active", "notes": "active"}
    with pytest.raises(Failed):
        call(life, "db.crash")
    for n in range(3):                                                     # started again three times, then left failed
        wait_for(lambda: life.get("db").crashes == n + 1 and states(life) == {"db": "active", "notes": "active"})
        with pytest.raises(Failed):
            call(life, "db.crash")
    wait_for(lambda: states(life) == {"db": "failed", "notes": "pending"})
    assert life.reload("db")["state"] == "active" and states(life)["notes"] == "active"


def test_an_edit_reloads_the_plugin_and_what_depends_on_it(life):
    db = write("db", source("db", ["db"]))
    write("notes", source("notes", ["notes"], ["db"], body="sdk.db.get()"))
    write("other", source("other", ["other"]))
    write("sums", source("sums", ["sums"], ["calc"]))
    life.start()
    boxes = {n: life.get(n).box for n in ("db", "notes", "other")}
    db.write_text(source("db", ["db", "calc"], body="'db v2'"))            # new code, and a new capability
    changes = life.sync()
    assert changes.changed == ["db"] and set(states(life).values()) == {"active"}
    assert call(life, "notes.get") == "db v2" and call(life, "calc.also") == "calc"
    assert life.get("db").box is not boxes["db"] and life.get("notes").box is not boxes["notes"]
    assert life.get("other").box is boxes["other"]                         # untouched
    assert boxes["db"].dead and boxes["notes"].dead
    db.write_text(source("db", ["db"]))                                    # the capability is taken away again
    life.sync()
    assert states(life)["sums"] == "pending"
    with pytest.raises(Failed) as err:
        call(life, "calc.also")
    assert err.value.code == "unavailable"


def test_deletion_and_shutdown_unload_dependents_first(life, logfile):
    db = write("db", source("db", ["db"]))
    write("notes", source("notes", ["notes"], ["db"]))
    write("report", source("report", ["report"], ["notes"]))
    write("alone", source("alone", ["alone"]))
    life.start()
    db.unlink()
    changes = life.sync()
    assert changes.removed == ["db"] and states(life) == {"notes": "pending", "report": "pending", "alone": "active"}
    unloaded = [l.rsplit(" ", 1)[1] for l in log_lines(logfile, "kernel.lifecycle: unloaded")]
    assert unloaded == ["report", "notes", "db"]
    assert "db" not in life.dispatcher.boxes and "db" not in life.dispatcher.providers
    write("db", source("db", ["db"]))
    life.sync()
    life.stop()
    unloaded = [l.rsplit(" ", 1)[1] for l in log_lines(logfile, "kernel.lifecycle: unloaded")][3:]
    assert set(unloaded) == {"db", "notes", "report", "alone"}
    assert unloaded.index("report") < unloaded.index("notes") < unloaded.index("db")
    assert life.dispatcher.boxes == {} and all(r.state is State.PENDING for r in life.registry.records.values())


def test_the_workspace_shadows_bundled_even_when_broken(life, logfile):
    write("db", source("db", ["db"], body="'bundled'"), tree="bundled")
    write("other", "def (:\n", tree="bundled")                             # a broken bundled copy hides nothing
    write("other", source("other", ["other"], body="'draft'"))
    life.start()
    assert call(life, "db.get") == "bundled" and call(life, "other.get") == "draft"
    draft = write("db", "import os\n" + source("db", ["db"], body="'draft'"))
    life.sync()
    listed = {p["name"]: p for p in life.list()}
    assert listed["db"]["state"] == "failed" and listed["db"]["tree"] == "workspace"   # broken, yet it shadows
    assert "bundled" in listed["db"]["error"]                              # ...and says the bundled one is not loaded
    with pytest.raises(Failed):
        call(life, "db.get")
    draft.write_text(source("db", ["db"], body="'draft'"))
    life.sync()
    assert call(life, "db.get") == "draft" and life.get("db").tree == "workspace"
    said = {p["name"]: p for p in life.list()}["db"]["notes"] + call(life, "plugins.validate", str(draft))["warnings"]
    assert sum("instead of the bundled" in note for note in said) == 2     # never without a word
    assert any("instead of the bundled plugin 'db'" in line for line in log_lines(logfile))
    draft.unlink()                                                          # deleting the draft reveals the bundled one
    life.sync()
    assert call(life, "db.get") == "bundled" and life.get("db").tree == "bundled"


def test_two_providers_of_one_capability_the_bundled_one_runs_and_the_other_follows_it(life):
    write("web", source("web", ["web"], body="'bundled'"), tree="bundled")
    write("aaa", source("aaa", ["web"], body="'copy'"))                    # first by name, yet the bundled one wins
    life.start()
    assert states(life) == {"web": "active", "aaa": "failed"} and call(life, "web.get") == "bundled"
    life.unload("web")                                                      # the winner gone, the other loads by itself
    assert states(life) == {"web": "pending", "aaa": "active"} and call(life, "web.get") == "copy"
    write("zed", source("zed", ["web"], body="'late'"))                    # the running one keeps it through an edit
    life.sync()
    write("aaa", source("aaa", ["web"], body="'copy, edited'"))
    life.sync()
    assert states(life)["zed"] == "failed" and call(life, "web.get") == "copy, edited"


# --- on request ----------------------------------------------------------------------------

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
    write("notes", source("notes", ["notes"], ["db"]))
    write("control", source("control", [], extra=CONTROL))
    life.start()
    assert call(life, "control.do", "unload", "db")["state"] == "pending"
    listed, available = call(life, "control.seen")
    assert "db:pending" in listed and "notes:pending" in listed and "db.get" not in available
    life.sync()
    assert states(life)["db"] == "pending"                                 # held: settling doesn't bring it back
    assert call(life, "control.do", "load", "db")["state"] == "active"
    assert "db.get" in call(life, "control.seen")[1] and states(life)["notes"] == "active"
    old = life.get("control").box
    answer = call(life, "control.do", "reload", "control")                 # a plugin can't wait for its own stop
    assert answer["scheduled"] == "reload"
    wait_for(lambda: life.get("control").box is not old and states(life)["control"] == "active")


# --- trust at load time (tenet 2) ------------------------------------------------------------

LITE = '''
import sqlite3
import threading
from kernel import Plugin, capability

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


def test_bundled_code_is_trusted_inline_and_the_same_code_elsewhere_needs_a_yes(life, logfile):
    write("lite", LITE, tree="bundled")
    life.start()
    (entry,) = call(life, "plugins.list")
    assert (entry["state"], entry["tree"], entry["trusted"], entry["where"]) == ("active", "bundled", True, "inline")
    assert life.dispatcher.dialogs.native[0].asked == [] and call(life, "lite.answer") == 42
    write("lite", LITE)                                                    # the same file, outside the bundled tree
    life.sync()
    (entry,) = call(life, "plugins.list")
    assert (entry["tree"], entry["trusted"], entry["state"]) == ("workspace", False, "pending")
    assert "approval" in entry["error"] and "sqlite3" in entry["error"]
    person = life.dispatcher.dialogs.native[0]
    person.answers = ["once"]
    assert life.load("lite", chain=Chain("user"))["state"] == "active"
    (entry,) = call(life, "plugins.list")
    assert entry["where"] == "process" and call(life, "lite.answer") == 42


# --- shutdown -----------------------------------------------------------------------------

def test_stop_does_not_wait_out_a_hanging_on_load(life, monkeypatch):
    import kernel.boxes
    monkeypatch.setattr(kernel.boxes, "LOAD_TIMEOUT", 60.0)
    write("stuck", "import time\n" + source("stuck", ["stuck"], extra="def on_load(self, sdk):\n    time.sleep(120)\n"))
    write("quick", source("quick", ["quick"]))
    life._thread = threading.Thread(target=life._work, name="lifecycle", daemon=True)    # start() would wait for the load
    life._thread.start()
    life.sync(wait=False)
    wait_for(lambda: states(life).get("stuck") == "loading" and "stuck" in life.dispatcher.boxes)
    start = time.monotonic()
    life.stop()
    assert time.monotonic() - start < 30                                   # generous: the hang is 120 s
    assert life.dispatcher.boxes == {} and states(life)["stuck"] == "failed"


# --- the running kernel ------------------------------------------------------------------------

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


def test_the_running_kernel_follows_the_folders(logfile):
    kernel = Kernel(watch_interval=0.1)
    db = write("db", source("db", ["db"]))
    kernel.start()
    try:
        assert states(kernel.lifecycle) == {"db": "active"}
        write("notes", source("notes", ["notes"], ["db"], body="sdk.db.get()"))       # created
        wait_for(lambda: states(kernel.lifecycle).get("notes") == "active")
        db.write_text(source("db", ["db"], body="'edited'"))                          # edited
        wait_for(lambda: answer(kernel.lifecycle, "notes.get") == "edited")
        folder = paths.WORKSPACE.path / "plugins" / "pack"                            # a folder plugin
        folder.mkdir()
        (folder / "helper.py").write_text("WORD = 'packed'\n")
        (folder / "plugin.py").write_text("from .helper import WORD\n" + source("pack", ["pack"], body="WORD"))
        wait_for(lambda: states(kernel.lifecycle).get("pack") == "active")
        (folder / "helper.py").write_text("WORD = 'repacked'\n")                     # editing a helper reloads it
        wait_for(lambda: answer(kernel.lifecycle, "pack.get") == "repacked")
        db.unlink()                                                                  # deleted
        wait_for(lambda: states(kernel.lifecycle) == {"notes": "pending", "pack": "active"})
    finally:
        kernel.stop()
    assert kernel.dispatcher.boxes == {}
