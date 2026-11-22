"""Scripts: the limits a script declares for itself, runs in the background
(scripts.run(wait=False), scripts.collect, scripts.stop) and scripts.list."""
import time

import pytest

from floor import boxes, paths
from floor.boxes import open_plugin
from floor.dispatch import Dispatcher
from floor.policy import Chain
from floor.syscalls import scripts as scripts_module
from secondbrain import Failed, manifest
from secondbrain.manifest import ManifestError
from test_boxes import plugin

NAP = "import time\n\ndef main(sdk, seconds=0.5, says='ok'):\n    time.sleep(seconds)\n    return says\n"
USER = Chain("user")


@pytest.fixture
def d(logfile):
    d = Dispatcher()
    yield d
    d.close()


def script(name, source, tree="workspace"):
    folder = paths.tree(tree).path / "scripts"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text(source)
    return folder / name


def call(d, method, *args, chain=USER, **kwargs):
    return d.dispatch(chain, method, list(args), kwargs)


def runs(d):
    """The floor's table of background runs."""
    return next(o for o in d.syscall_objects if o.name == "scripts")._runs


def wait_for(check, seconds=5.0):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if check():
            return True
        time.sleep(0.02)
    return False


def script_boxes(d):
    return [name for name in d.boxes if name.startswith("script:")]


# --- the limits a script declares -------------------------------------------------

def test_a_script_declares_its_limits():
    plain = manifest.read_script(script("plain.py", "def main(sdk):\n    return 1\n"))
    assert (plain.timeout, plain.memory_mb) == (60.0, boxes.MEMORY_MB)
    own = manifest.read_script(script("own.py", '"""Tidy up."""\ntimeout = 300\nmemory_mb: int = 512\n\ndef main(sdk):\n    return 1\n'))
    assert (own.timeout, own.memory_mb, own.doc) == (300.0, 512, "Tidy up.")


@pytest.mark.parametrize("line, says", [
    ("timeout = 0", "'timeout' must be a number of seconds above 0"),
    ("timeout = 3601", "at most 3600"),
    ("timeout = '5 minutes'", "'timeout' must be a number"),
    ("timeout = True", "'timeout' must be a number"),
    ("timeout = 60 * n", "'timeout' must be a plain number"),
    ("timeout = 5\ntimeout = 6", "'timeout' is declared twice"),
    ("memory_mb = 32", "'memory_mb' must be a whole number of megabytes from 64"),
    ("memory_mb = 512.5", "'memory_mb' must be a whole number"),
    ("memory_mb = 99999", "'memory_mb' must be a whole number"),
])
def test_a_scripts_limits_are_checked(line, says):
    path = script("bad.py", f"n = 2\n{line}\n\ndef main(sdk):\n    return 1\n")
    with pytest.raises(ManifestError, match=says):
        manifest.read_script(path)


def test_a_bad_limit_fails_the_run_with_the_reason(d):
    script("bad.py", "timeout = 0\n\ndef main(sdk):\n    return 1\n")
    with pytest.raises(Failed, match="'timeout' must be a number") as err:
        call(d, "scripts.run", "bad.py")
    assert err.value.code == "invalid"


def test_a_script_gets_the_time_it_declares(d):
    script("short.py", "timeout = 1\n" + NAP)
    began = time.monotonic()
    with pytest.raises(Failed, match="ran longer than 1s") as err:
        call(d, "scripts.run", "short.py", seconds=3)
    assert err.value.code == "timeout" and time.monotonic() - began < 2.5
    assert not script_boxes(d)


def test_a_script_gets_the_memory_it_declares(d, monkeypatch):
    seen = []
    start = boxes.ProcessBox.start
    monkeypatch.setattr(boxes.ProcessBox, "start", lambda box: (seen.append(box.memory_mb), start(box))[1])
    script("small.py", "memory_mb = 512\n\ndef main(sdk):\n    return 'ran'\n")
    script("plain.py", "def main(sdk):\n    return 'ran'\n")
    assert call(d, "scripts.run", "small.py") == call(d, "scripts.run", "plain.py") == "ran"
    assert seen == [512, boxes.MEMORY_MB]


# --- running in the background ----------------------------------------------------

def test_background_scripts_run_side_by_side(d):
    script("nap.py", NAP)
    call(d, "scripts.run", "nap.py", seconds=0)                     # warm up: the first box pays for Python's caches
    began = time.monotonic()
    started = [call(d, "scripts.run", "nap.py", wait=False, says=f"nap {n}") for n in range(4)]
    assert all(s["script"] == "nap.py" and s["started"] is True for s in started)
    assert len({s["id"] for s in started}) == 4
    reports = call(d, "scripts.collect", [s["id"] for s in started])
    assert time.monotonic() - began < 1.5                           # four naps of 0.5 s, not one after another
    assert reports == [{"id": s["id"], "script": "nap.py", "state": "done", "ok": True, "value": f"nap {n}",
                        "error": None} for n, s in enumerate(started)]
    assert not script_boxes(d)


def test_collect_can_look_without_waiting_and_delivers_once(d):
    script("nap.py", NAP)
    run = call(d, "scripts.run", "nap.py", wait=False, seconds=0.4)
    (report,) = call(d, "scripts.collect", [run["id"]], timeout=0)
    assert report == {"id": run["id"], "script": "nap.py", "state": "running", "ok": False, "value": None,
                      "error": None}
    (report,) = call(d, "scripts.collect", run["id"], timeout=0.01)  # one id as a string; still running after 10 ms
    assert report["state"] == "running"
    (report,) = call(d, "scripts.collect", [run["id"]])
    assert (report["state"], report["ok"], report["value"]) == ("done", True, "ok")
    with pytest.raises(Failed, match="already collected") as err:    # handed over once, then forgotten
        call(d, "scripts.collect", [run["id"]])
    assert err.value.code == "not_found"
    assert call(d, "scripts.collect") == []


def test_collect_without_ids_takes_all_of_the_callers(d):
    script("nap.py", NAP)
    mine = [call(d, "scripts.run", "nap.py", wait=False, seconds=0.1)["id"] for _ in range(2)]
    theirs = call(d, "scripts.run", "nap.py", wait=False, seconds=0.1, chain=Chain("floor"))["id"]
    assert [r["id"] for r in call(d, "scripts.collect")] == mine
    assert call(d, "scripts.collect") == []
    assert [r["id"] for r in call(d, "scripts.collect", chain=Chain("floor"))] == [theirs]


def test_a_failed_background_script_reports_why(d):
    script("oops.py", "def main(sdk):\n    raise ValueError('no good')\n")
    script("empty.py", "def helper(x):\n    return x\n")
    ids = [call(d, "scripts.run", name, wait=False)["id"] for name in ("oops.py", "empty.py")]
    oops, empty = call(d, "scripts.collect", ids)
    assert (oops["state"], oops["ok"], oops["value"]) == ("failed", False, None)
    assert oops["error"]["kind"] == "failed" and "no good" in oops["error"]["message"]
    assert empty["state"] == "failed" and "has no function 'main" in empty["error"]["message"]
    with pytest.raises(Failed) as err:                               # a path that is no script fails at once
        call(d, "scripts.run", "missing.py", wait=False)
    assert err.value.code == "not_found"
    with pytest.raises(Failed, match="wait must be True") as err:
        call(d, "scripts.run", "oops.py", wait="no")
    assert err.value.code == "invalid_argument"


def test_a_background_script_is_judged_like_any_other(d, tmp_path):
    """It keeps the chain that started it: writing outside the workspace needs a
    yes, and with nobody there to give one it is refused."""
    outside = tmp_path / "elsewhere" / "a.md"
    outside.parent.mkdir()
    script("write.py", "def main(sdk, path):\n    return sdk.fs.write(path, 'hi')['bytes']\n")
    inside = str(paths.WORKSPACE.path / "a.md")
    ids = [call(d, "scripts.run", "write.py", wait=False, path=p)["id"] for p in (inside, str(outside))]
    allowed, refused = call(d, "scripts.collect", ids)
    assert (allowed["state"], allowed["value"]) == ("done", 2)
    assert (refused["state"], refused["ok"], refused["value"]) == ("failed", False, None)
    assert refused["error"]["kind"] == "denied" and refused["error"]["code"] == "unattended"
    assert not outside.exists()


def test_stop_cancels_a_running_script(d):
    script("nap.py", NAP)
    run = call(d, "scripts.run", "nap.py", wait=False, seconds=30)
    assert wait_for(lambda: script_boxes(d))
    box = d.boxes[script_boxes(d)[0]]
    assert wait_for(lambda: box.calls)                               # it is inside main()
    began = time.monotonic()
    report = call(d, "scripts.stop", run["id"])
    assert time.monotonic() - began < 3
    assert (report["id"], report["state"], report["ok"], report["value"]) == (run["id"], "cancelled", False, None)
    assert report["error"]["code"] == "cancelled" and "stopped before it finished" in report["error"]["message"]
    assert not script_boxes(d) and box.proc.poll() is not None       # the box is gone, and its process
    with pytest.raises(Failed) as err:                               # its report went with the stop
        call(d, "scripts.stop", run["id"])
    assert err.value.code == "not_found"


def test_stopping_a_finished_script_returns_how_it_ended(d):
    script("nap.py", NAP)
    run = call(d, "scripts.run", "nap.py", wait=False, seconds=0)
    assert wait_for(runs(d)[run["id"]]["ended"].is_set)
    report = call(d, "scripts.stop", run["id"])
    assert (report["state"], report["value"]) == ("done", "ok")
    with pytest.raises(Failed) as err:
        call(d, "scripts.stop", "no-such-id")
    assert err.value.code == "not_found"


def test_only_the_caller_that_started_a_script_can_reach_it(d):
    script("nap.py", NAP)
    run = call(d, "scripts.run", "nap.py", wait=False, seconds=0.2)
    for method in ("scripts.collect", "scripts.stop"):
        with pytest.raises(Failed) as err:
            call(d, method, run["id"], chain=Chain("floor"))
        assert err.value.code == "not_found"
    assert call(d, "scripts.collect", chain=Chain("floor")) == []
    assert call(d, "scripts.collect", [run["id"]])[0]["state"] == "done"


def test_a_caller_can_only_run_so_many_at_once(d, monkeypatch):
    monkeypatch.setattr(scripts_module, "MAX_RUNNING", 2)
    script("nap.py", NAP)
    first = [call(d, "scripts.run", "nap.py", wait=False, seconds=0.3)["id"] for _ in range(2)]
    with pytest.raises(Failed, match="already have 2 scripts running") as err:
        call(d, "scripts.run", "nap.py", wait=False)
    assert err.value.code == "busy" and err.value.retryable
    assert call(d, "scripts.run", "nap.py", wait=False, seconds=0, chain=Chain("floor"))["started"]   # per caller
    assert all(r["ok"] for r in call(d, "scripts.collect", first))
    assert call(d, "scripts.run", "nap.py", wait=False, seconds=0)["started"]       # room again


def test_only_so_many_finished_runs_are_remembered(d, monkeypatch):
    monkeypatch.setattr(scripts_module, "KEEP", 2)
    script("nap.py", NAP)
    ids = []
    for n in range(3):
        ids.append(call(d, "scripts.run", "nap.py", wait=False, seconds=0, says=n)["id"])
        assert wait_for(runs(d)[ids[-1]]["ended"].is_set)
    assert [r["id"] for r in call(d, "scripts.collect")] == ids[1:]  # the oldest was dropped


def test_closing_the_floor_stops_background_scripts(logfile):
    d = Dispatcher()
    script("nap.py", NAP)
    run = call(d, "scripts.run", "nap.py", wait=False, seconds=30)
    assert wait_for(lambda: script_boxes(d) and d.boxes[script_boxes(d)[0]].calls)
    box = d.boxes[script_boxes(d)[0]]
    entry = runs(d)[run["id"]]
    began = time.monotonic()
    d.close()
    assert time.monotonic() - began < 2                              # killed, not waited for
    assert box.proc.poll() is not None and not script_boxes(d)
    assert entry["state"] == "cancelled" and not entry["thread"].is_alive()


# --- from a plugin ------------------------------------------------------------------

FANOUT = '''
from secondbrain import Plugin, capability

class Fanout(Plugin):
    name = "fanout"

    @capability("fanout")
    def go(self, sdk, count: int) -> list:
        ids = [sdk.scripts.run("nap.py", wait=False, seconds=0.1, says=n)["id"] for n in range(count)]
        return [report["value"] for report in sdk.scripts.collect(ids)]

    @capability("fanout")
    def start(self, sdk) -> str:
        return sdk.scripts.run("nap.py", wait=False, seconds=30)["id"]

    @capability("fanout")
    def stop(self, sdk, id: str) -> str:
        return sdk.scripts.stop(id)["state"]

    @capability("fanout")
    def names(self, sdk) -> list:
        return [s["name"] for s in sdk.scripts.list()]
'''


@pytest.mark.parametrize("where", ["process", "inline"])
def test_a_plugin_fans_out_over_scripts(d, where):
    script("nap.py", NAP)
    box = open_plugin(plugin("fanout", FANOUT), d, where=where)
    assert box.call("fanout.go", [3]) == [0, 1, 2]
    assert box.call("fanout.names") == ["nap.py"]
    started = box.call("fanout.start")
    with pytest.raises(Failed) as err:                               # the plugin's, not the user's
        call(d, "scripts.stop", started)
    assert err.value.code == "not_found"
    assert box.call("fanout.stop", [started]) == "cancelled"
    assert {"scripts.run", "scripts.collect", "scripts.stop", "scripts.list"} <= {m["name"] for m in call(d, "info.list")}


# --- scripts.list -------------------------------------------------------------------

def test_list_names_every_script(d):
    script("tidy.py", '"""Tidy the notes folder.\n\nMoves old notes away."""\n\ndef main(sdk):\n    return 1\n\n'
                      "def dry_run(sdk, days=30):\n    return 2\n\ndef helper(x):\n    return x\n")
    script("broken.py", "def main(sdk:\n")
    script("notes.txt", "not a script")
    (paths.WORKSPACE.path / "scripts" / "folder").mkdir()
    script("report.py", "def main(sdk):\n    return 1\n", tree="installed")
    script("tidy.py", "def main(sdk):\n    return 'the app's own'\n".replace("app's", "app"), tree="bundled")
    listed = call(d, "scripts.list")
    assert [(s["tree"], s["name"]) for s in listed] == [("workspace", "broken.py"), ("workspace", "tidy.py"),
                                                        ("installed", "report.py"), ("bundled", "tidy.py")]
    broken, tidy, report, _ = listed
    assert tidy == {"name": "tidy.py", "tree": "workspace", "path": str(paths.WORKSPACE.path / "scripts" / "tidy.py"),
                    "functions": ["main", "dry_run"], "doc": "Tidy the notes folder.", "error": ""}
    assert (report["functions"], report["doc"], report["error"]) == (["main"], "", "")
    assert broken["functions"] == [] and "broken.py:1: syntax error" in broken["error"]
    assert call(d, "scripts.run", listed[3]["path"]) == "the app own"        # a listed path is one run() takes


def test_list_with_no_scripts_folders(d):
    assert call(d, "scripts.list") == []
