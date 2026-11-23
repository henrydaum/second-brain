"""Scripts: the limits a script declares for itself, scripts.run and scripts.list."""
import time

import pytest

from floor import boxes, paths
from floor.boxes import open_plugin
from floor.dispatch import Dispatcher
from floor.policy import Chain
from secondbrain import Denied, Failed, manifest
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


# --- running -------------------------------------------------------------------------

def test_a_failed_script_reports_why(d):
    script("oops.py", "def main(sdk):\n    raise ValueError('no good')\n")
    with pytest.raises(Failed, match="no good"):
        call(d, "scripts.run", "oops.py")
    with pytest.raises(Failed) as err:
        call(d, "scripts.run", "missing.py")
    assert err.value.code == "not_found"
    assert not script_boxes(d)


def test_a_script_is_judged_as_part_of_the_callers_chain(d, tmp_path):
    """Writing outside the workspace needs a yes, and with nobody there to give
    one it is refused."""
    outside = tmp_path / "elsewhere" / "a.md"
    outside.parent.mkdir()
    script("write.py", "def main(sdk, path):\n    return sdk.fs.write(path, 'hi')['bytes']\n")
    assert call(d, "scripts.run", "write.py", path=str(paths.WORKSPACE.path / "a.md")) == 2
    with pytest.raises(Denied) as err:
        call(d, "scripts.run", "write.py", path=str(outside))
    assert err.value.code == "unattended" and not outside.exists()


def test_wait_is_a_keyword_like_any_other(d):
    """run() always waits: only 'entry' is its own word, so 'wait' goes to the
    script like any other keyword."""
    script("echo.py", "def main(sdk, **kw):\n    return kw\n")
    script("nap.py", NAP)
    assert call(d, "scripts.run", "echo.py", wait=False) == {"wait": False}
    with pytest.raises(Failed, match="unexpected keyword argument 'wait'") as err:   # nap.py's main takes no 'wait'
        call(d, "scripts.run", "nap.py", wait=False)
    assert err.value.code == "invalid_argument" and not script_boxes(d)


# --- from a plugin ------------------------------------------------------------------

LISTER = '''
from secondbrain import Plugin, capability

class Lister(Plugin):
    name = "lister"

    @capability("lister")
    def names(self, sdk) -> list:
        return [s["name"] for s in sdk.scripts.list()]
'''


@pytest.mark.parametrize("where", ["process", "inline"])
def test_a_plugin_lists_the_scripts(d, where):
    script("nap.py", NAP)
    box = open_plugin(plugin("lister", LISTER), d, where=where)
    assert box.call("lister.names") == ["nap.py"]
    assert {m["name"] for m in call(d, "info.list") if m["name"].startswith("scripts.")} == {"scripts.run", "scripts.list"}


# --- scripts.list -------------------------------------------------------------------

def test_list_names_every_script(d):
    script("tidy.py", '"""Tidy the notes folder.\n\nMoves old notes away."""\n\ndef main(sdk):\n    return 1\n\n'
                      "def dry_run(sdk, days=30):\n    return 2\n\ndef helper(x):\n    return x\n")
    script("broken.py", "def main(sdk:\n")
    script("main.py", "def main(sdk):\n    return 1\n")
    script("notes.txt", "not a script")
    (paths.WORKSPACE.path / "scripts" / "folder").mkdir()
    script("report.py", "def main(sdk):\n    return 1\n", tree="installed")
    script("tidy.py", "def main(sdk):\n    return 'the app's own'\n".replace("app's", "app"), tree="bundled")
    listed = call(d, "scripts.list")
    assert [(s["tree"], s["name"]) for s in listed] == [("workspace", "broken.py"), ("workspace", "folder"),
                                                        ("workspace", "main.py"), ("workspace", "tidy.py"),
                                                        ("installed", "report.py"), ("bundled", "tidy.py")]
    broken, folder, bare, tidy, report, _ = listed
    assert folder["files"] == [] and "needs an entry file named main.py" in folder["error"]
    assert bare["functions"] == [] and "main.py alone" in bare["error"]           # run() refuses it too
    assert tidy == {"name": "tidy.py", "tree": "workspace", "path": str(paths.WORKSPACE.path / "scripts" / "tidy.py"),
                    "functions": ["main", "dry_run"], "doc": "Tidy the notes folder.", "error": ""}
    assert (report["functions"], report["doc"], report["error"]) == (["main"], "", "")
    assert broken["functions"] == [] and "broken.py:1: syntax error" in broken["error"]
    assert call(d, "scripts.run", listed[5]["path"]) == "the app own"        # a listed path is one run() takes


def test_list_with_no_scripts_folders(d):
    assert call(d, "scripts.list") == []


# --- a folder script: main.py and its helpers ---------------------------------------

def folder_script(name, files, tree="workspace"):
    folder = paths.tree(tree).path / "scripts" / name
    folder.mkdir(parents=True, exist_ok=True)
    for rel, text in files.items():
        (folder / rel).parent.mkdir(parents=True, exist_ok=True)
        (folder / rel).write_text(text)
    return folder


TIDY = {"main.py": '"""Tidy, with help."""\nfrom .words import shout\nfrom .more.deep import depth\n\n'
                   "def main(sdk, word='hi'):\n    return shout(sdk, word) + depth()\n",
        "words.py": "def shout(sdk, word):\n    sdk.log.info('shouting')\n    return word.upper()\n",
        "more/deep.py": "def depth():\n    return '!'\n"}


def test_a_folder_script_runs_with_its_helpers(d):
    folder = folder_script("tidy", TIDY)
    sm = manifest.read_script(folder)
    assert (sm.name, sm.root, sm.entry, list(sm.files)) == ("tidy", folder, "main.py", ["main.py", "words.py", "more/deep.py"])
    assert sm.grants == ("log.info",) and sm.doc == "Tidy, with help." and sm.functions == ("main",)
    assert manifest.read_script(folder / "main.py") == sm              # either path names it
    for how in ("tidy", "tidy/", "tidy/main.py", str(folder)):
        assert call(d, "scripts.run", how, word="yo") == "YO!", how
    assert not script_boxes(d)


def test_a_helpers_edit_changes_the_hash(d):
    folder = folder_script("tidy", TIDY)
    before = manifest.read_script(folder)
    (folder / "words.py").write_text(TIDY["words.py"].replace("upper", "lower"))
    after = manifest.read_script(folder)
    assert after.files["main.py"] == before.files["main.py"] and after.files["words.py"] != before.files["words.py"]
    assert after.digest != before.digest
    assert call(d, "scripts.run", "tidy", word="YO") == "yo!"


def test_a_bad_helper_is_refused_with_its_place(d):
    folder_script("tidy", {**TIDY, "words.py": "import os\n\ndef shout(sdk, word):\n    return os.getcwd()\n"})
    with pytest.raises(Failed) as err:
        call(d, "scripts.run", "tidy")
    assert err.value.code == "invalid" and "words.py:1" in str(err.value) and "imports 'os'" in str(err.value)
    folder_script("tidy", {**TIDY, "words.py": "def shout(sdk, word:\n"})
    with pytest.raises(Failed, match="words.py:1: syntax error") as err:
        call(d, "scripts.run", "tidy")
    assert err.value.code == "invalid"


def test_a_single_file_script_has_no_helpers(d):
    script("lone.py", "from .words import shout\n\ndef main(sdk):\n    return shout(sdk, 'x')\n")
    with pytest.raises(Failed, match="a single-file script has no files beside it to import; make it a folder: "
                                     "scripts/<name>/main.py") as err:
        call(d, "scripts.run", "lone.py")
    assert err.value.code == "invalid"
    script("main.py", "def main(sdk):\n    return 1\n")
    with pytest.raises(Failed) as err:                                  # main.py alone is a folder's entry, not a script
        call(d, "scripts.run", "main.py")
    assert err.value.code == "invalid_argument" and "main.py" in str(err.value)


def test_list_shows_folder_scripts_and_what_is_wrong_with_them(d):
    folder_script("tidy", TIDY)
    folder_script("empty", {"notes.txt": "nothing here"})
    folder_script("_private", {"main.py": "def main(sdk):\n    return 1\n"})
    listed = {s["name"]: s for s in call(d, "scripts.list")}
    assert sorted(listed) == ["empty", "tidy"]
    assert listed["tidy"]["files"] == ["main.py", "words.py", "more/deep.py"] and listed["tidy"]["functions"] == ["main"]
    assert listed["tidy"]["doc"] == "Tidy, with help." and listed["tidy"]["error"] == ""
    assert listed["empty"]["files"] == [] and "needs an entry file named main.py" in listed["empty"]["error"]
    folder_script("sly", {"main.py": "from .evil import x\n\ndef main(sdk):\n    return x\n",
                          "evil.py": "import subprocess\nx = subprocess.run\n"})
    sly = {s["name"]: s for s in call(d, "scripts.list")}["sly"]                  # the helper is what run() would refuse
    assert sly["files"] == ["main.py", "evil.py"] and "refused by the validator: evil.py:1" in sly["error"]
    assert call(d, "scripts.run", listed["tidy"]["path"]) == "HI!"
