"""Scripts: the limits a script declares for itself, scripts.run, scripts.run_code and scripts.list.

Tenet 10 (scripts): a script is judged call by call, as part of its caller's chain. Tenet 1 as
scripts see it: a script's limits and helpers are read from its source, and a bad one is refused
with the file and line. Tenet 5: a script runs in its own process and is held to its own clock; what comes back is its
value and what it printed.
"""
import pytest

from kernel import boxes, paths
from kernel.dispatch import Dispatcher
from kernel.security import Chain
from kernel import Denied, Failed, manifest
from kernel.manifest import ManifestError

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


def value(d, *args, **kwargs):
    """What the script's function returned (scripts.run answers {"value", "printed"})."""
    return call(d, "scripts.run", *args, **kwargs)["value"]


def script_boxes(d):
    return [name for name in d.boxes if name.startswith("script:")]



# --- the limits a script declares -------------------------------------------------

def test_a_scripts_limits_are_read_from_its_source_and_checked(d):
    plain = manifest.read_script(script("plain.py", "def main(sdk):\n    return 1\n"))
    assert (plain.timeout, plain.memory_mb) == (60.0, boxes.MEMORY_MB)
    own = manifest.read_script(script("own.py", '"""Tidy up."""\ntimeout = 300\nmemory_mb: int = 512\n\ndef main(sdk):\n    return 1\n'))
    assert (own.timeout, own.memory_mb, own.doc) == (300.0, 512, "Tidy up.")
    for line in ("timeout = 0", "timeout = 60 * n", "memory_mb = 32"):
        with pytest.raises(ManifestError, match="timeout|memory_mb"):
            manifest.read_script(script("bad.py", f"n = 2\n{line}\n\ndef main(sdk):\n    return 1\n"))
    with pytest.raises(Failed) as err:                                   # and running it says why
        call(d, "scripts.run", "bad.py")
    assert err.value.code == "invalid"


def test_a_script_gets_the_time_and_memory_it_declares(d, monkeypatch):
    seen = []
    start = boxes.ProcessBox.start
    monkeypatch.setattr(boxes.ProcessBox, "start", lambda box: (seen.append(box.memory_mb), start(box))[1])
    script("small.py", "memory_mb = 512\n\ndef main(sdk):\n    return 'ran'\n")
    assert value(d, "small.py") == "ran" and seen == [512]
    script("short.py", "timeout = 1\n" + NAP)
    with pytest.raises(Failed) as err:
        call(d, "scripts.run", "short.py", seconds=4)                    # 4 s of work against its own 1 s
    assert err.value.code == "timeout"
    assert not script_boxes(d)                                           # nothing left running


def test_a_script_is_judged_as_part_of_the_callers_chain(d, tmp_path):
    """Writing outside the workspace needs a yes, and with nobody there to give
    one it is refused."""
    outside = tmp_path / "elsewhere" / "a.md"
    outside.parent.mkdir()
    script("write.py", "def main(sdk, path):\n    return sdk.fs.write(path, 'hi')['bytes']\n")
    assert value(d, "write.py", path=str(paths.WORKSPACE.path / "a.md")) == 2
    with pytest.raises(Denied) as err:
        call(d, "scripts.run", "write.py", path=str(outside))
    assert err.value.code == "unattended" and not outside.exists()


def test_a_script_returns_its_value_and_what_it_printed_and_source_text_runs_the_same_way(d, tmp_path):
    script("talk.py", "def main(sdk, n=1):\n    print('hello', n)\n    print('twice')\n    return n + 1\n")
    assert call(d, "scripts.run", "talk.py", n=4) == {"value": 5, "printed": "hello 4\ntwice\n"}
    source = "def main(sdk, path):\n    print(sdk.fs.exists(path))\n    return sdk.fs.write(path, 'hi')['bytes']\n"
    inside, outside = str(paths.WORKSPACE.path / "b.md"), tmp_path / "b.md"
    assert call(d, "scripts.run_code", source, path=inside) == {"value": 2, "printed": "False\n"}
    with pytest.raises(Denied) as err:                                   # the same judging, on the caller's chain
        call(d, "scripts.run_code", source, path=str(outside))
    assert err.value.code == "unattended" and not outside.exists()
    with pytest.raises(Failed) as err:                                   # the same validator
        call(d, "scripts.run_code", "import os\n\ndef main(sdk):\n    return os.getcwd()\n")
    assert err.value.code == "invalid" and "code.py:1" in str(err.value)
    with pytest.raises(Failed) as err:                                   # text that cannot be a file is invalid too
        call(d, "scripts.run_code", "def main(sdk):\n    return '\udc80'\n")
    assert err.value.code == "invalid"
    with pytest.raises(Failed) as err:                                   # a failure carries what was printed before it
        call(d, "scripts.run_code", "def main(sdk):\n    print('got this far')\n    return 1 / 0\n")
    assert "ZeroDivisionError" in str(err.value) and "got this far" in str(err.value)
    assert not script_boxes(d) and not list(paths.TEMP.glob("code_*"))   # nothing left running, no file left behind
    assert not list((paths.WORKSPACE.path / "scripts").glob("*code*"))   # and none was put among the person's scripts


# --- scripts.list and folder scripts ------------------------------------------------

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


def test_a_folder_script_runs_with_its_helpers_and_a_bad_helper_is_refused(d):
    folder = folder_script("tidy", TIDY)
    sm = manifest.read_script(folder)
    assert (sm.entry, list(sm.files)) == ("tidy/main.py", ["tidy/main.py", "tidy/words.py", "tidy/more/deep.py"])
    for how in ("tidy", "tidy/main.py"):
        assert value(d, how, word="yo") == "YO!", how
    (folder / "words.py").write_text(TIDY["words.py"].replace("upper", "lower"))
    assert manifest.read_script(folder).digest != sm.digest                 # a helper's edit changes the hash
    assert value(d, "tidy", word="YO") == "yo!"
    folder_script("tidy", {**TIDY, "words.py": "import os\n\ndef shout(sdk, word):\n    return os.getcwd()\n"})
    with pytest.raises(Failed) as err:
        call(d, "scripts.run", "tidy")
    assert err.value.code == "invalid" and "words.py:1" in str(err.value)
    assert not script_boxes(d)


def test_a_script_imports_the_scripts_beside_it_and_their_edits_count(d):
    scripts = paths.WORKSPACE.path / "scripts"
    folder_script("shop", {"main.py": "from scripts.find import pick\nfrom .cart import add\n\n"
                                      "def main(sdk):\n    return add(pick(sdk, 'mug')), sdk.paths.get('self')\n",
                           "cart.py": "def add(item):\n    return item + ' added'\n"})
    (scripts / "find.py").write_text("import scripts.util\n\ndef pick(sdk, item):\n    return scripts.util.shout(item)\n")
    (scripts / "util.py").write_text("def shout(word):\n    return word.upper()\n")
    sm = manifest.read_script(scripts / "shop")
    assert list(sm.files) == ["shop/main.py", "find.py", "shop/cart.py", "util.py"]
    assert value(d, "shop") == ["MUG added", str(scripts / "shop")]          # its own folder is still 'self'
    (scripts / "util.py").write_text("def shout(word):\n    return word.title()\n")
    assert manifest.read_script(scripts / "shop").digest != sm.digest        # an imported script's edit changes the hash
    assert value(d, "shop")[0] == "Mug added"
    (scripts / "later.py").write_text("from scripts.shop import main as shop\n\ndef main(sdk):\n    return shop.main(sdk)[0]\n")
    assert value(d, "later.py") == "Mug added"                              # a folder script's main.py, by its folder
    (scripts / "typo.py").write_text("\nfrom scripts.fnd import pick\n\ndef main(sdk):\n    return 1\n")
    with pytest.raises(Failed, match=r"typo.py:2: 'from scripts.fnd import pick' names no script"):
        call(d, "scripts.run", "typo.py")
    (scripts / "util.py").write_text("import os\n\ndef shout(word):\n    return os.getcwd()\n")
    with pytest.raises(Failed) as err:                                       # and it is validated as the script's own
        call(d, "scripts.run", "shop")
    assert err.value.code == "invalid" and "util.py:1" in str(err.value)
    (scripts / "lone.py").write_text("from .util import shout\n\ndef main(sdk):\n    return 1\n")
    with pytest.raises(Failed, match="single-file script"):                 # a file script names them: from scripts.util
        call(d, "scripts.run", "lone.py")


def test_list_names_every_script_and_what_is_wrong_with_it(d):
    script("tidy.py", '"""Tidy the notes folder."""\n\ndef main(sdk):\n    return 1\n\ndef dry_run(sdk, days=30):\n    return 2\n')
    script("broken.py", "def main(sdk:\n")
    folder_script("helped", TIDY)
    folder_script("empty", {"notes.txt": "nothing here"})
    script("report.py", "def main(sdk):\n    return 'bundled'\n", tree="bundled")
    listed = {(s["tree"], s["name"]): s for s in call(d, "scripts.list")}
    assert set(listed) == {("workspace", "tidy.py"), ("workspace", "broken.py"), ("workspace", "helped"),
                           ("workspace", "empty"), ("bundled", "report.py")}
    tidy = listed[("workspace", "tidy.py")]
    assert (tidy["functions"], tidy["doc"], tidy["error"]) == (["main", "dry_run"], "Tidy the notes folder.", "")
    assert "broken.py:1" in listed[("workspace", "broken.py")]["error"]
    assert listed[("workspace", "empty")]["error"] and listed[("workspace", "helped")]["error"] == ""
    assert value(d, listed[("bundled", "report.py")]["path"]) == "bundled"   # a listed path is one run() takes
