"""The bundled tools plugin (bundled/plugins/tools): every member of the kind 'tool'
wraps a built-in call and answers text. Loads the real bundled tree on a scratch data
folder, with a workspace plugin standing in for the agent as the definer of 'tool'."""
import textwrap

import pytest

from floor import installs, paths, store
from floor.dispatch import Dispatcher
from floor.lifecycle import Lifecycle
from floor.policy import Chain
from secondbrain import Failed

# Stands in for the agent plugin: defines the kind 'tool' the way SPEC-2 says the agent will,
# and calls tools through sdk.kinds the way the agent will. Loses the kind to a bundled
# agent once one exists (the first definer by name wins), which is fine: the kind is still there.
STANDIN = '''
    from secondbrain import Plugin, capability

    class StandIn(Plugin):                  # calls tools the way the agent does (the agent defines the kind)
        name = "standin"
        requires = ["agent"]

        @capability("standin")
        def tools(self, sdk):
            return sdk.kinds.list("tool")

        @capability("standin")
        def call(self, sdk, name, args):
            return sdk.kinds.call("tool", name, args)
'''

TOOLS = ["tools.read_file", "tools.write_file", "tools.edit_file", "tools.list_files",
         "tools.search_files", "tools.run_command", "tools.run_script"]


def put(folder, name, text):
    folder = paths.WORKSPACE.path / folder
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_text(textwrap.dedent(text))
    return path


@pytest.fixture
def life(tmp_path, logfile, monkeypatch):
    paths.relocate(tmp_path / "data")                         # no bundled=: the real bundled plugins load
    paths.ensure_layout()
    monkeypatch.setattr(installs, "PIP", lambda args: (0, ""))
    store.write("settings", {"floor.approval_mode": "yolo"})
    put("plugins", "standin.py", STANDIN)
    put("notes", "a.md", "alpha\nbeta\ngamma\n")
    put("notes/deep", "b.txt", "beta again\n")
    put("scripts", "count.py", "def main(sdk, path, title='count'):\n"
                               "    return {'title': title, 'lines': len(sdk.fs.read(path).splitlines())}\n"
                               "def hello(sdk):\n    return 'hi'\n")
    d = Dispatcher()
    life = Lifecycle(d)
    life.start()
    yield life
    life.stop()
    d.close()


def call(life, method, *args, **kwargs):
    return life.dispatcher.dispatch(Chain("user"), method, list(args), kwargs)


def via_kind(life, tool, **args):
    """Call a tool the way the agent will: sdk.kinds.call("tool", name, args) from a plugin."""
    return call(life, "standin.call", tool, args)


# --- loading ---------------------------------------------------------------------------------

def test_tools_load_from_the_bundled_tree_as_members_of_tool(life):
    states = {p["name"]: p["state"] for p in life.list()}
    assert states["tools"] == "active" and states["standin"] == "active", states
    members = {m["name"]: m for m in call(life, "standin.tools")}
    assert sorted(n for n in members if n.startswith("tools.")) == sorted(TOOLS)
    assert members["tools.run_command"]["meta"]["exclusive"] is True
    assert all(members[n]["meta"]["exclusive"] is False for n in TOOLS if n != "tools.run_command")
    for name in TOOLS:                                        # the model reads these: a summary, then every parameter
        m = members[name]
        assert m["doc"].splitlines()[0].strip() and m["label"]
        for p in m["params"]:
            assert p["doc"], f"{name}: no Args: line for {p['name']}"
            assert p["name"] in m["schema"]["properties"]
    assert members["tools.read_file"]["schema"]["required"] == ["path"]


# --- files -----------------------------------------------------------------------------------

def test_write_then_read_whole_and_windowed(life):
    assert call(life, "tools.write_file", "out/new.txt", "one\ntwo\nthree\nfour\n").startswith("wrote 19 bytes to ")
    assert (paths.WORKSPACE.path / "out/new.txt").read_text() == "one\ntwo\nthree\nfour\n"
    assert via_kind(life, "tools.read_file", path="out/new.txt") == "one\ntwo\nthree\nfour\n"
    assert call(life, "tools.read_file", "out/new.txt", 2, 3) == "[lines 2-3 of 4]\ntwo\nthree\n"
    assert call(life, "tools.read_file", "out/new.txt", start=4) == "[lines 4-4 of 4]\nfour\n"
    assert call(life, "tools.read_file", "out/new.txt", 1, 99) == "one\ntwo\nthree\nfour\n"
    assert "nothing from line 9" in call(life, "tools.read_file", "out/new.txt", 9)
    with pytest.raises(Failed) as err:
        call(life, "tools.read_file", "out/new.txt", 3, 2)
    assert err.value.code == "invalid_argument"
    with pytest.raises(Failed) as err:
        call(life, "tools.read_file", "out/missing.txt")
    assert err.value.code == "not_found"


def test_edit_file_replaces_exactly_one_match(life):
    answer = via_kind(life, "tools.edit_file", path="notes/a.md", old="beta\n", new="BETA\nbeta2\n")
    assert answer.startswith("edited notes/a.md: replaced 1 line(s) with 2")
    assert (paths.WORKSPACE.path / "notes/a.md").read_text() == "alpha\nBETA\nbeta2\ngamma\n"
    assert call(life, "tools.edit_file", "notes/a.md", "gamma\n", "")                   # deletion
    assert (paths.WORKSPACE.path / "notes/a.md").read_text() == "alpha\nBETA\nbeta2\n"


def test_edit_file_refuses_zero_and_several_matches(life):
    with pytest.raises(Failed) as err:
        call(life, "tools.edit_file", "notes/a.md", "delta", "x")
    assert err.value.code == "not_found" and "not found" in str(err.value)
    with pytest.raises(Failed) as err:
        call(life, "tools.edit_file", "notes/a.md", "a", "x")                          # 'a' is in alpha, beta, gamma
    assert err.value.code == "invalid_argument" and "occurs" in str(err.value)
    with pytest.raises(Failed) as err:
        call(life, "tools.edit_file", "notes/a.md", "", "x")
    assert err.value.code == "invalid_argument"
    assert (paths.WORKSPACE.path / "notes/a.md").read_text() == "alpha\nbeta\ngamma\n"   # untouched


def test_list_files_flat_recursive_and_filtered(life):
    flat = call(life, "tools.list_files", "notes").splitlines()
    assert flat == ["a.md  (17 bytes)", "deep/"]
    deep = via_kind(life, "tools.list_files", path="notes", recursive=True).splitlines()
    assert deep == ["a.md  (17 bytes)", "deep/", "deep/b.txt  (11 bytes)"]
    assert call(life, "tools.list_files", "notes", "**/*.txt", True).splitlines() == ["deep/b.txt  (11 bytes)"]
    assert call(life, "tools.list_files", "notes", "*.nope") == "(nothing)"


def test_search_files_reports_hits_per_line(life):
    hits = via_kind(life, "tools.search_files", pattern="beta", path="notes").splitlines()
    assert sorted(hits) == ["a.md:2: beta", "deep/b.txt:1: beta again"]
    assert call(life, "tools.search_files", "zeta", "notes") == "(no matches)"


# --- programs --------------------------------------------------------------------------------

def test_run_command_answers_exit_code_and_capped_output(life):
    out = via_kind(life, "tools.run_command", command=["printf", "hi\\n"])
    assert out == "$ printf 'hi\\n'\nexit code: 0\nstdout:\nhi"
    out = call(life, "tools.run_command", "printf err 1>&2; exit 3", cwd="notes")           # a shell line
    assert "exit code: 3" in out and out.endswith("stderr:\nerr")
    out = call(life, "tools.run_command", ["seq", "1", "9000"])                             # ~44 KB of output
    assert len(out) < 17 * 1024 and "characters cut" in out
    assert out.startswith("$ seq 1 9000\nexit code: 0\nstdout:\n1\n2\n") and out.endswith("\n8999\n9000")
    with pytest.raises(Failed):
        call(life, "tools.run_command", "")


def test_run_script_passes_args_and_returns_text(life):
    answer = via_kind(life, "tools.run_script", name="count.py", args={"path": "notes/a.md", "title": "notes"})
    assert answer == '{\n  "title": "notes",\n  "lines": 3\n}'
    assert call(life, "tools.run_script", "count.py", entry="hello") == "hi"
    with pytest.raises(Failed) as err:
        call(life, "tools.run_script", "count.py", args=["notes/a.md"])
    assert err.value.code == "invalid_argument"
