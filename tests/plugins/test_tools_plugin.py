"""The bundled tools plugin (bundled/plugins/tools): every member of the kind 'tool'
wraps a built-in call and answers text. Loads the real bundled tree on a scratch data
folder, with a workspace plugin standing in for the agent as the definer of 'tool'.

Plugin tests (see tests/README.md): each tool's main path end to end, called through the kind 'tool'
(tenet 8); the read-before-write gate keys on the conversation tag set with sdk.scope (tenet 9).
"""
import os
import textwrap

import pytest

from kernel import installs, paths, store
from kernel.dispatch import Dispatcher
from kernel.lifecycle import Lifecycle
from kernel.security import Chain
from kernel import Failed

# Stands in for the agent plugin: defines the kind 'tool' the way SPEC-2 says the agent will,
# and calls tools through sdk.kinds the way the agent will. Loses the kind to a bundled
# agent once one exists (the first definer by name wins), which is fine: the kind is still there.
STANDIN = '''
    from kernel import Plugin, capability

    class StandIn(Plugin):                  # calls tools the way the agent does (the agent defines the kind)
        name = "standin"
        requires = ["agent"]

        @capability("standin")
        def tools(self, sdk):
            return sdk.kinds.list("tool")

        @capability("standin")
        def call(self, sdk, name, args):
            return sdk.kinds.call("tool", name, args)

        @capability("standin")
        def call_in(self, sdk, conversation, name, args):
            with sdk.scope(conversation=conversation):
                return sdk.kinds.call("tool", name, args)
'''

# Answers the person's side of a dialog, so ask_question has someone to ask.
SCREEN = '''
    from kernel import Plugin, capability

    class Screen(Plugin):
        name = "screen"

        @capability("screen", kind="dialog")
        def show(self, sdk, dialog: dict):
            if dialog["kind"] != "input":
                raise sdk.Failed("approvals are not asked here", "unavailable")
            if dialog["title"].startswith("pass"):
                return None                                  # the person closed it
            schema = dialog["schema"]
            if "enum" in schema:
                return schema["enum"][-1]
            return {"string": "blue", "boolean": True, "integer": 7, "number": 2.5}[schema["type"]]
'''

TOOLS = ["tools.read_file", "tools.write_file", "tools.edit_file", "tools.list_files",
         "tools.search_files", "tools.run_command", "tools.run_script", "tools.info", "tools.validate",
         "tools.ask_question", "tools.todo", "tools.sql_query"]
EXCLUSIVE = {"tools.run_command", "tools.ask_question"}


def put(folder, name, text):
    folder = paths.WORKSPACE.path / folder
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_text(textwrap.dedent(text), encoding="utf-8", newline="\n")     # the same bytes on every platform
    return path


@pytest.fixture
def life(tmp_path, logfile, monkeypatch):
    paths.relocate(tmp_path / "data")                         # no bundled=: the real bundled plugins load
    paths.ensure_layout()
    monkeypatch.setattr(installs, "PIP", lambda args: (0, ""))
    store.write("settings", {"kernel.approval_mode": "yolo"})
    put("plugins", "standin.py", STANDIN)
    put("plugins", "screen.py", SCREEN)
    put("notes", "a.md", "alpha\nbeta\ngamma\n")
    put("notes/deep", "b.txt", "beta again\n")
    put("scripts", "count.py", "def main(sdk, path, title='count'):\n"
                               "    return {'title': title, 'lines': len(sdk.fs.read(path).splitlines())}\n"
                               "def hello(sdk):\n    return 'hi'\n"
                               "def chatty(sdk):\n    print('working')\n    return 'done'\n")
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


def in_conv(life, conversation, tool, **args):
    """Call a tool inside a conversation, as the agent's turns do (the tag the read gate keys on)."""
    return call(life, "standin.call_in", conversation, tool, args)


# --- loading ---------------------------------------------------------------------------------

def test_tools_load_from_the_bundled_tree_as_members_of_tool(life):
    states = {p["name"]: p["state"] for p in life.list()}
    assert states["tools"] == "active" and states["standin"] == "active", states
    members = {m["name"]: m for m in call(life, "standin.tools")}
    assert sorted(n for n in members if n.startswith("tools.")) == sorted(TOOLS)
    assert all(members[n]["meta"]["exclusive"] is (n in EXCLUSIVE) for n in TOOLS)
    for name in TOOLS:                                        # the model reads these: a summary, then every parameter
        m = members[name]
        assert m["doc"].splitlines()[0].strip() and m["label"]
        for p in m["params"]:
            assert p["doc"], f"{name}: no Args: line for {p['name']}"
            assert p["name"] in m["schema"]["properties"]
    assert members["tools.read_file"]["schema"]["required"] == ["path"]


# --- files -----------------------------------------------------------------------------------

def test_write_then_read_whole_windowed_capped_and_binary(life):
    assert call(life, "tools.write_file", "out/new.txt", "one\ntwo\nthree\nfour\n").startswith("wrote 19 bytes to ")
    assert (paths.WORKSPACE.path / "out/new.txt").read_text() == "one\ntwo\nthree\nfour\n"
    assert via_kind(life, "tools.read_file", path="out/new.txt") == "   1| one\n   2| two\n   3| three\n   4| four\n"
    assert via_kind(life, "tools.read_file", path="out/new.txt", line_numbers=False) == "one\ntwo\nthree\nfour\n"
    assert call(life, "tools.read_file", "out/new.txt", 2, 3, False) == "[lines 2-3 of 4]\ntwo\nthree\n"
    assert call(life, "tools.read_file", "out/new.txt", start=4) == "[lines 4-4 of 4]\n   4| four\n"
    assert call(life, "tools.read_file", "out/new.txt", 1, 99, line_numbers=False) == "one\ntwo\nthree\nfour\n"
    assert "nothing from line 9" in call(life, "tools.read_file", "out/new.txt", 9)
    with pytest.raises(Failed) as err:
        call(life, "tools.read_file", "out/new.txt", 3, 2)
    assert err.value.code == "invalid_argument"
    with pytest.raises(Failed) as err:
        call(life, "tools.read_file", "out/missing.txt")
    assert err.value.code == "not_found"
    # a long file is cut at whole lines; a binary file is reported, not shown
    put("big", "long.txt", "".join(f"line {n} " + "x" * 90 + "\n" for n in range(1, 1001)))   # ~100 KB
    first = call(life, "tools.read_file", "big/long.txt")
    assert first.startswith("[lines 1-") and len(first) < 20_300
    shown = int(first.split("\n", 1)[0].split("-")[1].split(" ")[0])
    assert first.endswith(f"[cut at 20000 characters; continue with start={shown + 1}]")
    assert first.splitlines()[-2].startswith(f"{shown:>4}| line {shown} ")           # whole lines only
    nxt = call(life, "tools.read_file", "big/long.txt", start=shown + 1)
    assert nxt.splitlines()[1].startswith(f"{shown + 1:>4}| line {shown + 1} ")
    (paths.WORKSPACE.path / "big/blob.bin").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00" + bytes(range(256)) * 4)
    assert call(life, "tools.read_file", "big/blob.bin") == "big/blob.bin: binary file, 1034 bytes; not shown as text"
    # an image is attached, for the model to see
    (paths.WORKSPACE.path / "big/pic.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00" + bytes(range(256)) * 4)
    assert call(life, "tools.read_file", "big/pic.png") == {
        "text": "big/pic.png: an image, 1,034 bytes. It is attached: you are shown the file itself.",
        "attachments": [str(paths.WORKSPACE.path / "big/pic.png")]}
    put("big", "empty.txt", "")
    assert call(life, "tools.read_file", "big/empty.txt") == "(empty file)"


def test_edit_file_replaces_exactly_one_match_or_all_when_asked(life):
    answer = via_kind(life, "tools.edit_file", path="notes/a.md", old="beta\n", new="BETA\nbeta2\n")
    assert answer.startswith("edited notes/a.md")
    assert (paths.WORKSPACE.path / "notes/a.md").read_text() == "alpha\nBETA\nbeta2\ngamma\n"
    assert call(life, "tools.edit_file", "notes/a.md", "gamma\n", "")                   # deletion
    assert (paths.WORKSPACE.path / "notes/a.md").read_text() == "alpha\nBETA\nbeta2\n"
    # zero or several matches are refused, and the file is untouched
    put("notes", "a.md", "alpha\nbeta\ngamma\n")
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
    # replace_all, and a hint when line numbers were pasted in
    put("notes", "c.txt", "x = 1\ny = x\nz = x\n")
    with pytest.raises(Failed) as err:
        call(life, "tools.edit_file", "notes/c.txt", "x", "w")
    assert "replace_all" in str(err.value)
    assert call(life, "tools.edit_file", "notes/c.txt", "x", "w", replace_all=True).startswith(
        "edited notes/c.txt: replaced 3 occurrence(s)")
    assert (paths.WORKSPACE.path / "notes/c.txt").read_text() == "w = 1\ny = w\nz = w\n"
    # a file with Windows line endings: 'old' comes with plain newlines (read_file hides the \r) and still matches
    (paths.WORKSPACE.path / "notes/d.txt").write_bytes(b"one\r\ntwo\r\nthree\r\n")
    assert call(life, "tools.edit_file", "notes/d.txt", "one\ntwo\n", "uno\ndos\n").startswith("edited notes/d.txt")
    assert (paths.WORKSPACE.path / "notes/d.txt").read_bytes() == b"uno\r\ndos\r\nthree\r\n"
    with pytest.raises(Failed) as err:                                   # copied from a numbered read_file
        call(life, "tools.edit_file", "notes/c.txt", "   2| y = w\n   3| z = w", "q")
    assert err.value.code == "not_found" and "line numbers" in str(err.value)


def test_list_and_search_files(life):
    flat = call(life, "tools.list_files", "notes").splitlines()
    assert flat == ["a.md  (17 bytes)", "deep/"]
    deep = via_kind(life, "tools.list_files", path="notes", recursive=True).splitlines()
    assert deep == ["a.md  (17 bytes)", "deep/", "deep/b.txt  (11 bytes)"]
    assert call(life, "tools.list_files", "notes", "**/*.txt", True).splitlines() == ["deep/b.txt  (11 bytes)"]
    assert call(life, "tools.list_files", "notes", "*.nope") == "(nothing)"
    hits = via_kind(life, "tools.search_files", pattern="beta", path="notes").splitlines()
    assert sorted(hits) == ["a.md:2: beta", "deep/b.txt:1: beta again"]
    assert call(life, "tools.search_files", "zeta", "notes") == "(no matches)"
    put("notes", "c.py", "def Beta():\n    return 1\n")
    assert call(life, "tools.search_files", "b.t", "notes") == "(no matches)"             # plain text by default
    hits = call(life, "tools.search_files", r"^b\w+", "notes", regex=True).splitlines()
    assert sorted(hits) == ["a.md:2: beta", "deep/b.txt:1: beta again"]
    assert call(life, "tools.search_files", "beta", "notes", glob="*.py", case_insensitive=True) == "c.py:1: def Beta():"
    around = call(life, "tools.search_files", "beta", "notes", glob="*.md", context_lines=1)
    assert "alpha" in around and "gamma" in around
    assert sorted(call(life, "tools.search_files", "beta", "notes", mode="files").splitlines()) == ["a.md", "deep/b.txt"]
    assert call(life, "tools.search_files", "beta", "notes", mode="count", glob="*.md") == "a.md: 1"
    with pytest.raises(Failed):
        call(life, "tools.search_files", "beta", "notes", mode="lines")


# --- programs --------------------------------------------------------------------------------

@pytest.mark.skipif(os.name == "nt", reason="POSIX programs and sh quoting")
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
    # a timeout (generous: a 5 s sleep against 1 s)
    with pytest.raises(Failed) as err:
        call(life, "tools.run_command", ["sleep", "5"], timeout=1)
    assert err.value.code == "timeout"
    assert call(life, "tools.run_command", ["true"], timeout=5).startswith("$ true\nexit code: 0")
    with pytest.raises(Failed) as err:
        call(life, "tools.run_command", ["true"], timeout=0)
    assert err.value.code == "invalid_argument"


def test_run_script_passes_args_and_returns_text(life):
    answer = via_kind(life, "tools.run_script", name="count.py", args={"path": "notes/a.md", "title": "notes"})
    assert answer == '{\n  "title": "notes",\n  "lines": 3\n}'
    assert call(life, "tools.run_script", "count.py", entry="hello") == "hi"
    assert call(life, "tools.run_script", "count.py", entry="chatty") == "working\ndone"   # what it printed, then its answer
    with pytest.raises(Failed) as err:
        call(life, "tools.run_script", "count.py", args=["notes/a.md"])
    assert err.value.code == "invalid_argument"


# --- the read-before-write gate ----------------------------------------------------------------

def test_read_before_write_gate(life):
    with pytest.raises(Failed) as err:
        in_conv(life, "c1", "tools.edit_file", path="notes/a.md", old="beta", new="BETA")
    assert err.value.code == "not_read"
    in_conv(life, "c1", "tools.read_file", path="notes/a.md", start=1, end=1)          # a partial read counts
    assert in_conv(life, "c1", "tools.edit_file", path="notes/a.md", old="beta", new="BETA").startswith("edited")
    assert in_conv(life, "c1", "tools.edit_file", path="notes/a.md", old="gamma", new="G")   # its own edit is known
    with pytest.raises(Failed) as err:                                   # another conversation has not read it
        in_conv(life, "c2", "tools.edit_file", path="notes/a.md", old="alpha", new="A")
    assert err.value.code == "not_read"
    put("notes", "a.md", "alpha\nBETA\nG\nchanged elsewhere\n")         # someone else writes it
    with pytest.raises(Failed) as err:
        in_conv(life, "c1", "tools.edit_file", path="notes/a.md", old="alpha", new="A")
    assert err.value.code == "stale"
    in_conv(life, "c1", "tools.read_file", path="notes/a.md")
    assert in_conv(life, "c1", "tools.edit_file", path="notes/a.md", old="alpha", new="A").startswith("edited")
    assert (paths.WORKSPACE.path / "notes/a.md").read_text() == "A\nBETA\nG\nchanged elsewhere\n"
    # write_file: new files are free, existing ones need a read
    assert in_conv(life, "c3", "tools.write_file", path="out/fresh.md", text="new\n").startswith("wrote 4 bytes")
    assert in_conv(life, "c3", "tools.write_file", path="out/fresh.md", text="again\n")   # it wrote it itself
    with pytest.raises(Failed) as err:
        in_conv(life, "c3", "tools.write_file", path="notes/a.md", text="gone\n")
    assert err.value.code == "not_read"
    assert (paths.WORKSPACE.path / "notes/a.md").read_text() == "A\nBETA\nG\nchanged elsewhere\n"
    in_conv(life, "c3", "tools.read_file", path="notes/a.md")
    assert in_conv(life, "c3", "tools.write_file", path="notes/a.md", text="kept\n").startswith("wrote")
    assert call(life, "tools.write_file", "notes/deep/b.txt", "no conversation, no gate\n")


# --- search and commands --------------------------------------------------------------------------

# --- looking things up ------------------------------------------------------------------------------

def test_info_menu_and_the_sdk_guide_by_section(life):
    menu = via_kind(life, "tools.info")
    assert all(t in menu for t in ("sdk", "docs", "plugins", "kinds", "tools", "methods"))
    toc = call(life, "tools.info", "sdk")
    assert toc.startswith("SDK.md: ") and "Files" in toc and "sdk.fs.read" not in toc
    files = call(life, "tools.info", "sdk", "files")
    assert files.startswith("### Files") and "sdk.fs.read(path)" in files and "### The network" not in files
    number = next(ln.split(".")[0].strip() for ln in toc.splitlines() if "Files" in ln)
    assert call(life, "tools.info", "sdk", number) == files
    big = call(life, "tools.info", "sdk", "kinds")                      # too big with its subsections: a list of them
    assert len(big) <= 12_500 and "Closed kinds" in big
    with pytest.raises(Failed) as err:
        call(life, "tools.info", "sdk", "no such section at all")
    assert err.value.code == "not_found"
    with pytest.raises(Failed):
        call(life, "tools.info", "weather")
    assert "POLICY.md" in call(life, "tools.info", "docs")
    assert call(life, "tools.info", "docs", "policy").startswith("POLICY.md: ")
    plugins = call(life, "tools.info", "plugins")
    assert "tools [active]" in plugins and "database [active]" in plugins
    tools = call(life, "tools.info", "plugins", "tools")
    assert "state: active" in tools and "tools.read_file(path: str" in tools
    kinds = call(life, "tools.info", "kinds")
    assert "tool (by agent" in kinds
    assert "tools.edit_file (tools, active)" in call(life, "tools.info", "kinds", "tool")
    assert "tools.validate(path: string)" in call(life, "tools.info", "tools")
    one = call(life, "tools.info", "tools", "edit_file")
    assert "replace_all: boolean (default false)" in one
    assert "fs.read" in call(life, "tools.info", "methods")
    assert call(life, "tools.info", "methods", "fs.stat").startswith("fs.stat(")


def test_validate_fails_a_broken_plugin_and_reports_a_good_ones_state(life):
    put("plugins", "broken.py", "import os\nfrom kernel import Plugin\n\nclass Broken(Plugin):\n    name = 'broken'\n")
    with pytest.raises(Failed) as err:
        via_kind(life, "tools.validate", path="broken.py")
    assert err.value.code == "invalid" and "Will not load" in str(err.value) and "os" in str(err.value)
    good = call(life, "tools.validate", "plugins/standin.py")
    assert "Passes" in good and "The plugin 'standin' is active" in good
    put("plugins", "later.py", "from kernel import Plugin\n\nclass Later(Plugin):\n    name = 'later'\n")
    assert "Passes" in call(life, "tools.validate", "later.py")


# --- the person, the plan, the database ----------------------------------------------------------

def test_ask_question_puts_it_to_the_person(life):
    assert via_kind(life, "tools.ask_question", question="Favourite colour?") == "The person answered: blue"
    assert call(life, "tools.ask_question", "Which?", options=["md", "txt"]) == "The person answered: txt"
    assert call(life, "tools.ask_question", "How many?", type="integer") == "The person answered: 7"
    assert "did not answer" in call(life, "tools.ask_question", "pass on this one?")


def test_todo_keeps_a_plan_per_conversation(life):
    plan = in_conv(life, "c1", "tools.todo", items=[{"text": "read", "status": "done"},
                                                     {"text": "edit", "status": "doing"}, "test"])
    assert plan == "Plan (1 of 3 done):\n[x] read\n[>] edit\n[ ] test"
    assert in_conv(life, "c1", "tools.todo", items=[]) == "The plan is empty."
    with pytest.raises(Failed) as err:
        in_conv(life, "c1", "tools.todo", items=[{"text": "x", "status": "started"}])
    assert err.value.code == "invalid_argument"


def test_sql_query_reads_the_database(life):
    rows = via_kind(life, "tools.sql_query", sql="SELECT ? AS a, ? AS b", params=[1, "two"])
    assert rows == "a | b\n1 | two\n(1 row(s))"
    assert call(life, "tools.sql_query", "SELECT name FROM sqlite_master WHERE name = 'nothing'") == "(no rows)"
    with pytest.raises(Failed):
        call(life, "tools.sql_query", "DELETE FROM sqlite_master")
