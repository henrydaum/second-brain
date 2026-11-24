"""The bundled memory and skills plugins (bundled/plugins/memory, bundled/plugins/skills): notes and
procedures kept as plain files in the workspace, listed in the system prompt, read on demand.
Loads the real bundled tree on a scratch data folder and calls the tools the way the agent does.

Plugin tests (see tests/README.md): each tool's main path end to end, called through the kind 'tool';
the prompt members' promise that their text stays the same until the notes or skills change (the
prompt cache), and the seed skills copied once at install.
"""
import textwrap

import pytest

from floor import installs, paths, store
from floor.dispatch import Dispatcher
from floor.lifecycle import Lifecycle
from floor.policy import Chain
from secondbrain import Failed

STANDIN = '''
    from secondbrain import Plugin, capability

    class StandIn(Plugin):                  # calls tools and prompt members the way the agent and prompt do
        name = "standin"
        requires = ["agent", "prompt"]

        @capability("standin")
        def tools(self, sdk):
            return sdk.kinds.list("tool")

        @capability("standin")
        def call(self, sdk, name, args):
            return sdk.kinds.call("tool", name, args)

        @capability("standin")
        def prompt(self, sdk, name):
            return sdk.kinds.call("prompt", name, {"conversation": "c1"})
'''


@pytest.fixture
def life(tmp_path, logfile, monkeypatch):
    paths.relocate(tmp_path / "data")                         # no bundled=: the real bundled plugins load
    paths.ensure_layout()
    monkeypatch.setattr(installs, "PIP", lambda args: (0, ""))
    store.write("settings", {"floor.approval_mode": "yolo"})
    folder = paths.WORKSPACE.path / "plugins"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "standin.py").write_text(textwrap.dedent(STANDIN))
    d = Dispatcher()
    life = Lifecycle(d)
    life.start()
    yield life
    life.stop()
    d.close()


def call(life, method, *args, **kwargs):
    return life.dispatcher.dispatch(Chain("user"), method, list(args), kwargs)


def tool(life, member, **args):
    return call(life, "standin.call", member, args)


def test_the_tools_are_members_the_model_can_read(life):
    states = {p["name"]: p["state"] for p in life.list()}
    assert states["memory"] == "active" and states["skills"] == "active", states
    members = {m["name"]: m for m in call(life, "standin.tools")}
    for name in ["memory.remember", "memory.recall", "memory.forget", "skills.use_skill", "skills.save_skill"]:
        m = members[name]
        assert m["doc"].splitlines()[0].strip() and m["label"]
        assert all(p["doc"] for p in m["params"]), name


def test_remember_recall_forget_and_the_index_stays_put(life):
    ws = paths.WORKSPACE.path
    assert "no notes yet" in call(life, "standin.prompt", "memory.index")
    assert tool(life, "memory.remember", topic="Henry's preferences", text="- Likes short answers.") \
        == "Created memory/henrys-preferences.md."
    assert (ws / "memory/henrys-preferences.md").read_text() == "# Henry's preferences\n\n- Likes short answers.\n"
    index = call(life, "standin.prompt", "memory.index")
    assert "- henrys-preferences.md - Henry's preferences" in index
    # appending leaves the index byte-identical (the prompt cache holds)
    assert tool(life, "memory.remember", topic="henrys-preferences", text="- Uses vim.\n- Reviews diffs himself.") \
        == "Added to memory/henrys-preferences.md (now 5 lines)."
    assert call(life, "standin.prompt", "memory.index") == index
    (ws / "memory/deploy.md").write_text("Deploying staging\nstaging is deployed with make ship\n")   # the person's own note
    assert "- deploy.md - Deploying staging" in call(life, "standin.prompt", "memory.index")
    assert "2 note(s)" in tool(life, "memory.recall")
    assert "- Uses vim." in tool(life, "memory.recall", topic="henrys-preferences.md")
    found = tool(life, "memory.recall", query="VIM diffs")
    assert "henrys-preferences.md:4: - Uses vim." in found and "henrys-preferences.md:5: - Reviews diffs" in found
    ranked = tool(life, "memory.recall", query="make staging").splitlines()    # lines with more of the words first
    assert ranked[1:] == ["deploy.md:2: staging is deployed with make ship", "deploy.md:1: Deploying staging"]
    assert "Nothing" in tool(life, "memory.recall", query="emacs")
    assert tool(life, "memory.remember", topic="deploy", text="# How we deploy\nmake ship", replace=True) \
        == "Replaced memory/deploy.md."
    assert "- deploy.md - How we deploy" in call(life, "standin.prompt", "memory.index")
    assert tool(life, "memory.forget", topic="deploy") == "Deleted memory/deploy.md."
    assert not (ws / "memory/deploy.md").exists()
    with pytest.raises(Failed) as err:
        tool(life, "memory.recall", topic="deploy")
    assert err.value.code == "not_found" and "henrys-preferences.md" in str(err.value)


def test_seed_skills_are_installed_listed_read_and_saved(life):
    ws = paths.WORKSPACE.path
    seeds = sorted(p.name for p in (paths.BUNDLED.path / "plugins/skills/seed").iterdir())
    assert seeds == ["check-your-work", "research-with-helpers", "write-a-plugin"]
    for s in seeds:
        assert (ws / "skills" / s / "SKILL.md").read_text() == \
            (paths.BUNDLED.path / "plugins/skills/seed" / s / "SKILL.md").read_text()
    index = call(life, "standin.prompt", "skills.index")
    assert index.splitlines()[0] == "Skills you can use (use_skill to read one):"
    assert len(index.splitlines()) == 4 and "- write-a-plugin: " in index
    text = tool(life, "skills.use_skill", name="write-a-plugin")
    assert "validate" in text
    (ws / "skills/release-notes").mkdir()
    (ws / "skills/release-notes/template.md").write_text("## Changes\n")
    assert tool(life, "skills.save_skill", name="Release notes", description="Draft release notes from git log",
                text="1. git log\n2. fill template.md") == "Saved the skill 'release-notes' in skills/release-notes/SKILL.md."
    assert (ws / "skills/release-notes/SKILL.md").read_text() == \
        "description: Draft release notes from git log\n\n1. git log\n2. fill template.md\n"
    assert "- release-notes: Draft release notes from git log" in call(life, "standin.prompt", "skills.index")
    read = tool(life, "skills.use_skill", name="release-notes")
    assert read.endswith("Other files in skills/release-notes/:\n- template.md")
    with pytest.raises(Failed) as err:
        tool(life, "skills.use_skill", name="nope")
    assert err.value.code == "not_found" and "release-notes" in str(err.value)


def test_seed_skills_are_not_copied_over_the_persons_own(tmp_path, logfile, monkeypatch):
    paths.relocate(tmp_path / "data")
    paths.ensure_layout()
    monkeypatch.setattr(installs, "PIP", lambda args: (0, ""))
    mine = paths.WORKSPACE.path / "skills/check-your-work/SKILL.md"
    mine.parent.mkdir(parents=True)
    mine.write_text("description: my own\n")
    d = Dispatcher()
    life = Lifecycle(d)
    life.start()
    try:
        assert mine.read_text() == "description: my own\n"
        assert (paths.WORKSPACE.path / "skills/write-a-plugin/SKILL.md").exists()
    finally:
        life.stop()
        d.close()
