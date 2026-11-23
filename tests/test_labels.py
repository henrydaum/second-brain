"""Human-readable labels on capability methods, and the approval object every
judge receives: a plain sentence for a person (or a model) beside the data a
deterministic judge needs."""
import textwrap

import pytest

from floor import paths, syscalls
from floor.dispatch import Dispatcher
from floor.lifecycle import Lifecycle
from floor.policy import Ask, Chain, Policy
from secondbrain import Denied, capability, manifest
from secondbrain.manifest import ManifestError

NOTES = '''
from secondbrain import Plugin, capability, policy

class Notes(Plugin):
    name = "notes"

    @capability("notes", label="delete a note")
    def delete(self, sdk, path: str) -> str:
        return "deleted " + path

    @policy("notes.delete")
    def delete_policy(self, sdk, request):
        return sdk.ask("Delete a note", request["args"]["path"] + " is not a draft")
'''

AGENT = '''
from secondbrain import Plugin, capability

class Agent(Plugin):
    name = "agent"

    @capability("agent")
    def tidy(self, sdk, path: str) -> str:
        return sdk.notes.delete(path)
'''

JUDGE = '''
from secondbrain import Plugin, capability

class Judge(Plugin):
    name = "judge"
    seen = []

    @capability("judge", kind="approval_mode")
    def judge(self, sdk, question: dict):
        """Records what it is shown; refuses, so the test can read the record through the refusal."""
        return question["text"] == "'agent' wants to delete a note: old/x.md is not a draft" \
            and question["label"] == "delete a note" and question["call"] == "notes.delete" \
            and question["args"] == {"path": "old/x.md"} and question["caller"]["name"] == "agent"
'''


def test_every_builtin_method_has_a_label():
    missing = [name for name, (fn, _) in syscalls.methods(syscalls.standard()).items()
               if not getattr(fn, "__label__", "")]
    assert missing == []


def test_the_manifest_reads_a_label_and_checks_it(tmp_path):
    p = tmp_path / "notes.py"
    p.write_text(textwrap.dedent(NOTES))
    (m,) = manifest.read(p).methods
    assert (m.full_name, m.label) == ("notes.delete", "delete a note")
    for bad, words in [('label=3', "plain text"), ('label="a" * 100', "plain text"),
                       ('label="' + "x" * 81 + '"', "at most 80"), ('title="x"', "keywords other than label and kind belong to a kind")]:
        p.write_text(f"from secondbrain import Plugin, capability\nclass X(Plugin):\n    name = 'x'\n"
                     f"    @capability('x', {bad})\n    def go(self, sdk): pass\n")
        with pytest.raises(ManifestError, match=words):
            manifest.read(p)
    with pytest.raises(TypeError):
        capability("x", label="two\nlines")


def test_a_question_carries_a_sentence_and_the_label():
    seen = []
    p = Policy(lambda q: seen.append(q) or "once")
    p.check(Chain("user", ("helper",)), "workspace:helper", "proc.run", Ask("Run a command", "git push", ("git push",),
            always=False), {"argv": ["git", "push"]}, {"name": "helper"}, label="run a command")
    (q,) = seen
    data = q.data()
    assert data["text"] == "'helper' wants to run a command: git push"
    assert data["label"] == "run a command" and data["call"] == "proc.run" and data["args"] == {"argv": ["git", "push"]}
    assert [o["label"] for o in data["options"]] == ["Allow once", "Always allow: run a command — git push",
                                                     "Deny once", "Always deny: run a command — git push"]


@pytest.fixture
def life(logfile):
    paths.ensure_layout()
    for name, source in (("notes", NOTES), ("agent", AGENT), ("judge", JUDGE)):
        (paths.WORKSPACE.path / "plugins" / f"{name}.py").write_text(textwrap.dedent(source))
    seen = []
    life = Lifecycle(Dispatcher(answerer=lambda d: seen.append(d) or "once"))
    life.seen = seen
    life.start()
    yield life
    life.stop()
    life.dispatcher.close()


def test_the_person_sees_the_label_and_the_dialog_carries_the_whole_object(life):
    assert life.dispatcher.dispatch(Chain("user"), "agent.tidy", ["old/x.md"], {}) == "deleted old/x.md"
    (d,) = life.seen
    assert d.body.splitlines()[0] == "'agent' wants to delete a note: old/x.md is not a draft"
    assert "started by you, through agent" in d.body
    assert d.detail["label"] == "delete a note" and d.detail["call"] == "notes.delete"
    assert d.data()["detail"]["text"] == d.body.splitlines()[0]


def test_an_approval_mode_gets_the_sentence_and_the_data(life):
    life.dispatcher.policy.choose("judge", "judge")
    assert life.dispatcher.dispatch(Chain("user"), "agent.tidy", ["old/x.md"], {}) == "deleted old/x.md"
    assert life.seen == []                                   # the mode said yes: everything it checked was there
