"""Labels and the approval question (tenet 4): whoever answers an ask — the person or an approval
mode — is shown a plain sentence with the method's label beside the data a deterministic judge needs."""
import textwrap

import pytest

from floor import paths, syscalls
from floor.dispatch import Dispatcher
from floor.lifecycle import Lifecycle
from floor.policy import Chain
from secondbrain import manifest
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
    p.write_text("from secondbrain import Plugin, capability\nclass X(Plugin):\n    name = 'x'\n"
                 "    @capability('x', label=3)\n    def go(self, sdk): pass\n")
    with pytest.raises(ManifestError):
        manifest.read(p)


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


def test_the_person_and_an_approval_mode_see_the_sentence_the_label_and_the_data(life):
    assert life.dispatcher.dispatch(Chain("user"), "agent.tidy", ["old/x.md"], {}) == "deleted old/x.md"
    (d,) = life.seen
    assert "delete a note" in d.body and "old/x.md is not a draft" in d.body and "through agent" in d.body
    assert d.detail["label"] == "delete a note" and d.detail["call"] == "notes.delete"
    life.seen.clear()
    life.dispatcher.policy.choose("judge", "judge")
    assert life.dispatcher.dispatch(Chain("user"), "agent.tidy", ["old/x.md"], {}) == "deleted old/x.md"
    assert life.seen == []                                   # the mode said yes: everything it checked was there
