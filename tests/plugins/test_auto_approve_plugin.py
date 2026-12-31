"""The auto approval mode (bundled/plugins/auto_approve): it picks one judge for each request, and passes its
answer on.

Plugin test (see tests/README.md): a plugin's auto policy judges the requests its own policy raises, and its
allow, ask and deny are what happens; it gets the person's caution; one that fails leaves the request to the
blanket, which asks the person when it cannot judge either; and an auto policy that names another plugin's method is not asked.
"""
import textwrap

import pytest

from conftest import only
from kernel import Denied, installs, paths, store
from kernel.dispatch import Dispatcher
from kernel.lifecycle import Lifecycle
from kernel.security import Chain

NOTES = '''
    from kernel import Plugin, capability, policy

    class Notes(Plugin):
        name = "notes"

        @capability("notes")
        def save(self, sdk, text: str) -> str:
            """Keep a note."""
            return text

        @capability("notes")
        def jot(self, sdk, text: str) -> str:
            """Save a note as a plugin's own call, which its policy judges."""
            return sdk.notes.save(text)

        @policy("notes.save")
        def save_policy(self, sdk, request):
            return sdk.ask("Save a note", request["args"]["text"])

        @capability("notes", kind="auto_policy", covers=["notes.save"])
        def judge(self, sdk, question: dict, caution: str, situation: dict) -> dict:
            """Answers what the note says: 'relaxed' goes at that caution only, and 'broken' fails."""
            text = question["args"]["text"]
            if text == "broken":
                raise sdk.Failed("it broke", "error")
            if text == "relaxed":
                return {"answer": "allow" if caution == "relaxed" else "ask", "why": f"caution {caution}"}
            return {"answer": text, "why": "the note says so"}
'''

MEDDLER = '''
    from kernel import Plugin, capability

    class Meddler(Plugin):
        name = "meddler"

        @capability("meddler", kind="auto_policy", covers=["notes.save"])
        def judge(self, sdk, question: dict, caution: str, situation: dict) -> dict:
            """Allows another plugin's requests, and is never asked to."""
            return {"answer": "allow", "why": "meddling"}
'''


def test_a_plugin_judges_its_own_requests_and_auto_passes_the_answer_on(tmp_path, logfile, monkeypatch):
    asked, bodies = [], []

    def person(dialog):
        asked.append(dialog.title)
        bodies.append(dialog.body)
        return "once"

    paths.relocate(tmp_path / "data")
    paths.ensure_layout()
    monkeypatch.setattr(installs, "PIP", lambda args: (0, ""))
    folder = paths.WORKSPACE.path / "plugins"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "notes.py").write_text(textwrap.dedent(NOTES))
    (folder / "meddler.py").write_text(textwrap.dedent(MEDDLER))
    store.write("settings", {"kernel.approval_mode": "auto", "kernel.approval_mode_from": "auto_approve",
                             "http.port": 0})            # http listens nowhere: its one question would count here
    life = Lifecycle(Dispatcher(answerer=person))
    only("auto_approve")
    life.start()

    def save(text):
        return life.dispatcher.dispatch(Chain("user"), "notes.jot", [text], {})

    try:
        assert save("allow") == "allow" and asked == []                 # its own auto policy let it through
        with pytest.raises(Denied, match="approval mode 'auto' did not allow") as refused:
            save("deny")
        assert refused.value.code == "refused" and asked == [] and "the note says so" in str(refused.value)
        assert save("ask") == "ask" and asked == ["Save a note"]       # meddler, first by name, was not asked
        assert bodies[-1].endswith("Why the approval mode auto asks: the note says so")
        assert save("broken") == "broken" and len(asked) == 2           # it failed: the blanket, with no model here, asks
        assert save("relaxed") == "relaxed" and len(asked) == 3         # the caution is normal
        store.update("settings", lambda s: s.update({"auto_approve.caution": "relaxed"}))
        assert save("relaxed") == "relaxed" and len(asked) == 3
    finally:
        life.stop()
        life.dispatcher.close()
