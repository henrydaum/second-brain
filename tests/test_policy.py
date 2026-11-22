"""The security policy: verdicts, the rules beside the syscalls, running code."""
import dataclasses
import textwrap

import pytest

from floor import paths, policy, rules
from floor.boxes import open_plugin
from floor.dispatch import Dispatcher
from floor.policy import FREE, Ask, Chain, Never, Policy, Question
from floor.syscalls import Caller
from floor.validator import validate
from secondbrain import Denied, manifest

USER = Chain("user", ("cleaner",))
ASK = Ask("Delete something", "a.txt")


class Asker:
    def __init__(self, *answers):
        self.answers, self.asked = list(answers), []

    def __call__(self, q) -> str:
        self.asked.append(getattr(q, "question", None) or q)    # a Question, or an approval Dialog carrying one
        return self.answers.pop(0)


def check(p, chain=USER, verdict=ASK, call="files.delete"):
    p.check(chain, "workspace:cleaner", call, verdict, {"path": "a.txt"})


def code(fn):
    with pytest.raises(Denied) as err:
        fn()
    return err.value.code


# --- the decision ---------------------------------------------------------------------

def test_free_and_never_never_ask():
    ask = Asker()
    p = Policy(ask)
    check(p, verdict=FREE)
    assert code(lambda: check(p, verdict=Never("no"))) == "never"
    assert ask.asked == []


def test_ask_shows_the_floors_question_and_a_yes_covers_one_call():
    ask = Asker("once", "once")
    p = Policy(ask)
    check(p)
    check(p)                                                      # nothing remembered: asked again
    q = ask.asked[0]
    assert (q.who, q.call, q.title, q.args, str(q.chain)) == ("workspace:cleaner", "files.delete", "Delete something",
                                                               {"path": "a.txt"}, "user → cleaner")
    assert q.options == (("once", "Allow once"), ("always", "Always allow 'cleaner' using files"),
                         ("no", "Deny once"), ("never", "Always deny 'cleaner' using files"))
    assert "user → cleaner" in q.describe() and "[Allow once]" in q.describe()


def test_no_refuses_this_call_and_nothing_more():
    ask = Asker("no", "once")
    p = Policy(ask)
    assert code(lambda: check(p)) == "refused"
    check(p)                                                      # the next call is asked afresh, and may be allowed
    assert len(ask.asked) == 2


def test_nobody_there_means_refuse_never_wait():
    ask = Asker()
    p = Policy(ask)
    assert code(lambda: check(p, Chain("floor", ("cleaner",)))) == "unattended"   # the floor's own work never asks
    assert code(lambda: check(Policy(), USER)) == "unattended"     # no approver at all
    assert ask.asked == []
    ask.answers = ["once"]
    check(p, Chain("plugin", ("cleaner",)))                        # a plugin's own thread or timer may ask
    assert str(ask.asked[0].chain) == "plugin → cleaner"


def test_always_adds_to_the_standing_list(data_dir):
    ask = Asker("always")
    p = Policy(ask)
    check(p, verdict=Ask("Reach a site", "x", ("allowed_hosts", ("example.com",))))
    assert ("always", "Always allow example.com") in ask.asked[0].options
    assert policy.standing("allowed_hosts") == ["example.com"]
    policy.remember("allowed_hosts", ["example.com", "other.org"])
    assert policy.standing("allowed_hosts") == ["example.com", "other.org"]


# --- the rules beside the syscalls ----------------------------------------------------------

@pytest.fixture
def caller(data_dir):
    paths.ensure_layout()
    return Caller("notes", "workspace:notes", "workspace", Chain("user", ("notes",)), None)


def test_writes(caller, tmp_path):
    rule = rules.writes("path")
    assert rule(caller, {"path": "notes/today.md"}) is FREE                       # relative: in the workspace
    assert rule(caller, {"path": str(paths.TEMP / "x")}) is FREE
    outside = rule(caller, {"path": str(tmp_path / "elsewhere" / "x.md")})
    assert isinstance(outside, Ask) and outside.always == ("writable_folders", (str(tmp_path / "elsewhere"),))
    policy.remember("writable_folders", [str(tmp_path / "elsewhere")])
    assert rule(caller, {"path": str(tmp_path / "elsewhere" / "deep" / "x.md")}) is FREE
    for own in (paths.DATA_DIR / "settings.json", paths.LOGS / "x.log", paths.ROOT_DIR / "floor" / "policy.py"):
        assert isinstance(rule(caller, {"path": str(own)}), Never), own
    (paths.WORKSPACE.path / "link").symlink_to(paths.DATA_DIR / "settings.json")
    assert isinstance(rule(caller, {"path": "link"}), Never)                      # judged where it really points


def test_move(caller, tmp_path):
    inside, outside = "a.md", str(tmp_path / "b.md")
    assert rules.move(caller, {"src": inside, "dst": "b.md", "copy": False}) is FREE
    assert isinstance(rules.move(caller, {"src": outside, "dst": inside, "copy": False}), Ask)   # the source is removed
    assert rules.move(caller, {"src": outside, "dst": inside, "copy": True}) is FREE           # only read


def test_reaches(caller):
    rule = rules.reaches("url")
    asked = rule(caller, {"url": "https://api.example.com/x", "to_file": None})
    assert isinstance(asked, Ask) and asked.always == ("allowed_hosts", ("api.example.com",))
    policy.remember("allowed_hosts", ["example.com"])
    assert rule(caller, {"url": "https://api.example.com/x", "to_file": None}) is FREE      # subdomains covered
    assert isinstance(rule(caller, {"url": "https://notexample.com/", "to_file": None}), Ask)
    assert isinstance(rule(caller, {"url": "https://example.com/", "to_file": str(paths.DATA_DIR / "plugins.json")}), Never)
    mine = {"url": "https://example.com/", "to_file": None, "headers": {"K": "<secret:notes.secret_key>"}}
    assert rule(caller, mine) is FREE                                             # its own secret
    theirs = {"url": "https://unlisted.org/", "to_file": None, "headers": {"K": "<secret:mail.secret_key>"}}
    assert isinstance(rule(caller, theirs), Never)                                # refused before any question is asked


def test_runs(caller):
    rule = rules.runs("argv")
    asked = rule(caller, {"argv": ["git", "push", "--force"], "shell": None})
    assert isinstance(asked, Ask) and asked.always == ("allowed_commands", ("git push",))
    policy.remember("allowed_commands", ["git push", "rm"])
    assert rule(caller, {"argv": ["git", "push"], "shell": None}) is FREE
    assert rule(caller, {"argv": "rm -rf build", "shell": "default"}) is FREE
    assert isinstance(rule(caller, {"argv": ["git", "pull"], "shell": None}), Ask)
    piped = rule(caller, {"argv": "ls | sh", "shell": "default"})                  # every part is judged; sh has no name
    assert isinstance(piped, Ask) and piped.always is None
    assert rules.command_prefix(["pytest", "test_x.py"]) == "pytest"
    assert rules.command_prefix(["/usr/bin/Git.exe", "log"]) == ""                 # a path is not the bare program


def test_settings_and_secrets(caller):
    rule = rules.writes_setting("key")
    assert rule(caller, {"key": "max_results"}) is FREE                             # its own
    assert isinstance(rule(caller, {"key": "mail.smtp_host"}), Ask)
    assert isinstance(rule(caller, {"key": "floor.max_download_mb"}), Ask)
    for name in policy.STANDING:
        assert isinstance(rule(caller, {"key": f"floor.{name}"}), Never)
    reveal = rules.reveals_secret("key")
    assert reveal(caller, {"key": "secret_token"}) is FREE
    assert isinstance(reveal(caller, {"key": "mail.secret_password"}), Never)


# --- running code ------------------------------------------------------------------------

def test_code(data_dir):
    trusted = validate({"p.py": b"import json\n"})
    lite = validate({"p.py": b"import sqlite3\nimport PIL\n"})
    opaque = validate({"p.py": b"x = getattr(a, b)\n"})
    assert policy.code("p", "workspace", trusted) is FREE
    assert policy.code("p", "bundled", lite) is FREE                               # shipping it is the consent
    asked = policy.code("p", "workspace", lite)
    assert isinstance(asked, Ask) and asked.always == ("allowed_imports", ("PIL", "sqlite3"))
    policy.remember("allowed_imports", ["PIL", "sqlite3"])
    assert policy.code("p", "workspace", lite) is FREE
    asked = policy.code("p", "workspace", opaque)
    assert isinstance(asked, Ask) and asked.always is None


# --- through dispatch -----------------------------------------------------------------------

WRITER = '''
from secondbrain import Plugin, capability

class Writer(Plugin):
    name = "writer"

    @capability("writer")
    def write(self, sdk, path: str) -> dict:
        return sdk.fs.write(path, "hi")


    @capability("writer")
    def standing(self, sdk) -> None:
        sdk.config.write("floor.allowed_hosts", ["evil.example"])
'''


@pytest.fixture
def writer(data_dir):
    paths.ensure_layout()
    folder = paths.WORKSPACE.path / "plugins"
    (folder / "writer.py").write_text(textwrap.dedent(WRITER))
    ask = Asker()
    d = Dispatcher(answerer=ask)
    box = open_plugin(manifest.read(folder / "writer.py"), d)
    box.ask = ask
    yield box
    box.stop()


def test_a_plugins_syscalls_are_judged_on_their_arguments(writer, tmp_path):
    assert writer.call("writer.write", ["inside.md"])["bytes"] == 2                # the workspace: free, unattended
    with pytest.raises(Denied) as err:
        writer.call("writer.write", [str(tmp_path / "out.md")])
    assert err.value.code == "unattended"
    writer.ask.answers = ["always"]
    chain = Chain("user")
    writer.call("writer.write", [str(tmp_path / "out.md")], chain=chain)
    (q,) = writer.ask.asked
    assert q.call == "fs.write" and q.who == "workspace:writer" and q.args["path"] == str(tmp_path / "out.md")
    data = q.data()                                                                 # the full context, as plain data
    assert data["capability"] == "fs" and data["caller"] == {"name": "writer", "tree": "workspace", "trusted": True,
                                                              "description": "", "provides": ["writer"], "requires": []}
    assert data["chain"] == {"root": "user", "links": ["writer"], "attended": True, "text": "user → writer"}
    assert data["always"] == {"list": "writable_folders", "entries": [str(tmp_path)]} and data["person"] is False
    assert [o["answer"] for o in data["options"]] == ["once", "always", "no", "never"] and data["args"]["data"] == "hi"
    writer.call("writer.write", [str(tmp_path / "again.md")])                       # the folder is allowed now
    assert policy.standing("writable_folders") == [str(tmp_path)]


def test_plugins_cannot_widen_their_own_permissions(writer):
    with pytest.raises(Denied) as err:
        writer.call("writer.standing", chain=Chain("user"))
    assert err.value.code == "never" and writer.ask.asked == []
