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
    check(p, verdict=Ask("Reach a site", "x", ("example.com",), always=False), call="net.http")
    assert ("always", "Always allow example.com") in ask.asked[0].options
    assert policy.standing("net") == ["example.com"]
    policy.remember("net", ["example.com", "other.org"])
    assert policy.standing("net") == ["example.com", "other.org"]


# --- the rules beside the syscalls ----------------------------------------------------------

@pytest.fixture
def caller(data_dir):
    paths.ensure_layout()
    return Caller("notes", "workspace:notes", "workspace", Chain("user", ("notes",)), None)


def request(key, args):
    """What a built-in's policy receives: the arguments, who asks, and the standing
    grants for its capability — as floor/dispatch.py builds it."""
    return {"args": args, "caller": {"name": "notes", "chain": "user → notes"}, "standing": policy.standing(key)}


def test_writes(caller, tmp_path):
    def rule(args):
        return rules.writes(caller, request("fs", args))
    assert rule({"path": "notes/today.md"}) is FREE                               # relative: in the workspace
    assert rule({"path": str(paths.TEMP / "x")}) is FREE
    outside = rule({"path": str(tmp_path / "elsewhere" / "x.md")})
    assert isinstance(outside, Ask) and outside.grant == (str(tmp_path / "elsewhere"),) and outside.always is False
    policy.remember("fs", [str(tmp_path / "elsewhere")])
    assert rule({"path": str(tmp_path / "elsewhere" / "deep" / "x.md")}) is FREE
    for own in (paths.DATA_DIR / "settings.json", paths.LOGS / "x.log", paths.ROOT_DIR / "floor" / "policy.py"):
        assert isinstance(rule({"path": str(own)}), Never), own
    (paths.WORKSPACE.path / "link").symlink_to(paths.DATA_DIR / "settings.json")
    assert isinstance(rule({"path": "link"}), Never)                              # judged where it really points


def test_move(caller, tmp_path):
    inside, outside = "a.md", str(tmp_path / "b.md")
    def move(args):
        return rules.move(caller, request("fs", args))
    assert move({"src": inside, "dst": "b.md", "copy": False}) is FREE
    assert isinstance(move({"src": outside, "dst": inside, "copy": False}), Ask)   # the source is removed
    assert move({"src": outside, "dst": inside, "copy": True}) is FREE            # only read


def test_reaches(caller, tmp_path):
    def rule(args):
        return rules.reaches(caller, request("net", args))
    asked = rule({"url": "https://api.example.com/x", "to_file": None})
    assert isinstance(asked, Ask) and asked.grant == ("api.example.com",) and asked.always is False
    policy.remember("net", ["example.com"])
    assert rule({"url": "https://api.example.com/x", "to_file": None}) is FREE      # subdomains covered
    assert isinstance(rule({"url": "https://notexample.com/", "to_file": None}), Ask)
    assert isinstance(rule({"url": "https://example.com/", "to_file": str(paths.DATA_DIR / "plugins.json")}), Never)
    download = {"url": "https://example.com/", "to_file": str(tmp_path / "dl" / "x.bin")}
    assert isinstance(rule(download), Ask)                                        # a download is a write too
    policy.remember("fs", [str(tmp_path / "dl")])
    assert rule(download) is FREE                                                 # ... judged by fs's standing grants
    mine = {"url": "https://example.com/", "to_file": None, "headers": {"K": "<secret:notes.secret_key>"}}
    assert rule(mine) is FREE                                                     # its own secret
    theirs = {"url": "https://unlisted.org/", "to_file": None, "headers": {"K": "<secret:mail.secret_key>"}}
    assert isinstance(rule(theirs), Never)                                        # refused before any question is asked


def test_runs(caller):
    def rule(args):
        return rules.runs(caller, request("proc", args))
    asked = rule({"argv": ["git", "push", "--force"], "shell": None})
    assert isinstance(asked, Ask) and asked.grant == ("git push",) and asked.always is False
    policy.remember("proc", ["git push", "rm"])
    assert rule({"argv": ["git", "push"], "shell": None}) is FREE
    assert rule({"argv": "rm -rf build", "shell": "default"}) is FREE
    assert isinstance(rule({"argv": ["git", "pull"], "shell": None}), Ask)
    piped = rule({"argv": "ls | sh", "shell": "default"})                          # every part is judged; sh has no name
    assert isinstance(piped, Ask) and piped.grant is None and piped.always is False
    assert rules.command_prefix(["pytest", "test_x.py"]) == "pytest"
    assert rules.command_prefix(["/usr/bin/Git.exe", "log"]) == ""                 # a path is not the bare program


def test_settings_and_secrets(caller):
    def rule(args):
        return rules.writes_setting(caller, request("config", args))
    assert rule({"key": "max_results"}) is FREE                                     # its own
    assert isinstance(rule({"key": "mail.smtp_host"}), Ask)
    assert isinstance(rule({"key": "floor.max_download_mb"}), Ask)
    for name in ("standing", "always_allow", "always_deny", "approval_mode", *policy.OLD_LISTS):
        assert isinstance(rule({"key": f"floor.{name}"}), Never)
    def reveal(args):
        return rules.reveals_secret(caller, request("secrets", args))
    assert reveal({"key": "secret_token"}) is FREE
    assert isinstance(reveal({"key": "mail.secret_password"}), Never)


# --- running code ------------------------------------------------------------------------

def test_code(data_dir):
    trusted = validate({"p.py": b"import json\n"})
    lite = validate({"p.py": b"import sqlite3\nimport PIL\n"})
    opaque = validate({"p.py": b"x = getattr(a, b)\n"})
    assert policy.code("p", "workspace", trusted) is FREE
    assert policy.code("p", "bundled", lite) is FREE                               # shipping it is the consent
    asked = policy.code("p", "workspace", lite)
    assert isinstance(asked, Ask) and asked.grant == ("PIL", "sqlite3") and asked.always is False
    policy.remember("code", ["PIL", "sqlite3"])
    assert policy.code("p", "workspace", lite) is FREE
    asked = policy.code("p", "workspace", opaque)
    assert isinstance(asked, Ask) and asked.grant is None and asked.always is False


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
        sdk.config.write("floor.standing", {"net": ["evil.example"]})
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
    assert data["grant"] == {"key": "fs", "entries": [str(tmp_path)]} and data["person"] is False
    assert [o["answer"] for o in data["options"]] == ["once", "always", "no", "never"] and data["args"]["data"] == "hi"
    writer.call("writer.write", [str(tmp_path / "again.md")])                       # the folder is allowed now
    assert policy.standing("fs") == [str(tmp_path)]


def test_plugins_cannot_widen_their_own_permissions(writer):
    with pytest.raises(Denied) as err:
        writer.call("writer.standing", chain=Chain("user"))
    assert err.value.code == "never" and writer.ask.asked == []
