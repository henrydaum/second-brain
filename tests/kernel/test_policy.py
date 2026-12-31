"""The security policy: verdicts, standing answers, the rules beside the syscalls, running code.

Tenets pinned: 4 (free, ask or never; "always" kept per method and grant; the strictest verdict
wins; nobody there means no), 10 (the built-in rules judge by arguments; the kernel's own files and
settings are never) and 2 (code the kernel cannot see into asks)."""
import json
import textwrap

import pytest

from kernel import paths, security, store
from kernel.boxes import open_plugin
from kernel.dispatch import Dispatcher
from kernel.security import FREE, Ask, Chain, Never, Policy, Refused
from kernel.security import Caller
from kernel.syscalls.config import Config
from kernel.syscalls.fs import Fs
from kernel.syscalls.net import Net
from kernel.validator import validate
from kernel import Denied, manifest
from conftest import SYMLINKS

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

def test_free_and_never_never_ask_and_once_or_no_covers_one_call():
    ask = Asker("no", "once", "once")
    p = Policy(ask)
    check(p, verdict=FREE)
    assert code(lambda: check(p, verdict=Never("no"))) == "never"
    assert ask.asked == []
    assert code(lambda: check(p)) == "refused"
    check(p)
    check(p)                                                      # nothing remembered: asked each time
    assert len(ask.asked) == 3
    q = ask.asked[0]
    assert (q.who, q.call, str(q.chain)) == ("workspace:cleaner", "files.delete", "user → cleaner")
    assert [answer for answer, _ in q.options] == ["once", "always", "no", "never"]


def test_nobody_there_means_refuse_never_wait():
    ask = Asker()
    p = Policy(ask)
    assert code(lambda: check(p, Chain("kernel", ("cleaner",)))) == "unattended"   # the kernel's own work never asks
    assert code(lambda: check(Policy(), USER)) == "unattended"     # no approver at all
    assert ask.asked == []
    ask.answers = ["once"]
    check(p, Chain("plugin", ("cleaner",)))                        # a plugin's own thread or timer may ask
    assert str(ask.asked[0].chain) == "plugin → cleaner"


def test_always_adds_the_grant_to_the_methods_standing_list_and_it_must_cover_whole(data_dir):
    ask = Asker("always", "once")
    p = Policy(ask)
    check(p, verdict=Ask("Reach a site", "x", ("example.com",), always=False), call="net.http")
    assert ask.asked[0].grant == ("net.http", ("example.com",))
    assert security.standing("net.http") == {"allow": ["example.com"], "deny": []}
    assert store.read("settings")["kernel.standing"] == {"net.http": {"allow": ["example.com"], "deny": []}}
    assert security.standing("proc.run") == {"allow": [], "deny": []}                # nothing for any other method
    check(p, verdict=Ask("Reach a site", "x", ("example.com",), always=False), call="net.http")
    assert len(ask.asked) == 1                                                     # asked once only
    check(p, verdict=Ask("Reach a site", "x", ("example.com", "other.org"), always=False), call="net.http")
    assert len(ask.asked) == 2                                                     # part of a grant frees nothing


def test_the_whole_method_stands_for_every_grantless_ask(data_dir):
    """An ask with no grant that may stand (Ask.always): "always" stores "*", and
    from then on the method is free; "never" stores "*" and refuses it unasked."""
    ask = Asker("always")
    p = Policy(ask)
    check(p, call="calculator.add")
    assert security.standing("calculator.add") == {"allow": ["*"], "deny": []}
    check(p, chain=Chain("user", ("other",)), call="calculator.add")              # any caller, any arguments
    assert len(ask.asked) == 1
    ask.answers = ["never"]
    assert code(lambda: check(p, call="calculator.sub")) == "refused"
    assert security.standing("calculator.sub") == {"allow": [], "deny": ["*"]}
    with pytest.raises(Denied) as err:
        check(p, call="calculator.sub")
    assert err.value.code == "refused" and "always deny" in str(err.value)
    with pytest.raises(Denied):                                                   # "*" denies the method's grants too
        check(p, verdict=Ask("Subtract", "x", ("big numbers",), always=False), call="calculator.sub")
    assert len(ask.asked) == 2


def test_an_ask_nothing_can_stand_for_offers_only_once_and_no(data_dir):
    """A command line with no name, dialog.approve, code the validator can't follow:
    no grant and Ask.always False — no "always", no "never"."""
    ask = Asker("no")
    p = Policy(ask)
    security.remember("proc.run", ["*"])                    # not even the whole method stands for it
    assert code(lambda: check(p, verdict=Ask("Run a command", "ls | sh", None, always=False), call="proc.run")) == "refused"
    (q,) = ask.asked
    assert q.options == (("once", "Allow once"), ("no", "Deny once"))
    assert q.grant is None and q.data()["grant"] is None


def test_a_policys_refusal_is_refused_without_asking_under_any_mode(data_dir):
    """Refused: a policy found the request covered by a standing deny."""
    ask = Asker()
    for mode in ("ask", "yolo", "lockdown"):
        p = Policy(ask)
        p.choose(mode)
        with pytest.raises(Denied) as err:
            check(p, verdict=Refused("you chose to always deny writing in /srv"), call="fs.write")
        assert err.value.code == "refused" and "/srv" in str(err.value), mode
    assert ask.asked == []
    assert security.strictest(Ask("x"), Refused("r")) == Refused("r")
    assert security.strictest(Refused("r"), Never("n")) == Never("n")


@pytest.fixture
def caller(data_dir):
    paths.ensure_layout()
    return Caller("notes", "workspace:notes", "workspace", Chain("user", ("notes",)), None)


def request(key, args):
    """What a built-in's policy receives: the arguments, who asks, and the person's
    standing answers for its method — as kernel/dispatch.py builds it."""
    return {"args": args, "caller": {"name": "notes", "chain": "user → notes"}, "standing": security.standing(key)}


def test_writes(caller, tmp_path):
    def rule(args):
        return Fs().write_policy(caller, request("fs.write", args))
    assert rule({"path": "notes/today.md"}) is FREE                               # relative: in the workspace
    assert rule({"path": str(paths.TEMP / "x")}) is FREE
    outside = rule({"path": str(tmp_path / "elsewhere" / "x.md")})
    assert isinstance(outside, Ask) and outside.grant == (str(tmp_path / "elsewhere"),) and outside.always is False
    security.remember("fs.write", [str(tmp_path / "elsewhere")])
    assert rule({"path": str(tmp_path / "elsewhere" / "deep" / "x.md")}) is FREE      # a folder covers its subfolders
    security.remember("fs.write", [str(tmp_path / "elsewhere" / "deep")], kind="deny")   # a denied folder covers
    for path in ("deep/x.md", "deep/deeper/y.md"):                                           # what is under it
        refused = rule({"path": str(tmp_path / "elsewhere" / path)})
        assert isinstance(refused, Refused) and str(tmp_path / "elsewhere" / "deep") in refused.reason, path
    assert rule({"path": str(tmp_path / "elsewhere" / "x.md")}) is FREE                # the folder above: still allowed
    # The data folder: only the kernel's own part is out of reach; the rest is a folder like any other.
    kept = rule({"path": str(paths.DATA_DIR / "vcs" / "HEAD")})
    assert isinstance(kept, Ask) and kept.grant == (str(paths.DATA_DIR / "vcs"),)
    security.remember("fs.write", [str(paths.DATA_DIR)])                               # even "always allow" the whole of it
    assert rule({"path": str(paths.DATA_DIR / "database.db")}) is FREE
    for own in (paths.DATA_DIR, paths.DATA_DIR / "settings.json", paths.DATA_DIR / "installed.json",
                paths.DATA_DIR / ".settings.x.tmp", paths.DATA_DIR / "Settings.JSON", paths.LOGS / "x.log", paths.INSTALLED.path / "p" / "plugin.py",
                paths.DATA_DIR / "uninstall" / "p.py", paths.ROOT_DIR / "kernel" / "security.py"):
        assert isinstance(rule({"path": str(own)}), Never), own
    if SYMLINKS:
        (paths.WORKSPACE.path / "link").symlink_to(paths.DATA_DIR / "settings.json")
        assert isinstance(rule({"path": "link"}), Never)                          # judged where it really points
    security.remember("fs.write", [str(paths.DATA_DIR)], kind="deny")              # an "always deny" above the workspace
    assert rule({"path": "notes/today.md"}) is FREE                               # leaves the workspace free


def test_deleting_the_whole_workspace_is_the_persons_decision(caller):
    def rule(path):
        return Fs().delete_policy(caller, request("fs.delete", {"path": path}))
    for path in (".", "sub/..", str(paths.WORKSPACE.path)):
        asked = rule(path)
        assert isinstance(asked, Ask) and asked.person, path                     # no mode, no "always"
    assert rule("notes") is FREE


def test_reaches(caller, tmp_path):
    def rule(args):
        return Net().reach_policy(caller, request("net.http", args))
    asked = rule({"url": "https://api.example.com/x", "to_file": None})
    assert isinstance(asked, Ask) and asked.grant == ("api.example.com",) and asked.always is False
    both = rule({"url": "https://example.com/", "to_file": str(tmp_path / "dl" / "x.bin")})      # one yes, so it names both
    assert "example.com" in both.detail and "x.bin" in both.detail and both.grant == ("example.com", str(tmp_path / "dl"))
    security.remember("net.http", ["example.com"])
    assert rule({"url": "https://api.example.com/x", "to_file": None}) is FREE      # subdomains covered
    assert isinstance(rule({"url": "https://notexample.com/", "to_file": None}), Ask)
    assert isinstance(rule({"url": "https://example.com/", "to_file": str(paths.DATA_DIR / "plugins.json")}), Never)
    download = {"url": "https://example.com/", "to_file": str(tmp_path / "dl" / "x.bin")}
    assert isinstance(rule(download), Ask)                                        # a download is a write too
    security.remember("fs.delete", [str(tmp_path / "dl")])
    assert isinstance(rule(download), Ask)                                        # ... judged by fs.write's answers,
    security.remember("fs.write", [str(tmp_path / "dl")])
    assert rule(download) is FREE                                                 # not another fs method's
    security.remember("net.http", ["example.com"], kind="deny")                     # a denied site covers its subdomains
    for url in ("https://example.com/", "https://api.example.com/x", "https://a.b.EXAMPLE.com/"):
        refused = rule({"url": url, "to_file": None})
        assert isinstance(refused, Refused) and "example.com" in refused.reason, url
    assert isinstance(rule({"url": "https://notexample.com/", "to_file": None}), Ask)
    local = rule({"url": "ws://127.0.0.1:9222/devtools", "to_file": None})   # this computer: one service per port
    assert local.grant == ("127.0.0.1:9222",)
    security.remember("net.http", ["127.0.0.1:9222"])
    assert rule({"url": "http://127.0.0.1:9222/", "to_file": None}) is FREE
    assert isinstance(rule({"url": "http://127.0.0.1:8765/api", "to_file": None}), Ask)
    security.remember("net.http", ["localhost"])                                # a bare host covers its ports
    assert rule({"url": "http://localhost:8765/", "to_file": None}) is FREE
    security.remember("net.http", ["example.com"])
    security.remember("fs.write", [str(tmp_path / "dl")], kind="deny")
    assert isinstance(rule(download), Refused)                                    # a download into a denied folder


def test_settings_and_secrets(caller):
    def rule(args):
        return Config().write_policy(caller, request("config.write", {"value": None, **args}))
    assert rule({"key": "max_results"}) is FREE                                     # its own
    asked = rule({"key": "mail.smtp_host", "value": "x"})
    assert isinstance(asked, Ask) and asked.grant == ("mail.smtp_host",)            # an "always" covers that setting alone
    assert isinstance(rule({"key": "kernel.max_download_mb"}), Ask)
    for name in ("standing", "approval_mode"):
        assert isinstance(rule({"key": f"kernel.{name}"}), Never)


# --- running code ------------------------------------------------------------------------

def test_code(data_dir):
    trusted = validate({"p.py": b"import json\n"})
    lite = validate({"p.py": b"import sqlite3\nimport PIL\n"})
    opaque = validate({"p.py": b"x = getattr(a, b)\n"})
    assert security.code("p", "workspace", trusted) is FREE
    assert security.code("p", "bundled", lite) is FREE                               # shipping it is the consent
    asked = security.code("p", "workspace", lite)
    assert isinstance(asked, Ask) and asked.grant == ("PIL", "sqlite3") and asked.always is False
    security.remember("code", ["PIL", "sqlite3"])
    assert security.code("p", "workspace", lite) is FREE
    asked = security.code("p", "workspace", opaque)
    assert isinstance(asked, Ask) and asked.grant is None and asked.always is False


# --- through dispatch -----------------------------------------------------------------------

WRITER = '''
from kernel import Plugin, capability

class Writer(Plugin):
    name = "writer"

    @capability("writer")
    def write(self, sdk, path: str) -> dict:
        return sdk.fs.write(path, "hi")

    @capability("writer")
    def delete(self, sdk, path: str) -> dict:
        return sdk.fs.delete(path)

    @capability("writer")
    def mkdir(self, sdk, path: str) -> dict:
        return sdk.fs.mkdir(path)

    @capability("writer")
    def standing(self, sdk) -> None:
        sdk.config.write("kernel.standing", {"net.http": {"allow": ["evil.example"]}})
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
    assert data["caller"]["name"] == "writer" and data["chain"]["links"] == ["writer"]
    assert data["grant"] == {"key": "fs.write", "entries": [str(tmp_path)]}
    writer.call("writer.write", [str(tmp_path / "again.md")])                       # the folder is allowed now
    assert security.standing("fs.write") == {"allow": [str(tmp_path)], "deny": []}
    with pytest.raises(Denied) as err:                                              # answers are per method:
        writer.call("writer.delete", [str(tmp_path / "again.md")])                  # writing there is not deleting
    assert err.value.code == "unattended" and (tmp_path / "again.md").exists()


def test_plugins_cannot_widen_their_own_permissions(writer):
    with pytest.raises(Denied) as err:
        writer.call("writer.standing", chain=Chain("user"))
    assert err.value.code == "never" and writer.ask.asked == []


def test_an_always_answers_for_the_person_only_where_the_question_offers_it(data_dir):
    asked = []
    policy = security.Policy(lambda q: asked.append(q) or "always" if any(a == "always" for a, _ in q.options) else asked.append(q) or "once")
    restart, shutdown = Ask("Restart", grant=(security.WHOLE,), person=True), Ask("Shut down", person=True)
    for _ in range(2):
        policy.check(Chain("user", ("x",)), "bundled:x", "app.restart", restart)
        policy.check(Chain("user", ("x",)), "bundled:x", "app.shutdown", shutdown)
    assert [q.title for q in asked] == ["Restart", "Shut down", "Shut down"]
