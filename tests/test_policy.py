"""The security policy: verdicts, standing answers, the rules beside the syscalls, running code.

Tenets pinned: 4 (free, ask or never; "always" kept per method and grant; the strictest verdict
wins; nobody there means no), 10 (the built-in rules judge by arguments; the floor's own files and
settings are never) and 2 (code the floor cannot see into asks)."""
import json
import textwrap

import pytest

from floor import paths, policy, rules, store
from floor.boxes import open_plugin
from floor.dispatch import Dispatcher
from floor.policy import FREE, Ask, Chain, Never, Policy, Refused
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
    assert code(lambda: check(p, Chain("floor", ("cleaner",)))) == "unattended"   # the floor's own work never asks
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
    assert policy.standing("net.http") == {"allow": ["example.com"], "deny": []}
    assert store.read("settings")["floor.standing"] == {"net.http": {"allow": ["example.com"], "deny": []}}
    assert policy.standing("proc.run") == {"allow": [], "deny": []}                # nothing for any other method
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
    assert policy.standing("calculator.add") == {"allow": ["*"], "deny": []}
    check(p, chain=Chain("user", ("other",)), call="calculator.add")              # any caller, any arguments
    assert len(ask.asked) == 1
    ask.answers = ["never"]
    assert code(lambda: check(p, call="calculator.sub")) == "refused"
    assert policy.standing("calculator.sub") == {"allow": [], "deny": ["*"]}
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
    policy.remember("proc.run", ["*"])                    # not even the whole method stands for it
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
    assert policy.strictest(Ask("x"), Refused("r"), FREE) == Refused("r")
    assert policy.strictest(Refused("r"), Never("n")) == Never("n")


FS_METHODS = ("fs.write", "fs.write_bytes", "fs.mkdir", "fs.move", "fs.delete")


def test_the_four_old_lists_migrate_to_their_methods(data_dir):
    """A settings file from before the table: writable_folders, allowed_hosts,
    allowed_commands, allowed_imports."""
    store.path("settings").parent.mkdir(parents=True, exist_ok=True)
    store.path("settings").write_text(json.dumps({
        "floor.writable_folders": ["/srv/out"], "floor.allowed_hosts": ["example.com"],
        "floor.allowed_commands": ["git push", "make"], "floor.allowed_imports": ["PIL"],
        "floor.approval_mode": "ask", "notes.colour": "red"}))
    for method in FS_METHODS:
        assert policy.standing(method) == {"allow": ["/srv/out"], "deny": []}, method
    assert policy.standing("net.http") == {"allow": ["example.com"], "deny": []}
    assert policy.standing("proc.run") == policy.standing("proc.start") == {"allow": ["git push", "make"], "deny": []}
    assert policy.standing("code") == {"allow": ["PIL"], "deny": []}
    assert policy.standing("fs") == policy.standing("net") == {"allow": [], "deny": []}   # the old names are not keys
    policy.remember("proc.run", ["rm"], kind="deny")                               # the first write moves them into the table
    settings = store.read("settings")
    assert not [k for k in settings if k.removeprefix("floor.") in policy.OLD_LISTS]
    assert settings["floor.approval_mode"] == "ask" and settings["notes.colour"] == "red"    # the rest untouched
    table = settings["floor.standing"]
    assert {m: table[m]["allow"] for m in FS_METHODS} == {m: ["/srv/out"] for m in FS_METHODS}
    assert table["net.http"]["allow"] == ["example.com"] and table["code"]["allow"] == ["PIL"]
    assert table["proc.run"] == {"allow": ["git push", "make"], "deny": ["rm"]}
    assert table["proc.start"]["allow"] == ["git push", "make"]
    assert policy.standing("fs.delete") == {"allow": ["/srv/out"], "deny": []}


# --- the rules beside the syscalls ----------------------------------------------------------

@pytest.fixture
def caller(data_dir):
    paths.ensure_layout()
    return Caller("notes", "workspace:notes", "workspace", Chain("user", ("notes",)), None)


def request(key, args):
    """What a built-in's policy receives: the arguments, who asks, and the person's
    standing answers for its method — as floor/dispatch.py builds it."""
    return {"args": args, "caller": {"name": "notes", "chain": "user → notes"}, "standing": policy.standing(key)}


def test_writes(caller, tmp_path):
    def rule(args):
        return rules.writes(caller, request("fs.write", args))
    assert rule({"path": "notes/today.md"}) is FREE                               # relative: in the workspace
    assert rule({"path": str(paths.TEMP / "x")}) is FREE
    outside = rule({"path": str(tmp_path / "elsewhere" / "x.md")})
    assert isinstance(outside, Ask) and outside.grant == (str(tmp_path / "elsewhere"),) and outside.always is False
    policy.remember("fs.write", [str(tmp_path / "elsewhere")])
    assert rule({"path": str(tmp_path / "elsewhere" / "deep" / "x.md")}) is FREE      # a folder covers its subfolders
    policy.remember("fs.write", [str(tmp_path / "elsewhere" / "deep")], kind="deny")   # a denied folder covers
    for path in ("deep/x.md", "deep/deeper/y.md"):                                           # what is under it
        refused = rule({"path": str(tmp_path / "elsewhere" / path)})
        assert isinstance(refused, Refused) and str(tmp_path / "elsewhere" / "deep") in refused.reason, path
    assert rule({"path": str(tmp_path / "elsewhere" / "x.md")}) is FREE                # the folder above: still allowed
    for own in (paths.DATA_DIR / "settings.json", paths.LOGS / "x.log", paths.ROOT_DIR / "floor" / "policy.py"):
        assert isinstance(rule({"path": str(own)}), Never), own
    (paths.WORKSPACE.path / "link").symlink_to(paths.DATA_DIR / "settings.json")
    assert isinstance(rule({"path": "link"}), Never)                              # judged where it really points


def test_reaches(caller, tmp_path):
    def rule(args):
        return rules.reaches(caller, request("net.http", args))
    asked = rule({"url": "https://api.example.com/x", "to_file": None})
    assert isinstance(asked, Ask) and asked.grant == ("api.example.com",) and asked.always is False
    policy.remember("net.http", ["example.com"])
    assert rule({"url": "https://api.example.com/x", "to_file": None}) is FREE      # subdomains covered
    assert isinstance(rule({"url": "https://notexample.com/", "to_file": None}), Ask)
    assert isinstance(rule({"url": "https://example.com/", "to_file": str(paths.DATA_DIR / "plugins.json")}), Never)
    download = {"url": "https://example.com/", "to_file": str(tmp_path / "dl" / "x.bin")}
    assert isinstance(rule(download), Ask)                                        # a download is a write too
    policy.remember("fs.delete", [str(tmp_path / "dl")])
    assert isinstance(rule(download), Ask)                                        # ... judged by fs.write's answers,
    policy.remember("fs.write", [str(tmp_path / "dl")])
    assert rule(download) is FREE                                                 # not another fs method's
    policy.remember("net.http", ["example.com"], kind="deny")                     # a denied site covers its subdomains
    for url in ("https://example.com/", "https://api.example.com/x", "https://a.b.EXAMPLE.com/"):
        refused = rule({"url": url, "to_file": None})
        assert isinstance(refused, Refused) and "example.com" in refused.reason, url
    assert isinstance(rule({"url": "https://notexample.com/", "to_file": None}), Ask)
    policy.remember("net.http", ["example.com"])
    policy.remember("fs.write", [str(tmp_path / "dl")], kind="deny")
    assert isinstance(rule(download), Refused)                                    # a download into a denied folder
    mine = {"url": "https://example.com/", "to_file": None, "headers": {"K": "<secret:notes.secret_key>"}}
    assert rule(mine) is FREE                                                     # its own secret
    theirs = {"url": "https://unlisted.org/", "to_file": None, "headers": {"K": "<secret:mail.secret_key>"}}
    assert isinstance(rule(theirs), Never)                                        # refused before any question is asked


def test_settings_and_secrets(caller):
    def rule(args):
        return rules.writes_setting(caller, request("config.write", args))
    assert rule({"key": "max_results"}) is FREE                                     # its own
    assert isinstance(rule({"key": "mail.smtp_host"}), Ask)
    assert isinstance(rule({"key": "floor.max_download_mb"}), Ask)
    for name in ("standing", "always_allow", "always_deny", "approval_mode", *policy.OLD_LISTS):
        assert isinstance(rule({"key": f"floor.{name}"}), Never)
    def reveal(args):
        return rules.reveals_secret(caller, request("secrets.reveal", args))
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
    def delete(self, sdk, path: str) -> dict:
        return sdk.fs.delete(path)

    @capability("writer")
    def mkdir(self, sdk, path: str) -> dict:
        return sdk.fs.mkdir(path)

    @capability("writer")
    def standing(self, sdk) -> None:
        sdk.config.write("floor.standing", {"net.http": {"allow": ["evil.example"]}})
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
    assert policy.standing("fs.write") == {"allow": [str(tmp_path)], "deny": []}
    with pytest.raises(Denied) as err:                                              # answers are per method:
        writer.call("writer.delete", [str(tmp_path / "again.md")])                  # writing there is not deleting
    assert err.value.code == "unattended" and (tmp_path / "again.md").exists()


def test_plugins_cannot_widen_their_own_permissions(writer):
    with pytest.raises(Denied) as err:
        writer.call("writer.standing", chain=Chain("user"))
    assert err.value.code == "never" and writer.ask.asked == []
