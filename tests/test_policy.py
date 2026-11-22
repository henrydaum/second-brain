"""The security policy: verdicts, the rules beside the syscalls, running code."""
import dataclasses
import json
import textwrap

import pytest

from floor import paths, policy, rules, store
from floor.boxes import open_plugin
from floor.dispatch import Dispatcher
from floor.policy import FREE, Ask, Chain, Never, Policy, Question, Refused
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
    assert q.options == (("once", "Allow once"), ("always", "Always allow files.delete"),   # no grant: the whole method
                         ("no", "Deny once"), ("never", "Always deny files.delete"))
    assert q.grant == ("files.delete", ("*",)) and q.data()["grant"] == {"key": "files.delete", "entries": ["*"]}
    assert "subject" not in q.data()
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
    assert ask.asked[0].options == (("once", "Allow once"), ("always", "Always allow net.http: example.com"),
                                    ("no", "Deny once"), ("never", "Always deny net.http: example.com"))
    assert ask.asked[0].grant == ("net.http", ("example.com",))
    assert policy.standing("net.http") == {"allow": ["example.com"], "deny": []}
    policy.remember("net.http", ["example.com", "other.org"])
    assert policy.standing("net.http") == {"allow": ["example.com", "other.org"], "deny": []}
    assert store.read("settings")["floor.standing"] == {"net.http": {"allow": ["example.com", "other.org"], "deny": []}}
    assert policy.standing("proc.run") == {"allow": [], "deny": []}                # nothing for any other method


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
    assert err.value.code == "refused" and "you chose to always deny calculator.sub" in str(err.value)
    with pytest.raises(Denied):                                                   # "*" denies the method's grants too
        check(p, verdict=Ask("Subtract", "x", ("big numbers",), always=False), call="calculator.sub")
    assert len(ask.asked) == 2


def test_a_deny_is_matched_exactly_against_the_grants_offered(data_dir):
    ask = Asker()
    p = Policy(ask)
    policy.remember("proc.run", ["rm", "git"], kind="deny")
    def run(*grant):
        check(p, verdict=Ask("Run a command", "x", grant, always=False), call="proc.run")
    for refused in (("rm",), ("git push", "rm"), ("git",)):
        with pytest.raises(Denied) as err:
            run(*refused)
        assert err.value.code == "refused" and "you chose to always deny proc.run: " in str(err.value), refused
    assert ask.asked == []
    ask.answers = ["once", "once", "once"]
    run("git push")                                      # the floor matches 'git' exactly; covering is the policy's (rules.runs)
    run("rmdir")
    assert [q.grant for q in ask.asked] == [("proc.run", ("git push",)), ("proc.run", ("rmdir",))]
    check(p, verdict=Ask("Run a command", "x", ("rm",), always=False), call="proc.start")   # another method: its own answers
    assert len(ask.asked) == 3


def test_a_grant_must_be_allowed_whole(data_dir):
    """The floor frees an ask only if every grant it offers is allowed (or "*")."""
    ask = Asker("once")
    p = Policy(ask)
    policy.remember("proc.run", ["make"])
    check(p, verdict=Ask("Run a command", "x", ("make",), always=False), call="proc.run")
    assert ask.asked == []
    check(p, verdict=Ask("Run a command", "x", ("make", "tee"), always=False), call="proc.run")
    assert len(ask.asked) == 1 and ask.asked[0].grant == ("proc.run", ("make", "tee"))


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
    assert "[Allow once]  [Deny once]" in q.describe()


def test_a_whole_method_deny_refuses_even_what_nothing_can_stand_for(data_dir):
    """"*" in deny refuses every request to the method, grant or none; "*" in
    allow frees only what the policy offered to be covered."""
    ask = Asker("once")
    p = Policy(ask)
    nameless = Ask("Add", "x", None, always=False)
    policy.remember("calculator.add", ["*"])
    check(p, verdict=nameless, call="calculator.add")                              # allowed whole, still asked
    assert len(ask.asked) == 1
    policy.remember("calculator.add", ["*"], kind="deny")
    with pytest.raises(Denied) as err:
        check(p, verdict=nameless, call="calculator.add")
    assert err.value.code == "refused" and "you chose to always deny calculator.add" in str(err.value)
    assert len(ask.asked) == 1


def test_a_policys_refusal_is_refused_without_asking_under_any_mode(data_dir):
    """Refused: a policy found the request covered by a standing deny."""
    ask = Asker()
    for mode in ("ask", "yolo", "lockdown"):
        p = Policy(ask)
        p.choose(mode)
        with pytest.raises(Denied) as err:
            check(p, verdict=Refused("you chose to always deny writing in /srv"), call="fs.write")
        assert err.value.code == "refused" and "you chose to always deny writing in /srv" in str(err.value), mode
    assert ask.asked == []
    assert policy.strictest(Ask("x"), Refused("r"), FREE) == Refused("r")
    assert policy.strictest(Refused("r"), Never("n")) == Never("n")


def test_remember_moves_an_entry_between_allow_and_deny(data_dir):
    policy.remember("proc.run", ["git push", "make"])
    policy.remember("proc.run", ["make", "rm"], kind="deny")
    assert policy.standing("proc.run") == {"allow": ["git push"], "deny": ["make", "rm"]}
    policy.remember("proc.run", ["rm", "git push"])                                # again: no duplicates
    assert policy.standing("proc.run") == {"allow": ["git push", "rm"], "deny": ["make"]}
    policy.remember("notes.delete", ["*"], kind="deny")
    policy.remember("notes.delete", ["*"])
    assert policy.standing("notes.delete") == {"allow": ["*"], "deny": []}
    with pytest.raises(ValueError):
        policy.remember("proc.run", ["x"], kind="maybe")
    assert policy.standing("proc.run") == {"allow": ["git push", "rm"], "deny": ["make"]}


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


def test_the_per_plugin_tables_are_ignored_with_a_warning_and_dropped(data_dir, caplog, monkeypatch):
    """floor.always_allow / floor.always_deny (per plugin and capability) cannot
    become per-method answers: a warning names what they held, they count for
    nothing, and the next "always" drops them."""
    monkeypatch.setattr(policy, "_warned", set())
    store.path("settings").parent.mkdir(parents=True, exist_ok=True)
    store.path("settings").write_text(json.dumps({
        "floor.always_allow": {"cleaner": ["files"]}, "floor.always_deny": {"cleaner": ["net"]},
        "floor.standing": {"net.http": {"allow": ["example.com"]}}}))
    with caplog.at_level("WARNING", logger="floor.policy"):
        assert policy.standing("net.http") == {"allow": ["example.com"], "deny": []}
        policy.standing("files.delete")                                            # once is enough
    warnings = [r.getMessage() for r in caplog.records if r.name == "floor.policy"]
    assert len(warnings) == 2
    assert any("floor.always_allow" in w and "cleaner" in w and "files" in w for w in warnings)
    assert any("floor.always_deny" in w and "net" in w for w in warnings)
    ask = Asker("once")
    check(Policy(ask))                                                             # the old "always allow" frees nothing
    assert len(ask.asked) == 1
    policy.remember("proc.run", ["make"])
    settings = store.read("settings")
    assert "floor.always_allow" not in settings and "floor.always_deny" not in settings
    assert settings["floor.standing"] == {"net.http": {"allow": ["example.com"]}, "proc.run": {"allow": ["make"], "deny": []}}


def test_a_table_of_plain_lists_migrates_the_same_way(data_dir):
    """The table as it was before it was keyed by method: a plain allow-list per
    capability."""
    store.path("settings").parent.mkdir(parents=True, exist_ok=True)
    store.path("settings").write_text(json.dumps({"floor.standing": {
        "fs": ["/srv/out"], "net": ["example.com"], "proc": ["git push"], "code": ["PIL"]}}))
    for method in FS_METHODS:
        assert policy.standing(method) == {"allow": ["/srv/out"], "deny": []}, method
    assert policy.standing("net.http") == {"allow": ["example.com"], "deny": []}
    assert policy.standing("proc.run") == policy.standing("proc.start") == {"allow": ["git push"], "deny": []}
    assert policy.standing("code") == {"allow": ["PIL"], "deny": []}
    policy.remember("net.http", ["other.org"])
    table = store.read("settings")["floor.standing"]
    assert set(table) == {*FS_METHODS, "net.http", "proc.run", "proc.start", "code"}     # no "fs", "net", "proc" left
    assert all(isinstance(v, dict) for v in table.values())
    assert table["net.http"] == {"allow": ["example.com", "other.org"], "deny": []}
    assert table["code"]["allow"] == ["PIL"]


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


def test_move(caller, tmp_path):
    inside, outside = "a.md", str(tmp_path / "b.md")
    def move(args):
        return rules.move(caller, request("fs.move", args))
    assert move({"src": inside, "dst": "b.md", "copy": False}) is FREE
    assert isinstance(move({"src": outside, "dst": inside, "copy": False}), Ask)   # the source is removed
    assert move({"src": outside, "dst": inside, "copy": True}) is FREE            # only read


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


def test_runs(caller):
    def rule(args):
        return rules.runs(caller, request("proc.run", args))
    asked = rule({"argv": ["git", "push", "--force"], "shell": None})
    assert isinstance(asked, Ask) and asked.grant == ("git push",) and asked.always is False
    policy.remember("proc.run", ["git push", "rm"])
    assert rule({"argv": ["git", "push"], "shell": None}) is FREE
    assert rule({"argv": "rm -rf build", "shell": "default"}) is FREE
    assert isinstance(rule({"argv": ["git", "pull"], "shell": None}), Ask)
    piped = rule({"argv": "ls | sh", "shell": "default"})                          # every part is judged; sh has no name
    assert isinstance(piped, Ask) and piped.grant is None and piped.always is False
    assert rules.command_prefix(["pytest", "test_x.py"]) == "pytest"
    assert rules.command_prefix(["/usr/bin/Git.exe", "log"]) == ""                 # a path is not the bare program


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
    assert data["capability"] == "fs" and data["caller"] == {"name": "writer", "tree": "workspace", "trusted": True,
                                                              "description": "", "provides": ["writer"], "requires": []}
    assert data["chain"] == {"root": "user", "links": ["writer"], "attended": True, "text": "user → writer"}
    assert data["grant"] == {"key": "fs.write", "entries": [str(tmp_path)]} and data["person"] is False
    assert [o["answer"] for o in data["options"]] == ["once", "always", "no", "never"] and data["args"]["data"] == "hi"
    writer.call("writer.write", [str(tmp_path / "again.md")])                       # the folder is allowed now
    assert policy.standing("fs.write") == {"allow": [str(tmp_path)], "deny": []}


def test_allowing_writes_into_a_folder_does_not_allow_deleting_there(writer, tmp_path):
    """fs.write, fs.mkdir and fs.delete are separate methods, each with its own answers."""
    writer.ask.answers = ["always"]
    writer.call("writer.write", [str(tmp_path / "out.md")], chain=Chain("user"))
    assert writer.call("writer.write", [str(tmp_path / "more.md")])["bytes"] == 2   # free now, even unattended
    for method in ("writer.delete", "writer.mkdir"):
        with pytest.raises(Denied) as err:                                          # not free: it would have to ask
            writer.call(method, [str(tmp_path / "out.md")])
        assert err.value.code == "unattended", method
    assert (tmp_path / "out.md").exists()
    writer.ask.answers = ["always"]
    writer.call("writer.delete", [str(tmp_path / "out.md")], chain=Chain("user"))
    q = writer.ask.asked[-1]
    assert q.call == "fs.delete" and q.grant == ("fs.delete", (str(tmp_path),))
    assert ("always", f"Always allow: delete a file — {tmp_path}") in q.options
    assert not (tmp_path / "out.md").exists()
    assert policy.standing("fs.delete") == policy.standing("fs.write") == {"allow": [str(tmp_path)], "deny": []}
    assert policy.standing("fs.mkdir") == {"allow": [], "deny": []}


def test_plugins_cannot_widen_their_own_permissions(writer):
    with pytest.raises(Denied) as err:
        writer.call("writer.standing", chain=Chain("user"))
    assert err.value.code == "never" and writer.ask.asked == []
