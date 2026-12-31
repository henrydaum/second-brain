"""The shell command rule behind sdk.proc (kernel/commands.py, kernel/syscalls/proc.py).

Tenets pinned: 4 (the policy decides by arguments: free, ask or never; standing answers per
grant) and 10 (commands: what is safe runs, the rest asks). A tripwire per principle, not a
catalogue of parser cases: a wrong "ask" gets noticed, a wrong "free" does not.
"""
import os

import pytest

from kernel import commands, paths, security
from kernel.commands import command_prefix, read_only, segments
from kernel.security import FREE, Ask, Chain, Never, Refused
from kernel.security import Caller
from kernel.syscalls.proc import Proc


@pytest.fixture(autouse=True)
def posix_default(monkeypatch):
    """"default" is /bin/sh here, wherever the tests run: the sh rules are pure, so they are pinned
    on Windows too. test_other_shells_are_not_split sets it back to cmd.exe for itself."""
    monkeypatch.setattr(commands, "WINDOWS", False)


@pytest.fixture
def caller(data_dir):
    paths.ensure_layout()
    return Caller("notes", "workspace:notes", "workspace", Chain("user", ("notes",)), None)


@pytest.fixture
def run(caller):
    """The verdict of the rule for proc.run on one call, given the request a
    built-in's policy receives (the arguments, who asks, proc.run's standing answers)."""
    def verdict(argv, shell=None, cwd=None, env=None):
        request = {"args": {"argv": argv, "shell": shell, "cwd": cwd, "env": env}, "caller": {"name": "notes", "chain": "user → notes"},
                   "standing": security.standing("proc.run")}
        return Proc().run_policy(caller, request)
    return verdict


def sh(line):
    return segments(line, "default")


def offered(verdict):
    """What "Always allow ..." would add, or None when it is not offered."""
    assert isinstance(verdict, Ask), verdict
    assert verdict.always is False                   # a command is never allowed whole
    return verdict.grant


# --- what will run -----------------------------------------------------------------------

def test_a_line_is_split_at_its_operators_but_not_inside_quotes():
    assert segments(["git", "commit", "-m", "a && b"], None) == [["git", "commit", "-m", "a && b"]]
    assert sh("a 1 && b 2 || c; d | e") == [["a", "1"], ["b", "2"], ["c"], ["d"], ["e"]]
    assert sh('git commit -m "fix && ship"') == [["git", "commit", "-m", "fix && ship"]]


@pytest.mark.parametrize("line", [
    'echo "x" > ~/Desktop/test.txt',     # redirection: the effect is in no command's name
    "git push $(whoami)",                # the line that runs is not the line read
    "(cd /tmp && rm -rf x)",             # subshell
    "SECRET=x git push",                 # the first word is not the program
    "git log\nrm -rf x",                 # the lexer and sh disagree
    'git commit -m "unbalanced',         # the lexer can't read it
])
def test_a_line_whose_effect_is_in_no_command_name_is_not_split(line):
    assert sh(line) is None


def test_the_name_is_the_program_and_its_subcommand_and_interpreters_have_none():
    assert command_prefix(["git", "push", "--force"]) == "git push"
    assert command_prefix(["rm", "-rf", "/"]) == "rm"
    assert command_prefix(["rm", "notes", "-rf", "x"]) == "rm"           # its first word is a file, not a verb
    for argv in (["python", "train.py"], ["sh", "-c", "x"], ["sudo", "rm"], ["x/git", "status"],
                 ["git", "push", "|", "tee"], ["cat", "*.json"]):
        assert command_prefix(argv) == "", argv


def test_a_program_given_by_its_full_path_is_named_by_that_path(tmp_path):
    browser = str(tmp_path / "Apps" / "Chrome.exe")              # KI-166: one file can be always allowed
    assert command_prefix([browser, "--headless=new"]) == os.path.normpath(browser).lower() != "chrome"
    for program in (tmp_path / "bin" / "python3.exe", paths.DATA_DIR / "tool", paths.WORKSPACE.path / "tool",
                    tmp_path / ".." / "tool"):                      # an interpreter anywhere; a file that can change
        assert command_prefix([str(program), "run"]) == "", program


def test_only_commands_that_merely_read_are_read_only():
    for argv in (["git", "status"], ["git", "log", "--oneline"], ["wc", "-l", "a.py"], ["ls", "-la"], ["python", "--version"],
                 ["git", "status", "-sb"], ["head", "-20", "a.py"], ["grep", "-rn", "word", "src"], ["date", "+%F"]):
        assert read_only(argv), argv
    for argv in (["git", "push"], ["git", "branch", "new"], ["git", "status", "--made-up"], ["sort", "-o", "x", "y"],
                 ["find", ".", "-exec", "rm", "{}", ";"], ["python", "x.py"], ["git", "status", "|", "rm"], [],
                 ["uniq", "a.txt", "written.txt"], ["sort", "-no", "x", "y"], ["tail", "-20f", "x"], ["date", "01020304"],
                 ["python", "-"], ["python", "-3"]):
        assert not read_only(argv), argv


# --- the rule for sdk.proc ---------------------------------------------------------------

def test_safe_commands_run_free_without_any_list(run):
    assert run(["git", "status"]) is FREE
    assert run("git status && git diff --stat | wc -l", "default") is FREE
    assert security.standing("proc.run") == {"allow": [], "deny": []}


@pytest.mark.parametrize("line", ["cat prog.py | python3", "cat prog.py | python", "cat prog.js | node", "python3"])
def test_code_piped_into_an_interpreter_asks(run, line):
    (paths.WORKSPACE.path / "prog.py").write_text("print(1)")
    (paths.WORKSPACE.path / "prog.js").write_text("1")
    assert run(line, "default", cwd=str(paths.WORKSPACE.path)) is not FREE   # a bare interpreter runs what it is fed
    assert run("python3 --version", "default") is FREE


def test_anything_else_asks_and_offers_its_name(run):
    assert offered(run(["git", "push", "--force"])) == ("git push",)
    assert offered(run("rm -rf build", "default")) == ("rm",)
    assert offered(run("make | tee -a log", "default")) == ("make", "tee")   # every missing name, together


def test_a_standing_prefix_covers_any_arguments_and_every_command_must_be_covered(run):
    security.remember("proc.run", ["git push"])
    assert run(["git", "push", "origin", "main", "--force"]) is FREE
    assert offered(run(["git", "pull"])) == ("git pull",)                # another verb is another permission
    assert offered(run("git push && rm -rf x", "default")) == ("rm",)
    security.remember("proc.run", ["make"])
    assert run("git push && make all", "default") is FREE


def test_setting_variables_makes_a_command_that_only_reads_ask_unless_always_allowed(run):
    asked = run(["git", "diff"], env={"GIT_EXTERNAL_DIFF": "x"})       # a variable can make git run something else
    assert offered(asked) == ("git diff",) and "GIT_EXTERNAL_DIFF" in asked.detail
    security.remember("proc.run", ["git diff"])
    assert run(["git", "diff"], env={"GIT_EXTERNAL_DIFF": "x"}) is FREE


def test_a_denied_name_refuses_every_line_it_covers(run):
    security.remember("proc.run", ["git", "rm"], kind="deny")
    for argv, shell in ((["git", "push"], None), (["git", "status"], None), ("ls | rm x", "default")):
        assert isinstance(run(argv, shell), Refused), argv
    assert offered(run(["gitk"])) == ("gitk",)
    assert offered(run(["sudo", "rm", "x"])) is None                     # no telling what runs: asked, never free


@pytest.mark.parametrize("line", ["git push > out.txt", "git push $(whoami)", "X=1 git push", "(git push)"])
def test_a_line_that_cannot_be_split_asks_with_no_always_even_when_listed(run, line):
    security.remember("proc.run", ["git push"])
    assert offered(run(line, "default")) is None


def test_interpreters_can_never_be_always_allowed(run):
    security.remember("proc.run", ["python", "sh", "env", "sudo", "xargs", "python train"])
    for argv in (["python", "train.py"], ["python", "train"], ["sh", "-c", "rm -rf x"], ["env", "rm", "x"],
                 ["sudo", "rm", "x"], ["xargs", "rm"]):
        assert offered(run(argv)) is None, argv
    assert offered(run("make && python build.py", "default")) is None   # always is all or nothing


@pytest.mark.skipif(os.name == "nt", reason="symlinks need rights on Windows; sh splitting")
def test_a_command_naming_second_brains_own_files_always_asks(run, tmp_path):
    """What fs refuses must not have a cheaper door through a command."""
    settings = paths.DATA_DIR / "settings.json"
    security.remember("proc.run", ["cat", "rm"])                           # creates the settings file
    (tmp_path / "alias.txt").symlink_to(settings)
    (tmp_path / "notes.txt").write_text("hello")
    here = str(tmp_path)
    assert run(["cat", "notes.txt"], cwd=here) is FREE
    for argv, cwd in ((["cat", str(settings)], None), (["cat", "alias.txt"], here),
                      (["rm", str(paths.ROOT_DIR / "kernel" / "security.py")], None)):
        assert offered(run(argv, cwd=cwd)) is None, argv
    security.remember("proc.run", ["head", "grep", "cp"])                  # nor through a word the shell expands
    for line, cwd in (("head -n 5 ../s*", None), ("head s*", str(paths.DATA_DIR)), ("grep KEY ../*", None),
                      ("cp ../{settings,x}.json .", None), ("head p*/../../settings.json", None)):
        assert offered(run(line, "default", cwd=cwd)) is None, line
    assert run("head n*", "default", cwd=here) is FREE                   # a glob that matches none of ours
    assert run(["rm", "settings.json"], cwd=here) is FREE                # a file of that name elsewhere is not ours
    (paths.DATA_DIR / "notes.txt").write_text("hello")                   # nor is the rest of the data folder:
    assert run(["cat", "notes.txt"], cwd=str(paths.DATA_DIR)) is FREE    # a file a plugin keeps there is like any other
    assert offered(run(["cat", "installed.json"], cwd=str(paths.DATA_DIR))) is None


def test_a_command_reaching_a_folder_that_holds_the_records_always_asks(run):
    """Reading or deleting the whole folder reaches settings.json without naming it."""
    security.remember("proc.run", ["grep", "rm", "diff"])
    above = str(paths.DATA_DIR.parent)
    for argv, cwd in ((["diff", "-r", "-N", "../..", "."], None), (["grep", "-r", "KEY", above], None),
                      (["grep", "-r", "KEY"], above), (["rm", "-rf", above], None)):
        assert offered(run(argv, cwd=cwd)) is None, argv
    assert run(["ls", above]) is FREE                                    # names are no secret
    assert run(["wc", "-l", str(paths.ROOT_DIR / "main.py")]) is FREE    # the code may be read, as fs.read does
    assert offered(run(["tee", str(paths.ROOT_DIR / "main.py")])) is None


def test_the_rule_asks_and_never_refuses_on_its_own(run):
    for argv, shell in ((["definitely-not-known"], None), ("rm -rf /", "default"), (None, None), (["x"], "no-such-shell")):
        assert isinstance(run(argv, shell), Ask), argv
    assert not isinstance(run(["rm", str(paths.DATA_DIR / "settings.json")]), Never)


def test_other_shells_are_read_only_when_plain(run, monkeypatch):
    assert offered(run("git push; ls", "powershell")) is None
    assert offered(run("git push && ls", "powershell")) is None
    monkeypatch.setattr(commands, "WINDOWS", True)                       # there, "default" is cmd.exe
    security.remember("proc.run", ["git push", "rm"])
    assert run("git push && rm -rf x", "default") is FREE                 # cmd splits here as sh does
    assert offered(run("git push&make all | git status", "default")) == ("make all",)
    for line in ("git push && rm %X%", "git push && rm ^& x", 'git push && rm "x & y"', "git status > x", "git status &&", "a |& b"):
        assert offered(run(line, "default")) is None, line
    assert run("git push origin main", "default") is FREE


def test_a_search_of_the_folder_it_runs_in_is_seen_however_grep_is_spelt(run):
    for grep in ("grep", "grep.exe", "GREP"):
        assert isinstance(run(f"{grep} -r word", "default", cwd=str(paths.DATA_DIR)), Ask), grep
        assert run(f"{grep} -r word", "default") is FREE, grep


def test_a_cd_is_followed(run):
    inner = paths.WORKSPACE.path / "repo" / "sub"
    inner.mkdir(parents=True)
    (inner / "a.txt").write_text("x")
    security.remember("proc.run", ["head", "rm", "cd"])
    for line in ("cd repo && git log", "cd repo && cd sub && cat a.txt", "cd repo/sub; git status | head -5"):
        assert run(line, "default") is FREE, line
    up = os.path.relpath(paths.DATA_DIR, inner).replace(os.sep, "/")       # from there it reaches the records
    root = os.path.relpath(paths.ROOT_DIR, inner).replace(os.sep, "/") if paths.ROOT_DIR.drive == inner.drive else ""
    for line in (f"cd repo/sub && head {up}/settings.json", f"cd {up} && head settings.json", "cd - && head a", "cd re* && git log",
                 "pushd .. && head settings.json", *([f"cd repo/sub && cd {root} && rm kernel/kinds.py"] if root else [])):
        verdict = run(line, "default")
        assert isinstance(verdict, Ask) and offered(verdict) is None, line
