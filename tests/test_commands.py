"""Commands: splitting a line into its commands, naming them, the read-only ones,
and the rule for sdk.proc built from the three (floor/commands.py, rules.runs —
the policy behind proc.run and proc.start).

Adapted from the old Second Brain's tests/test_shell_recognizer.py. The refusals
matter more than the allowances: a wrong "ask" gets noticed, a wrong "free" does not.
"""
import pytest

from floor import commands, paths, policy, rules
from floor.commands import command_prefix, read_only, segments
from floor.policy import FREE, Ask, Chain, Never, Refused
from floor.syscalls import Caller


@pytest.fixture
def caller(data_dir):
    paths.ensure_layout()
    return Caller("notes", "workspace:notes", "workspace", Chain("user", ("notes",)), None)


@pytest.fixture
def run(caller):
    """The verdict of the rule for proc.run on one call, given the request a
    built-in's policy receives (the arguments, who asks, proc.run's standing answers)."""
    def verdict(argv, shell=None, cwd=None):
        request = {"args": {"argv": argv, "shell": shell, "cwd": cwd}, "caller": {"name": "notes", "chain": "user → notes"},
                   "standing": policy.standing("proc.run")}
        return rules.runs(caller, request)
    return verdict


def sh(line):
    return segments(line, "default")


def offered(verdict):
    """What "Always allow ..." would add, or None when it is not offered."""
    assert isinstance(verdict, Ask), verdict
    assert verdict.always is False                   # a command is never allowed whole
    return verdict.grant


# --- what will run -----------------------------------------------------------------------

def test_a_list_without_a_shell_is_one_command_exactly_as_given():
    assert segments(["git", "commit", "-m", "a && b"], None) == [["git", "commit", "-m", "a && b"]]
    for not_a_command in ([], ["git", 5], "git status", None, 7):        # proc refuses each of these itself
        assert segments(not_a_command, None) is None


def test_a_shell_line_is_split_at_every_operator():
    assert sh("a 1 && b 2 || c; d | e") == [["a", "1"], ["b", "2"], ["c"], ["d"], ["e"]]
    assert sh("ls | wc -l") == [["ls"], ["wc", "-l"]]
    assert sh("make&&make install") == [["make"], ["make", "install"]]
    assert sh("sleep 5 &") == [["sleep", "5"]]


def test_a_quoted_operator_is_not_a_separator():
    assert sh('git commit -m "fix && ship"') == [["git", "commit", "-m", "fix && ship"]]
    assert sh("echo 'a;b' c") == [["echo", "a;b", "c"]]


@pytest.mark.parametrize("line", [
    'echo "Test text file." > ~/Desktop/test.txt',      # redirection: the effect is in no command's name
    "cat < /etc/passwd", "ls >> log", "make 2>&1",
    "git push $(whoami)", "git push `whoami`", "echo ${HOME}", "echo $HOME",   # the line that runs is not the line read
    "(cd /tmp && rm -rf x)", "diff <(a) <(b)",          # subshells
    "SECRET=x git push", "ls && X=1 rm y",              # the first word is not the program
    'git commit -m "unbalanced',                        # the lexer can't read it
    "&& ls", "ls ; ; pwd", "a |& b", "a ;; b",           # operators with nothing between them, or not ours
    "", "   ",
])
def test_a_line_whose_effect_is_in_no_command_name_is_refused(line):
    assert sh(line) is None


@pytest.mark.parametrize("line", [
    "git log\nrm -rf x",                 # to sh a newline ends a command; the lexer reads it as a space
    "git log x#; rm -rf y",              # the lexer would drop '; rm -rf y' as a comment; sh runs it
    "ls # just looking",
    "echo \\; rm x", "ls a\\ b",         # escapes: the lexer and sh agree on quotes only without them
    'git branch "|" pwd',                # a quoted operator comes back from the lexer looking like a real one
    "echo ';' rm -rf x", 'echo "&""&" rm x',
])
def test_where_the_lexer_and_sh_disagree_the_line_is_refused(line):
    assert sh(line) is None


def test_a_hash_or_an_operator_inside_a_longer_quote_is_fine():
    assert sh('git commit -m "fix #12; really"') == [["git", "commit", "-m", "fix #12; really"]]


def test_a_list_for_sh_is_read_the_way_sh_will_read_it():
    """proc joins a list with shlex.join before handing it to sh."""
    assert segments(["git", "commit", "-m", "it's done"], "default") == [["git", "commit", "-m", "it's done"]]
    assert segments(["X=1", "rm", "y"], "default") is None               # sh would run rm
    assert segments(["echo", "$HOME"], "default") is None


def test_cmd_and_powershell_lines_are_read_only_when_there_is_nothing_to_interpret(monkeypatch):
    for shell in ("cmd", "powershell"):
        assert segments("git push origin main", shell) == [["git", "push", "origin", "main"]]
        for line in ("a && b", "a | b", 'git commit -m "x y"', "type C:\\x.txt", "echo %PATH%", "ls ~", "cat *.py"):
            assert segments(line, shell) is None, line
        assert segments(["git", "push"], shell) is None                  # proc refuses a list for these shells
    monkeypatch.setattr(commands, "WINDOWS", True)                       # there, "default" is cmd.exe
    assert segments("a && b", "default") is None
    assert segments("git push", "default") == [["git", "push"]]


# --- names -------------------------------------------------------------------------------

def test_the_name_is_the_program_and_its_subcommand():
    assert command_prefix(["git", "push", "--force"]) == "git push"
    assert command_prefix(["GIT.exe", "Push"]) == "git push"
    assert command_prefix(["pytest"]) == "pytest"
    assert command_prefix(["rm", "-rf", "/"]) == "rm"
    assert command_prefix(["git", "log", "*.py"]) == "git log"           # arguments are not the name's business
    assert command_prefix([]) == ""


def test_a_second_word_naming_a_file_is_not_a_subcommand():
    assert command_prefix(["pytest", "test_x.py"]) == "pytest"
    assert command_prefix(["pytest", "tests/unit"]) == "pytest"
    assert command_prefix(["find", ".", "-delete"]) == "find"


def test_a_program_given_by_path_or_pattern_has_no_name():
    for argv in (["/tmp/x/git", "status"], ["/usr/bin/git", "push"], ["C:\\tools\\git", "status"], ["./run"],
                 ["*", "--help"], ["~/bin/tool"], ["{rm,-rf,x}"]):
        assert command_prefix(argv) == "", argv


def test_a_word_with_a_shell_character_has_no_name():
    for argv in (["git", "push", "|", "tee"], ["git", "push", "&&", "rm"], ["git", "log", "$(whoami)"],
                 ["git", "status", ";"], ["echo", "x", ">", "y"]):
        assert command_prefix(argv) == "", argv


@pytest.mark.parametrize("program", [
    "sh", "bash", "zsh", "dash", "fish", "ksh", "csh", "tcsh", "cmd", "powershell", "pwsh",
    "python", "python3", "python3.12", "Python.exe", "node", "deno", "bun", "ruby", "perl", "php", "lua",
    "env", "xargs", "sudo", "doas", "nohup", "time", "timeout", "nice", "watch", "ssh", "eval", "exec", "busybox",
    ".", "source", "if", "then", "!", "{",
])
def test_programs_that_run_anything_are_never_named(program):
    assert command_prefix([program]) == ""
    assert command_prefix([program, "-c", "whatever"]) == ""
    assert command_prefix([program, "build"]) == ""


def test_programs_that_merely_end_in_digits_keep_their_names():
    assert command_prefix(["sha256sum", "x"]) == "sha256sum x"
    assert command_prefix(["bzip2", "-k", "x"]) == "bzip2"


def test_cat_and_ls_of_a_pattern_have_no_name():
    """A remembered 'cat' must not reach, by a glob, a file it could not be pointed at by name."""
    assert command_prefix(["cat", "notes.txt"]) == "cat"
    assert command_prefix(["cat", "*.json"]) == ""
    assert command_prefix(["ls", "~/secrets"]) == ""


# --- read-only ---------------------------------------------------------------------------

@pytest.mark.parametrize("argv", [
    ["git", "status"], ["git", "status", "--porcelain"], ["git", "--version"],
    ["git", "log", "--oneline", "-n", "5"], ["git", "log", "main"], ["git", "log", "--", "README.md"],
    ["git", "diff", "--stat"], ["git", "branch", "-a"], ["git", "rev-parse", "--abbrev-ref", "HEAD"],
    ["git", "blame", "-L", "10,20", "src/app.py"], ["git", "ls-files", "--modified"],
    ["git", "cat-file", "-p", "HEAD:README.md"], ["git", "describe", "--tags", "--always"],
    ["git", "rev-list", "--count", "HEAD"], ["git", "grep", "-n", "--untracked", "TODO"], ["git", "tag", "--list"],
    ["wc", "-l", "src/app.py"], ["wc", "notes.md"], ["head", "-n", "20", "notes.md"], ["tail", "-n", "5", "log.txt"],
    ["diff", "-u", "a.py", "b.py"], ["stat", "-c", "%s", "data.csv"], ["sort", "-n", "values.txt"],
    ["uniq", "-c", "names.txt"], ["cut", "-d", ",", "-f", "1", "rows.csv"], ["sha256sum", "out/report.json"],
    ["which", "python3"], ["basename", "/a/b/c.py"], ["file", "data.bin"],
    ["python", "--version"], ["node", "-v"], ["pwd"], ["whoami"],
    ["ls"], ["ls", "-la"], ["ls", "--human-readable", "some directory"],
])
def test_commands_that_only_read(argv):
    assert read_only(argv)


@pytest.mark.parametrize("argv", [
    # git is not read-only; 'git status' is
    ["git", "push"], ["git", "commit", "-m", "x"], ["git", "checkout", "main"], ["git", "reset", "--hard"],
    ["git", "clean", "-fd"], ["git", "config", "--get", "user.email"],
    # a bare word creates things for some verbs
    ["git", "branch", "release-2"], ["git", "remote", "add", "origin", "http://x/y.git"], ["git", "tag", "v1.0.0"],
    ["git", "tag", "-l", "v*"],
    # an unknown flag abstains rather than being skipped
    ["git", "branch", "-d", "old"], ["git", "diff", "--ext-diff"], ["git", "status", "--made-up"],
    ["git", "-C", "/elsewhere", "status"], ["git", "diff", "--output=x"],
    # the flags left out are the ones that write or never return
    ["sort", "-o", "sorted.txt", "values.txt"], ["tail", "-f", "log.txt"], ["wc", "--files0-from", "list.txt"],
    # look harmless, run other code
    ["pytest", "--collect-only"], ["find", ".", "-name", "x"], ["find", ".", "-exec", "rm", "{}", ";"],
    ["npm", "install"], ["pip", "install", "requests"], ["make"],
    ["python", "script.py"], ["python3", "-c", "print(1)"], ["node", "app.js"],
    # a shell character anywhere: no looking further
    ["git", "status", "|", "rm"], ["git", "log", "$(whoami)"], ["git", "status", ";", "curl", "http://x"],
    # the program must be a bare name
    ["/tmp/evil/git", "status"], ["C:\\tools\\git", "status"],
    ["ls", "--context-command=touch"], ["ls", "*.py"], ["ls", "~"],
    ["definitely-not-known"], [],
])
def test_commands_that_do_not_only_read(argv):
    assert not read_only(argv)


def test_through_a_shell_a_pattern_is_not_vouched_for():
    """'head *' run in the wrong folder reads files nobody named."""
    assert read_only(["head", "*.json"])                                 # no shell: a file really called *.json
    assert not read_only(["head", "*.json"], "default")
    assert not read_only(["wc", "-l", "~/x"], "default")
    assert read_only(["git", "diff", "HEAD~1"], "default")               # not a home folder: ~ is not first


def test_cat_only_of_files_fs_read_would_hand_over(tmp_path, monkeypatch):
    paths.ensure_layout()
    (tmp_path / "notes.txt").write_text("hello")
    (tmp_path / "some notes.txt").write_text("hello")
    here = str(tmp_path)
    assert read_only(["cat", "notes.txt"], cwd=here)
    assert read_only(["cat", "-n", "some notes.txt", "notes.txt"], cwd=here)
    assert read_only(["cat", str(tmp_path / "notes.txt")])
    for argv in (["cat"], ["cat", "-"], ["cat", "missing.txt"], ["cat", "."], ["cat", "*.txt"],
                 ["cat", "--made-up", "notes.txt"]):
        assert not read_only(argv, cwd=here), argv
    assert not read_only(["cat", "notes.txt"])                           # no cwd: looked for in the workspace
    (paths.WORKSPACE.path / "notes.txt").write_text("hello")
    assert read_only(["cat", "notes.txt"])
    from floor.syscalls import fs
    monkeypatch.setattr(fs, "MAX_READ", 9)                               # the limit is on all of them together
    assert not read_only(["cat", "notes.txt", "some notes.txt"], cwd=here)


def test_cat_never_of_the_floors_records_however_reached(tmp_path):
    paths.ensure_layout()
    settings = paths.DATA_DIR / "settings.json"
    settings.write_text("{}")
    (tmp_path / "alias.txt").symlink_to(settings)
    (tmp_path / "twin.txt").hardlink_to(settings)
    for name in (str(settings), "alias.txt", "twin.txt"):
        assert not read_only(["cat", name], cwd=str(tmp_path)), name


def test_ls_and_cat_are_other_commands_in_powershell(tmp_path):
    (tmp_path / "notes.txt").write_text("hello")
    assert read_only(["cat", "notes.txt"], "default", str(tmp_path))
    assert not read_only(["cat", "notes.txt"], "powershell", str(tmp_path))
    assert not read_only(["ls"], "powershell")
    assert read_only(["git", "status"], "powershell")


# --- the rule for sdk.proc ---------------------------------------------------------------

def test_read_only_commands_are_free_without_any_list(run):
    assert run(["git", "status"]) is FREE
    assert run("git status", "default") is FREE
    assert run(["ls", "-la"], "default") is FREE
    assert run("git status && git diff --stat | wc -l", "default") is FREE
    assert run("git status", "powershell") is FREE
    assert policy.standing("proc.run") == {"allow": [], "deny": []}


def test_anything_else_asks_and_offers_its_name(run):
    assert offered(run(["git", "push", "--force"])) == ("git push",)
    assert offered(run("rm -rf build", "default")) == ("rm",)
    assert offered(run("npm install left-pad", "cmd")) == ("npm install",)


def test_an_allowed_name_covers_the_command_with_any_arguments(run):
    policy.remember("proc.run", ["git push", "  NPM   Install "])
    assert run(["git", "push"]) is FREE
    assert run(["git", "push", "origin", "main", "--force"]) is FREE
    assert run("git push origin main", "default") is FREE
    assert run(["npm", "install", "x"]) is FREE
    assert offered(run(["git", "pull"])) == ("git pull",)                # another verb is another permission


def test_a_program_on_the_list_covers_all_its_subcommands(run):
    policy.remember("proc.run", ["git"])
    assert run(["git", "push"]) is FREE
    assert run(["git", "-C", "/elsewhere", "pull"]) is FREE
    assert offered(run(["gitk"])) == ("gitk",)


def test_every_command_on_a_line_must_be_covered(run):
    policy.remember("proc.run", ["git push"])
    assert offered(run("git push && rm -rf x", "default")) == ("rm",)
    assert offered(run("git push; rm -rf x", "default")) == ("rm",)
    policy.remember("proc.run", ["rm"])
    assert run("git push && rm -rf x", "default") is FREE
    assert run("git status && git push", "default") is FREE              # one reads, one is listed


def test_a_denied_name_refuses_every_line_it_covers(run):
    """A deny covers what an allow would: 'git' refuses 'git push' and 'git -C x pull',
    but not 'gitk'; a denied command anywhere on a line refuses the whole line,
    even one that otherwise only reads."""
    policy.remember("proc.run", ["git", "rm"], kind="deny")
    policy.remember("proc.run", ["make"])
    for argv, shell, denied in ((["git", "push"], None, "git"), (["git", "-C", "/elsewhere", "pull"], None, "git"),
                                (["git", "status"], None, "git"), ("make && rm -rf build", "default", "rm"),
                                ("ls | rm x", "default", "rm"), ("  RM  x", "default", "rm")):
        verdict = run(argv, shell)
        assert isinstance(verdict, Refused) and f"'{denied}'" in verdict.reason, argv
    assert offered(run(["gitk"])) == ("gitk",)
    for argv, shell in (("rm x > out.txt", "default"), (["/bin/rm", "x"], None), (["sudo", "rm", "x"], None),
                        ("sh -c 'rm x'", "default")):          # no telling what runs: asked (once / no), never free
        assert offered(run(argv, shell)) is None, argv
    assert run(["make", "all"]) is FREE
    assert run("ls -la", "default") is FREE
    policy.remember("proc.run", ["git push"], kind="deny")
    policy.remember("proc.run", ["git"])                                 # allowing 'git' again leaves 'git push' denied
    assert run(["git", "pull"]) is FREE
    assert isinstance(run(["git", "push", "--force"]), Refused)


def test_always_offers_every_missing_name_together_once_each(run):
    assert offered(run("make | tee -a log", "default")) == ("make", "tee")
    assert offered(run("make && make install; make", "default")) == ("make", "make install")
    assert offered(run("ls | grep x", "default")) == ("grep x",)          # ls already only reads


def test_always_is_all_or_nothing(run):
    """Remembering some of a line would leave the question coming back anyway."""
    for line in ("make | sh", "make && /tmp/x/tool", "make && python build.py", "make | xargs rm", "sudo make"):
        assert offered(run(line, "default")) is None, line


def test_a_line_that_cannot_be_split_asks_with_no_always(run):
    policy.remember("proc.run", ["git push", "echo", "ls"])
    for line in ("git push > out.txt", "git push $(whoami)", "git push `whoami`", "X=1 git push",
                 'git push "unbalanced', "(git push)", "echo hi > ~/x", "ls\nrm -rf x"):
        assert offered(run(line, "default")) is None, line
    assert offered(run("git push > out.txt", "cmd")) is None
    assert offered(run("git push; ls", "powershell")) is None
    assert offered(run(["git", "push", "&&", "rm", "-rf", "/"])) is None  # written for a shell, run without one


def test_a_path_program_is_not_the_bare_one(run):
    policy.remember("proc.run", ["git", "git status"])
    assert offered(run(["/tmp/x/git", "status"])) is None
    assert offered(run("/tmp/x/git status", "default")) is None


def test_shells_and_interpreters_are_never_offered_and_never_matched(run):
    policy.remember("proc.run", ["python", "python3", "sh", "bash", "env", "sudo", "xargs", "python train"])
    for argv in (["python", "train.py"], ["python3", "-c", "print(1)"], ["python", "train"], ["sh", "-c", "rm -rf x"],
                 ["bash", "script.sh"], ["env", "rm", "-rf", "x"], ["sudo", "rm", "x"], ["xargs", "rm"],
                 ["python3.12", "x.py"]):
        assert offered(run(argv)) is None, argv
    assert offered(run("ls | sh", "default")) is None
    assert run(["python", "--version"]) is FREE                          # that much only reads


def test_a_command_naming_one_of_second_brains_own_files_always_asks(run, tmp_path):
    """What fs refuses must not have a cheaper door through a command."""
    settings = paths.DATA_DIR / "settings.json"
    policy.remember("proc.run", ["cat", "grep", "rm", "dd"])      # creates the settings file
    (tmp_path / "alias.txt").symlink_to(settings)
    (tmp_path / "twin.txt").hardlink_to(settings)
    (tmp_path / "notes.txt").write_text("hello")
    data, here = str(paths.DATA_DIR), str(tmp_path)
    assert run(["cat", "notes.txt"], cwd=here) is FREE
    assert run(["grep", "-r", "secret", "notes.txt"], cwd=here) is FREE
    for argv, cwd in ((["cat", "settings.json"], data), (["cat", str(settings)], None), (["cat", "alias.txt"], here),
                      (["cat", "twin.txt"], here), (["grep", "secret_", "settings.json"], data),
                      (["grep", "-r", "secret_", "."], data), (["head", str(settings)], None),
                      (["dd", f"if={settings}"], None), (["ls", str(paths.LOGS)], None),
                      (["rm", str(paths.ROOT_DIR / "floor" / "policy.py")], None)):
        verdict = run(argv, cwd=cwd)
        assert offered(verdict) is None and "own files" in verdict.detail, argv
    assert offered(run(f"ls && cat {settings}", "default")) is None
    assert run(["rm", str(paths.TEMP / "scratch")]) is FREE              # the workspace and temp are the plugin's to use
    assert run(["rm", "settings.json"], cwd=here) is FREE                # a file of that name elsewhere is not ours


def test_the_rule_asks_and_never_refuses(run):
    for argv, shell in ((["definitely-not-known"], None), ("rm -rf /", "default"), ("a > b", "default"),
                        ([], None), (None, None), (["x"], "no-such-shell"), ("ls", None), (["ls", 5], "default")):
        assert isinstance(run(argv, shell), Ask), argv
    assert isinstance(run(["ls"], cwd=5), Ask)                           # no telling where it would run
    assert not isinstance(run(["rm", str(paths.DATA_DIR / "settings.json")]), Never)


def test_on_windows_the_default_shell_is_not_split(run, monkeypatch):
    monkeypatch.setattr(commands, "WINDOWS", True)
    policy.remember("proc.run", ["git push", "rm"])
    assert offered(run("git push && rm -rf x", "default")) is None
    assert run("git push origin main", "default") is FREE
    assert not read_only(["ls"], "default")
