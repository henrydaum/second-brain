"""proc: running commands, and starting, watching and stopping ones that keep running (POSIX)."""
import os
import re
import sys
import time

import pytest

from floor import paths, policy
from floor.boxes import open_plugin
from floor.dispatch import Dispatcher
from floor.policy import Chain
from floor.syscalls import proc as proc_module
from secondbrain import Denied, Failed
from test_boxes import WHERE, plugin

pytestmark = pytest.mark.skipif(os.name == "nt", reason="POSIX process groups and signals")


@pytest.fixture
def d(data_dir):
    paths.ensure_layout()
    d = Dispatcher()
    yield d
    for box in list(d.boxes.values()):
        box.stop()
    next(o for o in d.syscall_objects if o.name == "proc")._stop_all()


def caller(d, name="tester"):
    def call(method, *args, **kwargs):
        return d.dispatch(Chain("floor", (name,)), f"proc.{method}", list(args), kwargs)
    return call


@pytest.fixture
def proc(d):
    d._check = lambda *a, **k: None        # these tests are about proc itself; the policy is tested elsewhere
    return caller(d)


def code(fn):
    with pytest.raises(Failed) as err:
        fn()
    return err.value.code


def alive(pid):
    """Running, and not a zombie waiting to be reaped."""
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rpartition(")")[2].split()[0] != "Z"
    except FileNotFoundError:
        return False


def wait_for(predicate, seconds=5.0):
    deadline = time.monotonic() + seconds
    while not predicate():
        assert time.monotonic() < deadline, "timed out waiting"
        time.sleep(0.05)


# --- run ------------------------------------------------------------------------------

def test_run_output_codes_and_stderr(proc):
    assert proc("run", ["echo", "hello world"]) == {
        "code": 0, "stdout": "hello world\n", "stderr": "", "command": "echo 'hello world'", "truncated": False}
    done = proc("run", ["sh", "-c", "echo oops >&2; exit 3"])
    assert (done["code"], done["stdout"], done["stderr"]) == (3, "", "oops\n")


def test_run_cwd_defaults_to_the_workspace_and_relative_is_inside_it(proc):
    assert proc("run", ["pwd"])["stdout"].strip() == str(paths.WORKSPACE.path)
    (paths.WORKSPACE.path / "project").mkdir()
    assert proc("run", ["pwd"], cwd="project")["stdout"].strip() == str(paths.WORKSPACE.path / "project")
    assert proc("run", ["pwd"], cwd=str(paths.DATA_DIR))["stdout"].strip() == str(paths.DATA_DIR)
    assert code(lambda: proc("run", ["pwd"], cwd="missing")) == "not_found"


def test_shells(proc):
    piped = proc("run", "printf 'b\\na\\n' | sort", shell="default")
    assert piped["stdout"] == "a\nb\n" and piped["command"] == "printf 'b\\na\\n' | sort"
    assert proc("run", ["echo", "$HOME"])["stdout"] == "$HOME\n"            # no shell, no expansion
    assert proc("run", ["echo", "it's", "a b"], shell="default")["stdout"] == "it's a b\n"  # a list is quoted for the shell
    assert code(lambda: proc("run", "echo hi")) == "invalid_argument"        # a string needs a shell
    assert code(lambda: proc("run", ["echo"], shell="bash")) == "invalid_argument"
    assert code(lambda: proc("run", "dir", shell="cmd")) == "invalid_argument"
    for bad in ([], [1, 2], None, {"argv": "x"}, "  "):
        assert code(lambda: proc("run", bad, shell="default")) == "invalid_argument", bad


def test_run_missing_program_and_bad_timeout(proc):
    assert code(lambda: proc("run", ["no-such-program-here"])) == "not_found"
    for bad in (0, -1, 10_000, "5", True):
        assert code(lambda: proc("run", ["true"], timeout=bad)) == "invalid_argument", bad


def test_run_timeout_kills_the_group_quickly(proc, tmp_path):
    marker = tmp_path / "child.pid"
    started = time.monotonic()
    with pytest.raises(Failed) as err:
        proc("run", f"sleep 30 & echo $! > {marker}; wait", timeout=0.5, shell="default")
    assert err.value.code == "timeout" and not err.value.retryable
    assert time.monotonic() - started < 5
    wait_for(lambda: not alive(int(marker.read_text())))


def test_run_output_is_capped_to_its_end(proc):
    done = proc("run", [sys.executable, "-c", "import sys; sys.stdout.write('a' * 10 + 'x' * 3_000_000)"])
    assert done["truncated"] and done["stdout"] == "x" * proc_module.OUTPUT_CAP
    assert proc("run", [sys.executable, "-c", "print('\\xff')"])["stdout"]   # bytes that aren't UTF-8 still decode
    assert proc("run", [sys.executable, "-c", "import sys; sys.stdout.buffer.write(b'\\xff')"])["stdout"] == "\ufffd"


# --- start / status / stop ----------------------------------------------------------

def test_start_status_stop_reaches_the_whole_group(proc):
    started = proc("start", "sleep 30 & echo child $!; sleep 30", shell="default", label="two sleeps")
    assert set(started) == {"id", "pid", "command", "label", "log", "running", "code"}
    assert started["running"] and started["code"] is None and started["label"] == "two sleeps"
    assert started["log"] == str(paths.TEMP / "proc" / f"{started['id']}.log") and len(started["id"]) >= 16
    wait_for(lambda: re.search(r"child \d+", proc("status", started["id"])["output"]))
    now = proc("status", started["id"])
    child = int(re.search(r"child (\d+)", now["output"]).group(1))
    assert now["running"] and now["output"].startswith("$ sleep 30 & echo child")
    assert alive(started["pid"]) and alive(child)
    stopped = proc("stop", started["id"])
    assert stopped["stopped"] and stopped["code"] == -15 and stopped["log"] == started["log"]
    assert not alive(started["pid"]) and not os.path.exists(f"/proc/{started['pid']}")   # reaped: no zombie
    wait_for(lambda: not alive(child))
    assert code(lambda: proc("status", started["id"])) == "not_found"          # stopped = forgotten
    assert "child" in open(started["log"]).read()                              # the log stays


def test_a_process_that_ignores_sigterm_is_killed(proc):
    started = proc("start", "trap '' TERM; echo ready; sleep 30", shell="default")
    wait_for(lambda: "\nready\n" in proc("status", started["id"])["output"])   # not the command line's 'ready'
    began = time.monotonic()
    stopped = proc("stop", started["id"])
    assert stopped["stopped"] and stopped["code"] == -9
    assert proc_module.GRACE <= time.monotonic() - began < proc_module.GRACE + 3


def test_a_finished_process_is_reaped_and_keeps_its_output(proc):
    started = proc("start", [sys.executable, "-c", "print('done'); raise SystemExit(4)"], cwd=str(paths.DATA_DIR))
    wait_for(lambda: not os.path.exists(f"/proc/{started['pid']}"))           # reaped without anyone asking
    status = proc("status", started["id"], tail=5)
    assert (status["running"], status["code"], status["output"]) == (False, 4, "done\n")
    assert "# cwd: " + str(paths.DATA_DIR) in open(started["log"]).read()
    assert proc("status", started["id"], tail=0)["output"] == ""
    assert code(lambda: proc("status", started["id"], tail=-1)) == "invalid_argument"
    assert proc("stop", started["id"]) == {"id": started["id"], "code": 4, "stopped": True, "log": started["log"]}


def test_status_lists_only_the_callers_own_and_others_cannot_touch_them(d, proc):
    other = caller(d, "other")
    a = proc("start", ["sleep", "30"], label="a")
    b = proc("start", ["sleep", "30"], label="b")
    c = other("start", ["sleep", "30"], label="c")
    assert [p["label"] for p in proc("status")] == ["a", "b"]
    assert [p["id"] for p in other("status")] == [c["id"]]
    assert "output" not in proc("status")[0]
    for method in ("status", "stop"):
        assert code(lambda: other(method, a["id"])) == "not_found"
        assert code(lambda: proc(method, "made-up")) == "not_found"
    assert alive(a["pid"])
    proc("stop", a["id"])
    assert [p["id"] for p in proc("status")] == [b["id"]]


def test_start_failures(proc):
    assert code(lambda: proc("start", ["no-such-program-here"])) == "not_found"
    assert code(lambda: proc("start", "sleep 1")) == "invalid_argument"
    assert list((paths.TEMP / "proc").glob("*.log")) == []                    # no log left from a failed start


def test_stop_all_ends_everything(d, proc):
    pids = [proc("start", ["sleep", "30"])["pid"] for _ in range(3)]
    next(o for o in d.syscall_objects if o.name == "proc")._stop_all()
    assert not any(alive(pid) for pid in pids)


def test_finished_processes_are_forgotten_oldest_first(proc, monkeypatch):
    monkeypatch.setattr(proc_module, "KEEP", 2)
    first, second = proc("start", ["true"]), proc("start", ["true"])
    for p in (first, second):
        wait_for(lambda: not proc("status", p["id"])["running"])
    third = proc("start", ["sleep", "30"])
    assert [p["id"] for p in proc("status")] == [second["id"], third["id"]]


# --- from a plugin -------------------------------------------------------------------

RUNNER = '''
from secondbrain import Plugin, capability

class Runner(Plugin):
    name = "runner"

    @capability("runner")
    def shout(self, sdk, words):
        return sdk.proc.run(["echo", words])["stdout"]

    @capability("runner")
    def serve(self, sdk):
        started = sdk.proc.start(["sleep", "30"], label="server")
        listed = sdk.proc.status()
        return started, listed, sdk.proc.stop(started["id"])

    @capability("runner")
    def line(self, sdk, line):
        return sdk.proc.run(line, shell="default")["stdout"]

    @capability("runner")
    def missing(self, sdk):
        try:
            sdk.proc.run(["no-such-program-here"])
        except sdk.Failed as exc:
            return exc.code
'''


@pytest.mark.parametrize("where", WHERE)
def test_a_plugin_runs_and_stops_a_command(d, where):
    policy.remember("proc.run", ["echo", "no-such-program-here", "sleep"])   # else each would ask
    box = open_plugin(plugin("runner", RUNNER), d, where=where)
    assert box.call("runner.shout", ["over the wire"]) == "over the wire\n"
    with pytest.raises(Denied) as err:                                   # starting is a method of its own
        box.call("runner.serve")
    assert err.value.code == "unattended" and "proc.start" in str(err.value)
    policy.remember("proc.start", ["sleep"])
    started, listed, stopped = box.call("runner.serve")
    assert [p["id"] for p in listed] == [started["id"]] and listed[0]["label"] == "server"
    assert stopped["stopped"] and not alive(started["pid"])
    assert box.call("runner.missing") == "not_found"


class Person:
    def __init__(self, *answers):
        self.answers, self.asked = list(answers), []

    def __call__(self, dialog):
        self.asked.append(dialog.question)
        return self.answers.pop(0)


def test_a_denied_command_refuses_every_line_that_runs_it(data_dir):
    """"Always deny proc.run: rm" refuses every line with an 'rm' anywhere on it,
    without asking; a denied 'git' covers 'git push' as an allowed one would, but
    not 'gitk'; a line without them is asked as before."""
    paths.ensure_layout()
    person = Person()
    d = Dispatcher(answerer=person)
    try:
        policy.remember("proc.run", ["echo"])
        policy.remember("proc.run", ["rm", "git"], kind="deny")
        box = open_plugin(plugin("runner", RUNNER), d)
        user = Chain("user")
        assert box.call("runner.line", ["echo hi"], chain=user) == "hi\n"
        for line, command in (("rm -f nothing-here", "rm"), ("echo hi && rm -f nothing-here", "rm"),
                              ("touch x; rm -f x", "rm"), ("git push origin main", "git"),
                              ("git -C /elsewhere pull", "git"), ("git status", "git")):   # even what only reads
            with pytest.raises(Denied) as err:
                box.call("runner.line", [line], chain=user)
            assert err.value.code == "refused", line
            assert f"you chose to always deny the command '{command}'" in str(err.value), line
        assert person.asked == [] and not (paths.WORKSPACE.path / "x").exists()
        person.answers = ["no", "no"]
        for line, offered in (("gitk --all", "gitk"), ("rmdir gone", "rmdir gone")):    # another program: asked
            with pytest.raises(Denied) as err:
                box.call("runner.line", [line], chain=user)
            assert err.value.code == "refused" and person.asked[-1].grant == ("proc.run", (offered,)), line
        person.asked.clear()
        person.answers = ["once"]
        assert box.call("runner.line", ["touch made.txt"], chain=user) == ""    # not rm: asked, and allowed once
        (q,) = person.asked
        assert q.grant == ("proc.run", ("touch",)) and (paths.WORKSPACE.path / "made.txt").exists()
        assert [a for a, _ in q.options] == ["once", "always", "no", "never"]
        person.answers = ["no"]
        with pytest.raises(Denied) as err:                                      # a line with no name: only once / no
            box.call("runner.line", ["echo hi | sh"], chain=user)
        assert err.value.code == "refused" and person.asked[-1].options == (("once", "Allow once"), ("no", "Deny once"))
    finally:
        for box in list(d.boxes.values()):
            box.stop()
        d.close()


def test_commands_do_not_see_credentials(proc, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-123")
    monkeypatch.setenv("GITHUB_TOKEN", "ghp-123")
    monkeypatch.setenv("SB_PLAIN_SETTING", "visible")
    out = proc("run", ["env"])["stdout"]
    assert "sk-123" not in out and "ghp-123" not in out and "SB_PLAIN_SETTING=visible" in out


def test_commands_keep_the_desktops_own_variables(proc, monkeypatch):
    desktop = {"DISPLAY": ":0", "WAYLAND_DISPLAY": "wayland-0", "XAUTHORITY": "/run/user/1000/gdm/Xauthority",
               "DBUS_SESSION_BUS_ADDRESS": "unix:path=/run/user/1000/bus", "XDG_RUNTIME_DIR": "/run/user/1000",
               "XDG_SESSION_TYPE": "wayland", "DESKTOP_SESSION": "ubuntu", "SSH_AUTH_SOCK": "/run/user/1000/ssh",
               "GPG_AGENT_INFO": "/run/user/1000/gnupg/S.gpg-agent:0:1", "LC_TIME": "en_GB.UTF-8"}
    for name, value in desktop.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("MY_SESSION_TOKEN", "tok-123")                # still a credential
    out = proc("run", ["env"])["stdout"].splitlines()
    assert [f"{k}={v}" for k, v in desktop.items() if f"{k}={v}" not in out] == []
    assert not any("tok-123" in line for line in out)


def test_a_list_is_only_quoted_for_sh(proc):
    assert code(lambda: proc("run", ["echo", "$(id)"], shell="powershell")) == "invalid_argument"


def test_background_output_holders_are_explained(proc):
    err = pytest.raises(Failed, proc, "run", "sleep 5 & echo hi", timeout=0.5, shell="default").value
    assert err.code == "timeout" and "background" in err.error


def test_dispatcher_close_ends_started_processes(d, proc):
    started = proc("start", ["sleep", "30"])
    orphan = proc("start", "sleep 31 & echo $!", shell="default")        # the leader exits, its child stays
    time.sleep(0.3)
    child = int(proc("status", orphan["id"])["output"].strip().splitlines()[-1])
    d.close()
    assert proc("status", started["id"])["running"] is False
    time.sleep(0.2)
    with pytest.raises(ProcessLookupError):
        os.kill(child, 0)
