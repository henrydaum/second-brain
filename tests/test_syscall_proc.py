"""proc: running commands, and starting, watching and stopping ones that keep running (POSIX).

Tenet 10 (commands): what is safe runs, the rest asks, and a command denied for good refuses
every line that runs it. Also the call's own promises: commands never see credentials, a timeout
or a stop reaches the whole process group, a caller sees and touches only its own processes, and
the kernel's shutdown ends them all.
"""
import os
import re
import sys
import time

import pytest

from kernel import paths, security
from kernel.boxes import open_plugin
from kernel.dispatch import Dispatcher
from kernel.security import Chain
from kernel.syscalls import proc as proc_module
from kernel import Denied, Failed
from test_boxes import plugin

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
        return d.dispatch(Chain("kernel", (name,)), f"proc.{method}", list(args), kwargs)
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



def test_run_gives_output_and_code_and_hides_credentials(proc, monkeypatch):
    assert proc("run", ["echo", "hello world"])["stdout"] == "hello world\n"
    done = proc("run", ["sh", "-c", "echo oops >&2; exit 3"])
    assert (done["code"], done["stderr"]) == (3, "oops\n")
    assert proc("run", ["pwd"])["stdout"].strip() == str(paths.WORKSPACE.path)     # the workspace by default
    assert proc("run", "printf 'b\\na\\n' | sort", shell="default")["stdout"] == "a\nb\n"
    assert proc("run", ["echo", "$HOME"])["stdout"] == "$HOME\n"              # no shell, no expansion
    assert code(lambda: proc("run", "echo hi")) == "invalid_argument"          # a string needs a shell
    assert code(lambda: proc("run", ["no-such-program-here"])) == "not_found"
    big = proc("run", [sys.executable, "-c", "import sys; sys.stdout.write('x' * 3_000_000)"])
    assert big["truncated"] and len(big["stdout"]) == proc_module.OUTPUT_CAP
    monkeypatch.setenv("OPENAI_API_KEY", "sk-123")
    monkeypatch.setenv("MY_SESSION_TOKEN", "tok-123")
    monkeypatch.setenv("DISPLAY", ":0")
    out = proc("run", ["env"])["stdout"]
    assert "sk-123" not in out and "tok-123" not in out and "DISPLAY=:0" in out


def test_run_timeout_kills_the_group_quickly(proc, tmp_path):
    marker = tmp_path / "child.pid"
    started = time.monotonic()
    with pytest.raises(Failed) as err:
        proc("run", f"sleep 30 & echo $! > {marker}; wait", timeout=0.5, shell="default")
    assert err.value.code == "timeout" and not err.value.retryable
    assert time.monotonic() - started < 10
    wait_for(lambda: not alive(int(marker.read_text())))


def test_start_status_stop_reaches_the_whole_group(proc):
    started = proc("start", "sleep 30 & echo child $!; sleep 30", shell="default", label="two sleeps")
    assert started["running"] and started["label"] == "two sleeps"
    wait_for(lambda: re.search(r"child \d+", proc("status", started["id"])["output"]))
    child = int(re.search(r"child (\d+)", proc("status", started["id"])["output"]).group(1))
    assert alive(started["pid"]) and alive(child)
    stopped = proc("stop", started["id"])
    assert stopped["stopped"] and not os.path.exists(f"/proc/{started['pid']}")   # reaped: no zombie
    wait_for(lambda: not alive(child))
    assert code(lambda: proc("status", started["id"])) == "not_found"          # stopped = forgotten
    assert "child" in open(started["log"]).read()                              # the log stays
    deaf = proc("start", "trap '' TERM; echo ready; sleep 30", shell="default")
    wait_for(lambda: "\nready\n" in proc("status", deaf["id"])["output"])
    assert proc("stop", deaf["id"])["code"] == -9                              # ignoring SIGTERM earns a kill
    done = proc("start", [sys.executable, "-c", "print('done'); raise SystemExit(4)"])
    wait_for(lambda: not os.path.exists(f"/proc/{done['pid']}"))              # reaped without anyone asking
    assert proc("status", done["id"])["code"] == 4 and proc("status", done["id"])["output"].endswith("done\n")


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


def test_dispatcher_close_ends_started_processes(d, proc):
    started = proc("start", ["sleep", "30"])
    orphan = proc("start", "sleep 31 & echo $!", shell="default")        # the leader exits, its child stays
    wait_for(lambda: proc("status", orphan["id"])["output"].strip().splitlines()[-1].isdigit())
    child = int(proc("status", orphan["id"])["output"].strip().splitlines()[-1])
    d.close()
    assert proc("status", started["id"])["running"] is False
    wait_for(lambda: not alive(child))


def test_closing_on_windows_does_not_ask_for_process_groups(monkeypatch):
    """Windows has no killpg: a finished process is judged by poll() (pretending to be Windows)."""
    import subprocess
    done = subprocess.Popen(["true"])
    done.wait()
    monkeypatch.setattr(proc_module, "WINDOWS", True)
    monkeypatch.delattr(os, "killpg")
    assert proc_module._group_alive(done) is False


RUNNER = '''
from kernel import Plugin, capability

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


def test_a_plugin_runs_and_stops_a_command(d):
    security.remember("proc.run", ["echo", "no-such-program-here", "sleep"])   # else each would ask
    box = open_plugin(plugin("runner", RUNNER), d, where="process")
    assert box.call("runner.shout", ["over the wire"]) == "over the wire\n"
    with pytest.raises(Denied) as err:                                   # starting is a method of its own
        box.call("runner.serve")
    assert err.value.code == "unattended"
    security.remember("proc.start", ["sleep"])
    started, listed, stopped = box.call("runner.serve")
    assert [p["id"] for p in listed] == [started["id"]]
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
        security.remember("proc.run", ["echo"])
        security.remember("proc.run", ["rm", "git"], kind="deny")
        box = open_plugin(plugin("runner", RUNNER), d)
        user = Chain("user")
        assert box.call("runner.line", ["echo hi"], chain=user) == "hi\n"
        for line, command in (("rm -f nothing-here", "rm"), ("echo hi && rm -f nothing-here", "rm"),
                              ("touch x; rm -f x", "rm"), ("git push origin main", "git"),
                              ("git -C /elsewhere pull", "git"), ("git status", "git")):   # even what only reads
            with pytest.raises(Denied) as err:
                box.call("runner.line", [line], chain=user)
            assert err.value.code == "refused" and command in str(err.value), line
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
