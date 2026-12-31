"""sdk.threading: a plugin's own methods on kernel threads (kernel/syscalls/threads.py).

Tenet 10 (threads): a thread runs one of your own methods, and only you can join it.
Tenets 3 and 9: it is one more call into the plugin's box on the chain of the call that started it
— same caller, same tags — and it keeps that chain after the starting call has returned.
Tenet 5: the same in either kind of box; a failure is the joiner's, with its code; stopping a
plugin does not wait for its threads. A cancel (threading.cancel, or closing the stream the work
runs in, or stopping the plugin it is a call into) ends the command, join or script it waits in,
beneath it on the chain.
"""
import os
import threading
import time

import pytest

from kernel import paths, security, store
from kernel.boxes import open_plugin
from kernel.dispatch import Dispatcher
from kernel.security import Chain
from kernel.syscalls import standard
from kernel.syscalls.kept import Kept
from kernel import Failed
from test_boxes import plugin

WORKER = '''
import time
from threading import Event
from kernel import Plugin, capability

class Worker(Plugin):
    name = "worker"

    def on_load(self, sdk):
        self.seen = []
        self.release = Event()

    @capability("worker")
    def fan(self, sdk, n: int = 3) -> list:
        with sdk.scope(conversation="c1"):
            ids = [sdk.threading.start("_one", {"i": i}) for i in range(n)]
        return sdk.threading.join(ids)

    def _one(self, sdk, i):
        time.sleep(0.2)
        return {"i": i, "caller": sdk.caller, "context": sdk.context}

    @capability("worker")
    def background(self, sdk) -> str:
        return sdk.threading.start("_wait")

    def _wait(self, sdk):
        self.release.wait(10)
        self.seen.append([sdk.caller, sdk.context])
        return "late"

    @capability("worker")
    def let_go(self, sdk) -> None:
        self.release.set()

    @capability("worker")
    def join(self, sdk, id: str, timeout: float = 0) -> object:
        return sdk.threading.join([id], timeout)

    @capability("worker")
    def seen_now(self, sdk) -> list:
        return self.seen

    @capability("worker")
    def run(self, sdk, method: str) -> list:
        return sdk.threading.join([sdk.threading.start(method)])

    def _boom(self, sdk):
        raise sdk.Failed("kaboom", "special")

    @capability("worker")
    def many(self, sdk, n: int, method: str = "_wait") -> list:
        return [sdk.threading.start(method) for _ in range(n)]

    def _quick(self, sdk):
        return 1

    @capability("worker")
    def all(self, sdk, ids: list, timeout=None) -> list:
        return sdk.threading.join(ids, timeout)

    @capability("worker")
    def size_of_a_kept_thing(self, sdk) -> list:
        thing = sdk.other.keep("four")                     # a handle this plugin holds
        return sdk.threading.join([sdk.threading.start("_size", {"thing": thing})])

    def _size(self, sdk, thing):
        return sdk.other.size(thing)

    def _long(self, sdk, argv):
        return sdk.proc.run(argv, timeout=60)

    def _script(self, sdk, argv):
        return sdk.scripts.run_code("import time\\n\\ndef main(sdk):\\n    time.sleep(30)\\n")

    @capability("worker")
    def wait_in(self, sdk, argv: list) -> object:
        return sdk.proc.run(argv, timeout=60)

    def _reads(self, sdk, argv):
        return list(sdk.proc.read(sdk.proc.start(argv, stdio=True)["id"]))

    def _joins(self, sdk, argv):
        return sdk.threading.join([sdk.threading.start("_long", {"argv": argv})])

    @capability("worker")
    def cancel_after(self, sdk, method: str, args: dict, wait: float) -> object:
        tid = sdk.threading.start(method, args)
        time.sleep(wait)
        sdk.threading.cancel(tid)
        return sdk.threading.join([tid])

    @capability("worker")
    def long_stream(self, sdk, argv: list):
        try:
            yield "started"
            yield sdk.proc.run(argv, timeout=60)
        finally:
            self.seen.append(["finally", sdk.threading.cancelled()])
'''

OTHER = '''
from kernel import Plugin, capability, handle

class Other(Plugin):
    name = "other"

    @capability("other")
    def join(self, sdk, id: str) -> object:
        return sdk.threading.join([id], 0)

    @capability("other")
    def keep(self, sdk, text: str):
        return handle(text)

    @capability("other")
    def size(self, sdk, thing) -> int:
        return len(thing)
'''

BOXES = pytest.mark.parametrize("tree", ["bundled", "workspace"])      # inline, and a process


@pytest.fixture
def d(data_dir):
    paths.ensure_layout()
    d = Dispatcher(syscall_objects=standard())
    yield d
    d.close()


def call(d, method, *args, **kwargs):
    return d.dispatch(Chain("user").tagged({"by": "user"}), method, list(args), kwargs)


@BOXES
def test_threads_run_at_once_on_their_starters_chain(d, tree):
    box = open_plugin(plugin("worker", WORKER, tree=tree), d)
    assert box.where == ("inline" if tree == "bundled" else "process")     # Event and sdk.threading: still trusted
    began = time.monotonic()
    out = call(d, "worker.fan", 3)
    assert time.monotonic() - began < 0.55                                 # three 0.2 s methods together, not in a row
    assert [o["i"] for o in out] == [0, 1, 2]                              # join answers in the order asked
    assert all(o["caller"] == "user" for o in out)                         # the starting call's caller, not "plugin"
    assert all(o["context"] == {"by": "user", "conversation": "c1"} for o in out)   # its tags, and the scope open at start()
    open_plugin(plugin("other", OTHER), d)
    assert call(d, "worker.size_of_a_kept_thing") == [4]                   # a handle the plugin holds is its own in a thread too


@BOXES
def test_a_thread_outlives_its_call_and_is_joined_once_by_its_owner(d, tree):
    open_plugin(plugin("worker", WORKER, tree=tree), d)
    open_plugin(plugin("other", OTHER), d)
    tid = call(d, "worker.background")
    assert call(d, "worker.join", tid, 0.05) is None                       # still running: the time ran out
    with pytest.raises(Failed) as err:
        call(d, "other.join", tid)                                         # someone else's looks like no one's
    assert err.value.code == "not_found"
    call(d, "worker.let_go")
    assert call(d, "worker.join", tid, 5) == ["late"]
    assert call(d, "worker.seen_now") == [["user", {"by": "user"}]]        # its starter's chain, after that call ended
    with pytest.raises(Failed) as err:
        call(d, "worker.join", tid)
    assert err.value.code == "not_found"


@BOXES
def test_a_failure_is_raised_at_join_and_the_limits_hold(d, tree):
    open_plugin(plugin("worker", WORKER, tree=tree), d)
    with pytest.raises(Failed) as err:
        call(d, "worker.run", "_boom")
    assert err.value.code == "special" and "kaboom" in str(err.value)      # the thread's own failure, code intact
    with pytest.raises(Failed) as err:
        call(d, "worker.run", "_nope")                                     # no such method of its own
    assert err.value.code == "unavailable" and "_nope" in str(err.value)
    with pytest.raises(Failed) as err:
        call(d, "worker.run", "other.join")                                # not a name of its own at all
    assert err.value.code == "invalid_argument"
    ids = call(d, "worker.many", 40, "_quick")                             # only running threads count against the cap:
    assert call(d, "worker.all", ids) == [1] * 40                          # finished ones wait to be joined
    with pytest.raises(Failed) as err:
        call(d, "worker.all", call(d, "worker.many", 1, "_quick"), "1")     # a timeout is a number
    assert err.value.code == "invalid_argument"
    with pytest.raises(Failed) as err:
        call(d, "worker.many", 40)                                         # forty that wait
    assert err.value.code == "too_many"


@BOXES
def test_stopping_a_plugin_does_not_wait_for_its_threads(d, tree):
    box = open_plugin(plugin("worker", WORKER, tree=tree), d)
    call(d, "worker.background")                                           # waits 10 s
    began = time.monotonic()
    box.stop()
    assert time.monotonic() - began < 3
    assert next(o for o in d.syscall_objects if o.name == "threading")._threads.of() == []   # and they are forgotten


LONG = ["ping", "-n", "30", "127.0.0.1"] if os.name == "nt" else ["sleep", "30"]


@BOXES
def test_a_cancel_ends_the_command_or_join_the_work_waits_in(d, tree):
    security.remember("proc.run", [LONG[0]])
    store.write("settings", {"kernel.approval_mode": "yolo"})              # the script's code would ask
    box = open_plugin(plugin("worker", WORKER, tree=tree), d)
    for method in ("_long", "_joins", "_script", "_reads"):                # a command; a join on a thread in one; a script; a quiet read
        began = time.monotonic()
        with pytest.raises(Failed) as err:
            call(d, "worker.cancel_after", method, {"argv": LONG}, 0.5)
        assert err.value.code == "cancelled" and time.monotonic() - began < 3, (method, err.value)
    chain = Chain("user").tagged({"by": "user"})
    stream = call(d, "worker.long_stream", LONG)                           # a stream closed from another thread
    assert d.dispatch(chain, "stream.next", [stream], {})["items"] == ["started"]
    threading.Timer(0.5, lambda: d.dispatch(chain, "stream.close", [stream], {})).start()
    began = time.monotonic()
    assert d.dispatch(chain, "stream.next", [stream], {})["items"] == []   # its own reader let go: it just ends,
    assert time.monotonic() - began < 3                                    # at once, not when the command would have
    deadline = time.monotonic() + 5
    while call(d, "worker.seen_now") != [["finally", True]] and time.monotonic() < deadline:
        time.sleep(0.05)
    assert call(d, "worker.seen_now") == [["finally", True]]               # its finally ran, and could use the SDK
    waiting = threading.Thread(target=lambda: pytest.raises(Failed, call, d, "worker.wait_in", LONG), daemon=True)
    waiting.start()                                                        # a call in flight, in a command,
    time.sleep(0.5)
    began = time.monotonic()
    box.stop()                                                             # when its plugin stops: the command ends
    waiting.join(5)
    assert not waiting.is_alive() and time.monotonic() - began < 3


@pytest.mark.parametrize("kind,start,cap", [("threading", lambda o, me: o.start(me, "_wait"), 32),
                                            ("timers", lambda o, me: o.every(me, 3600, "_wait"), 32)])
def test_calls_at_the_same_moment_stay_within_the_cap(d, monkeypatch, kind, start, cap):
    open_plugin(plugin("worker", WORKER, tree="bundled"), d)
    obj, me = next(o for o in d.syscall_objects if o.name == kind), d.caller(Chain("user", ("worker",)))
    count, made, refused = Kept.of, [], []

    def slow_count(*args):                         # every call counts before any has added, unless the two are one step
        found = count(*args)
        time.sleep(0.01)
        return found
    monkeypatch.setattr(Kept, "of", slow_count)

    def one():
        try:
            made.append(start(obj, me))
        except Failed as e:
            refused.append(e.code)
    callers = [threading.Thread(target=one) for _ in range(cap + 8)]
    for c in callers:
        c.start()
    for c in callers:
        c.join()
    call(d, "worker.let_go")
    assert len(made) == cap and refused == ["too_many"] * 8
