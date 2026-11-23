"""The inside of a box: loading the code, running its methods, keeping objects.

Two users. A process box runs this module as its whole program: the floor
starts 'python -I -c <boot>', which calls main(), and from then on the box
talks to the floor only through the wire (secondbrain/wire.py, where the
messages are described) on private copies of stdin/stdout. Anything the plugin
or a library prints goes to stderr, which the floor copies into its log. An
inline box (floor/boxes.py) uses prepare(), invoke() and Owned from here
directly, so both kinds load and run code the same way.
"""
from __future__ import annotations

import collections
import inspect
import itertools
import os
import sys
import threading
import traceback
from typing import Any, Callable

from secondbrain import loader, wire
from secondbrain.plugin import Plugin
from secondbrain.sdk import SDK, Failed, Handle, Kept, Terminated

# Methods the floor calls on a box for streams and handles (never plugin methods:
# those always look like 'capability.method').
STREAM_NEXT = "__stream_next__"
RELEASE = "__release__"
POLICY = "policy:"             # "policy:notes.delete" runs the plugin's @policy for notes.delete with one request
THREAD_STACK = 2 * 1024 * 1024    # bytes of stack reserved for each call's thread
QUEUE = 256                       # items a stream's generator may run ahead of its reader


class _Feed:
    """One open stream: its generator, run on its own thread into a bounded
    queue so a reader gets what is ready instead of waiting for a full batch."""

    def __init__(self, gen) -> None:
        self.gen = gen
        self.items: collections.deque = collections.deque()
        self.cond = threading.Condition()
        self.thread: threading.Thread | None = None
        self.pull: Any = None              # the context of the next()/release() call now waiting, if any
        self.borrowed = 0                  # SDK calls the feeder is making under that context
        self.parked = False                # the feeder is waiting (for room, or for a pull), not in the body
        self.closed = False                # the reader let go: stop as soon as the body yields
        self.interrupted = False           # the feeder was told to stop from inside an SDK call
        self.interrupt: Callable[[], None] | None = None   # what when_closed() registered: makes a busy body give up
        self.done = False                  # the feeder has finished, the generator is closed
        self.error: BaseException | None = None


_feeding = threading.local()               # .feed: the stream this thread is feeding, if it is a feeder thread


def when_closed(fn: Callable[[], None]) -> None:
    """From inside a stream's body: if the reader lets go while the body is busy
    (blocked in a read, say), the thread closing the stream calls fn, so the
    body can give up at once instead of when the read returns. Harmless
    anywhere else."""
    feed = getattr(_feeding, "feed", None)
    if feed is not None:
        feed.interrupt = fn


class _Closed(BaseException):
    """Raised in a feeder's SDK call when its stream was closed meanwhile (a
    BaseException, like GeneratorExit, so the body can't swallow it and go on)."""


class Owned:
    """Objects a box keeps and hands out by reference: streams (a method that
    yields) and handle(obj). Other plugins see a Handle; the floor swaps it for
    this box's local id ('local:N') when the Handle comes back here.

    A stream's generator runs on a feeder thread of its own, ahead of the reader,
    into a queue of at most QUEUE items: next() hands over whatever is ready the
    moment one item is, so a slow stream is not held until a batch fills, and a
    fast one still moves in batches. The generator's own SDK calls run under the
    reader's call (its chain, its clocks, as if the reader had made them): the
    feeder waits for a next() to be in flight before each one, and next() does
    not return while one is under way. 'capture' reads the context the box keeps
    per call thread, 'adopt' sets it on the feeder's."""

    def __init__(self, capture: Callable[[], Any] | None = None, adopt: Callable[[Any], None] | None = None) -> None:
        self.objects: dict[str, Any] = {}
        self.ids = itertools.count(1)
        self.lock = threading.Lock()
        self.capture = capture or (lambda: None)
        self.adopt = adopt or (lambda context: None)

    def _keep(self, obj: Any, stream: bool) -> Handle:
        with self.lock:
            lid = f"local:{next(self.ids)}"
            self.objects[lid] = obj
        return Handle(lid, stream)

    def export(self, value: Any) -> Any:
        """A method's return value, with generators and handle(obj) replaced by local Handles."""
        if inspect.isgenerator(value):
            return self._keep(_Feed(value), True)
        if isinstance(value, Kept):
            return self._keep(value.obj, False)
        if isinstance(value, list):
            return [self.export(v) for v in value]
        if isinstance(value, dict):
            return {k: self.export(v) for k, v in value.items()}
        return value

    def resolve(self, value: Any) -> Any:
        """Arguments, with this box's local Handles replaced by the objects they stand for."""
        return wire.walk(value, lambda h: self.objects.get(h.token, h))

    def next(self, lid: str, max_items: int) -> dict:
        """Wait until at least one item is ready (or the stream ends), then take
        everything queued, up to max_items."""
        feed = self.objects.get(lid)
        if not isinstance(feed, _Feed):
            raise Failed("that stream has ended or never existed", "unknown_handle")
        with feed.cond:
            if feed.thread is None:
                feed.thread = threading.Thread(target=self._run, args=(feed,), name=f"stream-{lid}", daemon=True)
                feed.thread.start()
            feed.pull = self.capture()
            feed.cond.notify_all()
            try:
                feed.cond.wait_for(lambda: (feed.items or feed.done or feed.closed) and not feed.borrowed)
            finally:
                feed.pull = None
            if feed.closed:                             # released under us (another thread): nothing more to read
                return {"items": [], "done": True}
            items = [feed.items.popleft() for _ in range(min(max(1, int(max_items)), len(feed.items)))]
            feed.cond.notify_all()                      # room for more
            if feed.items or not feed.done:
                return {"items": items, "done": False}
            if feed.error is not None and items:
                return {"items": items, "done": False}  # deliver what arrived first, fail on the next batch
            self.objects.pop(lid, None)
            if feed.error is not None:
                raise feed.error
            return {"items": items, "done": True}

    def release(self, lid: str) -> None:
        obj = self.objects.pop(lid, None)
        if not isinstance(obj, _Feed):
            close = getattr(obj, "close", None)
            if callable(close):
                close()
            return
        feed = obj
        if feed.thread is None:
            feed.gen.close()                            # never ran: nothing to wait for
            return
        with feed.cond:
            feed.closed = True
            feed.pull = self.capture()                  # the finally's SDK calls run under this call
            feed.cond.notify_all()
            busy = not feed.parked and not feed.done
            interrupt = feed.interrupt if busy else None
        if interrupt is not None:
            try:
                interrupt()                             # make the read it is in give up
            except Exception:  # noqa: BLE001 — best effort; the body ends when it next yields anyway
                pass
        with feed.cond:
            try:
                if not busy or interrupt is not None:   # it can finish now: wait for its finally
                    feed.cond.wait_for(lambda: feed.done)
            finally:
                feed.pull = None                        # else: it closes itself when the body next yields

    def borrow(self) -> None:
        """Called at the top of the box's transport. On a feeder thread: wait for a
        next() (or the release) to be in flight and run under its context; a
        closed stream's body is stopped here instead."""
        feed = getattr(_feeding, "feed", None)
        if feed is None:
            return
        with feed.cond:
            feed.parked = True
            try:
                feed.cond.wait_for(lambda: feed.pull is not None or feed.closed)
            finally:
                feed.parked = False
            if feed.closed and not feed.interrupted:
                feed.interrupted = True
                raise _Closed()
            feed.borrowed += 1
            context = feed.pull
        self.adopt(context)

    def unborrow(self) -> None:
        """The transport's call is over (called in its finally)."""
        feed = getattr(_feeding, "feed", None)
        if feed is None:
            return
        with feed.cond:
            feed.borrowed -= 1
            feed.cond.notify_all()

    def _run(self, feed: _Feed) -> None:
        """The feeder thread: run the generator into the queue until it ends or the stream is closed."""
        _feeding.feed = feed
        with feed.cond:                                 # the next() that started us is waiting by now:
            if feed.pull is not None:                   # the body starts out under its context (sdk.caller, sdk.context)
                self.adopt(feed.pull)
        try:
            while True:
                with feed.cond:
                    feed.parked = True
                    try:
                        feed.cond.wait_for(lambda: feed.closed or len(feed.items) < QUEUE)
                    finally:
                        feed.parked = False
                    if feed.closed:
                        break
                item = self.export(next(feed.gen))
                wire.pack(item)                         # can it cross? if not, that is the stream's error, in its turn
                with feed.cond:
                    feed.items.append(item)
                    feed.cond.notify_all()
        except StopIteration:
            pass
        except _Closed:
            pass
        except BaseException as e:  # noqa: BLE001 — the stream's error, delivered after its items
            feed.error = e
        feed.interrupted = True                         # the body is over; its finally's SDK calls go through
        try:
            feed.gen.close()                            # its finally runs here, on the thread that ran it
        except BaseException as e:  # noqa: BLE001
            if feed.error is None:
                feed.error = e
        with feed.cond:
            feed.done = True
            feed.cond.notify_all()


def prepare(box, module, msg: dict) -> None:
    """After loading: find the plugin class, check it provides exactly what its
    manifest says, and create it. Sets box.functions and box.instance."""
    if msg.get("mode", "plugin") == "script":
        box.functions, box.instance, box.policies = {}, None, {}
        return
    cls = getattr(module, msg["class_name"], None)
    if not (isinstance(cls, type) and issubclass(cls, Plugin)):
        raise Failed(f"{msg['entry']} has no Plugin class named {msg['class_name']}", "mismatch")
    box.functions = cls.methods()
    if sorted(box.functions) != sorted(msg.get("methods", [])):
        raise Failed(f"the code provides {sorted(box.functions)} but its manifest says "
                     f"{sorted(msg.get('methods', []))}; it was not loaded", "mismatch")
    box.policies = cls.policies()
    if sorted(box.policies) != sorted(msg.get("policies", [])):
        raise Failed(f"the code has policies for {sorted(box.policies)} but its manifest says "
                     f"{sorted(msg.get('policies', []))}; it was not loaded", "mismatch")
    box.instance = cls(msg.get("settings") or {})


def invoke(box, method: str, args: list, kwargs: dict, caller: str = "floor", tags: dict | None = None) -> Any:
    """Run one method with the SDK and return its result ready to cross (kept
    objects exported as Handles). 'box' has .mode, .module, .instance,
    .functions, .sdk and .owned. 'caller' and 'tags' are the chain's, for
    sdk.caller and sdk.context while this thread runs the method."""
    before = box.sdk._serve(caller, dict(tags or {}), {})
    try:
        return _invoke(box, method, args, kwargs)
    finally:
        box.sdk._serve(*before)


def _invoke(box, method: str, args: list, kwargs: dict) -> Any:
    if method == STREAM_NEXT:
        return box.owned.next(args[0].token, kwargs.get("max_items", 64))
    if method == RELEASE:
        return box.owned.release(args[0].token)
    args, kwargs = box.owned.resolve(args), box.owned.resolve(kwargs)
    if box.mode == "script":
        fn = getattr(box.module, method, None)
        if not callable(fn) or method.startswith("_"):
            raise Failed(f"the script has no function {method!r}", "unavailable")
        check_arguments(fn, [box.sdk, *args], kwargs, method)
        return box.owned.export(fn(box.sdk, *args, **kwargs))
    if method in ("on_load", "on_unload", "on_install", "on_uninstall"):
        return getattr(box.instance, method)(box.sdk)
    if method.startswith(POLICY):
        fn = box.policies.get(method[len(POLICY):])
        if fn is None:
            raise Failed(f"this plugin has no policy for {method[len(POLICY):]!r}", "unavailable")
        answer = fn(box.instance, box.sdk, *args)
        if not is_policy_answer(answer):
            raise Failed(f"the policy for {method[len(POLICY):]!r} answered {answer!r}; it must answer None (free), "
                         "sdk.ask(title, detail) or sdk.never(reason)", "invalid")
        return answer
    fn = box.functions.get(method)
    if fn is None:
        raise Failed(f"this plugin does not provide {method!r}", "unavailable")
    check_arguments(fn, [box.instance, box.sdk, *args], kwargs, method)
    return box.owned.export(fn(box.instance, box.sdk, *args, **kwargs))


def is_policy_answer(answer: Any) -> bool:
    """Is this what a policy may answer: None, or a dict as sdk.ask() / sdk.never()
    build them? The floor judges by the same rule (floor.policy.from_data);
    checking here too means a plugin hears about a bad answer where it was made."""
    if answer is None:
        return True
    if not isinstance(answer, dict):
        return False
    kind = answer.get("verdict")
    if kind == "never":
        return isinstance(answer.get("reason"), str) and bool(answer["reason"].strip())
    if kind == "ask":
        grant = answer.get("grant")
        if grant is not None and not (isinstance(grant, list) and grant and all(isinstance(g, str) and g for g in grant)):
            return False
        return (isinstance(answer.get("title"), str) and bool(answer["title"].strip())
                and isinstance(answer.get("detail", ""), str) and isinstance(answer.get("always", True), bool))
    return False


def check_arguments(fn, args: list, kwargs: dict, name: str) -> None:
    """Raise Failed('invalid_argument') if fn can't take these arguments, before calling it."""
    try:
        inspect.signature(fn).bind(*args, **kwargs)
    except TypeError as e:
        raise Failed(f"{name}: {e}", "invalid_argument") from None


# --- the process box's program -------------------------------------------------------

class Child:
    def __init__(self, rin, wout) -> None:
        self.rin, self.wout = rin, wout
        self.write_lock = threading.Lock()
        self.pending: dict[int, list] = {}           # request id -> [event, answer]
        self.ids = itertools.count(1)
        self.local = threading.local()               # .call: the call id this thread is serving
        self.closed = threading.Event()
        self.mode = "plugin"
        self.module = None
        self.instance: Plugin | None = None
        self.functions: dict[str, Any] = {}
        self.policies: dict[str, Any] = {}
        self.sdk: SDK | None = None
        self.owned = Owned(lambda: (getattr(self.local, "call", None), self.sdk.caller, self.sdk.context), self._adopt)

    def _adopt(self, lent: tuple) -> None:
        """A stream's feeder thread takes on its reader's call: its id, caller and
        tags (None: the reader is gone, and the body's last calls are the plugin's own)."""
        self.local.call, *who = lent or (None, "plugin", {})
        self.sdk._serve(*who)

    def send(self, message: dict) -> None:
        data = wire.pack(message)                    # may raise Failed (not crossable / too large)
        with self.write_lock:
            try:
                self.wout.write(data)
                self.wout.flush()
            except (OSError, ValueError):
                self.closed.set()
                raise Terminated() from None

    def transport(self, method: str, args: list, kwargs: dict) -> Any:
        """The SDK's way out: send a request, wait for its result."""
        if self.closed.is_set():
            raise Terminated()
        self.owned.borrow()                          # a stream's generator waits for its reader's next()
        rid = next(self.ids)
        slot = self.pending[rid] = [threading.Event(), None]
        try:
            self.send({"k": "request", "id": rid, "call": getattr(self.local, "call", None),
                       "tags": getattr(self.sdk._here, "scoped", {}), "method": method, "args": args, "kwargs": kwargs})
            slot[0].wait()
        finally:
            self.pending.pop(rid, None)
            self.owned.unborrow()
        answer = slot[1]
        if answer is None:
            raise Terminated()
        if answer.get("ok"):
            return answer.get("value")
        wire.raise_error(answer.get("error") or {})

    def run(self) -> None:
        try:
            start = wire.read(self.rin)
            if not start or start.get("k") != "start":
                return
            try:
                _apply_limits(start.get("memory_mb"))
                self.mode = start.get("mode", "plugin")
                self.module = loader.load(start["package"], start["root"], start["files"], start["entry"])
                self.sdk = SDK(start["name"], self.transport, start.get("available", []))
                prepare(self, self.module, start)
            except BaseException as e:  # noqa: BLE001 — report any load failure, then stop
                traceback.print_exc(file=sys.stderr)
                self.send({"k": "ready", "ok": False, "error": wire.error_of(e)})
                return
            self.send({"k": "ready", "ok": True, "methods": list(self.functions)})
            while True:
                message = wire.read(self.rin)
                if message is None:
                    break
                kind = message["k"]
                if kind == "call":
                    try:
                        threading.Thread(target=self.serve, args=(message,), daemon=True).start()
                    except RuntimeError:                     # out of threads (memory_mb): refuse this call, keep the rest
                        self.send({"k": "return", "id": message["id"], "ok": False, "error": {
                            "kind": "failed", "code": "busy", "retryable": True,
                            "message": "the plugin is running too many calls at once; try again"}})
                elif kind == "result":
                    slot = self.pending.get(message.get("id"))
                    if slot:
                        slot[1] = message
                        slot[0].set()
                elif kind == "table" and self.sdk is not None:
                    self.sdk.update(message.get("available", []))
        except (wire.ProtocolError, OSError, Terminated) as e:
            print(f"[box] stopping: {e}", file=sys.stderr)
        finally:
            self.closed.set()
            for slot in list(self.pending.values()):
                slot[0].set()                            # answer None: Terminated in the waiting thread

    def serve(self, msg: dict) -> None:
        self.local.call = msg["id"]
        try:
            answer = {"k": "return", "id": msg["id"], "ok": True,
                      "value": invoke(self, msg["method"], msg.get("args") or [], msg.get("kwargs") or {},
                                      msg.get("caller") or "floor", msg.get("tags"))}
            wire.pack(answer)                            # can it cross? if not, say so instead
        except Terminated:
            return
        except BaseException as e:  # noqa: BLE001 — every call gets an answer
            if not isinstance(e, Failed):
                traceback.print_exc(file=sys.stderr)
            answer = {"k": "return", "id": msg["id"], "ok": False, "error": wire.error_of(e)}
        try:
            self.send(answer)
        except Terminated:
            pass


def _apply_limits(memory_mb: int | None) -> None:
    """Ask the OS for a memory ceiling (Linux); never fail to start over it.
    Each call runs on its own thread, so keep a thread's reserved stack small
    (2 MB, not the usual 8): the ceiling counts reserved memory, not used."""
    try:
        threading.stack_size(THREAD_STACK)
    except (ValueError, RuntimeError) as e:
        print(f"[box] thread stack size not set: {e}", file=sys.stderr)
    if not memory_mb:
        return
    try:
        import resource
        soft, hard = resource.getrlimit(resource.RLIMIT_AS)
        want = memory_mb * 1024 * 1024
        if hard != resource.RLIM_INFINITY:
            want = min(want, hard)
        resource.setrlimit(resource.RLIMIT_AS, (want, hard))
    except (ImportError, ValueError, OSError) as e:
        print(f"[box] memory limit not applied: {e}", file=sys.stderr)


def _claim_wire():
    """Take private copies of stdin/stdout for the wire, then point fd 0 at
    /dev/null and fd 1 at stderr, so nothing printed — by Python, a C library
    or a child process — can reach the wire."""
    rin = os.fdopen(os.dup(0), "rb")
    wout = os.fdopen(os.dup(1), "wb")
    null = os.open(os.devnull, os.O_RDONLY)
    os.dup2(null, 0)
    os.close(null)
    os.dup2(2, 1)
    sys.stdin = open(os.devnull)
    sys.stdout = sys.stderr
    return rin, wout


def main() -> None:
    rin, wout = _claim_wire()
    Child(rin, wout).run()
