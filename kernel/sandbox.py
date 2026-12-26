"""The inside of a box: loading the code, running its methods, keeping objects.

Two users. A process box runs this module as its whole program: the kernel
starts 'python -I -c <boot>', which calls main(), and from then on the box
talks to the kernel only through the wire (kernel/wire.py, where the
messages are described) on private copies of stdin/stdout. Anything the plugin
or a library prints goes to stderr, which the kernel copies into its log. An
inline box (kernel/boxes.py) uses prepare(), invoke() and Owned from here
directly, so both kinds load and run code the same way.
"""
from __future__ import annotations

import contextlib
import inspect
import io
import itertools
import os
import signal
import sys
import threading
import traceback
import types
from typing import Any, Callable

from kernel import loader, wire
from kernel.plugin import Plugin
from kernel.sdk import SDK, Failed, Handle, Kept, Terminated, _feeding

# Methods the kernel calls on a box for streams and handles (never plugin methods:
# those always look like 'capability.method').
STREAM_NEXT = "__stream_next__"
RELEASE = "__release__"
OWN = "own:"                   # "own:_poll" runs the plugin's own method _poll: a thread it started, or a timer's tick
POLICY = "policy:"             # "policy:notes.delete" runs the plugin's @policy for notes.delete with one request
PRINTED = "__printed__"        # what a script has printed so far: asked just before it is stopped at its time limit
OBSERVE = "observe:"           # "observe:heard" runs the plugin's @observe method 'heard' with one event
THREAD_STACK = 2 * 1024 * 1024    # bytes of stack reserved for each call's thread
PRINTED_CAP = 1024 * 1024         # characters kept of what a script prints: the last ones
PRINTED_TAIL = 2000               # ... and of what it had printed when it failed or was stopped, added to the error


class _Feed:
    """One open stream: its generator, run one step at a time by whoever reads it."""

    def __init__(self, gen) -> None:
        self.gen = gen
        self.lock = threading.Lock()
        self.running = False               # a read (or the close) is in the body now
        self.closed = False                # the reader let go; if a read is in the body, that read closes it
        self.scoped: dict = {}             # the sdk.scope() blocks the body has open across its yields
        self.hooks: list[Callable[[], None]] = []   # what when_closed() registered: each makes a busy body give up


class Owned:
    """Objects a box keeps and hands out by reference: streams (a method that
    yields) and handle(obj). Other plugins see a Handle; the kernel swaps it for
    this box's local id ('local:N') when the Handle comes back here.

    A stream's generator runs only while its reader asks: next() resumes it on
    the reader's own call thread and hands over the one item it yields, and
    the body rests at that yield until the next read. So nothing runs ahead,
    the body's SDK calls are the reader's (its chain, its clocks), and closing
    a resting stream runs its finally there and then. Closing one whose body
    is busy (from another thread) calls its when_closed hooks, and the read
    that is in the body closes it when the body next yields. 'here' is the
    SDK's per-thread state, so the body keeps its open sdk.scope() blocks
    (the kernel's own streams have no SDK; any per-thread object will do)."""

    def __init__(self) -> None:
        self.objects: dict[str, Any] = {}
        self.ids = itertools.count(1)
        self.lock = threading.Lock()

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

    def next(self, lid: str, here: Any = _feeding) -> dict:
        """Run the stream's body to its next yield, on this thread: {items: [that item], done}."""
        feed = self.objects.get(lid)
        if not isinstance(feed, _Feed):
            raise Failed("that stream has ended or never existed", "unknown_handle")
        with feed.lock:
            if feed.closed:                             # closed just now, from another thread
                raise Failed("that stream has ended or never existed", "unknown_handle")
            if feed.running:
                raise Failed("that stream is in use: an earlier read of it is still under way", "in_use", True)
            feed.running = True
        before, _feeding.feed, here.scoped = getattr(_feeding, "feed", None), feed, feed.scoped
        item, over = None, True
        try:
            item = self.export(next(feed.gen))
            wire.pack(item)                             # can it cross? if not, that is the stream's error
            over = False
        except StopIteration:
            pass
        except Exception:
            if not feed.closed:                         # closed meanwhile: what its interrupted wait raised is nobody's news
                raise
        finally:
            feed.scoped, _feeding.feed = here.scoped, before
            with feed.lock:
                over = feed.running = over or feed.closed
            if over:                                    # ended, failed, or let go of meanwhile: its finally runs here
                self.objects.pop(lid, None)
                feed.gen.close()
        return {"items": [] if over else [item], "done": over}

    def release(self, lid: str, here: Any = _feeding) -> None:
        obj = self.objects.pop(lid, None)
        if not isinstance(obj, _Feed):
            close = getattr(obj, "close", None)
            if callable(close):
                close()
            return
        with obj.lock:
            obj.closed = True
            resting, obj.running, hooks = not obj.running, True, list(obj.hooks)
        if resting:
            here.scoped = obj.scoped
            obj.gen.close()                             # its finally runs here, under this call
            return
        for hook in hooks:                              # a read is in the body: it closes the stream when the body yields
            with contextlib.suppress(Exception):            # best effort
                hook()                                  # make the wait or the read it is in give up


def prepare(box, module, msg: dict) -> None:
    """After loading: find the plugin class, check it provides exactly what its
    manifest says, and create it. Sets box.functions and box.instance."""
    if msg.get("mode", "plugin") == "script":
        box.functions, box.instance, box.policies, box.observers = {}, None, {}, {}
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
    box.observers = cls.observers()
    box.instance = cls(msg.get("settings") or {})


def invoke(box, method: str, args: list, kwargs: dict, caller: str = "kernel", tags: dict | None = None) -> Any:
    """Run one method with the SDK and return its result ready to cross (kept
    objects exported as Handles). 'box' has .mode, .module, .instance,
    .functions, .sdk and .owned. 'caller' and 'tags' are the chain's, for
    sdk.caller and sdk.context while this thread runs the method."""
    before = box.sdk._serve(caller, dict(tags or {}), {})
    feed, _feeding.feed = getattr(_feeding, "feed", None), None    # a call made from a stream's body is not that body
    try:
        return _invoke(box, method, args, kwargs)
    finally:
        _feeding.feed = feed
        box.sdk._serve(*before)


def _invoke(box, method: str, args: list, kwargs: dict) -> Any:
    if method == STREAM_NEXT:
        return box.owned.next(args[0].token, box.sdk._here)
    if method == RELEASE:
        return box.owned.release(args[0].token, box.sdk._here)
    if method == PRINTED:
        return sys.stdout.getvalue()[-PRINTED_TAIL:] if isinstance(sys.stdout, io.StringIO) else ""
    args, kwargs = box.owned.resolve(args), box.owned.resolve(kwargs)
    if method.startswith(OWN):                           # any method of the plugin's own (in a script: any function)
        fn = getattr(box.instance or box.module, method[len(OWN):], None)
        if not callable(fn):
            raise Failed(f"there is no method {method[len(OWN):]!r} here to run (threads and timers run your own)", "unavailable")
        check_arguments(fn, [box.sdk, *args], kwargs, method[len(OWN):])
        return box.owned.export(fn(box.sdk, *args, **kwargs))
    if box.mode == "script":
        fn = getattr(box.module, method, None)
        if not callable(fn) or method.startswith("_"):
            raise Failed(f"the script has no function {method!r}", "unavailable")
        check_arguments(fn, [box.sdk, *args], kwargs, method)
        sys.stdout = printed = io.StringIO()             # what a script prints comes back with its value
        try:
            value = fn(box.sdk, *args, **kwargs)
        except Exception as e:
            if printed.getvalue():                       # it failed: the end of what it had printed goes with the error
                e.args = (f"{e}\nprinted before the error:\n{printed.getvalue()[-PRINTED_TAIL:]}",)
            raise
        finally:
            sys.stdout = sys.stderr
        return box.owned.export({"value": value, "printed": printed.getvalue()[-PRINTED_CAP:]})
    if method in ("on_load", "on_unload", "on_install", "on_uninstall"):
        return getattr(box.instance, method)(box.sdk, **kwargs)
    if method.startswith(OBSERVE) and method[len(OBSERVE):] in box.observers:
        box.observers[method[len(OBSERVE):]](box.instance, box.sdk, *args)
        return None                                  # what an observer answers is ignored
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
    build them? The kernel judges by the same rule (kernel.security.from_data);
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


def signature(fn) -> inspect.Signature:
    """inspect.signature(fn), read once per function (and once more for its bound methods): it is slow, and every
    call binds its arguments to one. Kept on the function itself, not in a table: a signature can hold its module
    (a default, an annotation), so a table would keep an unloaded plugin alive."""
    bound = isinstance(fn, types.MethodType)
    func = fn.__func__ if bound else fn
    if not isinstance(func, types.FunctionType):         # a builtin, a class, a callable object: read each time
        return inspect.signature(fn)
    kept = func.__dict__.setdefault("_kernel_signatures", {})
    if bound not in kept:
        kept[bound] = inspect.signature(fn)
    return kept[bound]


def check_arguments(fn, args: list, kwargs: dict, name: str) -> None:
    """Raise Failed('invalid_argument') if fn can't take these arguments, before calling it."""
    try:
        signature(fn).bind(*args, **kwargs)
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
        self.observers: dict[str, Any] = {}
        self.sdk: SDK | None = None
        self.owned = Owned()

    def send(self, message: dict | bytes) -> None:
        data = message if isinstance(message, bytes) else wire.pack(message)   # may raise Failed (not crossable / too large)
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
        rid = next(self.ids)
        slot = self.pending[rid] = [threading.Event(), None]
        try:
            self.send({"k": "request", "id": rid, "call": getattr(self.local, "call", None),
                       "tags": getattr(self.sdk._here, "scoped", {}), "method": method, "args": args, "kwargs": kwargs})
            slot[0].wait()
        finally:
            self.pending.pop(rid, None)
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
                self.sdk = SDK(start["name"], self.transport)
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
                elif kind == "setting" and self.instance is not None:
                    try:
                        self.instance.settings[message["key"]] = message["value"]
                    except Exception as e:  # noqa: BLE001 — a plugin that replaced its dict: its copy is stale, no more
                        print(f"[box] self.settings did not follow the new {message['key']!r}: {e}", file=sys.stderr)
        except (wire.ProtocolError, OSError, Terminated) as e:
            print(f"[box] stopping: {e}", file=sys.stderr)
        finally:
            self.closed.set()
            for slot in list(self.pending.values()):
                slot[0].set()                            # answer None: Terminated in the waiting thread

    def serve(self, msg: dict) -> None:
        self.local.call = msg["id"]
        try:
            answer = wire.pack({"k": "return", "id": msg["id"], "ok": True,     # if it can't cross, say so instead
                                "value": invoke(self, msg["method"], msg.get("args") or [], msg.get("kwargs") or {},
                                                msg.get("caller") or "kernel", msg.get("tags"))})
        except Terminated:
            return
        except BaseException as e:  # noqa: BLE001 — every call gets an answer
            if not isinstance(e, Failed):
                traceback.print_exc(file=sys.stderr)
            answer = wire.pack({"k": "return", "id": msg["id"], "ok": False, "error": wire.error_of(e)})
        with contextlib.suppress(Terminated):
            self.send(answer)


def _apply_limits(memory_mb: int | None) -> None:
    """Ask the OS for a memory ceiling (Linux); never fail to start over it.
    Each call runs on its own thread, so keep a thread's reserved stack small
    (2 MB, not the usual 8): the ceiling counts reserved memory, not used."""
    try:
        threading.stack_size(THREAD_STACK)
    except (ValueError, RuntimeError) as e:
        print(f"[box] thread stack size not set: {e}", file=sys.stderr)
    if not memory_mb or sys.platform != "linux":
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
    signal.signal(signal.SIGINT, signal.SIG_IGN)     # a Ctrl-C at the terminal is the kernel's to handle; it stops the box
    rin, wout = _claim_wire()
    Child(rin, wout).run()
