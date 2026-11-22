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

import inspect
import itertools
import os
import sys
import threading
import traceback
from typing import Any

from secondbrain import loader, wire
from secondbrain.plugin import Plugin
from secondbrain.sdk import SDK, Failed, Handle, Kept, Terminated

# Methods the floor calls on a box for streams and handles (never plugin methods:
# those always look like 'capability.method').
STREAM_NEXT = "__stream_next__"
RELEASE = "__release__"
MODE = "mode:"                 # "mode:careful" runs the plugin's approval mode 'careful'
DIALOG = "dialog:"             # runs the plugin's @dialog method with one dialog
POLICY = "policy:"             # "policy:notes.delete" runs the plugin's @policy for notes.delete with one request
THREAD_STACK = 2 * 1024 * 1024    # bytes of stack reserved for each call's thread


class Owned:
    """Objects a box keeps and hands out by reference: streams (a method that
    yields) and handle(obj). Other plugins see a Handle; the floor swaps it for
    this box's local id ('local:N') when the Handle comes back here."""

    def __init__(self) -> None:
        self.objects: dict[str, Any] = {}
        self.errors: dict[str, BaseException] = {}     # a stream's error, held until its items are read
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
            return self._keep(value, True)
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
        if lid in self.errors:
            raise self.errors.pop(lid)
        gen = self.objects.get(lid)
        if gen is None or not inspect.isgenerator(gen):
            raise Failed("that stream has ended or never existed", "unknown_handle")
        items = []
        try:
            for _ in range(max(1, int(max_items))):
                items.append(self.export(next(gen)))
        except StopIteration:
            self.objects.pop(lid, None)
            return {"items": items, "done": True}
        except BaseException as e:
            self.objects.pop(lid, None)
            if not items:
                raise
            self.errors[lid] = e                        # deliver what arrived first, fail on the next batch
        return {"items": items, "done": False}

    def release(self, lid: str) -> None:
        self.errors.pop(lid, None)
        obj = self.objects.pop(lid, None)
        close = getattr(obj, "close", None)
        if callable(close):
            close()                                     # a generator's finally runs here


def prepare(box, module, msg: dict) -> None:
    """After loading: find the plugin class, check it provides exactly what its
    manifest says, and create it. Sets box.functions and box.instance."""
    if msg.get("mode", "plugin") == "script":
        box.functions, box.instance, box.modes, box.dialog, box.policies = {}, None, {}, None, {}
        return
    cls = getattr(module, msg["class_name"], None)
    if not (isinstance(cls, type) and issubclass(cls, Plugin)):
        raise Failed(f"{msg['entry']} has no Plugin class named {msg['class_name']}", "mismatch")
    box.functions = cls.methods()
    if sorted(box.functions) != sorted(msg.get("methods", [])):
        raise Failed(f"the code provides {sorted(box.functions)} but its manifest says "
                     f"{sorted(msg.get('methods', []))}; it was not loaded", "mismatch")
    box.modes = cls.approval_modes()
    if sorted(box.modes) != sorted(msg.get("modes", [])):
        raise Failed(f"the code offers approval modes {sorted(box.modes)} but its manifest says "
                     f"{sorted(msg.get('modes', []))}; it was not loaded", "mismatch")
    box.dialog = cls.dialog_method()
    if (box.dialog.__name__ if box.dialog else "") != msg.get("dialog", ""):
        raise Failed("the code's @dialog method is not the one its manifest says; it was not loaded", "mismatch")
    box.policies = cls.policies()
    if sorted(box.policies) != sorted(msg.get("policies", [])):
        raise Failed(f"the code has policies for {sorted(box.policies)} but its manifest says "
                     f"{sorted(msg.get('policies', []))}; it was not loaded", "mismatch")
    box.instance = cls(msg.get("settings") or {})


def invoke(box, method: str, args: list, kwargs: dict) -> Any:
    """Run one method with the SDK and return its result ready to cross (kept
    objects exported as Handles). 'box' has .mode, .module, .instance,
    .functions, .sdk and .owned."""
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
    if method in ("on_load", "on_unload"):
        return getattr(box.instance, method)(box.sdk)
    if method == DIALOG:
        if box.dialog is None:
            raise Failed("this plugin cannot put dialogs to a person", "unavailable")
        return box.dialog(box.instance, box.sdk, *args)
    if method.startswith(MODE):
        fn = box.modes.get(method[len(MODE):])
        if fn is None:
            raise Failed(f"this plugin offers no approval mode {method[len(MODE):]!r}", "unavailable")
        answer = fn(box.instance, box.sdk, *args)
        if answer not in (True, False, None):
            raise Failed(f"approval mode {method[len(MODE):]!r} answered {answer!r}; "
                         "it must answer True, False or None", "invalid")
        return answer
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
        self.modes: dict[str, Any] = {}
        self.dialog = None
        self.policies: dict[str, Any] = {}
        self.sdk: SDK | None = None
        self.owned = Owned()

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
        rid = next(self.ids)
        slot = self.pending[rid] = [threading.Event(), None]
        try:
            self.send({"k": "request", "id": rid, "call": getattr(self.local, "call", None),
                       "method": method, "args": args, "kwargs": kwargs})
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
                      "value": invoke(self, msg["method"], msg.get("args") or [], msg.get("kwargs") or {})}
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
