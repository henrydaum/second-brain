"""Boxes, from the kernel's side: start one, call into it, stop it.

A box runs one plugin (or one script run) with an SDK; every SDK call it makes
comes back to the dispatcher (kernel/dispatch.py). A ProcessBox is a child
process (python -I) on the wire: a crash or a runaway loop stays inside it, but
it is NOT a security wall (same user). An InlineBox is the same loader and SDK
in the kernel's process, only for code that ships with the app: inline means
trusted. open_plugin() picks the kind; run_script() always uses a process.
Timeouts count everything a call does, except waiting for the person.
"""
from __future__ import annotations

import collections
import contextlib
import contextvars
import hashlib
import itertools
import logging
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

from kernel import paths, security, validator
from kernel.syscalls import config
from kernel.dispatch import Dispatcher
from kernel.security import Cancel, Chain
from kernel import loader, wire
from kernel.sandbox import OWN, PRINTED, Owned, invoke, prepare
from kernel.manifest import Manifest, read_script
from kernel.sdk import SDK, Denied, Failed, Terminated

logger = logging.getLogger("kernel.boxes")

START_TIMEOUT = 60.0       # seconds to import the code and answer 'ready'
LOAD_TIMEOUT = 60.0        # seconds on_load may run — or the plugin's own 'timeout', when that is longer...
LOAD_TIMEOUT_MAX = 600.0   # ...up to this: a hanging on_load holds up every other load, and shutdown
STOP_GRACE = 5.0           # seconds for calls in flight to finish, then for on_unload, then to exit
TIMEOUT_GRACE = 2.0        # seconds a call over its time limit gets to end once its waits are cancelled
MEMORY_MB = 4096           # memory ceiling for a process box (Linux)
MAX_REQUESTS = 64          # requests one process box may have waiting on the kernel at once
MAX_CALLS = 128            # calls one box may be running at once; more are refused as 'busy'
ENV_KEEP = ("PATH", "HOME", "LANG", "LC_ALL", "LC_CTYPE",                 # nothing else is passed on
            "SYSTEMROOT", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "PATHEXT", "COMSPEC", "WINDIR")   # Windows

def boot() -> str:
    """The child's first line: the box side of the kernel and nothing else of it (the package's path is emptied)."""
    here = str(paths.ROOT_DIR)
    return (f"import sys; sys.path.insert(0, {here!r}); import kernel.sandbox as b; sys.path.remove({here!r}); "
            "sys.modules['kernel'].__path__ = []; b.main()")


_numbers = itertools.count(1)
_naming = threading.Lock()          # naming a script's box and enlisting it are one step (two runs of one script at once)


class Box:
    """What every box has. 'name' is the plugin's name, or 'script:<stem>';
    'key' ('<tree>:<name>') is who it is to the security policy."""
    where = ""

    def __init__(self, name: str, dispatcher: Dispatcher, *, mode: str = "plugin", tree: str = "",
                 root: Path, files: dict[str, str], entry: str, class_name: str = "",
                 methods: tuple[str, ...] = (), provides: tuple[str, ...] = (),
                 grants: tuple[str, ...] = (), settings: dict | None = None,
                 declared: dict | None = None, report: validator.Report | None = None) -> None:
        self.name, self.dispatcher, self.mode, self.tree = name, dispatcher, mode, tree or "elsewhere"
        self.key = f"{self.tree}:{name}"
        self.report = report                          # what the validator saw: decides whether its code may run freely
        self.manifest: Manifest | None = None          # a plugin's manifest: its methods' parameters and docs
        self.root, self.files, self.entry, self.class_name = root, files, entry, class_name
        self.methods, self.provides, self.grants = tuple(methods), tuple(provides), tuple(grants)
        self.settings = settings or {}
        self.declared = declared or {}            # the settings the plugin declares
        self.package = f"{loader.PREFIX}{re.sub(r'[^a-z0-9_]', '_', name)}_{next(_numbers)}"
        self.dead = False
        self.loading = False                         # in on_install / on_load: its threads are its own work (threads.py)
        self.timeout: float | None = None            # how long one call may run; a plugin's manifest sets it
        self.why = ""                                    # why it stopped, for error messages
        self.log = logging.getLogger(f"box.{name.replace(':', '.')}")
        self._busy = 0
        self._idle = threading.Condition()
        self.calls: dict = {}                             # the calls in flight into it: stop() cancels their waits

    # --- the interface ------------------------------------------------------------
    def start(self) -> None:
        raise NotImplementedError

    def call(self, method: str, args: list | None = None, kwargs: dict | None = None,
             chain: Chain | None = None, timeout: float | None = None, waited: bool = True, plain: bool = False) -> Any:
        """Run one method in the box. Raises Failed / Denied as the box does.
        waited=False: a thread of the plugin's own (sdk.threading) — no call in flight that stop() waits for.
        plain=True: the arguments are already plain copies nobody else holds (dispatch, from another box)."""
        if self.dead:
            raise Failed(f"'{self.name}' is not running", "box_exited")
        chain = chain or Chain()
        kernel_call = method.startswith("__")             # the kernel's own stream/release calls
        args, kwargs = list(args or []), dict(kwargs or {})
        who = self.name if method.startswith(OWN) else chain.caller    # a thread or a tick: the handles are the plugin's own
        if not kernel_call:
            h = self.dispatcher.handles
            args, kwargs = h.localize(self, args, who), h.localize(self, kwargs, who)
        with self._idle:
            if waited and not kernel_call and self._busy >= MAX_CALLS:
                raise Failed(f"'{self.name}' is already running {MAX_CALLS} calls; try again", "busy", True)
            self._busy += waited
        try:
            value = self._call(method, args, kwargs, chain, timeout, plain)
        finally:
            with self._idle:
                self._busy -= waited
                self._idle.notify_all()
        return value if kernel_call else self.dispatcher.handles.export(self, value, who)

    def stop(self, unload: bool = True) -> None:
        """Hide its capabilities, let calls in flight finish, run on_unload
        (unless 'unload' is False, e.g. when on_load itself failed), end it.
        The calls in flight are cancelled first: a command or question they wait in ends now."""
        self.dispatcher.withdraw(self)
        for state in list(self.calls.values()):
            state.event.set()
        self.dispatcher.handles.wake()
        self.dispatcher.handles.end(self, STOP_GRACE)    # its open streams: or a read waiting in one would hold the stop up
        with self._idle:
            self._idle.wait_for(lambda: self._busy == 0, STOP_GRACE)
        if unload and not self.dead and self.mode == "plugin":
            try:
                self.call("on_unload", timeout=STOP_GRACE)
            except Failed as e:
                self.log.warning("on_unload: %s", e)
        self._end()
        self.dead = True
        self.dispatcher.forget(self)

    def setting(self, key: str, value: Any, hook: bool = True) -> None:
        """One of the plugin's settings was written: its self.settings follows, without a reload, and
        its @observe("settings") hears of it ('hook' is False for the plugin's own write: it knows).
        The write stands whatever happens here (a value too big to send, a plugin that replaced its dict)."""
        try:
            self._setting(key, value)
        except Exception as e:  # noqa: BLE001
            self.log.warning("self.settings did not follow the new '%s': %s", key, e)
        if hook and not self.dead:
            self.dispatcher.observers.tell("settings", {"setting": key, "value": value}, only=self)

    def _enter(self, chain: Chain) -> Chain:
        """The chain of a call into this box: one link longer."""
        return chain.push(self.name)

    def abort(self, why: str) -> None:
        """Give up on it at once, calls in flight included (the app is stopping
        and its on_load hangs): a process box is killed, an inline box's callers
        are let go. stop() still does the tidying."""
        raise NotImplementedError

    # --- what each kind supplies ------------------------------------------------------
    def _call(self, method: str, args: list, kwargs: dict, chain: Chain, timeout: float | None, plain: bool) -> Any:
        raise NotImplementedError

    def _end(self) -> None:
        raise NotImplementedError

    def _start_message(self) -> dict:
        return {"k": "start", "mode": self.mode, "name": self.name,       # a script's files are the package 'scripts'
                "package": "scripts" if self.mode == "script" else self.package,
                "root": str(self.root), "files": self.files, "entry": self.entry,
                "class_name": self.class_name, "methods": list(self.methods), "settings": self.settings,
                "policies": [p.method for p in self.manifest.policies] if self.manifest else []}


# --- process boxes -------------------------------------------------------------

class _Call(Cancel):
    """One call in flight into a box, with a clock that stops while the user is
    being asked something (see Chain.clocks); a Cancel too, set when the box stops."""

    def __init__(self, chain: Chain) -> None:
        super().__init__()
        self.chain = chain
        self.done = threading.Event()
        self.answer: dict | None = None
        self.started = time.monotonic()
        self.paused = 0.0
        self.pausing = 0
        self.pause_began = 0.0
        self.lock = threading.Lock()

    def pause(self) -> None:
        with self.lock:
            if self.pausing == 0:
                self.pause_began = time.monotonic()
            self.pausing += 1

    def resume(self) -> None:
        with self.lock:
            self.pausing -= 1
            if self.pausing == 0:
                self.paused += time.monotonic() - self.pause_began

    def running_time(self) -> float:
        with self.lock:
            extra = time.monotonic() - self.pause_began if self.pausing else 0.0
            return time.monotonic() - self.started - self.paused - extra


class ProcessBox(Box):
    where = "process"

    def __init__(self, *a, memory_mb: int | None = MEMORY_MB, **kw) -> None:
        super().__init__(*a, **kw)
        self.memory_mb = memory_mb
        self.proc: subprocess.Popen | None = None
        self.ids = itertools.count(1)
        self.write_lock = threading.Lock()
        self.ready = threading.Event()
        self.ready_answer: dict | None = None
        self.threads: list[threading.Thread] = []
        self.requests = threading.BoundedSemaphore(MAX_REQUESTS)
        self.stderr_tail: collections.deque[str] = collections.deque(maxlen=10)
        self.cwd = paths.TEMP / "boxes" / self.package

    def start(self) -> None:
        self.cwd.mkdir(parents=True, exist_ok=True)
        env = {k: os.environ[k] for k in ENV_KEEP if k in os.environ}
        env["TMPDIR"] = str(self.cwd)
        env["MALLOC_ARENA_MAX"] = "2"                    # one malloc arena per thread would eat the memory ceiling
        self.proc = subprocess.Popen([sys.executable, "-I", "-X", "utf8", "-c", boot(), "box"], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=self.cwd, env=env)
        if self.why:                                     # aborted before there was a process to kill (KI-78)
            self.proc.kill()
        for target in (self._read, self._drain_stderr):
            t = threading.Thread(target=target, name=f"{self.package}-{target.__name__}", daemon=True)
            t.start()
            self.threads.append(t)
        self._send({**self._start_message(), "memory_mb": self.memory_mb})
        if not self.ready.wait(START_TIMEOUT):
            self.why = f"it did not start within {START_TIMEOUT:.0f}s"
            self._end()
            raise Failed(f"'{self.name}' {self.why}", "timeout")
        answer = self.ready_answer or {}
        if not answer.get("ok"):
            self._end(quick=True)
            err = answer.get("error") or {"kind": "failed", "message": self._stopped(), "code": "box_exited"}
            wire.raise_error({**err, "message": f"'{self.name}' could not start: {err.get('message')}"})

    def _call(self, method, args, kwargs, chain, timeout, plain=False):
        cid = next(self.ids)
        state = self.calls[cid] = _Call(self._enter(chain))
        state.chain = state.chain.timed(state)
        try:
            self._send({"k": "call", "id": cid, "caller": chain.caller, "tags": dict(chain.tags),
                        "method": method, "args": args, "kwargs": kwargs})
            cut = None                                   # when it ran out of time and what it waits in was cancelled
            while not state.done.wait(0.05):
                if self.mode == "script" and state.chain.cancelled:    # a script's process is its run alone: end it
                    self._kill()
                    raise Failed(f"{self.name}: stopped, because the work that ran it was cancelled", "cancelled")
                if timeout is not None and cut is None and self.mode != "script" and state.running_time() > timeout:
                    self.log.warning("%s ran longer than %.0fs; cancelling what it waits in", method, timeout)
                    state.event.set()                    # a command or question ends; only a call that runs on is killed
                    self.dispatcher.handles.wake()
                    cut = time.monotonic()
                elif timeout is not None and state.running_time() > timeout and (cut is None or time.monotonic() - cut > TIMEOUT_GRACE):
                    self.why = f"{method} ran longer than {timeout:.0f}s, so the box was stopped"
                    self.log.error("%s", self.why)
                    printed = self._printed() if self.mode == "script" else ""
                    self._kill()
                    raise Failed(f"{self.name}: {self.why}{printed}", "timeout")
        finally:
            self.calls.pop(cid, None)
        answer = state.answer or {}
        if cut is not None:                              # over its time, however it ended: the limit holds; the box lives
            raise Failed(f"{self.name}: {method} ran longer than {timeout:.0f}s and was cancelled", "timeout")
        if answer.get("ok"):
            self.stderr_tail.clear()                     # keep crash reports about what came after
            return answer.get("value")
        wire.raise_error(answer.get("error") or {"kind": "failed", "message": self._stopped(), "code": "box_exited"})

    def _printed(self) -> str:
        """The end of what a script had printed, for the error that says it was stopped; "" if it does not answer."""
        cid = next(self.ids)
        state = self.calls[cid] = _Call(Chain())
        with contextlib.suppress(Failed):
            self._send({"k": "call", "id": cid, "method": PRINTED})
            state.done.wait(1.0)
        self.calls.pop(cid, None)
        text = (state.answer or {}).get("value")
        return f"\nprinted before it was stopped:\n{text}" if text else ""

    def _setting(self, key: str, value: Any) -> None:
        if not self.dead and self.ready.is_set():
            self._send({"k": "setting", "key": key, "value": value})

    def abort(self, why: str) -> None:
        self.why = why
        self._kill()

    # --- internals ------------------------------------------------------------
    def _send(self, message: dict | bytes) -> None:
        data = message if isinstance(message, bytes) else wire.pack(message)
        with self.write_lock:
            try:
                self.proc.stdin.write(data)
                self.proc.stdin.flush()
            except (OSError, ValueError):
                self._died()
                raise Failed(self._stopped(), "box_exited") from None

    def _read(self) -> None:
        try:
            while True:
                message = wire.read(self.proc.stdout)
                if message is None:
                    break
                kind = message["k"]
                if kind == "return":
                    state = self.calls.get(message.get("id"))
                    if state:
                        state.answer = message
                        state.done.set()
                elif kind == "request":
                    if self.requests.acquire(blocking=False):
                        threading.Thread(target=self._serve, args=(message,), daemon=True).start()
                    else:
                        self._answer(message, {"kind": "failed", "code": "busy", "retryable": True, "message":
                                               f"more than {MAX_REQUESTS} requests are already waiting; try again"})
                elif kind == "ready":
                    self.ready_answer = message
                    self.ready.set()
                else:
                    raise wire.ProtocolError(f"unexpected message kind {kind!r}")
        except (wire.ProtocolError, Failed, TypeError, KeyError, AttributeError) as e:
            self.why = f"it sent something that is not a valid message ({type(e).__name__}: {e})"
            self.log.error("%s; stopping it", self.why)
            self._kill()
        except (OSError, ValueError):
            pass
        self._died()

    def _serve(self, msg: dict) -> None:
        """Answer one request from the box, through the dispatcher."""
        try:
            state = self.calls.get(msg.get("call"))
            chain = state.chain if state else self._enter(Chain("plugin"))
            try:
                chain = chain.tagged(msg.get("tags"))     # what sdk.scope() put on this call
                value = self.dispatcher.dispatch(chain, str(msg.get("method")), list(msg.get("args") or []),
                                                 dict(msg.get("kwargs") or {}))
                answer = wire.pack({"k": "result", "id": msg.get("id"), "ok": True, "value": value})   # or say why not
            except BaseException as e:  # noqa: BLE001 — every request gets exactly one answer
                if not isinstance(e, Failed):
                    logger.exception("request %s from %s failed", msg.get("method"), self.name)
                answer = wire.pack({"k": "result", "id": msg.get("id"), "ok": False, "error": wire.error_of(e)})
            self._answer(msg, answer=answer)
        finally:
            self.requests.release()

    def _answer(self, msg: dict, error: dict | None = None, answer: bytes | None = None) -> None:
        with contextlib.suppress(Failed):  # the box is gone; nobody to tell
            self._send(answer or {"k": "result", "id": msg.get("id"), "ok": False, "error": error})

    def _drain_stderr(self) -> None:
        for raw in iter(self.proc.stderr.readline, b""):
            line = raw.decode("utf-8", "replace").rstrip()
            self.stderr_tail.append(line)
            self.log.info("%s", line)

    def _stopped(self) -> str:
        """Why the box is gone, as well as we know: for error messages."""
        code = self.proc.poll() if self.proc else None
        why = self.why or (f"it exited with code {code}" if code is not None else "it stopped")
        tail = [l for l in self.stderr_tail if l.strip()][-3:]
        return f"'{self.name}' is not running: {why}" + (f"; its last output: {' | '.join(tail)}" if tail else "")

    def _died(self) -> None:
        if self.dead:
            return
        self.dead = True
        self.ready.set()
        self.dispatcher.withdraw(self)                   # callers now get 'unavailable'
        time.sleep(0.05)                                 # let stderr's last lines arrive
        message = self._stopped()
        for state in list(self.calls.values()):
            state.answer = {"ok": False, "error": {"kind": "failed", "message": message, "code": "box_exited"}}
            state.done.set()
        if self.proc is not None:
            self.proc.poll()                             # reap if it has exited
        self.dispatcher.died(self)
        self.dispatcher.handles.drop(self)               # the streams it was reading are closed, as when it stops

    def _kill(self) -> None:
        self.dispatcher.withdraw(self)                   # new callers hear 'unavailable' at once
        if self.proc and self.proc.poll() is None:
            self.proc.kill()

    def _end(self, quick: bool = False) -> None:
        """Close the wire, give the process a moment to exit, then kill; always reap."""
        if self.proc is not None:
            with contextlib.suppress(OSError):
                self.proc.stdin.close()
            try:
                self.proc.wait(0.5 if quick else STOP_GRACE)
            except subprocess.TimeoutExpired:
                self.log.warning("did not exit; killing it")
                self.proc.kill()
                self.proc.wait()
            for t in self.threads:
                t.join(2)
            for stream in (self.proc.stdout, self.proc.stderr):
                with contextlib.suppress(OSError):
                    stream.close()
        self._died()
        shutil.rmtree(self.cwd, ignore_errors=True)


# --- inline boxes --------------------------------------------------------------

_current: contextvars.ContextVar[Chain | None] = contextvars.ContextVar("box_chain", default=None)


class InlineBox(Box):
    where = "inline"

    def start(self) -> None:
        self.owned = Owned()
        try:
            self.module = loader.load(self.package, self.root, self.files, self.entry)
            self.sdk = SDK(self.name, self._transport)
            prepare(self, self.module, {**self._start_message(), "settings": wire.roundtrip(self.settings)})
        except BaseException as e:
            loader.unload(self.package)
            if isinstance(e, Failed):
                raise
            self.log.exception("could not start")
            raise Failed(f"'{self.name}' could not start: {type(e).__name__}: {e}", "error") from e

    def _call(self, method, args, kwargs, chain, timeout, plain=False):
        clock = _Call(self._enter(chain))                 # the same pausable clock a process box's call has
        self.calls[id(clock)] = clock
        token = _current.set(clock.chain.timed(clock))
        who = (chain.caller, dict(chain.tags))           # for sdk.caller and sdk.context
        try:
            if not plain:                                # the kernel's own values (a request, a timer's args): the plugin's own copy
                args, kwargs = wire.roundtrip(args), wire.roundtrip(kwargs)
            if timeout:                                  # a hung call must not hang the kernel (the thread can't be killed)
                ctx = contextvars.copy_context()
                return wire.roundtrip(_with_grace(lambda: ctx.run(invoke, self, method, args, kwargs, *who), timeout, clock, self))
            return wire.roundtrip(invoke(self, method, args, kwargs, *who))
        except Failed:
            raise
        except Terminated:
            raise Failed(f"'{self.name}' is not running" + (f": {self.why}" if self.why else ""), "box_exited") from None
        except KeyboardInterrupt:
            raise
        except BaseException as e:  # noqa: BLE001 — SystemExit from a plugin must not stop the kernel
            self.log.exception("%s raised", method)
            raise Failed(f"{type(e).__name__}: {e}", "error") from e
        finally:
            self.calls.pop(id(clock), None)
            _current.reset(token)

    def _setting(self, key: str, value: Any) -> None:
        if getattr(self, "instance", None) is not None:
            self.instance.settings[key] = wire.roundtrip(value)

    def abort(self, why: str) -> None:
        self.why = why
        self.log.error("%s", why)
        self.dispatcher.withdraw(self)
        self.dead = True                                 # its threads can't be killed; their callers are let go

    def _transport(self, method: str, args: list, kwargs: dict) -> Any:
        if self.dead:
            raise Terminated()
        chain = _current.get()
        if chain is None or chain.caller != self.name:
            chain = self._enter(Chain("plugin"))
        chain = chain.tagged(getattr(self.sdk._here, "scoped", None))     # what sdk.scope() put on this call
        value = self.dispatcher.dispatch(chain, method, wire.roundtrip(args), wire.roundtrip(kwargs))
        return wire.roundtrip(value) if method in self.dispatcher.syscalls or method.startswith("stream.") else value  # a box's is plain

    def _end(self) -> None:
        loader.unload(self.package)


def _with_grace(fn, timeout: float, clock: _Call, box: Box):
    """Run fn on a thread and stop waiting after 'timeout' of the clock's running
    time — the time not spent waiting for the person — or when the box is
    aborted (a thread can't be killed)."""
    out: dict = {}

    def run():
        try:
            out["value"] = fn()
        except BaseException as e:  # noqa: BLE001
            out["error"] = e
    t = threading.Thread(target=run, daemon=True)
    t.start()
    while t.is_alive() and not box.dead and clock.running_time() < timeout:
        t.join(0.05)
    if t.is_alive() and not box.dead:                # over its time: cancel what it waits in, and give it a moment
        clock.event.set()
        box.dispatcher.handles.wake()
        t.join(TIMEOUT_GRACE)
        if not t.is_alive():
            raise Failed(f"did not finish within {timeout:.0f}s and was cancelled", "timeout")
    if t.is_alive() and box.dead:
        raise Terminated()
    if t.is_alive():
        raise Failed(f"did not finish within {timeout:.0f}s; left running", "timeout", True)
    if "error" in out:
        raise out["error"]
    return out.get("value")


# --- opening plugins and running scripts -----------------------------------------

def _where(name: str, root: Path, files: dict[str, str]) -> tuple[str, str, validator.Report]:
    """Which tree the code lives in, whether it needs a process, and the
    validator's report — checked against exactly the bytes the manifest hashed."""
    sources = {}
    for rel, sha in files.items():
        data = (root / rel).read_bytes()
        if hashlib.sha256(data).hexdigest() != sha:
            raise Failed(f"{rel} changed after the kernel read it; read the plugin again", "changed")
        sources[rel] = data
    report = validator.validate(sources)
    if not report.ok:
        raise Failed(f"'{name}' was refused by the validator: " + "; ".join(str(f) for f in report.errors), "invalid")
    trees = {(paths.locate(root / rel, resolve=False) or (None,))[0] for rel in files}
    tree = trees.pop().name if len(trees) == 1 and None not in trees else "elsewhere"
    if tree == "bundled":                       # ships with the app: trusted as it is, and run inline
        return tree, "inline", report
    for w in report.warnings:
        logger.warning("%s: %s", name, w)
    return tree, "process", report


def open_plugin(manifest: Manifest, dispatcher: Dispatcher, where: str | None = None,
                settings: dict | None = None, chain: Chain | None = None, installed: Callable[[], None] | None = None) -> Box:
    """Start a plugin's box, run on_install (if 'installed' is given, which is then called), then on_load, and make
    its capabilities callable.
    Code runs inline only if it ships with the app (the bundled tree is trusted
    as it is); 'where' may force a process, never the other way round."""
    tree, needed, report = _where(manifest.name, manifest.root, manifest.files)
    if where == "inline" and needed == "process":
        reasons = "; ".join(str(w) for w in report.warnings) or f"it lives in the {tree} tree, not the app's own"
        raise Failed(f"'{manifest.name}' must run in a process: {reasons}", "invalid")
    chain = chain or Chain("kernel")
    dispatcher.policy.check(chain, dispatcher.caller(chain).key, f"load {manifest.name}",
                            security.code(manifest.name, tree, report), label=f"load the plugin '{manifest.name}'")
    process = (where or needed) == "process" or (manifest.subprocess and where != "inline")
    extra = {"memory_mb": manifest.memory_mb} if process else {}
    box = (ProcessBox if process else InlineBox)(manifest.name, dispatcher, tree=tree, root=manifest.root, files=manifest.files,
               entry=manifest.entry, class_name=manifest.class_name,
               methods=tuple(m.full_name for m in manifest.methods), provides=manifest.provides,
               grants=manifest.grants, declared=manifest.settings, report=report,
               settings={**config.values(manifest.name, manifest.settings), **(settings or {})}, **extra)
    box.manifest = manifest
    box.timeout = manifest.timeout
    dispatcher.enlist(box)
    try:
        box.start()
    except BaseException:
        box.dead = True
        dispatcher.forget(box)
        raise
    for key, value in config.values(manifest.name, manifest.settings).items():
        if key not in (settings or {}) and box.settings.get(key) != value:     # written while it was starting
            box.setting(key, value)
    try:
        limit = max(LOAD_TIMEOUT, min(box.timeout or 0, LOAD_TIMEOUT_MAX))
        box.loading = True
        if installed:
            if "on_install" in manifest.hooks:
                box.call("on_install", chain=chain, timeout=limit)
            installed()                              # before on_load: if that fails, on_install does not run again
        box.call("on_load", chain=chain, timeout=limit)
        box.loading = False
        dispatcher.provide(box)
    except BaseException:
        box.stop(unload=False)
        raise
    logger.info("loaded %s (%s, %s)", manifest.name, box.where, tree)
    return box


def run_script(path: str | Path, dispatcher: Dispatcher, entry: str = "main", chain: Chain | None = None,
               timeout: float | None = None, args: list | None = None, kwargs: dict | None = None,
               shown: str = "") -> Any:
    """Run a script's entry(sdk, *args, **kwargs), main by default, in a fresh process box; return
    {"value": what it returns, "printed": what it printed}. 'path': the .py file, or a folder script (the
    folder or its main.py). Its own declarations set its time and memory limits ('timeout' overrides the
    time). 'shown': what to call it in a question when there is no file to name (scripts.run_code: "Python code")."""
    args, kwargs = list(args or []), dict(kwargs or {})
    sm = read_script(path)
    if entry not in sm.functions:
        raise Failed(f"{sm.path.name} has no function '{entry}(sdk, ...)'", "unavailable")
    name = f"script:{sm.name}"
    tree, _, report = _where(name, sm.root, sm.files)
    chain = chain or Chain("kernel")
    dispatcher.policy.check(chain, dispatcher.caller(chain).key, f"run {shown or sm.path.name}",
                            security.code(name, tree, report, "it" if shown else ""),
                            label=f"run {shown or 'the script ' + sm.path.name}")
    if not chain.attended and dispatcher.policy.chosen() != "yolo" and (missing := security.unapproved(sm.pre_approve)):
        # stopped before it starts, not halfway: what it declares would be put to the person, and nobody is there
        raise Denied(f"{sm.path.name} runs unattended and its pre_approve is not all allowed yet: "
                     + "; ".join(f"{key}: {', '.join(e)}" for key, e in missing.items())
                     + ". Approve it ahead of time (the Permissions page, or when scheduling it)", "unattended")
    with _naming:
        if name in dispatcher.boxes:                   # the same script already running: number this run
            name = f"{name}_{next(_numbers)}"
        box = ProcessBox(name, dispatcher, mode="script", tree=tree, root=sm.root,
                         files=sm.files, entry=sm.entry, grants=sm.grants, report=report, memory_mb=sm.memory_mb)
        dispatcher.enlist(box)
    try:
        box.start()
        return box.call(entry, list(args), kwargs, chain=chain, timeout=sm.timeout if timeout is None else timeout)
    finally:
        box.stop(unload=False)
