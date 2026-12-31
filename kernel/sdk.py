"""The SDK: the object every plugin talks to the world through.

A plugin receives it as the argument 'sdk' and writes sdk.db.insert(...). It is
blank by design: every call goes out through one primitive, call(name, ...),
to a *transport* the box supplies — in a process box, a request down the pipe;
inline, a direct call into the kernel. Either way the kernel decides what happens:
which plugin provides the method, whether this plugin may call it, whether to
ask the user. Plugin code cannot tell which kind of box it is in.

Anything missing — a capability nobody provides right now, or a method it does
not have — raises Failed when called, so optional use is just try/except
sdk.Failed. The kernel, not the SDK, is the authority on what may be called.
"""
from __future__ import annotations

import contextlib
import json
import math
import threading
from dataclasses import dataclass
from typing import Any, Callable

from kernel.plugin import NAME_RE

Transport = Callable[[str, list, dict], Any]     # (method, args, kwargs) -> value


class Failed(Exception):
    """The method ran and raised, or is not available.

    Plugins catch it as 'except sdk.Failed' and read '.error' for the message,
    '.code' for a short machine-readable reason ('unavailable', 'timeout', ...),
    and '.retryable' for whether trying again later could succeed (a timeout,
    a locked file) — set by whatever failed, which is the only place that knows.
    """

    def __init__(self, message: str = "", code: str = "failed", retryable: bool = False) -> None:
        super().__init__(message)
        self.code = code
        self.retryable = retryable

    @property
    def error(self) -> str:
        return str(self)


class Denied(Failed):
    """The security policy (or the user) refused the call. A kind of Failed, so
    'except sdk.Failed' catches it too; catch Denied first to tell them apart."""

    def __init__(self, message: str = "", code: str = "denied") -> None:
        super().__init__(message, code, retryable=False)      # a refusal is never worth retrying


class Terminated(BaseException):
    """The box is shutting down. A BaseException on purpose, so plugin code's
    'except Exception' cannot swallow it and keep a dying box running."""


@dataclass(frozen=True)
class Handle:
    """A reference to something that stays with the plugin that made it — an open
    document, a model, a live stream. Pass it back to that plugin's own methods:

        doc = sdk.pdf.open(path)
        text = sdk.pdf.page_text(doc, 3)

    The token is minted by the kernel and means nothing anywhere else."""
    token: str
    stream: bool = False


def walk(value: Any, fn: Callable[[Any], Any], what: Any = Handle) -> Any:
    """Rebuild a value (its lists and dicts), with every Handle in it, or every 'what', replaced by fn(it)."""
    if isinstance(value, what):
        return fn(value)
    if isinstance(value, list):
        return [walk(v, fn, what) for v in value]
    if isinstance(value, dict):
        return {k: walk(v, fn, what) for k, v in value.items()}
    return value


class Kept:
    """What handle(obj) returns: tells the box to keep obj and send a Handle instead."""
    __slots__ = ("obj",)

    def __init__(self, obj: Any) -> None:
        self.obj = obj


def handle(obj: Any) -> Kept:
    """Return this from a @capability method to hand out a reference to obj
    instead of obj itself (which could not cross to another plugin)."""
    return Kept(obj)


_feeding = threading.local()    # .feed: the stream whose body this thread is running, if any (kernel/sandbox.py sets it)


def when_closed(fn: Callable[[], None]) -> None:
    """From inside a stream's body, once, before it waits for something: if
    the stream is closed from another thread while the body is busy (blocked
    in a wait or a read), that thread calls fn, so the body can give up at
    once. Called at once if the stream is closed already. The body then ends
    at its next yield, as a closed stream's does. Harmless anywhere else."""
    feed = getattr(_feeding, "feed", None)
    if feed is None:
        return
    with feed.lock:
        if fn not in feed.hooks:                    # the same one again (a loop): once is enough
            feed.hooks.append(fn)
        late = feed.closed
    if late:
        fn()


class Stream:
    """What a caller gets from a method that yields: iterate it like any iterator.
    Each step asks the provider for its next item and waits for it, however
    long; stopping early (break) closes the stream, and the provider's finally runs."""

    def __init__(self, sdk: "SDK", handle: Handle) -> None:
        self._sdk, self.handle = sdk, handle
        self._closed = self._began = False

    def __iter__(self):
        self._began = True                          # from here on its finally decides; __del__ leaves it alone
        done = False
        try:
            while not done:
                batch = self._read()
                done = batch["done"]
                yield from batch["items"]
        except Failed as e:
            done = e.code == "in_use"               # another reader is inside it: theirs to finish or close, not ours
            raise
        finally:
            if not done:
                self.close()

    def __del__(self) -> None:                      # dropped unread: close it, or its provider runs out of handles
        if not (self._began or self._closed):       # on a thread of its own: the collector may run on any thread,
            with contextlib.suppress(Exception):    # the box's reader or one holding a kernel lock; never raise out of GC
                threading.Thread(target=self.close, name="stream-close", daemon=True).start()

    def _read(self) -> dict:
        feed = getattr(_feeding, "feed", None)
        when_closed(self.close)                     # read inside another stream's body: closing that one closes this one
        try:
            return self._sdk._transport("stream.next", [self.handle], {})
        except Failed:
            if not self._closed:
                raise
            return {"items": [], "done": True}      # closed under us, from another thread: the stream just ends
        finally:
            if feed is not None:
                feed.hooks.remove(self.close)

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            with contextlib.suppress(Failed, Terminated):
                self._sdk._transport("stream.close", [self.handle], {})


class Namespace:
    """sdk.<capability>: attribute access gives a caller for sdk.<capability>.<method>."""

    __slots__ = ("_sdk", "_capability")

    def __init__(self, sdk: "SDK", capability: str) -> None:
        self._sdk, self._capability = sdk, capability

    def __getattr__(self, method: str) -> Callable[..., Any]:
        if not NAME_RE.match(method):
            raise AttributeError(method)
        name = f"{self._capability}.{method}"
        return lambda *args, **kwargs: self._sdk.call(name, *args, **kwargs)

    def __dir__(self):
        p = self._capability + "."
        return sorted(c[len(p):] for c in self._sdk.available() if c.startswith(p))

    def __repr__(self) -> str:
        return f"<sdk.{self._capability}>"


MAX_TAGS = 16             # context tags on one chain of calls
MAX_TAG_BYTES = 1024      # their size as JSON
UNATTENDED = "unattended"  # the one tag the kernel reads: True, nobody is there to answer for this work


def merge_tags(tags: dict, more: dict) -> dict:
    """Tags on top of tags, checked: added or shadowed, but work marked unattended stays so."""
    merged = {**tags, **more}
    if tags.get(UNATTENDED):
        merged[UNATTENDED] = True
    return check_tags(merged)


def check_tags(tags: dict) -> dict:
    """The rules for a chain's context tags (sdk.scope), checked in the box and
    again by the kernel: a few named plain values, nothing that can grow."""
    for key, value in tags.items():
        if not (isinstance(key, str) and key.isidentifier()):
            raise Failed(f"a context tag's name must be an identifier like 'conversation', not {key!r}", "invalid_argument")
        plain = value is None or isinstance(value, (str, int)) or (isinstance(value, float) and math.isfinite(value))
        if not plain:
            raise Failed(f"the context tag '{key}' must be text, a number, True, False or None, not a "
                         f"{type(value).__name__}; keep bigger things in a file or a database row and tag its id",
                         "invalid_argument")
    if not isinstance(tags.get(UNATTENDED, False), bool):
        raise Failed(f"the context tag '{UNATTENDED}' is True or False", "invalid_argument")
    size = len(json.dumps(tags))
    if len(tags) > MAX_TAGS or size > MAX_TAG_BYTES:
        raise Failed(f"the context would have {len(tags)} tags ({size} bytes); at most {MAX_TAGS} tags and "
                     f"{MAX_TAG_BYTES} bytes ride a chain of calls — tag an id and keep the rest elsewhere",
                     "invalid_argument")
    return tags


class SDK:
    Failed = Failed      # so plugin code can write 'except sdk.Failed'
    Denied = Denied

    def __init__(self, plugin: str, transport: Transport) -> None:
        self.plugin = plugin
        self._transport = transport
        self._here = threading.local()    # the call this thread is serving: .caller, .tags; .scoped by scope()

    # --- the call now running -----------------------------------------------------------
    @property
    def caller(self) -> str:
        """Who called the method now running: a plugin's name — or, when no plugin
        did, who started the work: "user", "kernel", or "plugin" (a timer's tick,
        a thread of this plugin's own). In a script: who ran it."""
        return getattr(self._here, "caller", "plugin")

    @property
    def context(self) -> dict:
        """The tags on the work this call belongs to, e.g. {"conversation": "c12"}:
        set with scope() by the plugins along the chain of calls. A copy."""
        tags = getattr(self._here, "tags", {})          # unattended work stays so, whatever a stream's scope held
        return {**tags, **getattr(self._here, "scoped", {}), **({UNATTENDED: True} if tags.get(UNATTENDED) else {})}

    @contextlib.contextmanager
    def scope(self, **tags: Any):
        """with sdk.scope(conversation="c12", turn=12): every SDK call this thread
        makes inside the block carries these tags, on top of the ones it was
        called with, and so does everything those calls lead to. A tag can be
        added or shadowed, never removed (unattended=True not even shadowed: docs/SDK.md); gone when the block ends."""
        before = getattr(self._here, "scoped", {})
        merged = merge_tags(self.context, tags)
        self._here.scoped = {**before, **{k: merged[k] for k in tags}}
        try:
            yield
        finally:
            self._here.scoped = before

    def _serve(self, caller: str, tags: dict, scoped: dict | None = None) -> tuple:
        """The box's: note the call this thread now serves (scoped=None keeps the
        thread's open scopes). Returns what was there, to put back after."""
        here = self._here
        before = (self.caller, getattr(here, "tags", {}), getattr(here, "scoped", {}))
        here.caller, here.tags = caller, tags
        if scoped is not None:
            here.scoped = scoped
        return before

    def available(self) -> list[str]:
        """Names of the methods that can be called right now, sorted: the kernel's
        answer at this moment (sdk.info.list() has the same, with what each does)."""
        return sorted(m["name"] for m in self._transport("info.list", [], {}))

    # --- a policy's answers (see kernel.plugin.policy) ----------------------------
    @staticmethod
    def ask(title: str, detail: str = "", grant: list[str] | None = None, always: bool = True) -> dict:
        """A policy's "this needs approval". 'grant' names what an "always"
        answer (allow or deny) would cover from now on (["drafts"], ["git push"]),
        in the policy's own words; without one, 'always' says whether the whole
        method may be always allowed or denied."""
        return {"verdict": "ask", "title": str(title), "detail": str(detail),
                "grant": [str(g) for g in grant] if grant else None, "always": bool(always)}

    @staticmethod
    def never(reason: str) -> dict:
        """A policy's "this is never allowed, whatever anyone says"."""
        return {"verdict": "never", "reason": str(reason)}

    def call(self, name: str, /, *args: Any, **kwargs: Any) -> Any:   # '/' so a method may take a 'name' argument
        parts = name.split(".") if isinstance(name, str) else []
        if len(parts) != 2 or not all(NAME_RE.match(p) for p in parts):
            raise Failed(f"{name!r} is not a method name like 'db.insert'", "invalid_argument")
        value = self._transport(name, list(args), kwargs)
        return walk(value, lambda h: Stream(self, h) if h.stream else h)      # a stream's Handle, as what the caller iterates

    def node(self, name: str) -> "SDK":
        """The SDK of another node: sdk.node("Windows").fs.read(path) runs there, and that node judges it. Each call
        goes through whichever plugin provides 'network'."""
        def transport(method: str, args: list, kwargs: dict) -> Any:
            if method.startswith("stream."):                  # a stream from there is one of ours here
                return self._transport(method, args, kwargs)
            return self._transport("network.call", [name, method, args, kwargs], {})
        there = SDK(self.plugin, transport)
        there._here = self._here                              # so its scope() is this thread's
        return there

    def __getattr__(self, capability: str) -> Namespace:
        if not NAME_RE.match(capability):
            raise AttributeError(capability)
        return Namespace(self, capability)

    def __repr__(self) -> str:
        return f"<SDK for {self.plugin}>"
