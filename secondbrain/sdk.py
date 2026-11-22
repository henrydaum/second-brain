"""The SDK: the object every plugin talks to the world through.

A plugin receives it as the argument 'sdk' and writes sdk.db.insert(...). It is
blank by design: every call goes out through one primitive, call(name, ...),
to a *transport* the box supplies — in a process box, a request down the pipe;
inline, a direct call into the floor. Either way the floor decides what happens:
which plugin provides the method, whether this plugin may call it, whether to
ask the user. Plugin code cannot tell which kind of box it is in.

Anything missing — a capability nobody provides right now, or a method it does
not have — raises Failed when called, so optional use is just try/except:

    try:
        chart = sdk.charts.draw(rows=rows)
    except sdk.Failed:
        chart = ""

The method list the floor gave this box (available()) is for introspection;
the floor, not the SDK, is the authority on what may be called.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable, Iterable

Transport = Callable[[str, list, dict], Any]     # (method, args, kwargs) -> value

_PART = re.compile(r"^[a-z][a-z0-9_]*$")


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

    The token is minted by the floor and means nothing anywhere else."""
    token: str
    stream: bool = False


class Kept:
    """What handle(obj) returns: tells the box to keep obj and send a Handle instead."""
    __slots__ = ("obj",)

    def __init__(self, obj: Any) -> None:
        self.obj = obj


def handle(obj: Any) -> Kept:
    """Return this from a @capability method to hand out a reference to obj
    instead of obj itself (which could not cross to another plugin)."""
    return Kept(obj)


class Stream:
    """What a caller gets from a method that yields: iterate it like any iterator.
    Items arrive in batches; stopping early (break) tells the provider to stop."""

    BATCH = 64

    def __init__(self, sdk: "SDK", handle: Handle) -> None:
        self._sdk, self.handle = sdk, handle
        self._closed = False

    def __iter__(self):
        done = False
        try:
            while not done:
                batch = self._sdk._transport("stream.next", [self.handle], {"max_items": self.BATCH})
                done = batch["done"]
                yield from batch["items"]
        finally:
            if not done:
                self.close()

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            try:
                self._sdk._transport("stream.close", [self.handle], {})
            except (Failed, Terminated):
                pass


def _streams(sdk: "SDK", value: Any) -> Any:
    """Turn every stream Handle in a result into a Stream the caller can iterate."""
    if isinstance(value, Handle):
        return Stream(sdk, value) if value.stream else value
    if isinstance(value, list):
        return [_streams(sdk, v) for v in value]
    if isinstance(value, dict):
        return {k: _streams(sdk, v) for k, v in value.items()}
    return value


class Namespace:
    """sdk.<capability>: attribute access gives a caller for sdk.<capability>.<method>."""

    __slots__ = ("_sdk", "_capability")

    def __init__(self, sdk: "SDK", capability: str) -> None:
        self._sdk, self._capability = sdk, capability

    def __getattr__(self, method: str) -> Callable[..., Any]:
        if not _PART.match(method):
            raise AttributeError(method)
        name = f"{self._capability}.{method}"
        return lambda *args, **kwargs: self._sdk.call(name, *args, **kwargs)

    def __dir__(self):
        p = self._capability + "."
        return sorted(c[len(p):] for c in self._sdk.available() if c.startswith(p))

    def __repr__(self) -> str:
        return f"<sdk.{self._capability}: {', '.join(dir(self)) or 'nothing available'}>"


class SDK:
    Failed = Failed      # so plugin code can write 'except sdk.Failed'
    Denied = Denied

    def __init__(self, plugin: str, transport: Transport, available: Iterable[str] = ()) -> None:
        self.plugin = plugin
        self._transport = transport
        self._available: tuple[str, ...] = ()
        self.update(available)

    def update(self, available: Iterable[str]) -> None:
        """Replace the list of available methods (the floor sends it on change)."""
        names = tuple(sorted(available))
        for name in names:
            parts = name.split(".")
            if len(parts) != 2 or not all(_PART.match(p) for p in parts):
                raise ValueError(f"method name must be 'capability.method': {name!r}")
        self._available = names

    def available(self) -> list[str]:
        """Names of the methods this plugin can call right now."""
        return list(self._available)

    # --- a policy's answers (see secondbrain.plugin.policy) ----------------------------
    @staticmethod
    def ask(title: str, detail: str = "", grant: list[str] | None = None, always: bool = True) -> dict:
        """A policy's "this needs approval". 'grant' names what an "Always allow …"
        answer would cover from now on (["drafts"], ["git push"]), in the
        policy's own words; without one, 'always' says whether "Always allow
        <plugin> using <capability>" may be offered at all."""
        return {"verdict": "ask", "title": str(title), "detail": str(detail),
                "grant": [str(g) for g in grant] if grant else None, "always": bool(always)}

    @staticmethod
    def never(reason: str) -> dict:
        """A policy's "this is never allowed, whatever anyone says"."""
        return {"verdict": "never", "reason": str(reason)}

    def call(self, name: str, /, *args: Any, **kwargs: Any) -> Any:   # '/' so a method may take a 'name' argument
        parts = name.split(".") if isinstance(name, str) else []
        if len(parts) != 2 or not all(_PART.match(p) for p in parts):
            raise Failed(f"{name!r} is not a method name like 'db.insert'", "invalid")
        return _streams(self, self._transport(name, list(args), kwargs))

    def __getattr__(self, capability: str) -> Namespace:
        if not _PART.match(capability):
            raise AttributeError(capability)
        return Namespace(self, capability)

    def __repr__(self) -> str:
        return f"<SDK for {self.plugin}: {', '.join(self._available) or 'nothing available'}>"
