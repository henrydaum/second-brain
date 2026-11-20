"""The SDK: the object every plugin talks to the world through.

It is blank by design. Its surface is a table of methods —
{"db.insert": handler, ...} — so self.sdk.db.insert(table="x") works for
exactly the methods the floor has made available to this plugin. Plugins extend
the SDK simply by providing capabilities; the floor swaps the table in place.

The one primitive is call(name, *args, **kwargs). Today it dispatches to a
Python callable; in a box (checkpoint 2) the same call becomes a request sent
out over the pipe and the result comes back. Plugin code does not change.

The table has two parts, though a plugin cannot tell them apart:
  core     methods the floor itself provides (floor/core.py), e.g. log.info.
           Always there; plugins cannot replace them.
  plugins  methods other plugins provide with @capability. They come and go.

Anything missing — a capability nobody provides right now, or a method it does
not have — raises Failed when called, so optional use is just try/except:

    try:
        chart = self.sdk.charts.draw(rows=rows)
    except self.sdk.Failed:
        chart = ""
"""
from __future__ import annotations

import re
from typing import Any, Callable, Mapping

Handler = Callable[..., Any]

_PART = re.compile(r"^[a-z][a-z0-9_]*$")


class Failed(Exception):
    """The method ran and raised, or is not available.

    Plugins catch it as 'except self.sdk.Failed' and read '.error' for the message.
    """

    @property
    def error(self) -> str:
        return str(self)


class Denied(Failed):
    """The security policy (or the user) refused the call. A kind of Failed, so
    'except sdk.Failed' catches it too; catch Denied first to tell them apart."""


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
    Failed = Failed      # so plugin code can write 'except self.sdk.Failed'
    Denied = Denied

    def __init__(self, plugin: str, methods: Mapping[str, Handler] | None = None) -> None:
        self.plugin = plugin
        self._methods: dict[str, Handler] = {}
        self.update(methods or {})

    def update(self, methods: Mapping[str, Handler]) -> None:
        """Replace the method table in place (the floor calls this on change)."""
        for name, handler in methods.items():
            parts = name.split(".")
            if len(parts) != 2 or not all(_PART.match(p) for p in parts):
                raise ValueError(f"method name must be 'capability.method': {name!r}")
            if not callable(handler):
                raise ValueError(f"handler for {name!r} is not callable")
        self._methods = dict(methods)

    def available(self) -> list[str]:
        """Names of the methods this plugin can call right now."""
        return sorted(self._methods)

    def call(self, name: str, /, *args: Any, **kwargs: Any) -> Any:   # '/' so a method may take a 'name' argument
        handler = self._methods.get(name)
        if handler is None:
            raise Failed(f"'{name}' is not available to '{self.plugin}'")
        try:
            return handler(*args, **kwargs)
        except Failed:
            raise
        except Exception as e:
            raise Failed(f"{name} failed: {type(e).__name__}: {e}") from e

    def __getattr__(self, capability: str) -> Namespace:
        if not _PART.match(capability):
            raise AttributeError(capability)
        return Namespace(self, capability)

    def __repr__(self) -> str:
        return f"<SDK for {self.plugin}: {', '.join(self.available()) or 'nothing available'}>"
