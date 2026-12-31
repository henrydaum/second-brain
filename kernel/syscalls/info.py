"""info — what the SDK offers right now: every method, built in or provided by
a plugin, with its parameters and documentation. For an agent (or a person)
finding its way around: what can I call, and how?"""
from __future__ import annotations

import inspect

from kernel import kinds
from kernel.manifest import Method, Parameter
from kernel.security import Caller
from kernel.plugin import LABEL_MARK, capability
from kernel.sdk import Failed


class Info:
    name = "info"

    @capability("info", label="list what can be called")
    def list(self, caller: Caller) -> list[dict]:
        """Every method that can be called now: [{name, provider, summary}], built-ins
        first. Members of closed kinds (a dialog plugin's dialog method) are not
        here: only their definer calls them."""
        return [{"name": m["name"], "provider": m["provider"], "summary": m["doc"].split("\n", 1)[0]}
                for m in methods(caller.dispatcher)]

    @capability("info", label="describe a method")
    def describe(self, caller: Caller, name: str) -> list[dict]:
        """One method ('fs.read') or every method of a capability ('fs'), each as
        {name, provider, label, doc, parameters: [{name, annotation, default, required}], returns,
        kind, stream, policy}: 'policy' is what the provider's own rule for the method says of
        itself (its docstring, or True if it has none), False if there is none."""
        if not isinstance(name, str) or not name:
            raise Failed("describe needs a method like 'fs.read' or a capability like 'fs'", "invalid_argument")
        found = [m for m in methods(caller.dispatcher) if m["name"] == name or m["name"].startswith(name + ".")]
        if not found:
            raise Failed(f"nothing called '{name}' can be called now; info.list() shows what can", "not_found")
        return found


def methods(dispatcher) -> list[dict]:
    """Every method that can be called now, as data: the built-ins', then the running plugins' by name. Members
    of closed kinds are left out: they answer to their definer alone."""
    streams = {"stream.next": (dispatcher.handles.next, None), "stream.close": (dispatcher.handles.close, None)}
    out = []
    for name, (fn, rule) in {**dispatcher.syscalls, **streams}.items():
        out.append({**_builtin(name, fn).data(), "provider": "kernel",
                    "policy": (inspect.getdoc(rule) or True) if rule else False})    # what the rule says of itself
    known, provided = kinds.definitions_of(dispatcher), []
    for box in set(dispatcher.providers.values()):
        if not box.dead:
            provided += [{**d, "provider": box.name} for d in box.manifest.described() if not kinds.closed(d["kind"], known)]
    return out + sorted(provided, key=lambda m: m["name"])


def _builtin(name: str, fn) -> Method:
    """A built-in as a manifest would have it, read from its function (whose first argument is the kernel's own)."""
    signature, parameters = inspect.signature(fn), []
    for p in list(signature.parameters.values())[1:]:
        has_default = p.default is not p.empty
        parameters.append(Parameter(("**" if p.kind is p.VAR_KEYWORD else "") + p.name, _text(p.annotation),
                                    p.default if has_default else None, has_default))
    capability, _, method = name.partition(".")
    returns = _text(signature.return_annotation)
    return Method(capability, method, tuple(parameters), returns, inspect.getdoc(fn) or "", getattr(fn, LABEL_MARK, ""),
                  stream=returns.startswith("Iterator"))


def _text(annotation) -> str:
    return annotation if isinstance(annotation, str) else ""
