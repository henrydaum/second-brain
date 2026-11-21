"""info — what the SDK offers right now: every method, built in or provided by
a plugin, with its parameters and documentation. For an agent (or a person)
finding its way around: what can I call, and how?"""
from __future__ import annotations

import inspect
import json
from typing import Any

from floor.handles import Handles
from floor.syscalls import Caller
from secondbrain.sdk import Failed


class Info:
    name = "info"

    def list(self, caller: Caller) -> list[dict]:
        """Every method that can be called now: [{name, provider, summary}], built-ins first."""
        return [{"name": m["name"], "provider": m["provider"], "summary": m["doc"].split("\n", 1)[0]}
                for m in _methods(caller.dispatcher)]

    def describe(self, caller: Caller, name: str) -> list[dict]:
        """One method ('fs.read') or every method of a capability ('fs'), each as
        {name, provider, doc, parameters: [{name, annotation, default, required}], returns}."""
        if not isinstance(name, str) or not name:
            raise Failed("describe needs a method like 'fs.read' or a capability like 'fs'", "invalid_argument")
        found = [m for m in _methods(caller.dispatcher) if m["name"] == name or m["name"].startswith(name + ".")]
        if not found:
            raise Failed(f"nothing called '{name}' can be called now; info.list() shows what can", "not_found")
        return found


def _methods(dispatcher) -> list[dict]:
    out = []
    for name, (fn, _) in dispatcher.syscalls.items():
        out.append(_from_function(name, "floor", fn, skip=1))               # the Caller
    for name in Handles.METHODS:
        fn = dispatcher.handles.next if name == "stream.next" else dispatcher.handles.close
        out.append(_from_function(name, "floor", fn, skip=1))               # the chain
    provided = []
    for box in {id(b): b for b in dispatcher.providers.values() if not b.dead}.values():
        manifest = getattr(box, "manifest", None)
        described = {m.full_name: m for m in manifest.methods} if manifest else {}
        for name in box.methods:
            m = described.get(name)
            provided.append({"name": name, "provider": box.name, "doc": m.doc if m else "",
                             "parameters": [{"name": p.name, "annotation": p.annotation, "default": _plain(p.default),
                                             "required": not p.has_default and not p.name.startswith("*")}
                                            for p in (m.parameters if m else ())],
                             "returns": m.returns if m else ""})
    return out + sorted(provided, key=lambda m: m["name"])


def _from_function(name: str, provider: str, fn, skip: int) -> dict:
    sig = inspect.signature(fn)
    params = list(sig.parameters.values())[skip:]
    return {"name": name, "provider": provider, "doc": inspect.getdoc(fn) or "",
            "parameters": [{"name": ("*" if p.kind is p.VAR_POSITIONAL else "**" if p.kind is p.VAR_KEYWORD else "") + p.name,
                            "annotation": p.annotation if isinstance(p.annotation, str) else
                            ("" if p.annotation is p.empty else getattr(p.annotation, "__name__", str(p.annotation))),
                            "default": None if p.default is p.empty else _plain(p.default),
                            "required": p.default is p.empty and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)}
                           for p in params],
            "returns": sig.return_annotation if isinstance(sig.return_annotation, str) else ""}


def _plain(value: Any) -> Any:
    try:
        json.dumps(value)
        return value
    except (TypeError, ValueError):
        return repr(value)
