"""Kinds: what a capability method is for.

A method marked @capability("weather", kind="tool") is a member of the kind
"tool". A kind is defined by one plugin's 'kinds' declaration or, for "dialog",
"approval_mode" and "repl", by the kernel on its own syscall classes: the shape
a member has, the keywords it may carry, and whether only the definer may list
and call members (closed). docs/SDK.md, "Kinds".

The kernel keeps no table. Definitions are read from the manifests on disk
(running or not), so a member loading before its definer is still checked and
a closed kind stays closed while its definer is away; a kind nobody defines any
more is undefined. Members are read from the running boxes' manifests.
"""
from __future__ import annotations

import difflib
from typing import TYPE_CHECKING, Iterable

from kernel import paths
from kernel.manifest import Manifest, ManifestError, Method
from kernel.plugin import BUILTIN_MODES

if TYPE_CHECKING:
    from kernel.dispatch import Dispatcher

KERNEL = "kernel"                   # the definer of the kernel's own kinds


def definitions(manifests: Iterable[Manifest], running: Iterable[Manifest] = ()) -> dict[str, dict]:
    """Every kind defined: name -> {"definer": plugin name or "kernel", **its definition}.
    The kernel's come first, then the running plugins' ('running': a kind stays with
    the plugin that holds it, whatever appears on disk later), then the rest, the
    bundled first, by name: the first wins a kind two define (the other fails to
    load: Dispatcher.provide)."""
    from kernel.syscalls import CLASSES                   # late: they import this module
    out = {name: _whole(KERNEL, spec) for cls in CLASSES for name, spec in getattr(cls, "kinds", {}).items()}
    active = list(running)
    # Running manifests already come first. Only the other definitions need sorting.
    seen = {id(m) for m in active}
    pending = [m for m in manifests if m.kinds and id(m) not in seen]
    shipped = paths.tree("bundled").path
    for m in active + sorted(pending, key=lambda m: (not m.path.is_relative_to(shipped), m.name)):
        for name, spec in m.kinds.items():
            out.setdefault(name, _whole(m.name, spec))
    return out


def _whole(definer: str, spec: dict) -> dict:
    """A definition with its optional keys filled in, so every reader sees one shape:
    "meta" {}, "closed" False, and for a "methods" kind "required" = every method."""
    whole = {"definer": definer, **spec, "meta": dict(spec.get("meta", {})), "closed": spec.get("closed", False)}
    if "methods" in spec:
        whole["required"] = list(spec.get("required", spec["methods"]))
    return whole


def definitions_of(dispatcher: "Dispatcher") -> dict[str, dict]:
    """The definitions the kernel goes by right now: from every plugin on disk when
    a lifecycle manages them, else from the running boxes."""
    running = [b.manifest for b in sorted(dispatcher.offering, key=lambda b: b.name) if not b.dead]
    if dispatcher.lifecycle is not None:
        return dispatcher.lifecycle.registry.definitions(running)
    return definitions((b.manifest for b in list(dispatcher.boxes.values())), running)


def check(m: Manifest, known: dict[str, dict]) -> None:
    """Refuse a plugin whose members do not fit their kind: wrong parameters, a
    keyword the kind does not declare, a method the kind does not name, a
    required method missing; and the kernel's rules for its own two kinds."""
    for name in m.kinds:
        if known.get(name, {}).get("definer") == KERNEL:
            raise ManifestError(f"{m.path}: the kind '{name}' is the kernel's own; choose another name")
    for method in m.methods:
        spec = known.get(method.kind) if method.kind else None
        if spec is None:
            continue                                  # no kind, or a kind nobody defines: it loads, with a note
        allowed = spec.get("meta", {})
        for key in method.meta:
            if key not in allowed:
                raise ManifestError(f"{m.path}: '{key}' on {method.full_name} is not a keyword of the kind "
                                    f"'{method.kind}'; it takes {', '.join(allowed) if allowed else 'none'}")
        if "params" in spec:
            _shape(m, method, spec["params"], _a(method.kind))
        elif "methods" in spec:
            if method.name not in spec["methods"]:
                close = difflib.get_close_matches(method.name, spec["methods"], n=1)
                hint = f"; did you mean '{close[0]}'?" if close else f"; it has {', '.join(spec['methods'])}"
                raise ManifestError(f"{m.path}: '{method.name}' is not {_a(method.kind)} method{hint}")
            _shape(m, method, spec["methods"][method.name], f"{method.kind}.{method.name}")
    for cap, kind in {(x.capability, x.kind) for x in m.methods if x.kind}:
        have = {x.name for x in m.methods if (x.capability, x.kind) == (cap, kind)}
        missing = [r for r in known.get(kind, {}).get("required", ()) if r not in have]
        if missing:
            raise ManifestError(f"{m.path}: '{cap}' is {_a(kind)}, and {_a(kind)} needs a method '{missing[0]}' "
                                f"marked @capability(\"{cap}\", kind=\"{kind}\")")
    dialogs = [x.full_name for x in m.methods if x.kind == "dialog"]
    if len(dialogs) > 1:
        raise ManifestError(f"{m.path}: a plugin has one dialog method; '{dialogs[0]}' is already it")
    for x in m.methods:
        if x.kind == "approval_mode" and x.name in BUILTIN_MODES:
            raise ManifestError(f"{m.path}: '{x.name}' is one of the kernel's own approval modes; choose another name")


def _a(kind: str) -> str:
    """'a parser', 'an approval_mode', 'an llm_backend' (a kind read out letter by letter)."""
    spelled_out = not any(c in "aeiouy" for c in kind[:3])        # "llm", "sms": said letter by letter
    return ("an " if kind[0] in "aeiou" or (spelled_out and kind[0] in "flmnrsx") else "a ") + kind


def _shape(m: Manifest, method: Method, want: list[str], what: str) -> None:
    names = [p.name for p in method.parameters]
    if names != list(want) or any(p.has_default for p in method.parameters):
        raise ManifestError(f"{m.path}: {method.full_name} is {what}, and {what} is written "
                            f"'def {method.name}(self, sdk{''.join(', ' + w for w in want)}):'")


def notes(m: Manifest, known: dict[str, dict]) -> list[str]:
    """What plugins.list says about a plugin's kinds: a member of a kind nobody defines."""
    return [f"nobody defines the kind '{kind}'" for kind in dict.fromkeys(x.kind for x in m.methods)
            if kind and kind not in known]


def members(dispatcher: "Dispatcher", kind: str) -> list[tuple]:
    """(box, Method) for every member of a kind among the running plugins, by name."""
    found = [(box, m) for box in list(dispatcher.offering) if not box.dead
             for m in box.methods.values() if m.kind == kind]
    return sorted(found, key=lambda pair: pair[1].full_name)


def closed_to(caller: str, kind: str, known: dict[str, dict]) -> str:
    """Why 'caller' may not reach members of this kind, or "" if it may: a closed
    kind answers only to its definer, and the kernel's kinds only to the kernel
    (which never comes through dispatch)."""
    if not closed(kind, known):
        return ""
    definer = known[kind]["definer"]
    if definer == KERNEL:
        return "only the kernel calls it"
    return "" if caller == definer else f"only '{definer}', which defines it, calls it"


def closed_phrase(kind: str, known: dict[str, dict]) -> str:
    """'the kernel's kind 'dialog'' or 'the closed kind 'frontend'', for a refusal."""
    return f"the kernel's kind '{kind}'" if known[kind]["definer"] == KERNEL else f"the closed kind '{kind}'"


def closed(kind: str, known: dict[str, dict]) -> bool:
    """Is this kind closed? Its members answer to its definer alone, and info.list leaves them out."""
    return bool(known.get(kind, {}).get("closed"))


# --- what a member looks like to whoever calls it -------------------------------------

def describe(box, method: Method, known: dict[str, dict]) -> dict:
    """One member as kinds.list shows it: the method, where it lives, and its meta."""
    return {**method.data(), "capability": method.capability, "method": method.name, "plugin": box.name, "tree": box.tree,
            "meta": meta_of(method, known)}


def meta_of(method: Method, known: dict[str, dict]) -> dict:
    """A member's data for its kind: the kind's defaults, under the member's own keywords."""
    return {**known.get(method.kind, {}).get("meta", {}), **method.meta}
