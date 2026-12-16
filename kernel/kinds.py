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

import ast
import difflib
import re
from typing import TYPE_CHECKING, Iterable

from kernel import paths
from kernel.manifest import Manifest, ManifestError, Method, _dotted
from kernel.plugin import BUILTIN_MODES

if TYPE_CHECKING:
    from kernel.dispatch import Dispatcher

KERNEL = "kernel"                   # the definer of the kernel's own kinds

_ARG_LINE = re.compile(r"^(\s+)(\*{0,2}[A-Za-z_]\w*)(?:\s*\([^)]*\))?:\s*(.*)$")   # "    city: the city's name"
_SECTION = re.compile(r"^[A-Z][A-Za-z ]*:\s*$")                                    # "Args:", "Returns:"


def kernel_kinds() -> dict[str, dict]:
    """The kernel's own kinds, declared on its syscall classes the way a plugin's are."""
    from kernel.syscalls.approvals import Approvals
    from kernel.syscalls.dialog import DialogSyscall
    from kernel.syscalls.terminal import Terminal
    out: dict[str, dict] = {}
    for cls in (DialogSyscall, Approvals, Terminal):
        out.update(cls.kinds)
    return out


_sorted: tuple = (None, [], [])       # (the bundled tree, the manifests last sorted, their order): sorted again when either changes


def definitions(manifests: Iterable[Manifest], running: Iterable[Manifest] = ()) -> dict[str, dict]:
    """Every kind defined: name -> {"definer": plugin name or "kernel", **its definition}.
    The kernel's come first, then the running plugins' ('running': a kind stays with
    the plugin that holds it, whatever appears on disk later), then the rest, the
    bundled first, by name: the first wins a kind two define (the other fails to
    load: Dispatcher.provide)."""
    out = {name: _whole(KERNEL, spec) for name, spec in kernel_kinds().items()}
    global _sorted
    shipped, manifests, last = paths.tree("bundled").path, list(manifests), _sorted   # every call to a member asks
    if last[0] != shipped or len(last[1]) != len(manifests) or any(a is not b for a, b in zip(last[1], manifests)):
        last = _sorted = (shipped, manifests, sorted(manifests, key=lambda m: (not m.path.is_relative_to(shipped), m.name)))
    for m in list(running) + last[2]:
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
    running = [b.manifest for b in sorted(dispatcher.offering, key=lambda b: b.name) if not b.dead and getattr(b, "manifest", None)]
    if dispatcher.lifecycle is not None:
        return dispatcher.lifecycle.registry.definitions(running)
    return definitions((b.manifest for b in list(dispatcher.boxes.values()) if getattr(b, "manifest", None)), running)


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
    for cap in dict.fromkeys(x.capability for x in m.methods):
        kinds = {x.kind for x in m.methods if x.capability == cap and x.kind}
        for kind in kinds:
            spec = known.get(kind)
            if spec is None or "methods" not in spec:
                continue
            have = {x.name for x in m.methods if x.capability == cap and x.kind == kind}
            missing = [r for r in spec.get("required", list(spec["methods"])) if r not in have]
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
    found = []
    for box in list(dispatcher.offering):
        if box.dead:
            continue
        for m in getattr(getattr(box, "manifest", None), "methods", ()):
            if m.kind == kind and m.full_name in box.methods:
                found.append((box, m))
    return sorted(found, key=lambda pair: pair[1].full_name)


def closed_to(caller: str, kind: str, known: dict[str, dict]) -> str:
    """Why 'caller' may not reach members of this kind, or "" if it may: a closed
    kind answers only to its definer, and the kernel's kinds only to the kernel
    (which never comes through dispatch)."""
    spec = known.get(kind)
    if not spec or not spec.get("closed"):
        return ""
    if spec["definer"] == KERNEL:
        return "only the kernel calls it"
    if caller == spec["definer"]:
        return ""
    return f"only '{spec['definer']}', which defines it, calls it"


def closed_phrase(kind: str, known: dict[str, dict]) -> str:
    """'the kernel's kind 'dialog'' or 'the closed kind 'frontend'', for a refusal."""
    return f"the kernel's kind '{kind}'" if known[kind]["definer"] == KERNEL else f"the closed kind '{kind}'"


def hidden(method: Method, known: dict[str, dict]) -> bool:
    """Is this member kept out of info.list and sdk.available()? (A member of a closed kind.)"""
    return bool(method.kind and known.get(method.kind, {}).get("closed"))


# --- what a member looks like to whoever calls it -------------------------------------

def describe(box, method: Method, known: dict[str, dict]) -> dict:
    """One member as kinds.list shows it: its address, parameters with their types
    and Args: lines, a JSON Schema for its arguments, and its meta (the kind's
    defaults under the member's keywords)."""
    docs = args_doc(method.doc)
    params = [{"name": p.name, "type": p.annotation, "default": p.default, "required": not p.has_default
               and not p.name.startswith("*"), "doc": docs.get(p.name, "")} for p in method.parameters]
    return {"name": method.full_name, "capability": method.capability, "method": method.name, "plugin": box.name,
            "tree": box.tree, "label": method.label, "doc": method.doc, "params": params, "schema": schema(method),
            "stream": method.stream, "meta": {**known.get(method.kind, {}).get("meta", {}), **method.meta}}


def schema(method: Method) -> dict:
    """A JSON Schema object for the member's arguments, from the annotation text and
    the docstring's Args: lines. A type the rules below don't cover gets {} (any)."""
    docs = args_doc(method.doc)
    properties, required = {}, []
    for p in method.parameters:
        if p.name.startswith("*"):
            continue
        prop = dict(_type(p.annotation))
        if p.name in docs:
            prop["description"] = docs[p.name]
        if p.has_default:
            prop["default"] = p.default
            if p.default is None and "type" in prop and "null" not in prop["type"]:    # x: str = None
                prop["type"] = [*([prop["type"]] if isinstance(prop["type"], str) else prop["type"]), "null"]
        else:
            required.append(p.name)
        properties[p.name] = prop
    return {"type": "object", "properties": properties, "required": required}


def args_doc(doc: str) -> dict[str, str]:
    """The 'Args:' section of a Google-style docstring: {name: its text}. An entry
    is 'name: text' (or 'name (type): text'); more-indented lines continue it."""
    lines, out = doc.splitlines(), {}
    start = next((i for i, line in enumerate(lines) if line.strip() == "Args:"), None)
    if start is None:
        return out
    name, indent = "", 0
    for line in lines[start + 1:]:
        if not line.strip():
            continue
        if _SECTION.match(line) or not line[0].isspace():
            break                                     # "Returns:" or text at the section's own level
        entry = _ARG_LINE.match(line)
        if entry and (not name or len(entry.group(1)) <= indent):
            name, indent = entry.group(2), len(entry.group(1))
            out[name] = entry.group(3).strip()
        elif name:
            out[name] = (out[name] + " " + line.strip()).strip()
    return out


_SIMPLE = {"str": "string", "int": "integer", "float": "number", "bool": "boolean", "list": "array", "dict": "object",
           "None": "null"}


def _type(annotation: str) -> dict:
    """The schema for one annotation's source text, or {} for one not covered."""
    if not annotation:
        return {}
    try:
        return _node(ast.parse(annotation, mode="eval").body)
    except SyntaxError:
        return {}


def _node(node: ast.AST) -> dict:
    if isinstance(node, ast.Constant) and node.value is None:
        return {"type": "null"}
    if isinstance(node, ast.Name):
        return {"type": _SIMPLE[node.id]} if node.id in _SIMPLE else {}
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):        # X | None
        return _optional(_node(node.left), _node(node.right))
    if isinstance(node, ast.Subscript):
        head = _dotted(node.value)
        inner = list(node.slice.elts) if isinstance(node.slice, ast.Tuple) else [node.slice]
        if head in ("list", "typing.List", "List") and len(inner) == 1:
            return {"type": "array", "items": _node(inner[0])}
        if head in ("dict", "typing.Dict", "Dict") and len(inner) == 2:
            return {"type": "object", "additionalProperties": _node(inner[1])}
        if head in ("Optional", "typing.Optional") and len(inner) == 1:
            return _optional(_node(inner[0]), {"type": "null"})
        if head in ("Literal", "typing.Literal") and all(isinstance(i, ast.Constant) for i in inner):
            return {"enum": [i.value for i in inner]}
    return {}


def _optional(left: dict, right: dict) -> dict:
    """X | None: X's schema, with "null" among its types. Other unions are {} (any)."""
    if right == {"type": "null"}:
        other = left
    elif left == {"type": "null"}:
        other = right
    else:
        return {}
    if "type" in other:
        types = other["type"] if isinstance(other["type"], list) else [other["type"]]
        return {**other, "type": types + ["null"] * ("null" not in types)}
    if "enum" in other:
        return {"enum": other["enum"] + [None] * (None not in other["enum"])}
    return {}
