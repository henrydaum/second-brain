"""Read a plugin's declarations from its source without importing it.

The floor must never run plugin code outside a box, so everything it needs to
decide whether and when a plugin may load — and which calls an approval grant
covers ('grants') — is parsed from the file with 'ast'. read(path) returns a Manifest or
raises ManifestError with a message that names the file and says what to fix.

The parser is deliberately strict: anything it cannot see through (aliased
imports, SDK objects passed around, capability names built at run time,
inheritance chains) is refused rather than guessed at, so that what the
manifest says is exactly what the code does. The box re-checks the provided
methods after import (checkpoint 2) and refuses a plugin that differs.
"""
from __future__ import annotations

import ast
import hashlib
import json
import keyword
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from secondbrain.plugin import NAME_RE, Plugin
from secondbrain.sdk import SDK

DECLARATIONS = ("name", "description", "requires", "pip", "settings")
BASE_NAMES = ("Plugin", "secondbrain.Plugin", "secondbrain.plugin.Plugin")
CAPABILITY_NAMES = ("capability", "secondbrain.capability", "secondbrain.plugin.capability")
HOOKS = ("on_load", "on_unload")
CONTRACT_NAMES = ("Plugin", "capability")
SDK_NAMES = ("Failed", "Denied", "available")   # sdk attributes that are not capabilities

# A method may not be named like anything on the Plugin base class (the
# instance attribute would shadow it), and a capability may not be named like an
# SDK attribute or a Python keyword (sdk.<capability> must resolve).
RESERVED_METHODS = frozenset(a for a in dir(Plugin) if not a.startswith("__"))
RESERVED_CAPABILITIES = frozenset(a for a in dir(SDK) if not a.startswith("_")) | {"plugin"} | frozenset(keyword.kwlist)

PIP_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*(\[[A-Za-z0-9_.,-]+\])?\s*([<>=!~]=?\s*[A-Za-z0-9_.*+!-]+(\s*,\s*[<>=!~]=?\s*[A-Za-z0-9_.*+!-]+)*)?$")


class ManifestError(ValueError):
    pass


@dataclass(frozen=True)
class Parameter:
    name: str
    annotation: str = ""            # source text, e.g. "str", "list[int]"; "" if none
    default: Any = None
    has_default: bool = False


@dataclass(frozen=True)
class Method:
    capability: str                 # "db"
    name: str                       # "insert"
    parameters: tuple[Parameter, ...] = ()
    returns: str = ""               # source text of the return annotation
    doc: str = ""

    @property
    def full_name(self) -> str:     # "db.insert"
        return f"{self.capability}.{self.name}"


@dataclass(frozen=True)
class Manifest:
    path: Path
    name: str
    class_name: str
    description: str = ""
    requires: tuple[str, ...] = ()        # capability names, e.g. ("db",)
    provides: tuple[str, ...] = ()        # capability names, from the @capability marks, in order
    methods: tuple[Method, ...] = ()      # the methods of the provided capabilities
    grants: tuple[str, ...] = ()          # "capability.method" this code calls through the SDK, sorted;
                                          # what the user's approval of this plugin covers
    pip: tuple[str, ...] = ()
    settings: dict[str, dict[str, Any]] = field(default_factory=dict)
    hooks: tuple[str, ...] = ()           # which lifecycle hooks the class defines
    digest: str = ""                      # sha256 of the bytes that were parsed

    @property
    def optional(self) -> tuple[str, ...]:
        """Capabilities this plugin calls but does not require: if one is missing,
        the call raises sdk.Failed and the plugin carries on."""
        return tuple(sorted({g.split(".")[0] for g in self.grants} - set(self.requires) - set(self.provides)))


def read(path: str | Path) -> Manifest:
    path = Path(path)
    try:
        source = path.read_bytes()
    except OSError as e:
        raise ManifestError(f"{path}: cannot read ({e})") from e
    try:
        tree = ast.parse(source, filename=str(path))
    except (SyntaxError, ValueError) as e:
        lineno = getattr(e, "lineno", None)
        where = f"{path}:{lineno}" if lineno else str(path)
        raise ManifestError(f"{where}: syntax error: {getattr(e, 'msg', e)}") from e

    _refuse_aliases(path, tree)
    top_classes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
    classes = [n for n in tree.body if isinstance(n, ast.ClassDef) and _subclasses_plugin(n)]
    for n in tree.body:
        if isinstance(n, ast.ClassDef) and any(_dotted(b) in top_classes and _subclasses_plugin(top_classes[_dotted(b)]) for b in n.bases):
            raise ManifestError(f"{path}:{n.lineno}: '{n.name}' must subclass Plugin directly, not another plugin class")
    if not classes:
        raise ManifestError(f"{path}: no class subclassing Plugin at module level")
    if len(classes) > 1:
        names = ", ".join(c.name for c in classes)
        raise ManifestError(f"{path}: one plugin per file, found {len(classes)}: {names}")
    cls = classes[0]

    decl = _declarations(path, cls)
    name = decl.get("name")
    if not isinstance(name, str) or not NAME_RE.match(name):
        raise ManifestError(f"{path}: 'name' is required and must match {NAME_RE.pattern!r}")
    description = decl.get("description", "")
    if not isinstance(description, str):
        raise ManifestError(f"{path}: 'description' must be a string")
    requires = _names(path, "requires", decl.get("requires", []))
    pip = _str_list(path, "pip", decl.get("pip", []))
    for spec in pip:
        if not PIP_RE.match(spec):
            raise ManifestError(f"{path}: pip entry {spec!r} must be a package name with an optional version, like 'requests>=2'")
    settings = decl.get("settings", {})
    if not isinstance(settings, dict) or not all(isinstance(k, str) and isinstance(v, dict) for k, v in settings.items()):
        raise ManifestError(f"{path}: 'settings' must be a dict of {{name: {{'default': ..., 'description': ...}}}}")
    for key, spec in settings.items():
        if not NAME_RE.match(key):
            raise ManifestError(f"{path}: setting name {key!r} must match {NAME_RE.pattern!r}")
        if "default" not in spec or not _is_json(spec["default"]):
            raise ManifestError(f"{path}: setting '{key}' needs a JSON-shaped 'default'")

    methods, hooks = _methods(path, cls)
    provides = list(dict.fromkeys(m.capability for m in methods))
    for cap in provides:
        if cap in RESERVED_CAPABILITIES:
            raise ManifestError(f"{path}: '{cap}' is a reserved name and cannot be a capability")
    for cap in set(requires) & set(provides):
        raise ManifestError(f"{path}: '{name}' requires '{cap}', which it provides itself")

    return Manifest(
        path=path, name=name, class_name=cls.name, description=description,
        requires=tuple(requires), provides=tuple(provides), methods=tuple(methods),
        grants=tuple(sorted(_grants(path, tree))), pip=tuple(pip), settings=settings,
        hooks=tuple(hooks), digest=hashlib.sha256(source).hexdigest(),
    )


# --- declarations ------------------------------------------------------------

def _declarations(path: Path, cls: ast.ClassDef) -> dict[str, Any]:
    decl: dict[str, Any] = {}
    for node in cls.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            key, value = node.targets[0].id, node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            key, value = node.target.id, node.value
        else:
            continue
        if key not in DECLARATIONS:
            continue
        if key in decl:
            raise ManifestError(f"{path}:{node.lineno}: '{key}' is declared twice")
        try:
            decl[key] = ast.literal_eval(value)
        except ValueError:
            raise ManifestError(f"{path}:{node.lineno}: '{key}' must be a literal") from None
    return decl


def _names(path: Path, key: str, value: Any) -> list[str]:
    names = _str_list(path, key, value)
    for n in names:
        if not NAME_RE.match(n):
            raise ManifestError(f"{path}: '{key}' entry {n!r} must be a capability name matching {NAME_RE.pattern!r} (e.g. 'db', not 'db.insert')")
        if n in RESERVED_CAPABILITIES:
            raise ManifestError(f"{path}: '{n}' is a reserved name and cannot be a capability")
    if len(set(names)) != len(names):
        raise ManifestError(f"{path}: '{key}' lists a capability twice")
    return names


# --- provided methods --------------------------------------------------------

def _methods(path: Path, cls: ast.ClassDef) -> tuple[list[Method], list[str]]:
    methods, hooks, seen = [], [], set()
    for node in cls.body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if node.name in HOOKS:
            hooks.append(node.name)
        marks = [d for d in node.decorator_list if _dotted(d) in CAPABILITY_NAMES]
        if not marks:
            continue
        at = f"{path}:{node.lineno}"
        if isinstance(node, ast.AsyncFunctionDef):
            raise ManifestError(f"{at}: method '{node.name}' cannot be async (yet)")
        if len(node.decorator_list) != 1:
            raise ManifestError(f"{at}: method '{node.name}' may carry no decorator other than @capability")
        cap = _capability_of(at, marks[0], node.name)
        if not NAME_RE.match(node.name):
            raise ManifestError(f"{at}: method '{node.name}' must match {NAME_RE.pattern!r}")
        if node.name in RESERVED_METHODS or node.name in HOOKS:
            raise ManifestError(f"{at}: '{node.name}' is reserved on Plugin; rename the method")
        if node.name in seen:
            raise ManifestError(f"{at}: method '{node.name}' is defined twice")
        seen.add(node.name)
        methods.append(_method(at, cap, node))
    return methods, hooks


def _capability_of(at: str, mark: ast.AST, method: str) -> str:
    if not isinstance(mark, ast.Call):
        raise ManifestError(f"{at}: say which capability '{method}' belongs to, e.g. @capability(\"db\")")
    if mark.keywords or len(mark.args) != 1 or not isinstance(mark.args[0], ast.Constant) or not isinstance(mark.args[0].value, str):
        raise ManifestError(f"{at}: @capability takes only the capability name, e.g. @capability(\"db\") "
                            "(safety is decided by the floor, not the plugin)")
    cap = mark.args[0].value
    if not NAME_RE.match(cap):
        raise ManifestError(f"{at}: capability name {cap!r} must match {NAME_RE.pattern!r} (e.g. 'db')")
    return cap


def _method(at: str, cap: str, node: ast.FunctionDef) -> Method:
    a = node.args
    if a.posonlyargs or not a.args or a.args[0].arg != "self":
        raise ManifestError(f"{at}: '{node.name}' must be a method whose first parameter is self")
    if a.vararg:
        raise ManifestError(f"{at}: '{node.name}' cannot take *{a.vararg.arg}; arguments cross the box as keywords")
    params: list[Parameter] = []
    ordered = a.args[1:] + a.kwonlyargs
    defaults = [None] * (len(a.args) - 1 - len(a.defaults)) + list(a.defaults) + list(a.kw_defaults)
    for arg, default in zip(ordered, defaults):
        has_default = default is not None
        value = None
        if has_default:
            try:
                value = ast.literal_eval(default)
            except ValueError:
                raise ManifestError(f"{at}: default for '{arg.arg}' in '{node.name}' must be a literal") from None
            if not _is_json(value):
                raise ManifestError(f"{at}: default for '{arg.arg}' in '{node.name}' must be JSON-shaped")
        params.append(Parameter(arg.arg, _src(arg.annotation), value, has_default))
    if a.kwarg:
        params.append(Parameter("**" + a.kwarg.arg, _src(a.kwarg.annotation)))
    return Method(cap, node.name, tuple(params), _src(node.returns), ast.get_docstring(node) or "")


# --- grants: what the code calls through the SDK -----------------------------

def _grants(path: Path, tree: ast.Module) -> set[str]:
    """Every 'capability.method' the file reaches for through the SDK.

    The SDK is 'self.sdk', or a local named 'sdk' (sdk = self.sdk, or a
    parameter). Allowed shapes: sdk.<cap>.<method>, sdk.call("<cap>.<method>", ...),
    sdk.Failed / sdk.Denied, and 'sdk = self.sdk'. Anything else — passing the
    SDK or one of its capabilities around, getattr, a computed name — is refused,
    because then the floor could not tell what an approval grant should cover.
    """
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    found: set[str] = set()
    for node in ast.walk(tree):
        line = f"{path}:{getattr(node, 'lineno', '?')}"
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and (node.value == "sdk" or node.value.startswith("sdk.")):
            if not _is_docstring(node, parents):
                raise ManifestError(f"{line}: the string {node.value!r} looks like a way round the SDK rules; write sdk.<capability>.<method>(...)")
        if isinstance(node, ast.Attribute) and node.attr == "sdk" and not (isinstance(node.value, ast.Name) and node.value.id == "self"):
            raise ManifestError(f"{line}: only 'self.sdk' may be used; the floor must see which object is the SDK")
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "__init__" and isinstance(parents.get(node), ast.ClassDef) and _subclasses_plugin(parents[node]):
            raise ManifestError(f"{line}: plugins may not override __init__; do setup in on_load")
        is_self_sdk = (isinstance(node, ast.Attribute) and node.attr == "sdk"
                       and isinstance(node.value, ast.Name) and node.value.id == "self")
        is_name_sdk = isinstance(node, ast.Name) and node.id == "sdk" and isinstance(node.ctx, ast.Load)
        if not (is_self_sdk or is_name_sdk):
            continue
        parent = parents.get(node)
        at = line
        if is_self_sdk and isinstance(parent, (ast.Assign, ast.AnnAssign)) and parent.value is node:
            targets = parent.targets if isinstance(parent, ast.Assign) else [parent.target]
            if all(isinstance(t, ast.Name) and t.id == "sdk" for t in targets):
                continue
        if isinstance(parent, ast.Attribute) and parent.value is node:
            if parent.attr in SDK_NAMES:
                continue
            grand = parents.get(parent)
            if parent.attr == "call" and isinstance(grand, ast.Call) and grand.func is parent:
                first = grand.args[0] if grand.args else None
                if isinstance(first, ast.Constant) and isinstance(first.value, str) and re.fullmatch(r"[a-z][a-z0-9_]*\.[a-z][a-z0-9_]*", first.value):
                    found.add(first.value)
                    continue
                raise ManifestError(f"{at}: sdk.call needs a literal name like \"db.insert\" so the floor can see what it calls")
            if isinstance(grand, ast.Attribute) and grand.value is parent:
                if not (_PART.match(parent.attr) and _PART.match(grand.attr)) or parent.attr in RESERVED_CAPABILITIES:
                    raise ManifestError(f"{at}: 'sdk.{parent.attr}.{grand.attr}' is not a capability method name")
                after = parents.get(grand)
                if isinstance(after, ast.Attribute) and after.value is grand:
                    raise ManifestError(f"{at}: nothing may be read off 'sdk.{parent.attr}.{grand.attr}'; call it")
                found.add(f"{parent.attr}.{grand.attr}")
                continue
            raise ManifestError(f"{at}: use 'sdk.{parent.attr}.<method>(...)' directly; the floor must see which method is called")
        raise ManifestError(f"{at}: the SDK can only be used as sdk.<capability>.<method>(...); "
                            "don't pass it around or store parts of it, so the floor can see what this plugin calls")
    return found


# --- helpers -----------------------------------------------------------------

_PART = re.compile(r"^[a-z][a-z0-9_]*$")


def _is_docstring(node: ast.Constant, parents: dict) -> bool:
    expr = parents.get(node)
    return isinstance(expr, ast.Expr) and isinstance(parents.get(expr), (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))


def _refuse_aliases(path: Path, tree: ast.Module) -> None:
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                if alias.asname and (alias.name in CONTRACT_NAMES or alias.name.startswith("secondbrain")):
                    raise ManifestError(f"{path}:{node.lineno}: do not rename '{alias.name}' on import; the floor must see it by name")
        if isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.Assign)):
            targets = [node.name] if isinstance(node, (ast.FunctionDef, ast.ClassDef)) else [
                t.id for t in node.targets if isinstance(t, ast.Name)]
            for t in targets:
                if t in CONTRACT_NAMES:
                    raise ManifestError(f"{path}:{node.lineno}: '{t}' may not be redefined in a plugin file")


def _subclasses_plugin(cls: ast.ClassDef) -> bool:
    return any(_dotted(b) in BASE_NAMES for b in cls.bases)


def _dotted(node: ast.AST) -> str:
    if isinstance(node, ast.Call):
        node = node.func
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return f"{_dotted(node.value)}.{node.attr}"
    return ""


def _src(node: ast.AST | None) -> str:
    return ast.unparse(node) if node is not None else ""


def _is_json(value: Any) -> bool:
    try:
        json.dumps(value)
    except (TypeError, ValueError):
        return False
    return not isinstance(value, (tuple, set, bytes))


def _str_list(path: Path, key: str, value: Any) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise ManifestError(f"{path}: '{key}' must be a list of strings")
    return value
