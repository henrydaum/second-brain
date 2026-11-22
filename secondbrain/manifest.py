"""Read a plugin's declarations from its source without importing it.

The floor never runs plugin code outside a box, so everything it needs to
decide whether and when a plugin may load — and which calls an approval grant
covers ('grants') — is parsed with 'ast'. read(path) returns a Manifest or
raises ManifestError with a message that names the file and says what to fix.

A plugin is either one file (plugins/notes.py) or a folder whose entry is
plugin.py (plugins/notes/plugin.py) plus helper files it imports with relative
imports (from .parse import split). The reader follows those imports, so the
manifest lists every file that will run in the box, with its sha256, and
'grants' covers the SDK calls in all of them.

The SDK reaches plugin code as an argument — def on_load(self, sdk),
def insert(self, sdk, ...), and helper functions that are handed it. Every use
the reader can see is 'sdk.<capability>.<method>(...)'. It refuses what it
cannot see through (renamed imports, storing the SDK, computed names) rather
than guessing. It is not the security boundary: the floor checks every call
at dispatch time, so anything missed here costs a prompt, never a hole.
"""
from __future__ import annotations

import ast
import hashlib
import json
import keyword
import re
import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from secondbrain.plugin import BUILTIN_MODES, MAX_LABEL, MAX_MEMORY_MB, MAX_TIMEOUT, NAME_RE, Plugin
from secondbrain.sdk import SDK

ENTRY = "plugin.py"                        # the entry file of a folder plugin
DECLARATIONS = ("name", "description", "requires", "pip", "settings", "autoload", "subprocess", "timeout", "memory_mb",
                "min_approval_mode")

BASE_NAMES = ("Plugin", "secondbrain.Plugin", "secondbrain.plugin.Plugin")
CAPABILITY_NAMES = ("capability", "secondbrain.capability", "secondbrain.plugin.capability")
MODE_NAMES = ("approval_mode", "secondbrain.approval_mode", "secondbrain.plugin.approval_mode")
DIALOG_NAMES = ("dialog", "secondbrain.dialog", "secondbrain.plugin.dialog")
POLICY_NAMES = ("policy", "secondbrain.policy", "secondbrain.plugin.policy")
HOOKS = ("on_load", "on_unload")
CONTRACT_NAMES = ("Plugin", "capability", "approval_mode", "dialog", "policy")
SDK_NAMES = ("Failed", "Denied", "available", "ask", "never")   # sdk attributes that are not capabilities

# A method may not be named like anything on the Plugin base class, and a
# capability may not be named like an SDK attribute or a Python keyword
# (sdk.<capability> must resolve).
RESERVED_METHODS = frozenset(a for a in dir(Plugin) if not a.startswith("__"))
RESERVED_CAPABILITIES = frozenset(a for a in dir(SDK) if not a.startswith("_")) | {"plugin"} | frozenset(keyword.kwlist)

PIP_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*(\[[A-Za-z0-9_.,-]+\])?\s*([<>=!~]=?\s*[A-Za-z0-9_.*+!-]+(\s*,\s*[<>=!~]=?\s*[A-Za-z0-9_.*+!-]+)*)?$")
_PART = re.compile(r"^[a-z][a-z0-9_]*$")
_METHOD_RE = re.compile(r"^[a-z][a-z0-9_]*\.[a-z][a-z0-9_]*$")     # "notes.delete"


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
    parameters: tuple[Parameter, ...] = ()   # not counting self and sdk
    returns: str = ""               # source text of the return annotation
    doc: str = ""
    label: str = ""                 # what it does in plain words ("add a row to a table"); "" if not given

    @property
    def full_name(self) -> str:     # "db.insert"
        return f"{self.capability}.{self.name}"


@dataclass(frozen=True)
class Mode:
    """An approval mode a plugin offers: @approval_mode("name") on def method(self, sdk, question)."""
    name: str                       # "careful"
    method: str                     # the Python method implementing it
    doc: str = ""                   # its docstring: what the mode does, for the person choosing


@dataclass(frozen=True)
class Policy:
    """A plugin's own rule for one of its methods: @policy("notes.delete") on
    def method(self, sdk, request)."""
    method: str                     # the method it judges, by full name: "notes.delete"
    name: str                       # the Python method implementing it
    doc: str = ""                   # its docstring: what it allows, asks about and refuses


@dataclass(frozen=True)
class Manifest:
    path: Path                            # the file, or the folder
    name: str
    class_name: str
    root: Path                            # the folder the plugin's files live in
    entry: str                            # the entry file, relative to root
    files: dict[str, str] = field(default_factory=dict)   # relative path -> sha256, entry first
    description: str = ""
    requires: tuple[str, ...] = ()        # capability names, e.g. ("db",)
    provides: tuple[str, ...] = ()        # capability names, from the @capability marks, in order
    methods: tuple[Method, ...] = ()      # the methods of the provided capabilities
    grants: tuple[str, ...] = ()          # "capability.method" the code calls through the SDK, sorted;
                                          # what the user's approval of this plugin covers
    pip: tuple[str, ...] = ()
    settings: dict[str, dict[str, Any]] = field(default_factory=dict)
    hooks: tuple[str, ...] = ()           # which lifecycle hooks the class defines
    digest: str = ""                      # one sha256 over all files: changes if any file changes
    modes: tuple[Mode, ...] = ()          # the approval modes it offers (@approval_mode)
    dialog: str = ""                      # its @dialog method: it can put dialogs to a person
    policies: tuple[Policy, ...] = ()     # its own rules for its methods (@policy)
    autoload: bool = True                 # False: loaded only on request
    subprocess: bool = False              # True: always its own process
    timeout: float = 300.0                # seconds one call into it may run
    memory_mb: int = 4096                 # its memory ceiling in its own process
    min_approval_mode: str = ""           # a mode its work also runs under: "", "lockdown", "ask" or a plugin's mode

    @property
    def optional(self) -> tuple[str, ...]:
        """Capabilities this plugin calls but does not require: if one is missing,
        the call raises sdk.Failed and the plugin carries on. (Core capabilities
        such as log are always there, so they show up here too.)"""
        return tuple(sorted({g.split(".")[0] for g in self.grants} - set(self.requires) - set(self.provides)))

    def defaults(self) -> dict[str, Any]:
        return {k: spec["default"] for k, spec in self.settings.items()}


@dataclass(frozen=True)
class ScriptManifest:
    """A script: one .py file with a module-level entry function, main(sdk, **kwargs).
    It may declare its own limits at module level: timeout = 300, memory_mb = 512."""
    path: Path
    root: Path
    entry: str
    files: dict[str, str]
    grants: tuple[str, ...]
    functions: tuple[str, ...]            # module-level functions taking sdk first: possible entry points
    digest: str
    doc: str = ""                         # the module docstring: what the script is for
    timeout: float = 60.0                 # seconds one run may take
    memory_mb: int = 4096                 # its memory ceiling (the same default as a plugin's)


def read(path: str | Path) -> Manifest:
    """Read a plugin: a .py file, or a folder holding plugin.py."""
    path = Path(path)
    if path.is_dir():
        root, entry, folder = path, ENTRY, True
        if not (path / ENTRY).is_file():
            raise ManifestError(f"{path}: a folder plugin needs an entry file named {ENTRY}")
    else:
        root, entry, folder = path.parent, path.name, False
    trees = _collect(root, entry, folder)
    where = root / entry
    tree = trees[entry]

    _refuse_aliases(where, tree)
    top_classes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
    classes = [n for n in tree.body if isinstance(n, ast.ClassDef) and _subclasses_plugin(n)]
    for n in tree.body:
        if isinstance(n, ast.ClassDef) and any(_dotted(b) in top_classes and _subclasses_plugin(top_classes[_dotted(b)]) for b in n.bases):
            raise ManifestError(f"{where}:{n.lineno}: '{n.name}' must subclass Plugin directly, not another plugin class")
    if not classes:
        raise ManifestError(f"{where}: no class subclassing Plugin at module level")
    if len(classes) > 1:
        names = ", ".join(c.name for c in classes)
        raise ManifestError(f"{where}: one plugin per file, found {len(classes)}: {names}")
    cls = classes[0]

    decl = _declarations(where, cls)
    name = decl.get("name")
    if not isinstance(name, str) or not NAME_RE.match(name):
        raise ManifestError(f"{where}: 'name' is required and must match {NAME_RE.pattern!r}")
    description = decl.get("description", "")
    if not isinstance(description, str):
        raise ManifestError(f"{where}: 'description' must be a string")
    requires = _names(where, "requires", decl.get("requires", []))
    pip = _str_list(where, "pip", decl.get("pip", []))
    for spec in pip:
        if not PIP_RE.match(spec):
            raise ManifestError(f"{where}: pip entry {spec!r} must be a package name with an optional version, like 'requests>=2'")
    settings = decl.get("settings", {})
    if not isinstance(settings, dict) or not all(isinstance(k, str) and isinstance(v, dict) for k, v in settings.items()):
        raise ManifestError(f"{where}: 'settings' must be a dict of {{name: {{'default': ..., 'description': ...}}}}")
    for key, spec in settings.items():
        if not NAME_RE.match(key):
            raise ManifestError(f"{where}: setting name {key!r} must match {NAME_RE.pattern!r}")
        if "default" not in spec or not _is_json(spec["default"]):
            raise ManifestError(f"{where}: setting '{key}' needs a JSON-shaped 'default'")

    methods, hooks, modes, dialog, policies = _methods(where, cls)
    autoload, subprocess = decl.get("autoload", True), decl.get("subprocess", False)
    if not isinstance(autoload, bool) or not isinstance(subprocess, bool):
        raise ManifestError(f"{where}: 'autoload' and 'subprocess' must be True or False")
    timeout, memory_mb = decl.get("timeout", 300.0), decl.get("memory_mb", 4096)
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not 0 < timeout <= MAX_TIMEOUT:
        raise ManifestError(f"{where}: 'timeout' must be a number of seconds above 0 and at most {MAX_TIMEOUT:g}")
    if isinstance(memory_mb, bool) or not isinstance(memory_mb, int) or not 64 <= memory_mb <= MAX_MEMORY_MB:
        raise ManifestError(f"{where}: 'memory_mb' must be a whole number of megabytes from 64 to {MAX_MEMORY_MB}")
    minimum = decl.get("min_approval_mode", "")
    if not isinstance(minimum, str) or (minimum and not NAME_RE.match(minimum)) or minimum == "yolo":
        raise ManifestError(f"{where}: 'min_approval_mode' must name an approval mode its work also runs under — "
                            "\"lockdown\", \"ask\" or a plugin's mode (yolo would add nothing); leave it out for none")
    provides = list(dict.fromkeys(m.capability for m in methods))
    for cap in provides:
        if cap in RESERVED_CAPABILITIES:
            raise ManifestError(f"{where}: '{cap}' is a reserved name and cannot be a capability")
    for cap in set(requires) & set(provides):
        raise ManifestError(f"{where}: '{name}' requires '{cap}', which it provides itself")

    grants: set[str] = set()
    for rel, t in trees.items():
        grants |= _grants(root / rel, t)
    files = {rel: _sha(root / rel) for rel in trees}
    return Manifest(
        path=path, name=name, class_name=cls.name, root=root, entry=entry, files=files,
        description=description, requires=tuple(requires), provides=tuple(provides),
        methods=tuple(methods), grants=tuple(sorted(grants)), pip=tuple(pip), settings=settings,
        hooks=tuple(hooks), digest=_digest(files), modes=tuple(modes), dialog=dialog, policies=tuple(policies),
        autoload=autoload, subprocess=subprocess, timeout=float(timeout), memory_mb=memory_mb,
        min_approval_mode=minimum,
    )


def read_script(path: str | Path) -> ScriptManifest:
    """Read a script: one file, entry functions at module level taking sdk first."""
    path = Path(path)
    trees = _collect(path.parent, path.name, folder=False)
    tree = trees[path.name]
    _refuse_aliases(path, tree)
    entries = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
               and n.args.args and n.args.args[0].arg == "sdk"]
    for n in entries:
        _not_async(f"{path}:{n.lineno}", n, f"def {n.name}(sdk, ...):")
    functions = tuple(n.name for n in entries)
    # Its limits are module-level assignments of plain literals (timeout = 300),
    # read here without running the code — the way a plugin's class attributes are.
    limits: dict[str, Any] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            key, value = node.targets[0].id, node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            key, value = node.target.id, node.value
        else:
            continue
        if key not in ("timeout", "memory_mb"):
            continue
        if key in limits:
            raise ManifestError(f"{path}:{node.lineno}: '{key}' is declared twice")
        try:
            limits[key] = ast.literal_eval(value)
        except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
            raise ManifestError(f"{path}:{node.lineno}: '{key}' must be a plain number, e.g. {key} = 300") from None
    timeout, memory_mb = limits.get("timeout", 60.0), limits.get("memory_mb", 4096)
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not 0 < timeout <= MAX_TIMEOUT:
        raise ManifestError(f"{path}: 'timeout' must be a number of seconds above 0 and at most {MAX_TIMEOUT:g}")
    if isinstance(memory_mb, bool) or not isinstance(memory_mb, int) or not 64 <= memory_mb <= MAX_MEMORY_MB:
        raise ManifestError(f"{path}: 'memory_mb' must be a whole number of megabytes from 64 to {MAX_MEMORY_MB}")
    files = {path.name: _sha(path)}
    return ScriptManifest(path=path, root=path.parent, entry=path.name, files=files,
                          grants=tuple(sorted(_grants(path, tree))), functions=functions, digest=_digest(files),
                          doc=ast.get_docstring(tree) or "", timeout=float(timeout), memory_mb=memory_mb)


# --- files -------------------------------------------------------------------

def _collect(root: Path, entry: str, folder: bool) -> dict[str, ast.Module]:
    """Parse the entry file and every file it reaches by relative import."""
    trees: dict[str, ast.Module] = {}
    todo = [entry]
    while todo:
        rel = todo.pop(0)
        if rel in trees:
            continue
        path = root / rel
        if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
            raise ManifestError(f"{path}: plugin files may not be symlinks or lie outside the plugin's folder")
        trees[rel] = tree = _parse(path)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level:
                if not folder:
                    raise ManifestError(f"{path}:{node.lineno}: a single-file plugin has no files beside it to import; "
                                        f"make it a folder with {ENTRY} and its helpers")
                todo += _resolve(root, rel, node)
    return trees


def _resolve(root: Path, rel: str, node: ast.ImportFrom) -> list[str]:
    """Which files 'from .x import y' in file rel refers to, relative to root."""
    at = f"{root / rel}:{node.lineno}"
    base = Path(rel).parent
    for _ in range(node.level - 1):
        if base == Path("."):
            raise ManifestError(f"{at}: relative import climbs out of the plugin's folder")
        base = base.parent
    parts = node.module.split(".") if node.module else []
    found = []
    target = base.joinpath(*parts) if parts else base
    module = _module_file(root, target)
    if parts:
        if module is None:
            raise ManifestError(f"{at}: cannot find '{'.' * node.level}{node.module}' in the plugin's folder")
        found.append(module)
    elif (root / target / "__init__.py").is_file():
        found.append((target / "__init__.py").as_posix())
    for alias in node.names:                    # from .pkg import sub  -> pkg/sub.py, if it is a module
        sub = _module_file(root, target / alias.name)
        if sub:
            found.append(sub)
        elif not parts and not (root / target / "__init__.py").is_file():
            raise ManifestError(f"{at}: cannot find '{'.' * node.level}{alias.name}' in the plugin's folder")
    return found


def _module_file(root: Path, target: Path) -> str | None:
    if (root / target).with_suffix(".py").is_file():
        return target.with_suffix(".py").as_posix()
    if (root / target / "__init__.py").is_file():
        return (target / "__init__.py").as_posix()
    return None


def _parse(path: Path) -> ast.Module:
    try:
        source = path.read_bytes()
    except OSError as e:
        raise ManifestError(f"{path}: cannot read ({e})") from e
    try:
        return ast.parse(source, filename=str(path))
    except (SyntaxError, ValueError) as e:
        lineno = getattr(e, "lineno", None)
        where = f"{path}:{lineno}" if lineno else str(path)
        raise ManifestError(f"{where}: syntax error: {getattr(e, 'msg', e)}") from e


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _digest(files: dict[str, str]) -> str:
    return hashlib.sha256("\n".join(f"{k}:{v}" for k, v in sorted(files.items())).encode()).hexdigest()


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
        except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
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


# --- provided methods and hooks ---------------------------------------------

def _methods(path: Path, cls: ast.ClassDef) -> tuple[list[Method], list[str], list[Mode], str, list[Policy]]:
    methods, hooks, modes, policies, seen = [], [], [], [], set()
    dialog = ""
    for node in cls.body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        at = f"{path}:{node.lineno}"
        if node.name == "__init__":
            raise ManifestError(f"{at}: plugins may not override __init__; do setup in on_load(self, sdk)")
        if node.name in HOOKS:
            _not_async(at, node, f"def {node.name}(self, sdk):")
            a = node.args
            if [x.arg for x in a.args] != ["self", "sdk"] or a.vararg or a.kwarg or a.kwonlyargs or a.posonlyargs:
                raise ManifestError(f"{at}: {node.name} must be written 'def {node.name}(self, sdk):'")
            hooks.append(node.name)
        if any(_dotted(d) in DIALOG_NAMES for d in node.decorator_list):
            if dialog:
                raise ManifestError(f"{at}: a plugin has one @dialog method; '{dialog}' is already it")
            dialog = _dialog(at, node)
            continue
        mode_marks = [d for d in node.decorator_list if _dotted(d) in MODE_NAMES]
        if mode_marks:
            modes.append(_mode(at, node, mode_marks, modes))
            continue
        policy_marks = [d for d in node.decorator_list if _dotted(d) in POLICY_NAMES]
        if policy_marks:
            policies.append(_policy(at, node, policy_marks, policies))
            continue
        marks = [d for d in node.decorator_list if _dotted(d) in CAPABILITY_NAMES]
        if not marks:
            continue
        _not_async(at, node, f"def {node.name}(self, sdk, ...):")
        if len(node.decorator_list) != 1:
            raise ManifestError(f"{at}: method '{node.name}' may carry no decorator other than @capability")
        cap, label = _capability_of(at, marks[0], node.name)
        if not NAME_RE.match(node.name):
            raise ManifestError(f"{at}: method '{node.name}' must match {NAME_RE.pattern!r}")
        if node.name in RESERVED_METHODS or node.name in HOOKS:
            raise ManifestError(f"{at}: '{node.name}' is reserved on Plugin; rename the method")
        if node.name in seen:
            raise ManifestError(f"{at}: method '{node.name}' is defined twice")
        seen.add(node.name)
        methods.append(dataclasses.replace(_method(at, cap, node), label=label))
    for mode in modes:
        if mode.method in seen:
            raise ManifestError(f"{path}: method '{mode.method}' is defined twice")
    provided = {m.full_name for m in methods}
    for p in policies:
        if p.name in seen:
            raise ManifestError(f"{path}: method '{p.name}' is defined twice")
        if p.method not in provided:       # a policy judges one of its own plugin's methods, not another's
            raise ManifestError(f"{path}: @policy(\"{p.method}\") on '{p.name}' names no @capability method of this class; "
                                f"a policy judges a method of its own plugin, e.g. @policy(\"{next(iter(provided), 'notes.delete')}\")")
    return methods, hooks, modes, dialog, policies


def _not_async(at: str, node: ast.FunctionDef | ast.AsyncFunctionDef, shape: str) -> None:
    """The floor calls hooks, methods and script functions without awaiting them: an
    async one would hand back a coroutine that never runs."""
    if isinstance(node, ast.AsyncFunctionDef):
        raise ManifestError(f"{at}: '{node.name}' is async; write it as a plain def: '{shape}' "
                            "(the floor does not await it, so an async one would never run)")


def _dialog(at: str, node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    """@dialog on def method(self, sdk, dialog)."""
    _not_async(at, node, f"def {node.name}(self, sdk, dialog):")
    if len(node.decorator_list) != 1 or isinstance(node.decorator_list[0], ast.Call):
        raise ManifestError(f"{at}: write @dialog alone, with no arguments and no other decorator")
    if node.name in RESERVED_METHODS or node.name in HOOKS:
        raise ManifestError(f"{at}: '{node.name}' is reserved on Plugin; rename the method")
    a = node.args
    if [x.arg for x in a.args][:2] != ["self", "sdk"] or len(a.args) != 3 or a.vararg or a.kwarg \
            or a.kwonlyargs or a.posonlyargs or a.defaults:
        raise ManifestError(f"{at}: the @dialog method must be written 'def {node.name}(self, sdk, dialog):'")
    return node.name


def _mode(at: str, node: ast.FunctionDef | ast.AsyncFunctionDef, marks: list, earlier: list[Mode]) -> Mode:
    """@approval_mode("name") on def method(self, sdk, question)."""
    _not_async(at, node, f"def {node.name}(self, sdk, question):")
    if len(node.decorator_list) != 1:
        raise ManifestError(f"{at}: '{node.name}' may carry @approval_mode and no other decorator")
    mark = marks[0]
    if not (isinstance(mark, ast.Call) and not mark.keywords and len(mark.args) == 1
            and isinstance(mark.args[0], ast.Constant) and isinstance(mark.args[0].value, str)):
        raise ManifestError(f"{at}: @approval_mode takes only the mode's name, e.g. @approval_mode(\"careful\")")
    name = mark.args[0].value
    if not NAME_RE.match(name):
        raise ManifestError(f"{at}: approval mode name {name!r} must match {NAME_RE.pattern!r}")
    if name in BUILTIN_MODES:
        raise ManifestError(f"{at}: '{name}' is one of the floor's own approval modes; choose another name")
    if any(m.name == name for m in earlier):
        raise ManifestError(f"{at}: approval mode '{name}' is offered twice")
    if node.name in RESERVED_METHODS or node.name in HOOKS:
        raise ManifestError(f"{at}: '{node.name}' is reserved on Plugin; rename the method")
    a = node.args
    if [x.arg for x in a.args][:2] != ["self", "sdk"] or len(a.args) != 3 or a.vararg or a.kwarg \
            or a.kwonlyargs or a.posonlyargs or a.defaults:
        raise ManifestError(f"{at}: an approval mode must be written 'def {node.name}(self, sdk, question):'")
    return Mode(name, node.name, ast.get_docstring(node) or "")


def _policy(at: str, node: ast.FunctionDef | ast.AsyncFunctionDef, marks: list, earlier: list[Policy]) -> Policy:
    """@policy("cap.method") on def method(self, sdk, request)."""
    _not_async(at, node, f"def {node.name}(self, sdk, request):")
    if len(node.decorator_list) != 1:
        raise ManifestError(f"{at}: '{node.name}' may carry @policy and no other decorator")
    mark = marks[0]
    if not (isinstance(mark, ast.Call) and not mark.keywords and len(mark.args) == 1
            and isinstance(mark.args[0], ast.Constant) and isinstance(mark.args[0].value, str)):
        raise ManifestError(f"{at}: @policy takes only the method it judges, e.g. @policy(\"notes.delete\")")
    method = mark.args[0].value
    if not _METHOD_RE.match(method):
        raise ManifestError(f"{at}: @policy must name a method by its full name, like \"notes.delete\", not {method!r}")
    if any(p.method == method for p in earlier):
        raise ManifestError(f"{at}: '{method}' already has a policy; a method has one policy")
    if node.name in RESERVED_METHODS or node.name in HOOKS:
        raise ManifestError(f"{at}: '{node.name}' is reserved on Plugin; rename the method")
    a = node.args
    if [x.arg for x in a.args] != ["self", "sdk", "request"] or a.vararg or a.kwarg \
            or a.kwonlyargs or a.posonlyargs or a.defaults:
        raise ManifestError(f"{at}: a policy must be written 'def {node.name}(self, sdk, request):'")
    return Policy(method, node.name, ast.get_docstring(node) or "")


def _capability_of(at: str, mark: ast.AST, method: str) -> tuple[str, str]:
    """The capability name and the optional label: @capability("db", label="add a row")."""
    if not isinstance(mark, ast.Call):
        raise ManifestError(f"{at}: say which capability '{method}' belongs to, e.g. @capability(\"db\")")
    extra = [k for k in mark.keywords if k.arg != "label"]
    if extra or len(mark.args) != 1 or not isinstance(mark.args[0], ast.Constant) or not isinstance(mark.args[0].value, str):
        raise ManifestError(f"{at}: @capability takes the capability name and, if you like, a label: "
                            f"@capability(\"db\", label=\"add a row to a table\") (safety is decided by the floor, "
                            "not the plugin)")
    cap = mark.args[0].value
    if not NAME_RE.match(cap):
        raise ManifestError(f"{at}: capability name {cap!r} must match {NAME_RE.pattern!r} (e.g. 'db')")
    label = ""
    for k in mark.keywords:
        if not (isinstance(k.value, ast.Constant) and isinstance(k.value.value, str)):
            raise ManifestError(f"{at}: the label of '{method}' must be plain text, e.g. label=\"add a row to a table\"")
        label = k.value.value.strip()
        if "\n" in label or len(label) > MAX_LABEL:
            raise ManifestError(f"{at}: the label of '{method}' must be a few words on one line, at most {MAX_LABEL} "
                                "characters")
    return cap, label


def _method(at: str, cap: str, node: ast.FunctionDef) -> Method:
    a = node.args
    if a.posonlyargs or len(a.args) < 2 or a.args[0].arg != "self" or a.args[1].arg != "sdk":
        raise ManifestError(f"{at}: '{node.name}' must start 'def {node.name}(self, sdk, ...)'")
    if a.vararg:
        raise ManifestError(f"{at}: '{node.name}' cannot take *{a.vararg.arg}; arguments cross the box as JSON")
    params: list[Parameter] = []
    ordered = a.args[2:] + a.kwonlyargs
    if len(a.defaults) > len(a.args) - 2:
        raise ManifestError(f"{at}: 'sdk' cannot have a default")
    defaults = [None] * (len(a.args) - 2 - len(a.defaults)) + list(a.defaults) + list(a.kw_defaults)
    for arg, default in zip(ordered, defaults):
        has_default = default is not None
        value = None
        if has_default:
            try:
                value = ast.literal_eval(default)
            except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
                raise ManifestError(f"{at}: default for '{arg.arg}' in '{node.name}' must be a literal") from None
            if not _is_json(value):
                raise ManifestError(f"{at}: default for '{arg.arg}' in '{node.name}' must be JSON-shaped")
        params.append(Parameter(arg.arg, _src(arg.annotation), value, has_default))
    if a.kwarg:
        params.append(Parameter("**" + a.kwarg.arg, _src(a.kwarg.annotation)))
    return Method(cap, node.name, tuple(params), _src(node.returns), ast.get_docstring(node) or "")


# --- grants: what the code calls through the SDK -----------------------------

def _grants(path: Path, tree: ast.Module) -> set[str]:
    """Every 'capability.method' a file reaches for through the SDK.

    The SDK is the name 'sdk' — a parameter. Allowed uses:
      sdk.<cap>.<method>(...)          the normal call
      sdk.call("<cap>.<method>", ...)  the same, by literal name
      sdk.Failed / sdk.Denied / sdk.available()
      f(sdk), f(x, sdk=sdk)            handing it to a helper
      Thread(target=f, args=(sdk,))    ... including in a tuple of arguments
    Refused: assigning it or parts of it anywhere, self.sdk, computed names —
    each would hide a call from the approval grant.
    """
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    found: set[str] = set()
    for node in ast.walk(tree):
        at = f"{path}:{getattr(node, 'lineno', '?')}"
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and (node.value == "sdk" or node.value.startswith("sdk.")):
            if not _is_docstring(node, parents):
                raise ManifestError(f"{at}: the string {node.value!r} looks like a way round the SDK rules; write sdk.<capability>.<method>(...)")
        if isinstance(node, ast.Attribute) and node.attr == "sdk":
            raise ManifestError(f"{at}: there is no '.sdk' attribute; sdk is passed to each method as an argument, e.g. def on_load(self, sdk)")
        if not (isinstance(node, ast.Name) and node.id == "sdk"):
            continue
        if not isinstance(node.ctx, ast.Load):
            raise ManifestError(f"{at}: don't assign to 'sdk'; it is handed to your method as an argument")
        parent = parents.get(node)
        if isinstance(parent, (ast.Tuple, ast.List)):      # Thread(target=f, args=(sdk,))
            holder = parents.get(parent)
            if isinstance(holder, ast.keyword) or (isinstance(holder, ast.Call) and parent in holder.args):
                continue
        if isinstance(parent, ast.keyword) or (isinstance(parent, ast.Call) and node in parent.args):
            continue                                   # passing it to a helper function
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
        raise ManifestError(f"{at}: sdk can be used as sdk.<capability>.<method>(...) or handed to a function; "
                            "don't store it or pass it around otherwise, so the floor can see what this plugin calls")
    return found


# --- helpers -----------------------------------------------------------------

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
