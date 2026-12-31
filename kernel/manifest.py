"""Read a plugin's declarations from its source without importing it.

Everything the kernel needs to decide whether and when a plugin may load, and
which calls an approval covers ('grants'), is parsed with 'ast'. read(path)
returns a Manifest or raises ManifestError naming the file and what to fix. A
plugin is one file, or a folder whose entry is plugin.py plus the helpers it
imports relatively. The reader refuses what it cannot see through (renamed
imports, a stored SDK, computed names) rather than guessing. It is not the
security boundary: every call is checked at dispatch time; a miss costs a prompt.
"""
from __future__ import annotations

import ast
import hashlib
import keyword
import re
import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from kernel.plugin import EVENTS, MAX_LABEL, MAX_MEMORY_MB, MAX_TIMEOUT, NAME_RE, OBSERVED_RE, Plugin
from kernel.sdk import SDK
from kernel import security, values

ENTRY = "plugin.py"                        # the entry file of a folder plugin
MEMORY_MB = 4096                           # memory ceiling for a process box that declares none (Linux)
SCRIPT_ENTRY = "main.py"                   # the entry file of a folder script
DECLARATIONS = ("name", "description", "requires", "pip", "settings", "subprocess", "timeout", "memory_mb",
                "kinds", "storage", "pre_approve")
SCRIPT_DECLARATIONS = ("timeout", "memory_mb", "pre_approve", "pip")     # a script's, at module level ('pip' to refuse it)

HOOKS = ("on_load", "on_unload", "on_install", "on_uninstall")
CONTRACT_NAMES = ("Plugin", "capability", "observe", "policy")      # what the reader looks for, by these names alone
SDK_NAMES = ("Failed", "Denied", "available", "ask", "never", "caller", "context", "scope", "node")   # sdk attributes that are not capabilities
KIND_GRANT = "kind:"          # a grant "kind:tool": the code calls members of the kind 'tool' chosen at run time
KIND_CALLS = ("kinds.call",)  # calling through a kind takes a literal kind name (kinds.list takes any: listing reaches nothing)
KIND_KEYS = ("description", "params", "methods", "required", "meta", "closed")   # what a kind's definition may hold

# A method may not be named like anything on the Plugin base class, and a
# capability may not be named like an SDK attribute or a Python keyword
# (sdk.<capability> must resolve).
RESERVED_METHODS = frozenset(a for a in dir(Plugin) if not a.startswith("__"))
RESERVED_CAPABILITIES = frozenset(a for a in dir(SDK) if not a.startswith("_")) | {"plugin"} | frozenset(keyword.kwlist)

PIP_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*(\[[A-Za-z0-9_.,-]+\])?\s*([<>=!~]=?\s*[A-Za-z0-9_.*+!-]+(\s*,\s*[<>=!~]=?\s*[A-Za-z0-9_.*+!-]+)*)?$")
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
    kind: str = ""                  # what it is for ("tool", "dialog"), as some plugin's 'kinds' defines it; "" if nothing
    meta: dict = field(default_factory=dict, compare=False)   # its data for that kind: the other @capability keywords
    stream: bool = False            # it yields: a caller gets a stream

    @property
    def full_name(self) -> str:     # "db.insert"
        return f"{self.capability}.{self.name}"

    def data(self) -> dict[str, Any]:
        """The method as plain data, the same wherever it is shown: info.describe, plugins.describe, kinds.list."""
        return {"name": self.full_name, "label": self.label, "doc": self.doc, "returns": self.returns,
                "kind": self.kind, "stream": self.stream,
                "parameters": [{"name": p.name, "annotation": p.annotation, "default": p.default,
                                "required": not p.has_default and not p.name.startswith("*")} for p in self.parameters]}


@dataclass(frozen=True)
class Policy:
    """A plugin's own rule for one of its methods: @policy("notes.delete") on
    def method(self, sdk, request)."""
    method: str                     # the method it judges, by full name: "notes.delete"
    name: str                       # the Python method implementing it
    doc: str = ""                   # its docstring: what it allows, asks about and refuses


@dataclass(frozen=True)
class Observer:
    """@observe("fs.write", "plugins") on def method(self, sdk, event)."""
    names: tuple[str, ...]          # the calls ("fs.write", "fs.*", "*") and events ("plugins") it hears
    name: str                       # the Python method that hears them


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
    kinds: dict[str, dict[str, Any]] = field(default_factory=dict)   # the kinds of method it defines (Plugin.kinds)
    policies: tuple[Policy, ...] = ()     # its own rules for its methods (@policy)
    observers: tuple[Observer, ...] = ()  # what it hears about after the fact (@observe)
    subprocess: bool = False              # True: always its own process
    timeout: float | None = None          # seconds one call into it (or one run of a script) may take; None: the kernel's CALL_TIMEOUT
    memory_mb: int = MEMORY_MB            # its memory ceiling in its own process
    storage: bool = False                 # True: a folder of its own, made at install, deleted at uninstall
    pre_approve: dict[str, tuple[str, ...]] = field(default_factory=dict)   # what it asks to be always allowed (_pre_approve)

    def described(self) -> list[dict[str, Any]]:
        """The provided methods as plain data. 'policy' is what the plugin's own rule for a method says of
        itself: its docstring, True if it has none, False if there is no rule."""
        rules = {p.method: p.doc or True for p in self.policies}
        return [{**m.data(), "policy": rules.get(m.full_name, False)} for m in self.methods]


@dataclass(frozen=True)
class ScriptManifest(Manifest):
    """A script: a .py file with a module-level entry function, main(sdk, **kwargs),
    or a folder holding main.py and the helper files it imports (from .helper
    import x), as a plugin folder holds plugin.py. It may import the scripts
    beside it too (from scripts.find import main), checked as its own files are.
    It may declare its own limits at module level: timeout = 300, memory_mb = 512,
    and what it asks to be always allowed: pre_approve = {...}, as a plugin does."""
    functions: tuple[str, ...] = ()       # module-level functions taking sdk first: possible entry points
    doc: str = ""                         # the module docstring: what the script is for


def read(path: str | Path) -> Manifest:
    """Read a plugin: a .py file, or a folder holding plugin.py."""
    path = Path(path)
    root, entry, _, trees = _collect(path)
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
    for n in tree.body:                   # a script's limits are module-level lines; a plugin's are in its class
        for t in (n.targets if isinstance(n, ast.Assign) else [n.target] if isinstance(n, ast.AnnAssign) else ()):
            if isinstance(t, ast.Name) and t.id in SCRIPT_DECLARATIONS:
                raise ManifestError(f"{where}:{n.lineno}: '{t.id}' at module level is ignored; declare it inside class {cls.name}")

    decl, lines = _declarations(where, cls)

    def at(key: str) -> str:              # "file:line" of a declaration, for an error about it (the class's line if left out)
        return f"{where}:{lines.get(key, cls.lineno)}"
    name = decl.get("name")
    if not isinstance(name, str) or not NAME_RE.match(name):
        raise ManifestError(f"{at('name')}: 'name' is required and must match {NAME_RE.pattern!r}")
    if name in ("user", "kernel", "plugin"):       # what sdk.caller says when no plugin called; "kernel" also owns settings
        raise ManifestError(f"{at('name')}: '{name}' is a reserved name; call the plugin something else")
    description = decl.get("description", "")
    if not isinstance(description, str):
        raise ManifestError(f"{at('description')}: 'description' must be a string")
    requires = _names(at("requires"), "requires", decl.get("requires", []))
    pip = _str_list(at("pip"), "pip", decl.get("pip", []))
    for spec in pip:
        if not PIP_RE.match(spec):
            raise ManifestError(f"{at('pip')}: pip entry {spec!r} must be a package name with an optional version, like 'requests>=2'")
    settings = decl.get("settings", {})
    if not isinstance(settings, dict) or not all(isinstance(k, str) and isinstance(v, dict) for k, v in settings.items()):
        raise ManifestError(f"{at('settings')}: 'settings' must be a dict of {{name: {{'default': ..., 'description': ...}}}}")
    for key, spec in settings.items():
        if not NAME_RE.match(key):
            raise ManifestError(f"{at('settings')}: setting name {key!r} must match {NAME_RE.pattern!r}")
        try:
            settings[key] = values.declare(spec)                                       # a schema: kernel/values.py
            if "default" not in spec:
                raise ValueError("it needs a 'default'")
            if values.has_secret(spec) and not spec.get("writeOnly"):
                raise ValueError("a setting is secret as a whole: put 'writeOnly' on the setting itself")
        except ValueError as e:
            raise ManifestError(f"{at('settings')}: setting '{key}': {e}") from None
        if spec.get("writeOnly"):
            values.SECRETS.add(f"{name}.{key}")

    methods, hooks, policies, observers = _methods(where, cls)
    kinds = _kinds(at("kinds"), decl.get("kinds", {}))
    for key in ("subprocess", "storage"):
        if not isinstance(decl.get(key, False), bool):
            raise ManifestError(f"{at(key)}: '{key}' must be True or False")
    provides = list(dict.fromkeys(m.capability for m in methods))
    for cap in provides:
        if cap in RESERVED_CAPABILITIES or cap == "kinds":       # "kinds" is the kernel's built-in about kinds
            raise ManifestError(f"{where}: '{cap}' is a reserved name and cannot be a capability")
    for cap in set(requires) & set(provides):
        raise ManifestError(f"{where}: '{name}' requires '{cap}', which it provides itself")

    return Manifest(
        path=path, name=name, class_name=cls.name, entry=entry,
        description=description, requires=tuple(requires), provides=tuple(provides),
        methods=tuple(methods), pip=tuple(pip), settings=settings, hooks=tuple(hooks),
        kinds=kinds, policies=tuple(policies), observers=tuple(observers),
        subprocess=decl.get("subprocess", False), storage=decl.get("storage", False),
        **_alike(where, root, trees, decl, lines, None),          # no timeout declared: calls get 300 s, on_load 60 s
    )


def read_script(path: str | Path) -> ScriptManifest:
    """Read a script — a .py file, or a folder holding main.py (given as either
    path) — with its entry functions: the module-level ones taking sdk first."""
    path = Path(path)
    if path.name == SCRIPT_ENTRY and not path.is_dir():
        path = path.parent
    root, entry, folder, trees = _collect(path, kind="script")
    tree = trees[entry]
    for rel, t in trees.items():
        _refuse_aliases(root / rel, t)
    path = root / entry                                   # the entry file: what the messages below name
    entries = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
               and n.args.args and n.args.args[0].arg == "sdk"]
    for n in entries:
        _not_async(f"{path}:{n.lineno}", n, f"def {n.name}(sdk, ...):")
    functions = tuple(n.name for n in entries)
    # Its limits are module-level literals (timeout = 300), read the way a plugin's class attributes are.
    decl, lines = _declarations(path, tree, SCRIPT_DECLARATIONS)
    if "pip" in decl:
        raise ManifestError(f"{path}:{lines['pip']}: a script cannot install packages; make it a plugin, which declares 'pip'")
    return ScriptManifest(path=path.parent if folder else path, name=path.parent.name if folder else path.stem, class_name="",
                          entry=entry, functions=functions, doc=ast.get_docstring(tree) or "",
                          **_alike(path, root, trees, decl, lines, 60.0))


def _alike(where: Path, root: Path, trees: dict[str, ast.Module], decl: dict, lines: dict, timeout: float | None) -> dict[str, Any]:
    """What a plugin's manifest and a script's say alike: its files, the calls its code makes, and its limits ('timeout'
    if it declares none)."""
    grants = set().union(*(_grants(root / rel, t) for rel, t in trees.items()))
    timeout, memory_mb = _limits(where, decl, lines, timeout)
    files = {rel: _sha(root / rel) for rel in trees}
    return {"root": root, "files": files, "digest": _digest(files), "grants": tuple(sorted(grants)),
            "timeout": timeout and float(timeout), "memory_mb": memory_mb,
            "pre_approve": _pre_approve(f"{where}:{lines.get('pre_approve', 1)}", decl.get("pre_approve", {}), grants)}


# --- files -------------------------------------------------------------------

def _collect(path: Path, kind: str = "plugin") -> tuple[Path, str, bool, dict[str, ast.Module]]:
    """A .py file, or a folder holding its entry file: (root, entry, whether it is a folder, every file
    the entry reaches by relative import, parsed)."""
    folder, entry = path.is_dir(), ENTRY if kind == "plugin" else SCRIPT_ENTRY
    root, entry = (path, entry) if folder else (path.parent, path.name)
    if folder and not (path / entry).is_file():
        raise ManifestError(f"{path}: a folder {kind} needs an entry file named {entry}")
    if folder and kind == "script":       # a script's files are read from the scripts folder, so it reaches the scripts beside it
        root, entry = path.parent, f"{path.name}/{entry}"
    layout = (f"make it a folder with {ENTRY} and its helpers" if kind == "plugin"
              else f"make it a folder: scripts/<name>/{SCRIPT_ENTRY} + helpers")
    trees: dict[str, ast.Module] = {}
    todo = [entry]
    while todo:
        rel = todo.pop(0)
        if rel in trees:
            continue
        path = root / rel
        if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
            raise ManifestError(f"{path}: the files may not be symlinks or lie outside the plugin's (or script's) folder")
        trees[rel] = tree = _parse(path)
        for node in ast.walk(tree):
            # from scripts.x import y, or import scripts.x: the script x beside it, read as from .x import y in the scripts folder
            if isinstance(node, ast.ImportFrom) and not node.level and (node.module or "").split(".")[0] == "scripts":
                imports = [ast.ImportFrom(node.module[8:] or None, node.names, 1, lineno=node.lineno)]
            elif isinstance(node, ast.Import):
                imports = [ast.ImportFrom(a.name[8:], [a] * (a.name == "scripts"), 1, lineno=node.lineno)     # a bare one names no script
                           for a in node.names if a.name.split(".")[0] == "scripts"]
            else:
                imports = []
            if imports and kind == "plugin":
                raise ManifestError(f"{path}:{node.lineno}: a plugin cannot import scripts; run one with sdk.scripts.run")
            for imp in imports:
                try:
                    todo += _resolve(root, "", imp)
                except ManifestError:
                    raise ManifestError(f"{path}:{node.lineno}: '{ast.unparse(node)}' names no script in {root}") from None
            if isinstance(node, ast.ImportFrom) and node.level:
                if Path(rel).parent == Path(".") and (kind == "script" or not folder):
                    raise ManifestError(f"{path}:{node.lineno}: a single-file {kind} has no files beside it to import; "
                                        f"{layout}")
                todo += _resolve(root, rel, node)
    return root, entry, folder, trees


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
        if module is None and not (root / target).is_dir():             # a folder without __init__.py: from .tidy import main
            raise ManifestError(f"{at}: cannot find '{'.' * node.level}{node.module}' beside it")
        found += [module] if module else []
    elif (root / target / "__init__.py").is_file():
        found.append((target / "__init__.py").as_posix())
    for alias in node.names:                    # from .pkg import sub  -> pkg/sub.py, if it is a module
        sub = _module_file(root, target / alias.name)
        if sub:
            found.append(sub)
        elif (not parts or module is None) and not (root / target / "__init__.py").is_file():
            raise ManifestError(f"{at}: cannot find '{'.' * node.level}{alias.name}' beside it")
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

def _limits(where: Path, decl: dict, lines: dict, timeout: float | None) -> tuple[float | None, int]:
    """The declared 'timeout' (or the default given) and 'memory_mb', checked."""
    timeout, memory_mb = decl.get("timeout", timeout), decl.get("memory_mb", MEMORY_MB)
    if "timeout" in decl and (isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not 0 < timeout <= MAX_TIMEOUT):
        raise ManifestError(f"{where}:{lines['timeout']}: 'timeout' must be a number of seconds above 0 and at most {MAX_TIMEOUT:g}")
    if isinstance(memory_mb, bool) or not isinstance(memory_mb, int) or not 64 <= memory_mb <= MAX_MEMORY_MB:
        raise ManifestError(f"{where}:{lines['memory_mb']}: 'memory_mb' must be a whole number of megabytes from 64 to {MAX_MEMORY_MB}")
    return timeout, memory_mb


def _declarations(path: Path, cls: ast.ClassDef | ast.Module, names: tuple = DECLARATIONS) -> tuple[dict[str, Any], dict[str, int]]:
    """The declarations of a plugin's class (or a script's module-level limits) by name, and the line each is on."""
    decl: dict[str, Any] = {}
    lines: dict[str, int] = {}
    for node in cls.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            key, value = node.targets[0].id, node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            key, value = node.target.id, node.value
        else:
            continue
        if key not in names:
            near = next((d for d in names if d.replace("_", "") == key.replace("_", "").lower()), None)
            if near and names is DECLARATIONS:            # sub_process = True would be ignored without a word
                raise ManifestError(f"{path}:{node.lineno}: '{key}' is not a declaration; did you mean '{near}'?")
            continue
        if key in decl:
            raise ManifestError(f"{path}:{node.lineno}: '{key}' is declared twice")
        decl[key] = _literal(value, f"{path}:{node.lineno}: '{key}' must be a literal")
        lines[key] = node.lineno
    return decl, lines


def _pre_approve(at: str, value: Any, grants: set[str]) -> dict[str, tuple[str, ...]]:
    """'pre_approve': the standing answers the code asks the person for ahead of time
    (approvals.pre_approve), for methods it calls. Optional: without it, each call asks when it happens."""
    try:
        calls = security.pre_approval(value)
    except ValueError as e:
        raise ManifestError(f"{at}: 'pre_approve': {e}") from None
    for method in calls:
        if method not in grants:
            raise ManifestError(f"{at}: 'pre_approve' names {method}, which the code never calls")
    return calls


def _names(path: Path | str, key: str, value: Any) -> list[str]:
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

def _methods(path: Path, cls: ast.ClassDef) -> tuple[list[Method], list[str], list[Policy], list[Observer]]:
    methods, hooks, policies, observers, seen = [], [], [], [], set()
    for node in cls.body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        at = f"{path}:{node.lineno}"
        if node.name == "__init__":
            raise ManifestError(f"{at}: plugins may not override __init__; do setup in on_load(self, sdk)")
        if node.name in HOOKS:
            _written(at, node, node.name, [])
            hooks.append(node.name)
        marks = {_contract(d): d for d in node.decorator_list}
        if not marks.keys() & {"capability", "policy", "observe"}:
            continue
        if node.name in seen:
            raise ManifestError(f"{at}: method '{node.name}' is defined twice")
        seen.add(node.name)
        if "observe" in marks:
            observers.append(_observer(at, node, marks["observe"]))
        elif "policy" in marks:
            policies += _policies(at, node, marks["policy"], policies)
        else:
            _not_async(at, node, f"def {node.name}(self, sdk, ...):")
            if len(node.decorator_list) != 1:
                raise ManifestError(f"{at}: method '{node.name}' may carry no decorator other than @capability")
            cap, label, kind, meta = _capability_of(at, marks["capability"], node.name)
            if not NAME_RE.match(node.name):
                raise ManifestError(f"{at}: method '{node.name}' must match {NAME_RE.pattern!r}")
            if node.name in RESERVED_METHODS or node.name in HOOKS:
                raise ManifestError(f"{at}: '{node.name}' is reserved on Plugin; rename the method")
            methods.append(dataclasses.replace(_method(at, cap, node), label=label, kind=kind, meta=meta))
    provided = {m.full_name for m in methods}
    for p in policies:
        if p.method not in provided:       # a policy judges one of its own plugin's methods, not another's
            raise ManifestError(f"{path}: @policy(\"{p.method}\") on '{p.name}' names no @capability method of this class; "
                                f"a policy judges a method of its own plugin, e.g. @policy(\"{next(iter(provided), 'notes.delete')}\")")
    return methods, hooks, policies, observers


def _not_async(at: str, node: ast.FunctionDef | ast.AsyncFunctionDef, shape: str) -> None:
    """The kernel calls hooks, methods and script functions without awaiting them: an
    async one would hand back a coroutine that never runs."""
    if isinstance(node, ast.AsyncFunctionDef):
        raise ManifestError(f"{at}: '{node.name}' is async; write it as a plain def: '{shape}' "
                            "(the kernel does not await it, so an async one would never run)")


def _written(at: str, node: ast.FunctionDef | ast.AsyncFunctionDef, what: str, params: list[str],
             mark: str = "") -> None:
    """A method the kernel calls by its shape, def name(self, sdk, *params), as a plain def: a hook, or
    (with its 'mark') a @policy or @observe method, which carries no other decorator and no reserved name."""
    shape = f"def {node.name}({', '.join(['self', 'sdk', *params])}):"
    _not_async(at, node, shape)
    if mark and len(node.decorator_list) != 1:
        raise ManifestError(f"{at}: '{node.name}' may carry {mark} and no other decorator")
    if mark and node.name in RESERVED_METHODS:
        raise ManifestError(f"{at}: '{node.name}' is reserved on Plugin; rename the method")
    a = node.args
    if [x.arg for x in a.args] != ["self", "sdk", *params] or a.vararg or a.kwarg \
            or a.kwonlyargs or a.posonlyargs or a.defaults:
        raise ManifestError(f"{at}: {what} must be written '{shape}'")


def _named_by(mark: ast.AST) -> list[str]:
    """What @policy("notes.delete") or @observe("fs.write", "plugins") names, each once; [] unless all of it is plain text."""
    args = mark.args if isinstance(mark, ast.Call) and not mark.keywords else []
    names = [a.value for a in args if isinstance(a, ast.Constant) and isinstance(a.value, str)]
    return list(dict.fromkeys(names)) if len(names) == len(args) else []


def _policies(at: str, node: ast.FunctionDef | ast.AsyncFunctionDef, mark: ast.AST, earlier: list[Policy]) -> list[Policy]:
    """@policy("cap.method", ...) on def method(self, sdk, request): one for each method it judges."""
    _written(at, node, "a policy", ["request"], "@policy")
    methods = _named_by(mark)
    if not methods or not all(map(_METHOD_RE.match, methods)):
        raise ManifestError(f"{at}: @policy takes the methods it judges, by their full names, e.g. @policy(\"notes.delete\")")
    for p in earlier:
        if p.method in methods:
            raise ManifestError(f"{at}: '{p.method}' already has a policy; a method has one policy")
    return [Policy(method, node.name, ast.get_docstring(node) or "") for method in methods]


def _observer(at: str, node: ast.FunctionDef | ast.AsyncFunctionDef, mark: ast.AST) -> Observer:
    """@observe("fs.write", ...) on def method(self, sdk, event)."""
    _written(at, node, "an observer", ["event"], "@observe")
    names = _named_by(mark)
    if not names:
        raise ManifestError(f"{at}: @observe takes the calls or events it hears, e.g. @observe(\"fs.write\", \"plugins\")")
    for n in names:
        if not OBSERVED_RE.fullmatch(n):
            raise ManifestError(f"{at}: @observe hears a call (\"fs.write\", \"fs.*\", \"*\") or one of "
                                f"{', '.join(EVENTS)}, not {n!r}")
    return Observer(tuple(names), node.name)


def _capability_of(at: str, mark: ast.AST, method: str) -> tuple[str, str, str, dict]:
    """The capability name, the optional label, the optional kind and the kind's
    keywords: @capability("pdf", label="read a PDF", kind="parser", extensions=[".pdf"])."""
    if not isinstance(mark, ast.Call):
        raise ManifestError(f"{at}: say which capability '{method}' belongs to, e.g. @capability(\"db\")")
    if len(mark.args) != 1 or not isinstance(mark.args[0], ast.Constant) or not isinstance(mark.args[0].value, str) \
            or any(k.arg is None for k in mark.keywords):
        raise ManifestError(f"{at}: @capability takes the capability name and, if you like, a label and a kind: "
                            f"@capability(\"db\", label=\"add a row to a table\") (safety is decided by the kernel, "
                            "not the plugin)")
    cap = mark.args[0].value
    if not NAME_RE.match(cap):
        raise ManifestError(f"{at}: capability name {cap!r} must match {NAME_RE.pattern!r} (e.g. 'db')")
    label, kind, meta = "", "", {}
    seen: set[str] = set()
    for k in mark.keywords:
        if k.arg in seen:                       # Python refuses it only when the code runs
            raise ManifestError(f"{at}: keyword '{k.arg}' is given twice on '{method}'")
        seen.add(k.arg)
        if k.arg in ("label", "kind"):
            if not (isinstance(k.value, ast.Constant) and isinstance(k.value.value, str)):
                raise ManifestError(f"{at}: the {k.arg} of '{method}' must be plain text, e.g. {k.arg}=\"{'add a row to a table' if k.arg == 'label' else 'tool'}\"")
            if k.arg == "label":
                label = k.value.value.strip()
                if "\n" in label or len(label) > MAX_LABEL:
                    raise ManifestError(f"{at}: the label of '{method}' must be a few words on one line, at most {MAX_LABEL} "
                                        "characters")
            else:
                kind = k.value.value
                if not NAME_RE.match(kind):
                    raise ManifestError(f"{at}: the kind of '{method}' must match {NAME_RE.pattern!r} (e.g. 'tool')")
            continue
        if k.arg == "sdk" or keyword.iskeyword(k.arg):
            raise ManifestError(f"{at}: '{k.arg}' cannot be a keyword of '{method}'")
        meta[k.arg] = _literal(k.value, f"{at}: '{k.arg}' on '{method}' must be a literal, e.g. {k.arg}=[\".pdf\"]")
        if not values.is_json(meta[k.arg]):
            raise ManifestError(f"{at}: '{k.arg}' on '{method}' must be JSON-shaped (strings, numbers, lists, dicts)")
    if meta and not kind:
        raise ManifestError(f"{at}: on '{method}', keywords other than label and kind belong to a kind; "
                            f"say which with kind=\"...\" (got {', '.join(meta)})")
    return cap, label, kind, meta


def _kinds(path: Path | str, value: Any) -> dict[str, dict[str, Any]]:
    """The 'kinds' declaration (see Plugin.kinds), checked key by key."""
    if not isinstance(value, dict) or not all(isinstance(k, str) and isinstance(v, dict) for k, v in value.items()):
        raise ManifestError(f"{path}: 'kinds' must be a dict of {{name: {{'description': ..., ...}}}}")
    for name, spec in value.items():
        where = f"{path}: kinds[{name!r}]"
        if not NAME_RE.match(name):
            raise ManifestError(f"{where}: a kind's name must match {NAME_RE.pattern!r}")
        unknown = [k for k in spec if k not in KIND_KEYS]
        if unknown:
            raise ManifestError(f"{where}: unknown key {unknown[0]!r}; a kind has {', '.join(KIND_KEYS)}")
        if not isinstance(spec.get("description"), str) or not spec["description"].strip():
            raise ManifestError(f"{where}: 'description' is required: what a member of this kind is for, in a sentence")
        if "params" in spec and "methods" in spec:
            raise ManifestError(f"{where}: 'params' and 'methods' cannot both be given")
        if "required" in spec and "methods" not in spec:
            raise ManifestError(f"{where}: 'required' goes with 'methods'")
        if "params" in spec:
            _identifiers(where, "params", spec["params"])
        if "methods" in spec:
            methods = spec["methods"]
            if not isinstance(methods, dict) or not methods:
                raise ManifestError(f"{where}: 'methods' must be a dict of {{method name: [its parameter names]}}")
            for m, params in methods.items():
                if not (isinstance(m, str) and NAME_RE.match(m)) or keyword.iskeyword(m):
                    raise ManifestError(f"{where}: method name {m!r} must match {NAME_RE.pattern!r} and not be a Python keyword")
                _identifiers(where, f"methods[{m!r}]", params)
            required = spec.get("required", list(methods))
            _identifiers(where, "required", required)
            missing = [r for r in required if r not in methods]
            if missing:
                raise ManifestError(f"{where}: 'required' names {missing[0]!r}, which is not in 'methods'")
        meta = spec.get("meta", {})
        if not isinstance(meta, dict) or not all(isinstance(k, str) and k.isidentifier() and not keyword.iskeyword(k)
                                                and k != "sdk" and values.is_json(v) for k, v in meta.items()):
            raise ManifestError(f"{where}: 'meta' must be a dict of {{keyword: its JSON-shaped default}} "
                                "(a keyword a member could write: not 'sdk', not a Python keyword)")
        if "label" in meta or "kind" in meta:
            raise ManifestError(f"{where}: 'label' and 'kind' are @capability's own keywords, not meta")
        if not isinstance(spec.get("closed", False), bool):
            raise ManifestError(f"{where}: 'closed' must be True or False")
    return value


def _identifiers(where: str, key: str, value: Any) -> None:
    if not isinstance(value, list) or not all(isinstance(v, str) and v.isidentifier() and not keyword.iskeyword(v)
                                              and v not in ("self", "sdk") for v in value) or len(set(value)) != len(value):
        raise ManifestError(f"{where}: {key!r} must be a list of distinct parameter names after self and sdk, e.g. [\"path\"]")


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
            value = _literal(default, f"{at}: default for '{arg.arg}' in '{node.name}' must be a literal")
            if not values.is_json(value):
                raise ManifestError(f"{at}: default for '{arg.arg}' in '{node.name}' must be JSON-shaped")
        params.append(Parameter(arg.arg, _src(arg.annotation), value, has_default))
    if a.kwarg:
        params.append(Parameter("**" + a.kwarg.arg, _src(a.kwarg.annotation)))
    # A method that yields hands its caller a stream; a yield inside a nested def or lambda is not this method's.
    stream = any(isinstance(n, (ast.Yield, ast.YieldFrom)) for n in _body_nodes(node))
    return Method(cap, node.name, tuple(params), _src(node.returns), ast.get_docstring(node) or "", stream=stream)


def _body_nodes(fn: ast.FunctionDef):
    """Every node of a function's body, not descending into nested functions or classes."""
    todo = list(fn.body)
    while todo:
        node = todo.pop()
        yield node
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            todo.extend(ast.iter_child_nodes(node))


# --- grants: what the code calls through the SDK -----------------------------

def _grants(path: Path, tree: ast.Module) -> set[str]:
    """Every 'capability.method' a file reaches for through the SDK.

    The SDK is the name 'sdk' — a parameter. Allowed uses:
      sdk.<cap>.<method>(...)          the normal call
      sdk.kinds.call("tool", name, args)
                                       a member of a kind, chosen at run time: the kind
                                       is a literal, and is recorded as a grant "kind:tool"
      sdk.Failed / sdk.Denied / sdk.available()
      f(sdk), f(x, sdk=sdk)            handing it to a helper
    Refused: assigning it or parts of it anywhere, self.sdk, computed names —
    each would hide a call from the approval grant.
    """
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    found: set[str] = set()
    for node in ast.walk(tree):
        at = f"{path}:{getattr(node, 'lineno', '?')}"
        if isinstance(node, ast.Attribute) and node.attr == "sdk":
            raise ManifestError(f"{at}: there is no '.sdk' attribute; sdk is passed to each method as an argument, e.g. def on_load(self, sdk)")
        if not (isinstance(node, ast.Name) and node.id == "sdk"):
            continue
        if not isinstance(node.ctx, ast.Load):
            raise ManifestError(f"{at}: don't assign to 'sdk'; it is handed to your method as an argument")
        parent = parents.get(node)
        if isinstance(parent, ast.keyword) or (isinstance(parent, ast.Call) and node in parent.args):
            continue                                   # passing it to a helper function
        if isinstance(parent, ast.Attribute) and parent.value is node:
            if parent.attr in SDK_NAMES:
                if parent.attr == "node":
                    found.add("network.call")          # what it reaches there is judged there
                continue
            grand = parents.get(parent)
            if isinstance(grand, ast.Attribute) and grand.value is parent:
                if not (NAME_RE.match(parent.attr) and NAME_RE.match(grand.attr)) or parent.attr in RESERVED_CAPABILITIES:
                    raise ManifestError(f"{at}: 'sdk.{parent.attr}.{grand.attr}' is not a capability method name")
                after = parents.get(grand)
                if isinstance(after, ast.Attribute) and after.value is grand:
                    raise ManifestError(f"{at}: nothing may be read off 'sdk.{parent.attr}.{grand.attr}'; call it")
                found.add(f"{parent.attr}.{grand.attr}")
                if f"{parent.attr}.{grand.attr}" in KIND_CALLS:
                    call = after if isinstance(after, ast.Call) and after.func is grand else None
                    found.add(_kind_grant(at, f"{parent.attr}.{grand.attr}", call.args if call else [],
                                          call.keywords if call else []))
                continue
            cap = "<capability>" if parent.attr == "call" else parent.attr          # sdk.call("a.b") is not a way round
            raise ManifestError(f"{at}: use 'sdk.{cap}.<method>(...)' directly; the kernel must see which method is called")
        raise ManifestError(f"{at}: sdk can be used as sdk.<capability>.<method>(...) or handed to a function; "
                            "don't store it or pass it around otherwise, so the kernel can see what this plugin calls")
    return found


def _kind_grant(at: str, method: str, args: list, keywords: list) -> str:
    """The grant "kind:tool" for sdk.kinds.call("tool", ...):
    the kind must be a literal, so the kernel can see what the code may reach."""
    kind = args[0] if args else next((k.value for k in keywords if k.arg == "kind"), None)
    if isinstance(kind, ast.Constant) and isinstance(kind.value, str) and NAME_RE.match(kind.value):
        return KIND_GRANT + kind.value
    raise ManifestError(f'{at}: sdk.{method} needs a literal kind name like "tool", so the kernel can see what it may reach')


# --- helpers -----------------------------------------------------------------

def _refuse_aliases(path: Path, tree: ast.Module) -> None:
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                if alias.asname and (alias.name in CONTRACT_NAMES or alias.name.startswith("kernel")):
                    raise ManifestError(f"{path}:{node.lineno}: do not rename '{alias.name}' on import; the kernel must see it by name")
        if isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.Assign)):
            targets = [node.name] if isinstance(node, (ast.FunctionDef, ast.ClassDef)) else [
                t.id for t in node.targets if isinstance(t, ast.Name)]
            for t in targets:
                if t in CONTRACT_NAMES:
                    raise ManifestError(f"{path}:{node.lineno}: '{t}' may not be redefined in a plugin file")


def _subclasses_plugin(cls: ast.ClassDef) -> bool:
    return any(_contract(b) == "Plugin" for b in cls.bases)


def _contract(node: ast.AST) -> str:
    """The name in the plugin contract a base class or a decorator is, however it was imported ("capability", for
    @kernel.capability("db") too); "" for anything else."""
    name = _dotted(node).removeprefix("kernel.").removeprefix("plugin.")
    return name if name in CONTRACT_NAMES else ""


def _dotted(node: ast.AST) -> str:
    if isinstance(node, ast.Call):
        node = node.func
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return f"{_dotted(node.value)}.{node.attr}"
    return ""


def _literal(node: ast.AST, error: str) -> Any:
    try:
        return ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        raise ManifestError(error) from None


def _src(node: ast.AST | None) -> str:
    return ast.unparse(node) if node is not None else ""


def _str_list(path: Path | str, key: str, value: Any) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise ManifestError(f"{path}: '{key}' must be a list of strings")
    return value
