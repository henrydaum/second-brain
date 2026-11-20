"""The bouncer: reads a plugin's or script's files with ast, never imports them,
and decides whether they may run at all and whether they need their own process.

It is a gate, not the security boundary: the process wall and the floor's
dispatch-time grant checks are (docs/BOXES.md §7).
"""
from __future__ import annotations

import ast
import sys
from dataclasses import dataclass
from pathlib import Path

# Reach files, the network, processes or the interpreter without the SDK: run them in a process box.
UNMEDIATED_MODULES = frozenset({
    "os", "sys", "subprocess", "socket", "ssl", "shutil", "pathlib", "tempfile", "glob", "io",
    "urllib", "http", "ftplib", "smtplib", "poplib", "imaplib", "telnetlib", "xmlrpc",
    "socketserver", "asyncio", "threading", "multiprocessing", "concurrent", "signal",
    "sqlite3", "dbm", "shelve", "zipfile", "tarfile", "gzip", "bz2", "lzma", "mmap",
    "select", "selectors", "fcntl", "resource", "pty", "tty", "webbrowser", "logging",
})

# Builtins that touch the filesystem or the terminal directly: also a process box.
UNMEDIATED_CALLS = {
    "open": "open() reaches the filesystem directly; it forces a separate process (sdk file access does not)",
    "input": "input() reads the terminal directly; it forces a separate process",
}

# Reach into the interpreter's machinery or load code by other routes: never allowed.
FORBIDDEN_MODULES = frozenset({
    "ctypes", "importlib", "imp", "builtins", "gc", "inspect", "code", "codeop", "marshal", "pickle",
})

# Run arbitrary code or expose namespaces: never allowed.
FORBIDDEN_CALLS = {
    "exec": "exec() runs arbitrary code; not allowed in plugins",
    "eval": "eval() runs arbitrary code; not allowed in plugins (use ast.literal_eval or json.loads for data)",
    "compile": "compile() builds arbitrary code; not allowed in plugins",
    "__import__": "__import__() imports by name at run time; use a plain import statement",
    "breakpoint": "breakpoint() opens a debugger; not allowed in plugins",
    "globals": "globals() exposes the module namespace; not allowed in plugins",
    "locals": "locals() exposes the local namespace; not allowed in plugins",
    "vars": "vars() exposes an object's namespace; not allowed in plugins (use the attribute by name)",
}

# Dunders that ordinary classes use (def names, super().__init__()); every other dunder is refused.
ALLOWED_DUNDERS = frozenset({
    "__name__", "__doc__", "__init__", "__enter__", "__exit__", "__iter__", "__next__", "__len__",
    "__repr__", "__str__", "__eq__", "__hash__", "__lt__", "__le__", "__gt__", "__ge__",
    "__contains__", "__getitem__", "__setitem__", "__call__", "__post_init__", "__all__",
    "__slots__", "__file__",
})

# Reflection builtins refused when aimed at the SDK: every SDK call must be spelled out as sdk.cap.method.
REFLECTION_CALLS = frozenset({"getattr", "setattr", "delattr", "hasattr"})


@dataclass(frozen=True, order=True)
class Finding:
    file: str
    line: int
    message: str

    def __str__(self) -> str:
        return f"{self.file}:{self.line}: {self.message}"


@dataclass(frozen=True)
class Report:
    errors: list[Finding]
    warnings: list[Finding]
    foreign: frozenset[str]
    unmediated: frozenset[str]

    @property
    def ok(self) -> bool:
        return not self.errors

    @property
    def needs_process(self) -> bool:
        return bool(self.foreign or self.unmediated)


def validate(files: dict[str, Path | bytes]) -> Report:
    """Check every file — given as a path, or as the exact bytes to check — and
    never import or execute any of them."""
    errors, warnings, foreign, unmediated = [], [], set(), set()
    for name, path in files.items():
        try:
            source = path if isinstance(path, bytes) else Path(path).read_bytes()
            tree = ast.parse(source.decode("utf-8"), filename=name)
        except SyntaxError as e:
            errors.append(Finding(name, e.lineno or 0, f"syntax error: {e.msg}"))
            continue
        except (OSError, UnicodeDecodeError, ValueError) as e:
            errors.append(Finding(name, 0, f"cannot read file: {e}"))
            continue
        checker = _Checker(name)
        checker.visit(tree)
        errors += checker.errors
        warnings += checker.warnings
        foreign |= checker.foreign
        unmediated |= checker.unmediated
    return Report(sorted(set(errors)), sorted(set(warnings)), frozenset(foreign), frozenset(unmediated))


class _Checker(ast.NodeVisitor):
    def __init__(self, file: str):
        self.file = file
        self.errors: list[Finding] = []
        self.warnings: list[Finding] = []
        self.foreign: set[str] = set()
        self.unmediated: set[str] = set()

    def _error(self, node: ast.AST, message: str) -> None:
        self.errors.append(Finding(self.file, node.lineno, message))

    def _warn(self, node: ast.AST, message: str) -> None:
        self.warnings.append(Finding(self.file, node.lineno, message))

    def _module(self, node: ast.AST, dotted: str) -> None:
        top = dotted.partition(".")[0]
        if top == "secondbrain":
            return
        if top in FORBIDDEN_MODULES:
            self._error(node, f"imports '{top}', which reaches into the interpreter; not allowed in plugins")
        elif top not in sys.stdlib_module_names:
            self.foreign.add(top)
            self._warn(node, f"imports '{top}', a library outside the standard library; this plugin will run in its own process")
        elif top in UNMEDIATED_MODULES:
            self.unmediated.add(top)
            self._warn(node, f"imports '{top}', which reaches the outside world without the SDK; this plugin will run in its own process")

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self._module(node, alias.name)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level == 0 and node.module:
            self._module(node, node.module)

    def visit_Call(self, node: ast.Call) -> None:
        if isinstance(node.func, ast.Name):
            name = node.func.id
            if name in FORBIDDEN_CALLS:
                self._error(node, FORBIDDEN_CALLS[name])
                for child in node.args + node.keywords:  # skip the name itself: one finding per call
                    self.visit(child)
                return
            if name in UNMEDIATED_CALLS:
                self.unmediated.add(name)
                self._warn(node, UNMEDIATED_CALLS[name])
            elif name in REFLECTION_CALLS and node.args and _is_sdk(node.args[0]):
                self._error(node, f"{name}() on the SDK hides which capability is used; write sdk.<capability>.<method>(...) directly")
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if _is_forbidden_dunder(node.attr):
            self._error(node, f"'.{node.attr}' reaches interpreter internals; not allowed in plugins")
        elif node.attr.startswith("_") and _is_sdk(node.value):
            self._error(node, f"'sdk.{node.attr}' is private to the SDK; use its public capabilities")
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if _is_forbidden_dunder(node.id):
            self._error(node, f"'{node.id}' reaches interpreter internals; not allowed in plugins")


def _is_forbidden_dunder(name: str) -> bool:
    return len(name) > 4 and name.startswith("__") and name.endswith("__") and name not in ALLOWED_DUNDERS


def _is_sdk(node: ast.AST) -> bool:
    return isinstance(node, ast.Name) and node.id == "sdk"
