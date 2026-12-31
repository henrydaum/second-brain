"""The validator: reads a plugin's or script's files with ast, never imports
them, and decides whether the code may run, whether it can be trusted, and
what to tell the author when it can't (docs/SDK.md, "What gets refused").

An error (reaching the outside world where the SDK has a way, or into the
interpreter) will not load, and says what to use instead. A warning (a module
it can't vouch for, code it can't see through) loads untrusted, in its own
process. Trusted is an allow-list: PURE_MODULES, the plugin API and its own
files. It is a linter for honest code; dispatch-time checks limit the determined.
"""
from __future__ import annotations

import ast
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import kernel

# Pure standard library: computation only, no way to reach files, network,
# processes or the interpreter except through the few names in IMPURE_NAMES.
# A dotted entry covers that module and everything under it.
PURE_MODULES = frozenset({
    "__future__", "abc", "argparse", "array", "ast", "base64", "binascii", "bisect", "calendar",
    "cmath", "codecs", "collections", "colorsys", "contextlib", "copy", "csv", "dataclasses",
    "datetime", "decimal", "difflib", "email", "enum", "fnmatch", "fractions", "functools",
    "graphlib", "hashlib", "heapq", "hmac", "html", "io", "ipaddress", "itertools", "json",
    "keyword", "math", "mimetypes", "numbers", "operator", "posixpath", "pprint", "queue",
    "random", "re", "reprlib", "secrets", "shlex", "statistics", "string", "struct", "textwrap",
    "time", "token", "tokenize", "traceback", "tomllib", "types", "typing", "unicodedata",
    "urllib.parse", "uuid", "warnings", "weakref", "zlib", "zoneinfo",
})

# Pure names inside modules that are not: what guards shared state, since a plugin's methods run on
# several threads at once. Trusted only as 'from threading import Lock'; the module itself starts
# threads the kernel can't see.
PURE_NAMES = frozenset({("threading", n) for n in ("Lock", "RLock", "Event", "Condition", "Semaphore",
                                                   "BoundedSemaphore")})

# What plugins import from the app itself: these names, from 'kernel' or from the
# module that defines them. The plugin API is the names, not the modules — anything
# else in those modules (the 're' that sdk imports for itself) is not for plugins, and
# the rest of the kernel is its own machinery.
PLUGIN_API = frozenset({"kernel", "kernel.sdk", "kernel.plugin"})
PLUGIN_API_NAMES = tuple(kernel.__all__)
USE_THE_API = f"plugins use: {', '.join(PLUGIN_API_NAMES)} (import from 'kernel')"

FS = "sdk.fs (read, write, list, move, delete ...)"
NET = "sdk.net.http (sdk.net.websocket for a live connection, sdk.net.listen to serve)"
PROC = "sdk.proc.run / sdk.proc.start"

# The outside world without the SDK, where the SDK has a way: will not load.
USE_SDK = {
    "os": f"{FS}, sdk.paths.get for folders, {PROC} for commands; posixpath builds paths",
    "posix": "sdk.fs / sdk.proc.run", "nt": "sdk.fs / sdk.proc.run",
    "sys": "the SDK: sdk.log for output, sdk.config.read for settings",
    "shutil": "sdk.fs.move / sdk.fs.delete",
    "pathlib": f"{FS} with plain string paths; posixpath builds paths",
    "glob": "sdk.fs.list(path, glob=...)", "fileinput": "sdk.fs.read", "filecmp": "sdk.fs.read",
    "linecache": "sdk.fs.read", "tempfile": "sdk.fs.temp",
    "subprocess": PROC, "pty": PROC, "multiprocessing": PROC, "webbrowser": PROC,
    "socket": NET, "ssl": NET, "http": NET, "urllib": NET, "ftplib": NET, "smtplib": NET,
    "poplib": NET, "imaplib": NET, "telnetlib": NET, "xmlrpc": NET, "socketserver": NET,
    "_socket": NET, "requests": NET, "httpx": NET, "urllib3": NET, "aiohttp": NET,
    "logging": "sdk.log", "signal": "sdk.app.shutdown (the kernel owns signals)",
}

# Machinery that runs code by other routes or reaches into the interpreter: will not load.
INTERNALS = frozenset({
    "ctypes", "importlib", "imp", "builtins", "gc", "inspect", "code", "codeop", "marshal",
    "pickle", "_pickle", "runpy", "pkgutil", "zipimport", "site", "sysconfig", "pdb", "bdb",
    "faulthandler", "tracemalloc", "dis", "symtable", "_thread", "_io", "_posixsubprocess",
    "timeit", "profile", "cProfile", "trace",
})

# Standard library that does its own I/O or concurrency: allowed, untrusted, own process.
UNMEDIATED = {
    "sqlite3": "opens database files directly",
    "dbm": "opens database files directly", "shelve": "opens database files directly",
    "zipfile": "reads and writes archives directly", "tarfile": "reads and writes archives directly",
    "gzip": "reads and writes files directly", "bz2": "reads and writes files directly",
    "lzma": "reads and writes files directly",
    "asyncio": "runs its own event loop, sockets and subprocesses",
    "threading": "starts threads the kernel can't see (sdk.threading.start runs your own methods on threads it can)",
    "concurrent": "starts threads or processes the kernel can't see",
    "sched": "runs its own scheduler", "selectors": "waits on sockets and files directly",
    "select": "waits on sockets and files directly", "mmap": "maps files directly",
}

# Names inside pure modules that are not pure. Reached by any route, they will not load.
IMPURE_NAMES = {
    ("io", "open"): "sdk.fs.read / sdk.fs.write", ("io", "open_code"): "sdk.fs.read",
    ("io", "FileIO"): "sdk.fs.read / sdk.fs.write", ("codecs", "open"): "sdk.fs.read / sdk.fs.write",
    ("tokenize", "open"): "sdk.fs.read", ("mimetypes", "init"): "mimetypes.guess_type without init",
    ("mimetypes", "read_mime_types"): "sdk.fs.read", ("argparse", "FileType"): "sdk.fs.read / sdk.fs.write",
    ("contextlib", "chdir"): "absolute paths with sdk.fs",
    ("contextlib", "redirect_stdout"): "sdk.log and return values (this swaps the app's own stdout)",
    ("contextlib", "redirect_stderr"): "sdk.log and return values (this swaps the app's own stderr)",
    ("traceback", "walk_stack"): "traceback.format_exc()", ("traceback", "walk_tb"): "traceback.format_exc()",
    ("types", "FunctionType"): "a def", ("types", "LambdaType"): "a lambda", ("types", "CodeType"): "a def",
    ("typing", "get_type_hints"): "reading annotations you wrote yourself",
    ("typing", "ForwardRef"): "a real type",
    ("traceback", "FrameSummary"): "traceback.format_exc()", ("traceback", "StackSummary"): "traceback.format_exc()",
    ("traceback", "format_list"): "traceback.format_exc()", ("traceback", "print_list"): "traceback.format_exc()",
    ("warnings", "showwarning"): "warnings.warn", ("warnings", "formatwarning"): "warnings.warn",
    ("warnings", "warn_explicit"): "warnings.warn",
    ("mimetypes", "MimeTypes"): "mimetypes.guess_type", ("zoneinfo", "reset_tzpath"): "zoneinfo.ZoneInfo(key)",
    ("shlex", "shlex"): "shlex.split", ("uuid", "getnode"): "uuid.uuid4", ("uuid", "uuid1"): "uuid.uuid4",
    ("codecs", "register"): "codecs.lookup of an existing codec", ("codecs", "unregister"): "nothing",
    # posixpath builds paths; these look at the disk, the environment or the working folder
    # (relpath is allowed: between two absolute paths, as sdk.paths and sdk.fs give them, it reads nothing)
    **{("posixpath", n): "sdk.fs.exists / sdk.fs.stat, or posixpath's pure functions (join, split, normpath ...)"
       for n in ("exists", "lexists", "isfile", "isdir", "islink", "ismount", "getsize", "getmtime", "getatime",
                 "getctime", "samefile", "sameopenfile", "samestat", "realpath", "abspath",
                 "expanduser", "expandvars")},
}

# Keyword arguments and attributes that make a pure object read files by itself.
FILE_READING_OPTIONS = {"fromfile_prefix_chars": "pass the arguments themselves (argparse would read them from files)"}

# Methods that change a container in place: called on a pure module's own list or dict, they change the app's state.
MUTATORS = frozenset({"append", "extend", "insert", "pop", "remove", "clear", "update", "setdefault", "add",
                      "discard", "sort", "reverse", "popitem"})

# Builtins that reach the outside world or run code: will not load.
BANNED_BUILTINS = {
    "open": "sdk.fs.read / sdk.fs.write",
    "input": "an argument or a setting (a plugin can't read the terminal)",
    "eval": "ast.literal_eval or json.loads for data", "exec": "ordinary code",
    "compile": "ordinary code", "__import__": "a plain import statement",
    "breakpoint": "sdk.log", "help": "nothing (it can run a pager and import modules)",
    "globals": "the names themselves", "locals": "the names themselves",
    "vars": "the attribute by name", "exit": "sdk.app.shutdown", "quit": "sdk.app.shutdown",
}

# Reflection: fine with a literal name (checked like an attribute), opaque with a computed one.
REFLECTION = frozenset({"getattr", "setattr", "delattr", "hasattr", "attrgetter", "methodcaller"})

# Dunders ordinary classes use; every other dunder name or attribute will not load.
ALLOWED_DUNDERS = frozenset({
    "__name__", "__doc__", "__init__", "__enter__", "__exit__", "__iter__", "__next__", "__len__",
    "__repr__", "__str__", "__eq__", "__hash__", "__lt__", "__le__", "__gt__", "__ge__",
    "__contains__", "__getitem__", "__setitem__", "__call__", "__post_init__", "__all__",
    "__slots__", "__file__", "__class__", "__qualname__", "__module__", "__version__", "__author__",
})

# Builtins a file may reuse as its own variable names (a parameter called 'input');
# the rest are refused wherever they appear.
SHADOWABLE = frozenset({"input", "help", "exit", "quit", "vars"})

# Attributes of frames, generators, code and tracebacks: the way back to globals and builtins.
FRAME_ATTRS = frozenset({
    "f_globals", "f_builtins", "f_locals", "f_back", "f_code", "f_trace", "gi_frame", "gi_code",
    "cr_frame", "cr_code", "ag_frame", "ag_code", "tb_frame", "tb_next", "co_code", "co_consts",
})

# Effect-shaped method names (pathlib and friends): will not load unless called on the SDK. Not rename: chats have one.
EFFECT_METHODS = {
    "read_text": "sdk.fs.read", "read_bytes": "sdk.fs.read_bytes", "write_text": "sdk.fs.write",
    "write_bytes": "sdk.fs.write_bytes", "unlink": "sdk.fs.delete", "rmdir": "sdk.fs.delete",
    "mkdir": "sdk.fs.mkdir", "iterdir": "sdk.fs.list",
}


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
    foreign: frozenset[str]        # libraries outside the standard library
    unmediated: frozenset[str]     # standard-library modules that do their own I/O
    opaque: frozenset[str] = field(default_factory=frozenset)   # code the validator can't see through

    @property
    def ok(self) -> bool:
        """May load at all."""
        return not self.errors

    @property
    def trusted(self) -> bool:
        """Loads, and every effect it has goes through the SDK."""
        return self.ok and not self.needs_process

    @property
    def needs_process(self) -> bool:
        return bool(self.foreign or self.unmediated or self.opaque)

    def render(self) -> str:
        """The verdict in words, for whoever has to fix it."""
        if not self.ok:
            head = "Will not load. Fix these:"
        elif self.needs_process:
            head = "Loads, but not trusted: it runs in its own process and what it does isn't covered by the SDK's checks."
        else:
            return "Passes: trusted (everything it does goes through the SDK)."
        lines = [head] + [f"  {f}" for f in self.errors]
        if self.warnings:
            lines += ["Not trusted because:" if self.ok else "Also not trusted because:"]
            lines += [f"  {f}" for f in self.warnings]
        return "\n".join(lines)


def validate(files: dict[str, Path | bytes]) -> Report:
    """Check every file — given as a path, or as the exact bytes to check — and
    never import or execute any of them."""
    errors, warnings, foreign, unmediated, opaque = [], [], set(), set(), set()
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
        checker = _Checker(name, tree)
        checker.visit(tree)
        errors += checker.errors
        warnings += checker.warnings
        foreign |= checker.foreign
        unmediated |= checker.unmediated
        opaque |= checker.opaque
    return Report(sorted(set(errors)), sorted(set(warnings)), frozenset(foreign),
                  frozenset(unmediated), frozenset(opaque))


# --- classifying modules and the objects reachable from them -------------------

def _within(dotted: str, names: frozenset[str] | dict) -> str | None:
    """The longest entry of names that is dotted or a package above it."""
    parts = dotted.split(".")
    for i in range(len(parts), 0, -1):
        if ".".join(parts[:i]) in names:
            return ".".join(parts[:i])
    return None


def _classify(dotted: str) -> tuple[str, str]:
    """('pure'|'api'|'error'|'unmediated'|'foreign', message) for a module name."""
    top = dotted.partition(".")[0]
    if _within(dotted, PURE_MODULES):
        return "pure", ""
    if dotted in PLUGIN_API:
        return "api", ""
    if top == "kernel":
        return "error", f"is the kernel's machinery, not for plugins; {USE_THE_API}"
    fix = USE_SDK.get(dotted) or USE_SDK.get(top)
    if fix:
        return "error", f"reaches the outside world without the SDK; use {fix} instead"
    if top in INTERNALS or dotted in INTERNALS:
        return "error", "reaches into the interpreter or loads code by another route; not allowed in plugins or scripts"
    if top in UNMEDIATED:
        return "unmediated", UNMEDIATED[top]
    if top in sys.stdlib_module_names:
        return "unmediated", "is not on the validator's list of pure standard-library modules"
    return "foreign", "is a library outside the standard library"


def _resolve(dotted: list[str]) -> tuple[str, str] | None:
    """Read by name, where module.attr.attr... first leaves pure ground or the
    plugin API: (path so far, why), or None if it never does."""
    for i in range(1, len(dotted)):
        mod, name, here = ".".join(dotted[:i]), dotted[i], ".".join(dotted[:i + 1])
        if mod in PLUGIN_API:
            if here in PLUGIN_API:
                continue
            if name in PLUGIN_API_NAMES or name.startswith("__"):
                return None                          # the rest is that object's own
            return here, f"is not part of the plugin API; {USE_THE_API}"
        if (mod, name) in IMPURE_NAMES:
            return here, f"reaches outside the SDK (it is {here}); use {IMPURE_NAMES[mod, name]} instead"
        if name in ("main", "_main", "_test") and not dotted[i - 1][:1].isupper():    # a module's, not a class's
            return here, "is a command-line entry point, which reads files by itself; use the module's functions"
        # urllib.parse imported and urllib.request used; or a module a pure one holds (random._os, shlex.os)
        reached = name.lstrip("_") if name.lstrip("_") in sys.stdlib_module_names else here
        kind, message = _classify(reached)
        if kind == "error" or (kind == "unmediated" and reached != here):
            fix = message.split("; ", 1)[-1] if kind == "error" else "import it yourself (it runs untrusted)"
            return here, f"is the module '{reached}', reached through another module; {fix}"
    return None


# --- the checker ---------------------------------------------------------------

class _Checker(ast.NodeVisitor):
    def __init__(self, file: str, tree: ast.Module):
        self.file = file
        self.errors: list[Finding] = []
        self.warnings: list[Finding] = []
        self.foreign: set[str] = set()
        self.unmediated: set[str] = set()
        self.opaque: set[str] = set()
        self.aliases: dict[str, str] = {}          # local name -> dotted path in a pure module or the API
        self.bound = _bound_names(tree)            # names this file defines itself

    def _error(self, node: ast.AST, message: str) -> None:
        self.errors.append(Finding(self.file, getattr(node, "lineno", 0), message))

    def _untrusted(self, node: ast.AST, kind: str, label: str, message: str) -> None:
        getattr(self, kind).add(label)
        self.warnings.append(Finding(self.file, getattr(node, "lineno", 0), message))

    # imports

    def _module(self, node: ast.AST, dotted: str) -> str:
        kind, message = _classify(dotted)
        top = dotted.partition(".")[0]
        if kind == "error":
            self._error(node, f"imports '{dotted}', which {message}")
        elif kind in ("foreign", "unmediated"):
            self._untrusted(node, kind, top, f"imports '{top}', which {message}; so it runs in its own process and isn't trusted")
        return kind

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            if alias.name.split(".")[0] == "scripts":
                continue                             # a script beside a script, checked itself
            if self._module(node, alias.name) in ("pure", "api"):
                if alias.asname:
                    self.aliases[alias.asname] = alias.name
                else:
                    top = alias.name.partition(".")[0]
                    self.aliases[top] = top

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level or not node.module or node.module.split(".")[0] == "scripts":
            return                                   # the plugin's own files, or the scripts beside a script, checked themselves
        for alias in node.names:
            full = f"{node.module}.{alias.name}"
            if (node.module, alias.name) in PURE_NAMES:
                self.aliases[alias.asname or alias.name] = full
                continue
            # 'from urllib import parse' imports the pure module urllib.parse
            if alias.name != "*" and _classify(node.module)[0] not in ("pure", "api") and _classify(full)[0] in ("pure", "api"):
                self.aliases[alias.asname or alias.name] = full
                continue
            kind = self._module(node, node.module)
            if kind not in ("pure", "api"):
                return
            if alias.name == "*":                    # what it brings in can't be read by name
                if kind != "api":
                    self._error(node, f"'from {node.module} import *' hides what it brings in; name what you use "
                                      f"(from {node.module} import a, b)")
                continue
            bad = _resolve(full.split("."))
            if bad:
                self._error(node, f"imports '{bad[0]}', which {bad[1]}")
            else:
                self.aliases[alias.asname or alias.name] = full

    # names and attributes

    def visit_Name(self, node: ast.Name) -> None:
        name = node.id
        if name in BANNED_BUILTINS and not (name in SHADOWABLE and name in self.bound):
            self._error(node, f"{name}() " + _builtin_reason(name))
        elif _forbidden_dunder(name):
            self._error(node, f"'{name}' reaches interpreter internals; not allowed in plugins or scripts")
        elif name in REFLECTION - {"attrgetter", "methodcaller"} and name not in self.bound and not getattr(node, "_called", False):
            self._untrusted(node, "opaque", name, f"{name} used as a value hides which attribute is used; call it directly with a literal name")

    def visit_Attribute(self, node: ast.Attribute) -> None:
        chain = _chain(node)
        self._attr_name(node, node.attr, chain)
        if chain and chain[0] in self.aliases:
            bad = _resolve(self.aliases[chain[0]].split(".") + chain[1:])
            if bad:
                self._error(node, f"'{bad[0]}' {bad[1]}")
            full = self.aliases[chain[0]].split(".") + chain[1:]
            if isinstance(node.ctx, (ast.Store, ast.Del)):
                self._error(node, f"changes '{'.'.join(chain)}', which is shared with the app; keep your own state instead")
            elif node.attr in MUTATORS and len(full) > 2 and full[0] != "kernel" and full[-2][:1].islower():
                self._error(node, f"changes '{'.'.join(chain[:-1])}', which is shared with the app; keep your own state instead")
        elif isinstance(node.ctx, (ast.Store, ast.Del)) and _shared_target(node.value):
            self._error(node, f"changes '.{node.attr}' on a class shared with the app; keep your own state instead")
        self.generic_visit(node)

    def _attr_name(self, node: ast.AST, attr: str, chain: list[str] | None) -> None:
        if attr in FILE_READING_OPTIONS:
            self._error(node, f"'{attr}' makes it read files by itself; {FILE_READING_OPTIONS[attr]}")
        elif _forbidden_dunder(attr):
            self._error(node, f"'.{attr}' reaches interpreter internals; not allowed in plugins or scripts")
        elif attr in FRAME_ATTRS:
            self._error(node, f"'.{attr}' reaches interpreter frames; not allowed in plugins or scripts")
        elif attr.startswith("_") and not attr.startswith("__") and chain and chain[0] == "sdk":
            self._error(node, f"'sdk.{attr}' is private to the SDK; use its public capabilities")

    def visit_Assign(self, node: ast.Assign) -> None:
        # j = json; f = string.Formatter  ->  j and f are the same shared things
        chain = _chain(node.value)
        if chain and chain[0] in self.aliases:
            for target in node.targets:
                if isinstance(target, ast.Name):
                    self.aliases[target.id] = ".".join(self.aliases[chain[0]].split(".") + chain[1:])
        self.generic_visit(node)

    def visit_Subscript(self, node: ast.Subscript) -> None:
        chain = _chain(node.value)
        if isinstance(node.ctx, (ast.Store, ast.Del)) and chain and chain[0] in self.aliases:
            self._error(node, f"changes '{'.'.join(chain)}', which is shared with the app; keep your own state instead")
        self.generic_visit(node)

    def visit_Constant(self, node: ast.Constant) -> None:
        # a format string's fields are attribute lookups: '{0.__init__.__globals__}'.format(o)
        for field in re.findall(r"\{([^{}]*)\}", node.value) if isinstance(node.value, str) else ():
            bad = [a for a in re.findall(r"[.\[]\s*(\w+)", field) if _forbidden_dunder(a) or a in FRAME_ATTRS]
            if bad:
                self._error(node, f"the format field '{{{field}}}' reaches '{bad[0]}', a way into interpreter internals; "
                                  "not allowed in plugins or scripts")

    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        name = func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else None
        if isinstance(func, ast.Name):
            func._called = True
        for kw in node.keywords:
            if kw.arg in FILE_READING_OPTIONS:
                self._error(kw.value, f"'{kw.arg}' makes it read files by itself; {FILE_READING_OPTIONS[kw.arg]}")
        if name in REFLECTION and (isinstance(func, ast.Attribute) or name not in self.bound):
            self._reflection(node, name)
        if isinstance(func, ast.Attribute) and name in EFFECT_METHODS and (_chain(func) or [""])[0] != "sdk" \
                and (getattr(func.value, "attr", ""), EFFECT_METHODS[name]) != ("fs", f"sdk.fs.{name}"):   # win.fs.mkdir()
            self._error(node, f".{name}() touches files directly; use {EFFECT_METHODS[name]} instead")
        self.generic_visit(node)

    def _reflection(self, node: ast.Call, name: str) -> None:
        if name in ("attrgetter", "methodcaller"):
            names = node.args[:1] if name == "methodcaller" else node.args
            target = None
        else:
            names = node.args[1:2]
            target = node.args[0] if node.args else None
        if target is not None and _chain(target) and _chain(target)[0] == "sdk":
            self._error(node, f"{name}() on the SDK hides which capability is used; write sdk.<capability>.<method>(...) directly")
            return
        if name in ("setattr", "delattr") and target is not None and (_chain(target) or [""])[0] in self.aliases:
            self._error(node, f"{name}() changes a module shared with the app; keep your own state instead")
        literal = [n.value for n in names if isinstance(n, ast.Constant) and isinstance(n.value, str)]
        if not names or len(literal) != len(names):
            self._untrusted(node, "opaque", f"{name}()",
                            f"{name}() with a computed name hides which attribute is used; use a literal name or plain attribute access")
            return
        chain = _chain(target) if target is not None else None
        for text in literal:
            for part in text.split("."):
                self._attr_name(node, part, chain)
            if chain and chain[0] in self.aliases:
                bad = _resolve(self.aliases[chain[0]].split(".") + chain[1:] + text.split("."))
                if bad:
                    self._error(node, f"'{bad[0]}' {bad[1]}")



def _builtin_reason(name: str) -> str:
    what = {"open": "reaches files directly", "input": "reads the terminal directly"}.get(
        name, "runs code or exposes namespaces")
    return f"{what}; use {BANNED_BUILTINS[name]} instead"


def _forbidden_dunder(name: str) -> bool:
    return len(name) > 4 and name.startswith("__") and name.endswith("__") and name not in ALLOWED_DUNDERS


def _shared_target(node: ast.AST) -> bool:
    """type(x).attr = ..., x.__class__.attr = ..., sdk.attr = ...: changing a class others use too."""
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "type":
        return True
    chain = _chain(node)
    return bool(chain) and (chain[0] == "sdk" or "__class__" in chain)


def _chain(node: ast.AST) -> list[str] | None:
    """a.b.c -> ['a', 'b', 'c']; None when the root isn't a plain name."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        return [node.id] + parts[::-1]
    return None


def _bound_names(tree: ast.Module) -> set[str]:
    """Every name the file binds itself (parameters, assignments, defs, loops ...), imports aside."""
    bound = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            bound.add(node.id)
        elif isinstance(node, ast.arg):
            bound.add(node.arg)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(node.name)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            bound.add(node.name)
    return bound
