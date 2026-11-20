import pytest

from floor.validator import ALLOWED_DUNDERS, Finding, Report, validate


def check(tmp_path, source, name="plugin.py"):
    path = tmp_path / name.replace("/", "_")
    path.write_text(source)
    return validate({name: path})


def messages(findings):
    return [f.message for f in findings]


def test_clean_stdlib_plugin(tmp_path):
    r = check(tmp_path, '''
import json, re, datetime
from collections import Counter
from secondbrain import Plugin, capability
from secondbrain.sdk import Denied
from . import helpers
from .parse import split
from .. import shared


class Notes(Plugin):
    name = "notes"
    __all__ = ["Notes"]

    def __init__(self):
        super().__init__()

    def __repr__(self):
        return f"{type(self).__name__}()"

    @capability("notes")
    def count(self, text: str) -> dict:
        sdk.log.info("counting")
        return dict(Counter(re.findall(r"\\w+", json.dumps(text))))


if __name__ == "__main__":
    print(Notes.__doc__)
''')
    assert r.ok and r.errors == [] and r.warnings == []
    assert r.foreign == frozenset() and r.unmediated == frozenset()
    assert r.needs_process is False


@pytest.mark.parametrize("source", ["import numpy", "import numpy.linalg", "from numpy.linalg import inv", "import numpy as np"])
def test_foreign_import_warns_and_needs_process(tmp_path, source):
    r = check(tmp_path, source)
    assert r.ok and r.errors == []
    assert r.foreign == {"numpy"} and r.unmediated == frozenset()
    assert r.needs_process
    assert messages(r.warnings) == ["imports 'numpy', a library outside the standard library; this plugin will run in its own process"]


@pytest.mark.parametrize("source,module", [
    ("import os", "os"), ("import os.path", "os"), ("from urllib.request import urlopen", "urllib"),
    ("import subprocess", "subprocess"), ("from pathlib import Path", "pathlib"), ("import logging", "logging"),
])
def test_unmediated_stdlib_warns_and_needs_process(tmp_path, source, module):
    r = check(tmp_path, source)
    assert r.ok and r.foreign == frozenset()
    assert r.unmediated == {module} and r.needs_process
    assert len(r.warnings) == 1 and f"'{module}'" in r.warnings[0].message


@pytest.mark.parametrize("call", ["open", "input"])
def test_open_and_input_are_unmediated(tmp_path, call):
    r = check(tmp_path, f"x = {call}('a')\n")
    assert r.ok and r.unmediated == {call} and r.needs_process
    assert r.warnings[0].line == 1 and r.warnings[0].message.startswith(f"{call}()")


def test_open_method_is_not_the_builtin(tmp_path):
    r = check(tmp_path, "def f(z):\n    return z.open('a')\n")
    assert r.ok and r.warnings == [] and not r.needs_process


def test_imports_inside_functions_and_try_blocks_count(tmp_path):
    r = check(tmp_path, '''
def load():
    try:
        import numpy
    except ImportError:
        from socket import socket
    if True:
        import ctypes
''')
    assert r.foreign == {"numpy"} and r.unmediated == {"socket"}
    assert [(f.line, f.message.split(",")[0]) for f in r.errors] == [(8, "imports 'ctypes'")]


@pytest.mark.parametrize("module", ["ctypes", "importlib", "imp", "builtins", "gc", "inspect", "code", "codeop", "marshal", "pickle"])
def test_forbidden_modules_are_errors(tmp_path, module):
    for source in (f"import {module}", f"from {module} import x"):
        r = check(tmp_path, source)
        assert not r.ok and len(r.errors) == 1 and f"'{module}'" in r.errors[0].message


def test_importlib_submodule_is_an_error(tmp_path):
    assert not check(tmp_path, "import importlib.util").ok


@pytest.mark.parametrize("call", ["exec", "eval", "compile", "__import__", "breakpoint", "globals", "locals", "vars"])
def test_forbidden_calls_are_errors(tmp_path, call):
    r = check(tmp_path, f"\nresult = {call}('x')\n")
    assert not r.ok
    assert len(r.errors) == 1  # __import__ is reported once, not also as a dunder
    assert r.errors[0].line == 2 and r.errors[0].message.startswith(f"{call}()")


def test_forbidden_call_arguments_are_still_checked(tmp_path):
    r = check(tmp_path, "eval(x.__class__)")
    assert len(r.errors) == 2


def test_error_messages_suggest_alternatives(tmp_path):
    assert "json.loads" in check(tmp_path, "eval('1')").errors[0].message
    assert "import statement" in check(tmp_path, "__import__('os')").errors[0].message


@pytest.mark.parametrize("source", [
    "x = ().__class__", "x = f.__globals__", "x = o.__dict__", "x = c.__subclasses__()",
    "x = __builtins__", "x = __spec__", "x = type(o).__mro__", "__loader__",
])
def test_forbidden_dunders_are_errors(tmp_path, source):
    r = check(tmp_path, source)
    assert not r.ok and len(r.errors) == 1 and "interpreter internals" in r.errors[0].message


@pytest.mark.parametrize("dunder", sorted(ALLOWED_DUNDERS))
def test_allowed_dunders(tmp_path, dunder):
    r = check(tmp_path, f"x = o.{dunder}\ny = {dunder}\n")
    assert r.ok, r.errors


def test_dunder_definitions_are_fine(tmp_path):
    r = check(tmp_path, "class A:\n    def __getattribute__(self, n):\n        pass\n    def __del__(self):\n        pass\n")
    assert r.ok


def test_reflection_on_sdk_is_an_error_but_not_elsewhere(tmp_path):
    for source in ("getattr(sdk, 'db')", "setattr(sdk, 'x', 1)", "hasattr(sdk, 'x')", "x = sdk._client"):
        assert not check(tmp_path, source).ok, source
    assert check(tmp_path, "getattr(self, 'name', None)\nx = self._cache\n").ok


def test_multi_file_input_is_merged_and_sorted(tmp_path):
    (tmp_path / "helpers").mkdir()
    (tmp_path / "plugin.py").write_text("import os\nfrom .helpers import parse\nexec('1')\n")
    (tmp_path / "helpers" / "parse.py").write_text("import numpy\neval('1')\nimport pandas\n")
    r = validate({"plugin.py": tmp_path / "plugin.py", "helpers/parse.py": tmp_path / "helpers" / "parse.py"})
    assert r.foreign == {"numpy", "pandas"} and r.unmediated == {"os"} and r.needs_process
    assert [(f.file, f.line) for f in r.errors] == [("helpers/parse.py", 2), ("plugin.py", 3)]
    assert [(f.file, f.line) for f in r.warnings] == [("helpers/parse.py", 1), ("helpers/parse.py", 3), ("plugin.py", 1)]


def test_syntax_error_is_one_error_with_line(tmp_path):
    r = check(tmp_path, "x = 1\n\ndef broken(:\n    pass\n")
    assert not r.ok and len(r.errors) == 1
    assert r.errors[0].line == 3 and r.errors[0].message.startswith("syntax error")


def test_files_are_never_executed(tmp_path):
    marker = tmp_path / "ran"
    r = check(tmp_path, f"import pathlib\npathlib.Path({str(marker)!r}).write_text('x')\nraise SystemExit\n")
    assert r.ok and not marker.exists()


def test_finding_str_and_frozen():
    f = Finding("helpers/parse.py", 4, "boom")
    assert str(f) == "helpers/parse.py:4: boom"
    with pytest.raises(AttributeError):
        f.line = 5


def test_empty_input():
    r = validate({})
    assert isinstance(r, Report) and r.ok and not r.needs_process
