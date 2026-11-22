import pytest

from floor.validator import ALLOWED_DUNDERS, PURE_MODULES, Finding, Report, validate


def check(tmp_path, source, name="plugin.py"):
    path = tmp_path / name.replace("/", "_")
    path.write_text(source)
    return validate({name: path})


def messages(findings):
    return [f.message for f in findings]


# --- trusted --------------------------------------------------------------------

def test_clean_stdlib_plugin_is_trusted(tmp_path):
    r = check(tmp_path, '''
"""Counts words. Mentions __globals__ only in a docstring."""
from __future__ import annotations
import json, re, datetime
import urllib.parse
from urllib import parse
from collections import Counter, namedtuple
from email.utils import parseaddr
from secondbrain import Plugin, capability
from secondbrain.sdk import Denied
from . import helpers
from .parse import split
from .. import shared

Pair = namedtuple("Pair", "a b")
__version__ = "1.0"


class Notes(Plugin):
    name = "notes"
    __all__ = ["Notes"]

    def __init__(self):
        super().__init__()
        self._cache = {}

    def __repr__(self):
        return f"{type(self).__name__}() {self.__class__.__qualname__}"

    @capability("notes")
    def count(self, sdk, text: str, input: str = "") -> dict:
        sdk.log.info("counting")
        p = Pair(1, 2)._replace(a=3)._asdict()
        sdk.fs.write("notes/count.json", json.dumps(p))
        sdk.fs.mkdir("notes")
        getattr(self, "name", None)
        return dict(Counter(re.findall(r"[a-z]+", input + text + parse.quote(urllib.parse.unquote("a")))))


if __name__ == "__main__":
    print(Notes.__doc__)
''')
    assert r.ok and r.errors == [] and r.warnings == [], r.render()
    assert r.trusted and not r.needs_process
    assert r.render().startswith("Passes: trusted")


@pytest.mark.parametrize("module", sorted(PURE_MODULES))
def test_every_pure_module_is_trusted(tmp_path, module):
    assert check(tmp_path, f"import {module}\n").trusted


# --- errors: the outside world without the SDK, with the fix named -------------

@pytest.mark.parametrize("source,fix", [
    ("import os", "sdk.fs"), ("import os.path", "sdk.fs"), ("from os import path", "sdk.fs"),
    ("import sys", "sdk.log"), ("import shutil", "sdk.fs.move"), ("from pathlib import Path", "sdk.fs"),
    ("import glob", "sdk.fs.list"), ("import tempfile", "sdk.fs.temp"),
    ("import subprocess", "sdk.proc.run"), ("import multiprocessing", "sdk.proc"),
    ("import socket", "sdk.net.http"), ("from urllib.request import urlopen", "sdk.net.http"),
    ("from urllib import request", "sdk.net.http"), ("import http.client", "sdk.net.http"),
    ("import requests", "sdk.net.http"), ("import httpx", "sdk.net.http"),
    ("import logging", "sdk.log"), ("import posix", "sdk.fs"), ("import fileinput", "sdk.fs.read"),
])
def test_effect_modules_are_errors_that_name_the_sdk_way(tmp_path, source, fix):
    r = check(tmp_path, source)
    assert not r.ok and not r.trusted and len(r.errors) == 1
    assert fix in r.errors[0].message and "instead" in r.errors[0].message
    assert r.render().startswith("Will not load")


@pytest.mark.parametrize("module", ["ctypes", "importlib", "imp", "builtins", "gc", "inspect", "code", "codeop",
                                    "marshal", "pickle", "runpy", "pkgutil", "pdb", "timeit", "cProfile", "_thread", "floor"])
def test_interpreter_machinery_is_an_error(tmp_path, module):
    for source in (f"import {module}", f"from {module} import x"):
        r = check(tmp_path, source)
        assert not r.ok and len(r.errors) == 1 and f"'{module}'" in r.errors[0].message


def test_submodules_of_forbidden_modules_are_errors(tmp_path):
    assert not check(tmp_path, "import importlib.util").ok
    assert not check(tmp_path, "import floor.syscalls").ok


@pytest.mark.parametrize("source", ["import secondbrain.box", "from secondbrain import box", "from secondbrain.loader import x"])
def test_plugin_machinery_is_not_for_plugins(tmp_path, source):
    r = check(tmp_path, source)
    assert not r.ok and "import from 'secondbrain'" in r.errors[0].message


# The plugin API is a list of names, not of modules: what the API's own modules import
# (pathlib in manifest, json in wire, re in sdk) must not come along with them.
@pytest.mark.parametrize("source", [
    "from secondbrain import manifest\nmanifest.Path('/etc/passwd').open()",
    "import secondbrain.manifest as m\nm.Path('/etc/passwd').open()",
    "import secondbrain\nsecondbrain.manifest.Path('/etc/passwd').open()",
    "from secondbrain.manifest import Path",
    "from secondbrain import wire\nwire.json.loads('1')",
    "import secondbrain.wire",
    "import secondbrain.sdk\nsecondbrain.sdk.re.compile('x')",
    "from secondbrain import sdk\nsdk.re.compile('x')",
    "import secondbrain.plugin as p\np.re.compile('x')",
    "from secondbrain.sdk import re",
    "from secondbrain.sdk import Stream",
    "import secondbrain\nx = secondbrain.sdk.Kept",
])
def test_only_the_plugin_api_names_are_reachable_through_secondbrain(tmp_path, source):
    r = check(tmp_path, source)
    assert not r.ok, r.render()
    assert "plugins use" in r.errors[0].message and "Plugin, capability" in r.errors[0].message


def test_the_plugin_api_names_pass_by_every_route(tmp_path):
    r = check(tmp_path, '''
import secondbrain
import secondbrain.sdk
import secondbrain.plugin as sp
from secondbrain import Plugin, capability, approval_mode, dialog, SDK, Denied, Failed, Handle, handle
from secondbrain.sdk import SDK, Denied, Failed, Handle, handle
from secondbrain.plugin import Plugin, capability, approval_mode, dialog
from secondbrain import *

x = (secondbrain.Plugin, secondbrain.sdk.Failed, sp.capability, SDK.Failed, secondbrain.__name__)
''')
    assert r.trusted, r.render()


@pytest.mark.parametrize("call,fix", [
    ("open", "sdk.fs.read"), ("exec", "ordinary code"), ("eval", "json.loads"), ("compile", "ordinary code"),
    ("__import__", "import statement"), ("breakpoint", "sdk.log"), ("globals", ""), ("locals", ""),
    ("vars", ""), ("input", "setting"), ("help", ""), ("exit", "sdk.app.shutdown"),
])
def test_banned_builtins_are_errors(tmp_path, call, fix):
    r = check(tmp_path, f"\nresult = {call}('x')\n")
    assert not r.ok and len(r.errors) == 1           # __import__ is reported once, not also as a dunder
    assert r.errors[0].line == 2 and r.errors[0].message.startswith(f"{call}()") and fix in r.errors[0].message


@pytest.mark.parametrize("source", ["f = open", "def g(x, o=open):\n    pass", "h = [eval][0]", "k = map(exec, [])"])
def test_banned_builtins_are_refused_even_uncalled(tmp_path, source):
    assert not check(tmp_path, source).ok


def test_harmless_builtin_names_may_be_reused(tmp_path):
    r = check(tmp_path, "def f(input, vars=None):\n    help = input.strip()\n    return help, vars\n")
    assert r.trusted, r.render()


def test_open_method_is_not_the_builtin(tmp_path):
    r = check(tmp_path, "def f(z):\n    return z.open('a')\n")
    assert r.trusted


def test_banned_call_arguments_are_still_checked(tmp_path):
    r = check(tmp_path, "eval(x.__globals__)")
    assert len(r.errors) == 2


@pytest.mark.parametrize("source", [
    "x = f.__globals__", "x = o.__dict__", "x = c.__subclasses__()", "x = __builtins__", "x = __spec__",
    "x = type(o).__mro__", "__loader__", "x = C.__bases__",
])
def test_forbidden_dunders_are_errors(tmp_path, source):
    r = check(tmp_path, source)
    assert not r.ok and len(r.errors) == 1 and "interpreter internals" in r.errors[0].message


@pytest.mark.parametrize("dunder", sorted(ALLOWED_DUNDERS))
def test_allowed_dunders(tmp_path, dunder):
    r = check(tmp_path, f"x = o.{dunder}\ny = {dunder}\n")
    assert r.ok, r.errors


def test_dunder_definitions_are_fine(tmp_path):
    assert check(tmp_path, "class A:\n    def __getattribute__(self, n):\n        pass\n    def __del__(self):\n        pass\n").trusted


@pytest.mark.parametrize("source", [
    "def g():\n    yield 1\nx = g().gi_frame.f_builtins", "x = tb.tb_frame", "x = f.f_back.f_globals",
])
def test_frames_are_errors(tmp_path, source):
    r = check(tmp_path, source)
    assert not r.ok and "frames" in r.errors[0].message


@pytest.mark.parametrize("source", [
    "x = '{0.__init__.__globals__}'.format(o)",
    "import string\nv = string.Formatter().get_field('0.gi_frame.f_builtins', [g], {})",
    "import operator\nf = operator.attrgetter('__globals__')",
])
def test_strings_that_name_internals_are_errors(tmp_path, source):
    assert not check(tmp_path, source).ok


def test_harmless_dunder_strings_are_fine(tmp_path):
    assert check(tmp_path, "x = '__pycache__'\ny = '__main__'\nz = f'{a!r}__init__'\n").trusted


# --- errors: reaching impure things through pure modules ------------------------

@pytest.mark.parametrize("source,what", [
    ("import shlex\nshlex.os.remove('x')", "'shlex.os'"),
    ("import posixpath\nposixpath.os.system('x')", "'posixpath.os'"),
    ("import email.utils\nemail.utils.socket.socket()", "'email.utils.socket'"),
    ("from email import utils\nutils.os.system('x')", "'email.utils.os'"),
    ("from random import _os", "'random._os'"),
    ("import random as r\nr._os.system('x')", "'random._os'"),
    ("import urllib.parse\nurllib.request.urlopen('x')", "'urllib.request'"),
    ("import codecs\ncodecs.open('x')", "codecs.open"),
    ("from io import open", "io.open"),
    ("import io\nio.FileIO('x')", "io.FileIO"),
    ("import tokenize\ntokenize._builtin_open('x')", "io.open"),
    ("import contextlib\ncontextlib.chdir('/')", "contextlib.chdir"),
    ("import argparse\nargparse.FileType('w')", "argparse.FileType"),
    ("import mimetypes\nmimetypes.read_mime_types('x')", "mimetypes.read_mime_types"),
    ("import types\ntypes.FunctionType(c, {})", "types.FunctionType"),
    ("import typing\ntyping.get_type_hints(f)", "typing.get_type_hints"),
    ("import shlex\ngetattr(shlex, 'os')", "'shlex.os'"),
])
def test_impure_things_reached_through_pure_modules_are_errors(tmp_path, source, what):
    r = check(tmp_path, source)
    assert not r.ok and what in r.errors[0].message, r.render()


def test_star_import_that_brings_in_a_module_is_an_error(tmp_path):
    assert check(tmp_path, "from email.utils import *").trusted      # __all__ is clean
    r = check(tmp_path, "from uuid import *")                     # no __all__, and it imports os
    assert not r.ok and "import *" in r.errors[0].message, r.render()


@pytest.mark.parametrize("source", [
    "import json\njson.dumps = None", "import json\ndel json.loads", "import json\nsetattr(json, 'dumps', None)",
    "import mimetypes\nmimetypes.types_map['.x'] = 'y'", "from secondbrain import Plugin\nPlugin.run = None",
])
def test_changing_shared_modules_is_an_error(tmp_path, source):
    r = check(tmp_path, source)
    assert not r.ok and "shared with the app" in r.errors[0].message


@pytest.mark.parametrize("source", [
    "import json\nj = json\nj.dumps = None", "import string\nF = string.Formatter\nF.format = None",
    "type(sdk).call = None", "sdk.__class__.call = None", "sdk.fs = None",
    "import mimetypes\nmimetypes.knownfiles.append('x')", "from mimetypes import knownfiles\nknownfiles.append(1)",
])
def test_changing_shared_classes_and_state_is_an_error(tmp_path, source):
    r = check(tmp_path, source)
    assert not r.ok and "shared with the app" in r.errors[0].message, r.render()


def test_own_state_may_change(tmp_path):
    assert check(tmp_path, "x = []\nx.append(1)\nclass A:\n    n = 0\nA.n = 1\nself.y = 2\n").trusted


@pytest.mark.parametrize("source,what", [
    ("import traceback\nx = traceback.FrameSummary('/etc/hostname', 1, 'x').line", "traceback.FrameSummary"),
    ("import traceback\ntraceback.format_list([('/etc/hostname', 1, 'x', None)])", "traceback.format_list"),
    ("import mimetypes\nmimetypes.MimeTypes().read('/etc/hostname')", "mimetypes.MimeTypes"),
    ("import argparse\nargparse.ArgumentParser(fromfile_prefix_chars='@')", "fromfile_prefix_chars"),
    ("import posixpath\nposixpath.expandvars('$SECRET')", "posixpath.expandvars"),
    ("import posixpath\nposixpath.exists('/etc')", "posixpath.exists"),
    ("import shlex\nshlex.shlex('x')", "shlex.shlex"),
    ("import warnings\nwarnings.showwarning('m', UserWarning, '/etc/hostname', 1)", "warnings.showwarning"),
    ("import zoneinfo\nzoneinfo.reset_tzpath(['/etc'])", "zoneinfo.reset_tzpath"),
    ("import base64\nbase64.main()", "base64.main"), ("import json.tool\njson.tool.main()", "json.tool.main"),
])
def test_pure_modules_corners_that_read_files_are_errors(tmp_path, source, what):
    r = check(tmp_path, source)
    assert not r.ok and what in r.errors[0].message, r.render()


def test_string_annotations_are_checked_as_code(tmp_path):
    r = check(tmp_path, "def f(x: \"open('/etc/passwd').read()\") -> 'int':\n    pass\n")
    assert not r.ok and r.errors[0].message.startswith("open()") and r.errors[0].line == 1


@pytest.mark.parametrize("method", ["read_text", "write_text", "unlink", "mkdir", "iterdir"])
def test_effect_methods_are_errors_unless_on_the_sdk(tmp_path, method):
    assert not check(tmp_path, f"p.{method}()").ok
    assert check(tmp_path, f"sdk.fs.{method}('x')").trusted


def test_sdk_reflection_and_private_parts_are_errors(tmp_path):
    for source in ("getattr(sdk, 'db')", "setattr(sdk, 'x', 1)", "hasattr(sdk, 'x')", "x = sdk._transport",
                   "x = sdk.fs._sdk"):
        assert not check(tmp_path, source).ok, source
    assert check(tmp_path, "getattr(self, 'name', None)\nx = self._cache\nsdk.call('db.insert', 1)\n").trusted


# --- warnings: allowed, but not trusted ------------------------------------------

@pytest.mark.parametrize("source", ["import numpy", "import numpy.linalg", "from numpy.linalg import inv", "import numpy as np"])
def test_foreign_libraries_load_untrusted(tmp_path, source):
    r = check(tmp_path, source)
    assert r.ok and not r.trusted and r.needs_process
    assert r.foreign == {"numpy"} and r.unmediated == frozenset()
    assert messages(r.warnings) == ["imports 'numpy', which is a library outside the standard library; so it runs in its own process and isn't trusted"]
    assert "Not trusted because" in r.render()


@pytest.mark.parametrize("module", ["sqlite3", "zipfile", "tarfile", "gzip", "asyncio", "threading", "concurrent.futures",
                                    "platform", "mailbox", "xml.etree.ElementTree", "selectors"])
def test_stdlib_off_the_pure_list_loads_untrusted(tmp_path, module):
    r = check(tmp_path, f"import {module}")
    assert r.ok and not r.trusted and r.unmediated == {module.partition('.')[0]}


@pytest.mark.parametrize("source,label", [
    ("x = getattr(a, name)", "getattr()"), ("import operator\nf = operator.attrgetter(n)", "attrgetter()"),
    ("g = getattr", "getattr"), ("from operator import attrgetter\nf = attrgetter(n)", "attrgetter()"), ("p = q\nx = p.os", ".os"), ("x = thing._sys", "._sys"),
])
def test_code_the_validator_cannot_follow_loads_untrusted(tmp_path, source, label):
    r = check(tmp_path, source)
    assert r.ok and not r.trusted and r.opaque == {label}, r.render()


def test_other_objects_private_parts_make_code_untrusted(tmp_path):
    # a string inside typing.List[...] becomes a ForwardRef, whose private _evaluate runs it as code
    r = check(tmp_path, "import typing\nref = typing.get_args(typing.List[\"open('x')\"])[0]\nref._evaluate(None, None, recursive_guard=frozenset())\n")
    assert r.ok and not r.trusted and r.opaque == {"._evaluate"}
    assert not check(tmp_path, "import typing\ntyping._eval_type(x, {}, {})\n").trusted
    assert check(tmp_path, "def f(self, p):\n    return self._x, p._replace(a=1)._asdict()\n").trusted


def test_imports_inside_functions_and_try_blocks_count(tmp_path):
    r = check(tmp_path, '''
def load():
    try:
        import numpy
    except ImportError:
        import sqlite3
    if True:
        import ctypes
''')
    assert r.foreign == {"numpy"} and r.unmediated == {"sqlite3"}
    assert [(f.line, f.message.split(",")[0]) for f in r.errors] == [(8, "imports 'ctypes'")]


# --- the report -----------------------------------------------------------------

def test_multi_file_input_is_merged_and_sorted(tmp_path):
    (tmp_path / "helpers").mkdir()
    (tmp_path / "plugin.py").write_text("import sqlite3\nfrom .helpers import parse\nexec('1')\n")
    (tmp_path / "helpers" / "parse.py").write_text("import numpy\neval('1')\nimport pandas\n")
    r = validate({"plugin.py": tmp_path / "plugin.py", "helpers/parse.py": tmp_path / "helpers" / "parse.py"})
    assert r.foreign == {"numpy", "pandas"} and r.unmediated == {"sqlite3"} and r.needs_process
    assert [(f.file, f.line) for f in r.errors] == [("helpers/parse.py", 2), ("plugin.py", 3)]
    assert [(f.file, f.line) for f in r.warnings] == [("helpers/parse.py", 1), ("helpers/parse.py", 3), ("plugin.py", 1)]


def test_syntax_error_is_one_error_with_line(tmp_path):
    r = check(tmp_path, "x = 1\n\ndef broken(:\n    pass\n")
    assert not r.ok and len(r.errors) == 1
    assert r.errors[0].line == 3 and r.errors[0].message.startswith("syntax error")


def test_files_are_never_executed(tmp_path):
    marker = tmp_path / "ran"
    r = check(tmp_path, f"import numpy\nnumpy.save({str(marker)!r}, 1)\nraise SystemExit\n")
    assert r.ok and not marker.exists()


def test_finding_str_and_frozen():
    f = Finding("helpers/parse.py", 4, "boom")
    assert str(f) == "helpers/parse.py:4: boom"
    with pytest.raises(AttributeError):
        f.line = 5


def test_empty_input():
    r = validate({})
    assert isinstance(r, Report) and r.ok and r.trusted and not r.needs_process


def test_locks_from_threading_are_trusted_the_rest_is_not(tmp_path):
    source = '''
from threading import Lock, RLock, Event, Condition, Semaphore, BoundedSemaphore
from secondbrain import Plugin, capability

class Counter(Plugin):
    name = "counter"

    def on_load(self, sdk):
        self.lock, self.n = Lock(), 0

    @capability("counter")
    def bump(self, sdk) -> int:
        with self.lock:
            self.n += 1
            return self.n
'''
    assert check(tmp_path, source).trusted
    for other in ("from threading import Lock, Thread", "from threading import settrace", "import threading",
                  "import threading.Lock", "import threading.Lock as t"):
        r = check(tmp_path, source.replace("from threading import Lock, RLock, Event, Condition, Semaphore, BoundedSemaphore",
                                           other).replace("Lock()", "None"))
        assert r.ok and not r.trusted and r.unmediated == {"threading"}


def test_a_star_import_from_a_missing_module_does_not_crash(tmp_path):
    assert check(tmp_path, "from json.nothere import *\n") is not None
    assert not check(tmp_path, "from threading.Lock import *\n").trusted
