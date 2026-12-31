"""The validator decides trust (tenet 2), by reading the code, never running it (tenet 1).

Pure standard library plus the SDK is trusted; a way around the SDK is refused with the SDK way named;
a library the validator cannot see into (or code it cannot follow) loads, but untrusted.
"""

import pytest

from kernel.validator import ALLOWED_DUNDERS, PURE_MODULES, validate


def check(tmp_path, source, name="plugin.py"):
    path = tmp_path / name.replace("/", "_")
    path.write_text(source)
    return validate({name: path})


# --- trusted --------------------------------------------------------------------

def test_clean_stdlib_plugin_is_trusted(tmp_path):
    r = check(tmp_path, '''
"""Counts words. Mentions __globals__ only in a docstring."""
from __future__ import annotations
import json, re, datetime
import urllib.parse
from urllib import parse
from collections import Counter, namedtuple
from kernel import Plugin, capability
from kernel.sdk import Denied
from . import helpers

Pair = namedtuple("Pair", "a b")


class Notes(Plugin):
    name = "notes"

    def __repr__(self):
        return f"{type(self).__name__}() {self.__class__.__qualname__}"

    @capability("notes")
    def count(self, sdk, text: str, input: str = "") -> dict:
        sdk.log.info("counting")
        p = Pair(1, 2)._replace(a=3)._asdict()
        sdk.fs.write("notes/count.json", json.dumps(p))
        getattr(self, "name", None)
        return dict(Counter(re.findall(r"[a-z]+", input + text + parse.quote(urllib.parse.unquote("a")))))


if __name__ == "__main__":
    print(Notes.__doc__)
''')
    assert r.ok and r.errors == [] and r.warnings == [], r.render()
    assert r.trusted and not r.needs_process


def test_the_pure_list_and_allowed_dunders_are_trusted(tmp_path):
    for module in sorted(PURE_MODULES):
        assert check(tmp_path, f"import {module}\n").trusted, module
    for dunder in sorted(ALLOWED_DUNDERS):
        assert check(tmp_path, f"x = o.{dunder}\ny = {dunder}\n").ok, dunder


def test_lookalikes_of_forbidden_things_are_fine(tmp_path):
    """Own names, own state and methods that merely share a name with a forbidden thing stay trusted."""
    for source in (
        "def f(input, vars=None):\n    help = input.strip()\n    return help, vars\n",
        "def f(z):\n    return z.open('a')\n",
        "class A:\n    def __getattribute__(self, n):\n        pass\n",
        "x = '__pycache__'\ny = '__main__'\n",
        "x = []\nx.append(1)\nclass A:\n    n = 0\nA.n = 1\nself.y = 2\n",
        "sdk.fs.read_text('x')\n",
        "win = sdk.node('Windows')\nwin.chat.rename('c', 'Plans')\nwin.fs.read_bytes('x')\n",
        "getattr(self, 'name', None)\nx = self._cache\nsdk.db.insert(1)\n",
        "import posixpath\nx = posixpath.relpath('/a/b/c', '/a')\n",      # builds a path; looks at nothing
    ):
        assert check(tmp_path, source).trusted, source


def test_the_plugin_api_names_pass_by_every_route(tmp_path):
    r = check(tmp_path, '''
import kernel
import kernel.sdk
import kernel.plugin as sp
from kernel import Plugin, capability, policy, SDK, Denied, Failed, Handle, handle
from kernel.plugin import Plugin, capability, policy
from kernel import *

x = (kernel.Plugin, kernel.sdk.Failed, sp.capability, SDK.Failed)
''')
    assert r.trusted, r.render()


# --- refused: a way around the SDK, with the SDK way named -------------------

@pytest.mark.parametrize("source,fix", [
    ("import os", "sdk.fs"), ("from pathlib import Path", "sdk.fs"),
    ("import subprocess", "sdk.proc.run"), ("import requests", "sdk.net.http"),
    ("x = open('x')", "sdk.fs.read"), ("x = eval('1')", "json.loads"),
])
def test_ways_around_the_sdk_are_refused_naming_the_sdk_way(tmp_path, source, fix):
    r = check(tmp_path, source)
    assert not r.ok and not r.trusted and len(r.errors) == 1
    assert fix in r.errors[0].message
    assert r.render().startswith("Will not load")


@pytest.mark.parametrize("source", [
    # interpreter machinery and the kernel itself
    "import ctypes", "from importlib import util", "import kernel.syscalls",
    # banned builtins, even uncalled
    "f = open", "k = map(exec, [])", "x = __import__('os')",
    # interpreter internals: dunders and frames
    "x = f.__globals__", "x = c.__subclasses__()", "x = tb.tb_frame", "import operator\nf = operator.attrgetter('__globals__')",
    "x = '{0.__init__.__globals__}'.format(o)",                          # a format field is an attribute lookup
    # the SDK's own insides
    "getattr(sdk, 'db')", "x = sdk._transport",
    # effect methods off the SDK
    "p.read_text()",
])
def test_the_interpreters_internals_are_refused(tmp_path, source):
    assert not check(tmp_path, source).ok, source


@pytest.mark.parametrize("source", [
    "from kernel import box", "from kernel import manifest\nmanifest.Path('/etc/passwd').open()",
    "import kernel.sdk\nkernel.sdk.re.compile('x')", "from kernel import dispatch",
])
def test_only_the_plugin_api_names_are_reachable_through_the_kernel(tmp_path, source):
    r = check(tmp_path, source)
    assert not r.ok and "kernel" in r.errors[0].message, r.render()


@pytest.mark.parametrize("source,what", [
    ("import shlex\nshlex.os.remove('x')", "shlex.os"), ("import random as r\nr._os.system('x')", "random._os"),
    ("import io\nio.FileIO('x')", "io.FileIO"),
    ("import shlex\ngetattr(shlex, 'os')", "shlex.os"),
    ("import posixpath\nposixpath.exists('/etc')", "posixpath.exists"),
    ("import traceback\nx = traceback.FrameSummary('/etc/hostname', 1, 'x').line", "traceback.FrameSummary"),
    ("import codecs\ncodecs.open('x')", "codecs.open"),
    ("import types\ntypes.FunctionType(c, {})", "types.FunctionType"),
    ("import typing\ntyping.get_type_hints(f)", "typing.get_type_hints"),
])
def test_impure_corners_of_pure_modules_are_refused(tmp_path, source, what):
    r = check(tmp_path, source)
    assert not r.ok and what in r.errors[0].message, r.render()


def test_star_imports_are_refused_but_the_plugin_apis(tmp_path):
    assert not check(tmp_path, "from uuid import *").ok                  # it would bring in uuid's os
    assert check(tmp_path, "from kernel import *").trusted
    assert not check(tmp_path, "from threading.Lock import *\n").trusted


@pytest.mark.parametrize("source", [
    "import json\njson.dumps = None", "import json\nj = json\nj.dumps = None",
    "from kernel import Plugin\nPlugin.run = None", "sdk.fs = None",
    "from mimetypes import knownfiles\nknownfiles.append(1)", "import mimetypes\nmimetypes.types_map['.x'] = 'y'",
])
def test_changing_what_is_shared_with_the_app_is_refused(tmp_path, source):
    r = check(tmp_path, source)
    assert not r.ok and "shared with the app" in r.errors[0].message, r.render()


# --- untrusted: loads, but in its own process ------------------------------------

@pytest.mark.parametrize("source,foreign,unmediated", [
    ("from numpy.linalg import inv", {"numpy"}, set()),
    ("import sqlite3", set(), {"sqlite3"}),
    ("import concurrent.futures", set(), {"concurrent"}),
])
def test_libraries_the_validator_cannot_see_into_load_untrusted(tmp_path, source, foreign, unmediated):
    r = check(tmp_path, source)
    assert r.ok and not r.trusted and r.needs_process
    assert r.foreign == foreign and r.unmediated == unmediated
    assert "Not trusted because" in r.render()


@pytest.mark.parametrize("source,label", [
    ("x = getattr(a, name)", "getattr()"), ("g = getattr", "getattr"),
])
def test_code_the_validator_cannot_follow_loads_untrusted(tmp_path, source, label):
    r = check(tmp_path, source)
    assert r.ok and not r.trusted and r.opaque == {label}, r.render()


def test_locks_from_threading_are_trusted_the_rest_is_not(tmp_path):
    assert check(tmp_path, "from threading import Lock, RLock, Event\nlock = Lock()\n").trusted
    for other in ("from threading import Lock, Thread", "import threading"):
        r = check(tmp_path, other)
        assert r.ok and not r.trusted and r.unmediated == {"threading"}


# --- the report -----------------------------------------------------------------

def test_every_file_and_nested_import_counts_and_findings_carry_file_and_line(tmp_path):
    (tmp_path / "helpers").mkdir()
    (tmp_path / "plugin.py").write_text("import sqlite3\nfrom .helpers import parse\nexec('1')\n")
    (tmp_path / "helpers" / "parse.py").write_text("def f():\n    try:\n        import numpy\n    except ImportError:\n        eval('1')\n")
    r = validate({"plugin.py": tmp_path / "plugin.py", "helpers/parse.py": tmp_path / "helpers" / "parse.py"})
    assert r.foreign == {"numpy"} and r.unmediated == {"sqlite3"} and r.needs_process
    assert [(f.file, f.line) for f in r.errors] == [("helpers/parse.py", 5), ("plugin.py", 3)]


def test_syntax_error_is_one_error_with_line(tmp_path):
    r = check(tmp_path, "x = 1\n\ndef broken(:\n    pass\n")
    assert not r.ok and len(r.errors) == 1 and r.errors[0].line == 3


def test_files_are_never_executed(tmp_path):
    marker = tmp_path / "ran"
    r = check(tmp_path, f"import numpy\nnumpy.save({str(marker)!r}, 1)\nraise SystemExit\n")
    assert r.ok and not marker.exists()
