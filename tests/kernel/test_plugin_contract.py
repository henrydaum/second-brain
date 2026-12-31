"""The plugin contract: the manifest is read, never run (tenet 1), and every SDK call goes through one
transport (tenet 3).

A plugin's declarations, grants and helper files come from its source text; a broken plugin is refused
with the file and line and what to write instead.
"""
import textwrap

import pytest

from kernel import SDK, manifest
from kernel.manifest import ManifestError
from kernel.plugin import provided
from kernel.sdk import Failed

HEALTH = '''
from kernel import Plugin, capability

class HealthTracker(Plugin):
    name = "health_tracker"
    description = "Track daily health numbers."
    requires = ["db"]
    pip = ["rapidfuzz"]
    settings = {"units": {"type": "string", "default": "metric", "description": "metric or imperial"}}

    def on_load(self, sdk):
        sdk.db.define(table="health", columns=["day", "steps"])

    @capability("health")
    def log_steps(self, sdk, day: str, steps: int) -> None:
        """Record a day's steps."""
        sdk.db.insert(table="health", row={"day": day, "steps": steps})

    @capability("health")
    def summary(self, sdk, days: int = 7) -> str:
        rows = sdk.db.query(table="health", limit=days)
        try:
            chart = sdk.charts.draw(rows=rows)
        except sdk.Failed:
            chart = ""
        return chart

    def _helper(self):
        pass
'''

# The old /clear command, written against the new contract.
CLEAR = '''
from kernel import Plugin, capability

class Clear(Plugin):
    name = "clear_command"
    description = "Clear all messages in the current conversation"

    @capability("clear")
    def run(self, sdk, args: str = "") -> str:
        try:
            session = sdk.session.get()
        except sdk.Failed:
            return "No active session."
        if session is None:
            return "No active session."
        conv_id = session.get("conversation_id")
        if conv_id is None:
            return "No conversation loaded."
        try:
            sdk.conv.clear(conv_id)
        except sdk.Failed as exc:
            if "database" in exc.error and "not available" in exc.error:
                return "No active session."
            raise
        return "Conversation cleared."
'''

PREFIX = "from kernel import Plugin, capability\n"


def write(tmp_path, text, name="plugin.py"):
    p = tmp_path / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(textwrap.dedent(text))
    return p


def test_manifest_reads_declarations_without_importing(tmp_path):
    m = manifest.read(write(tmp_path, HEALTH + "\nraise SystemExit('never run')\n", "health.py"))
    assert m.name == "health_tracker" and m.class_name == "HealthTracker"
    assert m.description == "Track daily health numbers."
    assert m.requires == ("db",) and m.provides == ("health",) and m.pip == ("rapidfuzz",)
    assert [x.full_name for x in m.methods] == ["health.log_steps", "health.summary"]
    assert [p.name for p in m.methods[0].parameters] == ["day", "steps"]        # self and sdk not counted
    assert m.settings["units"]["default"] == "metric" and m.hooks == ("on_load",)
    # the SDK calls it makes are read from the code; one inside try/except is optional
    assert m.grants == ("charts.draw", "db.define", "db.insert", "db.query")


def test_manifest_matches_the_imported_class(tmp_path):
    """What the parser says the class provides is what the class really provides."""
    path = write(tmp_path, HEALTH)
    ns = {}
    exec(compile(path.read_text(), str(path), "exec"), ns)
    m = manifest.read(path)
    assert list(provided(ns["HealthTracker"])) == [x.full_name for x in m.methods]


def test_grants_of_the_old_clear_command(tmp_path):
    m = manifest.read(write(tmp_path, CLEAR))
    assert m.grants == ("conv.clear", "session.get")   # exactly the old hand-written 'requests'


def test_sdk_may_be_handed_to_helpers_and_a_string_is_just_a_string(tmp_path):
    m = manifest.read(write(tmp_path, PREFIX + textwrap.dedent('''
        def save(sdk, row):
            sdk.db.insert(row=row)
        def note(text, sdk=None):
            sdk.log.info(text)
        class X(Plugin):
            name = 'x'
            def on_load(self, sdk):
                save(sdk, {"a": 1})
                note("hi", sdk=sdk)
                topics = ['sdk', 'sdk.fs.read']
    ''')))
    assert m.grants == ("db.insert", "log.info")


# --- folder plugins ------------------------------------------------------------

def test_folder_plugin_follows_relative_imports(tmp_path):
    folder = tmp_path / "notes"
    write(folder, '''
        from kernel import Plugin, capability
        from .search import find
        from . import util
        class Notes(Plugin):
            name = "notes"
            @capability("notes")
            def search(self, sdk, q: str) -> list:
                return find(sdk, q)
    ''', "plugin.py")
    write(folder, "from .parse.split import words\ndef find(sdk, q):\n    sdk.log.info(q)\n    return words(q)\n", "search.py")
    write(folder, "def words(q):\n    return q.split()\n", "parse/split.py")
    write(folder, "X = 1\n", "util.py")
    write(folder, "raise SystemExit('never imported, never listed')\n", "unused.py")
    m = manifest.read(folder)
    assert m.entry == "plugin.py" and m.root == folder
    assert sorted(m.files) == ["parse/split.py", "plugin.py", "search.py", "util.py"]
    assert m.grants == ("log.info",)            # collected from the helper too


def test_a_plugin_cannot_reach_files_outside_itself(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(ManifestError, match="plugin.py"):
        manifest.read(tmp_path / "empty")
    write(tmp_path, "X = 1\n", "helper.py")
    with pytest.raises(ManifestError):
        manifest.read(write(tmp_path, "from kernel import Plugin\nfrom .helper import X\nclass P(Plugin):\n    name = 'p'\n", "p.py"))
    for source in ("from ..other import X", "from .nothere import X"):
        folder = tmp_path / "p"
        write(folder, f"from kernel import Plugin\n{source}\nclass P(Plugin):\n    name = 'p'\n", "plugin.py")
        with pytest.raises(ManifestError):
            manifest.read(folder)


# --- refusals -------------------------------------------------------------------


@pytest.mark.parametrize("text, line, hint", [
    # a declaration that is not a literal cannot be read without running the code
    ("class X(Plugin):\n    name = f'{1}'", 3, "literal"),
    ("class X(Plugin):\n    name = 'x'\n    requires = ['db.insert']", None, "'db'"),   # no line given here
    # a misspelt key in a setting would be ignored without a word
    ("class X(Plugin):\n    name = 'x'\n    settings = {'n': {'default': 1, 'descripton': 'typo'}}", 4, "'descripton'"),
    # the file's shape
    ("x = 1", None, "Plugin"),
    ("from kernel import capability as cap\nclass X(Plugin):\n    name = 'x'", 2, "rename"),
    # a provided method the kernel could not call as written
    ("class X(Plugin):\n    name = 'x'\n    @capability('a')\n    async def go(self, sdk): pass", 5, "def go(self, sdk"),
    # an SDK use the kernel cannot see through
    ("class X(Plugin):\n    name = 'x'\n    def on_load(self, sdk):\n        db = sdk.db\n        db.insert()", 5, "sdk.db.<method>"),
    ("class X(Plugin):\n    name = 'x'\n    def on_load(self, sdk):\n        n = 'db.insert'\n        sdk.call(n)", 6, "sdk.<capability>.<method>"),
])
def test_a_broken_plugin_is_refused_with_file_line_and_what_to_write(tmp_path, text, line, hint):
    with pytest.raises(ManifestError) as err:
        manifest.read(write(tmp_path, PREFIX + text))
    message = str(err.value)
    assert "plugin.py" in message and hint in message
    if line is not None:
        assert f"plugin.py:{line}:" in message


def test_template_is_a_valid_plugin():
    from pathlib import Path
    m = manifest.read(Path(__file__).resolve().parents[2] / "docs" / "templates" / "plugin.py")
    assert m.provides == ("greet",) and m.grants == ("clock.now", "log.info")


def test_read_script(tmp_path):
    p = write(tmp_path, "def main(sdk, n=1):\n    sdk.log.info(n)\n    return n * 2\ndef helper(x):\n    return x\n", "double.py")
    sm = manifest.read_script(p)
    assert sm.functions == ("main",) and sm.grants == ("log.info",) and list(sm.files) == ["double.py"]
    with pytest.raises(ManifestError, match="async"):      # the kernel calls it without awaiting
        manifest.read_script(write(tmp_path, "async def main(sdk):\n    sdk.log.info('hi')\n", "hello.py"))


# --- the SDK ----------------------------------------------------------------------

def local_sdk(name, table):
    """An SDK whose transport calls plain functions — for tests of the SDK alone."""
    def transport(method, args, kwargs):
        if method not in table:
            raise Failed(f"'{method}' is not available to '{name}'", "unavailable")
        return table[method](*args, **kwargs)
    return SDK(name, transport)


def test_sdk_sends_every_call_through_its_transport():
    seen = []
    sdk = SDK("consumer", lambda m, a, k: seen.append((m, a, k)) or "ok")
    assert sdk.clock.now() == "ok"
    assert sdk.notes.search("q", limit=2) == "ok"
    assert sdk.call("x.y", 1) == "ok"
    assert seen == [("clock.now", [], {}), ("notes.search", ["q"], {"limit": 2}), ("x.y", [1], {})]
    with pytest.raises(AttributeError):
        sdk._private


def test_anything_missing_raises_failed_so_try_except_works():
    sdk = local_sdk("consumer", {"notes.search": lambda query: [query]})
    for call in (lambda: sdk.fs.read(path="x"), lambda: sdk.notes.delete(), lambda: sdk.call("fs.read", path="x")):
        with pytest.raises(sdk.Failed) as err:
            call()
        assert err.value.code == "unavailable"
    try:
        raise SDK.Denied("no")
    except SDK.Failed as exc:             # a broad except catches refusals too
        assert exc.code == "denied"


def test_the_box_side_of_the_kernel_imports_nothing_else_from_it():
    """What runs inside a box (the front door, plugin, sdk, sandbox, wire, loader) is stdlib-only."""
    import ast
    from pathlib import Path
    box_side = {"__init__", "plugin", "sdk", "sandbox", "wire", "loader"}
    for name in box_side:
        tree = ast.parse((Path(manifest.__file__).parent / f"{name}.py").read_text())
        for node in ast.walk(tree):
            modules = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""] if isinstance(node, ast.ImportFrom) else []
            for m in modules:
                assert not m.startswith("kernel") or m.split(".")[1:2] in ([], *[[x] for x in box_side]), f"{name}.py imports {m}"
