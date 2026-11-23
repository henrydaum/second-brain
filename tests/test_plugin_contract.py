"""The plugin contract: what the manifest reader sees, and the SDK's shape."""
import textwrap

import pytest

from secondbrain import Plugin, SDK, capability, manifest
from secondbrain.manifest import ManifestError
from secondbrain.sdk import Failed

HEALTH = '''
from secondbrain import Plugin, capability

class HealthTracker(Plugin):
    name = "health_tracker"
    description = "Track daily health numbers."
    requires = ["db"]
    pip = ["rapidfuzz"]
    settings = {"units": {"default": "metric", "description": "metric or imperial"}}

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
            chart = sdk.call("charts.draw", rows=rows)
        except sdk.Failed:
            chart = ""
        return chart

    def _helper(self):
        pass
'''

# The old /clear command, written against the new contract.
CLEAR = '''
from secondbrain import Plugin, capability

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


def write(tmp_path, text, name="plugin.py"):
    p = tmp_path / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(textwrap.dedent(text))
    return p


def test_manifest_reads_declarations_without_importing(tmp_path):
    m = manifest.read(write(tmp_path, HEALTH, "health.py"))
    assert m.name == "health_tracker"
    assert m.class_name == "HealthTracker"
    assert m.description == "Track daily health numbers."
    assert m.requires == ("db",)
    assert m.provides == ("health",)
    assert [x.full_name for x in m.methods] == ["health.log_steps", "health.summary"]
    assert [p.name for p in m.methods[0].parameters] == ["day", "steps"]        # self and sdk not counted
    assert m.pip == ("rapidfuzz",)
    assert m.settings == {"units": {"default": "metric", "description": "metric or imperial"}}
    assert m.defaults() == {"units": "metric"}
    assert m.hooks == ("on_load",)
    assert m.root == tmp_path and m.entry == "health.py" and list(m.files) == ["health.py"]
    assert len(m.files["health.py"]) == 64 and len(m.digest) == 64


def test_grants_are_extracted_from_the_code(tmp_path):
    m = manifest.read(write(tmp_path, HEALTH))
    assert m.grants == ("charts.draw", "db.define", "db.insert", "db.query")
    assert m.optional == ("charts",)       # used inside try/except, not required


def test_grants_of_the_old_clear_command(tmp_path):
    m = manifest.read(write(tmp_path, CLEAR))
    assert m.grants == ("conv.clear", "session.get")   # exactly the old hand-written 'requests'


def test_manifest_matches_the_imported_class(tmp_path):
    """What the parser says the class provides is what the class really provides."""
    path = write(tmp_path, HEALTH)
    ns = {}
    exec(compile(path.read_text(), str(path), "exec"), ns)
    m = manifest.read(path)
    assert list(ns["HealthTracker"].methods()) == [x.full_name for x in m.methods]
    assert ns["HealthTracker"].provides() == list(m.provides)


def test_several_capabilities_in_one_plugin(tmp_path):
    m = manifest.read(write(tmp_path, '''
        from secondbrain import Plugin, capability
        class Files(Plugin):
            name = "files"
            @capability("fs")
            def read(self, sdk, path: str) -> str: ...
            @capability("trash")
            def empty(self, sdk) -> None: ...
    '''))
    assert [x.full_name for x in m.methods] == ["fs.read", "trash.empty"]
    assert m.provides == ("fs", "trash")


# --- folder plugins ------------------------------------------------------------

def test_folder_plugin_follows_relative_imports(tmp_path):
    folder = tmp_path / "notes"
    write(folder, '''
        from secondbrain import Plugin, capability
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


def test_folder_plugin_needs_plugin_py(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(ManifestError, match="needs an entry file named plugin.py"):
        manifest.read(tmp_path / "empty")


def test_single_file_plugin_cannot_import_siblings(tmp_path):
    write(tmp_path, "X = 1\n", "helper.py")
    with pytest.raises(ManifestError, match="single-file plugin has no files beside it"):
        manifest.read(write(tmp_path, "from secondbrain import Plugin\nfrom .helper import X\nclass P(Plugin):\n    name = 'p'\n", "p.py"))


def test_relative_import_cannot_climb_out(tmp_path):
    folder = tmp_path / "p"
    write(folder, "from secondbrain import Plugin\nfrom ..other import X\nclass P(Plugin):\n    name = 'p'\n", "plugin.py")
    with pytest.raises(ManifestError, match="climbs out of the plugin's folder"):
        manifest.read(folder)


def test_missing_helper_is_named(tmp_path):
    folder = tmp_path / "p"
    write(folder, "from secondbrain import Plugin\nfrom .nothere import X\nclass P(Plugin):\n    name = 'p'\n", "plugin.py")
    with pytest.raises(ManifestError, match="cannot find '.nothere'"):
        manifest.read(folder)


# --- refusals -------------------------------------------------------------------

PREFIX = "from secondbrain import Plugin, capability\n"


@pytest.mark.parametrize("text, message", [
    # declarations
    ("class X(Plugin):\n    pass", "'name' is required"),
    ("class X(Plugin):\n    name = 'Bad Name'", "'name' is required"),
    ("class X(Plugin):\n    name = f'{1}'", "must be a literal"),
    ("class X(Plugin):\n    name = 'x'\n    name = 'y'", "declared twice"),
    ("class X(Plugin):\n    name = 'x'\n    requires = 'db'", "'requires' must be a list"),
    ("class X(Plugin):\n    name = 'x'\n    requires = ['db.insert']", "e.g. 'db', not 'db.insert'"),
    ("class X(Plugin):\n    name = 'x'\n    requires = ['db', 'db']", "lists a capability twice"),
    ("class X(Plugin):\n    name = 'x'\n    requires = ['call']", "reserved name"),
    ("class X(Plugin):\n    name = 'x'\n    @capability('class')\n    def go(self, sdk): pass", "reserved name"),
    ("class X(Plugin):\n    name = 'x'\n    requires = ['db']\n    @capability('db')\n    def go(self, sdk): pass", "which it provides itself"),
    ("class X(Plugin):\n    name = 'x'\n    pip = ['--index-url http://evil']", "pip entry"),
    ("class X(Plugin):\n    name = 'x'\n    pip = ['a; rm -rf /']", "pip entry"),
    ("class X(Plugin):\n    name = 'x'\n    settings = {'a': 1}", "'settings' must be a dict"),
    ("class X(Plugin):\n    name = 'x'\n    settings = {'a': {'description': 'no default'}}", "needs a JSON-shaped 'default'"),
    ("class X(Plugin):\n    name = 'x'\n    settings = {'Bad-Key': {'default': 1}}", "setting name"),
    # file shape
    ("class X(Plugin):\n    name = 'x'\nclass Y(Plugin):\n    name = 'y'", "one plugin per file"),
    ("x = 1", "no class subclassing Plugin"),
    ("class X(Plugin)\n    pass", "syntax error"),
    ("class Tool(Plugin):\n    name = 'tool'\nclass X(Tool):\n    name = 'x'", "must subclass Plugin directly"),
    ("from secondbrain import capability as cap\nclass X(Plugin):\n    name = 'x'", "do not rename"),
    ("import secondbrain as sb\nclass X(Plugin):\n    name = 'x'", "do not rename"),
    ("def capability(f): return f\nclass X(Plugin):\n    name = 'x'", "may not be redefined"),
    ("class X(Plugin):\n    name = 'x'\nPlugin = object", "may not be redefined"),
    ("class X(Plugin):\n    name = 'x'\n    def __init__(self, settings=None):\n        pass", "may not override __init__"),
    # hooks and provided methods
    ("class X(Plugin):\n    name = 'x'\n    def on_load(self):\n        pass", "def on_load(self, sdk):"),
    ("class X(Plugin):\n    name = 'x'\n    def on_unload(self, sdk, extra):\n        pass", "def on_unload(self, sdk):"),
    ("class X(Plugin):\n    name = 'x'\n    @capability\n    def go(self, sdk): pass", "say which capability"),
    ("class X(Plugin):\n    name = 'x'\n    @capability('Bad')\n    def go(self, sdk): pass", "capability name 'Bad'"),
    ("class X(Plugin):\n    name = 'x'\n    @capability(safe=True)\n    def go(self, sdk): pass", "takes the capability name and, if you like, a label"),
    ("class X(Plugin):\n    name = 'x'\n    @capability('a', 'safe')\n    def go(self, sdk): pass", "takes the capability name and, if you like, a label"),
    ("class X(Plugin):\n    name = 'x'\n    @capability('a')\n    def _hidden(self, sdk): pass", "must match"),
    ("class X(Plugin):\n    name = 'x'\n    @capability('a')\n    @staticmethod\n    def go(sdk): pass", "no decorator other than @capability"),
    ("class X(Plugin):\n    name = 'x'\n    @capability('a')\n    def go(self): pass", "must start 'def go(self, sdk, ...)'"),
    ("class X(Plugin):\n    name = 'x'\n    @capability('a')\n    def go(self, s): pass", "must start 'def go(self, sdk, ...)'"),
    ("class X(Plugin):\n    name = 'x'\n    @capability('a')\n    def go(self, sdk=None): pass", "'sdk' cannot have a default"),
    ("class X(Plugin):\n    name = 'x'\n    @capability('a')\n    def go(self, sdk, *a): pass", "cannot take *a"),
    ("class X(Plugin):\n    name = 'x'\n    @capability('a')\n    async def go(self, sdk): pass", "'go' is async; write it as a plain def"),
    ("class X(Plugin):\n    name = 'x'\n    async def on_load(self, sdk): pass", "'on_load' is async; write it as a plain def: 'def on_load(self, sdk):'"),
    ("class X(Plugin):\n    name = 'x'\n    async def on_unload(self, sdk): pass", "'on_unload' is async; write it as a plain def"),
    ("class X(Plugin):\n    name = 'x'\n    @capability('x', kind='dialog')\n    async def ask(self, sdk, dialog): pass", "'ask' is async; write it as a plain def"),
    ("class X(Plugin):\n    name = 'x'\n    @capability('x', kind='approval_mode')\n    async def careful(self, sdk, question): pass", "'careful' is async; write it as a plain def"),
    ("class X(Plugin):\n    name = 'x'\n    @capability('a')\n    def settings(self, sdk): pass", "reserved on Plugin"),
    ("class X(Plugin):\n    name = 'x'\n    @capability('a')\n    def go(self, sdk): pass\n    @capability('a')\n    def go(self, sdk): pass", "defined twice"),
    ("class X(Plugin):\n    name = 'x'\n    @capability('a')\n    def go(self, sdk, n=len('a')): pass", "must be a literal"),
    ("class X(Plugin):\n    name = 'x'\n    @capability('a')\n    def go(self, sdk, n=(1,2)): pass", "must be JSON-shaped"),
    # SDK uses the floor can't see through
    ("class X(Plugin):\n    name = 'x'\n    def on_load(self, sdk):\n        self.sdk = sdk", "there is no '.sdk' attribute"),
    ("class X(Plugin):\n    name = 'x'\n    def on_load(self, sdk):\n        self.sdk.db.insert()", "there is no '.sdk' attribute"),
    ("class X(Plugin):\n    name = 'x'\n    def on_load(self, sdk):\n        db = sdk.db\n        db.insert()", "use 'sdk.db.<method>(...)' directly"),
    ("class X(Plugin):\n    name = 'x'\n    def on_load(self, sdk):\n        s = sdk\n        s.db.insert()", "don't store it"),
    ("class X(Plugin):\n    name = 'x'\n    def on_load(self, sdk):\n        sdk = 1", "don't assign to 'sdk'"),
    ("class X(Plugin):\n    name = 'x'\n    def on_load(self, sdk):\n        n = 'db.insert'\n        sdk.call(n)", "needs a literal name"),
    ("class X(Plugin):\n    name = 'x'\n    def on_load(self, sdk):\n        getattr(self, 'sdk')", "looks like a way round"),
    ("class X(Plugin):\n    name = 'x'\n    def on_load(self, sdk):\n        sdk.db.insert.__closure__", "nothing may be read off"),
    ("class X(Plugin):\n    name = 'x'\n    def on_load(self, sdk):\n        sdk.db._hidden()", "not a capability method name"),
    ("class X(Plugin):\n    name = 'x'\n    def on_load(self, sdk):\n        sdk.update.__self__", "not a capability method name"),
    ("def helper(sdk):\n    return sdk\nclass X(Plugin):\n    name = 'x'", "don't store it"),
])
def test_manifest_rejects_bad_plugins_with_a_clear_message(tmp_path, text, message):
    with pytest.raises(ManifestError) as err:
        manifest.read(write(tmp_path, PREFIX + text))
    assert message in str(err.value)
    assert "plugin.py" in str(err.value)


def test_sdk_may_be_handed_to_helpers(tmp_path):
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
                if sdk.available():
                    pass
    ''')))
    assert m.grants == ("db.insert", "log.info")


def test_manifest_accepts_qualified_base_and_decorator(tmp_path):
    m = manifest.read(write(tmp_path, '''
        import secondbrain
        class X(secondbrain.Plugin):
            name = "x"
            @secondbrain.capability("thing")
            def go(self, sdk): pass
    '''))
    assert [x.full_name for x in m.methods] == ["thing.go"]


def test_manifest_records_method_signatures(tmp_path):
    m = manifest.read(write(tmp_path, '''
        from secondbrain import Plugin, capability
        class X(Plugin):
            name = "x"
            pip = ["requests>=2.0,<3", "rapidfuzz[speedup]", "numpy"]
            @capability("search")
            def go(self, sdk, query: str, limit: int = 10, *, deep: bool = False, **rest) -> list[str]:
                """Find things."""
    '''))
    assert m.pip == ("requests>=2.0,<3", "rapidfuzz[speedup]", "numpy")
    (meth,) = m.methods
    assert meth.full_name == "search.go" and meth.returns == "list[str]" and meth.doc == "Find things."
    assert [(p.name, p.annotation, p.default, p.has_default) for p in meth.parameters] == [
        ("query", "str", None, False), ("limit", "int", 10, True), ("deep", "bool", False, True), ("**rest", "", None, False)]


def test_manifest_missing_file(tmp_path):
    with pytest.raises(ManifestError, match="cannot read"):
        manifest.read(tmp_path / "nope.py")


def test_template_is_a_valid_plugin():
    from pathlib import Path
    m = manifest.read(Path(__file__).resolve().parent.parent / "templates" / "plugin.py")
    assert m.provides == ("greet",) and m.grants == ("clock.now", "log.info") and m.optional == ("clock", "log")


def test_read_script(tmp_path):
    p = write(tmp_path, "def main(sdk, n=1):\n    sdk.log.info(n)\n    return n * 2\ndef helper(x):\n    return x\n", "double.py")
    sm = manifest.read_script(p)
    assert sm.functions == ("main",) and sm.grants == ("log.info",) and list(sm.files) == ["double.py"]


def test_a_script_entry_function_cannot_be_async(tmp_path):
    # the floor calls it without awaiting, so an async one would never run
    p = write(tmp_path, "async def main(sdk):\n    sdk.log.info('hi')\nasync def helper(x):\n    return x\n", "hello.py")
    with pytest.raises(ManifestError, match="'main' is async; write it as a plain def: 'def main\\(sdk, ...\\):'"):
        manifest.read_script(p)


# --- the plugin class and the SDK -------------------------------------------------

class Clock(Plugin):
    name = "system_clock"

    @capability("clock")
    def now(self, sdk):
        return 1234


def test_plugin_instance_defaults():
    p = Clock(settings={"tz": "UTC"})
    assert p.settings == {"tz": "UTC"}
    assert Clock.settings == {}          # class-level declaration untouched
    assert list(Clock.methods()) == ["clock.now"]
    p.on_load(None); p.on_unload(None)   # hooks exist and are no-ops


def local_sdk(name, table):
    """An SDK whose transport calls plain functions — for tests of the SDK alone."""
    def transport(method, args, kwargs):
        if method not in table:
            raise Failed(f"'{method}' is not available to '{name}'", "unavailable")
        return table[method](*args, **kwargs)
    return SDK(name, transport, table)


def test_sdk_sends_every_call_through_its_transport():
    seen = []
    sdk = SDK("consumer", lambda m, a, k: seen.append((m, a, k)) or "ok", ["clock.now"])
    assert sdk.clock.now() == "ok"
    assert sdk.notes.search("q", limit=2) == "ok"
    assert sdk.call("x.y", 1) == "ok"
    assert seen == [("clock.now", [], {}), ("notes.search", ["q"], {"limit": 2}), ("x.y", [1], {})]
    assert sdk.available() == ["clock.now"] and dir(sdk.clock) == ["now"]
    with pytest.raises(Failed, match="is not a method name"):
        sdk.call("bare")
    with pytest.raises(AttributeError):
        sdk._private


def test_method_arguments_may_be_called_name():
    sdk = local_sdk("c", {"people.find": lambda name: name.upper()})
    assert sdk.people.find(name="henry") == "HENRY"
    assert sdk.call("people.find", name="henry") == "HENRY"


def test_anything_missing_raises_failed_so_try_except_works():
    sdk = local_sdk("consumer", {"notes.search": lambda query: [query]})
    for call in (lambda: sdk.fs.read(path="x"), lambda: sdk.notes.delete(), lambda: sdk.call("fs.read", path="x")):
        with pytest.raises(sdk.Failed, match="is not available to 'consumer'"):
            call()


def test_failed_and_denied_carry_codes():
    try:
        raise SDK.Denied("no")
    except SDK.Failed as exc:             # a broad except catches refusals too
        assert exc.error == "no" and exc.code == "denied"
    assert Failed("x", "timeout").code == "timeout"


def test_sdk_update_in_place():
    sdk = SDK("c", lambda *a: None)
    sdk.update(["clock.now"])
    assert sdk.available() == ["clock.now"]
    with pytest.raises(ValueError, match="capability.method"):
        sdk.update(["bare"])
