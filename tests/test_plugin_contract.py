"""Checkpoint 1: the plugin contract, read without importing, and the blank SDK."""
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

    def on_load(self):
        self.sdk.db.define(table="health", columns=["day", "steps"])

    @capability("health")
    def log_steps(self, day: str, steps: int) -> None:
        """Record a day's steps."""
        self.sdk.db.insert(table="health", row={"day": day, "steps": steps})

    @capability("health")
    def summary(self, days: int = 7) -> str:
        sdk = self.sdk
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
    def run(self, args: str = "") -> str:
        try:
            session = self.sdk.session.get()
        except self.sdk.Failed:
            return "No active session."
        if session is None:
            return "No active session."
        conv_id = session.get("conversation_id")
        if conv_id is None:
            return "No conversation loaded."
        try:
            self.sdk.conv.clear(conv_id=conv_id)
        except self.sdk.Failed as exc:
            if "database" in exc.error and "not available" in exc.error:
                return "No active session."
            raise
        return "Conversation cleared."
'''


def write(tmp_path, text, name="plugin.py"):
    p = tmp_path / name
    p.write_text(textwrap.dedent(text))
    return p


def test_manifest_reads_declarations_without_importing(tmp_path):
    m = manifest.read(write(tmp_path, HEALTH))
    assert m.name == "health_tracker"
    assert m.class_name == "HealthTracker"
    assert m.description == "Track daily health numbers."
    assert m.requires == ("db",)
    assert m.provides == ("health",)
    assert [x.full_name for x in m.methods] == ["health.log_steps", "health.summary"]
    assert m.pip == ("rapidfuzz",)
    assert m.settings == {"units": {"default": "metric", "description": "metric or imperial"}}
    assert m.hooks == ("on_load",)
    assert len(m.digest) == 64


def test_grants_are_extracted_from_the_code(tmp_path):
    m = manifest.read(write(tmp_path, HEALTH))
    assert m.grants == ("charts.draw", "db.define", "db.insert", "db.query")
    assert m.optional == ("charts",)       # used inside try/except, not required


def test_grants_of_the_old_clear_command(tmp_path):
    m = manifest.read(write(tmp_path, CLEAR))
    assert m.grants == ("conv.clear", "session.get")   # exactly the old hand-written 'requests'
    assert m.requires == ()


def test_manifest_matches_the_imported_class(tmp_path):
    """What the parser says the class provides is what the class really provides."""
    path = write(tmp_path, HEALTH)
    ns = {}
    exec(compile(path.read_text(), str(path), "exec"), ns)
    m = manifest.read(path)
    assert list(ns["HealthTracker"].methods()) == [x.full_name for x in m.methods]
    assert ns["HealthTracker"].provides() == list(m.provides)


def test_several_capabilities_name_theirs_in_the_decorator(tmp_path):
    path = write(tmp_path, '''
        from secondbrain import Plugin, capability
        class Files(Plugin):
            name = "files"
            @capability("fs")
            def read(self, path: str) -> str: ...
            @capability("trash")
            def empty(self) -> None: ...
    ''')
    m = manifest.read(path)
    assert [x.full_name for x in m.methods] == ["fs.read", "trash.empty"]
    ns = {}
    exec(compile(path.read_text(), str(path), "exec"), ns)
    assert list(ns["Files"].methods()) == ["fs.read", "trash.empty"]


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
    ("class X(Plugin):\n    name = 'x'\n    @capability('class')\n    def go(self): pass", "reserved name"),
    ("class X(Plugin):\n    name = 'x'\n    requires = ['db']\n    @capability('db')\n    def go(self): pass", "which it provides itself"),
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
    # provided methods
    ("class X(Plugin):\n    name = 'x'\n    @capability\n    def go(self): pass", "say which capability"),
    ("class X(Plugin):\n    name = 'x'\n    @capability('Bad')\n    def go(self): pass", "capability name 'Bad'"),
    ("class X(Plugin):\n    name = 'x'\n    @capability(safe=True)\n    def go(self): pass", "takes only the capability name"),
    ("class X(Plugin):\n    name = 'x'\n    @capability('a', 'safe')\n    def go(self): pass", "takes only the capability name"),
    ("class X(Plugin):\n    name = 'x'\n    @capability('a')\n    def _hidden(self): pass", "must match"),
    ("class X(Plugin):\n    name = 'x'\n    @capability('a')\n    @staticmethod\n    def go(): pass", "no decorator other than @capability"),
    ("class X(Plugin):\n    name = 'x'\n    @capability('a')\n    def go(): pass", "first parameter is self"),
    ("class X(Plugin):\n    name = 'x'\n    @capability('a')\n    def go(self, *a): pass", "cannot take *a"),
    ("class X(Plugin):\n    name = 'x'\n    @capability('a')\n    async def go(self): pass", "cannot be async"),
    ("class X(Plugin):\n    name = 'x'\n    @capability('a')\n    def settings(self): pass", "reserved on Plugin"),
    ("class X(Plugin):\n    name = 'x'\n    @capability('a')\n    def on_load(self): pass", "reserved on Plugin"),
    ("class X(Plugin):\n    name = 'x'\n    @capability('a')\n    def go(self): pass\n    @capability('a')\n    def go(self): pass", "defined twice"),
    ("class X(Plugin):\n    name = 'x'\n    @capability('a')\n    def go(self, n=len('a')): pass", "must be a literal"),
    ("class X(Plugin):\n    name = 'x'\n    @capability('a')\n    def go(self, n=(1,2)): pass", "must be JSON-shaped"),
    # SDK use the floor can't see through
    ("class X(Plugin):\n    name = 'x'\n    def on_load(self):\n        helper(self.sdk)", "can only be used as sdk."),
    ("class X(Plugin):\n    name = 'x'\n    def on_load(self):\n        db = self.sdk.db\n        db.insert()", "use 'sdk.db.<method>(...)' directly"),
    ("class X(Plugin):\n    name = 'x'\n    def on_load(self):\n        getattr(self.sdk, 'db')", "can only be used as sdk."),
    ("class X(Plugin):\n    name = 'x'\n    def on_load(self):\n        n = 'db.insert'\n        self.sdk.call(n)", "needs a literal name"),
    ("class X(Plugin):\n    name = 'x'\n    def on_load(self):\n        s = self.sdk\n        s.db.insert()", "can only be used as sdk."),
    ("def helper(sdk):\n    return sdk\nclass X(Plugin):\n    name = 'x'", "can only be used as sdk."),
    ("class X(Plugin):\n    name = 'x'\n    def on_load(self):\n        h.sdk = self.sdk", "only 'self.sdk' may be used"),
    ("class X(Plugin):\n    name = 'x'\n    def on_load(self):\n        h.sdk.db.insert()", "only 'self.sdk' may be used"),
    ("class X(Plugin):\n    name = 'x'\n    def on_load(me):\n        me.sdk.db.insert()", "only 'self.sdk' may be used"),
    ("class X(Plugin):\n    name = 'x'\n    def on_load(self):\n        getattr(self, 'sdk')", "looks like a way round"),
    ("class X(Plugin):\n    name = 'x'\n    def on_load(self):\n        self.sdk.db.insert.__closure__", "nothing may be read off"),
    ("class X(Plugin):\n    name = 'x'\n    def on_load(self):\n        self.sdk.db._hidden()", "not a capability method name"),
    ("class X(Plugin):\n    name = 'x'\n    def on_load(self):\n        self.sdk.update.__self__", "not a capability method name"),
    ("class X(Plugin):\n    name = 'x'\n    def __init__(self, s, settings=None):\n        pass", "may not override __init__"),
])
def test_manifest_rejects_bad_plugins_with_a_clear_message(tmp_path, text, message):
    with pytest.raises(ManifestError) as err:
        manifest.read(write(tmp_path, PREFIX + text))
    assert message in str(err.value)
    assert "plugin.py" in str(err.value)


def test_manifest_accepts_qualified_base_and_decorator(tmp_path):
    m = manifest.read(write(tmp_path, '''
        import secondbrain
        class X(secondbrain.Plugin):
            name = "x"
            @secondbrain.capability("thing")
            def go(self): pass
    '''))
    assert [x.full_name for x in m.methods] == ["thing.go"]


def test_manifest_records_method_signatures(tmp_path):
    m = manifest.read(write(tmp_path, '''
        from secondbrain import Plugin, capability
        class X(Plugin):
            name = "x"
            pip = ["requests>=2.0,<3", "rapidfuzz[speedup]", "numpy"]
            @capability("search")
            def go(self, query: str, limit: int = 10, *, deep: bool = False, **rest) -> list[str]:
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
    assert m.provides == ("greet",) and m.grants == ("clock.now",) and m.optional == ("clock",)


class Clock(Plugin):
    name = "system_clock"

    @capability("clock")
    def now(self):
        return 1234


def test_plugin_instance_defaults():
    p = Clock(sdk="the-sdk", settings={"tz": "UTC"})
    assert p.sdk == "the-sdk"
    assert p.settings == {"tz": "UTC"}
    assert Clock.settings == {}          # class-level declaration untouched
    assert list(Clock.methods()) == ["clock.now"]
    p.on_load(); p.on_unload()           # hooks exist and are no-ops
    assert not hasattr(p, "on_install") and not hasattr(p, "on_uninstall")


def test_sdk_exposes_exactly_the_method_table():
    sdk = SDK("consumer", {"clock.now": lambda: 1234, "notes.search": lambda query: [query]})
    assert sdk.clock.now() == 1234
    assert sdk.notes.search(query="q") == ["q"]
    assert sdk.call("notes.search", query="z") == ["z"]
    assert dir(sdk.notes) == ["search"]
    assert sdk.available() == ["clock.now", "notes.search"]
    with pytest.raises(Failed):                      # no public table of raw handlers to reach round call()
        sdk.capabilities.get(name="clock.now")


def test_method_arguments_may_be_called_name():
    sdk = SDK("c", {"people.find": lambda name: name.upper()})
    assert sdk.people.find(name="henry") == "HENRY"
    assert sdk.call("people.find", name="henry") == "HENRY"


def test_anything_missing_raises_failed_so_try_except_works():
    sdk = SDK("consumer", {"notes.search": lambda query: [query]})
    for call in (lambda: sdk.fs.read(path="x"), lambda: sdk.notes.delete(), lambda: sdk.call("fs.read", path="x")):
        with pytest.raises(Failed, match="is not available to 'consumer'"):
            call()


def test_sdk_updates_in_place_without_a_new_object():
    sdk = SDK("consumer")
    with pytest.raises(Failed):
        sdk.clock.now()
    sdk.update({"clock.now": lambda: 1})
    assert sdk.clock.now() == 1
    sdk.update({})
    with pytest.raises(Failed):
        sdk.clock.now()
    with pytest.raises(ValueError, match="capability.method"):
        sdk.update({"bare": lambda: 0})


def test_plugin_can_catch_sdk_failed_the_natural_way():
    sdk = SDK("c", {"session.get": lambda: (_ for _ in ()).throw(RuntimeError("no session"))})
    try:
        sdk.session.get()
    except sdk.Failed as exc:
        assert "no session" in exc.error
    else:
        assert False, "should have raised"
    assert issubclass(sdk.Denied, sdk.Failed)


def test_sdk_wraps_handler_errors_as_failed():
    def boom():
        raise KeyError("nope")
    sdk = SDK("c", {"a.boom": boom})
    with pytest.raises(Failed, match="a.boom failed: KeyError"):
        sdk.a.boom()
    with pytest.raises(ValueError, match="not callable"):
        sdk.update({"a.b": 1})


def test_plugin_can_use_sdk_from_a_method():
    class Greeter(Plugin):
        name = "greeter"

        @capability("greet")
        def hello(self):
            return f"it is {self.sdk.clock.now()}"

    g = Greeter(SDK("greeter", {"clock.now": lambda: 5}))
    assert g.hello() == "it is 5"
