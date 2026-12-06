"""Kinds (tenet 8): a kind is a label on capability methods. Members are listed and called through it
by a literal kind name; members must fit their kind's definition; one plugin defines a kind; a closed
kind answers to its definer only; the kernel's own kinds are called by the kernel alone. Dialogs and
approval modes, the kernel's own two kinds, are covered by test_dialogs.py and test_approval_modes.py."""
import textwrap

import pytest

from kernel import kinds, paths
from kernel.dispatch import Dispatcher
from kernel.lifecycle import Lifecycle
from kernel.security import Chain
from kernel import Denied, Failed, manifest
from kernel.manifest import ManifestError, Method, Parameter

AGENT = '''
from kernel import Plugin, capability

class Agent(Plugin):
    name = "agent"
    kinds = {"tool": {"description": "A function the model may call. Any parameters; describe each under Args:.",
                      "meta": {"safe": False}}}

    @capability("agent")
    def run(self, sdk, name: str, args: dict) -> object:
        return sdk.kinds.call("tool", name, args)

    @capability("agent")
    def stream(self, sdk, name: str) -> list:
        return list(sdk.kinds.call("tool", name))

    @capability("agent")
    def tools(self, sdk) -> list:
        return sdk.kinds.list("tool")

    @capability("agent")
    def members(self, sdk, kind: str) -> list:
        return sdk.kinds.list(kind)

    @capability("agent")
    def defined(self, sdk) -> list:
        return sdk.kinds.defined()

    @capability("agent")
    def available(self, sdk) -> list:
        return sdk.available()

    @capability("agent")
    def listed(self, sdk) -> list:
        return [m["name"] for m in sdk.info.list()]

'''

WEATHER = '''
from typing import Literal
from kernel import Plugin, capability, policy

class Weather(Plugin):
    name = "weather"

    @capability("weather", kind="tool", label="look up the weather", safe=True)
    def forecast(self, sdk, city: str, days: int = 3, units: str | None = None,
                 mode: Literal["brief", "full"] = "brief", tags: list[str] = []) -> dict:
        """The weather forecast for a city.

        Args:
            city: the city's name, e.g. "Paris"
            days: how many days ahead,
                1 to 7
            units: "metric" or "imperial"

        Returns:
            a dict
        """
        return {"city": city, "days": days, "units": units, "mode": mode, "tags": tags}

    @policy("weather.forecast")
    def forecast_policy(self, sdk, request):
        """Asks about every city but Paris."""
        if request["args"].get("city") == "Paris":
            return None
        return sdk.ask("Look up the weather", request["args"]["city"])

    @capability("weather", kind="tool")
    def alerts(self, sdk):
        """Every alert, one at a time."""
        yield "storm"
        yield "flood"

    @capability("weather")
    def internal(self, sdk) -> str:
        return "not a tool"
'''

CHAT = '''
from kernel import Plugin, capability

class Chat(Plugin):
    name = "chat"
    kinds = {"frontend": {"description": "Shows the chat.", "params": ["text"], "closed": True}}

    @capability("chat")
    def show(self, sdk, text: str) -> list:
        return [sdk.kinds.call("frontend", m["name"], {"text": text}) for m in sdk.kinds.list("frontend")]
'''

FRONT = '''
from kernel import Plugin, capability

class Front(Plugin):
    name = "front"

    @capability("front", kind="frontend")
    def show(self, sdk, text: str) -> str:
        return "shown: " + text
'''

OTHER = '''
from kernel import Plugin, capability

class Other(Plugin):
    name = "other"

    @capability("other")
    def show(self, sdk, text: str) -> str:
        return sdk.front.show(text)

    @capability("other")
    def fronts(self, sdk) -> list:
        return sdk.kinds.list("frontend")

    @capability("other")
    def through(self, sdk, text: str) -> str:
        return sdk.kinds.call("frontend", "front.show", {"text": text})
'''


class Person:
    def __init__(self, *answers):
        self.answers, self.asked = list(answers), []

    def __call__(self, dialog):
        self.asked.append(dialog.question)
        return self.answers.pop(0) if self.answers else "no"


def write(name, source, tree="workspace"):
    folder = paths.tree(tree).path / "plugins"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.py"
    path.write_text(textwrap.dedent(source))
    return path


@pytest.fixture
def life(logfile):
    paths.ensure_layout()
    for name, source in [("agent", AGENT), ("weather", WEATHER), ("chat", CHAT), ("front", FRONT), ("other", OTHER)]:
        write(name, source)
    person = Person()
    life = Lifecycle(Dispatcher(answerer=person))
    life.person = person
    life.start()
    yield life
    life.stop()
    life.dispatcher.close()


def call(life, method, *args, chain=None, **kwargs):
    return life.dispatcher.dispatch(chain or Chain("user"), method, list(args), kwargs)


def read(tmp_path, body, head="from kernel import Plugin, capability\n"):
    p = tmp_path / "p.py"
    p.write_text(head + "class P(Plugin):\n    name = 'p'\n" + body)
    return manifest.read(p)


# --- the reader ---------------------------------------------------------------------------------

def test_the_reader_reads_kinds_and_members_from_the_source(tmp_path):
    (tmp_path / "weather.py").write_text(textwrap.dedent(WEATHER))
    forecast, alerts, internal = manifest.read(tmp_path / "weather.py").methods
    assert (forecast.kind, forecast.meta, forecast.label, forecast.stream) == ("tool", {"safe": True}, "look up the weather", False)
    assert (alerts.kind, alerts.stream) == ("tool", True)
    assert internal.kind == ""
    (tmp_path / "agent.py").write_text(textwrap.dedent(AGENT))
    m = manifest.read(tmp_path / "agent.py")
    assert set(m.kinds) == {"tool"}
    # calling through a kind is a grant of the kind, named by a literal, positionally or by keyword;
    # listing is no grant, so its kind may be worked out at run time
    assert "kind:tool" in m.grants and {"kinds.call", "kinds.list", "kinds.defined"} <= set(m.grants)
    m = read(tmp_path, '    def on_load(self, sdk):\n        sdk.kinds.list(self.kind)\n        sdk.kinds.call(kind="parser", name="a.b")\n')
    assert set(m.grants) == {"kinds.list", "kinds.call", "kind:parser"}


@pytest.mark.parametrize("body,error", [
    ('    @capability("p", extensions=[".pdf"])\n    def go(self, sdk): pass\n', "belong to a kind"),
    ('    @capability("p", kind="Tool")\n    def go(self, sdk): pass\n', "must match"),
    ('    kinds = {"tool": {}}\n', "'description' is required"),
    ('    def on_load(self, sdk):\n        sdk.kinds.call(KIND, "a.b")\n', "literal kind name"),
    ('    @capability("kinds")\n    def go(self, sdk): pass\n', "reserved"),
])
def test_the_reader_refuses_what_it_cannot_read(tmp_path, body, error):
    with pytest.raises(ManifestError, match=error):
        read(tmp_path, body, head="from kernel import Plugin, capability\nKIND = 'tool'\n")


# --- the kernel's check of members against their kinds -------------------------------------------

PARSERS = {"parser": {"definer": "parsers", "description": "Turns one file into text.", "params": ["path"],
                      "meta": {"extensions": []}}}
LLM = {"llm_backend": {"definer": "llm", "description": "x", "methods": {"chat": ["request"], "models": []},
                       "required": ["chat"]}}


@pytest.mark.parametrize("body,known,error", [
    ('    @capability("pdf", kind="parser")\n    def parse(self, sdk, file: str): pass\n', PARSERS, "def parse\\(self, sdk, path\\)"),
    ('    @capability("pdf", kind="parser", extension=".pdf")\n    def parse(self, sdk, path: str): pass\n', PARSERS, "extensions"),
    ('    @capability("openai", kind="llm_backend")\n    def models(self, sdk): pass\n', LLM, "needs a method 'chat'"),
    ('    kinds = {"dialog": {"description": "mine"}}\n', {}, "the kernel's own"),
])
def test_members_must_fit_their_kind(tmp_path, body, known, error):
    m = read(tmp_path, body)
    with pytest.raises(ManifestError, match=error):
        kinds.check(m, {**kinds.definitions([]), **known})


def test_definitions_come_from_disk_not_from_who_is_running(life):
    write("zparsers", '''
from kernel import Plugin, capability

class Parsers(Plugin):
    name = "zparsers"
    kinds = {"parser": {"description": "Turns one file into text.", "params": ["path"]}}
''')
    write("apdf", '''
from kernel import Plugin, capability

class Pdf(Plugin):
    name = "apdf"

    @capability("pdf", kind="parser")
    def parse(self, sdk, file: str) -> str:
        return file
''')
    life.sync()
    entries = {p["name"]: p for p in life.list()}
    assert entries["zparsers"]["state"] == "active" and entries["zparsers"]["kinds"] == ["parser"]
    assert entries["apdf"]["state"] == "failed"                      # checked against its definer, though that loads later
    assert "def parse(self, sdk, path)" in entries["apdf"]["error"]
    pdf = paths.WORKSPACE.path / "plugins" / "apdf.py"
    pdf.write_text(pdf.read_text().replace("file: str) -> str:\n        return file", "path: str) -> str:\n        return path"))
    life.sync()
    assert {p["name"]: p["state"] for p in life.list()}["apdf"] == "active"
    definer = paths.WORKSPACE.path / "plugins" / "zparsers.py"
    definer.write_text(definer.read_text().replace('["path"]', '["path", "mode"]'))
    life.sync()                                                      # its own file did not change: not kept running
    assert {p["name"]: p["state"] for p in life.list()}["apdf"] == "failed"


def test_two_definers_of_one_kind_conflict_and_the_running_one_keeps_it(life):
    write("agent2", AGENT.replace('name = "agent"', 'name = "agent2"').replace('"agent"', '"agent2"'))
    write("aaa", CHAT.replace('name = "chat"', 'name = "aaa"').replace('"closed": True', '"closed": False'))
    life.sync()
    entries = {p["name"]: p for p in life.list()}
    assert entries["agent2"]["state"] == "failed" and "already defined by 'agent'" in entries["agent2"]["error"]
    assert call(life, "agent.run", "weather.forecast", {"city": "Paris"})["city"] == "Paris"
    # an earlier name does not take a kind from the plugin already defining it
    assert entries["aaa"]["state"] == "failed" and "already defined by 'chat'" in entries["aaa"]["error"]
    assert {k["name"]: k["definer"] for k in call(life, "agent.defined")}["frontend"] == "chat"
    with pytest.raises(Failed) as err:                                 # still closed, to everyone but chat
        call(life, "other.show", "hi")
    assert err.value.code == "closed"
    report = call(life, "plugins.validate", str(paths.WORKSPACE.path / "plugins" / "aaa.py"))
    assert report["ok"] is False and "already defined by 'chat'" in report["errors"][0]


def test_an_unknown_kind_loads_with_a_note(life):
    write("typo", '''
from kernel import Plugin, capability

class Typo(Plugin):
    name = "typo"

    @capability("typo", kind="tol")
    def go(self, sdk) -> str:
        return "loaded"
''')
    life.sync()
    entry = {p["name"]: p for p in life.list()}["typo"]
    assert entry["state"] == "active" and entry["notes"] and "'tol'" in entry["notes"][0]
    assert call(life, "typo.go") == "loaded"


def test_plugins_validate_checks_kinds_too(life):
    bad = write("draft", '''
from kernel import Plugin, capability

class Draft(Plugin):
    name = "draft"

    @capability("draft", kind="tool", dangerous=True)
    def go(self, sdk) -> str:
        return ""
''', tree="bundled")
    report = call(life, "plugins.validate", str(bad))
    assert report["ok"] is False and "'dangerous'" in report["errors"][0]


def test_plugins_validate_says_what_a_plugins_author_needs_to_hear(life):
    source = '''
from kernel import Plugin, capability

class Typo(Plugin):
    name = "typo"

    @capability("typo", kind="tol")
    def go(self, sdk) -> str:
        import PIL
        return "loaded"
'''
    report = call(life, "plugins.validate", str(write("typo", source)))
    assert report["ok"] and any("'tol'" in w for w in report["warnings"])        # a misspelt kind is a warning
    folder = paths.WORKSPACE.path / "plugins" / "typo2"                           # a folder plugin, by its entry file
    folder.mkdir()
    (folder / "plugin.py").write_text(textwrap.dedent(source).replace("typo", "typo2"))
    assert call(life, "plugins.validate", "typo2/plugin.py")["name"] == "typo2"
    assert call(life, "plugins.validate", "typo2/plugin.py")["trusted"] is False  # PIL: its own process, your yes
    shipped = call(life, "plugins.validate", str(write("typo3", source.replace("typo", "typo3"), tree="bundled")))
    assert shipped["trusted"] is True and shipped["needs_process"] is False       # what ships with the app is trusted,
    assert all("'tol'" in w for w in shipped["warnings"])                         # with no warning that says otherwise
    # a wrong declaration is named with its line; a script's module-level limit in a plugin, with where it goes
    wrong = call(life, "plugins.validate", str(write("typo", source.replace('"typo"\n', '"typo"\n    timeout = "long"\n'))))
    assert wrong["ok"] is False and "typo.py:6: 'timeout'" in wrong["errors"][0]
    wrong = call(life, "plugins.validate", str(write("typo", source.replace("\nclass", "timeout: int = 900\n\nclass"))))
    assert wrong["ok"] is False and "typo.py:3:" in wrong["errors"][0] and "inside class Typo" in wrong["errors"][0]
    wrong = call(life, "plugins.validate", str(write("typo", source.replace('"typo"\n', '"typo"\n    sub_process = True\n'))))
    assert wrong["ok"] is False and "'subprocess'" in wrong["errors"][0]  # a near-miss of a declaration is not ignored
    own = source.replace('"typo"\n', '"typo"\n    kinds = {"tol": {"description": "x"}}\n')
    assert not any("'tol'" in w for w in call(life, "plugins.validate", str(write("typo", own)))["warnings"])   # its own kind


# --- closed kinds ------------------------------------------------------------------------------

def test_a_closed_kind_answers_to_its_definer_alone(life):
    assert call(life, "chat.show", "hi") == ["shown: hi"]            # the definer calls, through the kind
    for method in ("other.show",        # another plugin, directly
                   "other.through",     # ... or through the kind
                   "front.show"):       # nor the person directly
        with pytest.raises(Failed) as err:
            call(life, method, "hi")
        assert err.value.code == "closed", method
    with pytest.raises(Failed) as err:
        call(life, "other.fronts")                                   # nor list it
    assert err.value.code == "closed"
    life.unload("chat")                                              # it stays closed while the definer is away
    with pytest.raises(Failed) as err:
        call(life, "other.show", "hi")
    assert err.value.code == "closed"


def test_the_kernels_kinds_answer_to_the_kernel_alone(life):
    write("screen", '''
from kernel import Plugin, capability

class Screen(Plugin):
    name = "screen"

    @capability("screen", kind="dialog")
    def show(self, sdk, dialog: dict):
        return "yes"
''')
    life.sync()
    with pytest.raises(Failed) as err:
        call(life, "screen.show", {"kind": "approval"}, chain=Chain("user", ("other",)))
    assert err.value.code == "closed"
    with pytest.raises(Failed) as err:
        call(life, "kinds.list", "dialog")
    assert err.value.code == "closed"


def test_closed_members_are_hidden_from_info_and_available_but_described(life):
    assert "front.show" not in call(life, "agent.listed") and "chat.show" in call(life, "agent.listed")
    assert "front.show" not in call(life, "agent.available") and "weather.forecast" in call(life, "agent.available")
    assert "front.show" not in call(life, "info.list")
    described = {m["name"]: m for m in call(life, "plugins.describe", "front")["methods"]}
    assert described["front.show"]["kind"] == "frontend"


# --- the built-in: defined, list, call -----------------------------------------------------------

def test_defined_lists_every_kind(life):
    defined = {k["name"]: k for k in call(life, "agent.defined")}
    assert list(defined) == ["approval_mode", "dialog", "frontend", "repl", "tool"]
    assert defined["dialog"]["definer"] == "kernel" and defined["dialog"]["closed"] is True
    assert defined["tool"]["definer"] == "agent" and defined["tool"]["closed"] is False
    assert defined["frontend"]["definer"] == "chat" and defined["frontend"]["closed"] is True


def test_list_describes_every_member(life):
    tools = {t["name"]: t for t in call(life, "agent.tools")}
    assert list(tools) == ["weather.alerts", "weather.forecast"]
    forecast = tools["weather.forecast"]
    assert forecast["plugin"] == "weather" and forecast["label"] == "look up the weather"
    assert forecast["meta"] == {"safe": True} and tools["weather.alerts"]["meta"] == {"safe": False}   # the kind's default
    assert tools["weather.alerts"]["stream"] is True and forecast["stream"] is False
    assert forecast["schema"]["required"] == ["city"]
    assert forecast["schema"]["properties"]["days"] == {"type": "integer", "description": "how many days ahead, 1 to 7", "default": 3}
    with pytest.raises(Failed) as err:
        call(life, "kinds.list", "tol")
    assert err.value.code == "not_found"
    assert call(life, "agent.members", "tool") == call(life, "agent.tools")     # listing takes a computed kind
    with pytest.raises(Failed) as err:                                           # and keeps a closed kind closed
        call(life, "agent.members", "frontend")
    assert err.value.code == "closed"


@pytest.mark.parametrize("annotation,schema", [
    ("", {}), ("list[int]", {"type": "array", "items": {"type": "integer"}}),
    ("Optional[int]", {"type": ["integer", "null"]}), ("Literal['a'] | None", {"enum": ["a", None]}),
    ("int | str", {}),
])
def test_the_schema_rules(annotation, schema):
    m = Method("c", "m", (Parameter("x", annotation),))
    assert kinds.schema(m) == {"type": "object", "properties": {"x": schema}, "required": ["x"]}


def test_call_is_the_callers_own_call(life):
    assert call(life, "agent.run", "weather.forecast", {"city": "Paris", "days": 2}) == \
        {"city": "Paris", "days": 2, "units": None, "mode": "brief", "tags": []}
    assert call(life, "agent.stream", "weather.alerts") == ["storm", "flood"]        # a generator streams
    # A member whose policy asks: the person sees the real method, label and arguments,
    # and the caller's grant "kind:tool" stands for the call it never wrote out by name.
    life.person.answers = ["once"]
    assert call(life, "agent.run", "weather.forecast", {"city": "Oslo"})["city"] == "Oslo"
    (q,) = life.person.asked
    assert (q.call, q.label, q.args, q.who) == ("weather.forecast", "look up the weather", {"city": "Oslo"}, "workspace:agent")
    with pytest.raises(Denied) as err:
        call(life, "agent.run", "weather.forecast", {"city": "Rome"})              # the person says no
    assert err.value.code == "refused"
    assert "weather.forecast" not in life.get("agent").manifest.grants             # never written out by name


@pytest.mark.parametrize("kind,name,args,code", [
    ("tol", "weather.forecast", {}, "not_found"),
    ("tool", "weather.internal", {}, "not_found"),
    ("tool", "approvals.set_mode", {"name": "yolo"}, "not_found"),
    ("tool", "weather.forecast", {"city": "Paris", "town": 1}, "invalid_argument"),
])
def test_call_refuses_what_is_not_a_member(life, kind, name, args, code):
    with pytest.raises(Failed) as err:
        call(life, "kinds.call", kind, name, args, chain=Chain("user", ("agent",)))
    assert err.value.code == code
