"""Kinds: what a capability method is for. The mark (@capability(..., kind="tool")),
the definition (Plugin.kinds), the floor's checks on members, the closed rule, and
the built-in 'kinds' (defined, list, call). Dialogs and approval modes, the floor's
own two kinds, are covered by test_dialogs.py and test_approval_modes.py."""
import textwrap

import pytest

from floor import kinds, paths
from floor.dispatch import Dispatcher
from floor.lifecycle import Lifecycle
from floor.policy import Chain
from secondbrain import Denied, Failed, manifest
from secondbrain.manifest import ManifestError, Method, Parameter
from secondbrain.plugin import capability

AGENT = '''
from secondbrain import Plugin, capability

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
from secondbrain import Plugin, capability, policy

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
from secondbrain import Plugin, capability

class Chat(Plugin):
    name = "chat"
    kinds = {"frontend": {"description": "Shows the chat.", "params": ["text"], "closed": True}}

    @capability("chat")
    def show(self, sdk, text: str) -> list:
        return [sdk.kinds.call("frontend", m["name"], {"text": text}) for m in sdk.kinds.list("frontend")]
'''

FRONT = '''
from secondbrain import Plugin, capability

class Front(Plugin):
    name = "front"

    @capability("front", kind="frontend")
    def show(self, sdk, text: str) -> str:
        return "shown: " + text
'''

OTHER = '''
from secondbrain import Plugin, capability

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


def read(tmp_path, body, head="from secondbrain import Plugin, capability\n"):
    p = tmp_path / "p.py"
    p.write_text(head + "class P(Plugin):\n    name = 'p'\n" + body)
    return manifest.read(p)


# --- the reader ---------------------------------------------------------------------------------

def test_the_reader_reads_kind_meta_and_the_kinds_attribute(tmp_path):
    (tmp_path / "weather.py").write_text(textwrap.dedent(WEATHER))
    forecast, alerts, internal = manifest.read(tmp_path / "weather.py").methods
    assert (forecast.kind, forecast.meta, forecast.label, forecast.stream) == ("tool", {"safe": True}, "look up the weather", False)
    assert (alerts.kind, alerts.meta, alerts.stream) == ("tool", {}, True)
    assert (internal.kind, internal.meta, internal.stream) == ("", {}, False)
    (tmp_path / "agent.py").write_text(textwrap.dedent(AGENT))
    m = manifest.read(tmp_path / "agent.py")
    assert m.kinds == {"tool": {"description": "A function the model may call. Any parameters; describe each under Args:.",
                                "meta": {"safe": False}}}
    assert "kind:tool" in m.grants and {"kinds.call", "kinds.list", "kinds.defined"} <= set(m.grants)
    assert m.optional == ("info", "kinds")                             # the kind: grant is not a capability


def test_a_yield_in_a_nested_function_is_not_a_stream(tmp_path):
    (m,) = read(tmp_path, '''
    @capability("p")
    def go(self, sdk) -> list:
        def inner():
            yield 1
        return list(inner())
''').methods
    assert m.stream is False


@pytest.mark.parametrize("body,error", [
    ('    @capability("p", extensions=[".pdf"])\n    def go(self, sdk): pass\n',
     "keywords other than label and kind belong to a kind"),
    ('    @capability("p", kind="parser", extensions=EXT)\n    def go(self, sdk): pass\n',
     "'extensions' on 'go' must be a literal"),
    ('    @capability("p", kind="parser", extensions=(1, 2))\n    def go(self, sdk): pass\n', "must be JSON-shaped"),
    ('    @capability("p", kind=3)\n    def go(self, sdk): pass\n', "the kind of 'go' must be plain text"),
    ('    @capability("p", kind="Tool")\n    def go(self, sdk): pass\n', "the kind of 'go' must match"),
    ('    @capability("p", **{"kind": "tool"})\n    def go(self, sdk): pass\n', "takes the capability name"),
    ('    kinds = ["tool"]\n', "'kinds' must be a dict"),
    ('    kinds = {"tool": {}}\n', "kinds\\['tool'\\]: 'description' is required"),
    ('    kinds = {"Tool": {"description": "x"}}\n', "a kind's name must match"),
    ('    kinds = {"tool": {"description": "x", "colour": 1}}\n', "unknown key 'colour'; a kind has description, params"),
    ('    kinds = {"tool": {"description": "x", "params": ["a"], "methods": {"b": []}}}\n',
     "kinds\\['tool'\\]: 'params' and 'methods' cannot both be given"),
    ('    kinds = {"tool": {"description": "x", "required": ["a"]}}\n', "'required' goes with 'methods'"),
    ('    kinds = {"tool": {"description": "x", "params": ["a b"]}}\n', "'params' must be a list of distinct parameter names"),
    ('    kinds = {"tool": {"description": "x", "params": ["self", "a"]}}\n', "'params' must be a list of distinct parameter names after self and sdk"),
    ('    kinds = {"tool": {"description": "x", "params": ["class"]}}\n', "'params' must be a list"),
    ('    kinds = {"tool": {"description": "x", "methods": {"class": []}}}\n', "method name 'class' must match .* and not be a Python keyword"),
    ('    kinds = {"tool": {"description": "x", "methods": {"chat": ["sdk"]}}}\n', "methods\\['chat'\\]\" must be a list"),
    ('    kinds = {"tool": {"description": "x", "meta": {"class": 1}}}\n', "not 'sdk', not a Python keyword"),
    ('    kinds = {"tool": {"description": "x", "meta": {"sdk": 1}}}\n', "not 'sdk', not a Python keyword"),
    ('    @capability("p", kind="tool", kind="parser")\n    def go(self, sdk): pass\n', "p.py:7: keyword 'kind' is given twice on 'go'"),
    ('    @capability("p", kind="tool", sdk=1)\n    def go(self, sdk): pass\n', "'sdk' cannot be a keyword of 'go'"),
    ('    kinds = {"tool": {"description": "x", "params": ["a", "a"]}}\n', "'params' must be a list of distinct"),
    ('    kinds = {"tool": {"description": "x", "methods": {}}}\n', "'methods' must be a dict"),
    ('    kinds = {"tool": {"description": "x", "methods": {"chat": ["r"]}, "required": ["talk"]}}\n',
     "'required' names 'talk', which is not in 'methods'"),
    ('    kinds = {"tool": {"description": "x", "meta": {"label": ""}}}\n', "'label' and 'kind' are @capability's own"),
    ('    kinds = {"tool": {"description": "x", "meta": {"a": {1, 2}}}}\n', "'meta' must be a dict of {keyword: its JSON-shaped default}"),
    ('    kinds = {"tool": {"description": "x", "closed": 1}}\n', "'closed' must be True or False"),
    ('    def on_load(self, sdk):\n        sdk.kinds.call(KIND, "a.b")\n',
     'sdk.kinds.call needs a literal kind name like "tool", so the floor can see what it may reach'),
    ('    def on_load(self, sdk):\n        k = "tool"\n        sdk.kinds.list(k)\n', "sdk.kinds.list needs a literal kind name"),
    ('    def on_load(self, sdk):\n        sdk.call("kinds.call", KIND, "a.b")\n', "sdk.kinds.call needs a literal kind name"),
    ('    @capability("kinds")\n    def go(self, sdk): pass\n', "'kinds' is a reserved name"),
])
def test_the_reader_refuses_what_it_cannot_read(tmp_path, body, error):
    with pytest.raises(ManifestError, match=error):
        read(tmp_path, body, head="from secondbrain import Plugin, capability\nEXT = []\nKIND = 'tool'\n")


def test_the_kind_may_be_a_keyword_too(tmp_path):
    m = read(tmp_path, '    def on_load(self, sdk):\n        sdk.kinds.list(kind="tool")\n        sdk.call("kinds.call", "parser", "a.b")\n')
    assert set(m.grants) == {"kinds.list", "kinds.call", "kind:tool", "kind:parser"}


def test_the_decorator_checks_its_keywords_too():
    with pytest.raises(TypeError, match="keywords other than label and kind belong to a kind"):
        capability("x", extensions=[])
    with pytest.raises(TypeError, match="kind is a name"):
        capability("x", kind="Tool")
    fn = capability("x", kind="tool", safe=True)(lambda self, sdk: None)
    assert (fn.__kind__, fn.__meta__) == ("tool", {"safe": True})


# --- the floor's check of members against their kinds -------------------------------------------

PARSERS = {"parser": {"definer": "parsers", "description": "Turns one file into text.", "params": ["path"],
                      "meta": {"extensions": []}}}
LLM = {"llm_backend": {"definer": "llm", "description": "x", "methods": {"chat": ["request"], "models": []},
                       "required": ["chat"]}}


@pytest.mark.parametrize("body,known,error", [
    ('    @capability("pdf", kind="parser")\n    def parse(self, sdk, file: str): pass\n', PARSERS,
     "pdf.parse is a parser, and a parser is written 'def parse\\(self, sdk, path\\):'"),
    ('    @capability("pdf", kind="parser")\n    def parse(self, sdk, path: str = ""): pass\n', PARSERS, "a parser is written"),
    ('    @capability("pdf", kind="parser", extension=".pdf")\n    def parse(self, sdk, path: str): pass\n', PARSERS,
     "'extension' on pdf.parse is not a keyword of the kind 'parser'; it takes extensions"),
    ('    @capability("openai", kind="llm_backend")\n    def chat(self, sdk, request): pass\n'
     '    @capability("openai", kind="llm_backend")\n    def model(self, sdk): pass\n', LLM,
     "'model' is not an llm_backend method; did you mean 'models'\\?"),
    ('    @capability("openai", kind="llm_backend")\n    def chat(self, sdk, req): pass\n', LLM,
     "openai.chat is llm_backend.chat, and llm_backend.chat is written 'def chat\\(self, sdk, request\\):'"),
    ('    @capability("openai", kind="llm_backend")\n    def models(self, sdk): pass\n', LLM,
     "'openai' is an llm_backend, and an llm_backend needs a method 'chat' marked @capability\\(\"openai\", kind=\"llm_backend\"\\)"),
    ('    kinds = {"dialog": {"description": "mine"}}\n', {}, "the kind 'dialog' is the floor's own; choose another name"),
])
def test_members_must_fit_their_kind(tmp_path, body, known, error):
    m = read(tmp_path, body)
    with pytest.raises(ManifestError, match=error):
        kinds.check(m, {**kinds.definitions([]), **known})


def test_definitions_fill_in_the_optional_keys(tmp_path):
    m = read(tmp_path, '    kinds = {"llm": {"description": "x", "methods": {"chat": ["request"], "models": []}},\n'
                       '             "tool": {"description": "y"}}\n')
    known = kinds.definitions([m])
    assert known["llm"] == {"definer": "p", "description": "x", "methods": {"chat": ["request"], "models": []},
                            "required": ["chat", "models"], "meta": {}, "closed": False}
    assert known["tool"] == {"definer": "p", "description": "y", "meta": {}, "closed": False}


def test_a_fitting_member_passes_and_an_unknown_kind_is_noted(tmp_path):
    m = read(tmp_path, '    @capability("openai", kind="llm_backend")\n    def chat(self, sdk, request): pass\n'
                       '    @capability("openai", kind="llm_backend")\n    def models(self, sdk): pass\n'
                       '    @capability("pdf", kind="parser", extensions=[".pdf"])\n    def parse(self, sdk, path): pass\n'
                       '    @capability("pdf", kind="tol")\n    def other(self, sdk): pass\n')
    known = {**kinds.definitions([]), **LLM, **PARSERS}
    kinds.check(m, known)
    assert kinds.notes(m, known) == ["nobody defines the kind 'tol'"]


def test_definitions_come_from_disk_not_from_who_is_running(life):
    write("zparsers", '''
from secondbrain import Plugin, capability

class Parsers(Plugin):
    name = "zparsers"
    kinds = {"parser": {"description": "Turns one file into text.", "params": ["path"]}}
''')
    write("apdf", '''
from secondbrain import Plugin, capability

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
    assert "pdf.parse is a parser, and a parser is written 'def parse(self, sdk, path):'" in entries["apdf"]["error"]


def test_two_definers_of_one_kind_conflict(life):
    write("agent2", AGENT.replace('name = "agent"', 'name = "agent2"').replace('"agent"', '"agent2"'))
    life.sync()
    entry = {p["name"]: p for p in life.list()}["agent2"]
    assert entry["state"] == "failed" and "the kind 'tool' is already defined by 'agent'" in entry["error"]
    assert call(life, "agent.run", "weather.forecast", {"city": "Paris"})["city"] == "Paris"   # the first by name won


def test_a_running_definer_keeps_its_kind_from_a_newcomer_with_an_earlier_name(life):
    write("aaa", CHAT.replace('name = "chat"', 'name = "aaa"').replace('"closed": True', '"closed": False'))
    life.sync()
    entry = {p["name"]: p for p in life.list()}["aaa"]
    assert entry["state"] == "failed" and "the kind 'frontend' is already defined by 'chat'" in entry["error"]
    assert {k["name"]: k["definer"] for k in call(life, "agent.defined")}["frontend"] == "chat"
    with pytest.raises(Failed) as err:                                 # still closed, to everyone but chat
        call(life, "other.show", "hi")
    assert err.value.code == "closed"
    assert call(life, "chat.show", "hi") == ["shown: hi"]
    report = call(life, "plugins.validate", str(paths.WORKSPACE.path / "plugins" / "aaa.py"))
    assert report["ok"] is False and report["errors"] == [
        f"{paths.WORKSPACE.path / 'plugins' / 'aaa.py'}: would fail to load: the kind 'frontend' is already defined by 'chat'"]


def test_a_squatter_that_runs_first_keeps_the_kind_from_the_later_definer(life):
    write("aaa", CHAT.replace('name = "chat"', 'name = "aaa"'), tree="bundled")
    life.unload("chat")
    life.sync()                                                        # aaa loads while chat is unloaded: it holds the kind
    assert {p["name"]: p["state"] for p in life.list()}["aaa"] == "active"
    assert life.load("chat")["state"] == "failed"                      # the later one fails, whatever the names
    assert "the kind 'frontend' is already defined by 'aaa'" in life.get("chat").error


def test_an_unknown_kind_loads_with_a_note(life):
    write("typo", '''
from secondbrain import Plugin, capability

class Typo(Plugin):
    name = "typo"

    @capability("typo", kind="tol")
    def go(self, sdk) -> str:
        return "loaded"
''')
    life.sync()
    entry = {p["name"]: p for p in life.list()}["typo"]
    assert entry["state"] == "active" and entry["notes"] == ["nobody defines the kind 'tol'"]
    assert entry["members"] == {"typo.go": "tol"}
    assert call(life, "plugins.describe", "typo")["notes"] == ["nobody defines the kind 'tol'"]
    assert call(life, "typo.go") == "loaded"


def test_plugins_validate_checks_kinds_too(life):
    bad = write("draft", '''
from secondbrain import Plugin, capability

class Draft(Plugin):
    name = "draft"

    @capability("draft", kind="tool", dangerous=True)
    def go(self, sdk) -> str:
        return ""
''', tree="bundled")
    report = call(life, "plugins.validate", str(bad))
    assert report["ok"] is False and "'dangerous' on draft.go is not a keyword of the kind 'tool'; it takes safe" in report["errors"][0]
    good = write("draft2", WEATHER.replace("weather", "draft2"), tree="bundled")
    report = call(life, "plugins.validate", str(good))
    assert report["ok"] is True
    forecast = next(m for m in report["methods"] if m["name"] == "draft2.forecast")
    assert (forecast["kind"], forecast["meta"], forecast["stream"]) == ("tool", {"safe": True}, False)


# --- closed kinds ------------------------------------------------------------------------------

def test_a_closed_kind_answers_to_its_definer_alone(life):
    assert call(life, "chat.show", "hi") == ["shown: hi"]            # the definer calls, through the kind
    with pytest.raises(Failed) as err:
        call(life, "other.show", "hi")                               # another plugin, directly
    assert err.value.code == "closed"
    assert str(err.value) == "'front.show' is a member of the closed kind 'frontend'; only 'chat', which defines it, calls it"
    with pytest.raises(Failed) as err:
        call(life, "other.through", "hi")                            # ... or through the kind
    assert err.value.code == "closed"
    with pytest.raises(Failed) as err:
        call(life, "other.fronts")
    assert err.value.code == "closed" and str(err.value) == "the kind 'frontend' is closed; only 'chat', which defines it, calls it"
    with pytest.raises(Failed) as err:                               # nor the person directly: only the definer
        call(life, "front.show", "hi")
    assert err.value.code == "closed"


def test_the_floors_kinds_answer_to_the_floor_alone(life):
    write("screen", '''
from secondbrain import Plugin, capability

class Screen(Plugin):
    name = "screen"

    @capability("screen", kind="dialog")
    def show(self, sdk, dialog: dict):
        return "yes"
''')
    life.sync()
    with pytest.raises(Failed) as err:
        call(life, "screen.show", {"kind": "approval"}, chain=Chain("user", ("other",)))
    assert err.value.code == "closed" and str(err.value) == "'screen.show' is a member of the floor's kind 'dialog'; only the floor calls it"
    with pytest.raises(Failed) as err:
        call(life, "kinds.list", "dialog")
    assert err.value.code == "closed"


def test_closed_stays_closed_while_the_definer_is_away(life):
    life.unload("chat")
    with pytest.raises(Failed) as err:
        call(life, "other.show", "hi")
    assert err.value.code == "closed" and "only 'chat', which defines it" in str(err.value)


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
    assert defined["dialog"]["definer"] == "floor" and defined["dialog"]["closed"] is True and defined["dialog"]["params"] == ["dialog"]
    assert defined["tool"] == {"name": "tool", "definer": "agent", "meta": {"safe": False}, "closed": False,
                               "description": "A function the model may call. Any parameters; describe each under Args:."}
    assert defined["frontend"] == {"name": "frontend", "definer": "chat", "description": "Shows the chat.",
                                   "params": ["text"], "closed": True, "meta": {}}
    assert defined["dialog"]["meta"] == {}                            # every definition has meta and closed


def test_list_describes_every_member(life):
    tools = {t["name"]: t for t in call(life, "agent.tools")}
    assert list(tools) == ["weather.alerts", "weather.forecast"]
    forecast = tools["weather.forecast"]
    assert forecast["capability"] == "weather" and forecast["method"] == "forecast" and forecast["plugin"] == "weather"
    assert forecast["tree"] == "workspace" and forecast["label"] == "look up the weather" and forecast["stream"] is False
    assert forecast["meta"] == {"safe": True} and tools["weather.alerts"]["meta"] == {"safe": False}
    assert tools["weather.alerts"]["stream"] is True
    assert forecast["doc"].startswith("The weather forecast for a city.")
    assert forecast["params"] == [
        {"name": "city", "type": "str", "default": None, "required": True, "doc": "the city's name, e.g. \"Paris\""},
        {"name": "days", "type": "int", "default": 3, "required": False, "doc": "how many days ahead, 1 to 7"},
        {"name": "units", "type": "str | None", "default": None, "required": False, "doc": "\"metric\" or \"imperial\""},
        {"name": "mode", "type": "Literal['brief', 'full']", "default": "brief", "required": False, "doc": ""},
        {"name": "tags", "type": "list[str]", "default": [], "required": False, "doc": ""}]
    assert forecast["schema"] == {
        "type": "object", "required": ["city"],
        "properties": {"city": {"type": "string", "description": "the city's name, e.g. \"Paris\""},
                       "days": {"type": "integer", "description": "how many days ahead, 1 to 7", "default": 3},
                       "units": {"type": ["string", "null"], "description": "\"metric\" or \"imperial\"", "default": None},
                       "mode": {"enum": ["brief", "full"], "default": "brief"},
                       "tags": {"type": "array", "items": {"type": "string"}, "default": []}}}
    with pytest.raises(Failed) as err:
        call(life, "kinds.list", "tol")
    assert err.value.code == "not_found" and str(err.value) == "no kind 'tol'; kinds.defined() names them"


@pytest.mark.parametrize("annotation,schema", [
    ("", {}), ("str", {"type": "string"}), ("float", {"type": "number"}), ("bool", {"type": "boolean"}),
    ("list", {"type": "array"}), ("dict", {"type": "object"}), ("list[int]", {"type": "array", "items": {"type": "integer"}}),
    ("dict[str, float]", {"type": "object", "additionalProperties": {"type": "number"}}),
    ("Optional[int]", {"type": ["integer", "null"]}), ("None | int", {"type": ["integer", "null"]}),
    ("Optional[Optional[int]]", {"type": ["integer", "null"]}), ("Optional[Literal['a'] | None]", {"enum": ["a", None]}),
    ("Literal[1, 2]", {"enum": [1, 2]}), ("Literal['a'] | None", {"enum": ["a", None]}),
    ("int | str", {}), ("Path", {}), ("list[Path]", {"type": "array", "items": {}}), ("what ever", {}),
])
def test_the_schema_rules(annotation, schema):
    m = Method("c", "m", (Parameter("x", annotation),))
    assert kinds.schema(m) == {"type": "object", "properties": {"x": schema}, "required": ["x"]}


def test_a_default_of_none_admits_null():
    m = Method("c", "m", (Parameter("x", "str", None, True), Parameter("y", "str | None", None, True), Parameter("z", "", None, True)))
    assert kinds.schema(m)["properties"] == {"x": {"type": ["string", "null"], "default": None},
                                             "y": {"type": ["string", "null"], "default": None}, "z": {"default": None}}


def test_args_lines_are_read_from_the_docstring():
    doc = "Sum.\n\nArgs:\n    a (int): the first\n        number\n    b: the second\n    **rest: the rest\n\nReturns:\n    c: not an arg\n"
    assert kinds.args_doc(doc) == {"a": "the first number", "b": "the second", "**rest": "the rest"}
    assert kinds.args_doc("No args here.\n    x: no") == {}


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


@pytest.mark.parametrize("kind,name,args,code,words", [
    ("tol", "weather.forecast", {}, "not_found", "no kind 'tol'; kinds.defined() names them"),
    ("tool", "weather.internal", {}, "not_found", "'weather.internal' is not a member of the kind 'tool'; kinds.list('tool') names them"),
    ("tool", "approvals.set_mode", {"name": "yolo"}, "not_found", "is not a member of the kind 'tool'"),
    ("tool", "weather.forecast", ["Paris"], "invalid_argument", "args are the member's arguments by name"),
    ("tool", "weather.forecast", {"city": "Paris", "town": 1}, "invalid_argument", ""),
])
def test_call_refuses_what_is_not_a_member(life, kind, name, args, code, words):
    with pytest.raises(Failed) as err:
        call(life, "kinds.call", kind, name, args, chain=Chain("user", ("agent",)))
    assert err.value.code == code and words in str(err.value)
