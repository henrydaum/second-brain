"""The context on the chain: sdk.caller (who called), sdk.context (the tags on
the work) and sdk.scope(...) (put tags on what this thread calls). The floor
carries the tags and reads none; see docs/CALL_CONTEXT.md."""
import textwrap

import pytest

from floor import paths
from floor.boxes import open_plugin
from floor.dispatch import Dispatcher
from floor.policy import Chain
from secondbrain import Failed, manifest
from secondbrain.manifest import ManifestError

WHERE = ["process", "inline"]

# top → mid → leaf: top sets tags, mid only passes the call on, leaf reports.
TOP = '''
from secondbrain import Plugin, capability

class Top(Plugin):
    name = "top"
    kinds = {"tool": {"description": "Something a model may call."}}

    @capability("top")
    def go(self, sdk, tags: dict) -> dict:
        with sdk.scope(**tags):
            return sdk.mid.relay()

    @capability("top")
    def plain(self, sdk) -> dict:
        return sdk.mid.relay()

    @capability("top")
    def scopes(self, sdk) -> list:
        seen = [sdk.context]
        with sdk.scope(conversation="c12", turn=1):
            seen.append(sdk.context)
            with sdk.scope(turn=2, step="a"):
                seen.append(sdk.context)
                seen.append(sdk.leaf.see()["context"])
            seen.append(sdk.leaf.see()["context"])
        seen.append(sdk.context)
        seen.append(sdk.leaf.see()["context"])
        return seen

    @capability("top")
    def attempt(self, sdk, tags: dict) -> str:
        try:
            with sdk.scope(**tags):
                return "ok"
        except sdk.Failed as e:
            return f"{e.code}: {e.error}"

    @capability("top")
    def failing(self, sdk) -> dict:
        try:
            with sdk.scope(a=1):
                raise ValueError("oops")
        except ValueError:
            return sdk.context

    @capability("top")
    def by_kind(self, sdk) -> dict:
        with sdk.scope(turn=7):
            return sdk.kinds.call("tool", "leaf.see")

    @capability("top")
    def script(self, sdk) -> dict:
        with sdk.scope(job="j1"):
            return sdk.scripts.run("ctx.py")

    @capability("top")
    def read(self, sdk) -> list:
        with sdk.scope(turn=3):
            return list(sdk.leaf.items())

    @capability("top")
    def guarded(self, sdk) -> str:
        with sdk.scope(turn=9):
            return sdk.leaf.guarded()
'''

MID = '''
from secondbrain import Plugin, capability

class Mid(Plugin):
    name = "mid"

    @capability("mid")
    def relay(self, sdk) -> dict:
        return {"caller": sdk.caller, "context": sdk.context, "beneath": sdk.leaf.see()}
'''

LEAF = '''
from secondbrain import Plugin, capability, policy

class Leaf(Plugin):
    name = "leaf"

    @capability("leaf", kind="tool")
    def see(self, sdk) -> dict:
        """Say who called and with what context."""
        return {"caller": sdk.caller, "context": sdk.context}

    @capability("leaf")
    def items(self, sdk):
        yield {"caller": sdk.caller, "context": sdk.context}      # before any SDK call of its own
        yield sdk.end.see()
        with sdk.scope(part=2):
            yield sdk.end.see()
        yield sdk.end.see()

    @capability("leaf")
    def guarded(self, sdk) -> str:
        return "done"

    @policy("leaf.guarded")
    def guarded_policy(self, sdk, request):
        return sdk.ask("Do the guarded thing", f"turn {request['context'].get('turn')}, mine {sdk.context}")
'''

END = '''
from secondbrain import Plugin, capability

class End(Plugin):
    name = "end"

    @capability("end")
    def see(self, sdk) -> dict:
        return {"caller": sdk.caller, "context": sdk.context}
'''

# Starts a thread of its own: outside the bundled tree that would mean a process box; here it runs in both.
WORKER = '''
import threading
from secondbrain import Plugin, capability

class Worker(Plugin):
    name = "worker"

    @capability("worker")
    def thread(self, sdk) -> dict:
        out = {}
        def other():
            out.update(caller=sdk.caller, context=sdk.context, beneath=sdk.leaf.see())
        with sdk.scope(a=1):
            t = threading.Thread(target=other)
            t.start()
            t.join()
            out["mine"] = sdk.context
        return out
'''

SCRIPT = '''
def main(sdk):
    return {"caller": sdk.caller, "context": sdk.context, "beneath": sdk.leaf.see()}
'''


def plugin(name, source, tree="bundled"):
    base = paths.tree(tree).path / "plugins"
    base.mkdir(parents=True, exist_ok=True)
    (base / f"{name}.py").write_text(textwrap.dedent(source))
    return manifest.read(base / f"{name}.py")


class Person:
    def __init__(self):
        self.asked = []

    def __call__(self, dialog):
        self.asked.append(dialog.question)
        return "once"


@pytest.fixture
def d(logfile):
    person = Person()
    d = Dispatcher(person)
    d.person = person
    yield d
    for box in list(d.boxes.values()):
        box.stop()


def boxes(d, where, leaf=None):
    """end, leaf, mid and top running, all in the same kind of box (or 'leaf' in another)."""
    for name, source in (("end", END), ("leaf", LEAF), ("mid", MID), ("top", TOP)):
        open_plugin(plugin(name, source), d, where=leaf if leaf and name == "leaf" else where)
    return d.boxes["top"]


# --- the chain ------------------------------------------------------------------------

def test_a_chain_keeps_its_tags_and_they_cannot_be_changed():
    chain = Chain("user").tagged({"conversation": "c1", "turn": 1})
    assert dict(chain.push("a").push("b").tags) == {"conversation": "c1", "turn": 1}
    assert dict(chain.tagged({"turn": 2, "step": "x"}).tags) == {"conversation": "c1", "turn": 2, "step": "x"}
    assert dict(chain.tags) == {"conversation": "c1", "turn": 1} and dict(Chain().tags) == {}
    assert chain.tagged({}) is chain and chain.tagged(None) is chain
    with pytest.raises(TypeError):
        chain.tags["turn"] = 5
    for bad in ({"not-a-name": 1}, {"a": [1]}, {"a": float("nan")}, {f"k{i}": i for i in range(17)}, {"a": "x" * 1100}, ["a"]):
        with pytest.raises(Failed) as e:
            chain.tagged(bad)
        assert e.value.code == "invalid_argument"


# --- sdk.caller ------------------------------------------------------------------------

@pytest.mark.parametrize("where", WHERE)
def test_caller_is_the_plugin_that_called_or_who_started_the_work(d, where):
    top = boxes(d, where)
    seen = top.call("top.plain", chain=Chain("user"))
    assert (seen["caller"], seen["beneath"]["caller"]) == ("top", "mid")
    leaf = d.boxes["leaf"]
    assert [leaf.call("leaf.see", chain=c)["caller"] for c in (Chain("user"), Chain("plugin"), Chain("floor"))] == [
        "user", "plugin", "floor"]


# --- sdk.context and sdk.scope ---------------------------------------------------------

@pytest.mark.parametrize("where", WHERE)
def test_tags_reach_everything_beneath_and_nothing_after(d, where):
    top = boxes(d, where)
    tags = {"conversation": "c12", "turn": 12, "cost": 0.5, "live": True, "note": None}
    seen = top.call("top.go", [tags])
    assert seen["context"] == tags and seen["beneath"]["context"] == tags       # mid never mentions them
    assert top.call("top.plain") == {"caller": "top", "context": {}, "beneath": {"caller": "mid", "context": {}}}


@pytest.mark.parametrize("top,leaf", [("process", "inline"), ("inline", "process")])
def test_tags_cross_between_the_two_kinds_of_box(d, top, leaf):
    seen = boxes(d, top, leaf=leaf).call("top.go", [{"turn": 4}])
    assert seen["beneath"] == {"caller": "mid", "context": {"turn": 4}}


@pytest.mark.parametrize("where", WHERE)
def test_tags_the_work_started_with_stay_under_a_scope(d, where):
    top = boxes(d, where)
    started = Chain("user").tagged({"conversation": "c1", "by": "telegram"})
    seen = top.call("top.go", [{"conversation": "mine", "turn": 2}], chain=started)
    assert seen["beneath"]["context"] == {"conversation": "mine", "by": "telegram", "turn": 2}    # shadowed, not removed
    assert top.call("top.plain", chain=started)["beneath"]["context"] == {"conversation": "c1", "by": "telegram"}


@pytest.mark.parametrize("where", WHERE)
def test_scopes_add_shadow_stack_and_end(d, where):
    outer, inner = {"conversation": "c12", "turn": 1}, {"conversation": "c12", "turn": 2, "step": "a"}
    assert boxes(d, where).call("top.scopes") == [{}, outer, inner, inner, outer, {}, {}]
    assert d.boxes["top"].call("top.failing") == {}               # an exception ends the scope too


@pytest.mark.parametrize("where", WHERE)
def test_context_is_a_copy(d, where):
    source = TOP + '''
    @capability("top")
    def scribble(self, sdk) -> dict:
        with sdk.scope(a=1):
            sdk.context["b"] = 2
            return sdk.leaf.see()["context"]
'''
    for name, text in (("leaf", LEAF), ("top", source)):
        open_plugin(plugin(name, text), d, where=where)
    assert d.boxes["top"].call("top.scribble") == {"a": 1}


@pytest.mark.parametrize("where", WHERE)
def test_what_a_scope_refuses(d, where):
    top = boxes(d, where)
    attempt = lambda tags, **kw: top.call("top.attempt", [tags], **kw)
    assert attempt({"conversation": "c1", "n": 1, "x": 1.5, "ok": False, "none": None}) == "ok"
    assert "must be an identifier" in attempt({"not-a-name": 1})
    assert "'rows' must be text, a number, True, False or None, not a list" in attempt({"rows": [1, 2]})
    assert "at most 16 tags" in attempt({f"k{i}": i for i in range(17)})
    assert "1024 bytes" in attempt({"big": "x" * 1100})
    assert all(attempt(bad).startswith("invalid_argument: ") for bad in ({"a": {}}, {"a-b": 1}, {"big": "x" * 1100}))
    # the limits count the whole chain's tags, not one scope's
    full = Chain("user").tagged({f"k{i}": i for i in range(10)})
    assert attempt({f"m{i}": i for i in range(6)}, chain=full) == "ok"
    assert "at most 16 tags" in attempt({f"m{i}": i for i in range(7)}, chain=full)


@pytest.mark.parametrize("where", WHERE)
def test_a_scope_is_one_threads_own(d, where):
    """Another thread of the same plugin starts with no caller and no tags, and its calls carry none."""
    boxes(d, "inline")
    worker = open_plugin(plugin("worker", WORKER), d, where=where)
    seen = worker.call("worker.thread", chain=Chain("user").tagged({"conversation": "c1"}))
    assert seen == {"caller": "plugin", "context": {}, "beneath": {"caller": "worker", "context": {}},
                    "mine": {"conversation": "c1", "a": 1}}


# --- the other ways a call travels -----------------------------------------------------

@pytest.mark.parametrize("where", WHERE)
def test_tags_ride_kinds_call(d, where):
    assert boxes(d, where).call("top.by_kind") == {"caller": "top", "context": {"turn": 7}}


@pytest.mark.parametrize("where", WHERE)
def test_tags_ride_a_script(d, where):
    folder = paths.WORKSPACE.path / "scripts"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "ctx.py").write_text(SCRIPT)
    seen = boxes(d, where).call("top.script", chain=Chain("user").tagged({"conversation": "c1"}))
    both = {"conversation": "c1", "job": "j1"}
    assert seen == {"caller": "top", "context": both, "beneath": {"caller": "script:ctx", "context": both}}


@pytest.mark.parametrize("where", WHERE)
def test_a_streams_generator_runs_under_its_readers_context(d, where):
    first, second, scoped, after = boxes(d, where).call("top.read")
    assert first == {"caller": "top", "context": {"turn": 3}}
    assert second == after == {"caller": "leaf", "context": {"turn": 3}}
    assert scoped == {"caller": "leaf", "context": {"turn": 3, "part": 2}}


# --- where plugins judge ---------------------------------------------------------------

@pytest.mark.parametrize("where", WHERE)
def test_a_policy_and_a_question_are_told_the_context(d, where):
    top = boxes(d, where)
    assert top.call("top.guarded", chain=Chain("user").tagged({"conversation": "c1"})) == "done"
    (q,) = d.person.asked
    assert q.detail == "turn 9, mine {}"                           # the policy's request; its own call has no tags
    assert q.data()["context"] == {"conversation": "c1", "turn": 9}


def test_a_builtins_policy_is_told_the_context(d):
    chain = Chain("user", ("top",)).tagged({"turn": 1})
    assert d._request(chain, "fs.write", {})["context"] == {"turn": 1}


# --- the names are the SDK's ------------------------------------------------------------

@pytest.mark.parametrize("word", ["caller", "context", "scope"])
def test_a_capability_cannot_take_an_sdk_word(word):
    source = f'''
from secondbrain import Plugin, capability

class P(Plugin):
    name = "p"

    @capability("{word}")
    def go(self, sdk) -> str:
        return "x"
'''
    with pytest.raises(ManifestError, match="reserved name"):
        plugin("p", source)
