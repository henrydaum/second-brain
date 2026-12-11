"""A plugin's own rule for one of its methods (@policy): read from the code by
the manifest, run in the plugin's box before the method, read-only; its three
answers (free / ask / never); the person's "Always allow" kept as a standing
grant; a policy that fails, takes too long or talks nonsense leaves the
question to the person; what the manifest and the box refuse.

Tenets pinned: 4 (a plugin's @policy answers free / ask / never and can only tighten; "always" is
kept per method and grant for every caller; modes still apply), 1 (the manifest reads policies
from the source) and 5 (the box refuses code that differs from its manifest)."""
import dataclasses
import textwrap
import time

import pytest

from kernel import paths, store
from kernel.boxes import open_plugin
from kernel.dispatch import Dispatcher
from kernel.lifecycle import Lifecycle
from kernel.security import Chain
from kernel import Denied, Failed, manifest
from kernel.manifest import ManifestError

# The example plugin from docs/POLICY.md, reading the person's standing
# answers as they are now kept ({"allow": [...], "deny": [...]}, docs/SDK.md).
NOTES = '''
from kernel import Plugin, capability, policy

class Notes(Plugin):
    name = "notes"

    @capability("notes")
    def delete(self, sdk, path: str) -> bool:
        """Delete a note."""
        return True

    @policy("notes.delete")
    def delete_policy(self, sdk, request):
        """Drafts go freely; other notes ask, and can be always-allowed folder by
        folder; notes ending in .keep are never deleted."""
        path = request["args"]["path"]
        if path.endswith(".keep"):
            return sdk.never("notes ending in .keep are never deleted")
        folder = path.rsplit("/", 1)[0] if "/" in path else "."
        if folder == "drafts" or folder in request["standing"]["allow"]:
            return None                                         # free
        return sdk.ask("Delete a note", f"{path} is not a draft", grant=[folder])
'''

# A plugin whose policy misbehaves on purpose, one way per folder.
TRICKY = '''
from kernel import Plugin, capability, handle, policy

class Tricky(Plugin):
    name = "tricky"

    @capability("tricky")
    def do(self, sdk, path: str) -> str:
        return "done " + path

    @capability("tricky")
    def open(self, sdk):
        return handle({"text": "a draft"})

    @capability("tricky")
    def read(self, sdk, doc, path: str) -> str:
        return doc["text"] + " in " + path

    @policy("tricky.read")
    def read_policy(self, sdk, request):
        doc = request["args"]["doc"]
        return None if doc == "(an object)" else sdk.never(f"the policy saw {doc!r}")

    @policy("tricky.do")
    def do_policy(self, sdk, request):
        path = request["args"]["path"]
        if path.startswith("boom/"):
            raise RuntimeError("the policy broke")
        if path.startswith("slow/"):
            import time
            time.sleep(3)
            return None
        if path.startswith("garbage/"):
            return "sure, why not"
        if path.startswith("write/"):
            try:
                sdk.fs.write("policy-was-here.txt", "hi")
            except sdk.Denied as e:
                return sdk.never(f"{e.code}: {e}")
            return None
        if path.startswith("call/"):
            sdk.agent.ping()                                    # refused: the error goes up as it is
            return None
        if path.startswith("read/"):
            seen = sdk.fs.exists("policy-was-here.txt")
            mode = sdk.config.read("kernel.approval_mode")
            return None if (seen is False and mode) else sdk.never(f"read saw {seen!r} and {mode!r}")
        return None
'''

AGENT = '''
from kernel import Plugin, capability

class Agent(Plugin):
    name = "agent"
    requires = ["notes"]

    @capability("agent")
    def delete(self, sdk, path: str) -> bool:
        return sdk.notes.delete(path)

    @capability("agent")
    def tricky(self, sdk, path: str) -> str:
        return sdk.tricky.do(path)

    @capability("agent")
    def read(self, sdk, path: str) -> str:
        return sdk.tricky.read(sdk.tricky.open(), path)

    @capability("agent")
    def ping(self, sdk) -> str:
        return "pong"

    @capability("agent")
    def to(self, sdk, mode: str) -> str:
        return sdk.approvals.set_mode(mode)

    @capability("agent")
    def describe(self, sdk, name: str) -> list:
        return sdk.info.describe(name)

    @capability("agent")
    def plugin(self, sdk, name: str) -> dict:
        return sdk.plugins.describe(name)
'''


class Person:
    def __init__(self):
        self.answers, self.asked = [], []

    def __call__(self, dialog):
        self.asked.append(dialog.question)
        return self.answers.pop(0) if self.answers else "no"


def write(name, source):
    (paths.WORKSPACE.path / "plugins" / f"{name}.py").write_text(textwrap.dedent(source))


@pytest.fixture
def life(logfile):
    paths.ensure_layout()
    for name, source in (("notes", NOTES), ("tricky", TRICKY), ("agent", AGENT)):
        write(name, source)
    person = Person()
    life = Lifecycle(Dispatcher(answerer=person))
    life.person = person
    life.start()
    yield life
    life.stop()
    life.dispatcher.close()


def call(life, method, *args, chain=None):
    return life.dispatcher.dispatch(chain or Chain("user"), method, list(args), {})


# --- the three answers ---------------------------------------------------------------------------

def test_the_three_answers(life):
    assert call(life, "agent.delete", "drafts/idea.md") is True     # free: nobody asked
    assert call(life, "agent.read", "work") == "a draft in work"    # a handle: the policy sees "(an object)"
    assert life.person.asked == []
    life.person.answers = ["once"]
    assert call(life, "agent.delete", "work/plan.md") is True       # ask: the policy's question and grant
    q = life.person.asked[-1]
    assert q.call == "notes.delete" and q.who == "workspace:agent" and q.grant == ("notes.delete", ("work",))
    with pytest.raises(Denied) as err:                               # "no" refuses this one call
        call(life, "agent.delete", "work/other.md")
    assert err.value.code == "refused" and len(life.person.asked) == 2
    life.person.answers = ["once"]
    call(life, "agent.to", "yolo")
    with pytest.raises(Denied) as err:                               # never: unasked, whatever the mode says
        call(life, "agent.delete", "drafts/plan.keep")
    assert err.value.code == "never" and len(life.person.asked) == 3
    assert call(life, "notes.delete", "work/plan.keep") is True      # the person's own call is not judged


def test_always_keeps_a_standing_grant_in_the_policys_own_words(life):
    life.person.answers = ["always"]
    assert call(life, "agent.delete", "work/plan.md") is True
    assert store.read("settings")["kernel.standing"] == {"notes.delete": {"allow": ["work"], "deny": []}}
    assert call(life, "agent.delete", "work/other.md") is True       # the policy sees it in request["standing"]
    assert len(life.person.asked) == 1
    life.person.answers = ["once"]
    assert call(life, "agent.delete", "home/plan.md") is True        # another folder: asked again
    assert life.person.asked[-1].grant == ("notes.delete", ("home",))


# --- the person's "always" holds for the method, whoever calls it ------------------------------

CALCULATOR = '''
from kernel import Plugin, capability, policy

class Calculator(Plugin):
    name = "calculator"

    @capability("calculator")
    def add(self, sdk, a: int, b: int) -> int:
        return a + b

    @capability("calculator")
    def sub(self, sdk, a: int, b: int) -> int:
        return a - b

    @policy("calculator.add")
    def add_policy(self, sdk, request):
        return sdk.ask("Add numbers", f"standing: {request['standing']}")    # no grant: about the whole method

    @policy("calculator.sub")
    def sub_policy(self, sdk, request):
        return sdk.ask("Subtract numbers")
'''

USER_OF = '''
from kernel import Plugin, capability

class User(Plugin):
    name = "NAME"

    @capability("NAME")
    def add(self, sdk, a: int, b: int) -> int:
        return sdk.calculator.add(a, b)

    @capability("NAME")
    def sub(self, sdk, a: int, b: int) -> int:
        return sdk.calculator.sub(a, b)

    @capability("NAME")
    def delete(self, sdk, path: str) -> bool:
        return sdk.notes.delete(path)
'''


@pytest.fixture
def users(life):
    write("calculator", CALCULATOR)
    for name in ("abacus", "slide"):
        write(name, USER_OF.replace("NAME", name))
    life.sync()
    return life


def test_always_allow_for_a_method_frees_every_plugin_that_calls_it(users):
    life = users
    life.person.answers = ["always"]
    assert call(life, "abacus.add", 1, 2) == 3
    (q,) = life.person.asked
    assert q.call == "calculator.add" and q.who == "workspace:abacus"
    assert q.grant == ("calculator.add", ("*",))
    assert store.read("settings")["kernel.standing"] == {"calculator.add": {"allow": ["*"], "deny": []}}
    assert call(life, "slide.add", 2, 3) == 5                                 # another plugin: not asked
    assert call(life, "abacus.add", 4, 5, chain=Chain("plugin")) == 9         # nor on a plugin's own thread
    assert len(life.person.asked) == 1
    life.person.answers = ["once"]
    assert call(life, "slide.sub", 5, 3) == 2                                 # another method: its own answers
    assert life.person.asked[-1].call == "calculator.sub"


def test_always_deny_of_a_grant_refuses_that_grant_for_every_plugin(users):
    life = users
    life.person.answers = ["never"]
    with pytest.raises(Denied) as err:
        call(life, "abacus.delete", "work/plan.md")
    assert err.value.code == "refused"
    assert store.read("settings")["kernel.standing"] == {"notes.delete": {"allow": [], "deny": ["work"]}}
    for who in ("abacus", "slide", "agent"):
        with pytest.raises(Denied) as err:
            call(life, f"{who}.delete", "work/other.md")
        assert err.value.code == "refused", who
    assert len(life.person.asked) == 1
    assert call(life, "slide.delete", "drafts/x.md") is True                   # what the policy frees stays free
    life.person.answers = ["once"]
    assert call(life, "slide.delete", "home/x.md") is True                    # another grant: asked as before
    assert life.person.asked[-1].grant == ("notes.delete", ("home",))


# --- a policy that cannot be trusted to answer: the person decides -------------------------------

def assert_could_not_judge(life, why):
    q = life.person.asked[-1]
    assert q.call == "tricky.do"
    assert why in q.detail
    assert [a for a, _ in q.options] == ["once", "always", "no", "never"]


@pytest.mark.parametrize("path,why", [("boom/x", "the policy broke"), ("garbage/x", "sure, why not")])
def test_a_failing_or_nonsensical_policy_leaves_it_to_the_person(life, path, why):
    life.person.answers = ["once"]
    assert call(life, "agent.tricky", path) == "done " + path
    assert_could_not_judge(life, why)


def test_a_slow_policy_stops_its_plugin_and_nobody_is_asked(life, monkeypatch):
    # A call that overruns stops a process box, and the policy runs in the
    # provider's own box: the plugin is gone, so there is nothing to allow and
    # the person is not asked. The asker is not punished.
    monkeypatch.setattr("kernel.dispatch.POLICY_TIMEOUT", 0.5)
    life.person.answers = ["once"]
    with pytest.raises(Failed) as err:
        call(life, "agent.tricky", "slow/x")
    assert err.value.code == "unavailable" and life.person.asked == []
    for _ in range(100):                                              # the lifecycle hears of the death a moment later
        states = {p["name"]: p["state"] for p in life.list()}
        if life.get("tricky").crashes == 1 and states["tricky"] == "active":
            break                                                     # and starts it again (lifecycle.RESTARTS)
        time.sleep(0.1)
    assert states["agent"] == "active" and states["tricky"] == "active" and life.get("tricky").crashes == 1


# --- a policy may only read --------------------------------------------------------------------

def test_a_policy_may_only_read(life):
    assert call(life, "agent.tricky", "read/x") == "done read/x"
    assert life.person.asked == []
    with pytest.raises(Denied) as err:                               # not even in the workspace
        call(life, "agent.tricky", "write/x")
    assert err.value.code == "never" and "read_only" in str(err.value)
    assert not (paths.WORKSPACE.path / "policy-was-here.txt").exists()
    life.person.answers = ["once"]
    assert call(life, "agent.tricky", "call/x") == "done call/x"     # calling another plugin: the person decides
    assert_could_not_judge(life, "may only read")


# --- under the approval modes -------------------------------------------------------------------

def test_yolo_allows_an_ask_and_lockdown_refuses_it(life):
    life.person.answers = ["once"]
    call(life, "agent.to", "yolo")
    assert call(life, "agent.delete", "work/plan.md") is True and len(life.person.asked) == 1
    with pytest.raises(Denied) as err:
        call(life, "agent.delete", "work/plan.keep")
    assert err.value.code == "never"
    call(life, "agent.to", "lockdown")                               # tightening is free
    with pytest.raises(Denied) as err:
        call(life, "agent.delete", "work/plan.md")
    assert err.value.code == "lockdown" and len(life.person.asked) == 1
    assert call(life, "agent.delete", "drafts/plan.md") is True      # free is free


# --- shown --------------------------------------------------------------------------------------

# --- the manifest -------------------------------------------------------------------------------

def test_the_manifest_reads_policies(tmp_path):
    p = tmp_path / "notes.py"
    p.write_text(textwrap.dedent(NOTES))
    m = manifest.read(p)
    assert [(x.method, x.name) for x in m.policies] == [("notes.delete", "delete_policy")]
    assert m.policies[0].doc.startswith("Drafts go freely")
    assert [x.full_name for x in m.methods] == ["notes.delete"]      # the policy is not a method
    assert m.grants == ()


@pytest.mark.parametrize("mark,signature,error", [
    ('@policy', "(self, sdk, request)", "takes only the method it judges"),
    ('@policy("other.m")', "(self, sdk, request)", "names no @capability method"),
    ('@policy("c.m")', "(self, sdk)", "a policy must be written"),
    ('@policy("c.m")\n    @capability("c")', "(self, sdk, request)", "no other decorator"),
])
def test_policies_are_checked(tmp_path, mark, signature, error):
    p = tmp_path / "bad.py"
    p.write_text(f"from kernel import Plugin, capability, policy\nclass B(Plugin):\n    name = 'b'\n"
                 f"    @capability('c')\n    def m(self, sdk): pass\n"
                 f"    {mark}\n    def p{signature}:\n        return None\n")
    with pytest.raises(ManifestError, match=error):
        manifest.read(p)


def test_policy_may_not_be_renamed_or_redefined(tmp_path):
    p = tmp_path / "bad.py"
    p.write_text("from kernel import Plugin, policy as rule\nclass B(Plugin):\n    name = 'b'\n")
    with pytest.raises(ManifestError, match="do not rename"):
        manifest.read(p)
    p.write_text("from kernel import Plugin\nclass B(Plugin):\n    name = 'b'\ndef policy(x): return x\n")
    with pytest.raises(ManifestError, match="may not be redefined"):
        manifest.read(p)


# --- the box ------------------------------------------------------------------------------------

@pytest.mark.parametrize("where", ["process", "inline"])
def test_code_whose_policies_differ_from_its_manifest_is_refused(logfile, where):
    base = paths.tree("bundled").path / "plugins"
    base.mkdir(parents=True, exist_ok=True)
    (base / "notes.py").write_text(textwrap.dedent(NOTES))
    m = manifest.read(base / "notes.py")
    d = Dispatcher()
    try:
        with pytest.raises(Failed, match="its manifest says") as err:
            open_plugin(dataclasses.replace(m, policies=()), d, where=where)
        assert err.value.code == "mismatch" and "notes" not in d.boxes
        box = open_plugin(m, d, where=where)
        with pytest.raises(Failed) as err:
            box.call("policy:notes.other", [{"args": {}, "caller": {}, "standing": {"allow": [], "deny": []}}])
        assert err.value.code == "unavailable"
    finally:
        d.close()
