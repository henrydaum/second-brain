"""The security policy: ratings, grants, the call chain, approvals."""
import pytest

from floor.policy import Approval, Chain, Policy, Rating
from secondbrain import Denied

RATINGS = {"log.info": Rating.ALWAYS_SAFE, "files.delete": Rating.SAFE, "files.read": Rating.SAFE,
           "app.stop": Rating.ALWAYS_UNSAFE}
USER = Chain("user", ("cleaner",))


class Asker:
    def __init__(self, *answers):
        self.answers, self.asked = list(answers), []

    def __call__(self, approval: Approval) -> str:
        self.asked.append(approval)
        return self.answers.pop(0)


def test_always_safe_and_always_unsafe_never_ask():
    ask = Asker()
    p = Policy(RATINGS, ask)
    p.check(USER, "log.info", [], {})
    assert p.rate("other_plugin.method") is Rating.SAFE   # methods plugins provide need approval by default
    with pytest.raises(Denied) as err:
        p.check(USER, "app.stop", [], {})
    assert err.value.code == "never" and ask.asked == []


def test_safe_asks_once_for_the_plugins_whole_grant():
    ask = Asker("always")
    p = Policy(RATINGS, ask)
    p.check(USER, "files.delete", ["a.txt"], {}, grants=("files.delete", "files.read", "log.info"))
    (q,) = ask.asked
    assert q.plugin == "cleaner" and q.method == "files.delete" and q.args == ["a.txt"]
    assert q.methods == ("files.delete", "files.read")       # always_safe methods are not part of the question
    assert "user → cleaner" in q.describe()
    p.check(USER, "files.read", [], {}, grants=("files.delete", "files.read"))   # covered: no second question
    assert len(ask.asked) == 1


def test_once_allows_only_this_call_and_no_refuses():
    ask = Asker("once", "no")
    p = Policy(RATINGS, ask)
    p.check(USER, "files.delete", [], {})
    with pytest.raises(Denied) as err:
        p.check(USER, "files.delete", [], {})
    assert err.value.code == "refused" and len(ask.asked) == 2


def test_grants_belong_to_one_plugin():
    ask = Asker("always", "no")
    p = Policy(RATINGS, ask)
    p.check(Chain("user", ("cleaner",)), "files.delete", [], {})
    with pytest.raises(Denied):                                    # cleaner -> helper: helper has no grant
        p.check(Chain("user", ("cleaner", "helper")), "files.delete", [], {})
    assert ask.asked[1].plugin == "helper" and str(ask.asked[1].chain) == "user → cleaner → helper"


def test_nobody_there_means_refuse_never_wait():
    ask = Asker()
    p = Policy(RATINGS, ask)
    for chain in (Chain("floor", ("cleaner",)), Chain("plugin", ("cleaner",))):
        with pytest.raises(Denied) as err:
            p.check(chain, "files.delete", [], {})
        assert err.value.code == "unattended"
    with pytest.raises(Denied):
        Policy(RATINGS).check(USER, "files.delete", [], {})         # no approver at all
    assert ask.asked == []


def test_grants_can_be_revoked():
    p = Policy(RATINGS, Asker("always"))
    p.check(USER, "files.delete", [], {})
    p.revoke("cleaner")
    with pytest.raises(Denied):
        Policy(RATINGS).check(USER, "files.delete", [], {})
