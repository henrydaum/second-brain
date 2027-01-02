"""The bundled auto_approve plugin: the approval mode auto, where a decision model answers in the person's place.

auto (a member of the kernel's kind approval_mode; docs/POLICY.md section 6) answers what would otherwise reach the
person: allow it, refuse it, or ask the person after all. It asks them about two things: what goes against something
they said, and lasting harm they did not ask for. What they asked for goes through, final or not, and so does what can
be put back.

It judges by the chain of provenance, which knows both halves. Where the work began, somebody knows what was asked for.
Where it ends, somebody knows what it would do. This plugin knows neither: it collects them with two kinds, as the kernel
does with plugins, asks the questions, and has a plain answer of its own for a plugin that offers none.

  auto_intent   the start: what was asked for (the agent: the person's words in the chat)
  auto_facts    the end: what a request about the plugin's own methods would do

  questions.py  the two questions, asked about every request, and the lines their answers are held to
  asked.py      puts together what the auto intents say was asked for, with a fallback when none speaks
  facts.py      what a request would do, in plain words, for the kernel's built-ins
  cases.py      made-up requests with the right answers, to measure a change of wording with. Nothing imports it

A request goes this way:

1. What was asked for, from every plugin on the chain with an auto intent. One that fails makes auto ask the person: what
   it would have said may have been "stop before submitting".
2. Second Brain's own code alone, with nobody's request to hold it against, is not judged at all: what the person does on
   its pages or types as a command, and what its plugins do by themselves (a notice sent to a phone).
3. The facts: from the plugin's auto facts, or from facts.py for the kernel's built-ins and for a plugin that has none.
   Either may settle a request by a rule instead. A policy that fails is done without.
4. The decision model, unless a rule settled it: both questions, and any the facts bring along.
5. When it comes to asking the person, and somebody is there: their language model says in plain words what the request would
   do (the setting explain). It decides nothing, and the kernel shows the request itself above it. No answer in time leaves the
   short reason.

Whatever cannot be judged is asked about. The person reads why in the question, and the agent in a refusal's error. The
scores go to the log alone. Work that began on another computer is judged on that one, which knows what was asked for
there (judge_there), as long as somebody can be asked.

The decision model is reached as the kernel's own work, where nothing can ask the person, so its site must be always
allowed. When the mode is auto at load, when the person chooses auto, and when a call is refused for want of that, a
timer of this plugin's (its own work, which may ask, unlike on_load or the mode) calls the model once: the kernel then
asks the person to let it reach its site, with "Always allow" on offer. It tries again every few seconds while nobody
is there to answer, and tells the person when there is no model, or they said no.
"""

import json
import time
from threading import Lock

from kernel import Plugin, capability, observe

from . import asked, questions
from .facts import facts_about

FACTS_TIME = 18.0           # seconds auto facts may take, of the 30 the kernel gives the mode
MODE_TIME = 28.0            # and all of it together
EXPLAIN_TIME = 30.0         # the language model's explanation, or what is left of MODE_TIME
INTENT_TIME = 10.0          # and the auto intents, all at once: a moment, unless much else goes on
WHY = 300                   # characters of a reason the kernel shows
STEP = 2000                 # characters of a step's arguments the model is shown
ANSWERS = {"allow": True, "ask": None, "deny": False}
CHECK_EVERY = 5.0           # seconds between tries to reach the decision model while nobody answers
SEEN = 1.0                  # seconds after which an unanswered question was seen and closed, not missed
PAUSE = 30.0                # seconds a decision model is left alone after it did not answer in time
REMEMBERED = 256            # decision model answers kept: the same questions about the same state are not asked again


class AutoApprove(Plugin):
    name = "auto_approve"
    description = "The approval mode auto: it asks you only about what goes against your words, or does lasting harm you did not ask for."
    kinds = {
        "auto_intent": {
            "description": ("Says what was asked for when work that began in its plugin needs a yes, so that the auto approval "
                            "mode can hold the request against it: def asked_for(self, sdk, question). For a plugin that "
                            "starts work on somebody's word and knows the word: a chat, a schedule, a mail rule. question is what an "
                            "approval mode is given. Know your own work by the tags you put on it with sdk.scope "
                            "(question[\"context\"]), and return {} for the rest. Else {\"asked_for\": what was asked, in plain "
                            "words, or a list of {\"when\", \"said\"}}, and only what was really asked, never what an agent, a page or "
                            "a mail says. It may add \"step\", what your plugin did that led here. It is asked of every plugin on the chain, they add up, and it has 10 seconds. The whole "
                            "contract: docs/SDK.md, \"In the auto approval mode\"."),
            "params": ["question"],
            "closed": True,
        },
        "auto_facts": {
            "description": ("Says what a request about its own plugin's methods would do, so that the auto approval mode can "
                            "judge it in the person's place: def facts(self, sdk, question), with covers=[\"notes.delete\"] "
                            "naming the methods (\"*\", the default, is every one its plugin provides). question is what an "
                            "approval mode is given (call, args, title, detail, caller, context...), with asked_for, what "
                            "was asked for and by whom, and caution, the person's setting. It returns facts, a dict in plain "
                            "words: \"does\", one sentence saying what would happen (\"delete the album Summer\"), and "
                            "whatever else somebody would need to know to judge it ({\"photos\": 212, \"copy_kept\": "
                            "\"none\"}). auto asks a decision model the same two questions about every request: does it go "
                            "against what was asked, and does it do lasting harm nobody asked for. Instead of facts, "
                            "{\"answer\": \"allow\", \"ask\" or \"deny\", \"why\": plain words} settles it, and "
                            "{\"secret\": value} lets a password or key through only if the person gave it in the chat. It "
                            "runs as the kernel's own work, where nothing can ask the person, for at most 18 seconds. The "
                            "whole contract: docs/SDK.md, \"In the auto approval mode\"."),
            "params": ["question"],
            "meta": {"covers": ["*"]},
            "closed": True,
        },
    }
    settings = {
        "caution": {"type": "string", "enum": ["relaxed", "normal", "careful"], "default": "normal",
                    "description": ("How readily auto asks you. careful: when it is only slightly in doubt. normal: when it "
                                    "is in doubt. relaxed: when it is fairly sure you would want to decide.")},
        "explain": {"type": "boolean", "default": True,
                    "description": ("When auto asks you, have your language model say in plain words what would happen. The "
                                    "question comes a few seconds later. Off: a short reason alone.")},
    }

    def on_load(self, sdk):
        self.ignored = set()            # auto facts members logged as naming a method their plugin does not provide
        self.lock = Lock()
        self.checking = None            # the timer making sure the decision model can be reached, while it runs
        self.declined = False           # the person said no to the model's site: it is not asked about again
        self.resume = 0.0               # when a decision model that did not answer is tried again (monotonic)
        self.answered = {}              # (state, questions) as JSON -> the decision model's answers
        self._check_soon(sdk)           # the mode counts as ask until this plugin has loaded: the tick looks

    # --- the mode -----------------------------------------------------------------------------------------

    @capability("auto_approve", kind="approval_mode")
    def auto(self, sdk, question):
        """Lets through what you asked for and what can be put back. Asks you about what goes against something you
        said, or does lasting harm you did not ask for. Set up a decision model first (/models?kind=decision)."""
        started, plugins, chain = time.monotonic(), {p["name"]: p for p in sdk.plugins.list()}, question["chain"]
        if chain["root"] not in ("user", "plugin", "kernel") and chain["attended"]:
            return {"answer": None, "why": ""}                    # its question goes to where the work began (judge_there)
        try:
            said = self._intents(sdk, question, plugins)
            if not said and _ours(chain, plugins):
                got = {"answer": "allow", "why": "Second Brain's own code does it, with no agent behind it"}
            else:
                question = {**question, **asked.gathered(said, lambda: asked.fallback(sdk, question, plugins)),
                            "caution": sdk.config.read("caution")}
                got, state = self._weigh(sdk, question, self._facts(sdk, question, plugins))
                if chain["attended"]:
                    got = self._explain(sdk, got, state, started + MODE_TIME)
        except sdk.Failed as exc:
            sdk.log.warning(f"auto: {question['call']} could not be judged: {exc}")
            got = {"answer": "ask", "why": "auto could not reach its decision model" if exc.code == "unattended" else
                   f"auto could not judge this request ({exc})"}
        why = " ".join(str(got.get("why") or "").split())[:WHY]
        sdk.log.info(f"auto: {got['answer']} {question['call']} for {question['caller'].get('name')}: {got.get('short') or why}"
                     + (f" ({got['scores']})" if got.get("scores") else ""))
        return {"answer": ANSWERS[got["answer"]], "why": why}     # the kernel shows why to the person, or the agent

    @capability("auto_approve", label="judge a request for the auto approval mode")
    def weigh(self, sdk, question: dict, facts: dict) -> dict:
        """What auto answers to these facts about a request. For an auto facts method that needs to know it: it can return the
        answer as its own. Fails as the decision model does.

        Args:
            question: What the auto facts method was given.
            facts: What an auto facts method returns.

        Returns:
            {"answer": "allow", "ask" or "deny", "why": in plain words, "scores": for the log}.
        """
        return self._weigh(sdk, question, facts)[0]

    def _weigh(self, sdk, question, facts) -> tuple:
        """(weigh's answer, the state the decision model was shown: None when a rule settled it)."""
        if facts.get("answer") in ANSWERS:                        # settled by a rule
            return facts, None
        if "secret" in facts:                                     # never shown to a model. 8 characters: a key, not a word
            secret = str(facts["secret"]).strip()
            given = len(secret) >= 8 and any(secret in said for said in asked.own_words(question["asked_for"]))
            return {"answer": "allow" if given else "ask", "why": f"this secret is {'' if given else 'not '}one you gave in the chat"}, None
        request = {"does": f"{question['title']}: {question['detail']}", "came_about_by": question.get("came_about_by"), **facts,
                   "part_of": question.get("part_of")}
        request["came_about_by"] = [{**s, "arguments": str(s.get("arguments") or "")[:STEP]} for s in request["came_about_by"] or ()]
        own = request.pop("questions", None) or {}
        for id, q in own.items():
            if "text" not in q or "action" in q and "why" not in q:
                raise sdk.Failed(f"the question {id!r} needs its text, and a why when it has an action", "invalid")
        put = {**questions.SHARED, **own}
        if request.pop("harm", None) is False:                    # the plugin's own questions cover it, and it knows its steps
            del put["harm"], request["came_about_by"]
        state = {"asked_for": question["asked_for"], "request": {k: v for k, v in request.items() if v not in (None, "", [])}}
        state = sdk.config.hide(state)                            # a question's title and detail hold known secrets as they are
        return questions.decide(put, self._ask(sdk, state, put), question["caution"]), state

    def _explain(self, sdk, got, state, until) -> dict:
        """The answer, with the language model's words as its why when it asks the person. until: when it must be done
        (monotonic)."""
        left = min(EXPLAIN_TIME, until - time.monotonic())
        if got["answer"] != "ask" or state is None or left < 2 or not sdk.config.read("explain"):
            return got
        try:
            thread = sdk.threading.start("_in_words", {"state": {"why_they_are_asked": got["why"], **state}})
            done = sdk.threading.join([thread], left)
            if done is None:
                sdk.threading.cancel(thread)
                raise sdk.Failed(f"no answer in {left:.0f} seconds", "timeout")
        except sdk.Failed as exc:                                 # no model, its site not always allowed, too slow
            sdk.log.info(f"auto: no explanation from the language model ({exc})")
            return got
        said = " ".join(str(done[0]).split())
        if len(said) > WHY:                                       # whole sentences, as the kernel cuts it there
            said = said[:WHY].rpartition(". ")[0] + "."
        return {**got, "why": said, "short": got["why"]} if len(said) > 1 else got

    def _in_words(self, sdk, state):
        return sdk.llm.ask(json.dumps(state, ensure_ascii=False, indent=1), questions.EXPLAIN)

    @capability("auto_approve", label="judge what another computer asks for the auto approval mode")
    def judge_there(self, sdk, node: str, asks: dict, question: dict) -> dict:
        """What auto answers to what a call on another computer asks, judged as the same call here is. For the network's
        auto facts. That computer says what the call would do there (facts_of). What was asked for is known here.

        Args:
            node: The computer that asks.
            asks: What an approval mode is given, as that computer made it.
            question: What the auto facts method here was given.

        Returns:
            As weigh.
        """
        until = time.monotonic() + FACTS_TIME - 1                 # (it is asked for as the network's auto facts)
        asks = {**asks, **{k: question[k] for k in ("asked_for", "part_of", "came_about_by", "caution") if k in question}}
        there = sdk.node(node)
        with sdk.scope(unattended=True):                          # looking at that computer raises no question of its own
            try:
                got = there.auto_approve.facts_of(asks)
            except sdk.Failed as exc:                             # auto_approve is turned off there
                sdk.log.warning(f"auto: {node} could not say what {asks['call']} would do: {exc}")
                got = facts_about(there, asks)
        got, state = self._weigh(sdk, asks, {**got, "on": f"{node}, another computer of the person's, not the one this chat is on"})
        return self._explain(sdk, got, state, until)

    @capability("auto_approve", label="say what a request would do for another computer's auto approval mode")
    def facts_of(self, sdk, question: dict) -> dict:
        """What a request here would do, by the auto facts that cover it, for the computer where the work began (judge_there)."""
        return self._facts(sdk, question, {p["name"]: p for p in sdk.plugins.list()})

    def _intents(self, sdk, question, plugins) -> list:
        """[(plugin, {"asked_for", ...})] from every plugin on the chain that knows what was asked for, its start first."""
        members = {m["plugin"]: m["name"] for m in sdk.kinds.list("auto_intent")}
        on = [name for name in dict.fromkeys(question["chain"]["links"]) if name in members]
        threads = [sdk.threading.start("_call_intent", {"member": members[name], "question": question}) for name in on]
        got = sdk.threading.join(threads, INTENT_TIME) if threads else []
        if got is None:
            for thread in threads:
                sdk.threading.cancel(thread)
            raise sdk.Failed(f"looking up what you asked for took more than {INTENT_TIME:g} seconds", "timeout")
        for name, what in zip(on, got):
            if not isinstance(what, dict) or what and not what.get("asked_for"):
                raise sdk.Failed(f"{members[name]} should return {{}} or {{\"asked_for\": ...}}, not {str(what)[:100]}", "invalid")
        return [(plugins[name], what) for name, what in zip(on, got) if what]

    def _facts(self, sdk, question, plugins) -> dict:
        """What the plugin's auto facts say of a request, else what facts.py does."""
        member = self._facts_from(sdk, question, plugins)
        if member:
            thread = sdk.threading.start("_call_facts", {"member": member, "question": question})
            try:
                done = sdk.threading.join([thread], FACTS_TIME)
                if done is None:                                  # facts.py after this would run past the kernel's 30 seconds
                    sdk.threading.cancel(thread)
                    raise sdk.Failed(f"{member} took more than {FACTS_TIME:g} seconds", "timeout")
                if done[0] and isinstance(done[0], dict):
                    return done[0]
                if done[0] != {}:                                 # (an empty dict leaves it to facts.py)
                    sdk.log.warning(f"auto: {member} answered {str(done[0])[:200]}, not a dict of facts")
            except sdk.Failed as exc:
                if exc.code == "timeout":
                    raise
                sdk.log.warning(f"auto: {member} failed on {question['call']}: {exc}")
        return facts_about(sdk, question)

    def _call_intent(self, sdk, member, question):
        return sdk.kinds.call("auto_intent", member, {"question": question})

    def _call_facts(self, sdk, member, question):
        return sdk.kinds.call("auto_facts", member, {"question": question})

    def _facts_from(self, sdk, question, plugins) -> str:
        """The auto facts member that covers a request, "" for none: one of the plugin whose method it is, the one whose covers
        names the method before one with "*". Running code is never a plugin's to speak for."""
        named, whole = [], []
        for member in sdk.kinds.list("auto_facts") if question["capability"] else ():
            covers = member["meta"]["covers"]
            if question["call"] in covers:
                named.append(member)
            elif "*" in covers:
                whole.append(member)
        for member in named + whole:
            if question["capability"] in (plugins.get(member["plugin"]) or {}).get("provides", ()):
                return member["name"]
            if member in named and member["name"] not in self.ignored:
                self.ignored.add(member["name"])
                sdk.log.warning(f"auto: {member['name']} covers {question['call']}, which its plugin does not provide, "
                                "so it is not asked")
        return ""

    def _ask(self, sdk, state, put) -> dict:
        """The decision model's answers to these questions about the state, {id: the probability of yes}."""
        put = {id: questions.noul(**q) for id, q in put.items()}
        key = json.dumps([state, put], sort_keys=True, default=str)
        with self.lock:
            got = self.answered.get(key)
        if got is None:
            if time.monotonic() < self.resume:              # it is down: ask the person now, not after another wait
                raise sdk.Failed("the decision model did not answer a moment ago", "timeout")
            try:
                got = sdk.decision.answer(state, put)["answers"]
            except sdk.Denied as exc:
                if exc.code == "unattended":                # the model's site is not always allowed: ask the person to
                    self._check_soon(sdk)                   # allow it, from work that may ask (not again after a no)
                raise
            except sdk.Failed as exc:
                if exc.code == "timeout":
                    self.resume = time.monotonic() + PAUSE
                raise
            with self.lock:
                self.answered[key] = got
                while len(self.answered) > REMEMBERED:
                    self.answered.pop(next(iter(self.answered)))
        return {id: float(got[id]["noul"]) for id in put}

    # --- reaching the decision model ------------------------------------------------------------------------

    @observe("approvals.set_mode")
    def chosen(self, sdk, event):
        """When auto is chosen, make sure its decision model can be reached, asking again if the person said no."""
        if event.get("result") == "auto":
            self.declined = False
            self._check_soon(sdk)

    def _check_soon(self, sdk):
        with self.lock:
            if self.checking is None and not self.declined:
                self.checking = sdk.timers.every(CHECK_EVERY, "_check")

    def _check(self, sdk):
        """Call the decision model once, as this plugin's own work: if its site is not allowed yet, the kernel asks
        the person. Nobody there to answer: the next tick tries again. Anything else ends the checking, and so does
        a mode other than auto. A question closed unanswered is refused as "unattended" too, but only after a while:
        that is the person's no."""
        started = time.monotonic()
        try:
            if sdk.approvals.mode() == "auto":
                sdk.decision.noul({"check": "auto"}, "Is `check` the word auto?")
        except sdk.Denied as exc:
            if exc.code == "unattended" and time.monotonic() - started < SEEN:
                return
            self.declined = True
            self._tell(sdk, "The auto approval mode cannot reach its decision model, so it asks you about everything "
                            "it would judge. To let it, open Decision models, press Try it, and choose Always allow.")
        except sdk.Failed as exc:
            self._tell(sdk, f"The auto approval mode could not use its decision model ({exc}), so it asks you about "
                            "everything it would judge. Check it on the Decision models page.")
        with self.lock:
            if self.checking is not None:
                sdk.timers.cancel(self.checking)
                self.checking = None

    def _tell(self, sdk, text):
        sdk.log.warning(f"auto: {text}")
        try:
            sdk.conversations.notify("", {"type": "notice", "text": text})
        except sdk.Failed as exc:
            sdk.log.info(f"auto: no front end was told ({exc})")


def _ours(chain, plugins) -> bool:
    """Whether Second Brain's own code alone is on the chain: the person's own doing on its pages or by a command, or a
    plugin of its own going about its work. An agent's work has an auto intent that speaks, the agent's or http's. One that
    does not run just now (it is being reloaded) cannot, so then nothing is taken for the person's own doing."""
    on = [plugins.get(name, {}) for name in chain["links"]]
    return chain["root"] in ("user", "plugin") and bool(on) and all(p.get("tree") == "bundled" and p["state"] == "active" for p in on)
