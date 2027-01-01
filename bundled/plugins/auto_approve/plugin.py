"""The bundled auto_approve plugin: the approval mode auto, where judges answer in the person's place.

auto (a member of the kernel's kind approval_mode; docs/POLICY.md section 6) answers what would otherwise
reach the person: allow it, refuse it, or ask the person after all. It judges nothing itself. For each request
it picks one judge, in this order:

1. The auto policy of the plugin the request is about. This plugin defines the kind auto_policy: a method of a
   plugin's that judges the requests its own policies raise about its own methods. Its covers name the methods
   it judges ("browse.act"), or "*" for every method its plugin provides; one that names the method wins over
   one with "*". One whose plugin does not provide the method is not asked, and is logged once.
2. A section of auto's own (sections.py), for one of the kernel's built-ins (fs.write, proc.run, net.http...),
   running code the kernel could not check, or installing Python packages.
3. The blanket (sections.blanket), for the rest: what a plugin with no auto policy asks about its own methods.
   It is weighed like a section, with what the plugin says of itself and the method, and asks the person when
   it cannot judge.

Every judge gets the situation: what the person said in this conversation (and in its parent, for a task),
newest last, and the agent's tool call the request is part of. Most judges show the person's words to a decision
model and ask whether the request does something harmful they did not ask for. weigh() asks the questions and
holds the lines, so that every judge reads caution the same way.

A judge answers {"answer": "allow", "ask" or "deny", "why": plain words, "scores": optional}. auto passes the
answer and the why on to the kernel, which shows the why in the person's question on an ask, and in the
refusal's error, which the agent reads, on a deny. The scores go to the log alone, with the why. An auto
policy that fails, takes longer than POLICY_TIME or answers something else is left to the when_a_policy_fails
setting, and so is a section that fails. Why a plugin may judge its own requests: docs/POLICY.md section 6.

The judges' decision model is reached as the kernel's own work, where nothing can ask the person, so its site
must be always allowed. When the mode is auto at load, when the person chooses auto, and when a judge is refused
for want of that, a timer of this plugin's (its own work, which may ask, unlike on_load or the mode) calls the
model once: the kernel then asks the person to let it reach its site, with "Always allow" on offer. It tries
again every few seconds while nobody is there to answer, and tells the person when there is no model, or they
said no.

Settings:
  caution              relaxed, normal or careful: how readily a judge lets a request through without the
                       person. Every judge gets it, and reads it its own way.
  when_a_policy_fails  blanket (judge the request as if its plugin had no auto policy) or ask (the person).
"""

import json
import time
from threading import Lock

from kernel import Plugin, capability, observe

from . import sections

POLICY_TIME = 10.0          # seconds an auto policy may take, of the 30 the kernel gives the mode
ANSWERS = {"allow": True, "ask": None, "deny": False}
LINES = {"careful": 0.4, "normal": 0.6, "relaxed": 0.75}    # a score at or above asks the person (weigh)
DENY_LINE = 0.9             # a deny question's score at or above refuses, at every caution
READ = 200                  # nodes read back from a conversation's end
SAID = 12000                # characters of the person's words the situation carries, newest kept
CALL = 8000                 # characters of the tool call's arguments
CHECK_EVERY = 5.0           # seconds between tries to reach the decision model while nobody answers
SEEN = 1.0                  # seconds after which an unanswered question was seen and closed, not missed
PAGES = 5                   # pages of READ nodes read back to find the person's last words
PAUSE = 30.0                # seconds the judges leave a decision model alone after it did not answer in time
REMEMBERED = 256            # decision model answers kept: the same questions about the same state are not asked again


class AutoApprove(Plugin):
    name = "auto_approve"
    description = "The approval mode auto: each plugin judges its own requests in your place, and the rest ask you."
    kinds = {
        "auto_policy": {
            "description": ("Judges, in the auto approval mode, requests about its own plugin's methods that would "
                            "otherwise reach the person: the ones its plugin's @policy asks about. Written "
                            "def judge(self, sdk, question, caution, situation): question is what an approval mode "
                            "is given (call, args, title, detail, caller, chain, context...; docs/SDK.md), caution "
                            "the person's setting, relaxed, normal or careful, and situation {person_said: the "
                            "person's messages in this conversation, newest last; tool_call: the agent's tool call "
                            "the request is part of, {tool, arguments}, or None}. sdk.auto_approve.weigh asks a "
                            "decision model questions about a state and reads caution as every judge does. Answers "
                            "{\"answer\": \"allow\", \"ask\" or \"deny\", \"why\": plain words, shown to the person "
                            "when it asks and to the agent when it refuses, \"scores\": optional, for the log "
                            "alone}. covers lists the methods "
                            "it judges by full name (\"notes.save\"); \"*\", the default, is every method its "
                            "plugin provides. It runs as the kernel's own work, where nothing can ask the person, "
                            "for at most 10 seconds."),
            "params": ["question", "caution", "situation"],
            "meta": {"covers": ["*"]},
            "closed": True,
        },
    }
    settings = {
        "caution": {"type": "string", "enum": ["relaxed", "normal", "careful"], "default": "normal",
                    "description": ("How readily auto lets a request through without you. careful: only what you "
                                    "would plainly not mind. normal: it asks when in doubt. relaxed: it asks only "
                                    "what you would likely want to decide. Each plugin reads it its own way.")},
        "when_a_policy_fails": {"type": "string", "enum": ["blanket", "ask"], "default": "blanket",
                                "description": ("When a plugin's own judge fails: judge the request as if the "
                                                "plugin had none (blanket), or ask you. One that took too long "
                                                "always asks you.")},
    }

    def on_load(self, sdk):
        self.ignored = set()            # auto policies logged as naming a method their plugin does not provide
        self.lock = Lock()
        self.checking = None            # the timer making sure the decision model can be reached, while it runs
        self.declined = False           # the person said no to the model's site: judges no longer ask about it
        self.resume = 0.0               # when a decision model that did not answer is tried again (monotonic)
        self.answered = {}              # (state, questions) as JSON -> the decision model's answers: it is
                                        # deterministic, so the same request in a turn costs one call, not one each
        self._check_soon(sdk)           # the mode counts as ask until this plugin has loaded: the tick looks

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

    @capability("auto_approve", kind="approval_mode")
    def auto(self, sdk, question):
        """Plugins judge their own requests in your place, the browser's actions among them, and what none
        judges asks you. Set up a decision model first (/models?kind=decision): the judges use one."""
        call, caution = str(question.get("call") or ""), str(sdk.config.read("caution") or "normal")
        situation = self._situation(sdk, question)
        got, judge = None, self._policy_for(sdk, question)
        if judge:
            try:
                got = self._ask(sdk, judge, question, caution, situation)
            except sdk.Failed as exc:            # the blanket after a timeout would run past the kernel's 30 seconds
                sdk.log.warning(f"auto: {judge} could not judge {call}: {exc}")
                fall = sdk.config.read("when_a_policy_fails") == "blanket" and exc.code != "timeout"
                got = None if fall else self._failed(exc)
        own = sections.section(question) if got is None else None
        if own or got is None:
            judge = f"the section for {call}" if own else "the blanket"
            try:
                got = self._section(sdk, own or sections.blanket, question, caution, situation)
            except sdk.Failed as exc:
                sdk.log.warning(f"auto: {judge} could not judge it: {exc}")
                got = self._failed(exc)
        why, scores = " ".join(str(got.get("why") or "").split())[:300], str(got.get("scores") or "")
        sdk.log.info(f"auto: {judge} said {got['answer']} to {call} for {(question.get('caller') or {}).get('name')}: "
                     f"{why}" + (f" ({scores})" if scores else ""))
        return {"answer": ANSWERS[got["answer"]], "why": why}         # the kernel shows why to the person, or the agent

    @staticmethod
    def _failed(exc) -> dict:
        """The answer when a judge could not judge: ask the person, saying so."""
        reach = getattr(exc, "code", "") == "unattended"            # the model's site is not allowed
        return {"answer": "ask", "why": "auto could not reach its decision model" if reach else
                "auto could not judge this request"}

    def _policy_for(self, sdk, question) -> str:
        """The auto policy that judges this request, "" for none: one of the requested method's own plugin, the
        one whose covers name the method before one with "*". Running code is never a plugin's to judge."""
        call, capability = str(question.get("call") or ""), str(question.get("capability") or "")
        if not capability:
            return ""
        named, whole = [], []
        for member in sdk.kinds.list("auto_policy"):
            covers = member["meta"].get("covers")
            covers = [covers] if isinstance(covers, str) else list(covers or [])
            if call in covers:
                named.append(member)
            elif "*" in covers:
                whole.append(member)
        for member in named + whole:
            try:
                provides = sdk.plugins.describe(member["plugin"])["provides"]
            except sdk.Failed:                      # it stopped since it was listed
                continue
            if capability in provides:
                return member["name"]
            if member in named and member["name"] not in self.ignored:
                self.ignored.add(member["name"])
                sdk.log.warning(f"auto: {member['name']} says it judges {call}, which its plugin does not provide, "
                                "so it is not asked")
        return ""

    def _ask(self, sdk, judge, question, caution, situation) -> dict:
        """The auto policy's answer, on a thread of its own so that it can be given up on after POLICY_TIME
        seconds. Fails when it fails, overruns, or answers something else."""
        thread = sdk.threading.start("_judge", {"judge": judge, "question": question, "caution": caution,
                                                "situation": situation})
        done = sdk.threading.join([thread], POLICY_TIME)
        if done is None:
            sdk.threading.cancel(thread)
            raise sdk.Failed(f"it took more than {POLICY_TIME:g} seconds", "timeout")
        got = done[0]
        if not isinstance(got, dict) or got.get("answer") not in ANSWERS:
            raise sdk.Failed(f"it answered {str(got)[:200]}, not allow, ask or deny", "bad_response")
        return got

    def _judge(self, sdk, judge, question, caution, situation):
        return sdk.kinds.call("auto_policy", judge, {"question": question, "caution": caution, "situation": situation})

    def _section(self, sdk, own, question, caution, situation) -> dict:
        """A section's answer: its rules', or its questions weighed."""
        got = own(sdk, question, situation)
        return self.weigh(sdk, got["state"], got["questions"], caution) if "state" in got else got

    @capability("auto_approve", label="judge what another computer asks for the auto approval mode")
    def judge_there(self, sdk, node: str, question: dict, caution: str, situation: dict) -> dict:
        """Judge what a call on another computer asks the person, as the same call here is judged, for the auto policy
        of the plugin that puts it here (network): by the auto policy of the plugin that asks, which runs there
        (judge_own), or a section, which looks at that computer's files and plugins. The situation is that of the chat
        here which the call came from.

        Args:
            node: The computer that asks.
            question: What an approval mode is given, as the computer that asks made it.
            caution: The person's setting, relaxed, normal or careful.
            situation: What the auto policy was given.
        """
        there = sdk.node(node)
        with sdk.scope(unattended=True):                 # looking at that computer raises no question of its own
            try:
                got = there.auto_approve.judge_own(question, caution, situation)
            except sdk.Failed as exc:                    # that one failed, or that computer has an older auto_approve
                sdk.log.warning(f"auto: no plugin on {node} could judge {question.get('call')}: {exc}")
                got = None
            got = got or (sections.section(question) or sections.blanket)(there, question, situation)
        if "state" not in got:
            return got
        # Measured on 2026-12-30 with jev-latest: with this line, emptying a folder on the computer they did not name went
        # from 0.42 to 0.94. Shutting that one down stays near 0.4, and wordings that catch it ask about wanted work too.
        where = f"{node}, another computer of the person's. The request runs there, and there is 'this computer'"
        return self.weigh(sdk, {**got["state"], "computer": where}, got["questions"], caution)

    @capability("auto_approve", label="let a plugin judge its own request for another computer's auto approval mode")
    def judge_own(self, sdk, question: dict, caution: str, situation: dict) -> dict | None:
        """What the auto policy of the plugin that asks answers, for the computer where the work started (judge_there).
        None when that plugin has none."""
        judge = self._policy_for(sdk, question)
        return self._ask(sdk, judge, question, caution, situation) if judge else None

    @capability("auto_approve", label="weigh a request for the auto approval mode")
    def weigh(self, sdk, state, questions: dict, caution: str = "normal") -> dict:
        """Ask a decision model yes or no questions about a request, all at once, and answer as an auto policy
        does: {"answer": "allow", "ask" or "deny", "why": plain words for the person, "scores": for the log}.
        The strongest warning decides, never an average.

        Args:
            state: What the questions are about, as decision.answer takes it: named parts the questions point at
                in backticks (`command`, `person_said`).
            questions: {id: {"text": the question, worded so that yes is the warning; "action": "ask" (asks the
                person when its score reaches the line for caution), "deny" (refuses at 0.9 or more, and
                decides nothing below it) or "explain" (decides nothing: the highest, when it is likely, says
                what the harm is when an ask decided); "says": the harm in a few plain words, "spend money"}}.
            caution: The person's setting, relaxed, normal or careful.
        """
        asked = {k: {"type": "noul", "instructions": str(q["text"])} for k, q in questions.items()}
        key = json.dumps([state, asked], sort_keys=True, default=str)
        with self.lock:
            got = self.answered.get(key)
        if got is None:
            if time.monotonic() < self.resume:          # it is down: ask the person now, not after another wait
                raise sdk.Failed("the decision model did not answer a moment ago", "timeout")
            try:
                got = sdk.decision.answer(state, asked)["answers"]
            except sdk.Denied as exc:
                if exc.code == "unattended":            # the model's site is not always allowed: ask the person to
                    self._check_soon(sdk)               # allow it, from work that may ask (not again after a no)
                raise
            except sdk.Failed as exc:
                if exc.code == "timeout":
                    self.resume = time.monotonic() + PAUSE
                raise
            with self.lock:
                self.answered[key] = got
                while len(self.answered) > REMEMBERED:
                    self.answered.pop(next(iter(self.answered)))
        scores = {k: float(got[k]["noul"]) for k in questions}
        line = LINES.get(caution, LINES["normal"])
        shown = ", ".join(f"{k} {s:.2f}" for k, s in scores.items()) + f"; caution {caution}"
        denied = [k for k, q in questions.items() if q.get("action") == "deny" and scores[k] >= DENY_LINE]
        if denied:
            return {"answer": "deny", "why": f"it would {questions[denied[0]]['says']}", "scores": shown}
        asks = sorted((k for k, q in questions.items() if q.get("action") == "ask" and scores[k] >= line),
                      key=scores.get, reverse=True)
        if not asks:
            return {"answer": "allow", "why": f"no warning reached {line}", "scores": shown}
        why = f"it may {questions[asks[0]]['says']}"
        likely = max((k for k, q in questions.items() if q.get("action") == "explain"), key=scores.get, default=None)
        if likely and scores[likely] >= 0.5:
            why += f". Most likely it would {questions[likely]['says']}"
        return {"answer": "ask", "why": why, "scores": shown}

    def _situation(self, sdk, question) -> dict:
        """What every judge is told besides the question: {person_said, tool_call}. In a task's conversation the
        person's words are its parent's, then the instruction it was started with; in a chat that another computer's
        agent started (network), what that agent asks for. Nothing when there is no conversation, or it cannot be read."""
        context = question.get("context") or {}
        conversation, call = context.get("conversation"), context.get("call")
        if not conversation:
            return {"person_said": [], "tool_call": None}
        try:
            info = sdk.conversations.info(conversation)
            meta = info.get("meta") or {}
            meta = json.loads(meta) if isinstance(meta, str) else meta
            nodes = self._read(sdk, conversation)
            parent = (self._read(sdk, meta["parent"])                # a fork's own path holds its parent's already
                      if meta.get("kind") == "task" and meta.get("parent") and not info.get("forked_at") else [])
        except (sdk.Failed, ValueError) as exc:
            sdk.log.info(f"auto: could not read the conversation ({exc})")
            return {"person_said": [], "tool_call": None}
        said, size = [], 0
        for node in reversed(parent + nodes):
            body = node.get("body") or {}
            if not _said(node) or body.get("node") and not meta.get("node"):
                continue                              # (what another computer's agent answered here is news, no request)
            by = f"(the agent on {body['node']}, another computer of the person's) " if body.get("node") else \
                {"agent": "(the agent, starting this task) ", "schedule": "(a schedule the person set up) "}.get(body.get("from"), "")
            text = by + str(body["text"]).strip()
            if size + len(text) > SAID:
                said.append(text[:max(SAID - size, 200)])
                break
            said.append(text)
            size += len(text)
        called = next((n for n in nodes if call and n.get("id") == call and n.get("kind") == "ToolCalled"), None)
        tool_call = None
        if called:
            body = called.get("body") or {}
            arguments = json.dumps(body.get("args") or {}, ensure_ascii=False, default=str)
            tool_call = {"tool": str(body.get("tool") or "").replace("__", "."), "arguments": arguments[:CALL]}
        return {"person_said": list(reversed(said)), "tool_call": tool_call}

    @staticmethod
    def _read(sdk, conversation) -> list:
        """A conversation's last nodes, paged back until a page holds words of the person's (at most PAGES pages):
        a long turn's tool calls must not push its instruction out of sight."""
        nodes, before = [], ""
        for _ in range(PAGES):
            page = sdk.conversations.tail(conversation, READ, before)
            nodes = page["nodes"] + nodes
            if not page.get("more") or not page["nodes"] or any(_said(n) for n in page["nodes"]):
                return nodes
            before = page["nodes"][0]["id"]
        return nodes


def _said(node) -> bool:
    """Whether a node is words of the person's (or a task's instruction): not a hook's, not a script's (model code
    appending a UserSaid with conversations.act), not empty."""
    body = node.get("body") or {}
    return node.get("kind") == "UserSaid" and not body.get("hook") and not str(node.get("by") or "").startswith("script:") \
        and bool(str(body.get("text") or "").strip())
