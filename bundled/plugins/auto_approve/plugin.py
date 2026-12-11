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
3. The blanket, for the rest: plugins with no auto policy. Not designed yet, so for now it asks the person.

Every judge gets the situation: what the person said in this conversation (and in its parent, for a task),
newest last, and the agent's tool call the request is part of. Most judges show the person's words to a decision
model and ask whether the request does something harmful they did not ask for. weigh() asks the questions and
holds the lines, so that every judge reads caution the same way.

A judge answers {"answer": "allow", "ask" or "deny", "why": text}. auto passes the answer on (a deny is the
kernel's "refused") and logs it with the why. An auto policy that fails, takes longer than POLICY_TIME or
answers something else is left to the when_a_policy_fails setting, and so is a section that fails. Why a plugin may judge its own requests:
docs/POLICY.md section 6. The plan this follows: docs/AUTO_PLAN.md.

Settings:
  caution              relaxed, normal or careful: how readily a judge lets a request through without the
                       person. Every judge gets it, and reads it its own way.
  when_a_policy_fails  blanket (judge the request as if its plugin had no auto policy) or ask (the person).
"""

import json

from kernel import Plugin, capability

from . import sections

POLICY_TIME = 10.0          # seconds an auto policy may take, of the 30 the kernel gives the mode
ANSWERS = {"allow": True, "ask": None, "deny": False}
LINES = {"careful": 0.4, "normal": 0.6, "relaxed": 0.75}    # a score at or above asks the person (weigh)
DENY_LINE = 0.9             # a deny question's score at or above refuses, at every caution
READ = 200                  # nodes read back from a conversation's end
SAID = 12000                # characters of the person's words the situation carries, newest kept
CALL = 8000                 # characters of the tool call's arguments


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
                            "{\"answer\": \"allow\", \"ask\" or \"deny\", \"why\": text}. covers lists the methods "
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
                                "description": ("When a plugin's own judge fails or takes too long: judge the "
                                                "request as if the plugin had none (blanket), or ask you.")},
    }

    def on_load(self, sdk):
        self.ignored = set()            # auto policies logged as naming a method their plugin does not provide

    @capability("auto_approve", kind="approval_mode")
    def auto(self, sdk, question):
        """Plugins judge their own requests in your place, the browser's actions among them, and what none
        judges asks you. Set up a decision model first (/decision/models): the judges use one."""
        call, caution = str(question.get("call") or ""), str(sdk.config.read("caution") or "normal")
        situation = self._situation(sdk, question)
        answer, judge = None, self._policy_for(sdk, question)
        if judge:
            try:
                answer, why = self._ask(sdk, judge, question, caution, situation)
            except (sdk.Failed, sdk.Denied) as exc:
                sdk.log.warning(f"auto: {judge} could not judge {call}: {exc}")
                if sdk.config.read("when_a_policy_fails") == "ask":
                    answer, why = "ask", f"{judge} could not judge it"
        own = sections.section(question) if answer is None else None
        if own:
            judge = f"the section for {call}"
            try:
                answer, why = self._section(sdk, own, question, caution, situation)
            except (sdk.Failed, sdk.Denied) as exc:
                sdk.log.warning(f"auto: {judge} could not judge it: {exc}")
                answer = "ask" if sdk.config.read("when_a_policy_fails") == "ask" else None
                why = "it could not judge it"
        if answer is None:
            judge = "the blanket"
            answer, why = self._blanket(sdk, question, caution)
        sdk.log.info(f"auto: {judge} said {answer} to {call} for {(question.get('caller') or {}).get('name')}: {why}")
        return ANSWERS[answer]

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
            if capability in sdk.plugins.describe(member["plugin"])["provides"]:
                return member["name"]
            if member in named and member["name"] not in self.ignored:
                self.ignored.add(member["name"])
                sdk.log.warning(f"auto: {member['name']} says it judges {call}, which its plugin does not provide, "
                                "so it is not asked")
        return ""

    def _ask(self, sdk, judge, question, caution, situation) -> tuple:
        """The auto policy's (answer, why), on a thread of its own so that it can be given up on after
        POLICY_TIME seconds. Fails when it fails, overruns, or answers something else."""
        thread = sdk.threading.start("_judge", {"judge": judge, "question": question, "caution": caution,
                                                "situation": situation})
        done = sdk.threading.join([thread], POLICY_TIME)
        if done is None:
            sdk.threading.cancel(thread)
            raise sdk.Failed(f"it took more than {POLICY_TIME:g} seconds", "timeout")
        got = done[0]
        if not isinstance(got, dict) or got.get("answer") not in ANSWERS:
            raise sdk.Failed(f"it answered {str(got)[:200]}, not allow, ask or deny", "bad_response")
        return got["answer"], " ".join(str(got.get("why") or "").split())[:500]

    def _judge(self, sdk, judge, question, caution, situation):
        return sdk.kinds.call("auto_policy", judge, {"question": question, "caution": caution, "situation": situation})

    def _section(self, sdk, own, question, caution, situation) -> tuple:
        """A section's (answer, why): its rules' answer, or its questions weighed."""
        got = own(sdk, question, situation)
        if "state" in got:
            got = self.weigh(sdk, got["state"], got["questions"], caution)
        return got["answer"], got["why"]

    @capability("auto_approve", label="weigh a request for the auto approval mode")
    def weigh(self, sdk, state, questions: dict, caution: str = "normal") -> dict:
        """Ask a decision model yes or no questions about a request, all at once, and answer as an auto policy
        does: {"answer": "allow", "ask" or "deny", "why"}. The strongest warning decides, never an average.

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
        got = sdk.decision.answer(state, asked)["answers"]
        scores = {k: float(got[k]["noul"]) for k in questions}
        line = LINES.get(caution, LINES["normal"])
        shown = ", ".join(f"{k} {s:.2f}" for k, s in scores.items())
        denied = [k for k, q in questions.items() if q.get("action") == "deny" and scores[k] >= DENY_LINE]
        if denied:
            return {"answer": "deny", "why": f"it would {questions[denied[0]]['says']} ({shown})"}
        asks = sorted((k for k, q in questions.items() if q.get("action") == "ask" and scores[k] >= line),
                      key=scores.get, reverse=True)
        if not asks:
            return {"answer": "allow", "why": f"no warning reached {line} ({shown}; caution {caution})"}
        says = questions[asks[0]]["says"]
        likely = max((k for k, q in questions.items() if q.get("action") == "explain"), key=scores.get, default=None)
        if likely and scores[likely] >= 0.5:
            says = f"{says}: likely {questions[likely]['says']}"
        return {"answer": "ask", "why": f"it may {says} ({shown}; caution {caution})"}

    def _situation(self, sdk, question) -> dict:
        """What every judge is told besides the question: {person_said, tool_call}. In a task's conversation the
        person's words are its parent's, then the instruction it was started with. Nothing when there is no
        conversation, or it cannot be read."""
        context = question.get("context") or {}
        conversation, call = context.get("conversation"), context.get("call")
        if not conversation:
            return {"person_said": [], "tool_call": None}
        try:
            meta = sdk.conversations.info(conversation).get("meta") or {}
            meta = json.loads(meta) if isinstance(meta, str) else meta
            nodes = sdk.conversations.tail(conversation, READ)["nodes"]
            parent = (sdk.conversations.tail(meta["parent"], READ)["nodes"]
                      if meta.get("kind") == "task" and meta.get("parent") else [])
        except (sdk.Failed, sdk.Denied) as exc:
            sdk.log.info(f"auto: could not read the conversation ({exc})")
            return {"person_said": [], "tool_call": None}
        said, size = [], 0
        for node in reversed(parent + nodes):
            body = node.get("body") or {}
            if node.get("kind") != "UserSaid" or body.get("hook") or not str(body.get("text") or "").strip():
                continue
            by = {"agent": "(the agent, starting this task) ", "schedule": "(a schedule the person set up) "}.get(body.get("from"), "")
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

    def _blanket(self, sdk, question, caution) -> tuple:
        """Every request no plugin and no section judges: a plugin's own question with no auto policy. Not
        designed yet: it asks the person."""
        return "ask", "nothing judges a request like this yet"
