"""The bundled auto_approve plugin: the approval mode auto, where judges answer in the person's place.

auto (a member of the kernel's kind approval_mode; docs/POLICY.md section 6) answers what would otherwise
reach the person: allow it, refuse it, or ask the person after all. It judges nothing itself. For each request
it picks one judge, in this order:

1. The auto policy of the plugin the request is about. This plugin defines the kind auto_policy: a method of a
   plugin's that judges the requests its own policies raise about its own methods. Its covers name the methods
   it judges ("browse.act"), or "*" for every method its plugin provides; one that names the method wins over
   one with "*". One whose plugin does not provide the method is not asked, and is logged once.
2. A section of auto's own, for one of the kernel's built-ins (fs.write, proc.run, net.http...). None yet.
3. The blanket, for the rest: plugins with no auto policy, and running code the kernel could not check. Not
   designed yet, so for now it asks the person.

A judge answers {"answer": "allow", "ask" or "deny", "why": text}. auto passes the answer on (a deny is the
kernel's "refused") and logs it with the why. An auto policy that fails, takes longer than POLICY_TIME or
answers something else is left to the when_a_policy_fails setting. Why a plugin may judge its own requests:
docs/POLICY.md section 6. The plan this follows: docs/AUTO_PLAN.md.

Settings:
  caution              relaxed, normal or careful: how readily a judge lets a request through without the
                       person. Every judge gets it, and reads it its own way.
  when_a_policy_fails  blanket (judge the request as if its plugin had no auto policy) or ask (the person).
"""

from kernel import Plugin, capability

POLICY_TIME = 10.0          # seconds an auto policy may take, of the 30 the kernel gives the mode
ANSWERS = {"allow": True, "ask": None, "deny": False}
SECTIONS = {}               # a built-in ("fs.write") -> auto's own judge of it, written as an auto policy is: none yet


class AutoApprove(Plugin):
    name = "auto_approve"
    description = "The approval mode auto: each plugin judges its own requests in your place, and the rest ask you."
    kinds = {
        "auto_policy": {
            "description": ("Judges, in the auto approval mode, requests about its own plugin's methods that would "
                            "otherwise reach the person: the ones its plugin's @policy asks about. Written "
                            "def judge(self, sdk, question, caution): question is what an approval mode is given "
                            "(call, args, title, detail, caller, chain, context...; docs/SDK.md), caution the "
                            "person's setting, relaxed, normal or careful, read as the policy sees fit. Answers "
                            "{\"answer\": \"allow\", \"ask\" or \"deny\", \"why\": text}. covers lists the methods "
                            "it judges by full name (\"notes.save\"); \"*\", the default, is every method its "
                            "plugin provides. It runs as the kernel's own work, where nothing can ask the person, "
                            "for at most 10 seconds."),
            "params": ["question", "caution"],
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
        answer, judge = None, self._policy_for(sdk, question)
        if judge:
            try:
                answer, why = self._ask(sdk, judge, question, caution)
            except (sdk.Failed, sdk.Denied) as exc:
                sdk.log.warning(f"auto: {judge} could not judge {call}: {exc}")
                if sdk.config.read("when_a_policy_fails") == "ask":
                    answer, why = "ask", f"{judge} could not judge it"
        if answer is None and call in SECTIONS:
            judge = f"the section for {call}"
            answer, why = SECTIONS[call](sdk, question, caution)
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

    def _ask(self, sdk, judge, question, caution) -> tuple:
        """The auto policy's (answer, why), on a thread of its own so that it can be given up on after
        POLICY_TIME seconds. Fails when it fails, overruns, or answers something else."""
        thread = sdk.threading.start("_judge", {"judge": judge, "question": question, "caution": caution})
        done = sdk.threading.join([thread], POLICY_TIME)
        if done is None:
            sdk.threading.cancel(thread)
            raise sdk.Failed(f"it took more than {POLICY_TIME:g} seconds", "timeout")
        got = done[0]
        if not isinstance(got, dict) or got.get("answer") not in ANSWERS:
            raise sdk.Failed(f"it answered {str(got)[:200]}, not allow, ask or deny", "bad_response")
        return got["answer"], " ".join(str(got.get("why") or "").split())[:500]

    def _judge(self, sdk, judge, question, caution):
        return sdk.kinds.call("auto_policy", judge, {"question": question, "caution": caution})

    def _blanket(self, sdk, question, caution) -> tuple:
        """Every request no plugin and no section judges. Not designed yet: it asks the person."""
        return "ask", "nothing judges a request like this yet"
