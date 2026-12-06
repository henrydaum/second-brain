"""The bundled auto_approve plugin: the approval mode auto, in which a System One model judges each request.

auto (a member of the kernel's kind approval_mode; docs/POLICY.md section 6) allows a request, or refuses
it, only when the model is sure; otherwise the person is asked, as in ask. Like every mode, it answers only
what would otherwise ask the person: what is free, the person's standing answers, lockdown and the
questions only the person may answer are settled before a mode is asked.

Each judgment builds a state (state.py: the person's own newest words and the request, never the agent's
messages or tool results), asks the questions in questions.py of the System One profile the profile setting
names (or the default one; the system_one plugin's page, /system_one/models, sets them up), and decides
(verdict.py). Anything that goes wrong (no profile, the server out of reach, a slow answer) asks the person.
The mode runs where nobody can be asked, so the model's server must already be on the person's allowed
sites: the System One page's "Try it" asks them that once.

After 3 refusals in a row in one conversation, auto asks the person the next time it would refuse, and
after 20 there it always asks (Claude Code's auto mode hands over to the person the same way).

Every judgment is kept in the database (the newest 2,000), with the probabilities and the state. What then
happened (the person allowed or refused it, auto did, nobody answered) is read when /judgments runs, from
the agent's answer to the tool call the request came from (ToolAnswered: its error says who refused), so
nothing is spent on every call; a request no tool call of the agent's made has no outcome. /judgments shows
the newest (what auto let through can be checked there), a tally, and the default block rules.

Settings:
  profile  the System One profile to ask; empty for the default one.
  rules    your own rules, in plain words, one to a line ("never send mail to people I haven't written to";
           "the shared Finances folder is mine too"): every judgment reads them.
"""

import json
import secrets
import time
from threading import Lock

from kernel import Plugin, capability

from . import questions, state, verdict

KEEP = 2000                                    # judgments kept, newest first
READ = 500                                     # nodes read back from a conversation's end to find a call's answer
IN_A_ROW = 3                                   # refusals in a row in one conversation before auto asks instead
IN_ALL = 20                                    # refusals in one conversation before auto asks instead
SCHEMA = """
CREATE TABLE IF NOT EXISTS auto_approve_judgments (
    id TEXT PRIMARY KEY, at REAL NOT NULL, call TEXT NOT NULL, text TEXT NOT NULL,
    verdict TEXT NOT NULL, why TEXT NOT NULL, answers TEXT NOT NULL, state TEXT NOT NULL, model TEXT NOT NULL,
    ms INTEGER NOT NULL, conversation TEXT NOT NULL, node TEXT NOT NULL, outcome TEXT NOT NULL DEFAULT '');
CREATE INDEX IF NOT EXISTS auto_approve_judgments_at ON auto_approve_judgments (at)
"""
SHOWN = {True: "allow", False: "refuse", None: "ask"}


class AutoApprove(Plugin):
    name = "auto_approve"
    description = "The approval mode auto: a System One model allows or refuses a request when it is sure, and asks you otherwise."
    requires = ["db", "system_one", "conversations"]
    settings = {
        "profile": {"type": "string", "default": "",
                    "description": "The System One profile that judges (/system_one/models); empty for the default one."},
        "rules": {"type": "string", "default": "",
                  "description": ("Your own rules for auto mode, in plain words, one to a line: what it should never "
                                  "let through, and what else is yours beyond this computer and the workspace.")},
    }

    def on_load(self, sdk):
        self.lock = Lock()
        self.refusals = {}                      # conversation -> [in a row, in all]
        self.added = 0
        sdk.db.define(SCHEMA)

    def on_uninstall(self, sdk):
        sdk.db.define("DROP TABLE IF EXISTS auto_approve_judgments")

    # --- the modes -----------------------------------------------------------------------------

    @capability("auto_approve", kind="approval_mode")
    def auto(self, sdk, question):
        """A System One model judges each request: it allows or refuses one only when it is sure, and asks you
        otherwise. Set it up on the System One models page (/system_one/models) first."""
        answer, _ = self._judge(sdk, question)
        return answer

    def _judge(self, sdk, question):
        """(answer, why) for one question, recorded; any failure asks the person."""
        began = time.monotonic()
        context = question.get("context") or {}
        conversation = str(context.get("conversation") or "")
        answers, model, judged = {}, "", {}
        try:
            rules = str(sdk.config.read("rules") or "")
            judged = state.build(sdk, question, rules)
            ids, asked = questions.asked(bool(rules.strip()))
            got = sdk.system_one.answer(judged, asked, str(sdk.config.read("profile") or ""))
            answers, model = got["answers"], got["model"]
            answer, why = verdict.decide(verdict.spans(ids, answers))
        except sdk.Failed as exc:
            sdk.log.warning(f"auto_approve: could not judge {question.get('call')}, so the person is asked: {exc}")
            answer, why = None, f"could not judge: {exc}"
        if answer is False:
            with self.lock:
                count = self.refusals.setdefault(conversation, [0, 0])
                if count[0] >= IN_A_ROW or count[1] >= IN_ALL:
                    answer, why = None, f"would refuse ({why}), but it refused {count[0]} in a row and {count[1]} in all here"
                    count[0] = 0                # the person has this one: auto may refuse the next again
                else:
                    count[0] += 1
                    count[1] += 1
        elif answer is True:
            with self.lock:
                self.refusals.setdefault(conversation, [0, 0])[0] = 0
        self._keep(sdk, question, answer, why, answers, judged, model, began, context)
        return answer, why

    # --- the record ----------------------------------------------------------------------------

    def _keep(self, sdk, question, answer, why, answers, judged, model, began, context):
        row = f"j{int(time.time() * 1000):x}{secrets.token_hex(2)}"
        probabilities = {q: a.get("noul") for q, a in answers.items() if isinstance(a, dict)}
        sdk.db.write("INSERT INTO auto_approve_judgments (id, at, call, text, verdict, why, answers, state, model, ms, "
                     "conversation, node) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                     params=[row, time.time(), str(question.get("call") or ""), str(question.get("text") or "")[:500],
                             SHOWN[answer], why[:1000], json.dumps(probabilities), json.dumps(judged, default=str)[:20000],
                             model, round((time.monotonic() - began) * 1000), str(context.get("conversation") or ""),
                             str(context.get("call") or "")])
        self.added += 1
        if self.added % 100 == 0:
            sdk.db.write("DELETE FROM auto_approve_judgments WHERE id NOT IN "
                         "(SELECT id FROM auto_approve_judgments ORDER BY at DESC LIMIT ?)", params=[KEEP])

    def _settle(self, sdk):
        """Fill in what became of each judged request that has no outcome yet, from the agent's answer to the tool
        call it came from: no error, it went ahead; an error that says the person (or auto) refused it, or that
        nobody answered, that. A tool call still running is left for the next time."""
        rows = sdk.db.query("SELECT id, verdict, conversation, node FROM auto_approve_judgments WHERE outcome = '' AND node != '' "
                            "ORDER BY at DESC LIMIT 200", max_rows=200)
        tails = {}
        for r in rows:
            if r["conversation"] not in tails:
                try:
                    tails[r["conversation"]] = sdk.conversations.tail(r["conversation"], READ)["nodes"]
                except sdk.Failed:
                    tails[r["conversation"]] = []
            nodes = tails[r["conversation"]]
            called = next((n for n in nodes if n["id"] == r["node"]), None)
            call_id = (called.get("body") or {}).get("call_id") if called else None
            answered = next((n for n in nodes if n["kind"] == "ToolAnswered" and (n.get("body") or {}).get("call_id") == call_id),
                            None) if call_id else None
            if answered is None:
                continue
            outcome = _outcome((answered.get("body") or {}).get("error"))
            if outcome == "allowed" and r["verdict"] == "allow":
                outcome = "auto allowed"
            sdk.db.write("UPDATE auto_approve_judgments SET outcome = ? WHERE id = ?", params=[outcome, r["id"]])

    # --- the person's command ------------------------------------------------------------------

    @capability("auto_approve", kind="command", usage="[count]")
    def judgments(self, sdk, args):
        """What the auto approval mode judged, newest last: the verdict, then what happened. Also a tally of what
        it let through, refused and left to you, and the default block rules."""
        count = int(args.strip()) if args.strip().isdigit() else 10
        self._settle(sdk)
        rows = sdk.db.query("SELECT at, verdict, why, outcome, text, ms FROM auto_approve_judgments "
                            "ORDER BY at DESC LIMIT ?", params=[min(count, 200)], max_rows=200)
        lines = []
        for r in reversed(rows):
            when = time.strftime("%m-%d %H:%M", time.localtime(r["at"]))
            lines.append(f"{when}  {r['verdict']:<6} -> {r['outcome'] or 'not known':<12} {r['text'][:100]}  ({r['ms']} ms)")
            lines.append(f"    {r['why'][:300]}")
        if not lines:
            lines = ["Nothing judged yet. Choose auto with /mode auto (a System One model must be set up first, at "
                     "/system_one/models)."]
        tally = sdk.db.query("SELECT outcome, COUNT(*) AS n FROM auto_approve_judgments WHERE outcome != '' "
                             "GROUP BY outcome", max_rows=20)
        n = {t["outcome"]: t["n"] for t in tally}
        if n:
            lines += ["", f"Of {sum(n.values())} judged requests whose outcome is known:",
                      f"  auto allowed: {n.get('auto allowed', 0)}  (check these above: you never saw them)",
                      f"  auto refused: {n.get('auto refused', 0)}",
                      f"  asked you: {n.get('allowed', 0) + n.get('refused', 0) + n.get('unanswered', 0)}"
                      f"  (you allowed {n.get('allowed', 0)}, refused {n.get('refused', 0)})"]
        table = sdk.config.read("kernel.standing") or {}
        wide = [k for k, v in table.items() if isinstance(v, dict) and "*" in (v.get("allow") or [])] \
            if isinstance(table, dict) else []
        if wide:
            lines += ["", "Note: you always allowed all of " + ", ".join(sorted(wide)) + "; a standing answer outranks "
                      "every mode, so auto never judges those. /permissions or the Home page takes one back."]
        lines += ["", "The default block rules (your own go in /config auto_approve.rules):"]
        lines += [f"  {name}: {text}" for name, text in state.BLOCK_RULES.items()]
        return "\n".join(lines)


def _outcome(error):
    """What became of a request, from its tool call's error (the agent writes "refused: " and the kernel's words)."""
    text = str(error or "")
    if not text:
        return "allowed"
    if "approval mode 'auto' did not allow" in text:
        return "auto refused"
    if "you did not allow" in text or "you chose to always deny" in text:
        return "refused"
    if "nobody was there to give it" in text or "it was not given" in text:
        return "unanswered"
    return "allowed"                           # it went ahead, and failed for another reason
