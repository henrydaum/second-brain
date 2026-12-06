"""The bundled auto_approve plugin: the approval mode auto, in which a System One model approves what is safe.

auto (a member of the kernel's kind approval_mode; docs/POLICY.md section 6) has two answers: approve, when
the model is sure enough that the request can go ahead without the person; otherwise ask the person, as in
ask. It never refuses: what it would not let through is the person's to answer. Like every mode, it answers
only what would otherwise ask the person: what is free, the person's standing answers, lockdown and the
questions only the person may answer are settled before a mode is asked.

Each judgment builds a state (state.py: the person's own newest words and the request, never the agent's
messages or tool results), asks the question in questions.py of the System One profile the profile setting
names (or the default one; the system_one plugin's page, /system_one/models, sets them up), and approves when
every phrasing's probability is at least the confidence setting. Anything that goes wrong (no profile, the
server out of reach, a slow answer) asks the person. The mode runs where nobody can be asked, so the model's
server must already be on the person's allowed sites: the System One page's "Try it" asks them that once.

Every judgment is kept in the database (the newest 1,000), with the probabilities and the state. What then
happened (auto approved it, the person allowed or refused it, nobody answered) is read when /judgments runs,
from the agent's answer to the tool call the request came from (ToolAnswered: its error says who refused), so
nothing is spent on every call; a request no tool call of the agent's made has no outcome.

Settings:
  confidence  how sure the model must be, in percent, before auto approves on its own, 0 to 100 (70 by default).
              Higher asks you more often; /judgments replay shows what a change would do.
  profile     the System One profile to ask; empty for the default one.
  rules       your own rules, in plain words, optional: auto approves only what keeps to them.
"""

import json
import secrets
import time

from kernel import Plugin, capability

from . import questions, state

KEEP = 1000                                    # judgments kept, newest first
READ = 500                                     # nodes read back from a conversation's end to find a call's answer
SCHEMA = """
CREATE TABLE IF NOT EXISTS auto_approve_judgments (
    id TEXT PRIMARY KEY, at REAL NOT NULL, call TEXT NOT NULL, text TEXT NOT NULL,
    verdict TEXT NOT NULL, why TEXT NOT NULL, answers TEXT NOT NULL, state TEXT NOT NULL, model TEXT NOT NULL,
    ms INTEGER NOT NULL, conversation TEXT NOT NULL, node TEXT NOT NULL, outcome TEXT NOT NULL DEFAULT '');
CREATE INDEX IF NOT EXISTS auto_approve_judgments_at ON auto_approve_judgments (at)
"""
SHOWN = {True: "allow", None: "ask"}


class AutoApprove(Plugin):
    name = "auto_approve"
    description = "The approval mode auto: a System One model approves what is safe to let through, and asks you about the rest."
    requires = ["db", "system_one", "conversations"]
    settings = {
        "confidence": {"type": "integer", "minimum": 0, "maximum": 100, "default": 70,
                       "description": ("How sure the System One model must be, in percent, before auto approves a "
                                       "request on its own; anything less asks you. Higher asks more often.")},
        "profile": {"type": "string", "default": "",
                    "description": "The System One profile that judges (/system_one/models); empty for the default one."},
        "rules": {"type": "string", "default": "",
                  "description": "Your own rules for auto mode, in plain words (optional): it approves only what keeps to them."},
    }

    def on_load(self, sdk):
        self.added = 0
        sdk.db.define(SCHEMA)

    def on_uninstall(self, sdk):
        sdk.db.define("DROP TABLE IF EXISTS auto_approve_judgments")

    # --- the mode ------------------------------------------------------------------------------

    @capability("auto_approve", kind="approval_mode")
    def auto(self, sdk, question):
        """Rarely asks: a System One model approves what is safe to let through, and asks you about the rest.
        Set it up on the System One models page (/system_one/models) first."""
        began = time.monotonic()
        context = question.get("context") or {}
        answers, model, judged = {}, "", {}
        try:
            rules = str(sdk.config.read("rules") or "")
            judged = state.build(sdk, question, rules)
            got = sdk.system_one.answer(judged, questions.asked(bool(rules.strip())), str(sdk.config.read("profile") or ""))
            answers, model = got["answers"], got["model"]
            answer, why = questions.decide(answers, _sure(sdk))
        except sdk.Failed as exc:
            sdk.log.warning(f"auto_approve: could not judge {question.get('call')}, so the person is asked: {exc}")
            answer, why = None, f"could not judge: {exc}"
        self._keep(sdk, question, answer, why, answers, judged, model, began, context)
        return answer

    # --- the record ----------------------------------------------------------------------------

    def _keep(self, sdk, question, answer, why, answers, judged, model, began, context):
        row = f"j{int(time.time() * 1000):x}{secrets.token_hex(2)}"
        probabilities = {q: a.get("noul") for q, a in answers.items() if isinstance(a, dict)}
        sdk.db.write("INSERT INTO auto_approve_judgments (id, at, call, text, verdict, why, answers, state, model, ms, "
                     "conversation, node) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                     params=[row, time.time(), str(question.get("call") or ""), str(question.get("text") or "")[:500],
                             SHOWN[answer], why[:1000], json.dumps(probabilities), json.dumps(judged, default=str)[:100000],
                             model, round((time.monotonic() - began) * 1000), str(context.get("conversation") or ""),
                             str(context.get("call") or "")])
        self.added += 1
        if self.added % 100 == 0:
            sdk.db.write("DELETE FROM auto_approve_judgments WHERE id NOT IN "
                         "(SELECT id FROM auto_approve_judgments ORDER BY at DESC LIMIT ?)", params=[KEEP])

    def _settle(self, sdk):
        """Fill in what became of each judged request that has no outcome yet, from the agent's answer to the tool
        call it came from: no error, it went ahead; an error that says the person refused it, or that nobody
        answered, that. A tool call still running is left for the next time."""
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

    @capability("auto_approve", kind="command", usage="[count] | replay [count]")
    def judgments(self, sdk, args):
        """What the auto approval mode judged, newest last: approved or asked, how sure the model was, and what
        then happened; and a tally. /judgments replay asks the model again about the newest requests, with
        today's question and confidence, and shows what each would get now (nothing is recorded or allowed)."""
        words = args.split()
        if words[:1] == ["replay"]:
            return self._replay(sdk, int(words[1]) if len(words) > 1 and words[1].isdigit() else 10)
        count = int(args.strip()) if args.strip().isdigit() else 10
        self._settle(sdk)
        rows = sdk.db.query("SELECT at, verdict, why, outcome, text, ms FROM auto_approve_judgments "
                            "ORDER BY at DESC LIMIT ?", params=[min(count, 200)], max_rows=200)
        lines = []
        for r in reversed(rows):
            when = time.strftime("%m-%d %H:%M", time.localtime(r["at"]))
            lines.append(f"{when}  {r['verdict']:<5} -> {r['outcome'] or 'not known':<12} {r['text'][:100]}  ({r['ms']} ms)")
            lines.append(f"    sure: {r['why'][:300]}")
        if not lines:
            return ("Nothing judged yet. Choose auto with /mode auto (a System One model must be set up first, at "
                    "/system_one/models).")
        tally = sdk.db.query("SELECT outcome, COUNT(*) AS n FROM auto_approve_judgments WHERE outcome != '' "
                             "GROUP BY outcome", max_rows=20)
        n = {t["outcome"]: t["n"] for t in tally}
        asked = n.get("allowed", 0) + n.get("refused", 0) + n.get("unanswered", 0)
        if n:
            lines += ["", f"Of {sum(n.values())} judged requests whose outcome is known, at confidence "
                          f"{round(_sure(sdk) * 100)}:",
                      f"  auto approved: {n.get('auto allowed', 0)}  (check these above: you never saw them)",
                      f"  asked you: {asked}  (you allowed {n.get('allowed', 0)}, refused {n.get('refused', 0)})"]
            if asked >= 5 and n.get("allowed", 0) >= 0.9 * asked:
                lines.append("  You allowed nearly all it asked: a lower confidence asks less (/judgments replay "
                             "shows what it would do).")
        table = sdk.config.read("kernel.standing") or {}
        wide = [k for k, v in table.items() if isinstance(v, dict) and "*" in (v.get("allow") or [])] \
            if isinstance(table, dict) else []
        if wide:
            lines += ["", "Note: you always allowed all of " + ", ".join(sorted(wide)) + "; a standing answer outranks "
                      "every mode, so auto never judges those. /permissions or the Home page takes one back."]
        return "\n".join(lines)

    def _replay(self, sdk, count):
        """The newest recorded requests judged again: then -> now, and how sure the model is now."""
        rows = sdk.db.query("SELECT at, verdict, text, state FROM auto_approve_judgments ORDER BY at DESC LIMIT ?",
                            params=[min(count, 50)], max_rows=50)
        rules = str(sdk.config.read("rules") or "").strip()
        asked = questions.asked(bool(rules))
        sure = _sure(sdk)
        lines, moved = [], 0
        for r in reversed(rows):
            when = time.strftime("%m-%d %H:%M", time.localtime(r["at"]))
            try:
                judged = json.loads(r["state"])
            except ValueError:
                lines.append(f"{when}  skipped (its state was too long to keep whole)  {r['text'][:80]}")
                continue
            for gone in ("person_rules", "environment", "block_rules"):      # today's rules, not the recorded ones
                judged.pop(gone, None)
            judged["second_brain"] = state.SECOND_BRAIN                      # and today's briefing
            if rules:
                judged["person_rules"] = rules[:state.CUT]
            try:
                got = sdk.system_one.answer(judged, asked, str(sdk.config.read("profile") or ""))
                answer, why = questions.decide(got["answers"], sure)
            except sdk.Failed as exc:
                answer, why = None, f"could not judge: {exc}"
            moved += SHOWN[answer] != r["verdict"]
            lines.append(f"{when}  {r['verdict']:<5} -> {SHOWN[answer]:<5} {r['text'][:100]}")
            lines.append(f"    sure: {why[:300]}")
        if not lines:
            return "Nothing recorded yet to replay."
        return "\n".join(lines + ["", f"{moved} of {len(rows)} would get another answer now (then -> now), at "
                                      f"confidence {round(sure * 100)}."])


def _sure(sdk):
    """The confidence setting as a fraction."""
    value = sdk.config.read("confidence")      # 0 is a choice too: never `or` a default over it
    return (70 if value is None else int(value)) / 100


def _outcome(error):
    """What became of a request, from its tool call's error (the agent writes "refused: " and the kernel's words)."""
    text = str(error or "")
    if not text:
        return "allowed"
    if "you did not allow" in text or "you chose to always deny" in text:
        return "refused"
    if "nobody was there to give it" in text or "it was not given" in text:
        return "unanswered"
    return "allowed"                           # it went ahead, and failed for another reason
