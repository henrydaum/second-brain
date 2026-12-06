"""The bundled auto_approve plugin: the approval mode auto, in which a decision model approves what is safe.

auto (a member of the kernel's kind approval_mode; docs/POLICY.md section 6) has two answers: approve, when
the model is sure enough that the request can go ahead without the person; otherwise ask the person, as in
ask. It never refuses: what it would not let through is the person's to answer, or, in work marked unattended
(a scheduled run, a task when subagents is set so), refused by the kernel, nobody being there. That is what lets
unattended work do more than the person always allowed. Like every mode, it answers only what would otherwise
ask the person: what is free, the person's standing answers and the questions only the person may answer are
settled before a mode is asked.

Each judgment builds a state (state.py: a briefing on Second Brain, the request, where it came from, the
conversation, and how the person answered requests like it before), asks the question in questions.py of the
decision model profile the profile setting names (or the default one; the decision plugin's page,
/decision/models, sets them up), and approves when its answers, made one number by the combine setting (the
lowest, or the average), are at least the confidence setting. Anything that goes wrong (no profile, the server
out of reach, a slow answer) asks the person. The mode runs where nobody can be asked, so the model's server
must already be on the person's allowed sites: the Decision models page's "Try it" asks them that once.

Every judgment is kept in the database (the newest 1,000), with the probabilities, the state, and what then
happened: auto approved it, the person allowed or refused it, nobody answered, or it was refused unattended. For the kernel's own calls
that can ask an observer hears the outcome the moment the call ends; for the rest (running code, a
plugin's own policy) it is read from the agent's answer to the tool call the request came from (ToolAnswered:
its error says who refused), so a request no tool call of the agent's made may stay "not known". What the
person answered is the track record the next judgment of a request like it reads.

Settings:
  confidence  how sure the model must be, in percent, before auto approves on its own, 0 to 100 (70 by
              default). Higher asks you more often; /judgments replay shows what a change would do.
  combine     how the answers to the question's phrasings make the one number compared with confidence:
              "lowest" (every phrasing must clear it; asks more) or "average" (the default is lowest).
  profile     the decision model profile to ask; empty for the default one.
"""

import json
import secrets
import time
from threading import Lock

from kernel import Plugin, capability, observe

from . import questions, state

KEEP = 1000                                    # judgments kept, newest first
READ = 500                                     # nodes read back from a conversation's end to find a call's answer
WAITING = 600                                  # seconds a judged call's outcome is waited for
SCHEMA = """
CREATE TABLE IF NOT EXISTS auto_approve_log (
    id TEXT PRIMARY KEY, at REAL NOT NULL, call TEXT NOT NULL, kind TEXT NOT NULL, text TEXT NOT NULL,
    verdict TEXT NOT NULL, why TEXT NOT NULL, answers TEXT NOT NULL, state TEXT NOT NULL, model TEXT NOT NULL,
    ms INTEGER NOT NULL, conversation TEXT NOT NULL, node TEXT NOT NULL, outcome TEXT NOT NULL DEFAULT '');
CREATE INDEX IF NOT EXISTS auto_approve_log_at ON auto_approve_log (at);
CREATE INDEX IF NOT EXISTS auto_approve_log_kind ON auto_approve_log (kind)
"""
SHOWN = {True: "allow", None: "ask"}


class AutoApprove(Plugin):
    name = "auto_approve"
    description = "The approval mode auto: a decision model approves what is safe to let through, and asks you about the rest."
    requires = ["db", "decision", "conversations"]
    settings = {
        "confidence": {"type": "integer", "minimum": 0, "maximum": 100, "default": 70,
                       "description": ("How sure the decision model must be, in percent, before auto approves a "
                                       "request on its own; anything less asks you. Higher asks more often.")},
        "combine": {"type": "string", "enum": ["lowest", "average"], "default": "lowest",
                    "description": ("How the model's answers to the question's phrasings make the one number compared "
                                    "with confidence: lowest (every phrasing must clear it; asks more) or average.")},
        "profile": {"type": "string", "default": "",
                    "description": "The decision model profile that judges (/decision/models); empty for the default one."},
    }

    def on_load(self, sdk):
        self.added = 0
        self.lock = Lock()
        self.pending = {}                       # (call, caller, context) -> [(row, at), ...]: outcomes awaited
        sdk.db.define(SCHEMA)

    def on_uninstall(self, sdk):
        sdk.db.define("DROP TABLE IF EXISTS auto_approve_log")

    # --- the mode ------------------------------------------------------------------------------

    @capability("auto_approve", kind="approval_mode")
    def auto(self, sdk, question):
        """Rarely asks: a decision model approves what is safe to let through, and asks you about the rest.
        Set it up on the Decision models page (/decision/models) first."""
        began = time.monotonic()
        context = question.get("context") or {}
        like = state.kind(question)
        answers, model, judged = {}, "", {}
        try:
            if context.get("conversation"):
                self._settle(sdk, str(context["conversation"]))
            judged = state.build(sdk, question, self._history(sdk, like, str(question.get("text") or "")))
            got = sdk.decision.answer(judged, questions.QUESTIONS, str(sdk.config.read("profile") or ""))
            answers, model = got["answers"], got["model"]
            answer, why = questions.decide(answers, _sure(sdk), _combine(sdk))
        except sdk.Failed as exc:
            sdk.log.warning(f"auto_approve: could not judge {question.get('call')}, so the person is asked: {exc}")
            answer, why = None, f"could not judge: {exc}"
        row = self._keep(sdk, question, like, answer, why, answers, judged, model, began, context)
        with self.lock:
            now = time.time()
            for key in [k for k, rows in self.pending.items() if not rows or rows[-1][1] < now - WAITING]:
                del self.pending[key]
            self.pending.setdefault(_key(question.get("call"), question.get("caller"), context), []).append((row, now))
        return answer

    @observe("proc.run", "proc.start", "fs.write", "fs.write_bytes", "fs.mkdir", "fs.delete", "fs.move", "net.http",
             "net.listen", "config.write", "plugins.enable", "plugins.disable", "plugins.uninstall")
    def heard(self, sdk, event):
        """The outcome of a judged call, the moment it ends: how it was allowed, or who refused it. Only the
        kernel's calls that can ask are heard, so the cost of observing (an event is built for every call named
        here) falls on calls that are slow anyway."""
        if not self.pending:
            return
        with self.lock:
            key = _key(event.get("observed"), event.get("caller"), event.get("context"))
            rows = self.pending.get(key)
            row = rows.pop(0)[0] if rows else None
            if rows == []:
                del self.pending[key]
        if row is None:
            return
        error = event.get("error") or {}
        outcome = {"person": "allowed", "mode": "auto allowed"}.get(event.get("approval")) or \
            (_nobody(error.get("message")) if error.get("code") == "unattended" else _outcome(error.get("message") or "refused"))
        sdk.db.write("UPDATE auto_approve_log SET outcome = ? WHERE id = ? AND outcome = ''", params=[outcome, row])

    # --- the record ----------------------------------------------------------------------------

    def _keep(self, sdk, question, like, answer, why, answers, judged, model, began, context):
        row = f"j{int(time.time() * 1000):x}{secrets.token_hex(2)}"
        probabilities = {q: a.get("noul") for q, a in answers.items() if isinstance(a, dict)}
        sdk.db.write("INSERT INTO auto_approve_log (id, at, call, kind, text, verdict, why, answers, state, model, ms, "
                     "conversation, node) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                     params=[row, time.time(), str(question.get("call") or ""), like, str(question.get("text") or "")[:500],
                             SHOWN[answer], why[:1000], json.dumps(probabilities), json.dumps(judged, default=str)[:100000],
                             model, round((time.monotonic() - began) * 1000), str(context.get("conversation") or ""),
                             str(context.get("call") or "")])
        self.added += 1
        if self.added % 100 == 0:
            sdk.db.write("DELETE FROM auto_approve_log WHERE id NOT IN "
                         "(SELECT id FROM auto_approve_log ORDER BY at DESC LIMIT ?)", params=[KEEP])
        return row

    def _history(self, sdk, like, text):
        """How the person answered requests of this kind, and this very one, when they were asked."""
        rows = sdk.db.query("SELECT outcome, text, at FROM auto_approve_log WHERE kind = ? AND outcome IN "
                            "('allowed', 'refused') ORDER BY at DESC LIMIT 200", params=[like], max_rows=200)
        out = {"requests_like_this": like,
               "the_person_allowed": sum(r["outcome"] == "allowed" for r in rows),
               "the_person_refused": sum(r["outcome"] == "refused" for r in rows)}
        if not rows:
            out["note"] = "they have not been asked about a request like this yet"
            return out
        out["their_last_answer"] = f"{rows[0]['outcome']}, {_ago(time.time() - rows[0]['at'])}"
        same = [r["outcome"] for r in rows if r["text"] == text[:500]]
        if same:
            out["this_very_request"] = f"allowed {same.count('allowed')}, refused {same.count('refused')}"
        return out

    def _settle(self, sdk, conversation=None):
        """Fill in what became of each judged request the observer did not hear (running code, a plugin's own
        policy), from the agent's answer to the tool call it came from: no error, it went ahead; an error that
        says the person refused it, or that nobody answered, that. A tool call still running is left for later.
        Given a conversation, only that one's requests of the last hour."""
        where, params = "outcome = '' AND node != ''", []
        if conversation:
            where += " AND conversation = ? AND at > ?"
            params = [conversation, time.time() - 3600]
        rows = sdk.db.query(f"SELECT id, verdict, conversation, node FROM auto_approve_log WHERE {where} "
                            "ORDER BY at DESC LIMIT 200", params=params, max_rows=200)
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
            error = (answered.get("body") or {}).get("error")
            outcome = _outcome(error) if error else "allowed"
            if outcome == "allowed" and r["verdict"] == "allow":
                outcome = "auto allowed"
            sdk.db.write("UPDATE auto_approve_log SET outcome = ? WHERE id = ? AND outcome = ''", params=[outcome, r["id"]])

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
        rows = sdk.db.query("SELECT at, verdict, why, outcome, text, ms FROM auto_approve_log "
                            "ORDER BY at DESC LIMIT ?", params=[min(count, 200)], max_rows=200)
        lines = []
        for r in reversed(rows):
            when = time.strftime("%m-%d %H:%M", time.localtime(r["at"]))
            lines.append(f"{when}  {r['verdict']:<5} -> {r['outcome'] or 'not known':<12} {r['text'][:100]}  ({r['ms']} ms)")
            lines.append(f"    sure: {r['why'][:300]}")
        if not lines:
            return ("Nothing judged yet. Choose auto with /mode auto (a decision model must be set up first, at "
                    "/decision/models).")
        tally = sdk.db.query("SELECT outcome, COUNT(*) AS n FROM auto_approve_log WHERE outcome != '' "
                             "GROUP BY outcome", max_rows=20)
        n = {t["outcome"]: t["n"] for t in tally}
        asked = n.get("allowed", 0) + n.get("refused", 0) + n.get("unanswered", 0)
        if n:
            lines += ["", f"Of {sum(n.values())} judged requests whose outcome is known (now: confidence "
                          f"{round(_sure(sdk) * 100)}, combining by {_combine(sdk)}):",
                      f"  auto approved: {n.get('auto allowed', 0)}  (check these above: you never saw them)",
                      f"  asked you: {asked}  (you allowed {n.get('allowed', 0)}, refused {n.get('refused', 0)})"]
            if n.get("unattended"):
                lines.append(f"  refused with nobody there: {n['unattended']}  (unattended work, such as a "
                             "scheduled run: what auto did not approve)")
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
        rows = sdk.db.query("SELECT at, verdict, text, state FROM auto_approve_log ORDER BY at DESC LIMIT ?",
                            params=[min(count, 50)], max_rows=50)
        sure, combine = _sure(sdk), _combine(sdk)
        lines, moved = [], 0
        for r in reversed(rows):
            when = time.strftime("%m-%d %H:%M", time.localtime(r["at"]))
            try:
                judged = json.loads(r["state"])
            except ValueError:
                lines.append(f"{when}  skipped (its state was too long to keep whole)  {r['text'][:80]}")
                continue
            judged["second_brain"] = state.SECOND_BRAIN                      # today's briefing
            try:
                got = sdk.decision.answer(judged, questions.QUESTIONS, str(sdk.config.read("profile") or ""))
                answer, why = questions.decide(got["answers"], sure, combine)
            except sdk.Failed as exc:
                answer, why = None, f"could not judge: {exc}"
            moved += SHOWN[answer] != r["verdict"]
            lines.append(f"{when}  {r['verdict']:<5} -> {SHOWN[answer]:<5} {r['text'][:100]}")
            lines.append(f"    sure: {why[:300]}")
        if not lines:
            return "Nothing recorded yet to replay."
        return "\n".join(lines + ["", f"{moved} of {len(rows)} would get another answer now (then -> now), at "
                                      f"confidence {round(sure * 100)}, combining by {combine}."])


def _key(call, caller, context):
    """What ties a judged question to the call the observer hears: the method, who called it, and its tags."""
    return (str(call or ""), str((caller or {}).get("name") or ""), json.dumps(context or {}, sort_keys=True, default=str))


def _sure(sdk):
    """The confidence setting as a fraction."""
    value = sdk.config.read("confidence")      # 0 is a choice too: never `or` a default over it
    return (70 if value is None else int(value)) / 100


def _combine(sdk):
    """The combine setting: lowest or average."""
    value = sdk.config.read("combine")
    return value if value in questions.COMBINE else "lowest"


def _ago(seconds):
    for size, unit in ((86400, "day"), (3600, "hour"), (60, "minute")):
        if seconds >= size:
            n = int(seconds // size)
            return f"{n} {unit}{'' if n == 1 else 's'} ago"
    return "just now"


def _outcome(error):
    """Who refused a request, from the kernel's words in an error (or the agent's "refused: " and them)."""
    text = str(error or "")
    if "you did not allow" in text or "you chose to always deny" in text:
        return "refused"
    if "nobody was there to give it" in text or "it was not given" in text:
        return _nobody(text)
    return "allowed"                           # it went ahead, and failed for another reason


def _nobody(error):
    """A request nobody answered: refused because the work runs unattended (the kernel says so), or unanswered."""
    return "unattended" if "the work runs unattended" in str(error or "") else "unanswered"
