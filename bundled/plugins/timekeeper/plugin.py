"""Timekeeper: agent work on a schedule.

A job is a prompt and a schedule in plain words ("every day at 08:00"). A timer checks every 30
seconds for jobs that are due; each due job runs one agent turn in a conversation of its own,
"Scheduled: <title>", created at its first run and reused after that, so the job's history
reads as one conversation. The prompt is appended as UserSaid, agent.turn runs to the end, and
the final answer is kept as the job's last result. The conversations plugin sends every front
end a notice when a turn ends in a conversation nobody is showing, which is how the person
hears about a job's result.

Nobody is there while a job runs, so this plugin's min_approval_mode is lockdown: whatever a job
would need approval for is refused, never asked. Jobs live in the table timekeeper_jobs (created
on install, dropped on uninstall). Times are the computer's local time; when.py reads schedules.

A job's next run is worked out and stored before its turn starts, so a turn that crashes or
overruns is not retried every tick. Runs missed while Second Brain was closed are not replayed:
a job that fell due runs once, then keeps to its schedule.
"""

import datetime
import json
import time
from threading import Lock

from secondbrain import Plugin, capability

from .when import ScheduleError, describe, first_run, next_run, parse

TICK = 30                                        # seconds between checks for due jobs
RESULT_CHARS = 300                               # how much of a run's answer is kept as its last result
SHOWN_CHARS = 100                                # how much of it schedules() shows
TITLE_CHARS = 40                                 # an automatic title: the prompt's first words, at most this long

SCHEMA = """
CREATE TABLE IF NOT EXISTS timekeeper_jobs (
    id INTEGER PRIMARY KEY, title TEXT NOT NULL, prompt TEXT NOT NULL, schedule TEXT NOT NULL,
    rule TEXT NOT NULL, next_run REAL, conversation TEXT, enabled INTEGER NOT NULL DEFAULT 1,
    last_result TEXT NOT NULL DEFAULT '', last_run REAL, created REAL NOT NULL)
"""
DROP = "DROP TABLE IF EXISTS timekeeper_jobs"
COLUMNS = "id, title, prompt, schedule, rule, next_run, conversation, enabled, last_result, last_run, created"


class Timekeeper(Plugin):
    name = "timekeeper"
    description = "Runs agent work on a schedule, each job in a conversation of its own; unattended, so nothing it does asks."
    requires = ["db", "agent", "conversations"]
    min_approval_mode = "lockdown"               # decided with Henry: unattended work is refused approvals, never asks
    timeout = 3600                               # a tick runs whole agent turns

    def on_install(self, sdk):
        sdk.db.define(SCHEMA)

    def on_uninstall(self, sdk):
        sdk.db.define(DROP)

    def on_load(self, sdk):
        self._lock = Lock()                      # title checks and inserts as one step
        self._ticking = Lock()                   # one tick at a time, the timer's or anyone's
        sdk.timers.every(TICK, "timekeeper.tick")

    # --- the tools --------------------------------------------------------------------------------

    @capability("timekeeper", kind="tool", label="schedule agent work")
    def schedule(self, sdk, prompt: str, when: str, title: str = "") -> str:
        """Schedule work for yourself to do later, once or again and again, without the person there.

        Use it when the person asks for something at a later time or on a schedule: "every morning,
        summarize my inbox", "remind me at 17:00 to call Ann", "check the build every 2 hours".
        At each run a fresh turn of yours gets the prompt in a conversation of its own,
        "Scheduled: <title>", which keeps that job's earlier runs. When the run ends, the person gets
        your final answer as a short notice, so the prompt should ask for a brief answer that leads
        with what matters. Nobody is there during a run: anything that needs approval (writing
        outside the workspace, new sites, most commands) is refused, so plan work that can be done
        without it. Times are the computer's local time.

        Args:
            prompt: The instruction for the run, complete in itself: the run does not see this
                conversation, so say exactly what to do, where, and what to report. E.g. "Read
                notes/todo.md and list what is due this week, in three lines at most."
            when: The schedule in plain words: "every 30m", "every 2h", "every day at 08:00",
                "every weekday at 09:00", "every monday at 09:00", "at 2026-11-24 09:00" (once) or
                "at 17:30" (once, the next time it is 17:30). At least 5 minutes apart.
            title: A short name for the job, shown in schedules() and on the notice; "" takes the
                prompt's first words. Titles are unique.

        Returns:
            What was scheduled and when it first runs.
        """
        prompt = str(prompt or "").strip()
        if not prompt:
            raise sdk.Failed("the prompt is empty: say what the run should do", "invalid_argument")
        now = time.time()
        try:
            rule = parse(when, datetime.datetime.fromtimestamp(now))
        except ScheduleError as exc:
            raise sdk.Failed(str(exc), "invalid_argument") from None
        title = " ".join(str(title or "").split()) or first_words(prompt)
        first = first_run(rule, now)
        with self._lock:
            taken = sdk.db.query("SELECT id FROM timekeeper_jobs WHERE lower(title) = lower(?)", params=[title], max_rows=1)
            if taken:
                raise sdk.Failed(f"a job called {title!r} already exists; give this one another title, "
                                 f"or unschedule that one first", "invalid_argument")
            sdk.db.write("INSERT INTO timekeeper_jobs (title, prompt, schedule, rule, next_run, enabled, created) "
                         "VALUES (?, ?, ?, ?, ?, 1, ?)",
                         params=[title, prompt, describe(rule), json.dumps(rule), first, now])
        return (f"Scheduled {title!r}: {describe(rule)}, first run {local(first, now)}. "
                f"It runs in its own conversation, 'Scheduled: {title}', and the person gets a notice with the "
                f"answer. Anything that needs approval is refused during a run.")

    @capability("timekeeper", kind="tool", label="list the scheduled jobs")
    def schedules(self, sdk) -> str:
        """List the scheduled jobs: numbered, each with its schedule, next run and last result.

        Use it before unscheduling (to find the number or title), when the person asks what is
        scheduled, or to see how a job's last run went.

        Returns:
            One entry per job, oldest first: "1. <title> - <schedule>", then what it does, its next
            run (local time) and its last result in a few words. One-time jobs that have run are
            listed as done until unscheduled.
        """
        jobs = self._jobs(sdk)
        if not jobs:
            return "Nothing is scheduled."
        now = time.time()
        out = []
        for i, job in enumerate(jobs, 1):
            out.append(f"{i}. {job['title']} - {job['schedule']}")
            out.append(f"   does: {cut(job['prompt'], SHOWN_CHARS)}")
            if job["enabled"] and job["next_run"] is not None:
                out.append(f"   next: {local(job['next_run'], now)}")
            else:
                out.append("   done: a one-time job that has run")
            if job["last_run"] is None:
                out.append("   last: not run yet")
            else:
                out.append(f"   last ({local(job['last_run'], now)}): {cut(job['last_result'], SHOWN_CHARS)}")
        return "\n".join(out)

    @capability("timekeeper", kind="tool", label="remove a scheduled job")
    def unschedule(self, sdk, title_or_number: str) -> str:
        """Remove a scheduled job so it never runs again. Its conversation stays, with its past runs.

        Args:
            title_or_number: The job's number in schedules() (e.g. "2") or its title (case does
                not matter; the start of a title is enough if only one job begins that way).

        Returns:
            Which job was removed.
        """
        job = self._find(sdk, title_or_number)
        sdk.db.write("DELETE FROM timekeeper_jobs WHERE id = ?", params=[job["id"]])
        return f"Unscheduled {job['title']!r} ({job['schedule']})."

    # --- the person's command ----------------------------------------------------------------------

    @capability("timekeeper", kind="command", show_to_model=False)
    def jobs(self, sdk, conversation, args):
        """The scheduled jobs: what runs when, and how each went last time."""
        return self.schedules(sdk)

    # --- what a run is told ------------------------------------------------------------------------

    @capability("timekeeper", kind="prompt", where="context", order=400, label="tell a scheduled run what it is")
    def run_note(self, sdk, conversation):
        """During a scheduled run: which job this is, and that nobody is there to answer."""
        if sdk.context.get("by") != "timekeeper":
            return ""
        rows = sdk.db.query("SELECT title, schedule FROM timekeeper_jobs WHERE conversation = ?",
                            params=[conversation], max_rows=1)
        if not rows:
            return ""
        return (f"This turn is a scheduled run of the job {rows[0]['title']!r} ({rows[0]['schedule']}). Nobody is "
                f"watching and nobody can answer questions; anything that needs approval is refused, so do what "
                f"you can without it and say what you could not do. Your final answer reaches the person as a short "
                f"notice: lead with the result.")

    # --- the timer ---------------------------------------------------------------------------------

    @capability("timekeeper", label="run the scheduled jobs that are due")
    def tick(self, sdk, now: float = 0) -> list:
        """Run every enabled job whose next run has come, one after another. The timer calls this.

        Args:
            now: The time to check against, in seconds since the epoch; 0 means now.

        Returns:
            [{"title", "result"}] for each job run (or skipped because a turn was open in its conversation).
        """
        if not self._ticking.acquire(blocking=False):
            return []                            # another tick is running the due jobs
        try:
            now = float(now) or time.time()
            due = sdk.db.query(f"SELECT {COLUMNS} FROM timekeeper_jobs WHERE enabled = 1 AND next_run <= ? "
                               "ORDER BY next_run, id", params=[now])
            return [{"title": job["title"], "result": self._run(sdk, job, now)} for job in due]
        finally:
            self._ticking.release()

    def _run(self, sdk, job, now):
        """One job's run: advance it, then one agent turn in its conversation; the result in a few words."""
        conversation = self._conversation(sdk, job)
        if sdk.conversations.phase(conversation)["turn_open"]:
            return "skipped: a turn is already running in its conversation; it runs at the next check"
        rule = json.loads(job["rule"])
        later = next_run(rule, job["next_run"], now)
        sdk.db.write("UPDATE timekeeper_jobs SET next_run = ?, enabled = ?, last_run = ? WHERE id = ?",
                     params=[later, 1 if later is not None else 0, now, job["id"]])
        try:
            result = self._turn(sdk, conversation, job["prompt"])
        except sdk.Failed as exc:
            result = f"failed ({exc.code}): {exc}"
        except Exception as exc:  # noqa: BLE001 - one job's crash is its result, not the tick's end
            result = f"failed: {type(exc).__name__}: {exc}"
        result = cut(result, RESULT_CHARS)
        sdk.db.write("UPDATE timekeeper_jobs SET last_result = ? WHERE id = ?", params=[result, job["id"]])
        sdk.log.info(f"timekeeper: ran {job['title']!r}: {result}")
        return result

    def _conversation(self, sdk, job):
        """The job's conversation: the one it has, or a new "Scheduled: <title>" the first time."""
        if job["conversation"]:
            try:
                sdk.conversations.phase(job["conversation"])
                return job["conversation"]
            except sdk.Failed as exc:
                if exc.code != "not_found":
                    raise
        conversation = sdk.conversations.create("Scheduled: " + job["title"])
        sdk.db.write("UPDATE timekeeper_jobs SET conversation = ? WHERE id = ?", params=[conversation, job["id"]])
        return conversation

    def _turn(self, sdk, conversation, prompt):
        """The prompt, then one agent turn read to its end; the final text, or how the turn ended."""
        text, reason, detail = "", "error", "the turn ended without saying how"
        with sdk.scope(by="timekeeper", conversation=conversation):
            sdk.conversations.act(conversation, "UserSaid", {"text": prompt})
            for event in sdk.agent.turn(conversation):
                if event.get("type") == "node" and event["node"].get("kind") == "ModelSaid":
                    said = (event["node"]["body"].get("text") or "").strip()
                    text = said or text
                elif event.get("type") == "done":
                    reason, detail = event.get("reason"), event.get("detail") or ""
        if reason == "completed":
            return text or "(no answer)"
        ended = f"ended {reason}" + (f": {detail}" if detail else "")
        return f"{text} [{ended}]" if text else ended

    # --- the table ---------------------------------------------------------------------------------

    def _jobs(self, sdk):
        return sdk.db.query(f"SELECT {COLUMNS} FROM timekeeper_jobs ORDER BY id")

    def _find(self, sdk, which):
        jobs = self._jobs(sdk)
        which = " ".join(str(which or "").split())
        if not jobs:
            raise sdk.Failed("nothing is scheduled", "not_found")
        if not which:
            raise sdk.Failed("say which job: its number in schedules() or its title", "invalid_argument")
        if which.isdigit():
            if not 1 <= int(which) <= len(jobs):
                raise sdk.Failed(f"there is no job {which}; schedules() numbers them 1 to {len(jobs)}", "not_found")
            return jobs[int(which) - 1]
        want = which.lower()
        found = [j for j in jobs if j["title"].lower() == want] or \
                [j for j in jobs if j["title"].lower().startswith(want)]
        if not found:
            raise sdk.Failed(f"no job is called {which!r}; schedules() lists them", "not_found")
        if len(found) > 1:
            names = ", ".join(repr(j["title"]) for j in found)
            raise sdk.Failed(f"{which!r} could be {names}; give the number or the whole title", "invalid_argument")
        return found[0]


# --- plain helpers -------------------------------------------------------------------------------

def local(ts, now):
    """A time as people read it, in local time: "today 17:30", "tomorrow 08:00", "Tue 1 Dec 09:00"."""
    t, today = datetime.datetime.fromtimestamp(ts), datetime.datetime.fromtimestamp(now).date()
    clock = t.strftime("%H:%M")
    days = (t.date() - today).days
    if days == 0:
        return "today " + clock
    if days == 1:
        return "tomorrow " + clock
    if days == -1:
        return "yesterday " + clock
    if t.year != today.year:
        return f"{t:%a} {t.day} {t:%b %Y} {clock}"
    return f"{t:%a} {t.day} {t:%b} {clock}"


def cut(text, limit):
    """Text on one line, at most 'limit' characters ("..." when cut)."""
    one = " ".join(str(text or "").split())
    return one if len(one) <= limit else one[:limit - 3].rstrip() + "..."


def first_words(text, limit=TITLE_CHARS):
    """The first words of a text, at most 'limit' characters, cut between words ("..." when cut)."""
    words = str(text or "").split()
    whole = " ".join(words)
    if len(whole) <= limit:
        return whole
    out = ""
    for w in words:
        if len(out) + len(w) + (1 if out else 0) > limit - 3:
            break
        out += (" " if out else "") + w
    return (out or words[0][:limit - 3]) + "..."
