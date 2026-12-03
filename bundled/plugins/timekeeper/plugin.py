"""Timekeeper: tasks on a schedule.

A job is a brief and a schedule in plain words ("every day at 08:00"). A timer checks every 30 seconds
for jobs that are due; each due job starts a task, fresh (it knows only its brief), under the main chat,
through the subagents plugin (subagents.start). The task works in the background like any other; its
report lands in the main chat for the person, quietly: it wakes no one, the main agent included.

Nobody is there while a job's task runs, so this plugin declares lockdown = True: it is in the chain of the
task's first turn, and whatever that would need approval for is refused, never asked (what the person has
always allowed still runs). Jobs live in the table timekeeper_jobs (created on install, dropped on
uninstall); a job's conversation is its latest run's task. Times are the computer's local time; when.py
reads schedules.

A job's next run is worked out and stored before its task starts, so a start that fails is not retried
every tick. Runs missed while Second Brain was closed are not replayed: a job that fell due runs once,
then keeps to its schedule.
"""

import datetime
import json
import time
from threading import Lock

from kernel import Plugin, capability

from .when import ScheduleError, describe, first_run, next_run, parse

TICK = 30                                        # seconds between checks for due jobs
SHOWN_CHARS = 100                                # how much of a brief, or of a run's last words, schedules() shows
TITLE_CHARS = 40                                 # an automatic title: the prompt's first words, at most this long

SCHEMA = """
CREATE TABLE IF NOT EXISTS timekeeper_jobs (
    id INTEGER PRIMARY KEY, title TEXT NOT NULL, prompt TEXT NOT NULL, schedule TEXT NOT NULL,
    rule TEXT NOT NULL, next_run REAL, conversation TEXT, enabled INTEGER NOT NULL DEFAULT 1,
    last_run REAL, created REAL NOT NULL)
"""
DROP = "DROP TABLE IF EXISTS timekeeper_jobs"
COLUMNS = "id, title, prompt, schedule, rule, next_run, conversation, enabled, last_run, created"


class Timekeeper(Plugin):
    name = "timekeeper"
    description = "Starts tasks on a schedule, fresh, under the main chat; unattended, so nothing they do asks."
    requires = ["db", "agent", "conversations", "subagents"]
    lockdown = True                              # decided with Henry: unattended work is refused approvals, never asks

    def on_install(self, sdk):
        sdk.db.define(SCHEMA)

    def on_uninstall(self, sdk):
        sdk.db.define(DROP)

    def on_load(self, sdk):
        self._lock = Lock()                      # title checks and inserts as one step
        self._ticking = Lock()                   # one tick at a time, the timer's or anyone's
        sdk.timers.every(TICK, "_tick")

    # --- the tools --------------------------------------------------------------------------------

    @capability("timekeeper", kind="tool", label="schedule a task")
    def schedule(self, sdk, prompt: str, when: str, title: str = "") -> str:
        """Schedule a task to start by itself later, once or again and again, without the person there.

        Use it when the person asks for something at a later time or on a schedule: "every morning,
        summarize my inbox", "remind me at 17:00 to call Ann", "check the build every 2 hours".
        At each run a task starts fresh, under the main chat: it knows only the prompt, nothing of this
        conversation. Its report is shown to the person in the main chat; it does not come to you. Nobody
        is there during a run: anything that needs approval (writing outside the workspace, new sites,
        most commands) is refused, so plan work that can be done without it. Times are the computer's
        local time.

        Args:
            prompt: The brief, complete in itself: say exactly what to do, where, and what to report,
                briefly, leading with what matters. E.g. "Read notes/todo.md and list what is due this
                week, in three lines at most."
            when: The schedule in plain words: "every 30m", "every 2h", "every day at 08:00",
                "every weekday at 09:00", "every monday at 09:00", "at 2026-11-24 09:00" (once) or
                "at 17:30" (once, the next time it is 17:30). At least 5 minutes apart.
            title: A short name for the job; "" takes the prompt's first words. Titles are unique.

        Returns:
            What was scheduled and when it first runs.
        """
        conversation = sdk.context.get("conversation")
        if conversation and sdk.conversations.info(conversation)["meta"].get("kind") == "task":
            raise sdk.Failed("a task cannot schedule tasks", "illegal")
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
        return (f"Scheduled {title!r}: {describe(rule)}, first run {local(first, now)}. Each run is a fresh task "
                f"under the main chat; its report is shown to the person there. Anything that needs approval is "
                f"refused during a run.")

    @capability("timekeeper", kind="tool", label="list the scheduled jobs")
    def schedules(self, sdk) -> str:
        """List the scheduled jobs: numbered, each with its schedule, next run and how its last run went.

        Use it before unscheduling (to find the number or title), or when the person asks what is
        scheduled.

        Returns:
            One entry per job, oldest first: "1. <title> - <schedule>", then what it does, its next
            run (local time) and its last run's task: its state and last words. One-time jobs that have
            run are listed as done until unscheduled.
        """
        jobs = self.jobs_list(sdk)
        if not jobs:
            return "Nothing is scheduled."
        out = []
        for job in jobs:
            out.append(f"{job['number']}. {job['title']} - {job['schedule']}")
            out.append(f"   does: {cut(job['prompt'], SHOWN_CHARS)}")
            out.append(f"   next: {job['next_text']}" if job["next_text"] else "   done: a one-time job that has run")
            if not job["last_text"]:
                out.append("   last: not run yet")
            else:
                last = f"   last ({job['last_text']}): " + (f"{job['state']} ({job['why']})" if job["why"] else job["state"])
                out.append(last + (f", {cut(job['said'], SHOWN_CHARS)}" if job["said"] else ""))
        return "\n".join(out)

    @capability("timekeeper", kind="tool", label="remove a scheduled job")
    def unschedule(self, sdk, title_or_number: str) -> str:
        """Remove a scheduled job so it never runs again. The tasks it started stay.

        Args:
            title_or_number: The job's number in schedules() (e.g. "2") or its title (case does
                not matter; the start of a title is enough if only one job begins that way).

        Returns:
            Which job was removed.
        """
        job = self._find(sdk, title_or_number)
        sdk.db.write("DELETE FROM timekeeper_jobs WHERE id = ?", params=[job["id"]])
        return f"Unscheduled {job['title']!r} ({job['schedule']})."

    # --- for pages and the person's command -----------------------------------------------------

    @capability("timekeeper", label="list the scheduled jobs, as data")
    def jobs_list(self, sdk) -> list:
        """The scheduled jobs, oldest first.

        Returns:
            [{number, title, prompt, schedule, next_run, next_text, last_run, last_text, task, state, why,
            said}]: next_text and last_text are local times in words ("" for none: a one-time job that has
            run; not run yet); task is the last run's task ("" for none), with its state and why
            (subagents.tasks) and said, its last words.
        """
        jobs, now = self._jobs(sdk), time.time()
        tasks = {}
        if any(j["conversation"] for j in jobs):
            try:
                tasks = {t["task"]: t for t in sdk.subagents.tasks(sdk.agent.main())}
            except sdk.Failed:
                tasks = {}
        out = []
        for i, job in enumerate(jobs, 1):
            task = tasks.get(job["conversation"] or "") or {}
            running = job["enabled"] and job["next_run"] is not None
            out.append({"number": i, "title": job["title"], "prompt": job["prompt"], "schedule": job["schedule"],
                        "next_run": job["next_run"] if running else None,
                        "next_text": local(job["next_run"], now) if running else "",
                        "last_run": job["last_run"], "last_text": local(job["last_run"], now) if job["last_run"] else "",
                        "task": task.get("task") or "", "state": task.get("state") or ("gone" if job["last_run"] else ""),
                        "why": task.get("why") or "", "said": task.get("doing") or ""})
        return out

    @capability("timekeeper", kind="command")
    def jobs(self, sdk, args):
        """The scheduled jobs: what runs when, and how each went last time."""
        return self.schedules(sdk)

    # --- the timer ---------------------------------------------------------------------------------

    def _tick(self, sdk, now: float = 0) -> list:
        """Start a task for every enabled job whose next run has come. The timer calls this.

        Args:
            now: The time to check against, in seconds since the epoch; 0 means now.

        Returns:
            [{"title", "result"}] for each job due: what became of its start.
        """
        if not self._ticking.acquire(blocking=False):
            return []                            # another tick is starting the due jobs
        try:
            now = float(now) or time.time()
            due = sdk.db.query(f"SELECT {COLUMNS} FROM timekeeper_jobs WHERE enabled = 1 AND next_run <= ? "
                               "ORDER BY next_run, id", params=[now])
            return [{"title": job["title"], "result": self._run(sdk, job, now)} for job in due]
        finally:
            self._ticking.release()

    def _run(self, sdk, job, now):
        """One job's run: advance it, then start its task; what became of the start, in a few words. A start
        refused for now (six tasks run already) is tried again at the next tick, the job as it was."""
        rule = json.loads(job["rule"])
        later = next_run(rule, job["next_run"], now)
        sdk.db.write("UPDATE timekeeper_jobs SET next_run = ?, enabled = ?, last_run = ? WHERE id = ?",
                     params=[later, 1 if later is not None else 0, now, job["id"]])
        try:
            made = sdk.subagents.start(job["title"], job["prompt"])
        except sdk.Failed as exc:
            if exc.code == "busy" or exc.retryable:
                sdk.db.write("UPDATE timekeeper_jobs SET next_run = ?, enabled = 1, last_run = ? WHERE id = ?",
                             params=[now + TICK, job["last_run"], job["id"]])
                sdk.log.info(f"timekeeper: {job['title']!r} waits to start ({exc}); trying again in {TICK} s")
                return f"waiting ({exc.code}): {exc}"
            sdk.log.warning(f"timekeeper: {job['title']!r} did not start: {exc}")
            return f"failed ({exc.code}): {exc}"
        sdk.db.write("UPDATE timekeeper_jobs SET conversation = ? WHERE id = ?", params=[made["task"], job["id"]])
        sdk.log.info(f"timekeeper: started {job['title']!r} as task {made['number']}")
        return f"started as task {made['number']}"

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
