"""Timekeeper: tasks on a schedule.

A job is a brief and a schedule in plain words ("every day at 08:00"). A timer checks every 30 seconds
for jobs that are due; each due job starts a task, fresh (it knows only its brief), under the main chat,
through the subagents plugin (subagents.start). The task works in the background like any other; its
report lands in the main chat for the person, quietly: it wakes no one, the main agent included, and it comes with a
notification (in the web app, and on the person's devices when the push plugin is set up). A job with notify off
runs silently: no report, no notification; its runs are still listed with the job.

Nobody is there while a job's task runs, so every run starts under sdk.scope(unattended=True): the task's
turns are unattended, and whatever they would need approval for is answered by the person's approval mode
alone, never asked (under ask, refused; under auto, auto's yes or a refusal; what the person has always
allowed still runs). A run started by hand (run_now) is the same, so a try shows what the schedule will do. Jobs live in the table timekeeper_jobs (created on install, dropped on
uninstall); every run's task carries the job's id as meta "job", and the newest is the job's latest run. The agent and its tasks schedule, change (reschedule) and remove jobs; a page pauses them, runs one
at once (run_now: a one-time job run so has had its run) and removes them. Times are the computer's local time;
when.py reads schedules. Each run's task is told which job it is and whether the person started it by hand.

A job may run a script instead of a brief: the script's main(sdk), from the workspace's scripts folder, with no
model and no task. It runs on a thread of its own (a script may take minutes; the tick must not wait), unattended
the same way. Its runs are kept in the table timekeeper_runs (the newest RUNS a job), since no conversation is
made: when it started and ended, what it returned (or printed) and the error, if any. With notify on, each run
ends with a notice marked to push: what it returned, or why it failed. A run still going when the job falls due
again makes the new run wait, tick by tick, until it ends.

A job's next run is worked out and stored before its task starts, so a start that fails is not retried
every tick. Runs missed while Second Brain was closed are not replayed: a job that fell due runs once,
then keeps to its schedule.
"""

import datetime
import json
import posixpath
import time
from threading import Lock

from kernel import Plugin, capability

from .when import ScheduleError, describe, first_run, next_run, parse

TICK = 30                                        # seconds between checks for due jobs
SHOWN_CHARS = 100                                # how much of a brief, or of a run's last words, schedules() shows
TITLE_CHARS = 40                                 # an automatic title: the prompt's first words, at most this long
RUNS = 10                                        # a job's latest runs jobs_list gives (and a script job's runs kept)
SAID_CHARS = 2000                                # how much of what a script run returned is kept
NOTICE_CHARS = 500                               # how much of it a script run's notice carries

SCHEMA = """
CREATE TABLE IF NOT EXISTS timekeeper_jobs (
    id INTEGER PRIMARY KEY, title TEXT NOT NULL, prompt TEXT NOT NULL, schedule TEXT NOT NULL,
    rule TEXT NOT NULL, next_run REAL, enabled INTEGER NOT NULL DEFAULT 1,
    last_run REAL, created REAL NOT NULL, notify INTEGER NOT NULL DEFAULT 1, script TEXT NOT NULL DEFAULT '');
CREATE TABLE IF NOT EXISTS timekeeper_runs (
    id INTEGER PRIMARY KEY, job INTEGER NOT NULL, started REAL NOT NULL, ended REAL,
    said TEXT NOT NULL DEFAULT '', error TEXT NOT NULL DEFAULT '')
"""
DROP = "DROP TABLE IF EXISTS timekeeper_jobs; DROP TABLE IF EXISTS timekeeper_runs"
COLUMNS = "id, title, prompt, schedule, rule, next_run, enabled, last_run, created, notify, script"
CUT_SHORT = "interrupted: Second Brain closed during the run"


class Timekeeper(Plugin):
    name = "timekeeper"
    description = "Starts tasks on a schedule, fresh, under the main chat; unattended, so nothing they do asks."
    requires = ["db", "agent", "conversations", "subagents"]

    def on_install(self, sdk):
        sdk.db.define(SCHEMA)

    def on_uninstall(self, sdk):
        sdk.db.define(DROP)

    def on_load(self, sdk):
        self._lock = Lock()                      # title checks and inserts as one step
        self._ticking = Lock()                   # one tick at a time, the timer's or anyone's
        self._running = set()                    # script jobs whose run is going, by id: one run of each at a time
        sdk.db.write("UPDATE timekeeper_runs SET ended = ?, error = ? WHERE ended IS NULL",
                     params=[time.time(), CUT_SHORT])  # runs the last close cut short
        sdk.timers.every(TICK, "_tick")

    # --- the tools --------------------------------------------------------------------------------

    @capability("timekeeper", kind="tool", label="schedule a task")
    def schedule(self, sdk, prompt: str = "", when: str = "", title: str = "", notify: bool = True,
                 script: str = "") -> str:
        """Schedule a task, or a script, to run by itself later, once or again and again, without the person there.

        Use it when the person asks for something at a later time or on a schedule: "every morning,
        summarize my inbox", "remind me at 17:00 to call Ann", "check the build every 2 hours". Turn
        their words into one of the forms below ("tomorrow at noon" is "at <tomorrow's date> 12:00"). For a
        time counted from now ("in 2 hours"), read the clock first: you know the date, not the time
        (run_python: datetime.datetime.now()).
        At each run a task starts fresh, under the main chat: it knows only the prompt, nothing of this
        conversation. Its report is shown to the person in the main chat, with a notification on their
        devices; it does not come to you. Nobody
        is there during a run: anything that needs approval (writing outside the workspace, new sites,
        most commands) is refused, unless the person always allowed it (info(topic="permissions") lists
        what they did). When a job needs more than that, offer a trial run first: with their yes, start a
        task (fork=False) with the same brief while they are here, and they answer "Always allow" to what
        it asks. It does the work for real. A reminder, or work that needs no approval, needs no trial.
        Times are the computer's local time.

        Or give a script instead of a prompt, when code does the whole job the same way each time: its
        main(sdk) runs with no model, and what it returns, or its error, is the notification. Try it by
        hand first (scripts.run). A script that declares pre_approve (the calls it needs always allowed)
        has the person asked for them here, once, since nobody is there during a run.

        Args:
            prompt: The brief, complete in itself: say exactly what to do, where, and what to report,
                briefly, leading with what matters. E.g. "Read notes/todo.md and list what is due this
                week, in three lines at most."
            when: The schedule in plain words: "every 30m", "every 2h", "every day at 08:00",
                "every weekday at 09:00", "every monday at 09:00", "at 2026-11-24 09:00" (once) or
                "at 17:30" (once, the next time it is 17:30). At least 5 minutes apart.
            title: A short name for the job; "" takes the prompt's first words, or the script's name.
                Titles are unique.
            notify: False for a job the person does not want to hear from each time (filing their email
                every hour, tidying a folder): its runs report nowhere, with no notification. Only when they
                say so; they can switch it on the schedules list.
            script: Instead of a prompt, a script in the workspace's scripts folder ("label_email.py").

        Returns:
            What was scheduled and when it first runs.
        """
        prompt, script = str(prompt or "").strip(), str(script or "").strip()
        if prompt and script:
            raise sdk.Failed("give a prompt or a script, not both: a job runs one of them", "invalid_argument")
        if script:
            script = self._script(sdk, script)
        elif not prompt:
            raise sdk.Failed("the prompt is empty: say what the run should do, or give a script", "invalid_argument")
        if not str(when or "").strip():
            raise sdk.Failed("say when it runs, e.g. \"every day at 08:00\"", "invalid_argument")
        now = time.time()
        try:
            rule = parse(when, datetime.datetime.fromtimestamp(now))
        except ScheduleError as exc:
            raise sdk.Failed(str(exc), "invalid_argument") from None
        title = " ".join(str(title or "").split()) or (script_title(script) if script else first_words(prompt))
        first = first_run(rule, now)
        with self._lock:
            taken = sdk.db.query("SELECT id FROM timekeeper_jobs WHERE lower(title) = lower(?)", params=[title], max_rows=1)
            if taken:
                raise sdk.Failed(f"a job called {title!r} already exists; give this one another title, "
                                 f"or unschedule that one first", "invalid_argument")
            sdk.db.write("INSERT INTO timekeeper_jobs (title, prompt, schedule, rule, next_run, enabled, created, "
                         "notify, script) VALUES (?, ?, ?, ?, ?, 1, ?, ?, ?)",
                         params=[title, prompt, describe(rule), json.dumps(rule), first, now, 1 if notify else 0, script])
        if script:
            told = ("what it returns comes to the person as a notification" if notify else
                    "it runs silently: no notification")
            return (f"Scheduled {title!r}: {describe(rule)}, first run {local(first, now)}. Each run runs the script "
                    f"{script} with no model; {told}. Anything that needs approval is refused during a run."
                    + self._pre_approve(sdk, script))
        told = ("its report is shown to the person there, with a notification" if notify else
                "it runs silently: no report, no notification")
        return (f"Scheduled {title!r}: {describe(rule)}, first run {local(first, now)}. Each run is a fresh task "
                f"under the main chat; {told}. Anything that needs approval is refused during a run.")

    @capability("timekeeper", kind="tool", label="list the scheduled jobs")
    def schedules(self, sdk) -> str:
        """List the scheduled jobs: numbered, each with its schedule, next run and how its last run went.

        Use it before unscheduling (to find the number or title), or when the person asks what is
        scheduled.

        Returns:
            One entry per job, oldest first: "1. <title> - <schedule>", then what it does (its brief, or
            the script it runs), its next run (local time) and its last run: its state and last words (a
            script's: what it returned). One-time jobs that have run are listed as done until unscheduled.
        """
        jobs = self.jobs_list(sdk)
        if not jobs:
            return "Nothing is scheduled."
        out = []
        for job in jobs:
            out.append(f"{job['number']}. {job['title']} - {job['schedule']}" + ("" if job["notify"] else " (silent)"))
            out.append(f"   does: runs the script {job['script']}" if job["script"] else
                       f"   does: {cut(job['prompt'], SHOWN_CHARS)}")
            out.append(f"   next: {job['next_text']}" if job["next_text"] else "   done: a one-time job that has run")
            if not job["last_text"]:
                out.append("   last: not run yet")
            else:
                last = f"   last ({job['last_text']}): " + (f"{job['state']} ({job['why']})" if job["why"] else job["state"])
                out.append(last + (f", {cut(job['said'], SHOWN_CHARS)}" if job["said"] else ""))
        return "\n".join(out)

    @capability("timekeeper", kind="tool", label="change a scheduled job")
    def reschedule(self, sdk, title_or_number: str, when: str = "", prompt: str = "", title: str = "",
                   notify: bool | None = None, script: str = "") -> str:
        """Change a scheduled job: its schedule, what it does, its name, or whether it notifies. What you leave ""
        (or notify null) stays as it is.

        Args:
            title_or_number: The job's number in schedules() or its title.
            when: Its new schedule, in the forms schedule() takes; it starts from now. A one-time job that
                has run runs again at its new time.
            prompt: Its new brief, complete in itself.
            title: Its new name; titles are unique.
            notify: True to report each run with a notification, False to run silently.
            script: A script to run instead of the brief.

        Returns:
            The job as it now stands and when it next runs.
        """
        job = self._find(sdk, title_or_number)
        if not any(str(x or "").strip() for x in (when, prompt, title, script)) and notify is None:
            raise sdk.Failed("say what to change: when, prompt, script, title or notify", "invalid_argument")
        got = self.edit(sdk, job["id"], title, prompt, when, notify, script)
        return f"Changed {got['title']!r}: {got['schedule']}" + ("" if got["notify"] else ", silent") + ", " + (
            f"next run {got['next_text']}." if got["next_text"] else "not running (paused, or a one-time job that has run).")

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
        self._delete(sdk, job["id"])
        return f"Unscheduled {job['title']!r} ({job['schedule']})."

    # --- for pages and the person's command -----------------------------------------------------

    @capability("timekeeper", label="list the scheduled jobs, as data")
    def jobs_list(self, sdk) -> list:
        """The scheduled jobs, oldest first.

        Returns:
            [{id, number, title, prompt, script, script_path, schedule, paused, notify, next_run, next_text, last_run,
            last_text, task, state, why, said, runs}]: id names the job for edit, pause, run_now and remove; script is
            the script a script job runs ("" for a brief's job, whose brief is prompt), script_path its file (a folder
            script's main.py); notify False for a job
            whose runs report nowhere; next_text and last_text are
            local times in words ("" for none: paused, or a one-time job that has run; not run yet); task is the
            last run's task ("" for none, and for a script job), with its state and why (subagents.tasks) and said,
            its last words (a script run's: what it returned); runs its latest runs, newest first:
            [{task, run, at, at_text, state, why, said}], task for a brief's run; run (its id) for a script's, with
            said, what it returned (a failed run's: its whole error). A script run's state is running or stopped, and
            its why "finished" or what went wrong.
        """
        jobs, now = self._jobs(sdk), time.time()
        tasks, made, folder = {}, {}, sdk.paths.get("scripts") if any(job["script"] for job in jobs) else ""
        if any(not job["script"] for job in jobs):
            try:
                main = sdk.agent.main()
                tasks = {t["task"]: t for t in sdk.subagents.tasks(main, scheduled=True)}
                for job in jobs:                                 # each job's newest runs
                    if not job["script"]:
                        made[job["id"]] = sdk.conversations.list(kind="task", parent=main, meta={"job": job["id"]})
            except sdk.Failed:
                tasks, made = {}, {}
        out = []
        for i, job in enumerate(jobs, 1):
            if job["script"]:
                runs = [{"task": "", "run": r["id"], "at": r["started"], "at_text": local(r["started"], now),
                         **run_state(r)} for r in self._runs(sdk, job["id"])]
                last = runs[0] if runs else {}
                task = {"state": last.get("state"), "why": last.get("why"), "doing": last.get("said")}
            else:
                latest = made.get(job["id"]) or []
                task = tasks.get(latest[-1]["conversation"] if latest else "") or {}
                if task.get("state") == "stopped":               # its last words, read for this one alone
                    task = next(iter(sdk.subagents.tasks(main, scheduled=True, task=task["task"])), task)
                runs = [{"task": c["conversation"], "at": c["created"], "at_text": local(c["created"], now),
                         "state": (tasks.get(c["conversation"]) or {}).get("state") or "",
                         "why": (tasks.get(c["conversation"]) or {}).get("why") or ""}
                        for c in reversed(made.get(job["id"], [])[-RUNS:])]
            running = job["enabled"] and job["next_run"] is not None
            out.append({"id": job["id"], "number": i, "title": job["title"], "prompt": job["prompt"],
                        "script": job["script"], "script_path": script_path(folder, job["script"]) if job["script"] else "",
                        "schedule": job["schedule"], "paused": not job["enabled"] and job["next_run"] is not None,
                        "notify": bool(job["notify"]),
                        "next_run": job["next_run"] if running else None,
                        "next_text": local(job["next_run"], now) if running else "",
                        "last_run": job["last_run"], "last_text": local(job["last_run"], now) if job["last_run"] else "",
                        "task": task.get("task") or "", "state": task.get("state") or ("gone" if job["last_run"] else ""),
                        "why": task.get("why") or "", "said": task.get("doing") or "",
                        "runs": runs})
        return out

    @capability("timekeeper", label="change a scheduled job")
    def edit(self, sdk, job: int, title: str = "", prompt: str = "", when: str = "", notify: bool | None = None,
             script: str = "") -> dict:
        """Change a job's title, brief or script, schedule or notify; what is "" (notify None) stays as it is. A new
        schedule starts from now. A new brief makes a script job a brief's, and a new script the other way round.

        Args:
            job: The job's id (jobs_list).
            title: Its new name; unique.
            prompt: Its new brief.
            when: Its new schedule, as schedule() takes it.
            notify: Whether its runs report, with a notification (False: they run silently).
            script: The script it runs instead, from the workspace's scripts folder.

        Returns:
            {title, schedule, next_text, notify}.
        """
        row, now = self._by_id(sdk, job), time.time()
        title = " ".join(str(title or "").split()) or row["title"]
        prompt, script = str(prompt or "").strip(), str(script or "").strip()
        if prompt and script:
            raise sdk.Failed("give a prompt or a script, not both: a job runs one of them", "invalid_argument")
        if script:
            script = self._script(sdk, script)
        elif not prompt:
            prompt, script = row["prompt"], row["script"]
        rule, schedule, upcoming, enabled = json.loads(row["rule"]), row["schedule"], row["next_run"], row["enabled"]
        if str(when or "").strip():
            try:
                rule = parse(when, datetime.datetime.fromtimestamp(now))
            except ScheduleError as exc:
                raise sdk.Failed(str(exc), "invalid_argument") from None
            schedule, upcoming = describe(rule), first_run(rule, now)
            enabled = 1 if row["enabled"] or row["next_run"] is None else 0     # a done one-time job runs again
        with self._lock:
            taken = sdk.db.query("SELECT id FROM timekeeper_jobs WHERE lower(title) = lower(?) AND id != ?",
                                 params=[title, row["id"]], max_rows=1)
            if taken:
                raise sdk.Failed(f"a job called {title!r} already exists; give this one another title", "invalid_argument")
            notifies = row["notify"] if notify is None else (1 if notify else 0)
            sdk.db.write("UPDATE timekeeper_jobs SET title = ?, prompt = ?, schedule = ?, rule = ?, next_run = ?, "
                         "enabled = ?, notify = ?, script = ? WHERE id = ?",
                         params=[title, prompt, schedule, json.dumps(rule), upcoming, enabled, notifies, script, row["id"]])
        return {"title": title, "schedule": schedule, "next_text": local(upcoming, now) if upcoming and enabled else "",
                "notify": bool(notifies)}

    @capability("timekeeper", label="pause or resume a scheduled job")
    def pause(self, sdk, job: int, paused: bool = True) -> None:
        """Pause a job (it does not run until resumed) or resume it, from its next time after now.

        Args:
            job: The job's id (jobs_list).
            paused: True to pause, False to resume.
        """
        row, now = self._by_id(sdk, job), time.time()
        if row["next_run"] is None:
            raise sdk.Failed("that one-time job has run; give it a new time to run it again", "illegal")
        upcoming = row["next_run"] if row["next_run"] > now else next_run(json.loads(row["rule"]), row["next_run"], now)
        if upcoming is None:
            upcoming = now + TICK                                # a one-time job missed while paused: soon
        sdk.db.write("UPDATE timekeeper_jobs SET enabled = ?, next_run = ? WHERE id = ?",
                     params=[0 if paused else 1, row["next_run"] if paused else upcoming, row["id"]])

    @capability("timekeeper", label="run a scheduled job now")
    def run_now(self, sdk, job: int) -> dict:
        """Start a job's task (or its script) now, by hand. A repeating job keeps its schedule; a one-time job has
        had its run (it is done, as if it had run at its time). A script job whose last run is still going is
        refused ("busy").

        Args:
            job: The job's id (jobs_list).

        Returns:
            {task, number, title}: the task it started; for a script job {run, title}: the run it started,
            which goes on in the background.
        """
        row, now = self._by_id(sdk, job), time.time()
        once = json.loads(row["rule"])["kind"] == "once"
        made = self._start(sdk, row, "The person started this run by hand, now, " + (
            "ahead of its time: it is the job's one run, and it will not run again." if once and row["next_run"] else
            "besides its schedule, which stays as it is."))
        if once:
            sdk.db.write("UPDATE timekeeper_jobs SET last_run = ?, next_run = NULL, enabled = 0 WHERE id = ?",
                         params=[now, row["id"]])
        else:
            sdk.db.write("UPDATE timekeeper_jobs SET last_run = ? WHERE id = ?", params=[now, row["id"]])
        return made

    @capability("timekeeper", label="remove a scheduled job, by its id")
    def remove(self, sdk, job: int) -> None:
        """Remove a job so it never runs again; the tasks it started stay.

        Args:
            job: The job's id (jobs_list).
        """
        self._delete(sdk, self._by_id(sdk, job)["id"])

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
        refused for now (six tasks run already, or the script's last run still goes on) is tried again at the next
        tick, the job as it was."""
        rule = json.loads(job["rule"])
        later = next_run(rule, job["next_run"], now)
        sdk.db.write("UPDATE timekeeper_jobs SET next_run = ?, enabled = ?, last_run = ? WHERE id = ?",
                     params=[later, 1 if later is not None else 0, now, job["id"]])
        try:
            made = self._start(sdk, job, "It is on schedule: this is its time.")
        except sdk.Failed as exc:
            if exc.code == "busy" or exc.retryable:
                sdk.db.write("UPDATE timekeeper_jobs SET next_run = ?, enabled = 1, last_run = ? WHERE id = ?",
                             params=[now + TICK, job["last_run"], job["id"]])
                sdk.log.info(f"timekeeper: {job['title']!r} waits to start ({exc}); trying again in {TICK} s")
                return f"waiting ({exc.code}): {exc}"
            sdk.log.warning(f"timekeeper: {job['title']!r} did not start: {exc}")
            return f"failed ({exc.code}): {exc}"
        started = f"the script {job['script']}" if job["script"] else f"task {made['number']}"
        sdk.log.info(f"timekeeper: started {job['title']!r} as {started}")
        return f"started as {started}"

    def _start(self, sdk, job, how):
        """Start a job's task, marked as the job's run (meta "job"), or its script's run. how: what the task is told
        of this run, after which job it is. Nobody watches it: the run is unattended."""
        if job["script"]:
            return self._start_script(sdk, job)
        for run in sdk.conversations.list(kind="task", meta={"job": job["id"]})[:5]:     # the newest runs first
            state = sdk.agent.status(run["conversation"])
            if state["running"] or state["queued"]:          # one run of a job at a time, as for a script: a run
                raise sdk.Failed("its last run is still going", "busy")   # longer than its interval waits
        with sdk.scope(unattended=True):
            return sdk.subagents.start(job["title"], job["prompt"], job=job["id"], notify=bool(job["notify"]),
                                       note=f"This is a run of the scheduled job {job['title']!r} ({job['schedule']}). {how}")

    # --- script jobs -------------------------------------------------------------------------------

    def _start_script(self, sdk, job):
        """Record a script job's run and start it on a thread, unattended; {run, title}. One run of a job at a
        time: while its last run goes on, Failed "busy" (the tick tries again at the next one)."""
        with self._lock:
            if job["id"] in self._running:
                raise sdk.Failed(f"its last run of {job['script']} is still going", "busy")
            self._running.add(job["id"])
        run = None
        try:
            run = sdk.db.write("INSERT INTO timekeeper_runs (job, started) VALUES (?, ?)",
                               params=[job["id"], time.time()])["last_id"]
            with sdk.scope(unattended=True, job=job["title"][:200]):   # an approval mode then knows what it is for
                sdk.threading.start("_run_script", {"job": job["id"], "run": run, "script": job["script"],
                                                    "title": job["title"], "notify": bool(job["notify"])})
        except BaseException:
            with self._lock:
                self._running.discard(job["id"])
            if run is not None:
                sdk.db.write("DELETE FROM timekeeper_runs WHERE id = ?", params=[run])
            raise
        return {"run": run, "title": job["title"]}

    @capability("timekeeper", kind="auto_intent")
    def asked_for(self, sdk, question: dict) -> dict:
        """For the auto approval mode: the scheduled job whose script does the work."""
        job = question["context"].get("job")
        return {"asked_for": f"The person set up a scheduled job for this: \"{job}\". Nobody is at the computer."} if job else {}

    def _run_script(self, sdk, job, run, script, title, notify):
        """One script run, on its own thread: run main(sdk), keep what came of it (and only the job's newest RUNS
        runs), and tell the person with a notice unless the job is silent."""
        said, error = "", ""
        try:
            try:
                got = sdk.scripts.run(script)
                said = shown(got.get("value"), got.get("printed"))
            except Exception as exc:                         # what went wrong is the run's record, not a crash
                error = " ".join(str(exc).split()) or type(exc).__name__
            sdk.db.write("UPDATE timekeeper_runs SET ended = ?, said = ?, error = ? WHERE id = ?",
                         params=[time.time(), said[:SAID_CHARS], error[:SAID_CHARS], run])
            sdk.db.write("DELETE FROM timekeeper_runs WHERE job = ? AND id NOT IN "
                         "(SELECT id FROM timekeeper_runs WHERE job = ? ORDER BY id DESC LIMIT ?)",
                         params=[job, job, RUNS])
        finally:
            with self._lock:
                self._running.discard(job)
        if error:
            sdk.log.warning(f"timekeeper: {title!r} ran {script} and it failed: {error}")
        if notify:
            text = f"Failed: {error}" if error else (" ".join(said.split()) or f"{script} ran, and returned nothing.")
            sdk.conversations.notify(sdk.agent.main(), {
                "type": "notice", "title": title, "text": cut(text, NOTICE_CHARS), "url": f"/chat?j={job}&r={run}",
                "push": True, "origin": "schedule"})

    def _script(self, sdk, name):
        """The script a job may run, by its name as scripts.list gives it ("label_email.py", "tidy"), from the
        workspace's scripts folder; Failed when there is none, or it cannot run."""
        want = name.replace("\\", "/").strip("/")
        want = want[len("scripts/"):] if want.startswith("scripts/") else want
        want = want[:-len("/main.py")] if want.endswith("/main.py") else want
        stem = want[:-3] if want.endswith(".py") else want
        found = [s for s in sdk.scripts.list() if s["tree"] == "workspace" and s["name"] in (stem, stem + ".py")]
        if not found:
            raise sdk.Failed(f"no script called {name!r} in the workspace's scripts folder; write it there first "
                             f"(scripts/<name>.py, or scripts/<name>/main.py)", "not_found")
        if found[0]["error"]:
            raise sdk.Failed(f"{found[0]['name']} cannot run: {found[0]['error']}", "invalid")
        if "main" not in found[0]["functions"]:
            raise sdk.Failed(f"{found[0]['name']} has no main(sdk) for a run to call", "invalid")
        return found[0]["name"]

    def _pre_approve(self, sdk, script):
        """Ask the person, while they are here, for what the script declares in pre_approve and is not always
        allowed yet: one question for all of it. A sentence for the agent; "" when nothing was missing."""
        found = next((s for s in sdk.scripts.list() if s["tree"] == "workspace" and s["name"] == script), {})
        if not found.get("unapproved"):
            return ""
        try:
            sdk.approvals.pre_approve(found["unapproved"], asked_for=f"the script {script}")
        except sdk.Failed as exc:                # they said no, or it could not be asked (its plugin is not running)
            why = "the person did not allow it" if isinstance(exc, sdk.Denied) else str(exc)
            return (f" What it declares in pre_approve is not allowed yet ({why}), so its runs are refused until the "
                    "person allows it on the Permissions page (/http/permissions).")
        return " The person allowed what it declares in pre_approve."

    def _runs(self, sdk, job):
        """A script job's runs, newest first."""
        return sdk.db.query("SELECT id, started, ended, said, error FROM timekeeper_runs WHERE job = ? "
                            "ORDER BY id DESC", params=[job], max_rows=RUNS)

    # --- the table ---------------------------------------------------------------------------------

    def _by_id(self, sdk, job):
        try:
            rows = sdk.db.query(f"SELECT {COLUMNS} FROM timekeeper_jobs WHERE id = ?", params=[int(job)], max_rows=1)
        except (TypeError, ValueError):
            rows = []
        if not rows:
            raise sdk.Failed("that job is gone", "not_found")
        return rows[0]

    def _delete(self, sdk, job):
        sdk.db.write("DELETE FROM timekeeper_jobs WHERE id = ?", params=[job])
        sdk.db.write("DELETE FROM timekeeper_runs WHERE job = ?", params=[job])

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


def run_state(run):
    """A script run as jobs_list tells it: {state, why, said}, in the words a task's run is told in; a failed run's
    said is its whole error, which why gives cut short."""
    if run["ended"] is None:
        return {"state": "running", "why": "", "said": ""}
    if run["error"]:
        return {"state": "stopped", "why": cut(run["error"], 200), "said": run["error"]}
    return {"state": "stopped", "why": "finished", "said": run["said"]}


def shown(value, printed):
    """What a script run said: what main returned, or, when that is None, what it printed."""
    if value is None:
        return str(printed or "").strip()
    return value.strip() if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def script_path(folder, script):
    """A script's file in the scripts folder: the .py itself, or a folder script's main.py."""
    return posixpath.join(folder, script) if script.endswith(".py") else posixpath.join(folder, script, "main.py")


def script_title(script):
    """A script job's automatic title: the script's name, without .py."""
    return script[:-3] if script.endswith(".py") else script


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
