"""Subagents: the tools that hand work to helpers - one (spawn_subagent) or several at once (delegate).

Its own plugin so that one rule holds for everything a helper does: it declares
lockdown = True, and this plugin is in the chain of every call the child's turn makes, so whatever
would need the person's approval there is refused instead of asked (what the person has always
allowed still runs). Nobody is watching a helper; its parent's tool is waiting for its report.

delegate runs its helpers on threads of this plugin (sdk.threading). Each thread runs on the
calling tool's chain, so the helpers' calls carry the same chain (person -> agent ->
subagents) as spawn_subagent's do, not a chain of their own. While they run, the parent's
turn is watched: stopping it stops the helpers.
"""

from threading import Lock

from secondbrain import Plugin, capability

MAX_TASKS = 6
REPORT_ENDING = "Finish with a short report: what you found or did, how you checked it, and what you are unsure of."
WATCH_EVERY = 0.2                   # seconds between looks at whether the parent's turn was stopped


class Subagents(Plugin):
    name = "subagents"
    description = "Hands tasks to helpers (subagents) that work on their own and report back: one, or several at once."
    requires = ["agent", "conversations"]
    lockdown = True
    timeout = 1800                  # one call may run 30 minutes: helpers doing real research take minutes, not 300 s

    def on_load(self, sdk):
        self._lock = Lock()

    @capability("subagents", kind="tool", label="spawn a subagent")
    def spawn_subagent(self, sdk, prompt: str, title: str = "") -> str:
        """Hand one task to a helper that has read this conversation so far, and wait for its report.

        Use it to take a self-contained piece of work off your hands: a long read (a big file, a
        folder, a log), a search whose dead ends you do not need to see, a check you want done
        apart from your own work. The helper works in a fork of this conversation: it knows
        everything said before this turn (not this turn's own steps), runs one full turn on the
        prompt, and its final answer comes back as this tool's result. For several independent
        pieces at once, use delegate instead: they run in parallel.

        Brief it as you would a capable colleague who cannot ask you anything: what to do, why
        (what the result is for), where to look (files, folders, names), and what done looks like
        (what to report, how much). It cannot ask the person questions; anything it tries that
        needs approval is refused, so it can read, search and run safe commands, but not, for
        example, write outside the workspace.

        Args:
            prompt: The task, complete in itself: what, why, where to look, and what to report.
            title: A short name for the helper's conversation; "" names it "Subagent: " and the prompt's first words.
        """
        parent = self._parent(sdk)
        if not isinstance(prompt, str) or not prompt.strip():
            raise sdk.Failed("the prompt must be a non-empty text", "invalid_argument")
        job = {"brief": prompt, "prompt": prompt, "title": title.strip() if isinstance(title, str) else "",
               "fresh": False}
        self._start(sdk, parent, job)
        self._run_all(sdk, parent, [job])
        report = job["report"]
        if job["failed"]:
            report = (report + "\n" if report else "") + f"[the subagent's turn ended: {job['failed']}]"
        return report or "[the subagent answered nothing]"

    @capability("subagents", kind="tool", label="delegate tasks to helpers")
    def delegate(self, sdk, tasks: list) -> str:
        """Hand several independent tasks to helpers that work at the same time, and wait for all their reports.

        Delegate when the work splits into parts that do not depend on each other: researching
        several questions, reading several long files or folders, trying a few approaches, or
        checking a piece of work from different sides. The helpers run in parallel, so this is
        faster than doing the parts one after another, and their dead ends stay out of this
        conversation; only their reports come back. Do not delegate a part you need to see or steer
        as it happens, a small step you could do in one tool call, or parts that must run in order
        (do those yourself, or delegate them in later calls).

        A good brief names what to do, why (what the answer is for), where to look (files, folders,
        names, what is already known) and what done looks like (what to report, in how much
        detail). Each helper knows only what its brief and, unless fresh, this conversation tell
        it; it cannot ask you or the person anything. Anything that would need the person's
        approval is refused, so helpers can read, search and run safe commands, but not, for
        example, write outside the workspace or reach a new site. Every brief gets this ending:
        "Finish with a short report: what you found or did, how you checked it, and what you are
        unsure of." Helpers cannot delegate further.

        Returns a numbered list of the reports under their titles, saying which helpers failed and
        why; a failed helper does not stop the others. Read the reports critically: a helper can be
        wrong, so check what matters before you rely on it.

        Args:
            tasks: One to six tasks, each an object {"task": the brief, "title": a short name for
                it (optional; "" names it after the brief's first words), "fresh": false (optional;
                true starts the helper from nothing but its brief, instead of from a copy of this
                conversation so far - use it when the conversation would only distract, and then
                put everything it needs in the brief)}.
        """
        parent = self._parent(sdk)
        if sdk.context.get("subagent"):
            raise sdk.Failed("a helper cannot delegate further; do the work yourself", "illegal")
        jobs = _jobs(sdk, tasks)
        for job in jobs:
            try:
                self._start(sdk, parent, job)
            except (sdk.Failed, sdk.Denied) as exc:
                job["report"], job["failed"] = "", f"it could not be started: {exc}"
        self._run_all(sdk, parent, [j for j in jobs if "child" in j])
        return _gather(jobs)

    # --- the work both tools share -------------------------------------------------------------

    def _parent(self, sdk):
        """The conversation whose turn called the tool."""
        parent = sdk.context.get("conversation")
        if not parent:
            raise sdk.Failed("this tool runs inside a conversation's turn; none is in scope", "invalid_argument")
        return parent

    def _start(self, sdk, parent, job):
        """Make the helper's conversation (a fork, or a fresh one), name it, and note it on the parent."""
        name = job["title"] or ("Subagent: " + _first_words(job["brief"]))
        if job["fresh"]:
            child = sdk.conversations.create(name)
        else:
            child = self._fork_before_turn(sdk, parent)
            sdk.conversations.title(child, name)
        body = {"child": child, "prompt": job["prompt"]}
        if job.get("delegated"):
            body.update({"title": job["title"] or _first_words(job["brief"]), "fresh": job["fresh"]})
        sdk.conversations.act(parent, "SubagentSpawned", body)
        job["child"] = child

    def _run_all(self, sdk, parent, jobs):
        """Run the helpers' turns, each on a thread of its own; stop them if the parent's turn is stopped."""
        ids, threaded = [], []
        for job in jobs:
            try:
                ids.append(sdk.threading.start("_run_job", {"parent": parent, "job": job}))
                threaded.append(job)
            except sdk.Failed:                          # no thread to be had: this helper runs here, before the wait
                job.update(self._run_job(sdk, parent, job))
        stopped, done = False, None
        while done is None:
            done = sdk.threading.join(ids, WATCH_EVERY)
            if done is None and not stopped and _stopping(sdk, parent):
                stopped = True
                for job in jobs:
                    try:
                        sdk.agent.stop(job["child"])
                    except (sdk.Failed, sdk.Denied):
                        pass
        for job, result in zip(threaded, done):
            job.update(result)

    def _run_job(self, sdk, parent, job):
        """One helper, on its thread: its turn, then SubagentReturned on the parent. Never raises."""
        try:
            job["report"], job["failed"] = self._run_child(sdk, job["child"], job["prompt"])
        except (sdk.Failed, sdk.Denied) as exc:
            job["report"], job["failed"] = "", str(exc)
        except Exception as exc:  # noqa: BLE001 - one helper's crash is its report, not the others' end
            job["report"], job["failed"] = "", f"{type(exc).__name__}: {exc}"
        body = {"child": job["child"], "report": job["report"]}
        if job.get("delegated") and job["failed"]:
            body["failed"] = job["failed"]
        try:
            with self._lock:
                sdk.conversations.act(parent, "SubagentReturned", body)
        except (sdk.Failed, sdk.Denied) as exc:
            sdk.log.warning(f"could not note the helper's return on the parent: {exc}")
        return {"report": job["report"], "failed": job["failed"]}

    def _fork_before_turn(self, sdk, parent):
        """Fork the parent at the last node before its open turn, so the child starts between turns."""
        phase = sdk.conversations.phase(parent)
        at = None
        if phase["turn_open"]:
            ids = phase["path"]
            i = ids.index(phase["turn"])
            at = ids[i - 1] if i > 0 else None
            if at is None:
                raise sdk.Failed("cannot fork a conversation whose only node is the open turn", "illegal")
        return sdk.conversations.fork(parent, at)

    def _run_child(self, sdk, child, prompt):
        """The child's turn, to completion: (its final text, "" or why it did not complete)."""
        with sdk.scope(by="agent", conversation=child, turn=None, subagent=True):
            sdk.conversations.act(child, "UserSaid", {"text": prompt})
            text, reason, detail = [], "error", "no done event"
            for event in sdk.agent.turn(child):
                if event.get("type") == "text":
                    text.append(str(event.get("delta") or ""))
                elif event.get("type") == "node" and event["node"].get("kind") == "ModelSaid":
                    text = [event["node"]["body"]["text"]]
                elif event.get("type") == "done":
                    reason, detail = event.get("reason"), event.get("detail") or ""
        report = "".join(text).strip()
        if reason == "completed":
            return report, ""
        if reason == "cancelled":
            return report, "stopped (the turn that asked for it was stopped)"
        return report, f"{reason}" + (f" - {detail}" if detail else "")


def _jobs(sdk, tasks):
    """The tasks, checked and made into jobs; sdk.Failed naming the first thing wrong."""
    if isinstance(tasks, (str, dict)):
        tasks = [tasks]
    if not isinstance(tasks, list) or not tasks:
        raise sdk.Failed('tasks must be a list of one to six objects like {"task": "...", "title": "..."}',
                         "invalid_argument")
    if len(tasks) > MAX_TASKS:
        raise sdk.Failed(f"at most {MAX_TASKS} tasks at once; you gave {len(tasks)}. Merge some, or delegate the rest "
                         "after these report", "invalid_argument")
    jobs = []
    for n, task in enumerate(tasks, 1):
        if isinstance(task, str):
            task = {"task": task}
        if not isinstance(task, dict):
            raise sdk.Failed(f'task {n} must be an object like {{"task": "..."}}', "invalid_argument")
        unknown = sorted(set(task) - {"task", "title", "fresh"})
        if unknown:
            raise sdk.Failed(f"task {n} has {unknown[0]!r}; a task has only task, title and fresh", "invalid_argument")
        brief, title, fresh = task.get("task"), task.get("title") or "", task.get("fresh", False)
        if not isinstance(brief, str) or not brief.strip():
            raise sdk.Failed(f'task {n} needs "task": its brief, a non-empty text', "invalid_argument")
        if not isinstance(title, str):
            raise sdk.Failed(f'task {n}: "title" must be a text', "invalid_argument")
        if not isinstance(fresh, bool):
            raise sdk.Failed(f'task {n}: "fresh" must be true or false', "invalid_argument")
        jobs.append({"brief": brief.strip(), "prompt": brief.strip() + "\n\n" + REPORT_ENDING,
                     "title": " ".join(title.split()), "fresh": fresh, "delegated": True})
    return jobs


def _gather(jobs):
    """The tool's answer: a line on how it went, then each report under its number and title."""
    failed = [(n, j) for n, j in enumerate(jobs, 1) if j["failed"]]
    done = len(jobs) - len(failed)
    head = f"{len(jobs)} helper{'s' if len(jobs) != 1 else ''}: {done} finished"
    if failed:
        head += f", {len(failed)} failed (" + ", ".join(str(n) for n, _ in failed) + ")"
    parts = [head + "."]
    for n, job in enumerate(jobs, 1):
        title = job["title"] or _first_words(job["brief"], 50)
        line = f"## {n}. {title}"
        if job["failed"]:
            line += f" - FAILED: {job['failed']}"
        body = job["report"] or ("[no report]" if job["failed"] else "[the helper answered nothing]")
        if job["failed"] and job["report"]:
            body = "What it said before it ended:\n" + body
        parts.append(line + "\n" + body)
    return "\n\n".join(parts)


def _stopping(sdk, parent):
    """Whether the parent's turn was asked to stop."""
    try:
        return bool(sdk.agent.status(parent).get("stopping"))
    except (sdk.Failed, sdk.Denied):
        return False


def _first_words(text, limit=30):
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
