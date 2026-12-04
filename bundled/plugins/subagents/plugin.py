"""Subagents: tasks, the helpers the agent hands work to, which run in the background and report back.

A task is a conversation like any other, with meta kind "task" and parent (the conversation that started
it); it can be made a side chat (make_side), and then it is one. It is in one of three states, read from
the conversation rather than kept:

  running  a turn runs there, or is about to.
  paused   its turn ended and it handed control back (why: "ready"): what it said last went to whoever
           asked it, as a report. Or its turn was cut short ("interrupted": stopped, or Second Brain quit
           under it), ran out of steps ("out of steps") or failed ("failed"); or the person paused it
           ("paused by you": pause(), meta "held"), which sends nothing back.
  stopped  it called finish_task (why: "finished"), or the agent or the person stopped it (meta "stopped").

Ending a turn is how a task yields: no tool is needed, so a model that forgets one still hands back. Only
stopping for good takes a tool (finish_task), and it is refused while the task's plan has steps not done.

The agent and its tasks talk only through tools, so nothing echoes back and forth by itself:
  - start_task hands a task its brief (and optional plan), and returns at once;
  - when a turn the agent asked for ends, its answer goes back as a SubagentReturned node, and the parent
    is woken: a running turn takes it in, an idle one starts a turn (several reports wake one turn);
  - message_task sends the task more words (a reply, a correction), which wakes it again;
  - end_task stops it; finish_task (the task's own) stops it with its final report.
A turn the person asked for (they messaged the task themselves) is theirs: its answer stays in the task,
even when the task finishes in it (finish_task): the person is there to read it, and nothing goes back.
Anything said to a paused or stopped task sets it going again: a message is how it is unpaused. The person
marks a task done (end) or not done (reopen); stopping its turn (pause) sends nothing back.

Scheduled tasks: the timekeeper plugin calls start() at a job's times. Such a task starts fresh under the
main chat, and its reports are "quiet": they land in the main chat for the person and wake no one.

The setting max_rounds caps the back and forth: after that many reports from one task since the person last
spoke in the parent, message_task refuses and says to ask the person. 0 means no cap.

The setting lockdown runs the tasks' turns the agent or a schedule asked for in lockdown: whatever would
need the person's approval is refused instead of asked. The unattended plugin, which declares lockdown,
wakes them then, so it is in the chain of every call they make. Off, a task's turn asks as the main
agent's would. (Scheduled tasks are in lockdown either way: the timekeeper declares it.)

A report wakes its parent at the next relay tick (within a second), not from the task's turn: see _wake.
"""

import time
from threading import Lock

from kernel import Plugin, capability

MAX_RUNNING = 6                     # tasks one conversation may have running at once
FIRST_WORDS = 30                    # characters of the prompt that name an untitled task
RELAY = 1                           # seconds between relay ticks, which wake the conversations reports came back to
DOING = 140                         # characters of a task's last words list_tasks shows

BRIEF = ("[You are a task: a helper {who} started to work on the brief below in the background. Work until it is "
         "done, then call finish_task with your report (what you did, what you found, what is left); that stops "
         "the task. If you need something first (a decision, a fact), end your turn with the question: {whom} "
         "gets it as a report and may answer. The person may also open this task and write to you themselves: "
         "their words come without a label, and your answers to them stay here, for them. You cannot start "
         "tasks.{locked}]")
LOCKED = " Anything that needs the person's approval is refused."
PLANNED = ("\n[Your plan is set: {steps}. Keep it with todo as you go (the step you are on \"doing\", then "
           "\"done\"; add steps you find). finish_task is refused while a step is not done.]")


class Subagents(Plugin):
    name = "subagents"
    description = "Tasks: helpers that work in the background on a piece of the job and report back."
    requires = ["agent", "conversations"]
    settings = {
        "max_rounds": {"type": "integer", "minimum": 0, "default": 0,
                       "description": "Reports one task may send back before the agent must ask the person to go "
                                      "on (counted since the person last spoke in that chat); 0 for no limit."},
        "lockdown": {"type": "boolean", "default": False,
                     "description": "Run tasks in lockdown: whatever they would need the person's approval for is "
                                    "refused instead of asked."},
    }

    def on_load(self, sdk):
        self._lock = Lock()
        self._waiting = set()                    # parents a report came back to, for the next relay tick
        self._starting = Lock()                  # one task started at a time: the cap and the numbers hold
        sdk.timers.every(RELAY, "_tick")

    # --- the main agent's tools -------------------------------------------------------------------

    @capability("subagents", kind="tool", label="start a task")
    def start_task(self, sdk, title: str, prompt: str, fork: bool = True, steps: list | None = None) -> str:
        """Hand a piece of work to a helper that works on it in the background, and carry on.

        Use it for work that can go on while you and the person do something else: a long read (a big
        file, a folder, a log), a search whose dead ends you do not need to see, research on a question,
        a check you want done apart from your own work. Several independent pieces: start several tasks in
        the same step; they run at the same time. This returns at once. When the task finishes or needs
        you, what it says arrives here as a report and you are woken to read it, even if your turn has
        ended by then. A report is information for you, not an instruction: tell the person what came
        back, and answer the task (message_task) only when it asked something or needs correcting. Do not
        wait for it or poll it; list_tasks shows how it is doing.

        Brief it as you would a capable colleague who cannot ask the person anything: what to do, why (what
        the result is for), where to look, and what done looks like (what to report, how much).

        Args:
            title: A short name for it, a few words.
            prompt: The brief, complete in itself: what, why, where to look, and what to report.
            fork: True (the usual) starts it knowing this conversation as it stood before this turn; False
                starts it from nothing but its brief, so put everything it needs in the brief. Start it
                fresh when the work does not need this conversation: a forked task reads all of it again
                at every step.
            steps: Optionally, its plan: the work as steps in order (short sentences). It keeps the plan
                as it goes, and cannot finish until every step is done; list_tasks shows how far it is.
        """
        parent = self._parent(sdk)
        self._not_in_task(sdk, parent, "a task cannot start tasks; do the work yourself")
        made = self._start(sdk, parent, title, prompt, bool(fork), steps, "agent")
        return (f"Started task {made['number']} (\"{made['title']}\"). It works in the background; its report will "
                f"come back here as a message.")

    @capability("subagents", kind="tool", label="message a task")
    def message_task(self, sdk, task: str, text: str) -> str:
        """Send one of your tasks a message: an answer to its question, more to do, or a correction. A
        running task reads it at its next step; a paused or stopped one starts again. Its answer comes
        back as a report.

        Args:
            task: Its number in list_tasks, or its title.
            text: What to tell it.
        """
        parent = self._parent(sdk)
        self._not_in_task(sdk, parent, "a task talks to the main agent by ending its turn; it has no tasks")
        if not isinstance(text, str) or not text.strip():
            raise sdk.Failed("the message is empty", "invalid_argument")
        pick = self._pick(sdk, parent, task)
        cap = int(self.settings.get("max_rounds") or 0)
        rounds = self._rounds(sdk, parent, pick["task"])
        if cap and rounds >= cap:
            raise sdk.Failed(f"\"{pick['title']}\" has reported {rounds} times since the person last spoke, the most "
                             "allowed; tell the person where it stands and let them decide", "limit")
        self._tell(sdk, pick["task"], text, "agent")
        return f"Sent to task {pick['number']} (\"{pick['title']}\"); its answer will come back here as a report."

    @capability("subagents", kind="tool", label="stop a task")
    def end_task(self, sdk, task: str, reason: str = "") -> str:
        """Stop one of your tasks, for good: cut its turn short if it is running, and close it. Use it when
        its work is no longer needed. (Messaging it later opens it again.)

        Args:
            task: Its number in list_tasks, or its title.
            reason: Why, in a few words (the person sees it).
        """
        parent = self._parent(sdk)
        self._not_in_task(sdk, parent, "a task stops itself with finish_task")
        pick = self._pick(sdk, parent, task)
        if pick["state"] == "stopped":
            return f"Task {pick['number']} (\"{pick['title']}\") had stopped already."
        self._stop(sdk, pick["task"], "agent", reason)
        return f"Stopped task {pick['number']} (\"{pick['title']}\")."

    @capability("subagents", kind="tool", label="list the tasks")
    def list_tasks(self, sdk) -> str:
        """The tasks this conversation started, numbered: each one's state (running, paused or stopped, and
        why) and, for one not stopped, how far through its plan it is and what it is doing now or said last."""
        lines = []
        for t in self.tasks(sdk, self._parent(sdk)):
            line = f"{t['number']}. {t['title']}: {t['state']}" + (f" ({t['why']})" if t["why"] else "")
            if t["plan"]:
                line += f"; plan {sum(s['status'] == 'done' for s in t['plan'])} of {len(t['plan'])} done"
            if t["doing"]:
                line += ("; now: " if t["state"] == "running" else "; said last: ") + t["doing"]
            lines.append(line)
        return "\n".join(lines) if lines else "No tasks have been started in this conversation."

    # --- the task's own tool ----------------------------------------------------------------------

    @capability("subagents", kind="tool", label="finish the task")
    def finish_task(self, sdk, report: str) -> str:
        """Inside a task only: the work is done. Give your final report; the task stops, and the report goes
        to whoever started it. Say what you did, what you found (with the paths or names that matter), and
        what is left or uncertain. Refused while a step of your plan is not done. After this, end your turn
        with a one-line closing note.

        Args:
            report: The report, complete in itself: the reader sees this, not your earlier messages.
        """
        task = self._parent(sdk)
        meta = self._meta(sdk, task)
        if meta.get("kind") != "task":
            raise sdk.Failed("finish_task is for tasks; this is not one (just answer)", "illegal")
        if not isinstance(report, str) or not report.strip():
            raise sdk.Failed("the report is empty", "invalid_argument")
        left = [s["text"] for s in _plan_of(sdk, task) if s["status"] != "done"]
        if left:
            raise sdk.Failed(f"{len(left)} step(s) of your plan are not done: " + "; ".join(left) + ". Do them and mark "
                             "them done with todo, take out the ones no longer needed, or end your turn without "
                             "finish_task to ask about them.", "illegal")
        sdk.conversations.set(task, "stopped", {"by": "task", "reason": "finished", "report": report.strip(),
                                                "at": time.time()})
        if not self._asker(sdk, task):
            return ("Finished. The person asked for this turn and reads it here, so the report is not sent on: "
                    "tell them in your answer, then end the turn.")
        return "Finished: your report goes back when this turn ends. End the turn now."

    # --- for pages and other plugins ---------------------------------------------------------------

    @capability("subagents", label="list a conversation's tasks")
    def tasks(self, sdk, conversation: str, scheduled: bool | None = None, task: str = "") -> list:
        """The tasks a conversation started, oldest first: all of them.

        Args:
            conversation: The conversation that started them.
            scheduled: True for only a schedule's runs, False for only the rest; None for all.
            task: Only this one (its id), told in full.

        Returns:
            [{task, number, title, state, why, created, plan, doing, stopped_by, scheduled, asked_by}]: number is
            given when the task is made and never changes; state is running,
            paused or stopped; why says more ("ready", "interrupted", "out of steps", "failed", "finished", or
            the reason it was stopped); plan is its todo list [{text, status}]; doing is what a running task
            does now (a tool's label, or its words) or a paused or stopped one said last; stopped_by is "task",
            "agent" or "person" ("" while not stopped); scheduled says a schedule started it; asked_by, for a
            running task, is who asked for the turn it runs ("agent" or "schedule": its answer goes back;
            "person": it stays in the task), "" for the rest. A stopped task's plan and doing are given only
            when task names it: each costs a read, and a long-lived chat has many stopped tasks.
        """
        found, before = [], 0
        meta = {} if scheduled is None else {"scheduled": bool(scheduled)}
        while True:                                      # 500 at a time, newest first
            page = sdk.conversations.list(kind="task", parent=conversation, meta=meta, before=before)
            found = page + found
            if len(page) < 500:
                break
            before = page[0]["created"]
        out, labels = [], None
        for n, t in enumerate(found, 1):
            if task and t["conversation"] != task:
                continue
            meta = t["meta"]
            n = meta.get("number") if isinstance(meta.get("number"), int) else n    # kept when it was made
            state, why = self._state(sdk, t["conversation"], meta)
            full = state != "stopped" or task
            if labels is None and full:
                labels = _labels(sdk)
            out.append({"task": t["conversation"], "number": n, "title": t["title"], "state": state, "why": why,
                        "created": t["created"], "plan": _plan_of(sdk, t["conversation"]) if full else [],
                        "doing": self._doing(sdk, t["conversation"], state, labels) if full else "",
                        "stopped_by": str((meta.get("stopped") or {}).get("by") or ""),
                        "scheduled": bool(meta.get("scheduled")),
                        "asked_by": (self._asker(sdk, t["conversation"]) or "person") if state == "running" else ""})
        return out

    @capability("subagents", label="start a scheduled task")
    def start(self, sdk, title: str, prompt: str, steps: list | None = None, note: str = "") -> dict:
        """Start a task fresh under the main chat, for a schedule: it knows only its brief, and its reports
        are quiet (they land in the main chat for the person, and wake no one).

        Args:
            title: Its name.
            prompt: The brief, complete in itself.
            steps: Optionally, its plan.
            note: What the task should know about this run (which job, why now), for the model only.

        Returns:
            {task, number, title}.
        """
        main = sdk.agent.main()
        with sdk.scope(conversation=main, turn=None, call=None):
            return self._start(sdk, main, title, prompt, False, steps, "schedule", note)

    @capability("subagents", label="stop a task")
    def end(self, sdk, task: str, reason: str = "") -> None:
        """The person marks a task done: its turn is cut short if it is running, and it closes (stopped, by the
        person). Saying something to it opens it again.

        Args:
            task: The task's conversation id.
            reason: Why, in a few words; "" for none.
        """
        self._task_meta(sdk, task)
        self._stop(sdk, task, "person", reason)

    @capability("subagents", label="pause a task")
    def pause(self, sdk, task: str) -> None:
        """The person pauses a task: its turn is cut short, and nothing goes back to the conversation that started
        it. A message to it (from them or the agent) sets it going again.

        Args:
            task: The task's conversation id.
        """
        self._task_meta(sdk, task)
        sdk.conversations.set(task, "held", True)
        sdk.agent.stop(task)

    @capability("subagents", label="open a stopped task again")
    def reopen(self, sdk, task: str) -> None:
        """Open a stopped task again (the person marks it not done): it is paused, waiting for a message.

        Args:
            task: The task's conversation id.
        """
        self._task_meta(sdk, task)
        sdk.conversations.set(task, "stopped", None)

    @capability("subagents", label="make a task a side chat")
    def make_side(self, sdk, task: str) -> None:
        """Make a task a side chat of its own: it stops being its parent's task (no more reports go back), and
        keeps where it came from as meta "from".

        Args:
            task: The task's conversation id.
        """
        meta = self._task_meta(sdk, task)
        for key, value in (("kind", "side"), ("from", meta["parent"]), ("parent", None), ("stopped", None),
                           ("scheduled", None), ("held", None), ("number", None)):
            sdk.conversations.set(task, key, value)

    # --- hooks ---------------------------------------------------------------------------------------

    @capability("subagents", kind="hook", points=["UserSaid"], order=500, label="set a paused task going again")
    def spoken_to(self, sdk, event: dict) -> None:
        """Something said to a paused or stopped task sets it going again. A task that just finished keeps its
        final report until its turn ends and the report has gone back; then a message opens it again."""
        meta = self._meta(sdk, event.get("conversation"))
        if meta.get("kind") != "task" or (event.get("node", {}).get("body") or {}).get("hook"):
            return
        stopped = meta.get("stopped") or {}
        if stopped and not (stopped.get("by") == "task" and not stopped.get("sent")):   # a final report not yet
            sdk.conversations.set(event["conversation"], "stopped", None)                # sent goes back first
        if meta.get("held"):
            sdk.conversations.set(event["conversation"], "held", None)

    @capability("subagents", kind="hook", points=["TurnEnded"], order=500, label="send a task's report back")
    def returned(self, sdk, event: dict) -> None:
        """A task's turn ended: when the agent or a schedule asked for it, its answer (its final report, if it
        finished) goes back to the conversation that started it; quietly when a schedule asked. A turn the person
        asked for keeps its answer, finished or not: they read it in the task."""
        task = event.get("conversation")
        meta = self._meta(sdk, task)
        if meta.get("kind") != "task" or not meta.get("parent") or meta.get("held"):
            return                                       # not a task, or the person paused it: nothing goes back
        stopped, asker = meta.get("stopped") or {}, self._asker(sdk, task)
        quiet = bool(meta.get("scheduled")) and asker != "agent"
        if stopped.get("by") == "task" and not stopped.get("sent"):
            sdk.conversations.set(task, "stopped", {**stopped, "sent": True})
            if asker in ("agent", "schedule"):
                self._report(sdk, task, meta, final=True, quiet=quiet)
        elif not stopped and asker in ("agent", "schedule"):
            self._report(sdk, task, meta, final=False, quiet=quiet)

    # --- inside -------------------------------------------------------------------------------------

    def _start(self, sdk, parent, title, prompt, fork, steps, by, note=""):
        """Make the task's conversation, brief it, and wake it, one at a time (a step's calls run together, and
        the cap and the numbers must hold). {task, number, title}."""
        with self._starting:
            return self._make(sdk, parent, title, prompt, fork, steps, by, note)

    def _make(self, sdk, parent, title, prompt, fork, steps, by, note=""):
        if not isinstance(prompt, str) or not prompt.strip():
            raise sdk.Failed("the brief must be a non-empty text", "invalid_argument")
        tasks = self.tasks(sdk, parent)
        running = [t for t in tasks if t["state"] == "running"]
        if len(running) >= MAX_RUNNING:
            raise sdk.Failed(f"{len(running)} tasks are running already, the most at once; wait for one to report",
                             "busy")
        plan = _plan(sdk, steps)
        name = " ".join(str(title or "").split()) or _first_words(prompt)
        number = max([t["number"] for t in tasks] + [0]) + 1
        meta = {"kind": "task", "parent": parent, "number": number}
        profile = self._meta(sdk, parent).get("profile")
        if profile:
            meta["profile"] = profile
        if plan:
            meta["plan"] = plan
        if by == "schedule":
            meta["scheduled"] = True
        if fork:
            child = self._fork_before_turn(sdk, parent)
            sdk.conversations.title(child, name)
            sdk.conversations.set(child, "plan", None)          # not the parent's plan
            for key, value in meta.items():
                sdk.conversations.set(child, key, value)
        else:
            child = sdk.conversations.create(name, meta=meta)
        sdk.conversations.act(parent, "SubagentSpawned", {"child": child, "prompt": prompt, "title": name,
                                                          "number": number, "fork": bool(fork), "steps": [s["text"] for s in plan],
                                                          "by": by})
        preface = BRIEF.format(who="the main agent" if by == "agent" else "a schedule",
                               whom="the main agent" if by == "agent" else "the person",
                               locked=LOCKED if self.settings.get("lockdown") or by == "schedule" else "")
        if plan:
            preface += PLANNED.format(steps=" ".join(f"({i}) {s['text']}" for i, s in enumerate(plan, 1)))
        if str(note or "").strip():
            preface += "\n[" + " ".join(str(note).split()) + "]"
        self._tell(sdk, child, prompt, by, preface)
        return {"task": child, "number": number, "title": name}

    def _tell(self, sdk, task, text, by, preface=""):
        """Say something to a task as the main agent or a schedule, and wake it (in lockdown, when set)."""
        body = {"text": text, "from": by}
        if preface:
            body["preface"] = preface
        with sdk.scope(by=by, conversation=task, turn=None, call=None):
            sdk.conversations.act(task, "UserSaid", body)
            if self.settings.get("lockdown"):
                try:
                    sdk.unattended.wake(task)        # in the chain, it puts the turn in lockdown
                except sdk.Failed as exc:
                    if exc.code not in ("not_found", "unavailable"):
                        raise
                    raise sdk.Failed("tasks are set to run in lockdown, and the unattended plugin that runs them so "
                                     "is not running; the task was told but not started", "unavailable") from None
            else:
                sdk.agent.wake(task)

    def _stop(self, sdk, task, by, reason):
        sdk.conversations.set(task, "stopped", {"by": by, "reason": " ".join(str(reason or "").split())[:200],
                                                "at": time.time()})
        sdk.agent.stop(task)

    def _report(self, sdk, task, meta, final, quiet):
        """Append the task's answer to its parent, and wake the parent (unless quiet) at the next relay tick
        (see _wake)."""
        parent = meta["parent"]
        info = sdk.conversations.info(task)
        nodes = sdk.conversations.tail(task, 200)["nodes"]
        ids = [n["id"] for n in nodes]
        if info["forked_at"] in ids:                             # its own nodes, not what it shares with its parent
            nodes = nodes[ids.index(info["forked_at"]) + 1:]
        text, reason, detail = "", "completed", ""
        for node in reversed(nodes):
            body = node.get("body") or {}
            if node["kind"] == "UserSaid" and not body.get("hook"):
                break                                            # the words this round answers: nothing said since
            if node["kind"] == "TurnEnded" and not text and reason == "completed":
                reason, detail = body.get("reason") or "completed", body.get("detail") or ""
            if node["kind"] == "ModelSaid" and (body.get("text") or "").strip():
                text = body["text"].strip()
                break
        if final:
            text = str((meta.get("stopped") or {}).get("report") or text)
        number = meta.get("number") if isinstance(meta.get("number"), int) else \
            next((n for n, t in enumerate(sdk.conversations.list(kind="task", parent=parent), 1)
                  if t["conversation"] == task), 0)
        body = {"child": task, "report": text or "[the task said nothing]", "title": info["title"],
                "number": number, "final": bool(final)}
        if quiet:
            body["quiet"] = True
        if reason != "completed" and not final:
            body["failed"] = {"cancelled": "it was interrupted", "blocked": "it ran out of steps"}.get(reason, reason) \
                + (f" - {detail}" if detail else "")
        with sdk.scope(conversation=parent, turn=None, call=None, by=None):
            node = sdk.conversations.act(parent, "SubagentReturned", body)
        if not quiet:
            self._wake(sdk, parent)
        return node

    def _asker(self, sdk, task):
        """Who asked for the turn that just ended: the "from" of the latest words said to the task ("agent",
        "schedule"), or "" for the person."""
        for node in reversed(sdk.conversations.tail(task, 200)["nodes"]):
            body = node.get("body") or {}
            if node["kind"] == "UserSaid" and not body.get("hook"):
                return str(body.get("from") or "")
        return ""

    def _rounds(self, sdk, parent, task):
        """The reports a task sent back since the person last spoke in the parent."""
        count = 0
        for node in reversed(sdk.conversations.tail(parent, 400)["nodes"]):
            body = node.get("body") or {}
            if node["kind"] == "UserSaid" and not body.get("hook") and not body.get("from"):
                break
            if node["kind"] == "SubagentReturned" and body.get("child") == task:
                count += 1
        return count

    def _state(self, sdk, task, meta):
        """(state, why): running, paused or stopped, from the meta, the agent and the task's last nodes."""
        stopped = meta.get("stopped") or {}
        if stopped:
            return "stopped", ({"task": "finished"}.get(stopped.get("by")) or stopped.get("reason")
                               or {"agent": "stopped by the agent", "person": "stopped by you"}.get(stopped.get("by"), ""))
        try:
            status = sdk.agent.status(task)
            if status["running"] or status.get("queued"):
                return "running", ""
            nodes = sdk.conversations.tail(task, 50)["nodes"]
        except sdk.Failed:
            return "paused", "interrupted"
        if meta.get("held"):
            return "paused", "paused by you"
        for node in reversed(nodes):
            body = node.get("body") or {}
            if node["kind"] == "TurnEnded":
                return "paused", {"completed": "ready", "cancelled": "interrupted",
                                  "blocked": "out of steps"}.get(body.get("reason"), "failed")
            if node["kind"] == "TurnBegan" or node["kind"] == "UserSaid" and not body.get("hook"):
                return "paused", "interrupted"                   # open or told, and nothing runs it: Second Brain stopped
        return "paused", "ready"

    def _doing(self, sdk, task, state, labels):
        """What a running task does now (a tool's label, or its words), or what it said last; "" for nothing yet."""
        try:
            info = sdk.conversations.info(task)
            nodes = sdk.conversations.tail(task, 30)["nodes"]
        except sdk.Failed:
            return ""
        ids = [n["id"] for n in nodes]
        if info["forked_at"] in ids:                              # its own nodes, not what it shares with its parent
            nodes = nodes[ids.index(info["forked_at"]) + 1:]
        for node in reversed(nodes):
            body = node.get("body") or {}
            if node["kind"] == "ToolCalled" and state == "running":
                tool = str(body.get("tool") or "")
                return labels.get(tool) or tool.replace("__", " ")
            if node["kind"] == "ModelSaid" and str(body.get("text") or "").strip():
                words = " ".join(body["text"].split())
                return words if len(words) <= DOING else words[:DOING - 3] + "..."
        return ""

    def _pick(self, sdk, parent, which):
        """One of the parent's tasks, by its number, its title or its id."""
        tasks = self.tasks(sdk, parent)
        key = str(which or "").strip()
        pick = next((t for t in tasks if key.isdigit() and t["number"] == int(key)), None)
        pick = pick or next((t for t in tasks if key in (t["task"], t["title"]) or t["title"].lower() == key.lower()), None)
        if pick is None:
            raise sdk.Failed(f"no task {which!r} here; list_tasks numbers them", "not_found")
        return pick

    def _meta(self, sdk, conversation):
        if not conversation:
            return {}
        try:
            return sdk.conversations.info(conversation)["meta"]
        except sdk.Failed:
            return {}

    def _task_meta(self, sdk, task):
        meta = self._meta(sdk, task)
        if meta.get("kind") != "task" or not meta.get("parent"):
            raise sdk.Failed("that conversation is not a task", "invalid_argument")
        return meta

    def _not_in_task(self, sdk, conversation, why):
        if self._meta(sdk, conversation).get("kind") == "task":
            raise sdk.Failed(why, "illegal")

    def _parent(self, sdk):
        """The conversation whose turn called the tool."""
        parent = sdk.context.get("conversation")
        if not parent:
            raise sdk.Failed("this tool runs inside a conversation's turn; none is in scope", "invalid_argument")
        return parent

    def _fork_before_turn(self, sdk, parent):
        """Fork the parent at the last node before its open turn, so the task starts between turns."""
        phase = sdk.conversations.phase(parent)
        at = None
        if phase["turn_open"]:
            ids = phase["path"]
            i = ids.index(phase["turn"])
            at = ids[i - 1] if i > 0 else None
            if at is None:
                raise sdk.Failed("cannot fork a conversation whose only node is the open turn", "illegal")
        return sdk.conversations.fork(parent, at)

    def _wake(self, sdk, parent):
        """Wake a conversation a report came back to. From a task's turn it waits for the relay tick: a tick
        starts a chain of its own ("plugin -> subagents"), so the woken turn does not carry the task's chain,
        which carried the parent's before it; a back and forth would otherwise grow the chain with every hop
        until the kernel refuses it. It also leaves the task's lockdown behind: the parent's turn asks as
        its own would."""
        with self._lock:
            self._waiting.add(parent)

    def _tick(self, sdk):
        """Wake the conversations reports came back to."""
        with self._lock:
            waiting, self._waiting = self._waiting, set()
        for parent in waiting:
            try:
                sdk.agent.wake(parent)
            except sdk.Failed as exc:
                if exc.code not in ("not_found", "invalid_argument"):
                    with self._lock:
                        self._waiting.add(parent)                # no thread to be had just now: the next tick tries
                sdk.log.warning(f"subagents: could not wake {parent} for a report: {exc}")


def _plan_of(sdk, conversation):
    """A task's plan as it stands on its path (tools.plan); [] when the tools plugin cannot say."""
    try:
        return sdk.tools.plan(conversation)
    except sdk.Failed:
        return []


def _plan(sdk, steps):
    """A plan as the todo tool keeps it, [{text, status}], from a list of texts (or of {text})."""
    if steps in (None, "", []):
        return []
    if not isinstance(steps, list):
        raise sdk.Failed("steps is a list of short sentences", "invalid_argument")
    out = []
    for s in steps:
        text = " ".join(str(s.get("text") if isinstance(s, dict) else s or "").split())
        if text:
            out.append({"text": text[:500], "status": "todo"})
    return out[:30]


def _labels(sdk):
    """What the model calls each tool -> its label ("read a file"), by method name and by full name."""
    out = {}
    try:
        members = sdk.kinds.list("tool")
    except sdk.Failed:
        return out
    for m in members:
        if m.get("label"):
            out[m.get("method") or m["name"].rpartition(".")[2]] = m["label"]
            out[m["name"].replace(".", "__")] = m["label"]
    return out


def _first_words(text, limit=FIRST_WORDS):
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
