"""The agent: the loop that turns a conversation's transcript into a model call, its tool calls into
actions, and its answer into a reply — one step at a time, through conversations.act.

The loop keeps nothing in memory but the step it is in: every message it sends the model is
read back from the conversation, and every outcome is a node. Cancel (stop) is a flag checked
between steps and between tools; a turn is never left open (TurnEnded always lands).

The prompt comes from the prompt plugin: its system text is the system message at every step,
and its context text (the date, the approval mode...) lands as a ContextNoted node when it changes.

Who runs the turns: turn() is a stream its reader drives, and stops when the reader lets go. say()
and wake() drive turns on a thread of the agent's instead, which outlives the call: say() appends
the person's words and wakes the conversation; wake() runs turns there until nothing in it is left
unanswered (the person's words, or a task's report, after the last answer). Words that arrive while a
turn runs are taken in by that turn. A woken turn runs on the chain of whoever woke it: the person's
may ask them; one a task's report woke has the subagents plugin in its chain, so it is unattended.

The main chat is the conversation whose meta kind is "main" (main() makes it); a conversation's
meta "profile" is the llm profile its turns use.

Kind defined here:
  tool   Any capability method the model may call. Its docstring and Args: become the schema;
         meta: exclusive (run alone, never alongside another tool), prompt (static text added to
         the system prompt), schema (a JSON schema of its own, when the annotations cannot say).
  toolbox  Tools known only at run time (an MCP server's). A member called with no arguments answers
           [{name, description, parameters}]; called with {name, args} it runs that tool. Its tools
           join the list each step under their own names; a fixed tool keeps a name both offer.
"""

import base64
import secrets
import time
from threading import Lock

from kernel import Plugin, capability, when_closed

from . import chat, compose

SEND_BACKS = 3                                 # how often turn_ending may send the model back in one turn
PART = 2 * 1024 * 1024                         # bytes of an attachment in one call (as base64 it fits a request)
UPLOAD_LIFE = 3600                             # seconds an unfinished attachment's scratch file is kept
UPLOADS = "uploads"                            # the workspace folder attachments land in


class Agent(Plugin):
    name = "agent"
    description = "Runs a conversation's turns: model call, tool calls, hooks, until the model answers in text."
    requires = ["conversations", "llm", "prompt"]
    settings = {
        "max_steps": {"type": "integer", "minimum": 1, "default": 25,
                      "description": "Model calls a turn may make before it ends as 'blocked'."},
        "context_limit": {"type": "integer", "minimum": 1, "default": 60000,
                          "description": "Rough token count (characters / 4) above which the oldest half of the "
                                         "transcript is compacted into a summary before the model is called. "
                                         "A model that reads less is compacted for at three quarters of its size."},
    }
    kinds = {
        "tool": {
            "description": "A function the model may call. Any parameters; describe each under Args:. "
                           "Return a JSON value, or {text, attachments}. Raise Failed to fail.",
            "meta": {"exclusive": False, "prompt": "", "schema": None},
        },
        "toolbox": {
            "description": "Tools known only at run time (an MCP server's): def x(self, sdk, name='', args=None). "
                           "Called with no arguments it answers [{name, description, parameters}]; called with "
                           "{name, args} it runs that tool and returns its result. Raise Failed to fail.",
        },
    }

    def on_load(self, sdk):
        self._lock = Lock()
        self._turns = {}                         # conversation -> {"stop", "step", "turn": node id, "profile"}
        self._driving = set()                    # conversations a thread of ours is running turns on (wake)
        self._wanted = set()                     # woken while a turn ran there: look again when it ends
        self._main = Lock()                      # one maker of the main chat at a time
        self._uploads = {}                       # token -> {"temp", "name", "at"}: attachments still arriving

    # --- the turn ---------------------------------------------------------------------------

    @capability("agent", label="run one turn of a conversation")
    def turn(self, sdk, conversation: str, profile: str = ""):
        """Run one turn: call the model, run what it calls, until it answers in text; a stream of events.

        The stream yields {"type": "node", "node"} for every node the turn appends,
        {"type": "text", "delta"}, {"type": "reasoning", "delta"} (the model's visible thinking, when
        it shows any) and {"type": "tool_call", ...} as the model streams,
        {"type": "tool_result", "call_id", "tool", "result" | "error"} per tool, and last
        {"type": "done", "reason", "detail"} with reason completed, cancelled, error or blocked.
        The same events go to conversations.publish for followers.

        Args:
            conversation: The conversation to take a turn on; the person's latest words are already in it.
            profile: The llm profile to use; "" means the default.

        Returns:
            A stream of event dicts. Raises Failed "busy" at its first read when a turn is already open.
        """
        yield from self._turn(sdk, conversation, profile)

    def _turn(self, sdk, conversation, profile):
        """The turn itself: open, loop, close — whatever happens."""
        if not profile:                                  # the conversation's own model, else the default
            try:
                profile = str(sdk.conversations.info(conversation)["meta"].get("profile") or "")
            except sdk.Failed:
                profile = ""
        state = self._open(sdk, conversation, profile)
        when_closed(lambda: self.stop(sdk, conversation))     # the reader let go mid-step: what has not started does not
        try:
            with sdk.scope(conversation=conversation):
                began = self._begin(sdk, conversation)
            state["turn"] = began["id"]
            with sdk.scope(conversation=conversation, turn=began["id"]):
                yield {"type": "node", "node": began}
                try:
                    reason, detail = yield from self._loop(sdk, conversation, profile, state)
                except GeneratorExit:                     # the reader let go: close the turn, quietly
                    self._end(sdk, conversation, "cancelled", "the reader stopped listening")
                    raise
                except Exception as exc:  # noqa: BLE001 — whatever went wrong, the turn must end
                    reason, detail = "error", f"{type(exc).__name__}: {exc}"
                ended = self._end(sdk, conversation, reason, detail)
                yield {"type": "node", "node": ended}
                yield self._publish(sdk, conversation, {"type": "done", "reason": reason, "detail": detail,
                                                        "usage": self._usage(sdk, conversation, began["id"])})
        finally:
            self._close(sdk, conversation)

    # --- driving turns --------------------------------------------------------------------------

    @capability("agent", label="say something in a conversation and have it answered")
    def say(self, sdk, conversation: str, text: str, attachments: list | None = None) -> dict:
        """Append the person's words to a conversation and have the agent answer them.

        The answer is worked out on a thread of the agent's (see wake), so this returns at once; follow
        the conversation (conversations.follow) to see it come. Said while a turn runs, the words are
        answered by that turn.

        Args:
            conversation: The conversation's id.
            text: What the person says.
            attachments: Paths of files that go with it.

        Returns:
            The UserSaid node appended.
        """
        attachments = [str(a) for a in attachments or [] if isinstance(a, str) and a]
        if not isinstance(text, str) or not (text.strip() or attachments):
            raise sdk.Failed("say something: the text is empty", "invalid_argument")
        node = sdk.conversations.act(conversation, "UserSaid", {"text": text, "attachments": attachments})
        self.wake(sdk, conversation)
        return node

    @capability("agent", label="answer what is waiting in a conversation")
    def wake(self, sdk, conversation: str) -> bool:
        """Run turns on a conversation, on a thread of the agent's, until nothing in it is left unanswered:
        the person's words or a task's report after the last answer.

        The turns run on the chain of the call that woke them: one the person woke may ask them; one a
        plugin's unattended work woke (a task reporting back) is unattended too.

        Args:
            conversation: The conversation's id.

        Returns:
            True if turns were started; False if a turn runs there already (it will look again when it ends).
        """
        with self._lock:
            if conversation in self._turns or conversation in self._driving:
                self._wanted.add(conversation)
                return False
            self._driving.add(conversation)
        try:
            sdk.threading.start("_drive", {"conversation": conversation})
        except sdk.Failed:
            with self._lock:
                self._driving.discard(conversation)
            raise
        return True

    def _drive(self, sdk, conversation):
        """Turns, one after another, while something is left unanswered or a wake came meanwhile."""
        done = False
        try:
            while True:
                if self._unanswered(sdk, conversation):
                    try:
                        for _ in sdk.agent.turn(conversation):
                            pass
                    except sdk.Failed as exc:            # it could not start (a turn of another plugin's runs there)
                        sdk.log.warning(f"agent: no turn on {conversation}: {exc}")
                        with self._lock:
                            self._wanted.discard(conversation)
                with self._lock:                         # decided and let go as one step, so no wake falls between
                    if conversation not in self._wanted:
                        self._driving.discard(conversation)
                        done = True
                        return
                    self._wanted.discard(conversation)
        finally:
            if not done:                                 # something unexpected: let the next wake try
                with self._lock:
                    self._driving.discard(conversation)

    def _unanswered(self, sdk, conversation):
        """Does the conversation end with something not yet answered: the person's words (not a hook's),
        or a task's report, after the last answer in text? A stopped or failed turn counts as an answer,
        so a wake after a stop does not start again."""
        try:
            nodes = sdk.conversations.tail(conversation, 200)["nodes"]
        except sdk.Failed as exc:
            sdk.log.warning(f"agent: could not read {conversation} to answer it: {exc}")
            return False
        for node in reversed(nodes):
            body = node.get("body") or {}
            if node["kind"] == "UserSaid" and not body.get("hook") or node["kind"] == "SubagentReturned":
                return True
            if node["kind"] == "ModelSaid" and not body.get("tool_calls") and not body.get("interrupted"):
                return False
            if node["kind"] == "TurnEnded" and body.get("reason") != "completed":
                return False
        return False

    @capability("agent", label="take a conversation back to an earlier point")
    def undo(self, sdk, conversation: str, to: str) -> dict:
        """Move a conversation back to an earlier node (to go back to before a message of the person's, the
        node before it). Redo brings it back until the person says something new there.

        In the main chat the files are put back too: those its undone turns changed (the files plugin
        knows which), as they were at that point (the vcs plugin's checkpoints). Elsewhere the files
        stay as they are: a side chat's or a task's work lands in the main chat's history.

        Args:
            conversation: The conversation's id.
            to: The node to go back to; it must be on the conversation's path.

        Returns:
            {conversation, head, files}: files is None when no files were put back (not the main chat, or
            nothing changed), else {restored, removed, left, problem}: the paths put back, removed (made
            since) and left in place, and "" or why the files could not be put back.
        """
        main = self._is_main(sdk, conversation)
        touched = self._touched(sdk, conversation, to) if main else []
        sdk.conversations.undo(conversation, to)
        return {"conversation": conversation, "head": to, "files": self._files_back(sdk, conversation, to, touched)}

    @capability("agent", label="bring back what an undo took back")
    def redo(self, sdk, conversation: str) -> dict:
        """Undo the newest undo in a conversation (and, in the main chat, put the files forward again).

        Args:
            conversation: The conversation's id.

        Returns:
            {conversation, head, files}, as undo gives them.
        """
        phase = sdk.conversations.redo(conversation)
        touched = self._touched(sdk, conversation, phase["undone_to"]) if self._is_main(sdk, conversation) else []
        return {"conversation": conversation, "head": phase["head"],
                "files": self._files_back(sdk, conversation, phase["head"], touched)}

    def _is_main(self, sdk, conversation):
        return sdk.conversations.info(conversation)["meta"].get("kind") == "main"

    def _touched(self, sdk, conversation, after):
        """The files the turns after a node changed (not those only shown or named); None without the files plugin."""
        try:
            return [f["path"] for f in sdk.files.list(conversation, after=after) if f["change"] in ("changed", "deleted")]
        except sdk.Failed:
            return None

    def _files_back(self, sdk, conversation, node, touched):
        """Put the files as they were at 'node' (only 'touched'; the whole workspace when None)."""
        if touched == []:
            return None
        try:
            done = sdk.vcs.revert(node, conversation, paths=touched)
        except sdk.Failed as exc:
            if exc.code in ("not_found", "unavailable"):        # no vcs, or no checkpoint yet: nothing to put back
                return None
            return {"restored": [], "removed": [], "left": [], "problem": str(exc)}
        return {"restored": done.get("restored") or [], "removed": done.get("removed") or [],
                "left": done.get("left") or [], "problem": ""}

    @capability("agent", label="find the main chat")
    def main(self, sdk) -> str:
        """The main chat: the one conversation whose meta kind is "main", made the first time it is asked for.

        Returns:
            Its conversation id.
        """
        with self._main:
            found = sdk.conversations.list(kind="main")
            if found:
                return found[0]["conversation"]
            return sdk.conversations.create("Main chat", meta={"kind": "main"})

    @capability("agent", kind="frontend")
    def show(self, sdk, event: dict) -> None:
        """The agent's pages follow conversations through the agent, so it counts as a front end: a chat on
        screen there raises no notice when its turn ends. Notices themselves are shown by the other front ends."""
        return None

    # --- the chat page (pages/index, at /agent): what it reads and does ------------------------------

    @capability("agent", kind="page")
    def chats(self, sdk) -> dict:
        """The chats for the left panel: {main, chats}: main is the main chat, chats the side chats (archived ones
        too), each {conversation, title, created, updated, archived, running, task}. Tasks belong to the chat that
        started them; one the person chose to show with the side chats is here too (task: True)."""
        main = self.main(sdk)
        out = {"main": None, "chats": []}
        for c in sdk.conversations.list():
            if c["meta"].get("kind") == "task" and not c["meta"].get("shown"):
                continue
            entry = self._entry(c)
            if c["conversation"] == main:
                out["main"] = entry
            else:
                out["chats"].append(entry)
        if out["main"] is None:                          # older than the newest 500
            info = sdk.conversations.info(main)
            out["main"] = self._entry({**info, "updated": info["created"]})
        return out

    def _entry(self, c):
        return {"conversation": c["conversation"], "title": c["title"], "created": c["created"],
                "updated": c.get("updated") or c["created"], "archived": bool(c["meta"].get("archived")),
                "running": self._busy(c["conversation"]), "task": c["meta"].get("kind") == "task"}

    def _busy(self, conversation):
        with self._lock:
            return conversation in self._turns or conversation in self._driving

    @capability("agent", kind="page")
    def transcript(self, sdk, conversation: str = "", before: str = "", count: int = 150) -> dict:
        """A chat as the page shows it, read from its end: {conversation, title, kind, main, profile, archived,
        running, tasks_running, items, more, before}. items are chat.items'; before is what to give for the page
        before them (more says there is one). conversation "" is the main chat."""
        conversation = conversation or self.main(sdk)
        info = sdk.conversations.info(conversation)
        got = self._own(sdk.conversations.tail(conversation, max(10, min(int(count), 400)), before), info)
        nodes = chat.whole_turns(got["nodes"], got["more"])
        more = got["more"] or len(nodes) < len(got["nodes"])
        kind = info["meta"].get("kind") or "side"
        try:
            running_tasks = sum(t["state"] == "working" for t in sdk.subagents.tasks(conversation)) if kind != "task" else 0
        except sdk.Failed:                               # no subagents plugin: no tasks
            running_tasks = 0
        return {"conversation": conversation, "title": info["title"], "kind": kind, "main": kind == "main",
                "parent": info["meta"].get("parent") or "", "profile": str(info["meta"].get("profile") or ""),
                "archived": bool(info["meta"].get("archived")), "running": self._busy(conversation),
                "tasks_running": running_tasks, "items": chat.items(nodes), "more": more,
                "before": nodes[0]["id"] if nodes and more else ""}

    @staticmethod
    def _own(got, info):
        """What tail gave, less what a task shares with the chat that started it: a task forked from that chat
        shows (and plans) from the fork on."""
        start = info["forked_at"] if info["meta"].get("kind") == "task" else ""
        ids = [n["id"] for n in got["nodes"]]
        if start and start in ids:
            return {**got, "nodes": got["nodes"][ids.index(start) + 1:], "more": False}
        return got

    @capability("agent", kind="page", shared=True)
    def follow(self, sdk, conversation: str):
        """What happens in a chat as it happens, for its page: {type: "ready"} first; then "changed" (a node landed,
        or the chat moved back or forward: read again), "text" and "reasoning" {delta} as the model writes,
        "tool" {label} when a tool starts, "done" when a turn ends."""
        yield {"type": "ready"}
        for item in sdk.conversations.follow(conversation):
            kind = item.get("type")
            if "kind" in item or kind in ("undo", "redo"):
                yield {"type": "changed", "kind": item.get("kind") or kind}
            elif kind in ("text", "reasoning"):
                yield {"type": kind, "delta": str(item.get("delta") or "")}
            elif kind == "tool_call":
                yield {"type": "tool", "label": self._label(sdk, str(item.get("name") or ""))}
            elif kind == "done":
                yield {"type": "done", "reason": item.get("reason")}

    def _label(self, sdk, name):
        """What a tool is called for the person: its label ("read a file"), or its name."""
        return self._labels(sdk).get(name) or name.replace("__", " ")

    @capability("agent", kind="page")
    def send(self, sdk, conversation: str, text: str, attachments: list | None = None) -> dict:
        """The person says something in a chat, with files attach() put in the workspace; the agent answers it (say)."""
        node = self.say(sdk, conversation, text, attachments)
        return {"id": node["id"]}

    @capability("agent", kind="page")
    def attach(self, sdk, name: str, data: str, token: str = "", last: bool = True) -> dict:
        """One part of a file the person attaches, as base64 (2 MiB of the file at most), saved in the workspace's
        uploads folder under its own name (a number added when that is taken). The first part has no token and is
        answered {token} unless it is also the last; the last is answered {path}, which goes with send."""
        try:
            chunk = base64.b64decode(data, validate=True)
        except ValueError:
            raise sdk.Failed("an attachment's data is base64", "invalid_argument") from None
        if len(chunk) > PART:
            raise sdk.Failed(f"an attachment comes {PART} bytes at a time at most", "too_large")
        with self._lock:
            for old, up in list(self._uploads.items()):          # ones a page gave up on
                if time.time() - up["at"] > UPLOAD_LIFE:
                    del self._uploads[old]
            up = self._uploads.get(token) if token else None
        if token and up is None:
            raise sdk.Failed("that attachment is over or was given up; attach it again", "not_found")
        if up is None:
            up = {"temp": sdk.fs.temp(), "name": chat.base_name(str(name or "")).strip().strip(".") and chat.base_name(str(name)).strip() or "file", "at": time.time()}
            token = secrets.token_hex(8)
            sdk.fs.write_bytes(up["temp"], chunk)
        else:
            sdk.fs.write_bytes(up["temp"], chunk, mode="append")
        up["at"] = time.time()
        if not last:
            with self._lock:
                self._uploads[token] = up
            return {"token": token}
        with self._lock:
            self._uploads.pop(token, None)
        path = _free(sdk, UPLOADS, up["name"])
        sdk.fs.write(path, "")                                    # makes the folder
        sdk.fs.move(up["temp"], path)
        return {"path": sdk.fs.stat(path)["path"]}

    @capability("agent", kind="page")
    def halt(self, sdk, conversation: str) -> bool:
        """Stop the turn running in a chat (see stop)."""
        return self.stop(sdk, conversation)

    @capability("agent", kind="page")
    def new_chat(self, sdk) -> str:
        """Start a side chat; its id."""
        return sdk.conversations.create("", meta={"kind": "side"})

    @capability("agent", kind="page")
    def rename(self, sdk, conversation: str, title: str) -> None:
        """Name a chat."""
        if not isinstance(title, str) or not title.strip():
            raise sdk.Failed("give the chat a name", "invalid_argument")
        sdk.conversations.title(conversation, title)

    @capability("agent", kind="page")
    def archive(self, sdk, conversation: str, archived: bool = True) -> None:
        """Put a side chat away (or bring it back); the main chat stays."""
        if self._is_main(sdk, conversation):
            raise sdk.Failed("the main chat stays; only side chats are archived", "illegal")
        sdk.conversations.set(conversation, "archived", True if archived else None)

    @capability("agent", kind="page")
    def copy(self, sdk, conversation: str) -> str:
        """A side chat that starts as this chat is now (a fork); its id. Not while a turn runs there."""
        info = sdk.conversations.info(conversation)
        try:
            child = sdk.conversations.fork(conversation)
        except sdk.Failed as exc:
            if exc.code == "illegal":
                raise sdk.Failed("wait for the answer to finish, then copy the chat", "busy") from None
            raise
        sdk.conversations.set(child, "kind", "side")
        if info["meta"].get("profile"):
            sdk.conversations.set(child, "profile", info["meta"]["profile"])
        sdk.conversations.title(child, f"{info['title']} (copy)")
        return child

    @capability("agent", kind="page")
    def models(self, sdk, conversation: str = "") -> dict:
        """The model profiles to choose from, and the chat's: {profiles: [{name, model, default}], chosen}: chosen is
        "" for the default."""
        found = sdk.llm.profiles()
        chosen = str(sdk.conversations.info(conversation)["meta"].get("profile") or "") if conversation else ""
        return {"profiles": [{"name": n, "model": p.get("model") or "", "default": bool(p.get("default"))}
                             for n, p in found.items()], "chosen": chosen if chosen in found else ""}

    @capability("agent", kind="page")
    def choose_model(self, sdk, conversation: str, profile: str = "") -> None:
        """The model profile a chat's turns use from now on; "" for the default."""
        if profile and profile not in sdk.llm.profiles():
            raise sdk.Failed(f"no model profile {profile!r}", "not_found")
        sdk.conversations.set(conversation, "profile", profile or None)

    @capability("agent", kind="page")
    def modes(self, sdk) -> list:
        """The approval modes (approvals.modes): [{name, provider, description, current}]."""
        return sdk.approvals.modes()

    @capability("agent", kind="page")
    def choose_mode(self, sdk, name: str) -> str:
        """Choose the approval mode for everything (approvals.set_mode): loosening it asks the person."""
        return sdk.approvals.set_mode(name)

    # --- the chat's right panel: its plan, tasks, steps and files ------------------------------------

    @capability("agent", kind="page")
    def detail(self, sdk, conversation: str, turn: str = "") -> dict:
        """What the right panel shows of a chat: {plan, tasks, turn, steps, files}.

        plan is the todo tool's latest list ([{text, status}]), or a task's steps when it made none; tasks the chat's tasks (subagents.tasks, each with
        doing: what a working task does now, or the start of a paused one's last answer); steps
        the tool calls of 'turn' (the latest when ""), each with the files it touched; files the chat's files
        ([{path, name, folder, change, via, mentioned, shown, turns, calls}]), [] without the files plugin."""
        info = sdk.conversations.info(conversation)
        nodes = self._own(sdk.conversations.tail(conversation, 400), info)["nodes"]
        turn = turn or chat.latest_turn(nodes)
        steps = chat.steps(nodes, turn) if turn else []
        try:
            files = [{**f, "name": chat.base_name(f["path"]), "folder": chat.folder_of(f["path"])}
                     for f in sdk.files.list(conversation)]
        except sdk.Failed:                               # no files plugin: no files
            files = []
        labels = self._labels(sdk)
        for step in steps:
            step["label"] = labels.get(step["tool"]) or step["tool"].replace("__", " ")
            step["files"] = [f for f in files if step["id"] in f["calls"]]
        return {"plan": chat.plan(nodes) or chat.task_steps(info["meta"]), "tasks": self._tasks(sdk, conversation, labels),
                "turn": turn,
                "steps": steps, "files": files}

    def _tasks(self, sdk, conversation, labels):
        try:
            tasks = sdk.subagents.tasks(conversation)
        except sdk.Failed:                               # no subagents plugin: no tasks
            return []
        for t in tasks:
            t["doing"] = ""
            try:                                         # its own nodes only: not what it shares with this chat
                nodes = self._own(sdk.conversations.tail(t["task"], 30), sdk.conversations.info(t["task"]))["nodes"]
            except sdk.Failed:
                continue
            for node in reversed(nodes):
                body = node.get("body") or {}
                if node["kind"] == "ToolCalled" and t["state"] == "working":
                    t["doing"] = labels.get(body.get("tool")) or str(body.get("tool") or "")
                    break
                if node["kind"] == "ModelSaid" and str(body.get("text") or "").strip():
                    t["doing"] = " ".join(body["text"].split())[:140]
                    break
        return tasks

    def _labels(self, sdk):
        """Every tool's model-facing name -> its label."""
        try:
            members = sdk.kinds.list("tool")
        except sdk.Failed:
            return {}
        names = compose.tool_list(members)[1]
        by_address = {m["name"]: m.get("label") or "" for m in members}
        return {name: by_address.get(address) or name for name, address in names.items()}

    @capability("agent", kind="page")
    def end_task(self, sdk, task: str, reason: str = "") -> None:
        """The person ends a task (subagents.end): it stops, and closes until something is said to it."""
        sdk.subagents.end(task, reason)

    @capability("agent", kind="page")
    def reopen_task(self, sdk, task: str) -> None:
        """Open an ended task again (subagents.reopen)."""
        sdk.subagents.reopen(task)

    @capability("agent", kind="page")
    def show_task(self, sdk, task: str, shown: bool = True) -> None:
        """List a task with the side chats too, or stop (subagents.show): the same conversation, in both places."""
        sdk.subagents.show(task, shown)

    @capability("agent", kind="page")
    def schedules(self, sdk) -> list:
        """The scheduled tasks (subagents.schedules); [] without the subagents plugin."""
        try:
            return sdk.subagents.schedules()
        except sdk.Failed:
            return []

    @capability("agent", kind="page")
    def pause_schedule(self, sdk, id: int, paused: bool = True) -> None:
        """Pause or resume a scheduled task."""
        sdk.subagents.pause_schedule(id, paused)

    @capability("agent", kind="page")
    def remove_schedule(self, sdk, id: int) -> None:
        """Remove a scheduled task."""
        sdk.subagents.remove_schedule(id)

    @capability("agent", kind="page")
    def report_back(self, sdk, task: str) -> None:
        """Send a task's latest answer to the chat that started it, which answers it (subagents.report)."""
        sdk.subagents.report(task)

    @capability("agent", label="stop a running turn")
    def stop(self, sdk, conversation: str) -> bool:
        """Stop the turn running on a conversation, now.

        The model call in flight is cut short (ModelSaid is marked interrupted), even while the
        model is quiet; a tool in flight has what it waits in cancelled (a command is killed, a
        question withdrawn) and is answered with that error; tools not yet started are answered
        "cancelled"; and the turn ends with reason "cancelled".

        Args:
            conversation: The conversation whose turn should stop.

        Returns:
            True if a turn was running there, False if none was.
        """
        with self._lock:
            state = self._turns.get(conversation)
            if state is not None:
                state["stop"] = True
                model, threads = state["model"], list(state["threads"])
        if state is not None:                            # cut what it waits in now: the model's reply, the tools' commands
            if model is not None:
                model.close()
            self._cancel(sdk, threads)
            return True
        try:
            return self._end_orphan(sdk, conversation)   # no turn runs here; one a dead run left open is closed
        except sdk.Failed:
            return False

    @capability("agent", label="ask whether a turn is running")
    def status(self, sdk, conversation: str) -> dict:
        """Whether a turn is running on a conversation, and at which step.

        Args:
            conversation: The conversation to ask about.

        Returns:
            {"running": bool, "step": the model calls made so far in this turn (0 when none runs),
            "turn": the TurnBegan node's id or None, "stopping": whether stop() was asked}.
        """
        with self._lock:
            state = self._turns.get(conversation)
            if state is None:
                return {"running": False, "step": 0, "turn": None, "stopping": False}
            return {"running": True, "step": state["step"], "turn": state["turn"], "stopping": state["stop"]}

    # --- the steps, one function each ------------------------------------------------------------

    def _begin(self, sdk, conversation):
        """Step 1: open the turn. This agent runs no turn here (_open saw to that), so a turn found open
        was left by a run that died mid-turn (a quit, a crash, a closed window): it is ended first."""
        try:
            return sdk.conversations.act(conversation, "TurnBegan", {})
        except sdk.Failed as exc:
            if exc.code != "illegal":
                raise
        try:
            self._end_orphan(sdk, conversation)
            return sdk.conversations.act(conversation, "TurnBegan", {})
        except sdk.Failed as exc:
            if exc.code == "illegal":                    # open, and not ours to end: another plugin's turn
                raise sdk.Failed("a turn is already running in this conversation", "busy", retryable=True) from None
            raise

    def _end_orphan(self, sdk, conversation):
        """End a turn that is open on disk though nothing runs it, its unanswered tool calls first. True if one was."""
        phase = sdk.conversations.phase(conversation)
        if not phase["turn_open"]:
            return False
        for call_id in phase["pending_calls"]:
            sdk.conversations.act(conversation, "ToolAnswered", {"call_id": call_id, "result": None, "error":
                                  "cancelled: Second Brain stopped before this tool finished"})
        sdk.conversations.act(conversation, "TurnEnded", {"reason": "cancelled",
                                                          "detail": "Second Brain stopped during this turn"})
        return True

    def _loop(self, sdk, conversation, profile, state):
        """Steps 2-5 until the model answers in text, the step budget runs out, or stop() is seen."""
        max_steps = self.settings["max_steps"]
        send_backs = 0
        step = 0
        while step < max_steps:
            step += 1
            with self._lock:
                state["step"] = step
            if state["stop"]:
                return "cancelled", "stopped before step %d" % step
            messages, tools, names, seen, noted = self._assemble(sdk, conversation, step)
            if noted is not None:
                yield {"type": "node", "node": noted}
            try:
                said = yield from self._model(sdk, conversation, messages, tools, profile, state)
            except sdk.Failed as exc:                    # too long for the model after all: fold the older half, ask once more
                shorter = self._compact(sdk, conversation, messages) if exc.code == "context_limit" else None
                if shorter is None:
                    raise
                said = yield from self._model(sdk, conversation, shorter["messages"], tools, profile, state)
            if said["body"]["interrupted"]:
                return "cancelled", "stopped while the model was answering"
            calls = said["body"]["tool_calls"]
            if calls:
                yield from self._tools(sdk, conversation, calls, names, state)
                if state["stop"]:
                    return "cancelled", "stopped after the tools"
                continue
            if self._new_input(sdk, conversation, seen):
                continue                                 # the person spoke while the model answered: answer that too
            note = self._turn_ending(sdk, conversation, said)
            if note is not None and send_backs < SEND_BACKS:
                send_backs += 1
                node = sdk.conversations.act(conversation, "UserSaid", {"text": note, "hook": True})
                yield self._publish(sdk, conversation, {"type": "node", "node": node})
                continue
            return "completed", ""
        return "blocked", f"{max_steps} model calls without a final answer"

    def _assemble(self, sdk, conversation, step):
        """Step 2: the prompt, the transcript as messages, the tool list; before_model.

        The system message is prompt.build's system text, the same every step (so the provider's
        cache hits). Its context text is appended as a ContextNoted node only when it differs
        from the last ContextNoted on the path, so what came before never changes.

        Returns:
            (messages, tools, names, seen, noted): seen is the id of the last node read, so the
            loop can tell what landed after it; noted is the ContextNoted node appended, or None.
        """
        tools, names = compose.tool_list(sdk.kinds.list("tool"))
        for box in sdk.kinds.list("toolbox"):
            try:
                offered = sdk.kinds.call("toolbox", box["name"])
            except sdk.Failed as exc:                    # a toolbox that cannot list offers nothing this step
                sdk.log.warning(f"agent: {box['name']} listed no tools: {exc}")
                continue
            for tool in offered if isinstance(offered, list) else []:
                if tool["name"] not in names:            # a fixed tool keeps its name
                    names[tool["name"]] = f"{box['name']}#{tool['name']}"
                    tools.append(tool)
        built = sdk.prompt.build(conversation)
        nodes = sdk.conversations.read(conversation)
        noted = None
        context = str(built.get("context") or "")
        if context != compose.last_context(nodes):
            noted = sdk.conversations.act(conversation, "ContextNoted", {"text": context})
            nodes = nodes + [noted]
        seen = nodes[-1]["id"] if nodes else None
        messages = [{"role": "system", "content": str(built.get("system") or "")}] + compose.messages(nodes)
        replies = sdk.conversations.fire("before_model", {"conversation": conversation, "messages": messages,
                                                           "tools": tools, "step": step})
        for reply in replies:
            if isinstance(reply, dict) and isinstance(reply.get("messages"), list) and reply["messages"]:
                messages = reply["messages"]                     # the last one wins
        return messages, tools, names, seen, noted

    def _new_input(self, sdk, conversation, seen):
        """Did the person say something (a UserSaid not from a hook, or a CommandRun shown to the
        model), or a task report back, after the node the model's messages were read up to? Checked before a text-only
        reply ends the turn, so words typed while the last answer streamed are not left unanswered."""
        nodes = sdk.conversations.read(conversation)
        ids = [n["id"] for n in nodes]
        if seen not in ids:
            return False
        for n in nodes[ids.index(seen) + 1:]:
            body = n.get("body") or {}
            if n["kind"] == "UserSaid" and not body.get("hook") or n["kind"] == "SubagentReturned":
                return True
            if n["kind"] == "CommandRun" and body.get("show_to_model", True):
                return True
        return False

    def _model(self, sdk, conversation, messages, tools, profile, state):
        """Step 3: stream the model's reply, publish it, and append ModelSaid.

        ModelSaid keeps the model's reasoning (body "reasoning") for the person to see; it is never
        sent back to the model. A backend's opaque "replay" (e.g. signed thinking blocks) is kept as
        body "replay" and goes back on that assistant message. Its "model" and "stop" are what the backend said ("" when it said nothing)."""
        text, thought, calls, usage, done, interrupted = [], [], [], {}, None, False
        stream = state["model"] = sdk.llm.chat(messages, tools, profile)    # stop() closes it: a quiet model is cut too
        for event in stream:
            if state["stop"]:
                interrupted = True
                break
            kind = event.get("type")
            if kind == "text":
                text.append(str(event.get("delta") or ""))
                yield self._publish(sdk, conversation, {"type": "text", "delta": event["delta"]})
            elif kind == "reasoning":
                thought.append(str(event.get("delta") or ""))
                yield self._publish(sdk, conversation, {"type": "reasoning", "delta": str(event.get("delta") or "")})
            elif kind == "tool_call":
                call = {"id": str(event["id"]), "name": str(event["name"]), "args": event.get("args") or {}}
                calls.append(call)
                yield self._publish(sdk, conversation, dict(call, type="tool_call"))
            elif kind == "done":
                done = event
        state["model"] = None
        if interrupted:
            stream.close()
        interrupted = interrupted or done is None      # no last word: the stream was closed under us, with the turn
        full, reasoning, model, stop = "".join(text), "".join(thought), "", ""
        if done is not None and not interrupted:
            full, calls, usage = done.get("text") or full, done.get("tool_calls") or calls, done.get("usage") or {}
            reasoning = done.get("reasoning") or reasoning
            model, stop = str(done.get("model") or ""), str(done.get("stop") or "")
        body = {"text": full, "tool_calls": calls if not interrupted else [], "usage": usage, "interrupted": interrupted,
                "reasoning": reasoning, "model": model, "stop": stop}
        if done is not None and not interrupted and done.get("replay") is not None:
            body["replay"] = done["replay"]              # the backend's opaque data for this turn (signed thinking)
        node = sdk.conversations.act(conversation, "ModelSaid", body)
        yield self._publish(sdk, conversation, {"type": "node", "node": node})
        return node

    def _tools(self, sdk, conversation, calls, names, state):
        """Step 4: append ToolCalled for each call, veto through before_tool, run the batch, append ToolAnswered."""
        planned = []                                   # (call, address or None, args, error or None)
        called, answers, answered = 0, [], 0
        try:
            for call in calls:
                node = sdk.conversations.act(conversation, "ToolCalled",
                                             {"call_id": call["id"], "tool": call["name"], "args": call["args"]})
                called += 1
                yield {"type": "node", "node": node}
                call = {**call, "node": node["id"]}      # the ToolCalled node: what the call's work is tagged with
                planned.append(self._vet(sdk, conversation, call, names))
            exclusive = self._exclusive(sdk)
            answers = self._run_batch(sdk, conversation, planned, exclusive, state)
            for call, answer in zip(calls, answers):
                node, event = self._answer(sdk, conversation, call, answer)
                answered += 1
                yield {"type": "node", "node": node}
                yield event
        finally:                                       # ending early (the reader left, or something failed):
            for i in range(answered, called):          # no call is left in the log without its answer
                self._answer(sdk, conversation, calls[i], answers[i] if i < len(answers) else
                             {"error": "cancelled: the turn ended before this tool ran"})

    def _vet(self, sdk, conversation, call, names):
        """Resolve a call's tool and let before_tool hooks change its args or deny it."""
        address = names.get(call["name"]) or compose.resolve(call["name"], names)
        if address is None:
            return call, None, call["args"], f"no tool named {call['name']!r}; the tools are: " + ", ".join(sorted(names))
        args = call["args"] if isinstance(call["args"], dict) else {}
        if not isinstance(call["args"], dict):
            return call, address, {}, "the arguments must be a JSON object"
        verdicts = sdk.conversations.fire("before_tool", {"conversation": conversation, "call_id": call["id"],
                                                           "tool": call["name"], "address": address, "args": args})
        for verdict in verdicts:
            if not isinstance(verdict, dict):
                continue
            if verdict.get("deny"):
                return call, address, args, f"refused by a hook: {verdict['deny']}"
            if isinstance(verdict.get("args"), dict):
                args = verdict["args"]
        return call, address, args, None

    def _run_batch(self, sdk, conversation, planned, exclusive, state):
        """Run the vetted calls: non-exclusive ones together on threads, exclusive ones alone, in order.

        Returns one answer per call, in the model's order: {"result": ...} or {"error": str}.
        """
        answers = [None] * len(planned)
        turn = sdk.context.get("turn")

        def run(i):
            call, address, args, error = planned[i]
            if error is not None:
                answers[i] = {"error": error}
            elif state["stop"]:
                answers[i] = {"error": "cancelled: the turn was stopped before this tool ran"}
            else:
                answers[i] = self._call_tool(sdk, conversation, turn, address, args, call["node"])

        def on_threads(indices):                     # each on a thread of its own, so stop() can cancel what it waits in
            ids = {}
            for i in indices:
                if planned[i][3] is None and not state["stop"]:
                    try:
                        ids[i] = sdk.threading.start("_call_tool", {"conversation": conversation, "turn": turn,
                                                                    "address": planned[i][1], "args": planned[i][2],
                                                                    "call_node": planned[i][0]["node"]})
                    except sdk.Failed:               # no thread to be had (too many at once): it runs here, below
                        continue
                    with self._lock:
                        state["threads"].add(ids[i])
                        stopping = state["stop"]
                    if stopping:                     # stop() came between the start and the line above
                        self._cancel(sdk, [ids[i]])
            for i, thread in ids.items():
                try:
                    answers[i] = sdk.threading.join([thread])[0]
                except sdk.Failed as exc:            # the answer could not be carried back: that tool's error, not the turn's
                    answers[i] = {"error": f"failed ({exc.code}): {exc}"}
                with self._lock:
                    state["threads"].discard(thread)
            for i in indices:
                if answers[i] is None:
                    run(i)

        on_threads([i for i, p in enumerate(planned) if p[1] not in exclusive])
        for i in [i for i, p in enumerate(planned) if p[1] in exclusive]:
            on_threads([i])
        return answers

    @staticmethod
    def _cancel(sdk, threads):
        for thread in threads:
            try:
                sdk.threading.cancel(thread)
            except sdk.Failed:                           # already joined and forgotten
                pass

    def _call_tool(self, sdk, conversation, turn, address, args, call_node=""):
        """One tool call under the turn's scope, tagged with its ToolCalled node too; a failure becomes an error text."""
        try:
            with sdk.scope(conversation=conversation, turn=turn, call=call_node):
                box, sep, name = address.partition("#")   # "mcp.tools#mcp__docs__search": a toolbox's tool
                result = sdk.kinds.call("toolbox", box, {"name": name, "args": args}) if sep else \
                    sdk.kinds.call("tool", address, args)
                if hasattr(result, "handle") and hasattr(result, "__iter__"):
                    result = list(result)                # a tool that yields: its items (reading to the end closes it)
                return {"result": result}
        except sdk.Denied as exc:
            return {"error": f"refused: {exc}"}
        except sdk.Failed as exc:
            return {"error": f"failed ({exc.code}): {exc}"}
        except Exception as exc:  # noqa: BLE001 — a tool's crash is its answer, not the turn's end
            return {"error": f"failed: {type(exc).__name__}: {exc}"}

    def _answer(self, sdk, conversation, call, answer):
        """Append ToolAnswered for one call, spilling a large result to a temp file; the node and the published event."""
        body = {"call_id": call["id"], "result": None, "error": None, "attachments": []}
        if answer.get("error") is not None:
            body["error"] = answer["error"]
        else:
            result = answer.get("result")
            text = compose.render(result)
            body["attachments"] = compose.attachments_of(result)
            if compose.too_large(text):
                path = sdk.fs.temp(suffix=".txt")
                sdk.fs.write(path, text)
                body["result"] = compose.preview(text, path)
                body["attachments"].append(path)
            else:
                body["result"] = result if isinstance(result, (str, int, float, bool, list, dict)) or result is None else text
        node = sdk.conversations.act(conversation, "ToolAnswered", body)
        event = {"type": "tool_result", "call_id": call["id"], "tool": call["name"]}
        event["error" if body["error"] is not None else "result"] = body["error"] if body["error"] is not None else body["result"]
        return node, self._publish(sdk, conversation, event)

    def _turn_ending(self, sdk, conversation, said):
        """Step 5: fire turn_ending; the first {"send_back": note} wins, or None."""
        replies = sdk.conversations.fire("turn_ending", {"conversation": conversation, "node": said,
                                                          "text": said["body"]["text"]})
        for reply in replies:
            if isinstance(reply, dict) and isinstance(reply.get("send_back"), str) and reply["send_back"].strip():
                return reply["send_back"]
        return None

    def _end(self, sdk, conversation, reason, detail):
        """Append TurnEnded; the one thing that must happen however the turn went."""
        body = {"reason": reason}
        if detail:
            body["detail"] = detail
        try:
            return sdk.conversations.act(conversation, "TurnEnded", body)
        except sdk.Failed as exc:
            sdk.log.error(f"agent: could not end the turn on {conversation}: {exc}")
            return {"kind": "TurnEnded", "body": body, "id": None, "conversation": conversation}

    # --- bookkeeping -------------------------------------------------------------------------------

    @staticmethod
    def _usage(sdk, conversation, began):
        """The tokens this turn used, summed over its model calls: {input, output, cached, calls}."""
        total, seen = {"input": 0, "output": 0, "cached": 0, "calls": 0}, False
        try:
            nodes = sdk.conversations.read(conversation)
        except sdk.Failed:
            return total
        for node in nodes:
            seen = seen or node["id"] == began
            if seen and node["kind"] == "ModelSaid":
                u = node["body"].get("usage") or {}
                total["input"] += int(u.get("input_tokens") or 0)
                total["output"] += int(u.get("output_tokens") or 0)
                total["cached"] += int(u.get("cached_tokens") or 0)
                total["calls"] += 1
        return total

    def _open(self, sdk, conversation, profile):
        """Take the conversation for one turn; Failed "busy" when this agent already runs one on it."""
        state = {"stop": False, "step": 0, "turn": None, "profile": profile, "model": None, "threads": set()}
        with self._lock:
            if conversation in self._turns:
                raise sdk.Failed("a turn is already running in this conversation", "busy", retryable=True)
            self._turns[conversation] = state
        return state

    def _close(self, sdk, conversation):
        """The turn is over: free the conversation, and look again if it was woken meanwhile and no
        thread of ours drives it (a turn someone else read, a task's first)."""
        with self._lock:
            self._turns.pop(conversation, None)
            again = conversation in self._wanted and conversation not in self._driving
            if again:
                self._wanted.discard(conversation)
        if again:
            try:
                self.wake(sdk, conversation)
            except sdk.Failed as exc:
                sdk.log.warning(f"agent: could not look again at {conversation}: {exc}")

    def _exclusive(self, sdk):
        """The addresses of the tool members marked exclusive."""
        return {m["name"] for m in sdk.kinds.list("tool") if (m.get("meta") or {}).get("exclusive")}

    def _publish(self, sdk, conversation, event):
        try:
            sdk.conversations.publish(conversation, event)
        except sdk.Failed as exc:
            sdk.log.warning(f"agent: could not publish {event.get('type')}: {exc}")
        return event

    # --- the compaction hook -----------------------------------------------------------------------

    @capability("agent", kind="hook", points=["before_model"], order=10, label="compact a long transcript")
    def compact(self, sdk, event: dict) -> dict | None:
        """Before the model is called: when the messages exceed context_limit, or three quarters of what the
        turn's model can read when that is less, summarize the oldest half.

        Appends Compacted{summary, covers} to the conversation (the old nodes stay; read() folds
        them) and returns the shortened messages.

        Args:
            event: {"point": "before_model", "conversation", "messages", "tools", "step"}.

        Returns:
            {"messages": the shortened list} when it compacted, else None.
        """
        conversation, messages = event.get("conversation"), event.get("messages") or []
        if not conversation or compose.tokens(messages) <= self._limit(sdk, conversation):
            return None
        return self._compact(sdk, conversation, messages)

    def _limit(self, sdk, conversation):
        """The rough token count to compact above: the setting, or less when the turn's model reads less."""
        limit, state = self.settings["context_limit"], self._turns.get(conversation) or {}
        if "context" not in state:                       # asked once a turn: a backend may go to its provider for this
            try:
                profiles = sdk.llm.profiles()
                p = profiles.get(state.get("profile")) or next((v for v in profiles.values() if v["default"]), {})
                state["context"] = next((int(m["context"]) for m in sdk.llm.models()
                                         if (m["backend"], m["id"]) == (p.get("backend"), p.get("model"))), 0)
            except (sdk.Failed, TypeError, ValueError):
                state["context"] = 0                     # not known: the setting alone decides
        return min(limit, state["context"] * 3 // 4) if state["context"] > 0 else limit

    def _compact(self, sdk, conversation, messages):
        """Fold the older half of what came before this turn into a Compacted node; None when there is too little."""
        nodes = sdk.conversations.read(conversation)
        phase = sdk.conversations.phase(conversation)
        if phase["turn_open"]:                           # only what came before this turn
            nodes = [n for n in nodes if n["id"] != phase["turn"] and n["turn"] != phase["turn"]]
        speaking = [n for n in nodes if n["kind"] in compose.SPEAKING]
        if len(speaking) < 2:
            return None                                  # nothing to fold that would leave something behind
        last = speaking[max(1, len(speaking) // 2) - 1]
        if last["kind"] == "Compacted":
            return None                                  # only an earlier summary is old enough: nothing new to fold
        covered = nodes[: nodes.index(last) + 1]
        summary = self._summarize(sdk, covered)          # an earlier summary is in it; the new one starts where that did
        first = covered[0]["body"]["covers"][0] if covered[0]["kind"] == "Compacted" else covered[0]["id"]
        sdk.conversations.act(conversation, "Compacted", {"summary": summary, "covers": [first, last["id"]]})
        system = [m for m in messages[:1] if m.get("role") == "system"]
        return {"messages": system + compose.messages(sdk.conversations.read(conversation))}

    def _summarize(self, sdk, nodes):
        """One llm call: a summary of the nodes' transcript."""
        ask = [{"role": "system", "content": "Summarize the conversation below for someone who will continue it: "
                                             "what was asked, what was done, what was found, what is still open. "
                                             "Be concrete and brief."},
               {"role": "user", "content": compose.transcript(nodes)}]
        text = []
        for ev in sdk.llm.chat(ask, [], ""):
            if ev.get("type") == "done":
                return ev.get("text") or "".join(text)
            if ev.get("type") == "text":
                text.append(str(ev.get("delta") or ""))
        return "".join(text)


def _free(sdk, folder, name):
    """folder/name, or folder/name (2), (3)... with the extension kept, whichever is not taken."""
    stem, dot, ext = name.rpartition(".") if "." in name.strip(".") else (name, "", "")
    path, n = f"{folder}/{name}", 1
    while sdk.fs.exists(path):
        n += 1
        path = f"{folder}/{stem} ({n}){dot}{ext}"
    return path
