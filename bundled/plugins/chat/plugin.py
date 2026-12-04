"""Chat: the agent's conversations in the web front end, at /chat.

/chat is the main chat and /chat?c=<id> any chat. The page (pages/index) reads and acts through this plugin's
members of the kind "page", which pass on to the agent (say, stop), the conversations, and, when they run,
subagents (tasks), file_tracker (the files a chat touched), llm (the model picker), approvals (the mode picker),
timekeeper (scheduled jobs) and viewer (a file the agent shows in its answer, drawn by the kit's file.js). What a chat shows is worked out from its nodes in view.py.

Its settings are the person's taste in small things the page does (prefs): where the chat scrolls when they
send, and which key sends.

It is a front end too: it follows conversations for its page, so a chat open there raises no notice when its
turn ends. The notices themselves are shown by the other front ends. It hears every change to a conversation
(@observe), so the page's lists of chats, tasks and jobs follow them through one stream (watch).
"""

import base64
import secrets
import time
from threading import Condition, Event, Lock

from kernel import Plugin, capability, observe, when_closed

from . import view

PART = 2 * 1024 * 1024                         # bytes of an attachment in one call (as base64 it fits a request)
UPLOAD_LIFE = 3600                             # seconds an unfinished attachment's scratch file is kept
UPLOADS = "uploads"                            # the workspace folder attachments land in
EDITED = ("changed", "deleted")                # what a turn did to a file for its answer to show it
QUIET = 0.5                                    # seconds watch waits after a change, so a burst is one event
WAIT = 60                                      # seconds a watch waits before looking whether it should still
LISTED = ("UserSaid", "TurnBegan", "TurnEnded", "SubagentSpawned", "SubagentReturned")   # nodes the lists show


class Chat(Plugin):
    name = "chat"
    description = "The agent's chats in the web front end: the main chat, side chats, and each chat's tasks and files."
    requires = ["agent", "conversations"]
    settings = {
        "after_sending": {"type": "string", "default": "top", "oneOf": [
            {"const": "top", "title": "Your message at the top, the answer filling in below it"},
            {"const": "follow", "title": "Follow the answer to its end as it is written"}],
            "description": "Where a chat scrolls when you send something. 'top' moves your message up near the top and "
                           "keeps still while the answer is written under it, so you read it from its start; "
                           "'follow' keeps the chat at its end, with the newest words in view."},
        "enter_sends": {"type": "boolean", "default": True,
                        "description": "Enter sends a message and Shift+Enter starts a new line. Off: Ctrl+Enter sends, "
                                       "and Enter starts a new line."},
    }

    def on_load(self, sdk):
        self._lock = Lock()
        self._uploads = {}                       # token -> {"temp", "name", "at"}: attachments still arriving
        self._heard = Condition()
        self._count = 0                          # changes heard so far; a watcher waits for this to move
        self._closing = False

    def on_unload(self, sdk):
        with self._heard:
            self._closing = True
            self._heard.notify_all()

    @capability("chat", kind="frontend")
    def show(self, sdk, event: dict) -> None:
        """A chat followed on this plugin's page counts as shown; notices are for the other front ends."""
        return None

    @observe("conversations.create", "conversations.act", "conversations.set", "conversations.title",
             "conversations.delete", "conversations.fork", "conversations.undo", "conversations.redo", "timekeeper.*")
    def heard(self, sdk, event):
        """Something changed a conversation or a scheduled job: wake the pages watching. Of the nodes, only those
        that change what the lists show (a turn begins or ends, words are said, a task starts or reports)."""
        args = event.get("args") or {}
        if event["observed"] == "conversations.act" and args.get("kind") not in LISTED:
            return
        if event["ok"]:
            with self._heard:
                self._count += 1
                self._heard.notify_all()

    # --- what the page reads ----------------------------------------------------------------------

    @capability("chat", kind="page", shared=True)
    def watch(self, sdk):
        """Yields {"type": "changed"} when any conversation or scheduled job changes (at most every half second),
        until the page goes: the page reads its lists of chats, tasks and jobs again."""
        gone = Event()

        def close():
            gone.set()
            with self._heard:
                self._heard.notify_all()

        when_closed(close)
        with self._heard:
            seen = self._count
        while not gone.is_set():
            with self._heard:
                self._heard.wait_for(lambda: self._count != seen or gone.is_set() or self._closing, WAIT)
                if self._closing:
                    return
                moved, seen = self._count != seen, self._count
            if moved and not gone.is_set():
                yield {"type": "changed"}
                gone.wait(QUIET)

    @capability("chat", kind="page")
    def chats(self, sdk) -> dict:
        """The chats for the left panel: {main, chats}: main is the main chat, chats the side chats, newest first,
        each {conversation, title, created, updated, running}. Tasks are not here: they belong to the chat that
        started them (until one is made a side chat)."""
        main, busy = sdk.agent.main(), set(sdk.agent.active())
        out = {"main": None, "chats": []}
        for c in sdk.conversations.list():
            if c["meta"].get("kind") == "task":
                continue
            entry = _entry(c, busy)
            if c["conversation"] == main:
                out["main"] = entry
            else:
                out["chats"].append(entry)
        if out["main"] is None:                          # older than the newest 500
            info = sdk.conversations.info(main)
            out["main"] = _entry({**info, "updated": info["created"]}, busy)
        out["chats"].sort(key=lambda c: c["updated"], reverse=True)
        return out

    @capability("chat", kind="page")
    def transcript(self, sdk, conversation: str = "", before: str = "", count: int = 150) -> dict:
        """A chat as the page shows it, read from its end: {conversation, title, kind, main, profile, running,
        items, more, before, files, task}.

        items are view.items', each turn's last item with the files that turn changed or deleted (files: paths),
        and a running turn's calling as the tools' labels ("read a file");
        before is what to give for the page before them (more says there is one); files are the files these
        turns changed or named (file_tracker.list, as files() gives them; the Files tab reads the whole list
        there); task is, for a task, {number, state, why,
        plan, stopped_by, scheduled, asked_by, parent} (subagents.tasks), else None. conversation "" is the main chat."""
        conversation = conversation or sdk.agent.main()
        info = sdk.conversations.info(conversation)
        got = _own(sdk.conversations.tail(conversation, max(10, min(int(count), 400)), before), info)
        nodes = view.whole_turns(got["nodes"], got["more"])
        more = got["more"] or len(nodes) < len(got["nodes"])
        kind = info["meta"].get("kind") or "side"
        turns = {n["turn"] for n in nodes if n.get("turn")} | {n["id"] for n in nodes if n["kind"] == "UserSaid"}
        files = self._files(sdk, conversation, sorted(turns))
        items = view.items(nodes)
        last = {}
        for item in items:
            if item["type"] == "turn":
                item["files"] = []
                last[item["turn"]] = item
        for turn, item in last.items():                  # what this turn itself left changed or deleted
            item["files"] = [f["path"] for f in self._files(sdk, conversation, [turn]) if f["change"] in EDITED] if files else []
            if item["calling"]:
                labels = _labels(sdk)
                item["calling"] = [_label(labels, name) for name in item["calling"]]
        task = None
        if kind == "task":
            parent = info["meta"].get("parent") or ""
            found = next(iter(self._tasks(sdk, parent, task=conversation)), {})
            task = {k: found.get(k) for k in ("number", "state", "why", "plan", "stopped_by", "scheduled", "asked_by")}
            task["parent"] = parent
        return {"conversation": conversation, "title": info["title"], "kind": kind, "main": kind == "main",
                "profile": str(info["meta"].get("profile") or ""), "running": conversation in sdk.agent.active(),
                "items": items, "more": more, "before": nodes[0]["id"] if nodes and more else "",
                "files": files, "task": task}

    @capability("chat", kind="page", shared=True)
    def follow(self, sdk, conversation: str):
        """What happens in a chat as it happens, for its page: {type: "ready"} first; then "changed" (a node landed,
        or the chat moved back or forward: read again), "text" and "reasoning" {delta} as the model writes,
        "tool" {label} when a tool starts (the transcript's calling says which still run), "done" when a turn
        ends."""
        yield {"type": "ready"}
        labels = None
        for item in sdk.conversations.follow(conversation):
            kind = item.get("type")
            if item.get("kind") == "ToolCalled":                  # appended as the tool starts, whatever the backend
                name = str((item.get("body") or {}).get("tool") or "")
                labels = labels if labels is not None and name in labels else _labels(sdk)
                yield {"type": "tool", "label": _label(labels, name)}
            if "kind" in item or kind in ("undo", "redo", "deleted"):
                yield {"type": "changed", "kind": item.get("kind") or kind}
            elif kind in ("text", "reasoning"):
                yield {"type": kind, "delta": str(item.get("delta") or "")}
            elif kind == "done":
                yield {"type": "done", "reason": item.get("reason")}

    @capability("chat", kind="page")
    def tasks(self, sdk, conversation: str, done: int = 20) -> dict:
        """The tasks a chat started (subagents.tasks), less a schedule's runs, which the jobs list: {tasks, done}:
        tasks are every one not done (stopped) and the newest 'done' of those done, oldest first; done is how
        many are done in all. No tasks without the subagents plugin."""
        found = self._tasks(sdk, conversation, scheduled=False)
        finished = [t for t in found if t["state"] == "stopped"]
        shown = {t["task"] for t in finished[-max(0, int(done)):]} if int(done) > 0 else set()
        return {"tasks": [t for t in found if t["state"] != "stopped" or t["task"] in shown], "done": len(finished)}

    @capability("chat", kind="page")
    def files(self, sdk, conversation: str, count: int = 25) -> dict:
        """A chat's files for the Files tab, newest first: {files, more}: files are the 'count' touched last
        (0 for all), each file_tracker.list's entry with name, folder and where (the folder inside the
        workspace, "" for its top, or the whole folder outside it); more is how many older ones were left out.
        Nothing without the file_tracker plugin."""
        found = sorted(self._files(sdk, conversation), key=lambda f: f["at"], reverse=True)
        count = int(count)
        shown = found[:count] if count > 0 else found
        return {"files": shown, "more": len(found) - len(shown)}

    @capability("chat", kind="page")
    def models(self, sdk, conversation: str = "") -> dict:
        """The model profiles to choose from, and the chat's: {profiles: [{name, model, default}], chosen}: chosen is
        "" for the default."""
        found = sdk.llm.profiles()
        chosen = str(sdk.conversations.info(conversation)["meta"].get("profile") or "") if conversation else ""
        return {"profiles": [{"name": n, "model": p.get("model") or "", "default": bool(p.get("default"))}
                             for n, p in found.items()], "chosen": chosen if chosen in found else ""}

    @capability("chat", kind="page")
    def prefs(self, sdk) -> dict:
        """The person's taste in how the page behaves (this plugin's settings): {after_sending, enter_sends}."""
        return {"after_sending": self.settings["after_sending"], "enter_sends": bool(self.settings["enter_sends"])}

    @capability("chat", kind="page")
    def modes(self, sdk) -> list:
        """The approval modes (approvals.modes): [{name, provider, description, current}]."""
        return sdk.approvals.modes()

    @capability("chat", kind="page")
    def schedules(self, sdk) -> dict:
        """The scheduled jobs (timekeeper.jobs_list): {on, jobs}; on is False without the timekeeper plugin."""
        try:
            return {"on": True, "jobs": sdk.timekeeper.jobs_list()}
        except sdk.Failed:
            return {"on": False, "jobs": []}

    # --- what the page does -----------------------------------------------------------------------

    @capability("chat", kind="page")
    def send(self, sdk, conversation: str, text: str, attachments: list | None = None) -> dict:
        """The person says something in a chat, with files attach() put in the workspace; the agent answers it
        (agent.say). Said while a turn runs, that turn takes it in."""
        node = sdk.agent.say(conversation, text, attachments)
        return {"id": node["id"]}

    @capability("chat", kind="page")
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
            up = {"temp": sdk.fs.temp(), "name": _clean(name), "at": time.time()}
            token = secrets.token_hex(8)
            sdk.fs.write_bytes(up["temp"], chunk)
        else:
            sdk.fs.write_bytes(up["temp"], chunk, mode="append")
        up["at"] = time.time()
        if not last:
            with self._lock:
                self._uploads[token] = up
            return {"token": token}
        with self._lock:                                          # the name chosen and taken as one step: two
            self._uploads.pop(token, None)                        # "image.png" at once get two names
            try:
                path = _free(sdk, UPLOADS, up["name"])
                sdk.fs.write(path, "")                            # makes the folder
                sdk.fs.move(up["temp"], path)
            except (sdk.Failed, sdk.Denied):
                try:
                    sdk.fs.delete(up["temp"])
                except (sdk.Failed, sdk.Denied):
                    pass
                raise
        return {"path": sdk.fs.stat(path)["path"]}

    @capability("chat", kind="page")
    def halt(self, sdk, conversation: str) -> bool:
        """Stop the turn running in a chat (agent.stop); a message sets it going again. A task stopped so is paused
        (subagents.pause): nothing goes back to the chat that started it."""
        if sdk.conversations.info(conversation)["meta"].get("kind") == "task":
            sdk.subagents.pause(conversation)
            return True
        return sdk.agent.stop(conversation)

    @capability("chat", kind="page")
    def new_chat(self, sdk) -> str:
        """Start a side chat; its id."""
        return sdk.conversations.create("", meta={"kind": "side"})

    @capability("chat", kind="page")
    def rename(self, sdk, conversation: str, title: str) -> None:
        """Name a chat."""
        if not isinstance(title, str) or not title.strip():
            raise sdk.Failed("give the chat a name", "invalid_argument")
        sdk.conversations.title(conversation, title)

    @capability("chat", kind="page")
    def delete(self, sdk, conversation: str) -> None:
        """Delete a side chat for good, with its tasks. The main chat stays; a chat with a turn running (its own
        or a task's) is refused until it stops."""
        kind = sdk.conversations.info(conversation)["meta"].get("kind")
        if kind == "main":
            raise sdk.Failed("the main chat stays; only side chats are deleted", "illegal")
        if kind == "task":
            raise sdk.Failed("a task goes with the chat that started it", "illegal")
        tasks = [c["conversation"] for c in sdk.conversations.list(kind="task", parent=conversation)]
        busy = set(sdk.agent.active())
        if busy & {conversation, *tasks}:
            raise sdk.Failed("something is still running in that chat; stop it first", "busy")
        for task in tasks:
            sdk.conversations.delete(task)
        sdk.conversations.delete(conversation)

    @capability("chat", kind="page")
    def choose_model(self, sdk, conversation: str, profile: str = "") -> None:
        """The model profile a chat's turns use from now on; "" for the default."""
        if profile and profile not in sdk.llm.profiles():
            raise sdk.Failed(f"no model profile {profile!r}", "not_found")
        sdk.conversations.set(conversation, "profile", profile or None)

    @capability("chat", kind="page")
    def choose_mode(self, sdk, name: str) -> str:
        """Choose the approval mode for everything (approvals.set_mode): loosening it asks the person."""
        return sdk.approvals.set_mode(name)

    # --- files, as the viewer plugin reads them (for the kit's file.js) -----------------------------------

    @capability("chat", kind="page")
    def view_describe(self, sdk, path: str) -> dict:
        """What a file is, for a preview (viewer.describe)."""
        return sdk.viewer.describe(path)

    @capability("chat", kind="page")
    def view_text(self, sdk, path: str, limit: int = 0) -> dict:
        """A text file's text, or its start (viewer.text)."""
        return sdk.viewer.text(path, limit)

    @capability("chat", kind="page")
    def view_file(self, sdk, path: str, offset: int = 0, length: int = 0) -> dict:
        """A file's bytes, a window at a time, for sb.url (viewer.file)."""
        return sdk.viewer.file(path, offset, length)

    # --- tasks and schedules (the subagents and timekeeper plugins) -----------------------------------

    @capability("chat", kind="page")
    def task_done(self, sdk, task: str, done: bool = True) -> None:
        """The person marks a task done (subagents.end: a turn it runs is cut short) or not done (subagents.reopen).
        Saying something to a done task opens it again too."""
        if done:
            sdk.subagents.end(task)
        else:
            sdk.subagents.reopen(task)

    @capability("chat", kind="page")
    def make_side_chat(self, sdk, task: str) -> None:
        """Make a task a side chat of its own (subagents.make_side)."""
        sdk.subagents.make_side(task)


    @capability("chat", kind="page")
    def pause_schedule(self, sdk, job: int, paused: bool = True) -> None:
        """Pause or resume a job (timekeeper.pause)."""
        sdk.timekeeper.pause(job, paused)

    @capability("chat", kind="page")
    def run_schedule(self, sdk, job: int) -> dict:
        """Run a job now, once (timekeeper.run_now): the task it started."""
        return sdk.timekeeper.run_now(job)

    @capability("chat", kind="page")
    def remove_schedule(self, sdk, job: int) -> None:
        """Remove a job (timekeeper.remove); the tasks it started stay."""
        sdk.timekeeper.remove(job)

    # --- helpers ------------------------------------------------------------------------------------

    def _files(self, sdk, conversation, turns=None):
        try:
            found = sdk.file_tracker.list(conversation, turns=turns)
        except sdk.Failed:                               # no file_tracker plugin: no files
            return []
        root = str(sdk.paths.get("workspace")).replace("\\", "/").rstrip("/").lower() + "/"
        out = []
        for f in found:
            folder = view.folder_of(f["path"])
            plain = folder.replace("\\", "/")
            where = plain[len(root):] if plain.lower().startswith(root) else folder
            out.append({**f, "name": view.base_name(f["path"]), "folder": folder, "where": where})
        return out

    def _tasks(self, sdk, conversation, scheduled=None, task=""):
        try:
            return sdk.subagents.tasks(conversation, scheduled=scheduled, task=task) if conversation else []
        except sdk.Failed:                               # no subagents plugin: no tasks
            return []


def _entry(c, busy):
    return {"conversation": c["conversation"], "title": c["title"], "created": c["created"],
            "updated": c.get("updated") or c["created"], "running": c["conversation"] in busy}


def _own(got, info):
    """What tail gave, less what a task shares with the chat that started it: a task forked from that chat
    shows from the fork on."""
    start = info["forked_at"] if info["meta"].get("kind") == "task" else ""
    ids = [n["id"] for n in got["nodes"]]
    if start and start in ids:
        return {**got, "nodes": got["nodes"][ids.index(start) + 1:], "more": False}
    return got


def _labels(sdk):
    """Every tool's model-facing name -> its label ("read a file"), as the agent offers them."""
    try:
        members = sdk.kinds.list("tool")
    except sdk.Failed:
        return {}
    methods = [m.get("method") or m["name"].rpartition(".")[2] for m in members]
    labels = {}
    for m, method in zip(members, methods):
        label = m.get("label") or ""
        labels.setdefault(method, label or method)               # the short name the model sees, mostly
        labels[m["name"].replace(".", "__")] = label or method   # and the long one, when two tools share it
    return labels


def _label(labels, name):
    """A tool's label, from _labels, by the name the model called it ("read a file")."""
    return labels.get(name) or name.replace("__", " ")


def _clean(name):
    """A file's name as every system can keep it: no folder, no character Windows refuses in a name (a
    colon, a question mark...), no dot or space at its end; "file" when nothing is left."""
    name = view.base_name(str(name or ""))
    name = "".join("_" if c in '\\/:*?"<>|' or ord(c) < 32 else c for c in name).strip().rstrip(". ")
    return name[:200] or "file"


def _free(sdk, folder, name):
    """folder/name, or folder/name (2), (3)... with the extension kept, whichever is not taken."""
    stem, dot, ext = name.rpartition(".") if "." in name.strip(".") else (name, "", "")
    path, n = f"{folder}/{name}", 1
    while sdk.fs.exists(path):
        n += 1
        path = f"{folder}/{stem} ({n}){dot}{ext}"
    return path
