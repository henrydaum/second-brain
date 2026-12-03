"""Chat: the agent's conversations in the web front end, at /chat.

/chat is the main chat and /chat?c=<id> any chat. The page (pages/index) reads and acts through this plugin's
members of the kind "page", which pass on to the agent (say, stop, undo, compact...), the conversations, and,
when they run, subagents (tasks), file_tracker, llm (the model picker) and timekeeper (schedules). What a chat shows is
worked out from its nodes in view.py.

It is a front end too: it follows conversations for its page, so a chat open there raises no notice when its
turn ends. The notices themselves are shown by the other front ends.
"""

import base64
import secrets
import time
from threading import Lock

from kernel import Plugin, capability

from . import view

PART = 2 * 1024 * 1024                         # bytes of an attachment in one call (as base64 it fits a request)
UPLOAD_LIFE = 3600                             # seconds an unfinished attachment's scratch file is kept
UPLOADS = "uploads"                            # the workspace folder attachments land in


class Chat(Plugin):
    name = "chat"
    description = "The agent's chats in the web front end: the main chat, side chats, and each chat's tasks and files."
    requires = ["agent", "conversations"]

    def on_load(self, sdk):
        self._lock = Lock()
        self._uploads = {}                       # token -> {"temp", "name", "at"}: attachments still arriving

    @capability("chat", kind="frontend")
    def show(self, sdk, event: dict) -> None:
        """A chat followed on this plugin's page counts as shown; notices are for the other front ends."""
        return None

    # --- what the page reads ----------------------------------------------------------------------

    @capability("chat", kind="page")
    def chats(self, sdk) -> dict:
        """The chats for the left panel: {main, chats}: main is the main chat, chats the side chats (archived ones
        too), each {conversation, title, created, updated, archived, running}. Tasks are not here: they belong to
        the chat that started them (until one is made a side chat)."""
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
        return out

    @capability("chat", kind="page")
    def transcript(self, sdk, conversation: str = "", before: str = "", count: int = 150) -> dict:
        """A chat as the page shows it, read from its end: {conversation, title, kind, main, profile, archived,
        running, tasks_running, items, more, before}. items are view.items'; before is what to give for the page
        before them (more says there is one). conversation "" is the main chat."""
        conversation = conversation or sdk.agent.main()
        info = sdk.conversations.info(conversation)
        got = _own(sdk.conversations.tail(conversation, max(10, min(int(count), 400)), before), info)
        nodes = view.whole_turns(got["nodes"], got["more"])
        more = got["more"] or len(nodes) < len(got["nodes"])
        kind = info["meta"].get("kind") or "side"
        try:
            running_tasks = sum(t["state"] == "running" for t in sdk.subagents.tasks(conversation)) if kind != "task" else 0
        except sdk.Failed:                               # no subagents plugin: no tasks
            running_tasks = 0
        return {"conversation": conversation, "title": info["title"], "kind": kind, "main": kind == "main",
                "parent": info["meta"].get("parent") or "", "profile": str(info["meta"].get("profile") or ""),
                "archived": bool(info["meta"].get("archived")), "running": conversation in sdk.agent.active(),
                "tasks_running": running_tasks, "items": view.items(nodes), "more": more,
                "before": nodes[0]["id"] if nodes and more else ""}

    @capability("chat", kind="page", shared=True)
    def follow(self, sdk, conversation: str):
        """What happens in a chat as it happens, for its page: {type: "ready"} first; then "changed" (a node landed,
        or the chat moved back or forward: read again), "text" and "reasoning" {delta} as the model writes,
        "tool" {label} when a tool starts, "done" when a turn ends."""
        yield {"type": "ready"}
        labels = None
        for item in sdk.conversations.follow(conversation):
            kind = item.get("type")
            if "kind" in item or kind in ("undo", "redo"):
                yield {"type": "changed", "kind": item.get("kind") or kind}
            elif kind in ("text", "reasoning"):
                yield {"type": kind, "delta": str(item.get("delta") or "")}
            elif kind == "tool_call":
                name = str(item.get("name") or "")
                labels = labels if labels is not None and name in labels else _labels(sdk)
                yield {"type": "tool", "label": labels.get(name) or name.replace("__", " ")}
            elif kind == "done":
                yield {"type": "done", "reason": item.get("reason")}

    @capability("chat", kind="page")
    def detail(self, sdk, conversation: str, turn: str = "") -> dict:
        """What the right panel shows of a chat: {plan, tasks, turn, steps, files}.

        plan is the chat's todo list ([{text, status}]); tasks the chat's tasks (subagents.tasks); steps
        the tool calls of 'turn' (the latest when ""), each with the files it touched; files the chat's files
        ([{path, name, folder, change, via, mentioned, shown, turns, calls}]), [] without the file_tracker plugin."""
        info = sdk.conversations.info(conversation)
        nodes = _own(sdk.conversations.tail(conversation, 400), info)["nodes"]
        turn = turn or view.latest_turn(nodes)
        steps = view.steps(nodes, turn) if turn else []
        try:
            files = [{**f, "name": view.base_name(f["path"]), "folder": view.folder_of(f["path"])}
                     for f in sdk.file_tracker.list(conversation)]
        except sdk.Failed:                               # no file_tracker plugin: no files
            files = []
        labels = _labels(sdk)
        for step in steps:
            step["label"] = labels.get(step["tool"]) or step["tool"].replace("__", " ")
            step["files"] = [f for f in files if step["id"] in f["calls"]]
        try:
            tasks = sdk.subagents.tasks(conversation)
        except sdk.Failed:                               # no subagents plugin: no tasks
            tasks = []
        try:
            plan = sdk.tools.plan(conversation)
        except sdk.Failed:                               # no tools plugin: no plan
            plan = []
        return {"plan": plan, "tasks": tasks, "turn": turn, "steps": steps, "files": files}

    @capability("chat", kind="page")
    def models(self, sdk, conversation: str = "") -> dict:
        """The model profiles to choose from, and the chat's: {profiles: [{name, model, default}], chosen}: chosen is
        "" for the default."""
        found = sdk.llm.profiles()
        chosen = str(sdk.conversations.info(conversation)["meta"].get("profile") or "") if conversation else ""
        return {"profiles": [{"name": n, "model": p.get("model") or "", "default": bool(p.get("default"))}
                             for n, p in found.items()], "chosen": chosen if chosen in found else ""}

    @capability("chat", kind="page")
    def modes(self, sdk) -> list:
        """The approval modes (approvals.modes): [{name, provider, description, current}]."""
        return sdk.approvals.modes()

    @capability("chat", kind="page")
    def schedules(self, sdk) -> list:
        """The scheduled jobs (timekeeper.jobs_list); [] without the timekeeper plugin."""
        try:
            return sdk.timekeeper.jobs_list()
        except sdk.Failed:
            return []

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
    def undo(self, sdk, conversation: str, to: str) -> dict:
        """Take a chat back to an earlier node (agent.undo: in the main chat the files go back too)."""
        return sdk.agent.undo(conversation, to)

    @capability("chat", kind="page")
    def redo(self, sdk, conversation: str) -> dict:
        """Bring back what the newest undo took back (agent.redo)."""
        return sdk.agent.redo(conversation)

    @capability("chat", kind="page")
    def compact(self, sdk, conversation: str) -> dict:
        """Summarize the older half of a chat for the model now (agent.compact); the person still sees all of it."""
        return sdk.agent.compact(conversation)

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
    def archive(self, sdk, conversation: str, archived: bool = True) -> None:
        """Put a side chat away (or bring it back); the main chat stays."""
        if sdk.conversations.info(conversation)["meta"].get("kind") == "main":
            raise sdk.Failed("the main chat stays; only side chats are archived", "illegal")
        sdk.conversations.set(conversation, "archived", True if archived else None)

    @capability("chat", kind="page")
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

    # --- tasks and schedules (the subagents and timekeeper plugins) -----------------------------------

    @capability("chat", kind="page")
    def end_task(self, sdk, task: str, reason: str = "") -> None:
        """The person stops a task for good (subagents.end), until something is said to it."""
        sdk.subagents.end(task, reason)

    @capability("chat", kind="page")
    def reopen_task(self, sdk, task: str) -> None:
        """Open an ended task again (subagents.reopen)."""
        sdk.subagents.reopen(task)

    @capability("chat", kind="page")
    def make_side_chat(self, sdk, task: str) -> None:
        """Make a task a side chat of its own (subagents.make_side)."""
        sdk.subagents.make_side(task)

    @capability("chat", kind="page")
    def report_back(self, sdk, task: str) -> None:
        """Send a task's latest answer to the chat that started it, which answers it (subagents.report)."""
        sdk.subagents.report(task)

    @capability("chat", kind="page")
    def add_schedule(self, sdk, prompt: str, when: str, title: str = "") -> str:
        """Schedule a task (timekeeper.schedule): what it says it scheduled."""
        return sdk.timekeeper.schedule(prompt, when, title)

    @capability("chat", kind="page")
    def remove_schedule(self, sdk, job: str) -> str:
        """Remove a scheduled job, by its number or title (timekeeper.unschedule)."""
        return sdk.timekeeper.unschedule(job)


def _entry(c, busy):
    return {"conversation": c["conversation"], "title": c["title"], "created": c["created"],
            "updated": c.get("updated") or c["created"], "archived": bool(c["meta"].get("archived")),
            "running": c["conversation"] in busy}


def _own(got, info):
    """What tail gave, less what a task shares with the chat that started it: a task forked from that chat
    shows (and plans) from the fork on."""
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
