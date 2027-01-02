"""Conversations: an append-only log of typed actions, one head per conversation.

A conversation is a DAG of nodes, each pointing at its parent; the head says
where the conversation is now. Its meta is what its users keep about it (set,
info): by convention "kind" ("main": the one main chat, "side", "task"),
"parent" (a task's: the conversation that started it), "profile" (the llm
profile its turns use). Every change goes through `act`: the action is
checked against the derived phase (actions.py), appended, the head moved, and
the hooks fired. `follow` is a stream of nodes as they land plus the ephemeral
events `publish` sends (model tokens, tool progress), never stored.

Kinds defined here:
  hook      `def h(self, sdk, event)` with points=[...] (action kinds, or
            before_tool, after_tool, turn_ending) and order.
  frontend  closed; `show(self, sdk, event)`: where a notice goes. A front end that follows a
            conversation is "showing" it (see showing()); when a turn ends in a conversation no
            front end is showing, every front end gets one {"type": "notice"} event — never the
            conversation's nodes or tokens, which only its followers see. notify() sends one of any
            plugin's; one marked "push": true is for the person's devices too (the push plugin, a
            front end, sends it on; the rest show it as any other).
"""

import json
from collections import deque
from threading import Condition, Event, Lock, RLock

from kernel import Plugin, capability, when_closed

from . import dag
from .actions import KINDS, derive, make

AGENT_POINTS = ("turn_starting", "before_tool", "after_tool", "turn_ending")
POINTS = KINDS + AGENT_POINTS
KEEP = 1000                      # ephemeral items kept per conversation for slow followers
PATHS_KEPT = 16                  # conversations whose path is kept in memory, the most recently used
SAID_PAGE = 200                  # nodes read at a time, back from the head, for what was said
NOTICE_TEXT = 500                # characters of a turn's final text a notice carries
UNTITLED = "New conversation"    # the title of a conversation nobody has named and nobody has spoken in yet
TITLE_WORDS = 40                 # at most this many characters of the first words make an automatic title
META_SIZE = 16 * 1024            # characters a conversation's meta may hold, as JSON
ASKS = ("ask_question", "tools__ask_question")      # the tool the agent asks the person with, by both its names (said)
ANSWERED = "The person answered: "                  # and how its answer begins


class Conversations(Plugin):
    name = "conversations"
    description = "Conversations as append-only logs of typed actions: create, act, read, fork, undo, follow."
    requires = ["db"]
    kinds = {
        "hook": {
            "description": "Runs when a conversation changes: def h(self, sdk, event) with points=[...] naming "
                           "action kinds (UserSaid, TurnEnded...) or turn_starting, before_tool, after_tool, "
                           "turn_ending; event is {point, conversation, node, phase} for an action, or what the "
                           "agent sends (turn_starting: {conversation, turn, words}, words being the nodes the turn "
                           "answers). Runs in 'order', then by name; a handler that raises is logged and skipped. "
                           "The agent reads replies: turn_starting {note, end} (end: no model call this turn), "
                           "before_tool {deny, args}, after_tool {result, note}, turn_ending {send_back}.",
            "params": ["event"],
            "meta": {"points": [], "order": 100},
        },
        "frontend": {
            "description": "Shows the person what happened: show(self, sdk, event) gets {type, conversation, ...}. "
                           "When a turn ends in a conversation no front end follows, every member gets one "
                           "{type: 'notice', conversation, title, text, reason, origin}. A member that follows a "
                           "conversation (conversations.follow) is showing it: it gets that conversation's nodes "
                           "and events from the stream, and no notice for it.",
            "methods": {"show": ["event"]},
            "meta": {"display_name": "", "supports_streams": False},
            "closed": True,
        },
    }

    def on_install(self, sdk):
        dag.install(sdk)

    def on_uninstall(self, sdk):
        dag.uninstall(sdk)

    def on_load(self, sdk):
        dag.install(sdk)                             # an install from before a table was added (redo)
        self._lock = Lock()                          # one appender at a time: legality and head move as one step
        self._channels = {}                          # conversation -> {cond, seq, items, followers}
        self._warned = set()                         # hook members with an unknown point, logged once
        self._paths = {}                             # conversation -> the path to its head as last seen (nodes never
        self._paths_lock = Lock()                    # change once written): each step no longer reads the whole log
        self._reading = RLock()                      # one reads a whole path at a time: the rest find it kept

    # --- the log ---------------------------------------------------------------------------

    @capability("conversations", label="start a conversation")
    def create(self, sdk, title: str = "", meta: dict | None = None) -> str:
        """Start an empty conversation.

        Args:
            title: A name for it. Empty: it is called "New conversation" until the person's first
                message is appended, whose first words (at most 40 characters) become its title.
            meta: What to keep about it, e.g. {"kind": "side"} (see set).

        Returns:
            The new conversation's id.
        """
        conversation = dag.new_id("c")
        dag.create(sdk, conversation, " ".join(str(title).split()), meta=_meta(sdk, meta))
        return conversation

    @capability("conversations", label="read what is kept about a conversation")
    def info(self, sdk, conversation: str) -> dict:
        """A conversation's title, head and meta.

        Args:
            conversation: The conversation's id.

        Returns:
            {conversation, title, head, created, parent_conversation, forked_at, meta}: forked_at is the
            parent's node a fork starts after ("" for one that is not a fork, or was forked at the root).
        """
        row = self._head_row(sdk, conversation)
        return {k: row[k] for k in ("conversation", "head", "created", "parent_conversation", "meta")} | \
            {"forked_at": row.get("forked_at") or ""} | \
            {"title": _shown(row.get("title"))}

    @capability("conversations", label="keep something about a conversation")
    def set(self, sdk, conversation: str, key: str, value=None) -> dict:
        """Keep one value in a conversation's meta, or drop it.

        By convention: "kind" ("main", "side" or "task"), "parent" (a task's conversation of origin),
        "profile" (the llm profile its turns use); the subagents plugin keeps a task's "number", "asked",
        "ended", "stopped", "scheduled" and "job" (a schedule's run: the timekeeper's job id) and a side
        chat's "from".

        Args:
            conversation: The conversation's id.
            key: The name, e.g. "profile".
            value: Any JSON value; None drops the key.

        Returns:
            The meta now.
        """
        if not isinstance(key, str) or not key.strip():
            raise sdk.Failed("the key must be a non-empty text", "invalid_argument")
        with self._lock:
            meta = dict(self._head_row(sdk, conversation)["meta"])
            if value is None:
                meta.pop(key, None)
            else:
                meta[key] = value
            dag.set_meta(sdk, conversation, _meta(sdk, meta))
        return meta

    @capability("conversations", label="append an action to a conversation")
    def act(self, sdk, conversation: str, kind: str, body: dict | None = None) -> dict:
        """Enact one action: check it is legal now, append its node, move the head, fire the hooks.

        The one door for every change. UserSaid and CommandRun are legal at any
        time; the agent's actions (ModelSaid, ToolCalled, ToolAnswered, Shown, TurnEnded,
        ApprovalAsked) only while a turn is open and from the caller that opened
        it; TurnBegan only while no turn is open; Compacted and Forked between
        turns; ToolAnswered only for a pending call_id. ContextNoted (the facts
        the model is told, e.g. the date) at any time, and mid-turn only from
        the caller that opened the turn.

        Args:
            conversation: The conversation's id.
            kind: The action kind: UserSaid, ModelSaid, ToolCalled, ToolAnswered, Shown, CommandRun, FormStep,
                ApprovalAsked, ApprovalAnswered, Compacted, ContextNoted, Forked, SubagentSpawned, SubagentReturned,
                TurnBegan, TurnEnded.
            body: The action's body, e.g. {"text": "hello"} for UserSaid.

        Returns:
            The node appended: {id, conversation, parent, kind, body, by, at, turn}.
            Raises Failed with code "illegal" (and the reason) when the action is not legal now,
            "invalid_argument" for a bad body, "not_found" for an unknown conversation.
        """
        return self._enact(sdk, conversation, kind, body)

    @capability("conversations", label="read a conversation")
    def read(self, sdk, conversation: str, until: str | None = None, folded: bool = True, since: str = "",
             kinds: list | None = None) -> list:
        """The nodes from the root to the head, in order, with compacted spans folded.

        A Compacted node stands in the place of the nodes it covers, which are skipped.

        Args:
            conversation: The conversation's id.
            until: Stop at this node (inclusive) instead of the head.
            folded: False keeps every node, the ones a Compacted node covers too. The main chat's are more than one
                call can hand back (16 MB): ask for a part, with since or kinds, or read back with tail.
            since: Start at this node (inclusive) instead of the root.
            kinds: Only nodes of these kinds.

        Returns:
            A list of node dicts.
        """
        path = self._path(sdk, conversation)
        ends = [n for n in (until, since or None) if n is not None]
        ids = [n["id"] for n in path] if ends else []
        for node in ends:
            if node not in ids:
                raise sdk.Failed(f"node {node!r} is not on the path of {conversation!r}", "not_found")
        path = path[ids.index(since) if since else 0:ids.index(until) + 1 if until is not None else None]
        return [n for n in (_fold(path) if folded else path) if not kinds or n["kind"] in kinds]

    @capability("conversations", label="read a conversation's phase")
    def phase(self, sdk, conversation: str) -> dict:
        """Where the conversation stands, derived from its path.

        Args:
            conversation: The conversation's id.

        Returns:
            {turn_open, turn, turn_by, awaiting ("model" | "tools" | None), pending_calls,
            open_approval, open_form, depth, head, path (the node ids, root first)}.
        """
        return derive(self._path(sdk, conversation))

    @capability("conversations", label="fork a conversation")
    def fork(self, sdk, conversation: str, at: str | None = None) -> str:
        """Start a new conversation whose head is a node of this one; nothing is copied.

        A Forked node is appended to the parent, so forking is legal only
        between turns on the parent.

        Args:
            conversation: The parent conversation's id.
            at: The node to fork at; the parent's head by default.

        Returns:
            The child conversation's id. Its title is the parent's with " (fork)" after it.
        """
        child = dag.new_id("c")

        def start(row, phase):                        # under the lock, once Forked is known to be legal
            head = row["head"] if at is None else at
            if head is not None and head not in phase["path"]:
                raise sdk.Failed(f"node {at!r} is not on the path of {conversation!r}", "not_found")
            dag.create(sdk, child, f"{_shown(row['title'])} (fork)", head=head, parent_conversation=conversation,
                       forked_at=head)

        self._enact(sdk, conversation, "Forked", {"child": child}, before=start)
        return child

    @capability("conversations", label="move a conversation back to an earlier node")
    def undo(self, sdk, conversation: str, to: str) -> dict:
        """Move the head back to an earlier node on its path. Nothing is deleted.

        Illegal while a turn is open. The abandoned tail stays in the log: redo
        comes back to it, until the person says something new here, and it can
        always be forked back into.

        Args:
            conversation: The conversation's id.
            to: The node to make the head; it must be on the current path.

        Returns:
            The phase after the move.
        """
        with self._lock:
            row = self._head_row(sdk, conversation)
            path = self._path_to(sdk, conversation, row["head"])
            phase = derive(path)
            if phase["turn_open"]:
                raise sdk.Failed("undo is not legal while a turn is open", "illegal")
            if to not in phase["path"]:
                raise sdk.Failed(f"node {to!r} is not on the path of {conversation!r}", "not_found")
            dag.set_head(sdk, conversation, to)
            if to != row["head"]:
                dag.push_redo(sdk, conversation, row["head"], to)
            phase = derive(path[:phase["path"].index(to) + 1])
        self._deliver(conversation, {"type": "undo", "conversation": conversation, "head": to})
        return phase

    @capability("conversations", label="redo what an undo took back")
    def redo(self, sdk, conversation: str) -> dict:
        """Move the head forward again to where the newest undo came from.

        Each undo can be redone once, newest first, until the person says something new in the
        conversation (a UserSaid forgets them all). What was recorded after the undo, such as the
        /undo command itself, is left off the path. Illegal while a turn is open.

        Args:
            conversation: The conversation's id.

        Returns:
            The phase after the move, with "undone_to": the node the undo had gone back to, so the
            nodes after it on the path are the ones that came back. Raises Failed "illegal" when
            there is nothing to redo.
        """
        with self._lock:
            row = self._head_row(sdk, conversation)
            phase = derive(self._path_to(sdk, conversation, row["head"]))
            if phase["turn_open"]:
                raise sdk.Failed("redo is not legal while a turn is open", "illegal")
            entry = dag.pop_redo(sdk, conversation)
            if entry is None or entry["undone_to"] not in phase["path"]:
                dag.clear_redo(sdk, conversation)        # gone stale: the conversation moved on another way
                raise sdk.Failed("nothing to redo here", "illegal")
            path = self._path_to(sdk, conversation, entry["head"])
            dag.set_head(sdk, conversation, entry["head"])
            phase = derive(path)
        self._deliver(conversation, {"type": "redo", "conversation": conversation, "head": entry["head"]})
        return {**phase, "undone_to": entry["undone_to"]}

    @capability("conversations", label="list the conversations")
    def list(self, sdk, kind: str = "", parent: str = "", meta: dict | None = None, before: float = 0) -> list:
        """The conversations, oldest first: the newest 500, of one kind or one parent's when asked.

        Args:
            kind: Only those whose meta "kind" is this ("main", "side", "task"); "" for all.
            parent: Only those whose meta "parent" is this conversation (its tasks); "" for all.
            meta: Only those whose meta has these values ({"scheduled": True}); a false value (false, null,
                "", 0) also matches a key that is missing.
            before: Only those made before this time: give the oldest one's created for the 500 before them.

        Returns:
            [{conversation, title, head, created, updated, parent_conversation, forked_at, meta}]: updated is
            when its last node was appended; an untitled conversation's title is "New conversation".
        """
        meta = {**({"kind": kind} if kind else {}), **({"parent": parent} if parent else {}), **(meta or {})}
        if not all(isinstance(k, str) and k.isidentifier() for k in meta):
            raise sdk.Failed("meta's keys are plain words", "invalid_argument")
        return [{**r, "title": _shown(r.get("title"))} for r in dag.list_heads(sdk, meta, float(before or 0))]

    @capability("conversations", label="delete a conversation")
    def delete(self, sdk, conversation: str) -> None:
        """Delete a conversation for good: it is no longer listed or read. Its nodes stay where another
        conversation still runs through them (a fork of it). Its followers are sent {"type": "deleted"}.

        Args:
            conversation: The conversation's id.
        """
        with self._lock:
            self._head_row(sdk, conversation)
            dag.delete(sdk, conversation)
        with self._paths_lock:
            self._paths.pop(conversation, None)
        self._deliver(conversation, {"type": "deleted", "conversation": conversation})
        with self._lock:
            chan = self._channels.get(conversation)
            if chan is not None and not chan["followers"]:
                del self._channels[conversation]

    @capability("conversations", label="read the end of a conversation")
    def tail(self, sdk, conversation: str, count: int = 100, before: str = "") -> dict:
        """The last nodes of a conversation's path, every one (nothing folded): for a long conversation,
        read from its end back, a page at a time.

        Args:
            conversation: The conversation's id.
            count: How many nodes, at most 500.
            before: Read the nodes before this one (the first of the last page) instead of from the head.

        Returns:
            {nodes: in order, root side first; more: whether nodes come before them}.
        """
        start = self._head_row(sdk, conversation)["head"]
        if before:
            node = dag.node(sdk, before)
            if node is None:
                raise sdk.Failed(f"no node {before!r}", "not_found")
            start = node["parent"]
        nodes, more = dag.tail(sdk, start, int(count))
        return {"nodes": nodes, "more": more}

    @capability("conversations", label="read what was said to the agent in a conversation")
    def said(self, sdk, conversation: str, count: int = 30) -> list:
        """What was said to the agent in a conversation, however many tool calls ago: the person's messages, and their
        answers to what it asked them with the tool ask_question. What a hook or a script added is left out.

        Args:
            conversation: The conversation's id.
            count: How many, the newest.

        Returns:
            In order, [{at, text, from, node, after}]: from is "" for the person, else what it came from ("agent" for
            another agent's words, a task's instruction among them, "schedule" for a job's) and node the computer it
            came from, when that is another one; after is the question it answers, or what the agent had last said
            ("" when it had said nothing since the message before).
        """
        out, message, answers, count = [], None, {}, max(int(count), 1)     # newest first, back from the head, and no
        for node in dag.back(sdk, self._head_row(sdk, conversation)["head"], SAID_PAGE):       # further than it takes
            kind, body = node["kind"], node["body"]
            person = kind == "UserSaid" and not body.get("hook") and not str(node["by"]).startswith("script:") \
                and str(body["text"]).strip()
            if person:
                message = None                            # nothing was said between it and the one after it
            if len(out) >= count and message is None and not answers:
                break
            if person:
                message = {"at": node["at"], "text": person, "from": body.get("from") or "",
                           "node": body.get("node") or "", "after": ""}
                out.append(message)
            elif kind == "ModelSaid" and message and str(body["text"]).strip():
                message["after"], message = str(body["text"]).strip(), None
            elif kind == "ToolAnswered" and str(body["result"] or "").startswith(ANSWERED):
                answers[body["call_id"]] = {"at": node["at"], "text": str(body["result"])[len(ANSWERED):], "from": "", "node": ""}
                out.append(answers[body["call_id"]])
            elif kind == "ToolCalled" and body["call_id"] in answers:      # what it answers, if that was a question
                answer, asked = answers.pop(body["call_id"]), str((body["args"] or {}).get("question") or "")
                if body["tool"] in ASKS and asked:
                    answer["after"] = asked
                else:
                    out.remove(answer)
        return [m for m in reversed(out) if "after" in m][-count:]

    @capability("conversations", label="name a conversation")
    def title(self, sdk, conversation: str, text: str) -> None:
        """Set a conversation's title.

        Args:
            conversation: The conversation's id.
            text: The new title.
        """
        self._head_row(sdk, conversation)
        dag.set_title(sdk, conversation, " ".join(str(text).split()))

    # --- following ------------------------------------------------------------------------

    @capability("conversations", label="follow a conversation as it happens")
    def follow(self, sdk, conversation: str, after: str | None = None):
        """A stream of what happens to a conversation: nodes as they are appended, and ephemeral events.

        A follow from a front end (a plugin with a member of the kind "frontend" — the console
        is one — or the person directly) means the conversation is being shown: showing() is
        True while it lasts, and its turns raise no notice. Anyone else's follow (a tool waiting
        on a child) is only a reader.

        A node is a dict with "kind"; an event is a dict with "type" (what
        publish() sent, {"type": "undo", "head"} when the head moves back, and
        {"type": "hook_failed", "hook", "point", "error"} when a hook raised).
        A read blocks until something arrives, for as long as that takes; the
        follow ends the moment its reader closes the stream or stops.

        Args:
            conversation: The conversation's id.
            after: Yield first the nodes already on the path after this node; by default
                only what happens from now on.

        Returns:
            A stream of dicts; iterate it, break to stop following.
        """
        front = self._is_frontend(sdk, sdk.caller)
        chan = self._channel(conversation)
        with chan["cond"]:
            cursor = chan["seq"]
            chan["followers"] += 1
            chan["frontends"] += front
        try:
            seen = set()
            if after is not None:
                path = self._path(sdk, conversation)
                ids = [n["id"] for n in path]
                if after not in ids:
                    raise sdk.Failed(f"node {after!r} is not on the path of {conversation!r}", "not_found")
                for node in path[ids.index(after) + 1:]:
                    seen.add(node["id"])
                    yield node
            gone = Event()
            when_closed(lambda: self._wake(chan, gone))   # the reader let go (or we are stopping) while we wait
            while not gone.is_set():
                with chan["cond"]:
                    chan["cond"].wait_for(lambda: chan["seq"] > cursor or gone.is_set())
                    batch = [item for seq, item in chan["items"] if seq > cursor]
                    cursor = chan["seq"]
                for item in batch:
                    if "kind" in item and item["id"] in seen:
                        seen.discard(item["id"])          # a node both read back and delivered: once
                        continue
                    yield item
        finally:
            with chan["cond"]:
                chan["followers"] -= 1
                chan["frontends"] -= front

    @staticmethod
    def _wake(chan, gone):
        gone.set()
        with chan["cond"]:
            chan["cond"].notify_all()

    @capability("conversations", label="ask whether a front end is showing a conversation")
    def showing(self, sdk, conversation: str) -> bool:
        """Whether a front end is following the conversation now (the person can see it).

        Args:
            conversation: The conversation's id.

        Returns:
            True while at least one front end follows it; a tool's or another plugin's follow does not count.
        """
        return self._showing(conversation)

    def _showing(self, conversation):
        chan = self._channel(conversation)
        with chan["cond"]:
            return chan["frontends"] > 0

    @capability("conversations", label="send an ephemeral event to a conversation's followers")
    def publish(self, sdk, conversation: str, event: dict) -> int:
        """Send an event that is never stored: a token delta, tool progress.

        Followers get it from follow(); when nobody follows, it goes nowhere.

        Args:
            conversation: The conversation's id.
            event: A dict with a "type", e.g. {"type": "delta", "text": "Hel"}.

        Returns:
            How many followers got it.
        """
        if not isinstance(event, dict) or not isinstance(event.get("type"), str):
            raise sdk.Failed("an event is a dict with a 'type'", "invalid_argument")
        return self._deliver(conversation, {**event, "conversation": conversation})

    @capability("conversations", label="show an event on every front end")
    def notify(self, sdk, conversation: str, event: dict) -> int:
        """Call every front end's show with the event.

        Args:
            conversation: The conversation the event belongs to.
            event: A dict with a "type".

        Returns:
            How many front ends were told.
        """
        return self._notify(sdk, conversation, {**event, "conversation": conversation})

    # --- hooks -------------------------------------------------------------------------------

    @capability("conversations", label="fire the hooks at a point")
    def fire(self, sdk, point: str, event: dict) -> list:
        """Run every hook member registered for a point, in order, then by name.

        The agent fires turn_starting, before_tool, after_tool and turn_ending; act() fires
        every action kind itself. (What goes into the prompt comes from members
        of the kind 'prompt', not from a hook.) A member naming an unknown point
        is logged once and skipped; a handler that raises is logged and skipped,
        and the conversation's followers get a "hook_failed" event.

        Args:
            point: An action kind or one of turn_starting, before_tool, after_tool, turn_ending.
            event: What the handlers get, with "point" added; its "conversation" (or the call's context)
                scopes the calls.

        Returns:
            The handlers' return values, in the order they ran.
        """
        if point not in POINTS:
            raise sdk.Failed(f"unknown hook point {point!r}; the points are {', '.join(POINTS)}", "invalid_argument")
        if not isinstance(event, dict):
            raise sdk.Failed("a hook event is a dict", "invalid_argument")
        event = {"point": point, **event}
        conversation = event.get("conversation")
        if conversation is None:
            conversation = sdk.context.get("conversation")
        members = []
        for m in sdk.kinds.list("hook"):
            points = m["meta"].get("points") or []
            unknown = [p for p in points if p not in POINTS] if isinstance(points, list) else [points]
            if unknown:
                if m["name"] not in self._warned:
                    self._warned.add(m["name"])
                    sdk.log.warning(f"hook {m['name']} names an unknown point {unknown[0]!r}; it is skipped")
                continue
            if point in points:
                members.append(m)
        members.sort(key=lambda m: (_order(m["meta"].get("order")), m["name"]))
        results = []
        for m in members:
            try:
                with sdk.scope(conversation=conversation):
                    results.append(sdk.kinds.call("hook", m["name"], {"event": event}))
            except Exception as exc:  # noqa: BLE001 — a hook never breaks a turn
                sdk.log.warning(f"hook {m['name']} failed at {point}: {exc}")
                if conversation:                     # and whoever follows the conversation is told, in one line
                    self._deliver(conversation, {"type": "hook_failed", "conversation": conversation,
                                                 "hook": m["name"], "point": point, "error": str(exc)})
        return results

    # --- inside -------------------------------------------------------------------------------

    def _head_row(self, sdk, conversation):
        row = dag.head_row(sdk, conversation)
        if row is None:
            raise sdk.Failed(f"no conversation {conversation!r}", "not_found")
        return row

    def _path(self, sdk, conversation):
        return self._path_to(sdk, conversation, self._head_row(sdk, conversation)["head"])

    def _path_to(self, sdk, conversation, head):
        """The nodes from the root to head: from the path kept for the conversation when head is on it (an append, an
        undo), else read from the database and kept."""
        if head is None:
            return []
        path = self._kept(conversation, head)
        if path is None:
            with self._reading:
                path = self._kept(conversation, head)
                if path is None:
                    path = self._read_path(sdk, conversation, head)
                    self._keep_path(conversation, list(path))
        return path

    def _kept(self, conversation, head):
        """The path kept for the conversation, up to head; None when head is not on it."""
        with self._paths_lock:
            kept = self._paths.pop(conversation, None)
            if kept:
                self._paths[conversation] = kept         # just used: the last to go
        return next((kept[:i + 1] for i in range(len(kept) - 1, -1, -1) if kept[i]["id"] == head), None) if kept else None

    def _read_path(self, sdk, conversation, head):
        """The path from the database. A fork's is its parent's, as kept, and what came after: a task forked from a long
        chat does not read that chat again, nor hold a copy of it."""
        row = dag.head_row(sdk, conversation) or {}
        parent, at = dag.head_row(sdk, row["parent_conversation"]) if row.get("forked_at") else None, row.get("forked_at")
        above = self._path_to(sdk, parent["conversation"], parent["head"]) if parent else []
        i = next((i for i in range(len(above) - 1, -1, -1) if above[i]["id"] == at), None)
        if i is None:
            return dag.path(sdk, head)
        own = dag.path(sdk, head, after=at)
        return above[:i + 1] + own if not own or own[0]["parent"] == at else own     # (undone to before the fork: it is all there)

    def _keep_path(self, conversation, path):
        with self._paths_lock:
            self._paths.pop(conversation, None)
            self._paths[conversation] = path
            while len(self._paths) > PATHS_KEPT:     # the least recently used goes
                self._paths.pop(next(iter(self._paths)))

    def _enact(self, sdk, conversation, kind, body, before=None):
        """Check, append, move the head, deliver, fire the hooks. 'before(row, phase)' runs under
        the lock once the action is known to be legal, before the append (fork uses it)."""
        caller = sdk.caller
        frontend = caller == "user" or (kind == "FormStep" and caller in self._frontends(sdk))
        try:
            action = make(kind, body, caller, frontend)
        except ValueError as exc:
            raise sdk.Failed(str(exc), "invalid_argument") from None
        with self._lock:
            row = self._head_row(sdk, conversation)
            path = self._path_to(sdk, conversation, row["head"])
            phase = derive(path)
            ok, why = action.is_legal(phase)
            if not ok:
                raise sdk.Failed(f"{kind} is not legal now: {why}", "illegal")
            if before is not None:
                before(row, phase)
            node_id = dag.new_id("n")
            turn = node_id if kind == "TurnBegan" else phase["turn"]
            node = dag.append(sdk, node_id, conversation, row["head"], kind, action.body, caller, turn)
            dag.set_head(sdk, conversation, node_id)
            if kind == "UserSaid":                   # new words: what was undone stays undone
                dag.clear_redo(sdk, conversation)
            if kind == "UserSaid" and not (row.get("title") or "").strip() and not action.body.get("hook"):
                named = first_words(action.body.get("text"))
                if named:
                    dag.set_title(sdk, conversation, named)
                    row = {**row, "title": named}
            after = derive(path + [node])
            self._keep_path(conversation, path + [node])
        shown = self._showing(conversation)          # asked before the node goes out: a follower may stop at it
        self._deliver(conversation, node)
        self.fire(sdk, kind, {"point": kind, "conversation": conversation, "node": node, "phase": after})
        if kind == "TurnEnded" and not shown:
            self._notice(sdk, conversation, row, path, node)
        return node

    def _notice(self, sdk, conversation, row, path, node):
        """One notice to every front end for a turn that ended where none is showing it: the chat's
        title, the start of the answer (or that it ended without one), and the chat's address on the
        web page (/chat, ?c= a side chat, ?t= a task).

        None for a task's turn the agent or a schedule asked for: the subagents plugin reports
        it (to the agent; or, for a schedule's run, with a notice of its own, or none for a
        silent job)."""
        if sdk.context.get("by") in ("agent", "schedule"):
            return
        text = ""
        for n in reversed(path):
            if n["turn"] != node["turn"]:
                break
            if n["kind"] == "ModelSaid" and (n["body"].get("text") or "").strip():
                text = n["body"]["text"].strip()
                break
        if len(text) > NOTICE_TEXT:
            text = text[:NOTICE_TEXT - 3].rstrip() + "..."
        reason = node["body"].get("reason")
        text = text or ("It was stopped before it answered." if reason == "cancelled" else "It finished, with no answer.")
        kind = (row.get("meta") or {}).get("kind")
        url = "/chat" if kind == "main" else f"/chat?t={conversation}" if kind == "task" else f"/chat?c={conversation}"
        self._notify(sdk, conversation, {"type": "notice", "conversation": conversation, "title": _shown(row.get("title")),
                                         "text": text, "reason": reason, "url": url,
                                         "origin": sdk.context.get("by") or node["by"]})

    def _is_frontend(self, sdk, caller):
        """Is this caller a front end: the person, or a plugin with a member of the kind "frontend"?

        (The terminal's holder counts through its frontend member: the kernel's kind "repl" is
        closed, so no plugin can list who holds the terminal.)"""
        return caller == "user" or caller in self._frontends(sdk)

    def _frontends(self, sdk):
        try:
            return {m["plugin"] for m in sdk.kinds.list("frontend")}
        except sdk.Failed:
            return set()

    def _channel(self, conversation):
        with self._lock:
            chan = self._channels.get(conversation)
            if chan is None:
                chan = self._channels[conversation] = {"cond": Condition(), "seq": 0, "items": deque(maxlen=KEEP),
                                                       "followers": 0, "frontends": 0}
            return chan

    def _deliver(self, conversation, item):
        """Hand an item to the conversation's followers; how many there are."""
        chan = self._channel(conversation)
        with chan["cond"]:
            chan["seq"] += 1
            if chan["followers"]:                    # a follower starts at the seq it found: nobody reads what came
                chan["items"].append((chan["seq"], item))     # before, so with none, nothing is kept
            chan["cond"].notify_all()
            return chan["followers"]

    def _notify(self, sdk, conversation, event):
        told = 0
        try:
            members = sdk.kinds.list("frontend")
        except sdk.Failed:
            return 0
        for m in members:
            if m["method"] != "show":
                continue
            try:
                with sdk.scope(conversation=conversation):
                    sdk.kinds.call("frontend", m["name"], {"event": event})
                told += 1
            except Exception as exc:  # noqa: BLE001 — a front end that fails is not the conversation's problem
                sdk.log.warning(f"front end {m['name']} failed to show an event: {exc}")
        return told


def _meta(sdk, meta):
    """A meta checked: a JSON object of at most 16 KB."""
    if meta is None:
        return {}
    if not isinstance(meta, dict):
        raise sdk.Failed("meta is an object, e.g. {\"kind\": \"side\"}", "invalid_argument")
    try:
        size = len(json.dumps(meta))
    except (TypeError, ValueError) as exc:
        raise sdk.Failed(f"meta must be JSON-shaped ({exc})", "invalid_argument") from None
    if size > META_SIZE:
        raise sdk.Failed(f"meta is {size} characters; it may hold {META_SIZE}", "invalid_argument")
    return meta


def _shown(title):
    """A stored title as people see it: an empty one is "New conversation"."""
    return (title or "").strip() or UNTITLED


def first_words(text, limit=TITLE_WORDS):
    """The first words of a message, at most 'limit' characters, cut between words ("..." when cut)."""
    words = str(text or "").split()
    if not words:
        return ""
    whole = " ".join(words)
    if len(whole) <= limit:
        return whole
    out = ""
    for w in words:
        if len(out) + len(w) + (1 if out else 0) > limit - 3:
            break
        out += (" " if out else "") + w
    if not out:                                      # one long first word: cut inside it
        out = words[0][:limit - 3]
    return out + "..."


def _order(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return 100.0


def _fold(path):
    """The path with each Compacted node standing in for the span it covers."""
    index = {n["id"]: i for i, n in enumerate(path)}
    spans = {}                                   # start position -> (end position, the Compacted node)
    compacted = set()
    for i, n in enumerate(path):
        if n["kind"] != "Compacted":
            continue
        compacted.add(i)
        first, last = n["body"]["covers"]
        if first not in index or last not in index:
            continue
        a, b = index[first], index[last]
        if a <= b < i and (a not in spans or spans[a][0] < b):
            spans[a] = (b, n)
    out = []
    i = 0
    while i < len(path):
        if i in spans:
            b, n = spans[i]
            out.append(n)
            i = b + 1
        elif i in compacted:
            i += 1
        else:
            out.append(path[i])
            i += 1
    return out
