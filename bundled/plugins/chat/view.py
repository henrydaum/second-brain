"""What the chat page shows, read from a conversation's nodes: plain functions, no SDK."""

ENDINGS = {"cancelled": "Stopped", "error": "Something went wrong", "blocked": "Stopped: too many steps"}
STOPS_TASKS = ("end_task", "subagents__end_task")    # the agent's tool that stops a task, by both its names
TELLS_NODES = ("message_node", "node_talk__message_node")    # and the one that says something to another computer's agent
# A turn open on disk that nothing runs: Second Brain stopped in it (a crash, a kill). Shown as the agent will end it
# at the next message (its _end_orphan), not as working with nothing to stop.
ORPHANED = {"reason": "cancelled", "label": ENDINGS["cancelled"], "detail": "Second Brain stopped during this turn"}


def items(nodes, tools=False, live=True):
    """The chat's items for a run of nodes (root side first), in the order they happened. tools: a turn's tool calls
    are among its parts too (the chat's setting show_tool_calls). live: whether a turn runs in this conversation now
    (agent.active); when not, a turn left open is shown ended (ORPHANED), not running.

    {type: "user", id, text, attachments, from, node, at}: the person's words, or ("from": "agent" or "schedule") the
        main agent's or a schedule's to a task (a hook's send-backs are left out); "node" names the computer whose
        agent said it, "" for this one.
    {type: "told", id, node, text, at}: what the agent said to the agent on another computer, whose answer comes as a
        "user" item with that node.
    {type: "turn", id, turn, parts: [{id, text}], end, running, calling, at}: the agent's answers in one turn,
        and with tools its tool calls in their places, {id, tool: {name, hint, called, answered, error}} (hint: what
        it was given, in a few words; called and answered: its nodes' ids, answered "" while it runs), and what a
        tool showed the person (agent.show: a Shown node) as a part {id, text: "![](src)"} where it came, with tools
        or not; end is None or {reason, label, detail} for a turn that did not complete;
        calling names the tools a running turn has started and not heard back from (the tool as the model called
        it), [] for the rest. A turn something else broke into (the person's words, a task) goes on in a new item.
    {type: "task", id, task, title, number, at}: the agent started a task (a schedule's runs are not shown here).
    {type: "report", id, task, title, number, text, failed, quiet, at}: a task sent its answer back; quiet is
        a scheduled run's, for the person, which wakes no one.
    {type: "task_end", id, which, reason, at}: the agent stopped a task ('which' as it named it: a number or title).
    {type: "compacted", id, at}: what came before was summarized for the model (the person still sees it all).
    """
    out, current, ended, stopping, calls = [], None, set(), {}, {}     # calls: turn -> {call_id: tool}, not answered
    shown = {}                                                          # call_id -> its part's "tool", with tools
    for node in nodes:
        kind, body, turn = node["kind"], node.get("body") or {}, node.get("turn")
        if kind == "UserSaid":
            if not body.get("hook"):
                current = _put(out, {"type": "user", "id": node["id"], "text": str(body.get("text") or ""),
                                     "attachments": [a for a in body.get("attachments") or [] if isinstance(a, str)],
                                     "from": body.get("from") if body.get("from") in ("agent", "schedule") else "person",
                                     "node": str(body.get("node") or ""), "at": node["at"]})
        elif kind == "SubagentSpawned":
            if body.get("by") != "schedule":
                current = _put(out, {"type": "task", "id": node["id"], "task": body.get("child"),
                                     "title": str(body.get("title") or body.get("prompt") or "")[:200],
                                     "number": body.get("number"), "at": node["at"]})
        elif kind == "SubagentReturned":
            current = _put(out, {"type": "report", "id": node["id"], "task": body.get("child"),
                                 "title": str(body.get("title") or ""), "number": body.get("number"),
                                 "text": str(body.get("report") or ""), "failed": str(body.get("failed") or ""),
                                 "quiet": bool(body.get("quiet")), "at": node["at"]})
        elif kind == "Compacted":
            current = _put(out, {"type": "compacted", "id": node["id"], "at": node["at"]})
        elif kind == "ToolAnswered":
            for waiting in calls.values():
                waiting.pop(body.get("call_id"), None)
            if body.get("call_id") in shown:
                shown[body["call_id"]].update(answered=node["id"], error=body.get("error") is not None)
            if body.get("call_id") not in stopping or body.get("error"):
                continue
            tool, args = stopping.pop(body["call_id"])
            if tool in TELLS_NODES:
                current = _put(out, {"type": "told", "id": node["id"], "node": str(args.get("node") or ""),
                                     "text": str(args.get("text") or ""), "at": node["at"]})
            else:
                current = _put(out, {"type": "task_end", "id": node["id"], "which": str(args.get("task") or ""),
                                     "reason": str(args.get("reason") or ""), "at": node["at"]})
        elif turn and kind in ("TurnBegan", "ModelSaid", "ToolCalled", "Shown", "TurnEnded"):
            if kind == "ToolCalled":
                calls.setdefault(turn, {})[body.get("call_id")] = str(body.get("tool") or "")
                if body.get("tool") in STOPS_TASKS + TELLS_NODES and isinstance(body.get("args"), dict):
                    stopping[body.get("call_id")] = body["tool"], body["args"]
            if current is None or current["type"] != "turn" or current["turn"] != turn:
                current = _put(out, {"type": "turn", "id": node["id"], "turn": turn, "parts": [], "end": None,
                                     "running": False, "calling": [], "at": node["at"]})
            current["at"] = node["at"]
            if kind == "ModelSaid" and str(body.get("text") or "").strip():
                current["parts"].append({"id": node["id"], "text": body["text"]})
            elif kind == "ToolCalled" and tools:
                call = shown[body.get("call_id")] = {"name": str(body.get("tool") or ""), "hint": hint(body.get("args")),
                                                     "called": node["id"], "answered": "", "error": False}
                current["parts"].append({"id": node["id"], "tool": call})
            elif kind == "Shown" and isinstance(body.get("src"), str):      # as a line ![](src) is drawn, tools or not
                current["parts"].append({"id": node["id"], "text": f"![]({body['src']})"})
            elif kind == "TurnEnded":
                ended.add(turn)
                reason = body.get("reason") or "completed"
                if reason != "completed":
                    current["end"] = {"reason": reason, "label": ENDINGS.get(reason, reason.capitalize()),
                                      "detail": str(body.get("detail") or "")}
    last = {}
    for item in out:
        if item["type"] == "turn":
            last[item["turn"]] = item
    for turn, item in last.items():
        if turn in ended:
            continue
        if live:                                             # only a turn's last part runs on
            item["running"], item["calling"] = True, list(calls.get(turn, {}).values())
        else:
            item["end"] = dict(ORPHANED)
    return [i for i in out if i["type"] != "turn" or i["parts"] or i["end"] or i["running"]]


def hint(args, most=60):
    """What a tool was given, in a few words: its first argument that is a line of text ("notes.md"), cut at most."""
    for value in (args or {}).values() if isinstance(args, dict) else []:
        if isinstance(value, str) and value.strip():
            line = " ".join(value.split())
            return line if len(line) <= most else line[:most - 3] + "..."
    return ""


def _put(out, item):
    out.append(item)
    return item


def whole_turns(nodes, more):
    """The nodes of a page read back from the end, starting at a turn's beginning, so no turn is cut in two:
    the ones before it are read with the next page. All of them when no turn begins in the page."""
    if not more or not nodes or not nodes[0].get("turn") or nodes[0]["kind"] == "TurnBegan":
        return nodes
    first = nodes[0]["turn"]
    for i, node in enumerate(nodes):
        if node.get("turn") != first:
            return nodes[i:]
    return nodes


def base_name(path):
    """The last part of a path."""
    parts = [p for p in str(path).replace("\\", "/").split("/") if p]
    return parts[-1] if parts else str(path)


def folder_of(path):
    """The folder a path is in, written as the path is (with its last slash)."""
    cut = max(str(path).rfind("/"), str(path).rfind("\\"))
    return str(path)[:cut + 1] if cut >= 0 else ""
