"""What the chat page shows, read from a conversation's nodes: plain functions, no SDK."""

ENDINGS = {"cancelled": "Stopped", "error": "Something went wrong", "blocked": "Stopped: too many steps"}
STOPS_TASKS = ("end_task", "subagents__end_task")    # the agent's tool that stops a task, by both its names


def items(nodes):
    """The chat's items for a run of nodes (root side first), in the order they happened.

    {type: "user", id, text, attachments, from, at}: the person's words, or ("from": "agent" or "schedule") the main
        agent's or a schedule's to a task (a hook's send-backs are left out).
    {type: "turn", id, turn, parts: [{id, text}], end, running, calling, at}: the agent's answers in one turn
        (its tool calls are not shown); end is None or {reason, label, detail} for a turn that did not complete;
        calling names the tools a running turn has started and not heard back from (the tool as the model called
        it), [] for the rest. A turn something else broke into (the person's words, a task) goes on in a new item.
    {type: "task", id, task, title, number, at}: the agent started a task (a schedule's runs are not shown here).
    {type: "report", id, task, title, number, text, failed, final, quiet, at}: a task sent its answer back; quiet is
        a scheduled run's, for the person, which wakes no one.
    {type: "task_end", id, which, reason, at}: the agent stopped a task ('which' as it named it: a number or title).
    {type: "compacted", id, at}: what came before was summarized for the model (the person still sees it all).
    """
    out, current, ended, stopping, calls = [], None, set(), {}, {}     # calls: turn -> {call_id: tool}, not answered
    for node in nodes:
        kind, body, turn = node["kind"], node.get("body") or {}, node.get("turn")
        if kind == "UserSaid":
            if not body.get("hook"):
                current = _put(out, {"type": "user", "id": node["id"], "text": str(body.get("text") or ""),
                                     "attachments": [a for a in body.get("attachments") or [] if isinstance(a, str)],
                                     "from": body.get("from") if body.get("from") in ("agent", "schedule") else "person",
                                     "at": node["at"]})
        elif kind == "SubagentSpawned":
            if body.get("by") != "schedule":
                current = _put(out, {"type": "task", "id": node["id"], "task": body.get("child"),
                                     "title": str(body.get("title") or body.get("prompt") or "")[:200],
                                     "number": body.get("number"), "at": node["at"]})
        elif kind == "SubagentReturned":
            current = _put(out, {"type": "report", "id": node["id"], "task": body.get("child"),
                                 "title": str(body.get("title") or ""), "number": body.get("number"),
                                 "text": str(body.get("report") or ""), "failed": str(body.get("failed") or ""),
                                 "final": bool(body.get("final")), "quiet": bool(body.get("quiet")), "at": node["at"]})
        elif kind == "Compacted":
            current = _put(out, {"type": "compacted", "id": node["id"], "at": node["at"]})
        elif kind == "ToolAnswered":
            for waiting in calls.values():
                waiting.pop(body.get("call_id"), None)
            if body.get("call_id") not in stopping or body.get("error"):
                continue
            args = stopping.pop(body["call_id"])
            current = _put(out, {"type": "task_end", "id": node["id"], "which": str(args.get("task") or ""),
                                 "reason": str(args.get("reason") or ""), "at": node["at"]})
        elif turn and kind in ("TurnBegan", "ModelSaid", "ToolCalled", "TurnEnded"):
            if kind == "ToolCalled":
                calls.setdefault(turn, {})[body.get("call_id")] = str(body.get("tool") or "")
                if body.get("tool") in STOPS_TASKS and isinstance(body.get("args"), dict):
                    stopping[body.get("call_id")] = body["args"]
            if current is None or current["type"] != "turn" or current["turn"] != turn:
                current = _put(out, {"type": "turn", "id": node["id"], "turn": turn, "parts": [], "end": None,
                                     "running": False, "calling": [], "at": node["at"]})
            current["at"] = node["at"]
            if kind == "ModelSaid" and str(body.get("text") or "").strip():
                current["parts"].append({"id": node["id"], "text": body["text"]})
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
        item["running"] = turn not in ended                  # only a turn's last part runs on
        if item["running"]:
            item["calling"] = list(calls.get(turn, {}).values())
    return [i for i in out if i["type"] != "turn" or i["parts"] or i["end"] or i["running"]]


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
