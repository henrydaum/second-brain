"""What the agent's pages show, read from a conversation's nodes: plain functions, no SDK."""

import json

SHOWN = 2000                                   # characters of a tool's arguments or result the steps show
NAMED_BY = ("path", "command", "query", "prompt", "url", "title", "name", "pattern", "text", "code")
TODO = ("todo", "tools__todo")                 # the names the model calls the todo tool by
STATUSES = ("todo", "doing", "done")
ENDINGS = {"cancelled": "Stopped", "error": "Something went wrong", "blocked": "Stopped: too many steps"}


def items(nodes):
    """The chat's items for a run of nodes (root side first), in the order they happened.

    {type: "user", id, text, attachments, from, at}: the person's words, or ("from": "agent") the main agent's to a
        task (a hook's send-backs are left out).
    {type: "turn", id, turn, parts: [{id, text, interrupted}], steps, end, running, at}: the agent's answers in one
        turn, its tool calls counted (steps) but not shown; end is None or {reason, label, detail} for a turn that
        did not complete. A turn something else broke into (the person's words, a task) goes on in a new item.
    {type: "task", id, task, title, at}: a task was started.  {type: "report", id, task, title, text, failed, final, at}.
    {type: "compacted", id, at}: what came before was summarized for the model (the person still sees it all).
    """
    out, current, ended = [], None, set()
    for node in nodes:
        kind, body, turn = node["kind"], node.get("body") or {}, node.get("turn")
        if kind == "UserSaid":
            if not body.get("hook"):
                current = _put(out, {"type": "user", "id": node["id"], "text": str(body.get("text") or ""),
                                     "attachments": [a for a in body.get("attachments") or [] if isinstance(a, str)],
                                     "from": "agent" if body.get("from") == "agent" else "person", "at": node["at"]})
        elif kind == "SubagentSpawned":
            current = _put(out, {"type": "task", "id": node["id"], "task": body.get("child"),
                                 "title": str(body.get("title") or body.get("prompt") or "")[:200], "at": node["at"]})
        elif kind == "SubagentReturned":
            current = _put(out, {"type": "report", "id": node["id"], "task": body.get("child"),
                                 "title": str(body.get("title") or ""), "text": str(body.get("report") or ""),
                                 "failed": str(body.get("failed") or ""), "final": bool(body.get("final")),
                                 "at": node["at"]})
        elif kind == "Compacted":
            current = _put(out, {"type": "compacted", "id": node["id"], "at": node["at"]})
        elif turn and kind in ("TurnBegan", "ModelSaid", "ToolCalled", "TurnEnded"):
            if current is None or current["type"] != "turn" or current["turn"] != turn:
                current = _put(out, {"type": "turn", "id": node["id"], "turn": turn, "parts": [], "steps": 0,
                                     "end": None, "running": False, "at": node["at"]})
            current["at"] = node["at"]
            if kind == "ModelSaid" and str(body.get("text") or "").strip():
                current["parts"].append({"id": node["id"], "text": body["text"], "interrupted": bool(body.get("interrupted"))})
            elif kind == "ToolCalled":
                current["steps"] += 1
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
    carried = {}                                             # steps of a turn's wordless part, counted on its next
    for item in out:
        if item["type"] == "turn":
            item["steps"] += carried.pop(item["turn"], 0)
            if not (item["parts"] or item["end"] or item["running"]) and last[item["turn"]] is not item:
                carried[item["turn"]] = item["steps"]
                item["steps"] = 0
    return [i for i in out if i["type"] != "turn" or i["parts"] or i["end"] or i["running"] or i["steps"]]


def _put(out, item):
    out.append(item)
    return item


def latest_turn(nodes):
    """The id of the last turn among the nodes (its TurnBegan's), or ""."""
    for node in reversed(nodes):
        if node.get("turn"):
            return node["turn"]
    return ""


def steps(nodes, turn):
    """One turn's tool calls, in order: [{id, tool, summary, args, state, result, error, at}]: id is the ToolCalled
    node's, state running, done or failed, summary a short line of what it was given (a path, a command)."""
    calls, out = {}, []
    for node in nodes:
        if node.get("turn") != turn:
            continue
        body = node.get("body") or {}
        if node["kind"] == "ToolCalled":
            step = {"id": node["id"], "tool": str(body.get("tool") or ""), "summary": summary(body.get("args")),
                    "args": shown(body.get("args")), "state": "running", "result": "", "error": "", "at": node["at"]}
            calls[body.get("call_id")] = step
            out.append(step)
        elif node["kind"] == "ToolAnswered" and body.get("call_id") in calls:
            step = calls.pop(body["call_id"])
            if body.get("error"):
                step["state"], step["error"] = "failed", str(body["error"])[:SHOWN]
            else:
                step["state"], step["result"] = "done", shown(body.get("result"))
    return out


def summary(args):
    """What a tool was given, in one short line: the first of its path, command, query... or its first value."""
    if not isinstance(args, dict) or not args:
        return ""
    value = next((args[k] for k in NAMED_BY if isinstance(args.get(k), str) and args[k].strip()),
                 next(iter(args.values())))
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    line = " ".join(text.split())
    return line if len(line) <= 80 else line[:77] + "..."


def shown(value):
    """A tool's arguments or result as text for the person, cut at SHOWN characters."""
    if value is None:
        return ""
    if isinstance(value, dict) and isinstance(value.get("text"), str) and set(value) <= {"text", "attachments"}:
        value = value["text"]
    text = value if isinstance(value, str) else json.dumps(value, indent=1, ensure_ascii=False, default=str)
    return text if len(text) <= SHOWN else text[:SHOWN] + f"\n... ({len(text) - SHOWN} more characters)"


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


def plan(nodes):
    """The plan: the items of the latest todo call that went through, as [{text, status}]; [] when there is none.

    It is read from the conversation, not kept anywhere, so it outlasts a restart and follows an undo."""
    answered = {n["body"].get("call_id"): n["body"] for n in nodes if n["kind"] == "ToolAnswered"}
    for node in reversed(nodes):
        body = node.get("body") or {}
        if node["kind"] != "ToolCalled" or body.get("tool") not in TODO:
            continue
        answer = answered.get(body.get("call_id"))
        if answer is None or answer.get("error"):
            continue                                       # refused, or not run yet: the plan before it stands
        items = (body.get("args") or {}).get("items")
        out = []
        for item in items if isinstance(items, list) else []:
            if isinstance(item, str):
                item = {"text": item}
            if isinstance(item, dict) and isinstance(item.get("text"), str) and item["text"].strip():
                status = str(item.get("status") or "todo").strip().lower()
                out.append({"text": " ".join(item["text"].split()), "status": status if status in STATUSES else "todo"})
        return out
    return []


def task_steps(meta):
    """A task's steps (its meta "steps") as a plan: [{text, status}], the first not done "doing"."""
    out, doing = [], False
    for step in meta.get("steps") or []:
        status = "done" if step.get("done") else "todo" if doing else "doing"
        doing = doing or status == "doing"
        out.append({"text": str(step.get("text") or ""), "status": status})
    return out


def base_name(path):
    """The last part of a path."""
    parts = [p for p in str(path).replace("\\", "/").split("/") if p]
    return parts[-1] if parts else str(path)


def folder_of(path):
    """The folder a path is in, written as the path is (with its last slash)."""
    cut = max(str(path).rfind("/"), str(path).rfind("\\"))
    return str(path)[:cut + 1] if cut >= 0 else ""
