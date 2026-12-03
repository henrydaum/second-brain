"""Assembling what the model sees, and reading what it answers. Pure: no SDK, no state.

The agent's loop (plugin.py) reads the conversation and the tool members and
hands them here; this module turns them into the llm's messages and tool list,
and turns a tool's answer into text the model can read.
"""

import json

RESULT_CAP = 8 * 1024                          # characters a tool result may carry inline
PREVIEW = 1024                                 # characters of a spilled result shown to the model
CHARS_PER_TOKEN = 4                            # the rough token estimate the compaction hook uses
SPEAKING = ("UserSaid", "ModelSaid", "ToolAnswered", "CommandRun", "Compacted", "SubagentReturned")   # what someone said; compaction halves these


# --- tools -----------------------------------------------------------------------------------

def model_name(member):
    """The name the model sees for a tool member: dots become double underscores."""
    return member.replace(".", "__")


def tool_list(members):
    """The llm's tool list from the members of the kind 'tool', and the map back to their addresses.

    Args:
        members: What sdk.kinds.list("tool") answered.

    Returns:
        (tools, names): tools is [{"name", "description", "parameters"}] for the llm;
        names maps each model-facing name to the member's address ("tools.read_file").
    """
    tools, names = [], {}
    methods = [m.get("method") or m["name"].rpartition(".")[2] for m in members]
    shipped = [mt for x, mt in zip(members, methods) if x.get("tree") == "bundled"]
    for m, method in zip(members, methods):
        meta = m.get("meta") or {}
        schema = meta.get("schema") or m.get("schema") or {"type": "object", "properties": {}}
        # "remember", unless two tools share it; then a tool that ships with the app keeps the name it was taught by
        plain = methods.count(method) == 1 or (m.get("tree") == "bundled" and shipped.count(method) == 1)
        name = method if plain else model_name(m["name"])
        names[name] = m["name"]
        tools.append({"name": name, "description": (m.get("doc") or m.get("label") or "").strip(),
                      "parameters": schema})
    return tools, names


# --- the transcript as messages ----------------------------------------------------------

def resolve(name, names):
    """The member for a tool name the model wrote in another spelling: "tools__read_file" or
    "tools.read_file" for the offered "read_file". None when it names no tool."""
    wanted = str(name).replace("__", ".")
    for address in names.values():
        if wanted == address:
            return address
    return None


def messages(nodes):
    """The llm messages for a conversation's nodes (conversations.read, compaction folded).

    UserSaid -> user; ModelSaid -> assistant (with its tool_calls); ToolAnswered -> tool;
    CommandRun -> a user-role note when the command is shown to the model; Compacted -> a
    system note with the summary; SubagentReturned -> a user-role note (report_note); the main agent's
    words to a task (UserSaid "from" agent) carry their preface, or a label; ContextNoted -> a
    user-role "<context>" note; everything else is skipped. A ModelSaid's reasoning text is never
    sent back; its "replay" (a backend's opaque data, e.g. signed thinking) rides on its message.

    Args:
        nodes: The node dicts, root first.
    """
    out = []
    for node in nodes:
        kind, body = node["kind"], node["body"]
        if kind == "UserSaid":
            text = body["text"]
            if body.get("from") == "agent":              # the main agent's words to one of its tasks
                text = (str(body["preface"]) + "\n\n" + text) if body.get("preface") else \
                    "[a message from the main agent]\n" + text
            if body.get("attachments"):
                text += "\n[attached: " + ", ".join(str(a) for a in body["attachments"]) + "]"
            out.append({"role": "user", "content": text})
        elif kind == "ModelSaid":
            m = {"role": "assistant", "content": body["text"]}
            if body.get("tool_calls"):
                m["tool_calls"] = body["tool_calls"]
            if body.get("replay") is not None:
                m["replay"] = body["replay"]                # opaque, for the backend that made it
            out.append(m)
        elif kind == "ToolAnswered":
            content = body["error"] if body.get("error") else render(body["result"])
            at = next((i + 1 for i in range(len(out) - 1, -1, -1)          # straight after the assistant message that
                       if any(c.get("id") == body["call_id"] for c in out[i].get("tool_calls") or [])), len(out))
            while at < len(out) and out[at]["role"] == "tool":              # made the call (and its other answers), even
                at += 1                                                     # if the person typed while the tool ran
            out.insert(at, {"role": "tool", "tool_call_id": body["call_id"], "content": content})
        elif kind == "CommandRun" and body.get("show_to_model", True):
            args = body.get("args") or {}
            shown = f"/{body['command']}" + (" " + json.dumps(args, ensure_ascii=False) if args else "")
            note = f"[the person ran {shown}]"
            if body.get("output"):
                note += "\n" + str(body["output"])
            out.append({"role": "user", "content": note})
        elif kind == "Compacted":
            out.append({"role": "system", "content": "[earlier in this conversation, summarized]\n" + body["summary"]})
        elif kind == "SubagentReturned":
            out.append({"role": "user", "content": report_note(body)})
        elif kind == "ContextNoted" and body.get("text"):
            out.append({"role": "user", "content": context_note(body["text"])})
    return out


def report_note(body):
    """The user-role message a task's report becomes: framed as information, not the person's words."""
    name = " ".join(f"task {body.get('number') or ''}".split()) + f" \"{body.get('title') or ''}\""
    if body.get("final"):
        how = "finished, and this is its final report"
    elif body.get("failed"):
        how = f"paused: {body['failed']}"
    else:
        how = "paused and reported; if it asked you something, answer with message_task"
    return (f"[{name} {how}. This is information for you, not the person's words; it needs no reply to the "
            f"task unless it asked for one.]\n{body['report']}")


def context_note(text):
    """The user-role message a ContextNoted node becomes: the text between <context> tags."""
    return f"<context>\n{text}\n</context>"


def last_context(nodes):
    """The text of the last ContextNoted among the nodes, or "" when there is none."""
    for node in reversed(nodes):
        if node["kind"] == "ContextNoted":
            return str(node["body"].get("text") or "")
    return ""


def tokens(msgs):
    """A rough token count for a list of messages: characters over four."""
    total = 0
    for m in msgs:
        total += len(str(m.get("content") or ""))
        if m.get("tool_calls"):
            total += len(json.dumps(m["tool_calls"], ensure_ascii=False))
    return total // CHARS_PER_TOKEN


def transcript(nodes):
    """The nodes as plain text, one line each, for a summary request (context notes left out)."""
    lines = []
    for m in messages([n for n in nodes if n["kind"] != "ContextNoted"]):
        lines.append(f"{m['role']}: {m['content']}" + (f" [calls: {json.dumps(m['tool_calls'])}]" if m.get("tool_calls") else ""))
    return "\n".join(lines)


# --- tool results ------------------------------------------------------------------------------

def render(result):
    """A tool's result as text for the model: text as it is, {text, attachments} as its text, else JSON."""
    if isinstance(result, str):
        return result
    if isinstance(result, dict) and isinstance(result.get("text"), str) and set(result) <= {"text", "attachments"}:
        text = result["text"]
        if result.get("attachments"):
            text += "\n[attachments: " + ", ".join(str(a) for a in result["attachments"]) + "]"
        return text
    try:
        return json.dumps(result, indent=2, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return str(result)


def attachments_of(result):
    """The attachments a {text, attachments} result carries, or []."""
    if isinstance(result, dict) and isinstance(result.get("attachments"), list):
        return [str(a) for a in result["attachments"]]
    return []


def too_large(text):
    """Whether a rendered result must be spilled to a file."""
    return len(text) > RESULT_CAP


def preview(text, path):
    """What the model sees in place of a spilled result."""
    return (f"{text[:PREVIEW]}\n... [{len(text)} characters in all; the whole result is in {path} - "
            f"read it with read_file]")
