"""Assembling what the model sees, and reading what it answers. Pure: no SDK, no state.

The agent's loop (plugin.py) reads the conversation and the tool members and
hands them here; this module turns them into the llm's messages and tool list,
and turns a tool's answer into text the model can read.
"""

import json

DEFAULT_SYSTEM_PROMPT = (
    "You are Second Brain, a careful assistant working in the person's workspace. "
    "Use the tools when they help; say plainly what you did and what you found."
)
RESULT_CAP = 8 * 1024                          # characters a tool result may carry inline
PREVIEW = 1024                                 # characters of a spilled result shown to the model
CHARS_PER_TOKEN = 4                            # the rough token estimate the compaction hook uses
SPEAKING = ("UserSaid", "ModelSaid", "ToolAnswered", "CommandRun", "Compacted", "SubagentReturned")   # the kinds that become messages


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
    for m in members:
        meta = m.get("meta") or {}
        schema = meta.get("schema") or m.get("schema") or {"type": "object", "properties": {}}
        name = model_name(m["name"])
        names[name] = m["name"]
        tools.append({"name": name, "description": (m.get("doc") or m.get("label") or "").strip(),
                      "parameters": schema})
    return tools, names


def system_prompt(static, members, sections):
    """The system message's text: the static text, the tools' prompt keywords, the hooks' sections.

    Args:
        static: The agent's own paragraph (the system_prompt setting).
        members: The tool members; each meta "prompt" that is non-empty is appended once.
        sections: What the before_prompt hooks returned: strings, or lists of strings; anything else is skipped.
    """
    parts = [str(static or DEFAULT_SYSTEM_PROMPT).strip()]
    seen = set()
    for m in members:
        text = str((m.get("meta") or {}).get("prompt") or "").strip()
        if text and text not in seen:
            seen.add(text)
            parts.append(text)
    for section in sections:
        for text in (section if isinstance(section, list) else [section]):
            if isinstance(text, str) and text.strip():
                parts.append(text.strip())
    return "\n\n".join(parts)


# --- the transcript as messages ----------------------------------------------------------

def messages(nodes):
    """The llm messages for a conversation's nodes (conversations.read, compaction folded).

    UserSaid -> user; ModelSaid -> assistant (with its tool_calls); ToolAnswered -> tool;
    CommandRun -> a user-role note when the command is shown to the model; Compacted -> a
    system note with the summary; SubagentReturned -> a user-role note; everything else is skipped.

    Args:
        nodes: The node dicts, root first.
    """
    out = []
    for node in nodes:
        kind, body = node["kind"], node["body"]
        if kind == "UserSaid":
            text = body["text"]
            if body.get("attachments"):
                text += "\n[attached: " + ", ".join(str(a) for a in body["attachments"]) + "]"
            out.append({"role": "user", "content": text})
        elif kind == "ModelSaid":
            m = {"role": "assistant", "content": body["text"]}
            if body.get("tool_calls"):
                m["tool_calls"] = body["tool_calls"]
            out.append(m)
        elif kind == "ToolAnswered":
            content = body["error"] if body.get("error") else render(body["result"])
            out.append({"role": "tool", "tool_call_id": body["call_id"], "content": content})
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
            out.append({"role": "user", "content": f"[a subagent ({body['child']}) reported]\n{body['report']}"})
    return out


def tokens(msgs):
    """A rough token count for a list of messages: characters over four."""
    total = 0
    for m in msgs:
        total += len(str(m.get("content") or ""))
        if m.get("tool_calls"):
            total += len(json.dumps(m["tool_calls"], ensure_ascii=False))
    return total // CHARS_PER_TOKEN


def transcript(nodes):
    """The nodes as plain text, one line each, for a summary request."""
    lines = []
    for m in messages(nodes):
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
            f"read it with tools__read_file]")
