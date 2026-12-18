"""Assembling what the model sees, and reading what it answers. Pure: no SDK, no state.

The agent's loop (plugin.py) reads the conversation and the tool members and
hands them here; this module turns them into the llm's messages and tool list,
and turns a tool's answer into text the model can read.
"""

import json
import re

RESULT_CAP = 32 * 1024                         # characters a tool result may carry inline: above every bundled
                                               # tool's own limit, so a tool's own "read on with start=" note shows
PREVIEW = 2048                                 # characters of a spilled result's start shown to the model
PREVIEW_END = 1024                             # and of its end (where an error or a tool's own note usually is)
CHARS_PER_TOKEN = 4                            # the rough token estimate compaction uses where no count is known
SUMMARY_ROOM = 2000                            # tokens a summary is allowed for, when deciding how much to fold
MESSAGE_CAP = 16000                            # characters of one message a cut summary request carries (cut)
ENDED = {"cancelled": "[Your turn was stopped here.]",       # a turn that did not complete, as the model reads it
         "blocked": "[Your turn stopped here: it took too many steps.]",
         "error": "[Your turn stopped here: something went wrong.]",
         "yielded": "[Your turn paused here, to wait for the person.]"}
SPEAKING = ("UserSaid", "ModelSaid", "ToolAnswered", "CommandRun", "Compacted", "SubagentReturned")   # what someone said


# --- what wants an answer ----------------------------------------------------------------------

def wants_answer(node):
    """Whether a node asks the agent for an answer: the person's words (not a hook's note), a task's
    report that is not quiet, or the person letting go of a browser tab (ControlReleased). The one definition
    the loop (words that came mid-turn) and the driver (is anything left to answer?) share."""
    body = node.get("body") or {}
    return (node["kind"] == "UserSaid" and not body.get("hook")) or node["kind"] == "ControlReleased" or \
        (node["kind"] == "SubagentReturned" and not body.get("quiet"))


def unanswered(nodes):
    """Whether something in the nodes wants an answer after the last one given. An answer is a whole
    reply in text, or a turn that stopped short (a stopped or paused turn waits for something new): but words
    that came after the stop was asked for, or the pause decided ("stopped_at": the turn may take a moment to
    end), still want one."""
    stopped_at = None
    for node in reversed(nodes):
        body = node.get("body") or {}
        if wants_answer(node) and (stopped_at is None or (node.get("at") or 0) > stopped_at):
            return True
        if node["kind"] == "ModelSaid" and not body.get("tool_calls") and not body.get("interrupted") \
                and body.get("stop") != "max_tokens":
            return False
        if node["kind"] == "TurnEnded" and body.get("reason") != "completed":
            if stopped_at is not None or not body.get("stopped_at"):
                return False
            stopped_at = body["stopped_at"]
        elif node["kind"] == "TurnBegan" and stopped_at is not None:
            return False                                # the stopped turn's own words were answered by the stop
    return False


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
        tools.append({"name": name, "description": described(m.get("doc") or m.get("label") or "", schema),
                      "parameters": schema})
    return tools, names


ARGS = re.compile(r"\n[ \t]*Args:[ \t]*\n.*?(?=\n[ \t]*(?:Returns|Raises|Yields):|\Z)", re.S)


def described(doc, schema):
    """A tool's description: its docstring without the Args section when every parameter carries its own
    description in the schema (the kernel takes them from there), so the model is not sent each one twice."""
    props = (schema or {}).get("properties") or {}
    if props and all(isinstance(p, dict) and p.get("description") for p in props.values()):
        doc = ARGS.sub("", doc)
    return doc.strip()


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

    UserSaid -> user; ModelSaid -> assistant (with its tool_calls); ToolAnswered -> tool; a UserSaid's
    or ToolAnswered's attachments ride on its message as "attachments" (paths: llm.chat shows the model
    the images, PDFs and audio among them) and are named in its text;
    CommandRun -> a user-role note when the command is shown to the model; Compacted -> a
    user-role note with the summary (a system one would move into the system text, and the
    provider's cache with it); a ToolAnswered's hook notes (after_tool) follow its result; SubagentReturned -> a user-role note (report_note);
    ControlReleased -> a user-role note (control_note); the main agent's
    words to a task (UserSaid "from" agent or schedule) carry their preface, or a label; ContextNoted -> a
    user-role "<context>" note; a TurnEnded that did not complete -> a user-role note saying the turn
    stopped there (so a message after a stop reads as "go on"); everything else is skipped. A ModelSaid's reasoning text is never
    sent back; its "replay" (a backend's opaque data, e.g. signed thinking) rides on its message, unless it was said before
    the latest compaction: signed thinking stands for the whole conversation before it, which a summary has replaced since.

    Args:
        nodes: The node dicts, root first.
    """
    out = []
    compacted = max((n.get("at") or 0 for n in nodes if n["kind"] == "Compacted"), default=0)
    for node in nodes:
        kind, body = node["kind"], node["body"]
        if kind == "UserSaid":
            text = body["text"]
            if body.get("from") in ("agent", "schedule"):   # the main agent's (or a schedule's) words to a task
                text = (str(body["preface"]) + "\n\n" + text) if body.get("preface") else \
                    f"[a message from {'the main agent' if body['from'] == 'agent' else 'a schedule'}]\n" + text
            m = {"role": "user", "content": text}
            if body.get("attachments"):
                m["content"] += "\n[attached: " + ", ".join(str(a) for a in body["attachments"]) + "]"
                m["attachments"] = [str(a) for a in body["attachments"]]
            out.append(m)
        elif kind == "ModelSaid":
            m = {"role": "assistant", "content": body["text"]}
            if body.get("tool_calls"):
                m["tool_calls"] = body["tool_calls"]
            if body.get("replay") is not None and (not compacted or (node.get("at") or 0) > compacted):
                m["replay"] = body["replay"]                # opaque, for the backend that made it
            out.append(m)
        elif kind == "ToolAnswered":
            content = body["error"] if body.get("error") else render(body["result"])
            if body.get("notes"):
                content += "".join("\n\n" + str(n) for n in body["notes"])
            at = next((i + 1 for i in range(len(out) - 1, -1, -1)          # straight after the assistant message that
                       if any(c.get("id") == body["call_id"] for c in out[i].get("tool_calls") or [])), len(out))
            while at < len(out) and out[at]["role"] == "tool":              # made the call (and its other answers), even
                at += 1                                                     # if the person typed while the tool ran
            m = {"role": "tool", "tool_call_id": body["call_id"], "content": content}
            if body.get("error"):
                m["is_error"] = True                                        # Anthropic's tool_result says so
            if body.get("attachments") and not body.get("error"):
                m["attachments"] = [str(a) for a in body["attachments"]]
            out.insert(at, m)
        elif kind == "CommandRun" and body.get("show_to_model", True):
            args = body.get("args") or {}
            shown = f"/{body['command']}" + (" " + json.dumps(args, ensure_ascii=False) if args else "")
            note = f"[the person ran {shown}]"
            if body.get("output"):
                note += "\n" + str(body["output"])
            out.append({"role": "user", "content": note})
        elif kind == "Compacted":
            out.append({"role": "user", "content": summary_note(body["summary"])})
        elif kind == "SubagentReturned":
            out.append({"role": "user", "content": report_note(body)})
        elif kind == "ControlReleased":
            out.append({"role": "user", "content": control_note(body)})
        elif kind == "ContextNoted" and body.get("text"):
            out.append({"role": "user", "content": context_note(body["text"])})
        elif kind == "TurnEnded" and body.get("reason") in ENDED:
            out.append({"role": "user", "content": ENDED[body["reason"]]})
    return out


def report_note(body):
    """The user-role message a task's report becomes: framed as information, not the person's words."""
    name = " ".join(f"task {body.get('number') or ''}".split()) + f" \"{body.get('title') or ''}\""
    if body.get("quiet"):
        how = f"stopped: {body['failed']}" if body.get("failed") else "finished"
        return (f"[Scheduled {name} {how}, and the person was shown this report. It is for them; it needs nothing "
                f"from you unless they ask.]\n{body['report']}")
    how = f"stopped: {body['failed']}" if body.get("failed") else "reported"
    return (f"[{name} {how}. This is information for you, not the person's words. If it asked you something, "
            f"answer with message_task; if its work is done, close it with end_task.]\n{body['report']}")


def control_note(body):
    """The user-role message a ControlReleased node becomes: the person let go of the browser tab, or closed it."""
    tab, url = str(body.get("tab") or "the tab"), str(body.get("url") or "")
    where = f" ({url})" if url else ""
    if body.get("why") == "closed":
        return (f'[The person closed the browser tab "{tab}"{where} while they had it. It is gone. Look at what is '
                "left of your work, or say what you could not do.]")
    return (f'[The person let go of the browser tab "{tab}"{where}. It is yours again. Look at the page again '
            "before you act.]")


def summary_note(summary):
    """The user-role message a Compacted node becomes."""
    return ("[Earlier in this conversation, summarized: the messages it stands for are kept, but you no "
            "longer see them.]\n" + summary)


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


def cut(nodes, cap=MESSAGE_CAP):
    """The messages for the older part of a conversation, as a summary request carries them when the chat's
    whole request would not fit: no files, and each message cut to cap characters (its start and end kept)."""
    out = []
    for m in messages(nodes):
        m = {k: v for k, v in m.items() if k != "attachments"}
        text = str(m.get("content") or "")
        if len(text) > cap:
            m["content"] = text[: cap * 3 // 4] + f"\n... [{len(text) - cap} characters left out] ...\n" + text[-cap // 4:]
        out.append(m)
    return out


# --- compaction ----------------------------------------------------------------------------------

def size(nodes, msgs, tools):
    """About how many tokens a model call with these messages and tools reads: the last model call's
    input tokens as its provider counted them, when it was made after the last compaction, plus a
    guess (characters / 4) for what came since; else the guess for everything.

    Args:
        nodes: The conversation's nodes, folded (what msgs were made from).
        msgs: The messages about to be sent, the system message first.
        tools: The tool list about to be sent.
    """
    compacted = max((n.get("at") or 0 for n in nodes if n["kind"] == "Compacted"), default=0)
    for i in range(len(nodes) - 1, -1, -1):
        node = nodes[i]
        if node["kind"] != "ModelSaid":
            continue
        used = int((node["body"].get("usage") or {}).get("input_tokens") or 0)
        if used > 0 and (node.get("at") or 0) > compacted:
            return used + tokens(messages(nodes[i:]))
        break
    return tokens(msgs) + len(json.dumps(tools, ensure_ascii=False)) // CHARS_PER_TOKEN


def fold_point(nodes, keep=None, upto=None):
    """Where to cut the nodes for compaction: nodes[:p] are summarized, nodes[p:] kept, p at most upto
    (so nodes[upto] is kept: the request a turn answers). None when nothing can be folded.

    The cut is clean: the kept part does not start inside a tool call (every call the folded part
    makes is answered in it), the folded part has something new (not only an earlier summary) and the
    kept part something said. Of the clean cuts, the earliest that keeps at most 'keep' tokens (a
    guess); the latest clean one when none does; about half when keep is None.
    """
    est = [tokens(messages([n])) for n in nodes]
    if keep is None:
        keep = sum(est) // 2
    clean, open_calls, new = [], set(), False
    for p in range(1, len(nodes) if upto is None else min(len(nodes), upto + 1)):
        node = nodes[p - 1]
        body = node.get("body") or {}
        if node["kind"] == "ModelSaid":
            open_calls |= {c.get("id") for c in body.get("tool_calls") or []}
        elif node["kind"] == "ToolAnswered":
            open_calls.discard(body.get("call_id"))
        new = new or (node["kind"] in SPEAKING and node["kind"] != "Compacted")
        if new and not open_calls and nodes[p]["kind"] not in ("ToolCalled", "ToolAnswered") \
                and any(n["kind"] in SPEAKING for n in nodes[p:]):
            clean.append(p)
    if not clean:
        return None
    return next((p for p in clean if sum(est[p:]) <= keep), clean[-1])


def covers(nodes, p):
    """The Compacted body's "covers" [first, last] for folding nodes[:p]: node ids on the raw path (an
    earlier summary among them stands for its own span, so its span's ends are used)."""
    first, last = nodes[0], nodes[p - 1]
    return [first["body"]["covers"][0] if first["kind"] == "Compacted" else first["id"],
            last["body"]["covers"][1] if last["kind"] == "Compacted" else last["id"]]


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
    return (f"{text[:PREVIEW]}\n... [{len(text)} characters in all; the rest is in {path}. Read it in parts with "
            f"read_file(path, start=..., end=...). It ends:]\n{text[-PREVIEW_END:]}")
