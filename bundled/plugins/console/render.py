"""How things look on the terminal. Pure: no SDK, no state."""

import json

DIM, BOLD, RESET = "\x1b[2m", "\x1b[1m", "\x1b[0m"
SHORT = 100                                    # characters of a tool result or a notice shown on one line
TITLE = 24                                     # characters of a title shown in the prompt


def dim(text, color=True):
    return f"{DIM}{text}{RESET}" if color else text


def bold(text, color=True):
    return f"{BOLD}{text}{RESET}" if color else text


def one_line(value, limit=SHORT):
    """A value as one short line: its first line, cut at 'limit' characters."""
    if not isinstance(value, str):
        try:
            value = json.dumps(value, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            value = str(value)
    lines = value.strip().splitlines()
    text = lines[0] if lines else ""
    more = len(lines) > 1
    if len(text) > limit:
        text, more = text[:limit - 1], True
    return text + ("…" if more else "")


def tool_name(name):
    """The model-facing name back to the member's address: tools__list_files -> tools.list_files."""
    return str(name).replace("__", ".")


def tool_call(event):
    """'· tools.list_files(path='.')' for a tool_call event."""
    args = event.get("args") or {}
    shown = ", ".join(f"{k}={v!r}" for k, v in args.items()) if isinstance(args, dict) else repr(args)
    return one_line(f"· {tool_name(event.get('name', '?'))}({shown})", 2 * SHORT)


def tool_result(event):
    """'  → first line of the result' or '  ✗ the error' for a tool_result event."""
    if event.get("error") is not None:
        return "  ✗ " + one_line(event["error"])
    return "  → " + one_line(event.get("result"))


def prompt(conversation, title):
    """The main prompt: the conversation's short title (or its id), then '> '."""
    title = (title or "").strip() or conversation
    if len(title) > TITLE:
        title = title[:TITLE - 1] + "…"
    return f"{title} > "


def notice(event):
    """The text of a notice for a conversation the console is not showing, or None to show nothing.

    The conversations plugin sends {"type": "notice", "text", "reason", "title", "origin"} once per turn
    that ends where no front end follows; a node event (older senders) shows its ModelSaid text.
    """
    node = event.get("node") if event.get("type") == "node" else None
    if node is not None:
        body = node.get("body") or {}
        if node.get("kind") == "ModelSaid" and body.get("text") and not body.get("interrupted"):
            return one_line(body["text"])
        if node.get("kind") == "TurnEnded" and body.get("reason") not in (None, "completed"):
            return f"turn ended: {body.get('reason')}" + (f" — {body['detail']}" if body.get("detail") else "")
        return None
    text = event.get("text")
    if isinstance(text, str) and text.strip():
        return one_line(text)
    if event.get("type") == "notice" and event.get("reason") not in (None, "completed"):
        return f"turn ended: {event['reason']}"
    return None


def conversation_line(row, current):
    """One row of /list."""
    mark = "*" if row["conversation"] == current else " "
    fork = f"  (fork of {row['parent_conversation']})" if row.get("parent_conversation") else ""
    return f"{mark} {row['conversation']}  {row.get('title') or '(untitled)'}{fork}"


def dialog_text(dialog):
    """The lines that show a dialog: its title, its body, and numbered options for a choice."""
    lines = [dialog.get("title") or "A question"]
    if dialog.get("body"):
        lines.append(str(dialog["body"]))
    if dialog.get("type") == "choice":
        for i, option in enumerate(dialog.get("options") or [], 1):
            lines.append(f"  {i}. {option.get('label') or option.get('answer')}")
    return lines


def dialog_prompt(dialog):
    kind = dialog.get("type")
    default = dialog.get("default")
    hint = {"choice": f"1-{len(dialog.get('options') or [])}", "boolean": "y/n",
            "integer": "a whole number", "number": "a number"}.get(kind, "")
    if default is not None:
        hint = (hint + ", " if hint else "") + f"default {default}"
    return f"({hint}; empty line: leave it) > " if hint else "(empty line: leave it) > "


def parse_answer(dialog, line):
    """The answer a typed line gives: (True, answer) or (False, what to type instead)."""
    kind, text = dialog.get("type"), line.strip()
    if kind == "choice":
        options = dialog.get("options") or []
        if text.isdigit() and 1 <= int(text) <= len(options):
            return True, options[int(text) - 1].get("answer")
        for option in options:
            if text.lower() in (str(option.get("answer")).lower(), str(option.get("label") or "").lower()):
                return True, option.get("answer")
        return False, f"type a number from 1 to {len(options)}"
    if kind == "boolean":
        if text.lower() in ("y", "yes", "true"):
            return True, True
        if text.lower() in ("n", "no", "false"):
            return True, False
        return False, "type y or n"
    if kind == "integer":
        try:
            return True, int(text)
        except ValueError:
            return False, "type a whole number"
    if kind == "number":
        try:
            return True, float(text)
        except ValueError:
            return False, "type a number"
    return True, line
