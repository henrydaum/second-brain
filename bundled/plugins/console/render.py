"""How things look on the terminal. Pure: no SDK, no state.

Everything the console writes goes through plain(), so a terminal that only shows ASCII (a plain
C locale) shows dashes, arrows, dots and quotes as ASCII instead of question marks.
"""

import json
import time

DIM, BOLD, RESET = "\x1b[2m", "\x1b[1m", "\x1b[0m"
SHORT = 100                                    # characters of a tool result or a notice shown on one line
TITLE = 24                                     # characters of a title shown in the prompt
LIST_TITLE = 40                                # characters of a title shown by /list

# Common punctuation -> ASCII. Other characters are left alone.
ASCII = str.maketrans({
    "\u2014": "-", "\u2013": "-", "\u2012": "-", "\u2015": "-", "\u2010": "-", "\u2011": "-", "\u2212": "-",
    "\u2026": "...", "\u00b7": "*", "\u2022": "*", "\u2219": "*", "\u25cf": "*",
    "\u2192": "->", "\u2190": "<-", "\u21d2": "=>", "\u2194": "<->",
    "\u2018": "'", "\u2019": "'", "\u201a": "'", "\u201b": "'", "\u2032": "'",
    "\u201c": '"', "\u201d": '"', "\u201e": '"', "\u201f": '"', "\u2033": '"',
    "\u00ab": "<<", "\u00bb": ">>", "\u2039": "<", "\u203a": ">",
    "\u2717": "x", "\u2718": "x", "\u2713": "v", "\u2714": "v",
    "\u2264": "<=", "\u2265": ">=", "\u2260": "!=", "\u00d7": "x",
    "\u00a0": " ", "\u2002": " ", "\u2003": " ", "\u2009": " ", "\u202f": " ",
    "\u200b": "", "\ufeff": "",
})


def plain(text):
    """Text with the common non-ASCII punctuation (dashes, ellipsis, arrows, bullets, curly quotes,
    odd spaces) replaced by ASCII; every other character is left as it is."""
    return str(text).translate(ASCII)


def dim(text, color=True):
    return f"{DIM}{text}{RESET}" if color else text


def usage(u):
    """One line for a turn's token use, or "" when there is none: "tokens: 12,340 in (11,900 cached, 96%), 120 out"."""
    if not isinstance(u, dict) or not u.get("input"):
        return ""
    cached = int(u.get("cached") or 0)
    share = f", {round(100 * cached / u['input'])}%" if u["input"] else ""
    calls = f" over {u['calls']} model calls" if int(u.get("calls") or 0) > 1 else ""
    return f"tokens: {u['input']:,} in ({cached:,} cached{share}), {int(u.get('output') or 0):,} out{calls}"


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
    return text + ("..." if more else "")


def tool_name(name):
    """The model-facing name back to the member's address: tools__list_files -> tools.list_files."""
    return str(name).replace("__", ".")


def tool_call(event):
    """'* tools.list_files(path='.')' for a tool_call event."""
    args = event.get("args") or {}
    shown = ", ".join(f"{k}={v!r}" for k, v in args.items()) if isinstance(args, dict) else repr(args)
    return one_line(f"* {tool_name(event.get('name', '?'))}({shown})", 2 * SHORT)


def reasoning(text):
    """'thinking... first line of it' for the model's reasoning, to be shown dimmed on one line."""
    first = one_line(text)
    return f"thinking... {first}" if first else "thinking..."


def tool_result(event):
    """'  -> first line of the result' or '  x the error' for a tool_result event."""
    if event.get("error") is not None:
        return "  x " + one_line(event["error"])
    return "  -> " + one_line(event.get("result"))


def hook_failed(event):
    """'(hook memory.remember failed: the reason)' for a hook_failed event."""
    return one_line(f"(hook {event.get('hook', '?')} failed: {event.get('error', '')}", 2 * SHORT) + ")"


def short(title, limit=TITLE):
    """A title cut to 'limit' characters ("..." at the end when cut)."""
    title = " ".join(str(title or "").split()) or "New conversation"
    if len(title) <= limit:
        return title
    cut = title[:limit - 3]
    if " " in cut and cut.rindex(" ") >= limit // 2:        # between words when that keeps most of it
        cut = cut[:cut.rindex(" ")]
    return cut.rstrip() + "..."


def prompt(title):
    """The main prompt: the conversation's short title, then '> '."""
    return f"{short(title)} > "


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
            return f"turn ended: {body.get('reason')}" + (f" - {body['detail']}" if body.get("detail") else "")
        return None
    text = event.get("text")
    if isinstance(text, str) and text.strip():
        return one_line(text)
    if event.get("type") == "notice" and event.get("reason") not in (None, "completed"):
        return f"turn ended: {event['reason']}"
    return None


def conversation_lines(rows, current, now=None):
    """/list: rows newest first, each {conversation, title, messages, last (a time)}; numbered from 1,
    * on the current one: '* 1. Weekend plans   (12 messages, 2 hours ago)'."""
    now = time.time() if now is None else now
    titles = [short(r.get("title"), LIST_TITLE) for r in rows]
    width = max((len(t) for t in titles), default=0)
    digits = len(str(len(rows)))
    out = []
    for i, (row, title) in enumerate(zip(rows, titles), 1):
        mark = "*" if row["conversation"] == current else " "
        n = row.get("messages") or 0
        count = f"{n} message{'' if n == 1 else 's'}"
        out.append(f"{mark} {str(i).rjust(digits)}. {title.ljust(width)}  ({count}, {ago(now - (row.get('last') or now))})")
    return out


def ago(seconds):
    """'just now', '5 minutes ago', '2 hours ago', '3 days ago'."""
    seconds = max(0, int(seconds))
    for size, unit in ((86400, "day"), (3600, "hour"), (60, "minute")):
        if seconds >= size:
            n = seconds // size
            return f"{n} {unit}{'' if n == 1 else 's'} ago"
    return "just now"


def options(schema):
    """A choice's options as [(value, label)]: its oneOf consts and titles, or its enum; [] if not a choice."""
    if "oneOf" in schema:
        return [(o["const"], o.get("title") or str(o["const"])) for o in schema["oneOf"]]
    return [(v, str(v)) for v in schema.get("enum", [])]


def _one_of(schema):
    """The schema of one value: an array's items, or the schema itself."""
    return schema.get("items", {}) if schema.get("type") == "array" else schema


def dialog_text(dialog):
    """The lines that show a dialog: its title, its body, and numbered options for a choice."""
    lines = [dialog.get("title") or "A question"]
    if dialog.get("body"):
        lines.append(str(dialog["body"]))
    for i, (_, label) in enumerate(options(_one_of(dialog.get("schema") or {})), 1):
        lines.append(f"  {i}. {label}")
    return lines


def dialog_prompt(dialog):
    schema = dialog.get("schema") or {}
    one, default = _one_of(schema), schema.get("default")
    hint = f"1-{len(options(one))}" if options(one) else {"file": "a file's full path", "folder": "a folder's full path"}.get(
        one.get("format")) or {"boolean": "y/n", "integer": "a whole number", "number": "a number", "object": "JSON",
                               "array": "JSON"}.get(one.get("type"), "")
    if schema.get("type") == "array" and "items" in schema:
        hint = 'a list like ["a", "b"], or one' + (f": {hint}" if hint else "")
    if default is not None:
        shown = "(hidden)" if schema.get("writeOnly") else json.dumps(default) if isinstance(default, (list, dict)) \
            else ("y" if default else "n") if isinstance(default, bool) else default
        hint = (hint + ", " if hint else "") + f"default {shown}"
    empty = "empty line: deny" if dialog.get("kind") == "approval" else "empty line: no answer"
    return f"({hint}; {empty}) > " if hint else f"({empty}) > "


def parse_answer(dialog, line):
    """The answer a typed line gives: (True, answer) or (False, what to type instead). Whether it fits
    the question (a full path, JSON of the right shape) is the kernel's to say: sdk.dialog.check."""
    schema, text = dialog.get("schema") or {}, line.strip()
    if schema.get("type") != "array" or "items" not in schema:
        return _one(schema, line)
    if not text.startswith("["):                       # one value: a list of one
        ok, answer = _one(schema["items"], line)
        return (True, [answer]) if ok else (False, answer)
    try:
        items = json.loads(text)
    except ValueError:
        return False, 'type a list like ["a", "b"], or a single value'
    answers = []
    for item in items if isinstance(items, list) else [items]:
        ok, answer = _one(schema["items"], item if isinstance(item, str) else json.dumps(item))
        if not ok:
            return False, f"{item!r}: {answer}"
        answers.append(answer)
    return True, answers


def _one(schema, line):
    """One value of the schema from typed text: (True, value) or (False, what to type instead)."""
    kind, text, choices = schema.get("type"), line.strip(), options(schema)
    if choices:
        if text.isdigit() and 1 <= int(text) <= len(choices):
            return True, choices[int(text) - 1][0]
        for value, label in choices:
            if text.lower() in (str(value).lower(), label.lower()):
                return True, value
        return False, f"type a number from 1 to {len(choices)}"
    if kind in ("object", "array"):
        try:
            return True, json.loads(text)
        except ValueError:
            return False, 'type JSON, like {"name": "value"} or ["a", "b"]'
    if kind == "boolean":
        if text.lower() in ("y", "yes", "true", "on"):
            return True, True
        if text.lower() in ("n", "no", "false", "off"):
            return True, False
        return False, "type y or n"
    if kind in ("integer", "number"):
        try:
            return True, int(text) if kind == "integer" else float(text)
        except ValueError:
            return False, "type a whole number" if kind == "integer" else "type a number"
    return True, text if schema.get("format") else line
