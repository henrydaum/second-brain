"""How the console's questions look on the terminal, and how a typed line becomes an answer. Pure: no SDK, no state.

Everything the console writes goes through plain(), so a terminal that only shows ASCII (a plain C locale) shows
dashes, arrows, dots and quotes as ASCII instead of question marks.
"""

import json

# Common punctuation -> ASCII. Other characters are left alone.
ASCII = str.maketrans({
    "—": "-", "–": "-", "‒": "-", "―": "-", "‐": "-", "‑": "-", "−": "-",
    "…": "...", "·": "*", "•": "*", "∙": "*", "●": "*",
    "→": "->", "←": "<-", "⇒": "=>", "↔": "<->",
    "‘": "'", "’": "'", "‚": "'", "‛": "'", "′": "'",
    "“": '"', "”": '"', "„": '"', "‟": '"', "″": '"',
    "«": "<<", "»": ">>", "‹": "<", "›": ">",
    "✗": "x", "✘": "x", "✓": "v", "✔": "v",
    "≤": "<=", "≥": ">=", "≠": "!=", "×": "x",
    " ": " ", " ": " ", " ": " ", " ": " ", " ": " ",
    "​": "", "﻿": "",
})


def plain(text):
    """Text with the common non-ASCII punctuation (dashes, ellipsis, arrows, bullets, curly quotes,
    odd spaces) replaced by ASCII; every other character is left as it is."""
    return str(text).translate(ASCII)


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


def secret(schema):
    """Whether any part of a question's answer is a secret, so what is typed must not show."""
    parts = [schema.get("items"), schema.get("additionalProperties"), *(schema.get("properties") or {}).values()]
    return schema.get("writeOnly") is True or any(secret(p) for p in parts if isinstance(p, dict))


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
        hint = (hint + ", " if hint else "") + f"now {shown}"
    if secret(schema):
        hint = (hint + ", " if hint else "") + "what you type does not show"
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
        named = [label for _, label in choices]
        if len(named) <= 6:                            # a few: their words too, since a typed one may not be listed
            return False, f"type {', '.join(named[:-1])} or {named[-1]}, or a number from 1 to {len(choices)}" \
                if len(named) > 1 else f"type {named[0]} or 1"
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
