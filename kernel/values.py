"""Values: one standard for what a setting holds and what a question asks for.

A plugin's setting and a question put to the person (sdk.dialog.ask) are declared
alike, so a front end draws them alike and the kernel checks them alike.

    type      the value                             drawn as
    text      a string                              a text field
    boolean   True or False                         two buttons, or a switch
    integer   a whole number                        a number field
    decimal   a finite number, whole or not         a number field
    choice    one of the options' answers           a list or buttons, with the options' labels
    file      an absolute path, or "" for none      a picker that chooses a file
    folder    an absolute path, or "" for none      a picker that chooses a folder
    json      any JSON, shaped like the default     a JSON editor, or a page of its own

and, with any type:

    options   a choice's: strings, or {"answer": str, "label": str}
    list      True: a list of any number of such values
    secret    hidden as it is typed and never shown again: only its owner reads it back
              (others read "(set)"), and the log and observers see "(secret)"
    default   the value to start from, or to suggest

'type' is always declared: nothing is guessed from the default (a question's is
text unless it says otherwise). A file or folder need not exist
yet, but what is there must be of that kind; '~' in it is expanded when it is
stored or answered. Approvals are not declared: they are always the allow/deny
question.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

TYPES = ("text", "boolean", "integer", "decimal", "choice", "file", "folder", "json")
KEYS = ("type", "options", "list", "secret", "default")
MAX_TEXT = 100_000                  # longest text value
MAX_OPTIONS = 50
SECRETS: set[str] = set()           # "owner.name" of every setting declared secret, learned as declarations are read


def declare(decl: dict, keys: tuple = KEYS) -> dict:
    """A declaration checked, with 'list' and 'secret' filled in (a choice's options as
    [{"answer", "label"}]). 'keys' are the keys it may have. ValueError says what is wrong."""
    for extra in sorted(set(decl) - set(keys), key=str):        # a typo would be ignored without a word
        raise ValueError(f"{extra!r} is not one of {', '.join(keys)}")
    d = decl.get("default")
    if not is_json(d):
        raise ValueError("the default must be JSON data")
    kind = decl.get("type")
    if kind not in TYPES:
        raise ValueError(f"it needs a 'type': one of {', '.join(TYPES)}")
    out = {**decl, "list": decl.get("list", False), "secret": decl.get("secret", False)}
    if not isinstance(out["list"], bool) or not isinstance(out["secret"], bool) or out["list"] and kind == "json":
        raise ValueError("'list' and 'secret' are True or False, and json is never a 'list' (a JSON list is one value)")
    if ("options" in decl) != (kind == "choice"):
        raise ValueError("'options' are for a choice, and it needs them")
    if kind == "choice":
        out["options"] = choices(decl["options"])
    if d is not None and problem(out, d):
        raise ValueError(f"the default {d!r} does not fit: {problem(out, d)}")
    out["default"] = expand(out, d)
    return out


def fits(decl: dict, value: Any) -> bool:
    """May a value declared so (a declare() result) be 'value'?"""
    if decl["type"] == "json":                     # like the default: a dict for a dict; with none, any JSON
        d = decl.get("default")
        return is_json(value) and (d is None or type(value) is type(d))
    items = (value if isinstance(value, list) else None) if decl["list"] else [value]
    return items is not None and all(one_fits(decl["type"], decl.get("options", []), v) for v in items)


def one_fits(type_: str, options: list, value: Any) -> bool:
    """Is 'value' one value of this type, bounds aside?"""
    if type_ == "choice":
        return any(value == o["answer"] and type(value) is type(o["answer"]) for o in options)
    if type_ == "boolean":
        return isinstance(value, bool)
    if type_ == "text":
        return isinstance(value, str) and len(value) <= MAX_TEXT
    if type_ in ("file", "folder"):                # absolute (or empty: none); if something is there, it is that kind
        p = Path(os.path.expanduser(value)) if isinstance(value, str) and len(value) <= MAX_TEXT and "\0" not in value else None
        return p is not None and (not value or p.is_absolute() and not (p.exists() and p.is_dir() != (type_ == "folder")))
    if type_ == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if type_ == "decimal":
        return isinstance(value, (int, float)) and not isinstance(value, bool) and (isinstance(value, int) or math.isfinite(value))
    return False


def expand(decl: dict, value: Any) -> Any:
    """'value' as it is kept: a file's or folder's '~' expanded (None stays None: no answer)."""
    if value is None or decl["type"] not in ("file", "folder"):
        return value
    return [os.path.expanduser(v) for v in value] if isinstance(value, list) else os.path.expanduser(value)


def choices(options: Any) -> list[dict]:
    """A choice's options as [{"answer", "label"}], from strings or such dicts. ValueError says what is wrong."""
    if not isinstance(options, list) or not 0 < len(options) <= MAX_OPTIONS:
        raise ValueError(f"a choice needs options: a list of 1 to {MAX_OPTIONS}")
    out = [{"answer": o, "label": o} if isinstance(o, str) else o for o in options]
    if not all(isinstance(o, dict) and isinstance(o.get("answer"), str) and isinstance(o.get("label", ""), str) for o in out):
        raise ValueError("each option is a string, or {'answer': str, 'label': str}")
    if len({o["answer"] for o in out}) != len(out):
        raise ValueError("two options have the same answer")
    return [{"answer": o["answer"], "label": o.get("label", o["answer"])} for o in out]


NAMES = {"text": "text", "boolean": "true or false", "integer": "a whole number", "decimal": "a number",
         "file": "the full path of a file (or empty)", "folder": "the full path of a folder (or empty)", "json": "JSON"}


def problem(decl: dict, value: Any) -> str:
    """What is wrong with 'value' for this declaration, in words for the person; "" if it fits."""
    if fits(decl, value):
        return ""
    kind, d = decl["type"], decl.get("default")
    what = "one of " + ", ".join(o["answer"] for o in decl["options"]) if kind == "choice" else \
        f"JSON shaped like {json.dumps(d)}" if kind == "json" and d is not None else NAMES[kind]
    return f"it must be {'a list, each ' if decl['list'] else ''}{what}"


def is_json(value: Any) -> bool:
    try:
        json.dumps(value)
    except (TypeError, ValueError):
        return False
    return not isinstance(value, (tuple, set, bytes))
