"""Values: what a setting holds and what a question asks for, declared as JSON Schema.

A plugin's setting and a question put to the person (sdk.dialog.ask) are both a
schema — a small part of JSON Schema (json-schema.org), the format tools, OpenAPI,
VS Code's settings and MCP's questions use — so a front end draws them alike and
the kernel checks them alike:

    {"type": "integer", "minimum": 1, "default": 25, "description": "How many results."}
    {"type": "string", "enum": ["metric", "imperial"]}
    {"type": "string", "oneOf": [{"const": "once", "title": "Allow once"}, ...]}   choices with labels
    {"type": "string", "format": "folder"}                  an absolute path (or ""); a picker
    {"type": "array", "items": {"type": "string", "format": "file"}}
    {"type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"],
     "additionalProperties": False}
    {"type": "string", "writeOnly": True}                   a secret: hidden as it is typed, never shown
                                                            again, only its owner reads it back
    {"type": "object", "properties": {"user": {"type": "string"},
     "password": {"type": "string", "writeOnly": True}}}    a question with one secret field (a setting
                                                            is a secret as a whole, or not at all)

The keywords are those in KEYWORDS and nothing else; 'type' is always declared
(string, boolean, integer, number, array, object). A file or folder need not
exist yet, but what is there must be of that kind; '~' in it is expanded when it
is stored or answered. Approvals are always the allow/deny choice.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

TYPES = {"string": lambda v: isinstance(v, str) and len(v) <= MAX_TEXT,
         "boolean": lambda v: isinstance(v, bool),
         "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
         "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and (isinstance(v, int) or math.isfinite(v)),
         "array": lambda v: isinstance(v, list),
         "object": lambda v: isinstance(v, dict) and all(isinstance(k, str) for k in v)}
NAMES = {"string": "text", "boolean": "true or false", "integer": "a whole number", "number": "a number",
         "array": "a list", "object": "a JSON object (names and values)"}
KEYWORDS = ("type", "enum", "oneOf", "items", "properties", "required", "additionalProperties", "format",
            "minimum", "maximum", "writeOnly", "default", "description", "title")
FORMATS = ("file", "folder")
MAX_TEXT = 100_000                  # longest text value
MAX_OPTIONS = 50
SECRETS: set[str] = set()           # "owner.name" of every setting declared writeOnly, learned as declarations are read


def declare(schema: Any, where: str = "") -> dict:
    """'schema' checked, and returned with its default as it is kept ('~' expanded). ValueError says
    what is wrong, and where ("items: it needs a type"); a misspelt or unsupported keyword is refused
    rather than ignored. Every bad schema is a ValueError: one plugin's must not stop the others."""
    at, inner = (f"{where}: " if where else ""), (lambda part: f"{where}.{part}" if where else part)
    if not isinstance(schema, dict):
        raise ValueError(f"{at}it must be a schema, like {{'type': 'string'}}")
    for key in sorted(set(schema) - set(KEYWORDS), key=str):
        raise ValueError(f"{at}{key!r} is not one of {', '.join(KEYWORDS)}")
    kind = schema.get("type")
    if not isinstance(kind, str) or kind not in TYPES:      # "text", ["string", "null"]: not in this subset
        raise ValueError(f"{at}{'it needs a type' if kind is None else f'{kind!r} is not a type'}: "
                         f"'type' is one of {', '.join(TYPES)}")
    if ("items" in schema and kind != "array") or ({"properties", "required", "additionalProperties"} & set(schema)
                                                    and kind != "object") or ("format" in schema and kind != "string"):
        raise ValueError(f"{at}'items' are for an array, 'properties' and the rest for an object, 'format' for a string")
    if {"minimum", "maximum"} & set(schema) and (kind not in ("integer", "number") or not all(TYPES["number"](schema.get(
            k, 0)) for k in ("minimum", "maximum")) or schema.get("minimum", -math.inf) > schema.get("maximum", math.inf)):
        raise ValueError(f"{at}'minimum' and 'maximum' are numbers, the first not above the second, for an integer or a number")
    if schema.get("format", "file") not in FORMATS:
        raise ValueError(f"{at}'format' is one of {', '.join(FORMATS)}")
    if not isinstance(schema.get("writeOnly", False), bool):
        raise ValueError(f"{at}'writeOnly' is True or False")
    if not all(isinstance(schema.get(k, ""), str) for k in ("title", "description")) \
            or not isinstance(schema.get("properties", {}), dict) or not isinstance(schema.get("required", []), list) \
            or not all(isinstance(n, str) for n in schema.get("required", [])) \
            or not isinstance(schema.get("additionalProperties", True), (bool, dict)):
        raise ValueError(f"{at}'title' and 'description' are text, 'properties' maps names to schemas, 'required' "
                         "lists names, 'additionalProperties' is True, False or a schema")
    if "enum" in schema or "oneOf" in schema:
        options = choices(schema)
        if not 0 < len(options) <= MAX_OPTIONS or not all(is_json(o) and TYPES[kind](o) for o in options) \
                or len(set(map(json.dumps, options))) != len(options):
            raise ValueError(f"{at}its choices must be 1 to {MAX_OPTIONS} different {kind} values")
    if "items" in schema:
        declare(schema["items"], inner("items"))
    for name, sub in (schema.get("properties") or {}).items():
        declare(sub, inner(name))
    if not set(schema.get("required", [])) <= set(schema.get("properties") or {}):
        raise ValueError(f"{at}'required' names only its 'properties'")
    if isinstance(schema.get("additionalProperties"), dict):
        declare(schema["additionalProperties"], inner("(any other name)"))
    if "default" in schema and problem(schema, schema["default"]):
        raise ValueError(f"{at}the default {schema['default']!r} does not fit: {problem(schema, schema['default'])}")
    return {**schema, "default": expand(schema, schema["default"])} if "default" in schema else schema


def has_secret(schema: dict) -> bool:
    """Whether any part of a schema is writeOnly: all of it, or a field or the items within."""
    parts = [schema.get("items"), schema.get("additionalProperties"), *(schema.get("properties") or {}).values()]
    return schema.get("writeOnly") is True or any(has_secret(p) for p in parts if isinstance(p, dict))


def secret_parts(schema: dict, value: Any) -> list:
    """The parts of 'value' its schema marks writeOnly: all of it, or what fills its secret fields and items."""
    if schema.get("writeOnly") is True:
        return [value]
    if isinstance(value, list) and isinstance(schema.get("items"), dict):
        return [p for v in value for p in secret_parts(schema["items"], v)]
    extra = schema.get("additionalProperties") if isinstance(schema.get("additionalProperties"), dict) else {}
    return [p for k, v in value.items() for p in secret_parts((schema.get("properties") or {}).get(k, extra), v)] \
        if isinstance(value, dict) else []


def choices(schema: dict) -> list:
    """The values a choice allows: its 'enum', or its 'oneOf' consts ([] if it is not a choice)."""
    if "enum" in schema and "oneOf" in schema:
        raise ValueError("a choice has 'enum' or 'oneOf', not both")
    if "oneOf" in schema:
        options = schema["oneOf"]
        if not isinstance(options, list) or not all(isinstance(o, dict) and "const" in o and set(o) <= {"const", "title"}
                                                    and isinstance(o.get("title", ""), str) for o in options):
            raise ValueError("'oneOf' is a list of {'const': value, 'title': label}")
        return [o["const"] for o in options]
    if not isinstance(schema.get("enum", []), list):
        raise ValueError("'enum' is a list of the values allowed")
    return list(schema.get("enum", []))


def problem(schema: dict, value: Any, where: str = "") -> str:
    """What is wrong with 'value' for this schema, in words for the person; "" if it fits."""
    kind, at = schema["type"], f"{where}: " if where else ""
    if not TYPES[kind](value) or kind in ("array", "object") and not is_json(value):
        return f"{at}it must be {NAMES[kind]}"
    options = choices(schema)
    if options and not any(value == o and isinstance(value, bool) == isinstance(o, bool) for o in options):   # 2 is 2.0
        shown = [o.get("title", o["const"]) for o in schema["oneOf"]] if "oneOf" in schema else options
        return f"{at}it must be one of {', '.join(map(str, shown))}"
    if kind in ("integer", "number") and not schema.get("minimum", value) <= value <= schema.get("maximum", value):
        return f"{at}it must be " + " and ".join(f"{w} {schema[k]}" for k, w in (("minimum", "at least"), ("maximum", "at most")) if k in schema)
    if schema.get("format") in FORMATS:          # absolute (or empty: none); if something is there, it is that kind
        p = Path(os.path.expanduser(value)) if "\0" not in value else None
        if value and not (p and p.is_absolute() and not (p.exists() and p.is_dir() != (schema["format"] == "folder"))):
            return f"{at}it must be the full path of a {schema['format']} (or empty)"
    for i, item in enumerate(value if kind == "array" and "items" in schema else []):
        if why := problem(schema["items"], item, f"{where}[{i}]"):
            return why
    for name in (schema.get("required", []) if kind == "object" else []):
        if name not in value:
            return f"{at}it needs {name!r}"
    for name, item in (value.items() if kind == "object" else []):
        sub = (schema.get("properties") or {}).get(name, schema.get("additionalProperties", True))
        if sub is False:
            names = ", ".join(schema.get("properties") or {})
            return f"{at}{name!r} is not allowed" + (f": only {names}" if names else "")
        if isinstance(sub, dict) and (why := problem(sub, item, f"{where}.{name}" if where else name)):
            return why
    return ""


def expand(schema: dict, value: Any) -> Any:
    """'value' as it is kept: every file's and folder's '~' expanded (None stays None: no answer)."""
    if isinstance(value, str) and schema.get("format") in FORMATS:
        return os.path.expanduser(value)
    if isinstance(value, list) and "items" in schema:
        return [expand(schema["items"], v) for v in value]
    if isinstance(value, dict) and schema.get("type") == "object":
        props, other = schema.get("properties") or {}, schema.get("additionalProperties")
        return {k: expand(props.get(k, other if isinstance(other, dict) else {}), v) for k, v in value.items()}
    return value


def is_json(value: Any) -> bool:
    """Whether JSON gives 'value' back as it is: not NaN, a tuple, or a name that is not text, however deep."""
    try:
        return json.loads(json.dumps(value, allow_nan=False)) == value
    except (TypeError, ValueError):
        return False
