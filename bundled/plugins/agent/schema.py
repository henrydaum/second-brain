"""The JSON Schema a model is given for a tool's arguments: worked out from the tool's annotations and the Args: lines of
its docstring, as sdk.kinds.list("tool") describes them."""

import ast
import re

ARG_LINE = re.compile(r"^(\s+)(\*{0,2}[A-Za-z_]\w*)(?:\s*\([^)]*\))?:\s*(.*)$")   # "    city: the city's name"
SECTION = re.compile(r"^[A-Z][A-Za-z ]*:\s*$")                                    # "Args:", "Returns:"
SIMPLE = {"str": "string", "int": "integer", "float": "number", "bool": "boolean", "list": "array", "dict": "object",
          "None": "null"}


def arguments(member):
    """The schema for a member's arguments. A type the rules below don't cover gets {} (any).

    Args:
        member: One entry of sdk.kinds.list("tool"): its doc and parameters are read.
    """
    docs, properties, required = args_doc(member.get("doc") or ""), {}, []
    for p in member.get("parameters") or []:
        name = p["name"]
        if name.startswith("*"):
            continue
        prop = typed(p["annotation"])
        if name in docs:
            prop["description"] = docs[name]
        if p["required"]:
            required.append(name)
        else:
            prop["default"] = p["default"]
            if p["default"] is None and "type" in prop:              # x: str = None
                prop = optional(prop, {"type": "null"})
        properties[name] = prop
    return {"type": "object", "properties": properties, "required": required}


def args_doc(doc):
    """The 'Args:' section of a Google-style docstring: {name: its text}. An entry is 'name: text' (or
    'name (type): text'); more-indented lines continue it."""
    lines, out = doc.splitlines(), {}
    start = next((i for i, line in enumerate(lines) if line.strip() == "Args:"), None)
    if start is None:
        return out
    name, indent = "", 0
    for line in lines[start + 1:]:
        if not line.strip():
            continue
        if SECTION.match(line) or not line[0].isspace():
            break                                                    # "Returns:" or text at the section's own level
        entry = ARG_LINE.match(line)
        if entry and (not name or len(entry.group(1)) <= indent):
            name, indent = entry.group(2), len(entry.group(1))
            out[name] = entry.group(3).strip()
        elif name:
            out[name] = (out[name] + " " + line.strip()).strip()
    return out


def typed(annotation):
    """The schema for one annotation's source text, or {} for one not covered."""
    try:
        return _node(ast.parse(annotation, mode="eval").body) if annotation else {}
    except SyntaxError:
        return {}


def _node(node):
    if isinstance(node, ast.Constant) and node.value is None:
        return {"type": "null"}
    if isinstance(node, ast.Name):
        return {"type": SIMPLE[node.id]} if node.id in SIMPLE else {}
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):        # X | None
        return optional(_node(node.left), _node(node.right))
    if isinstance(node, ast.Subscript):
        head = ast.unparse(node.value).removeprefix("typing.")
        inner = list(node.slice.elts) if isinstance(node.slice, ast.Tuple) else [node.slice]
        if head in ("list", "List") and len(inner) == 1:
            return {"type": "array", "items": _node(inner[0])}
        if head in ("dict", "Dict") and len(inner) == 2:
            return {"type": "object", "additionalProperties": _node(inner[1])}
        if head == "Optional" and len(inner) == 1:
            return optional(_node(inner[0]), {"type": "null"})
        if head == "Literal" and all(isinstance(i, ast.Constant) for i in inner):
            return {"enum": [i.value for i in inner]}
    return {}


def optional(left, right):
    """X | None: X's schema, with "null" among its types. Other unions are {} (any)."""
    if {"type": "null"} not in (left, right):
        return {}
    other = left if right == {"type": "null"} else right
    if "type" in other:
        types = other["type"] if isinstance(other["type"], list) else [other["type"]]
        return {**other, "type": types + ["null"] * ("null" not in types)}
    if "enum" in other:
        return {**other, "enum": other["enum"] + [None] * (None not in other["enum"])}
    return {}
