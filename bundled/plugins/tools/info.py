"""What the info tool answers: the SDK guide and the docs by section, the plugins, the kinds,
the tools, the callable methods and the person's permissions. Each function takes the sdk of the
call and answers text."""

import json
import posixpath

from .text import contents, find_section, plain, section_text, sections

# Keyed in capitals: the topic the model passes is compared after .upper().
TOPICS = {
    "SDK": "the plugin SDK guide (docs/SDK.md) by section; name = a section number or title",
    "DOCS": "the design docs (docs/*.md, README.md); name = a file, section = one of its sections",
    "PLUGINS": "every plugin, its state and why it is not running; name = one plugin in detail",
    "KINDS": "the kinds of member (tool, llm_backend, ...); name = one kind and its members",
    "TOOLS": "the tools you can call and their parameters; name = one tool in detail",
    "METHODS": "every method callable now (SDK and plugins); name = one method, or a capability like \"fs\"",
    "PERMISSIONS": "the approval mode, and what the person always allowed or always denied",
}
STANDING_WORDS = {"code": "run code that uses", "pip": "install Python packages"}   # keys that are not methods


def menu() -> str:
    """The list of topics, with how to ask for each."""
    lines = ["info topics - call info(topic=..., name=...):"]
    lines += [f"  {t.lower():<11} {what}" for t, what in TOPICS.items()]
    lines.append("Check here before saying something is not installed, not possible or unknown.")
    return "\n".join(lines)


def docs_folder(sdk) -> str:
    """The docs folder: beside the bundled plugins folder, in the app's own folder."""
    return posixpath.join(posixpath.dirname(sdk.paths.get("bundled").replace("\\", "/").rstrip("/")), "docs")


def markdown(sdk, path: str, title: str, name: str, ask: str, limit: int) -> str:
    """A markdown file's table of contents, or one section of it.

    Args:
        sdk: The sdk of the call.
        path: The markdown file.
        title: What to call the file in the answer.
        name: A section number or title; "" for the table of contents.
        ask: How the model asks for one section, e.g. 'info(topic="sdk", name=...)'.
        limit: The most characters a section may fill before only its own part is shown.
    """
    text = sdk.fs.read(path)
    found = sections(text)
    if not name:
        return (f"{title}: {len(found)} sections. Read one with {ask} "
                f"(its number or title):\n" + contents(found))
    hits = find_section(found, name)
    if not hits:
        raise sdk.Failed(f"{title} has no section matching '{name}'; its sections are:\n" + contents(found),
                         "not_found")
    if len(hits) > 1:
        return (f"several sections of {title} match '{name}'; ask again with one number:\n"
                + "\n".join(f"  {s['number']}. {s['title']}" for s in hits))
    return section_text(text, hits[0], found, limit)


def doc_files(sdk) -> list[str]:
    """The paths of the docs: README.md of the app, then docs/*.md."""
    folder = docs_folder(sdk)
    out = []
    readme = posixpath.join(posixpath.dirname(folder), "README.md")
    if sdk.fs.exists(readme):
        out.append(readme)
    if sdk.fs.exists(folder):
        found = sdk.fs.list(folder, glob="*.md", files_only=True)
        out += [str(e["path"] if isinstance(e, dict) else e).replace("\\", "/") for e in found["entries"]]   # Windows: "\" paths
    return out


def docs(sdk, name: str, section: str, limit: int) -> str:
    """The list of docs, one doc's sections, or one section."""
    files = doc_files(sdk)
    if not name:
        lines = [f"{len(files)} docs. Read one's sections with info(topic=\"docs\", name=<file>), "
                 "then one section with section=<number or title>:"]
        for path in files:
            first = next((ln.lstrip("# ").strip() for ln in sdk.fs.read(path).splitlines() if ln.strip()), "")
            lines.append(f"  {posixpath.basename(path)} - {first[:100]}")
        return "\n".join(lines)
    want = plain(name).removesuffix(".md")
    match = [p for p in files if plain(posixpath.basename(p)).removesuffix(".md") == want]
    if not match:
        raise sdk.Failed(f"no doc named '{name}'; the docs are: "
                         + ", ".join(posixpath.basename(p) for p in files), "not_found")
    base = posixpath.basename(match[0])
    return markdown(sdk, match[0], base, section, f'info(topic="docs", name="{base}", section=...)', limit)


def signature(params: list[dict]) -> str:
    """A parameter list as text, e.g. 'a: str, b: int = 3'.

    Args:
        params: Dicts with name, annotation or type, default and required.
    """
    parts = []
    for p in params:
        text = p["name"]
        ann = p.get("annotation") or p.get("type") or ""
        if ann:
            text += f": {ann}"
        if not p.get("required", False):
            text += f" = {json.dumps(p.get('default'), default=str)}"
        parts.append(text)
    return ", ".join(parts)


def first_line(doc: str) -> str:
    """The first paragraph of a docstring on one line (at most 200 characters), or ''."""
    para = " ".join((doc or "").strip().split("\n\n", 1)[0].split())
    return para if len(para) <= 200 else para[:197] + "..."


def plugins(sdk, name: str) -> str:
    """Every plugin with its state, or one plugin in detail."""
    listed = sdk.plugins.list()
    if not name:
        lines = [f"{len(listed)} plugins (name [state] tree - description):"]
        for p in listed:
            lines.append(f"  {p['name']} [{p['state']}] {p.get('tree', '')} - {first_line(p.get('description', ''))}")
            if p.get("error"):
                lines.append(f"      why not running: {p['error']}")
            for note in p.get("notes") or []:
                lines.append(f"      note: {note}")
        lines.append('One plugin in detail: info(topic="plugins", name=<plugin>).')
        return "\n".join(lines)
    entry = next((p for p in listed if p["name"] == name), None)
    d = sdk.plugins.describe(name)
    lines = [f"plugin {d['name']}: {d.get('description', '')}"]
    if entry:
        lines.append(f"state: {entry['state']}, tree: {entry.get('tree', '')}, file: {entry.get('path', '')}")
        if entry.get("error"):
            lines.append(f"why not running: {entry['error']}")
    for key in ("requires", "provides", "pip"):
        if d.get(key):
            lines.append(f"{key}: {', '.join(d[key])}")
    if d.get("kinds"):
        lines.append("defines the kinds: " + ", ".join(d["kinds"]))
    for key, decl in ((d.get("settings") or {}).get("properties") or {}).items():
        lines.append(f"setting {key} ({decl.get('type')}, default {json.dumps(decl.get('default'), default=str)}): "
                     f"{decl.get('description', '')}")
    for note in d.get("notes") or []:
        lines.append(f"note: {note}")
    lines.append("methods:")
    for m in d.get("methods", []):
        kind = f"  [kind {m['kind']}]" if m.get("kind") else ""
        ret = f" -> {m['returns']}" if m.get("returns") else ""
        lines.append(f"  {m['name']}({signature(m.get('parameters', []))}){ret}{kind}")
        if first_line(m.get("doc", "")):
            lines.append(f"      {first_line(m['doc'])}")
    return "\n".join(lines)


def kinds(sdk, name: str) -> str:
    """Every kind with its definer, or one kind's definition and members."""
    defined = sdk.kinds.defined()
    members: dict[str, list[str]] = {}
    for p in sdk.plugins.list():
        for member, kind in (p.get("members") or {}).items():
            members.setdefault(kind, []).append(f"{member} ({p['name']}, {p['state']})")
    if not name:
        lines = [f"{len(defined)} kinds (name, definer, members - description):"]
        for k in defined:
            closed = ", closed" if k.get("closed") else ""
            lines.append(f"  {k['name']} (by {k['definer']}{closed}, {len(members.get(k['name'], []))} members)"
                         f" - {first_line(k.get('description', ''))}")
        lines.append('One kind in detail: info(topic="kinds", name=<kind>).')
        return "\n".join(lines)
    k = next((k for k in defined if k["name"] == name), None)
    if k is None:
        raise sdk.Failed(f"no kind '{name}'; the kinds are: " + ", ".join(k["name"] for k in defined), "not_found")
    lines = [f"kind {k['name']}, defined by {k['definer']}{' (closed: only the definer calls it)' if k.get('closed') else ''}",
             k.get("description", "")]
    if k.get("methods"):
        for method, params in k["methods"].items():
            need = "required" if method in (k.get("required") or []) else "optional"
            lines.append(f"  method {method}({', '.join(params)})  [{need}]")
    elif k.get("params") is not None:
        lines.append(f"  member parameters: {', '.join(k['params']) if k['params'] else 'any'}")
    if k.get("meta"):
        lines.append("  meta keywords (defaults): " + json.dumps(k["meta"], default=str))
    found = members.get(k["name"], [])
    lines.append(f"members ({len(found)}):" if found else "members: none yet")
    lines += [f"  {m}" for m in found]
    return "\n".join(lines)


def tools(sdk, name: str) -> str:
    """The tools (members of the kind 'tool'), or one tool in detail."""
    listed = sdk.kinds.list("tool")
    if not name:
        lines = [f"{len(listed)} tools:"]
        for m in listed:
            lines.append(f"  {m['name']}({signature(_typed(m))}) - {first_line(m.get('doc', ''))}")
        lines.append('One tool in detail: info(topic="tools", name=<tool>).')
        return "\n".join(lines)
    key = name.replace("__", ".")
    m = next((m for m in listed if m["name"] == key or m["name"].endswith("." + key)), None)
    if m is None:
        raise sdk.Failed(f"no tool '{name}'; the tools are: " + ", ".join(m["name"] for m in listed), "not_found")
    lines = [f"tool {m['name']} (plugin {m.get('plugin', '')}){'  [runs alone]' if (m.get('meta') or {}).get('exclusive') else ''}",
             _without_args((m.get("doc") or m.get("label") or "").strip()), "parameters:"]
    for p in _typed(m):
        need = "required" if p.get("required") else f"default {json.dumps(p.get('default'), default=str)}"
        lines.append(f"  {p['name']}: {p.get('type') or 'any'} ({need}) - {p.get('doc', '')}")
    return "\n".join(lines)


def permissions(sdk) -> str:
    """The approval mode and the person's standing answers, each in the method's own words."""
    mode = next((m for m in sdk.approvals.modes() if m["current"]), None)
    lines = [f"Approval mode: {mode['name']} - {first_line(mode['description'])}" if mode else "Approval mode: ask"]
    table = sdk.config.read("kernel.standing") or {}
    for kind, head in (("allow", "Always allowed"), ("deny", "Always denied")):
        found = [f"  {_said(sdk, key)}: {'all of it' if entry == '*' else entry}   [{key}]"
                 for key in sorted(table) if isinstance(table[key], dict) for entry in table[key].get(kind) or []]
        lines += [f"{head}:", *(found or ["  nothing"])]
    lines += ["What needs no approval is free everywhere. A scheduled run, or other unattended work, may also "
              "do what is always allowed above, and what the approval mode allows by itself (yolo, or auto's "
              "yes); the rest is refused, not asked. The person adds to these by answering \"Always allow\" to a question, and sees or takes "
              "them back on the Permissions page (/http/permissions)."]
    return "\n".join(lines)


def _said(sdk, key: str) -> str:
    """What a standing answer's key is about, for people: the method's label, else its name."""
    if key in STANDING_WORDS:
        return STANDING_WORDS[key]
    try:
        found = sdk.info.describe(key)
    except sdk.Failed:                                    # its plugin is not running now
        return key
    return next((m["label"] for m in found if m["name"] == key and m.get("label")), key)


def _without_args(doc: str) -> str:
    """A docstring without its Args: and Returns: sections (the parameters are listed apart)."""
    lines = doc.splitlines()
    cut = next((i for i, ln in enumerate(lines) if ln.strip() in ("Args:", "Returns:")), len(lines))
    return "\n".join(lines[:cut]).rstrip()


def _typed(member: dict) -> list[dict]:
    """A tool's params, each with its JSON schema type spelled out."""
    props = (member.get("schema") or {}).get("properties", {})
    out = []
    for p in member.get("params", []):
        t = props.get(p["name"], {}).get("type", "")
        out.append({**p, "annotation": "", "type": "|".join(t) if isinstance(t, list) else t})
    return out


def methods(sdk, name: str) -> str:
    """Every callable method with its one-line summary, or the full description of one."""
    if not name:
        listed = sdk.info.list()
        lines = [f"{len(listed)} methods you can call now (one in detail: info(topic=\"methods\", name=<method>); "
                 "a capability's all: name=\"fs\"):"]
        lines += [f"  {m['name']} - {m.get('summary', '')}" for m in listed]
        return "\n".join(lines)
    out = []
    for m in sdk.info.describe(name):
        ret = f" -> {m['returns']}" if m.get("returns") else ""
        out.append(f"{m['name']}({signature(m.get('parameters', []))}){ret}   [from {m.get('provider', '')}]")
        doc = (m.get("doc") or "").strip()
        if doc:
            out.append("    " + doc.replace("\n", "\n    "))
    return "\n".join(out) or f"nothing is called '{name}'"
