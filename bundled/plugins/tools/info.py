"""What the info tool answers: the SDK guide and the docs by section, the plugins, the kinds,
the tools, the callable methods, the web app's pages, the person's permissions, and a search over
all of it. Each function takes the sdk of the call and answers text. All of it is read from the
running system, so a plugin (one the agent wrote, too) is in it the moment it loads."""

import json
import posixpath
import re

from .text import contents, find_section, plain, section_text, sections

# Keyed in capitals: the topic the model passes is compared after .upper().
TOPICS = {
    "SDK": "the plugin SDK guide (docs/SDK.md) by section; name = a section number or title",
    "DOCS": "the design docs (docs/*.md, README.md); name = a file, section = one of its sections",
    "PLUGINS": "every plugin, its state and why it is not running; name = one plugin in detail",
    "KINDS": "the kinds of member (tool, llm_backend, ...); name = one kind and its members",
    "TOOLS": "the tools you can call and their parameters; name = one tool in detail",
    "METHODS": "every method callable now (SDK and plugins); name = one method, or a capability like \"fs\"",
    "PAGES": "the web app's pages: where each thing is, by its address (/models), and what it is for; "
             "name = one plugin's",
    "PERMISSIONS": "the approval mode, and what the person always allowed or always denied",
    "SEARCH": "search all of the above for words; name = the words (\"api key\", \"notifications on my phone\")",
}
SEARCH_SHOWN = 15                 # results one search answers
SEARCH_PER_KIND = 4               # of them of one kind: pages, settings, docs...
STOP_WORDS = {"a", "an", "the", "to", "of", "in", "on", "at", "for", "and", "or", "is", "it", "my", "me", "i", "do",
              "how", "what", "where", "can", "be", "with", "from", "this", "that", "into", "by", "set", "up", "why",
              "not", "didn", "doesn", "don", "isn", "won", "does", "did", "get", "want", "need", "there", "any",
              "help", "please", "you", "your", "like", "would", "could", "should", "some", "about"}
STANDING_WORDS = {"code": "run code that uses", "pip": "install Python packages"}   # keys that are not methods


def menu() -> str:
    """The list of topics, with how to ask for each."""
    lines = ["info topics - call info(topic=..., name=...):"]
    lines += [f"  {t.lower():<11} {what}" for t, what in TOPICS.items()]
    lines.append("Check here before saying something is not installed, not possible or unknown; when you do not "
                 "know where to look, search (topic=\"search\", name=<words>).")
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
        return (f"several sections of {title} match '{name}'; ask again with the title of one:\n"
                + "\n".join(f"  {s['title']}" for s in hits))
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
    try:
        d = sdk.plugins.describe(name)
    except sdk.Failed:
        if entry and entry.get("error"):                  # refused before its declarations were kept: say why
            return f"plugin {name}\nstate: {entry['state']}, tree: {entry.get('tree', '')}, file: {entry.get('path', '')}\n" \
                   f"why not running: {entry['error']}"
        raise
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
    for page in [pg for pg in page_list(sdk) if pg["plugin"] == d["name"]]:
        lines.append(f"page {page['path']} ({page['title']}): {page['description'] or '(no description)'}")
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


# --- pages -------------------------------------------------------------------------------------

def page_list(sdk) -> list[dict]:
    """The web app's pages, as the http plugin lists them, or [] while it is not running."""
    try:
        return sdk.http.pages()
    except sdk.Failed:
        return []


def pages(sdk, name: str) -> str:
    """Every page with its address and what it is for, or one plugin's."""
    listed = page_list(sdk)
    if not listed:
        return "No pages: the web app (the http plugin) is not running, so nothing has an address to open."
    if name:
        listed = [p for p in listed if p["plugin"] == name]
        if not listed:
            raise sdk.Failed(f"the plugin '{name}' has no pages", "not_found")
    lines = [f"{len(listed)} pages (address - title: what it is for). A link to an address in your answer, "
             "[Models](/models), opens that page for the person:"]
    for p in listed:
        notes = (["for developers, kept off Home"] if p.get("hidden") else []) + \
                ([f"its plugin is {p['state']}"] if not p.get("running") else [])
        lines.append(f"  {p['path']} - {p['title']}: {p.get('description') or '(no description)'}"
                     + (f"  [{'; '.join(notes)}]" if notes else ""))
    return "\n".join(lines)


# --- search ------------------------------------------------------------------------------------

def search(sdk, words: str, limit: int) -> str:
    """The entries of every topic that best match words: plugins, settings, methods (tools and commands among
    them), pages, skills and the docs' sections, each with where to read more."""
    wanted = _search_words(words)
    if not wanted:
        raise sdk.Failed("give some words to search for, in name: info(topic=\"search\", name=\"api key\")",
                         "invalid_argument")
    scored = []
    for kind, title, text, more in _entries(sdk):
        head, body = title.lower(), text.lower()
        hits = [w for w in wanted if w in head or w in body]
        if hits:
            # A word in the name counts most; one somewhere in a long doc section, least (it has every common word).
            score = sum(3 if w in head else 0.5 if kind == "doc" else 1 for w in hits) + (2 if kind == "page" else 0)
            scored.append((score, len(hits), kind, title, text, more, hits))
    if not scored:
        return (f"Nothing matched {words!r}. Try other words, for what it does rather than what it might be "
                "called, or browse a topic: " + ", ".join(t.lower() for t in TOPICS if t != "SEARCH") + ".")
    scored.sort(key=lambda e: (-e[0], -e[1]))
    shown, of_kind = [], {}
    for entry in scored:                    # a few of each kind, so twelve keys named alike leave room for the page
        if of_kind.get(entry[2], 0) < SEARCH_PER_KIND and len(shown) < SEARCH_SHOWN:
            of_kind[entry[2]] = of_kind.get(entry[2], 0) + 1
            shown.append(entry)
    lines = [f"Search for {words!r}: the {len(shown)} best of {len(scored)} matches, best first, at most "
             f"{SEARCH_PER_KIND} of a kind (more words narrow it):"]
    for _, _, kind, title, text, more, hits in shown:
        lines.append(f"  [{kind}] {title} - {_snippet(text, hits)}")
        lines.append(f"      more: {more}")
    return cap_text("\n".join(lines), limit)


def _search_words(words: str) -> list[str]:
    """The words worth looking for, lowercased, a plural's s cut ("notifications" finds "notification")."""
    out = []
    for w in re.findall(r"[a-z0-9_]+", (words or "").lower()):
        if len(w) > 1 and w not in STOP_WORDS:
            w = w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w
            if w not in out:
                out.append(w)
    return out


def _entries(sdk):
    """(kind, title, text, where to read more) for everything there is to find."""
    listed = page_list(sdk)
    settings_page = next((p["path"] for p in listed if p["plugin"] == "http" and p["page"] == "settings"), "")
    for p in listed:
        yield ("page", f"{p['path']} {p['title']}", p.get("description") or "",
               f"open it for the person with a link: [{p['title']}]({p['path']})")
    for p in sdk.plugins.list():
        name, here = p["name"], f'info(topic="plugins", name="{p["name"]}")'
        yield "plugin", name, p.get("description") or "", here
        try:
            d = sdk.plugins.describe(name)
        except sdk.Failed:                                  # gone since it was listed
            continue
        for key, decl in ((d.get("settings") or {}).get("properties") or {}).items():
            where = f"{here}; the person changes it on {settings_page}" if settings_page else here
            yield "setting", f"{name}.{key}", decl.get("description") or "", where
        for m in d.get("methods", []):
            kind = m.get("kind") or "method"
            if kind == "page":                              # a page's own call: not for the agent or the person
                continue
            title = f"/{m['name'].rpartition('.')[2]}" if kind == "command" else m["name"]
            yield kind, title, " ".join(filter(None, [m.get("label") or "", first_line(m.get("doc", ""))])), here
    try:
        skills = sdk.skills.listed()
    except sdk.Failed:
        skills = []
    for sk in skills:
        yield "skill", sk["name"], sk.get("description") or "", f'use_skill(name="{sk["name"]}")'
    for path in doc_files(sdk):
        base, text = posixpath.basename(path), sdk.fs.read(path)
        lines = text.splitlines()
        for sec in sections(text):
            yield ("doc", f"{base} section {sec['number']}: {sec['title']}",
                   "\n".join(lines[sec["line"] + 1:sec["own_end"]]),
                   f'info(topic="docs", name="{base}", section="{sec["title"]}")')


def _snippet(text: str, hits: list[str], most: int = 160) -> str:
    """The line of text where a hit first shows, on one line and cut at most; text's start if none does."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    line = next((ln for ln in lines if any(w in ln.lower() for w in hits)), lines[0] if lines else "")
    line = " ".join(line.split())
    return line if len(line) <= most else line[:most - 3] + "..."


def cap_text(text: str, limit: int) -> str:
    """text, cut at a line once limit characters are reached."""
    if len(text) <= limit:
        return text
    return text[:text.rfind("\n", 0, limit)] + "\n[cut: ask with more words]"
