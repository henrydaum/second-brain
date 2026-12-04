"""Finding MCP servers to add: the official MCP registry (registry.modelcontextprotocol.io) and a few known
servers it lacks. Pure: plugin.py fetches, this turns what it got into what the page's form fills in.

An entry, as the page gets it: {id, title, publisher, description, site, name (a short name to give it),
address or command (as the form takes it: words, "quoted" when they hold a space), client, scopes, headers
(fixed ones the server wants), wants ([{name, description, secret, required}]: the environment its program
reads, or the token, name ""), note (what to fill in before adding it) and unsupported (why it cannot be
added; "" when it can)}.

The registry's search matches part of a server's name and lists in name order. A namespace there is checked
to belong to its publisher (com.notion is Notion's domain, io.github.brave is Brave's GitHub), so a result whose
publisher is what was searched for is the service's own server: it is listed first.
"""

import re
import urllib.parse

ADDRESS = "https://registry.modelcontextprotocol.io/v0.1/servers"
PAGE = 100                                       # results asked for at once

_GOOGLE = "https://www.googleapis.com/auth/"
# Good servers the registry lacks: Google Workspace's own, which sign in with a client of the person's own
# (uploaded on the MCP page as "google") and ask for the scopes given here, not every scope they could use.
KNOWN = [
    {"id": "google/gmail", "title": "Gmail", "name": "gmail", "address": "https://gmailmcp.googleapis.com/mcp/v1",
     "scopes": [_GOOGLE + "gmail.modify"],
     "description": "Search, read, draft, send and label your email. Google's own server."},
    {"id": "google/drive", "title": "Google Drive", "name": "drive", "address": "https://drivemcp.googleapis.com/mcp/v1",
     "scopes": [_GOOGLE + "drive"], "description": "Find, read and make files in your Drive. Google's own server."},
    {"id": "google/calendar", "title": "Google Calendar", "name": "calendar",
     "address": "https://calendarmcp.googleapis.com/mcp/v1", "scopes": [_GOOGLE + "calendar"],
     "description": "Read and change your calendars and events. Google's own server."},
    {"id": "google/docs", "title": "Google Docs", "name": "docs", "address": "https://docsmcp.googleapis.com/mcp/v1",
     "scopes": [_GOOGLE + "documents", _GOOGLE + "drive.readonly"],
     "description": "Read and write your documents. Google's own server."},
    {"id": "google/sheets", "title": "Google Sheets", "name": "sheets", "address": "https://sheetsmcp.googleapis.com/mcp/v1",
     "scopes": [_GOOGLE + "spreadsheets", _GOOGLE + "drive.readonly"],
     "description": "Read and write your spreadsheets. Google's own server."},
]

# How a package is run, by the registry it comes from: the words before its name, and how its name is written.
_RUNNERS = {"npm": (["npx", "-y"], "{id}@{version}"), "pypi": (["uvx"], "{id}=={version}"),
            "nuget": (["dnx"], "{id}@{version}"), "oci": (["docker", "run", "-i", "--rm"], "{id}")}


def known(query, has_google):
    """The known servers that match the query (all of them for none), as entries."""
    words = _words(query)
    out = []
    for k in KNOWN:
        text = f"{k['id']} {k['title']} {k['description']}".lower()
        if all(w in text for w in words):
            out.append(_entry(id=k["id"], title=k["title"], publisher="Google", description=k["description"],
                              name=k["name"], address=k["address"], client="google",
                              scopes=" ".join(k["scopes"]),
                              note="" if has_google else "It signs in with an OAuth client of yours from Google Cloud: "
                                                         "upload its credentials file under Sign-in clients first."))
    return out


def entry_of(server, has_google=False):
    """A registry server (the "server" of a result) as an entry for the form."""
    full = str(server.get("name") or "")
    space, _, short = full.partition("/")
    out = _entry(id=full, title=str(server.get("title") or short or full), publisher=_publisher(space),
                 description=str(server.get("description") or ""), name=_short(short, space),
                 site=str((server.get("repository") or {}).get("url") or server.get("websiteUrl") or ""))
    remotes = [r for r in server.get("remotes") or [] if isinstance(r, dict)]
    remote = next((r for r in remotes if r.get("type") == "streamable-http" and r.get("url")), None)
    packages = [p for p in server.get("packages") or [] if isinstance(p, dict)
                and (p.get("transport") or {}).get("type") == "stdio" and p.get("registryType") in _RUNNERS]
    if remote:
        _remote(out, remote, has_google)
    elif packages:
        _package(out, packages[0], str(server.get("version") or ""))
    elif remotes:
        out["unsupported"] = "it is reached only over SSE, the old transport, which Second Brain does not speak"
    elif any(isinstance(p, dict) and p.get("registryType") in _RUNNERS for p in server.get("packages") or []):
        out["unsupported"] = "its package runs as a web server of its own, which Second Brain does not start"
    elif server.get("packages"):
        kinds = sorted({str(p.get("registryType")) for p in server["packages"] if isinstance(p, dict)})
        out["unsupported"] = f"it comes only as {', '.join(kinds)}, which Second Brain cannot run"
    else:
        out["unsupported"] = "its listing gives no way to reach or run it"
    return out


def rank(query, entries):
    """The publisher's own servers first (its name is the query, then has it in it), then those named for the
    query, then the rest; what can be added before what cannot; then by name."""
    words = _words(query)

    def score(e):
        space, _, named = e["id"].lower().partition("/")
        owner = space[len("io.github."):] if space.startswith("io.github.") else space.partition(".")[2] or space
        parts = owner.split(".")
        if words and all(w in parts for w in words):
            mine = 0
        elif words and all(w in owner for w in words):
            mine = 1
        else:
            mine = 2 if all(w in named for w in words) else 3
        return mine, bool(e["unsupported"]), e["id"].lower()
    return sorted(entries, key=score)


def _remote(out, remote, has_google):
    out["address"] = str(remote["url"])
    for h in remote.get("headers") or []:
        if not isinstance(h, dict) or not h.get("name"):
            continue
        value, name = str(h.get("value") or ""), str(h["name"])
        if name.lower() == "authorization" and (h.get("isSecret") or "{" in value or not value):
            out["wants"].append({"name": "", "description": str(h.get("description") or ""), "secret": True,
                                 "required": bool(h.get("isRequired"))})
        elif value and "{" not in value:
            out["headers"][name] = value
        elif h.get("isRequired"):
            out["unsupported"] = f"it needs the header {name}, which Second Brain cannot fill in from a secret"
    if "{" in out["address"]:
        out["note"] = "Fill in the parts of the address in {braces}."
    host = urllib.parse.urlsplit(out["address"]).hostname or ""
    if host.endswith(".googleapis.com") and has_google:
        out["client"] = "google"


def _package(out, package, version):
    kind, ident = package["registryType"], str(package.get("identifier") or "")
    before, spelt = _RUNNERS[kind]
    version = str(package.get("version") or version)
    env = [v for v in package.get("environmentVariables") or [] if isinstance(v, dict) and v.get("name")]
    words = list(before)
    if kind == "oci":                              # a container sees only the variables passed into it
        for v in env:
            words += ["-e", str(v["name"])]
    words.append(spelt.format(id=ident, version=version) if version and version != "latest" else ident)
    blanks = []
    for a in package.get("packageArguments") or []:
        if not isinstance(a, dict):
            continue
        value = str(a.get("value") or a.get("default") or "")
        if not value:
            if not a.get("isRequired"):
                continue
            value = f"<{a.get('valueHint') or a.get('description') or a.get('name') or 'value'}>"
            blanks.append(value)
        words += ([str(a["name"])] if a.get("type") == "named" and a.get("name") else []) + [value]
    out["command"] = " ".join(f'"{w}"' if " " in w else w for w in words)
    out["wants"] = [{"name": str(v["name"]), "description": str(v.get("description") or ""),
                     "secret": bool(v.get("isSecret")), "required": bool(v.get("isRequired"))} for v in env]
    if blanks:
        out["note"] = f"Fill in {', '.join(blanks)} in the program's words."


def _entry(**given):
    out = {"id": "", "title": "", "publisher": "", "description": "", "site": "", "name": "", "address": "",
           "command": "", "client": "", "scopes": "", "headers": {}, "wants": [], "note": "", "unsupported": ""}
    out.update(given)
    return out


def _publisher(space):
    """Who published it, readably: io.github.brave is brave on GitHub, com.notion is notion.com."""
    if space.startswith("io.github."):
        return f"{space[len('io.github.'):]} on GitHub"
    return ".".join(reversed(space.split(".")))


def _short(short, space):
    """A short name for the server: its own words without 'mcp' and 'server', else its publisher's."""
    words = [w for w in re.split(r"[^A-Za-z0-9]+", short.lower()) if w and w not in ("mcp", "server")]
    if not words:                                # com.figma.mcp/mcp: figma
        labels = [w for w in space.lower().split(".")[1:] if w not in ("mcp", "server", "github")]
        words = labels[-1:] or ["server"]
    return re.sub(r"[^a-z0-9-]", "", "-".join(words))[:30].strip("-") or "server"


def _words(query):
    return [w for w in re.split(r"[^a-z0-9]+", str(query).lower()) if w]
