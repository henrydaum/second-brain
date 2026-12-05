"""MCP, client side: the tools of MCP servers, offered to the agent through two tools of its own.

No kernel code is involved. The plugin speaks MCP's two transports by hand (transport.py), JSON-RPC 2.0
either way: initialize, tools/list, tools/call.
  - Streamable HTTP, over sdk.net.http: the Mcp-Session-Id header round trip; a reply may be one
    JSON body or an event stream, whose notifications are passed over for the first response
    carrying the request's id.
  - stdio, a program this plugin starts (sdk.proc.start with stdio=True): one JSON message per line
    each way. A thread of the plugin's own (_pump) reads what the server says and hands each
    response to the call waiting for it; a call waits as long as an HTTP one would, and a /stop
    lets go of it (the server is told, notifications/cancelled). The server's own requests are
    answered (ping) or declined; its errors go to its log (sdk.proc.status). The tool list starts
    a server in the background, so no step waits for one (npx may be downloading it): its tools
    are listed from the step after it answers. Starting it asks the person, as any command does;
    a no stands until the person tries it again (the MCP page, or /mcp refresh). A server that exits is started again at the next call; one the
    plugin starts ends when it stops.
A JSON-RPC error becomes sdk.Failed with a plain message.

Settings:
  servers        name -> {"url": "http://host/mcp", "headers": {"X-Extra": "..."}} for HTTP, or
                 {"command": ["npx", "-y", "@modelcontextprotocol/server-filesystem", "C:/notes"],
                 "cwd": "..."} for stdio. The name is yours ("github", "docs") and is what the tool
                 names and the approvals use. Starting a server is a command: the person is asked,
                 and may always allow it.
  secret_tokens  name -> bearer token, one per HTTP server that needs one; a secret, so it is set with
                 /config mcp.secret_tokens and never shown. The plugin puts it in the Authorization
                 header.
  secret_env     name -> {"VARIABLE": "value"}, for a stdio server that reads an API key from its
                 environment (GITHUB_TOKEN, BRAVE_API_KEY). A start that sets variables asks the
                 person unless they always allowed that command; the question names the variables.
  secret_oauth   name -> an OAuth client the person made with a provider, its credentials file as it is
                 (Google's {"installed": {...}}). A server signs in with the one its spec's "client"
                 names, or the one named like the server; its "scopes" say what to ask for.
  secret_signins kept by the plugin: each signed-in server's tokens and the client they came from.

Signing in (oauth.py has the steps): an HTTP server that answers 401 needs the person to sign in, and
offers no tools until they do; the first time, a notice links to the server on the MCP page. Its Sign
in button finds where (the server's protected-resource document, then its
authorization server's), takes the uploaded client or registers one on the spot, and opens a link with
PKCE. The browser comes back to /mcp/signed-in?code=...&state=... (this plugin's page), which finishes
it; on another device, where localhost is not Second Brain, the person pastes that address on the MCP
page instead. The tokens are kept as secrets; an access token is renewed a
minute before it runs out, or when the server refuses it.

Tools: the model is offered two, however many servers there are: mcp_search and mcp_call. A server's
own tools are many and their schemas long (Google's Gmail, Drive and Calendar came to about 33,000
tokens), and a tool list is sent on every step, so they are not offered one by one. The prompt member
index puts every reachable server's tools, as <server>/<tool>, in the context note, so the model knows
what there is, and a server coming or going only adds a note (the tool list, which comes first in
every request, stays the same, and the provider's prompt cache with it); a search returns the best few, each with its description and input schema, into the conversation,
where the agent's folding treats them as any other result. mcp_call calls one by that name; its
arguments are checked against the schema first (a missing required one, or one it does not have), and
a mistake is answered with the schema. A call's result content is flattened to text (text blocks as they are, other blocks as a one-line note); an image or audio block
is also saved to a temporary file and attached, so the model is shown it. Calling a tool asks the
person once per server and tool; "Always allow" stands for that server/tool pair. A server that is
not configured, down, or answers an error is a readable failure, never a silent success.

Views (MCP Apps, the extension io.modelcontextprotocol/ui): a tool may name a view, an HTML page of its server's
(_meta.ui.resourceUri, a ui:// address), drawn for each call to it. initialize says this client draws them. When
the agent calls such a tool inside a turn, the call is kept (views.json and views/<id>.json in the storage folder,
the newest VIEWS_KEPT): its tool, arguments and result, under the turn, and the model is told the person sees the
view. The chat lists a turn's views (views) and draws them under its answer with the kit's /kit/v1/app.js, which
reads one through app (the HTML is fetched again each time, with resources/read) and passes on what the view asks:
app_call, a tool of its own server that is offered to views (_meta.ui.visibility has "app"; a tool also offered to
the model asks the person, as the agent's calls do, under its own "always"), and app_read, a resource of its own
server. A tool offered only to views ("app" without "model") is never shown to the model. /mcp/app?view=<id> is a
view on a page of its own (pages/app), as a popup.

Connections are opened at first use and kept (session id, protocol version, the tool list); a
changed setting, a lost session or /mcp refresh opens a new one. A server that could not be reached
is left alone for a minute before the tool list tries it again; a call to its tool tries at once.

Untrusted: everything a server sends is outside text. Its tool names, descriptions and schemas
reach the model unchecked (descriptions are cut at a fixed length), and so do its results. The
question before each new server/tool pair is the control; nothing a server says changes it.

The page, /mcp (pages/index): the servers, each one's state and tools; finding one to add (find: a few
known servers the registry lacks, Google Workspace's, then the official MCP registry's, the publisher's
own first; registry.py turns a listing into what the form fills in, with the secrets it needs); adding,
changing and removing one, with its token or environment (asked for in the shell's own question);
signing in and out; and uploading OAuth clients (a provider's credentials file). Its members are kind
"page"; servers reads without reaching any server, and connect reaches one. pages/signed-in is where a
sign-in comes back to; it is hidden from Home (its index.html says noindex), since no one opens it by hand.

Command: /mcp lists the servers, whether each is reachable and its tools; /mcp refresh reconnects.
"""

import base64
import json
import re
import secrets
import time
import urllib.parse
from threading import Lock

from kernel import Plugin, capability, policy

from . import oauth, registry
from .transport import QUICK, Transport, _command

PROTOCOL = "2025-06-18"                        # the revision offered; the server's answer is used after that
RETRY_AFTER = 60                               # seconds a server that was down is left alone by the tool list
SIGN_IN_LIFE = 900                             # seconds a sign-in link is good for
DESCRIPTION_CAP = 1000                        # characters of a server's tool description the model sees
SEARCH_LIMIT = 5                               # tools one search shows, best first
RESULT_CAP = 200_000                           # characters of a result passed on before it is cut
UI = "io.modelcontextprotocol/ui"              # the MCP Apps extension: views that come with tools
APP_TYPE = "text/html;profile=mcp-app"         # a view's MIME type
VIEWS_KEPT = 200                               # tool calls with a view kept, so the chat can draw them again
SHOWN = {"image/png": ".png", "image/jpeg": ".jpg", "image/gif": ".gif", "image/webp": ".webp",
         "audio/wav": ".wav", "audio/x-wav": ".wav", "audio/mpeg": ".mp3"}   # blocks saved and attached for the model


class Mcp(Transport, Plugin):
    name = "mcp"
    description = "Calls tools on MCP servers, over HTTP or a program it starts, and offers them to the agent."
    storage = True                                 # told.json: the servers the person was told need signing in;
                                                   # views.json and views/: the calls that have a view
    settings = {
        "servers": {"type": "object", "default": {},
                    "description": "MCP servers by name: {\"docs\": {\"url\": \"http://127.0.0.1:8931/mcp\", "
                                   "\"headers\": {}}} over HTTP, or {\"files\": {\"command\": [\"npx\", \"-y\", "
                                   "\"@modelcontextprotocol/server-filesystem\", \"C:/notes\"]}} started here. "
                                   "The name is what tools and approvals are called by. The MCP page (/mcp) sets them up."},
        "secret_tokens": {"type": "object", "writeOnly": True, "default": {},
                          "description": "Bearer tokens by server name, for the HTTP servers that need one."},
        "secret_env": {"type": "object", "writeOnly": True, "default": {},
                       "description": "Environment variables by server name, for the started servers that read "
                                      "an API key from theirs: {\"github\": {\"GITHUB_TOKEN\": \"...\"}}."},
        "secret_oauth": {"type": "object", "writeOnly": True, "default": {},
                         "description": "OAuth clients you made with a provider, by a name of yours: the provider's "
                                        "credentials file as it is, e.g. {\"google\": {\"installed\": {...}}}. A "
                                        "server signs in with the one its \"client\" names, or the one named like it."},
        "secret_signins": {"type": "object", "writeOnly": True, "default": {},
                           "description": "Kept by the plugin: what signing in to each server gave (its tokens). "
                                          "Signing out, on the MCP page, forgets one."},
    }

    def on_load(self, sdk):
        self._lock = Lock()
        self._live = {}                        # server -> {"spec", "session", "version", "tools", "pid"}
        self._down = {}                        # server -> (when, why) for a server that could not be reached
        self._waiting = {}                     # request id -> {"done", "reply", "pid"}: calls waiting on a stdio server
        self._gates = {}                       # server -> Lock: one caller at a time connects to it
        self._starting = set()                 # stdio servers being started in the background
        self._next_id = 0
        self._challenges = {}                  # server -> the WWW-Authenticate of its last 401
        self._pending = {}                     # state -> a sign-in begun: {server, at, verifier, redirect, ...}
        self._needs = set()                    # servers that want the person to sign in
        self._told = self._read_told(sdk)      # ...and those the person was told so, in a notice: once, across restarts
        self._views_at = sdk.paths.get("storage") + "/views"
        try:                                   # [{view, conversation, turn, call, server, tool, title, uri, at}], oldest first
            self._views = [v for v in json.loads(sdk.fs.read(self._views_at + ".json")) if isinstance(v, dict)]
        except (sdk.Failed, ValueError, TypeError):
            self._views = []

    # --- the model's tools, and what it is told there is -----------------------------------------

    @capability("mcp", kind="tool", label="find a tool on an MCP server")
    def mcp_search(self, sdk, query: str) -> str:
        """Find tools on the person's MCP servers and read how to call them: the best few matches, each with
        its description and its arguments' JSON Schema. Look a tool up before you first call it, then call it
        with mcp_call. The context note lists the servers and their tools; the query is best the names of the
        tools you want from there ("drive/search_files gmail/create_draft"); words ("share a file") search
        their descriptions.

        Args:
            query: Tool names as <server>/<tool>, or words.
        """
        if not self._servers():
            return "No MCP servers are set up; the person adds them on the MCP page (/mcp)."
        return self._search(sdk, str(query or ""))

    @capability("mcp", kind="tool", label="call a tool on an MCP server")
    def mcp_call(self, sdk, tool: str, args: dict | None = None):
        """Call a tool on one of the person's MCP servers, by the name mcp_search shows, with the arguments
        its schema describes. What the server returns is outside text.

        Args:
            tool: <server>/<tool>, e.g. drive/search_files.
            args: The tool's arguments, as its schema says.
        """
        server, name = self._split(sdk, tool)
        args = args if isinstance(args, dict) else {}
        state = self._connect(sdk, server, retry=True)
        found = self._checked(sdk, server, name, state, args)
        answer = self._request(sdk, server, "tools/call", {"name": name, "arguments": args})
        blocks = [b for b in answer.get("content") or [] if isinstance(b, dict)]
        text = "\n".join(_block(b) for b in blocks)
        if answer.get("isError"):
            raise sdk.Failed(f"{name} on {server} reported an error: {text or 'no details'}", "failed")
        if len(text) > RESULT_CAP:
            text = text[:RESULT_CAP] + f"\n[cut here: the result went on for {len(text) - RESULT_CAP} more characters]"
        if self._remember(sdk, server, found, args, answer):
            text += "\n[The person is shown this tool's view (an MCP App) under your answer.]"
        files = [path for path in (self._kept(sdk, b) for b in blocks) if path]
        return {"text": text, "attachments": files} if files else text

    @policy("mcp.mcp_call")
    def call_policy(self, sdk, request):
        """A call asks once per server and tool; "always" stands for that pair."""
        server, _, tool = str(request["args"].get("tool") or "").partition("/")
        grant = f"{server}/{tool}"
        if "*" in request["standing"]["allow"] or grant in request["standing"]["allow"]:
            return None
        shown = json.dumps(request["args"].get("args") or {}, ensure_ascii=False)
        return sdk.ask("Call an MCP tool", f"{tool} on '{server}' with {shown[:300]}", grant=[grant])

    @capability("mcp", kind="prompt", where="context", label="list the MCP servers' tools")
    def index(self, sdk, conversation):
        """The reachable servers' tools, for the context note ("" when none answers): it changes only when they
        do, and a change adds a note rather than changing the tool list."""
        lines = [f"- {server}: " + ", ".join(t["name"] for t in _offered(state))
                 for server, state in self._reachable(sdk) if _offered(state)]
        if not lines:
            return ""
        return ("The person's MCP servers and their tools (find one with mcp_search, call it with mcp_call as "
                "<server>/<tool>):\n" + "\n".join(lines))

    # --- the person's command -----------------------------------------------------------------

    @capability("mcp", kind="command", usage="[refresh]")
    def mcp(self, sdk, args):
        """The MCP servers, whether each can be reached, and their tools; 'refresh' reconnects them all. The MCP
        page (/mcp) sets them up and signs in to them."""
        if args.strip() == "refresh":
            self.refresh(sdk)
        servers = self._servers()
        if not servers:
            return "No MCP servers. Add one on the MCP page (/mcp), or with /config mcp.servers, e.g. " \
                   '{"docs": {"url": "http://127.0.0.1:8931/mcp"}} or ' \
                   '{"files": {"command": ["npx", "-y", "@modelcontextprotocol/server-filesystem", "C:/notes"]}}; ' \
                   "a token goes in /config mcp.secret_tokens, an API key a started server reads in /config mcp.secret_env."
        lines = []
        for server in sorted(servers):
            try:
                state = self._connect(sdk, server, retry=True)
            except sdk.Failed as exc:
                lines.append(f"{server}: needs you to sign in, on the MCP page (/mcp)" if exc.code == "sign_in"
                             else f"{server}: down ({exc})")
                continue
            signed = ", signed in" if server in self._signins() else ""
            lines.append(f"{server}: reachable{signed}, {len(_offered(state))} tools (protocol {state['version']})")
            for t in _offered(state):
                first = str(t.get("description") or "").strip().splitlines()
                lines.append(f"  {server}/{t['name']}" + (f" - {first[0]}" if first else ""))
        return "\n".join(lines)

    # --- views (MCP Apps) ---------------------------------------------------------------------

    @capability("mcp", kind="page")
    def views(self, sdk, turns: list) -> list:
        """The views of these turns' tool calls, in the order they were called: [{view, turn, server, tool,
        title}]. turns are TurnBegan ids, as the file tracker takes them."""
        wanted = {str(t) for t in turns or []}
        with self._lock:
            return [{k: v[k] for k in ("view", "turn", "server", "tool", "title")}
                    for v in self._views if v["turn"] in wanted]

    @capability("mcp", kind="page")
    def app(self, sdk, view: str) -> dict:
        """One view, to draw: {view, title, server, html, csp, prefers_border, tool, arguments, result}. The HTML
        is read from its server now (resources/read); tool is the tool's definition, result what the call
        returned (content, structuredContent). Raises not_found for a view no longer kept."""
        entry, kept = self._view(sdk, view)
        got = self._request(sdk, entry["server"], "resources/read", {"uri": entry["uri"]})
        contents = [c for c in got.get("contents") or [] if isinstance(c, dict)]
        page = next((c for c in contents if c.get("uri") == entry["uri"]), contents[0] if contents else {})
        html = page.get("text")
        if html is None and page.get("blob"):
            html = base64.b64decode(str(page["blob"])).decode("utf-8", "replace")
        if not html:
            raise sdk.Failed(f"{entry['server']} sent no page for {entry['uri']}", "failed")
        meta = page.get("_meta") if isinstance(page.get("_meta"), dict) else {}
        ui = meta.get("ui") if isinstance(meta.get("ui"), dict) else {}
        return {"view": entry["view"], "title": entry["title"], "server": entry["server"], "html": str(html),
                "csp": ui.get("csp") if isinstance(ui.get("csp"), dict) else {},
                "prefers_border": ui.get("prefersBorder"), **kept}

    @capability("mcp", kind="page", label="call an MCP tool from a view")
    def app_call(self, sdk, view: str, name: str, arguments: dict | None = None) -> dict:
        """A view calls a tool of its own server (one offered to views): the result as the server gave it."""
        entry, _ = self._view(sdk, view, whole=False)
        tool = self._for_views(sdk, entry["server"], name)
        if tool is None:
            raise sdk.Failed(f"{entry['server']} offers its views no tool {name!r}", "not_found")
        return self._request(sdk, entry["server"], "tools/call",
                             {"name": name, "arguments": arguments if isinstance(arguments, dict) else {}})

    @policy("mcp.app_call")
    def app_call_policy(self, sdk, request):
        """A tool only views may call is free (it is there for them); one the model is offered too asks, once per
        server and tool, as the agent's calls do, with an "always" of its own."""
        with self._lock:
            entry = next((v for v in self._views if v["view"] == str(request["args"].get("view") or "")), None)
            state = self._live.get(entry["server"]) if entry else None
        name = str(request["args"].get("name") or "")
        tool = next((t for t in state["tools"] if t["name"] == name), None) if state else None
        if tool is None or "model" not in _ui(tool)[1]:      # unknown, the call fails; view-only, free
            return None
        grant = f"{entry['server']}/{name}"
        if "*" in request["standing"]["allow"] or grant in request["standing"]["allow"]:
            return None
        shown = json.dumps(request["args"].get("arguments") or {}, ensure_ascii=False)
        return sdk.ask("A view calls an MCP tool", f"{name} on '{entry['server']}' with {shown[:300]}", grant=[grant])

    @capability("mcp", kind="page")
    def app_read(self, sdk, view: str, uri: str) -> dict:
        """A view reads a resource of its own server (resources/read): the result as the server gave it."""
        entry, _ = self._view(sdk, view, whole=False)
        return self._request(sdk, entry["server"], "resources/read", {"uri": str(uri)})

    def _remember(self, sdk, server, tool, args, answer):
        """Keep a call to a tool with a view, made inside a turn, for the chat to draw under the turn's answer.
        Whether it was kept."""
        uri, _ = _ui(tool)
        tags = sdk.context
        if not uri or not tags.get("conversation") or not tags.get("turn"):
            return False
        view = secrets.token_hex(5)
        title = tool.get("title") or (tool.get("annotations") or {}).get("title") or tool["name"]
        entry = {"view": view, "conversation": str(tags["conversation"]), "turn": str(tags["turn"]),
                 "call": str(tags.get("call") or ""), "server": server, "tool": tool["name"],
                 "title": str(title)[:120], "uri": uri, "at": time.time()}
        result = {k: answer[k] for k in ("content", "structuredContent", "_meta", "isError") if k in answer}
        sdk.fs.write(f"{self._views_at}/{view}.json", json.dumps({"tool": tool, "arguments": args, "result": result}))
        with self._lock:
            self._views.append(entry)
            dropped, self._views = self._views[:-VIEWS_KEPT], self._views[-VIEWS_KEPT:]
            sdk.fs.write(self._views_at + ".json", json.dumps(self._views))
        for old in dropped:
            try:
                sdk.fs.delete(f"{self._views_at}/{old['view']}.json")
            except sdk.Failed:
                pass                                   # gone already
        return True

    def _view(self, sdk, view, whole=True):
        """A kept view: (its entry, and with whole its {tool, arguments, result}); not_found when it is gone."""
        with self._lock:
            entry = next((v for v in self._views if v["view"] == str(view)), None)
        gone = sdk.Failed("that view is no longer kept: ask the agent to call its tool again", "not_found")
        if entry is None:
            raise gone
        if not whole:
            return entry, None
        try:
            kept = json.loads(sdk.fs.read(f"{self._views_at}/{entry['view']}.json"))
        except (sdk.Failed, ValueError):
            raise gone from None
        return entry, {k: kept.get(k) for k in ("tool", "arguments", "result")}

    def _for_views(self, sdk, server, name):
        """The tool of this name a server offers its views, or None."""
        tool = next((t for t in self._connect(sdk, server, retry=True)["tools"] if t["name"] == name), None)
        return tool if tool is not None and "app" in _ui(tool)[1] else None

    # --- signing in (oauth.py has the steps) ----------------------------------------------------

    @capability("mcp", kind="page", label="finish signing in to an MCP server")
    def signed_in(self, sdk, address: str) -> str:
        """Finish a sign-in from the address it came back to (?code=...&state=...): the code is traded for
        tokens, kept as a secret, and the server is connected to again. Its answer is for the person."""
        got = oauth.answer_of(address)
        with self._lock:
            for state, begun in list(self._pending.items()):          # a link is good for SIGN_IN_LIFE
                if time.time() - begun["at"] > SIGN_IN_LIFE:
                    del self._pending[state]
            begun = self._pending.pop(got.get("state") or "", None)
        if got.get("error"):
            raise sdk.Failed(f"the sign-in was refused: {got.get('error_description') or got['error']}", "refused")
        if begun is None or not got.get("code"):
            raise sdk.Failed("that is not the address of a sign-in begun here in the last 15 minutes; "
                             "sign in again on the MCP page", "not_found")
        server = begun["server"]
        held = self._token(sdk, server, begun, {"grant_type": "authorization_code", "code": got["code"],
                                                "redirect_uri": begun["redirect"], "code_verifier": begun["verifier"]})
        self._keep_signin(sdk, server, held)
        return f"Signed in to {server}. Its tools are offered from the agent's next step."

    def _begin(self, sdk, server):
        """Start signing in to a server: find where, get a client, and give the link to open."""
        spec = self._servers().get(server)
        if spec is None or not spec.get("url"):
            raise sdk.Failed(f"no MCP server named {server!r} is reached over HTTP (mcp.servers names them)", "not_found")
        found = self._discover(sdk, server, spec["url"])
        clients = self.settings.get("secret_oauth") or {}
        mine = oauth.client_of(clients.get(spec.get("client") or server)) if isinstance(clients, dict) else None
        if mine:                                    # the person's own client: its own endpoints, if it names them
            auth, token = mine["auth_uri"] or found.get("auth"), mine["token_uri"] or found.get("token")
            client = {"client_id": mine["client_id"], "client_secret": mine["client_secret"]}
        elif found.get("register"):
            auth, token = found["auth"], found["token"]
            client = self._register(sdk, found["register"])
        else:
            raise sdk.Failed(f"{server} does not say how to sign in, or lets no app register itself: upload the "
                             "OAuth client you made with its provider (mcp.secret_oauth), and name it in the "
                             "server's \"client\"", "unavailable")
        if not auth or not token:
            raise sdk.Failed(f"{server}: no sign-in address was found, and the uploaded client names none", "unavailable")
        scopes = oauth.scopes_of(spec.get("scopes")) or found.get("scopes") or []
        resource = "" if urllib.parse.urlsplit(auth).hostname == oauth.GOOGLE else found.get("resource") or ""
        verifier, code_challenge = oauth.pkce()
        state = secrets.token_urlsafe(24)
        port = sdk.config.read("http.port") or 8765
        redirect = f"http://localhost:{port}/mcp/signed-in"
        with self._lock:
            self._pending[state] = {"server": server, "at": time.time(), "verifier": verifier, "redirect": redirect,
                                    "token_uri": token, "resource": resource, **client}
        return oauth.sign_in_url(auth, client["client_id"], redirect, state, code_challenge, scopes, resource)

    def _discover(self, sdk, server, url):
        """Where the server's sign-in is, as it says: {auth, token, register, scopes, resource}; {} when it says
        nothing (an uploaded client names its own)."""
        header = self._challenges.get(server, "")
        named = oauth.challenge(header, "resource_metadata")
        meta = None
        for place in ([named] if named else []) + oauth.well_known(url, "oauth-protected-resource"):
            meta = self._get_json(sdk, place)
            if meta and isinstance(meta.get("authorization_servers"), list) and meta["authorization_servers"]:
                break
            meta = None
        issuer = str(meta["authorization_servers"][0]) if meta else urllib.parse.urljoin(url, "/")
        found = None
        for place in oauth.well_known(issuer, "oauth-authorization-server") + oauth.well_known(issuer, "openid-configuration"):
            found = self._get_json(sdk, place)
            if found and found.get("authorization_endpoint") and found.get("token_endpoint"):
                break
            found = None
        if not found:
            return {}
        scopes = oauth.scopes_of(oauth.challenge(header, "scope")) or oauth.scopes_of((meta or {}).get("scopes_supported"))
        return {"auth": found["authorization_endpoint"], "token": found["token_endpoint"],
                "register": found.get("registration_endpoint") or "", "scopes": scopes,
                "resource": str((meta or {}).get("resource") or url) if meta else ""}

    def _get_json(self, sdk, url):
        """A JSON document, or None when it is not there (a probe of a well-known address)."""
        try:
            answer = sdk.net.http(url, headers={"Accept": "application/json"}, parse="json", timeout=QUICK)
        except sdk.Failed as exc:
            if isinstance(exc, sdk.Denied):
                raise
            return None
        return answer["body"] if answer.get("status") == 200 and isinstance(answer.get("body"), dict) else None

    def _register(self, sdk, endpoint):
        """Register Second Brain as a client of the server's sign-in (RFC 7591): {client_id, client_secret}."""
        port = sdk.config.read("http.port") or 8765
        answer = sdk.net.http(endpoint, method="POST", parse="json", timeout=QUICK, json={
            "client_name": "Second Brain", "redirect_uris": [f"http://localhost:{port}/mcp/signed-in"],
            "grant_types": ["authorization_code", "refresh_token"], "response_types": ["code"],
            "token_endpoint_auth_method": "none"})
        body = answer.get("body") if isinstance(answer.get("body"), dict) else {}
        if answer.get("status") not in (200, 201) or not body.get("client_id"):
            raise sdk.Failed(f"registering with the sign-in failed (HTTP {answer.get('status')}): "
                             f"{body.get('error_description') or body.get('error') or 'no client id'}", "unavailable")
        return {"client_id": str(body["client_id"]), "client_secret": str(body.get("client_secret") or "")}

    def _token(self, sdk, server, held, fields):
        """Trade a code or a refresh token for tokens at the token endpoint: what is kept for the server."""
        answer = sdk.net.http(held["token_uri"], method="POST", parse="json", timeout=QUICK,
                              headers={"Content-Type": "application/x-www-form-urlencoded", "Accept": "application/json"},
                              body=oauth.form({**fields, "client_id": held["client_id"],
                                               "client_secret": held.get("client_secret"),
                                               "resource": held.get("resource")}))
        body = answer.get("body") if isinstance(answer.get("body"), dict) else {}
        if answer.get("status") != 200 or not body.get("access_token"):
            why = body.get("error_description") or body.get("error") or f"HTTP {answer.get('status')}"
            raise sdk.Failed(f"{server}: the sign-in gave no token ({why})", "sign_in")
        expires = body.get("expires_in")
        return {"access_token": str(body["access_token"]),
                "refresh_token": str(body.get("refresh_token") or held.get("refresh_token") or ""),
                "expires_at": time.time() + float(expires) if isinstance(expires, (int, float)) else 0,
                "token_uri": held["token_uri"], "client_id": held["client_id"],
                "client_secret": held.get("client_secret") or "", "resource": held.get("resource") or ""}

    def _bearer(self, sdk, server, renew=False):
        """The access token a signed-in server is sent: renewed first when it runs out within a minute, or when
        renew says the server refused it. "" when not signed in, or when it ran out and cannot be renewed."""
        held = self._signins().get(server)
        if not isinstance(held, dict) or not held.get("access_token"):
            return ""
        if not renew and not (held.get("expires_at") and held["expires_at"] - 60 < time.time()):
            return held["access_token"]
        if not held.get("refresh_token"):
            return ""
        try:
            held = self._token(sdk, server, held, {"grant_type": "refresh_token", "refresh_token": held["refresh_token"]})
        except sdk.Failed as exc:
            sdk.log.warning(f"mcp: {exc}")
            return ""
        self._keep_signin(sdk, server, held, reconnect=False)
        return held["access_token"]

    def _signins(self):
        signins = self.settings.get("secret_signins")
        return signins if isinstance(signins, dict) else {}

    def _keep_signin(self, sdk, server, held, reconnect=True):
        """Keep (or, held None, forget) a server's sign-in; reconnect: connect to it afresh at next use."""
        with self._lock:
            signins = dict(self._signins())
            if held:
                signins[server] = held
            else:
                signins.pop(server, None)
            sdk.config.write("secret_signins", signins)
            if reconnect:
                self._live.pop(server, None)
                self._down.pop(server, None)
                self._needs.discard(server)
                told = self._told | {server} if not held else self._told - {server}   # signed out on purpose: no notice
        if reconnect:
            self._keep_told(sdk, told)

    def _read_told(self, sdk):
        try:
            found = json.loads(sdk.fs.read(f"{sdk.paths.get('storage')}/told.json"))
        except (sdk.Failed, ValueError):
            return set()
        return {str(n) for n in found} if isinstance(found, list) else set()

    def _keep_told(self, sdk, told):
        """Remember which servers the person was told need signing in (a signed-in or changed one is forgotten)."""
        with self._lock:
            if told == self._told:
                return
            self._told = set(told)
        sdk.fs.write(f"{sdk.paths.get('storage')}/told.json", json.dumps(sorted(told)))

    # --- the page (pages/index: /mcp) ----------------------------------------------------------

    @capability("mcp", kind="page", label="list the MCP servers")
    def servers(self, sdk) -> list:
        """Every server, as set up and as last found, without reaching any (connect does):
        [{name, address, command, client, scopes, signed_in, token, env, state, why, tools}]. state is ready
        (tools: [{name, description}]), sign_in, down (why), starting, or unknown (not tried since the start)."""
        tokens, env = self.settings.get("secret_tokens") or {}, self.settings.get("secret_env") or {}
        return [{"name": name, "address": str(spec.get("url") or ""), "command": " ".join(_command(spec) or []),
                 "client": str(spec.get("client") or ""), "scopes": " ".join(oauth.scopes_of(spec.get("scopes"))),
                 "signed_in": name in self._signins(), "token": bool(tokens.get(name)),
                 "wants": [w for w in spec.get("wants") or [] if isinstance(w, dict)],
                 "env": sorted((env.get(name) or {}) if isinstance(env.get(name), dict) else {}),
                 **self._status(name, spec)} for name, spec in sorted(self._servers().items())]

    def _status(self, server, spec):
        with self._lock:
            live, down = self._live.get(server), self._down.get(server)
            starting, needs = server in self._starting, server in self._needs
        if needs:                                  # before ready: a server may list its tools and refuse a call
            return {"state": "sign_in", "why": "", "tools": []}
        if live is not None and live["spec"] == spec:
            return {"state": "ready", "why": "", "tools": [{"name": t["name"], "description": str(
                t.get("description") or "").strip()[:DESCRIPTION_CAP]} for t in live["tools"]]}
        if starting:
            return {"state": "starting", "why": "", "tools": []}
        return {"state": "down", "why": down[1], "tools": []} if down else {"state": "unknown", "why": "", "tools": []}

    @capability("mcp", kind="page", label="connect to an MCP server")
    def connect(self, sdk, name: str) -> dict:
        """Reach a server now (a program is started, which may ask the person): its state, as servers gives it."""
        try:
            self._connect(sdk, name, retry=True)
        except sdk.Failed:
            pass                                       # its state says why
        return next((s for s in self.servers(sdk) if s["name"] == name), {})

    @capability("mcp", kind="page", label="start signing in to an MCP server")
    def sign_in(self, sdk, name: str) -> str:
        """The link to open to sign in to a server; the browser comes back to /mcp/signed-in, which finishes it."""
        return self._begin(sdk, name)

    @capability("mcp", kind="page", label="sign out of an MCP server")
    def sign_out(self, sdk, name: str) -> None:
        """Forget a server's tokens."""
        self._keep_signin(sdk, name, None)

    @capability("mcp", kind="page", label="reconnect the MCP servers")
    def refresh(self, sdk) -> None:
        """Let go of every server (the started programs end), so each is reached afresh."""
        with self._lock:
            stale = list(self._live.values())
            self._live.clear()
            self._down.clear()
        for state in stale:
            self._stop(sdk, state)

    @capability("mcp", kind="page", label="add or change an MCP server")
    def save_server(self, sdk, name: str, address: str = "", command: str = "", client: str = "", scopes: str = "",
                    was: str = "", headers: dict = None, wants: list = None) -> None:
        """Add a server, or change one (was: its name before). One of address (http or https) and command (a
        program's words; "quoted words" hold spaces). Its secrets are set apart (set_secret). headers and wants
        come from what find gave: the fixed headers it sends, and the secrets it needs ([{name, description,
        secret, required}], name "" for the token), which its page asks for; given, they replace what was kept."""
        name, address, was = name.strip(), address.strip(), was.strip()
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,30}", name) or "__" in name:
            raise sdk.Failed("a server's name is letters, digits, - and _ (never two _ together), 30 at most: "
                             "it goes into its tools' names", "invalid_argument")
        words = [a or b for a, b in re.findall(r'"([^"]*)"|(\S+)', command)]
        if bool(address) == bool(words):
            raise sdk.Failed("give the server's address or the program that runs it, not both", "invalid_argument")
        if address and not re.match(r"https?://\S+$", address):
            raise sdk.Failed("the address starts with https:// (or http://)", "invalid_argument")
        servers = dict(self.settings.get("servers") or {})
        if name != was and name in servers:
            raise sdk.Failed(f"there is a server named {name} already", "invalid_argument")
        spec = {k: v for k, v in (servers.pop(was, None) or {}).items() if k not in ("url", "command", "client", "scopes")}
        spec.update({"url": address} if address else {"command": words})
        if address and client.strip():
            spec["client"] = client.strip()
        if address and scopes.split():
            spec["scopes"] = scopes.split()
        if headers is not None:
            spec.pop("headers", None)
            if address and headers:
                spec["headers"] = {str(k): str(v) for k, v in headers.items()}
        if wants is not None:
            spec.pop("wants", None)
            if wants:
                spec["wants"] = [{"name": str(w.get("name") or ""), "description": str(w.get("description") or "")[:300],
                                  "secret": bool(w.get("secret")), "required": bool(w.get("required"))}
                                 for w in wants if isinstance(w, dict)]
        servers[name] = spec
        moved = {}
        for setting in ("secret_tokens", "secret_env", "secret_signins"):   # a renamed server keeps its secrets
            held = dict(self.settings.get(setting) or {})
            if was and was != name and was in held:
                held[name] = held.pop(was)
            moved[setting] = held
        sdk.config.write("servers", servers)
        for setting, held in moved.items():
            if held != (self.settings.get(setting) or {}):
                sdk.config.write(setting, held)
        self._forget(sdk, [name, was])

    @capability("mcp", kind="page", label="set a secret of an MCP server")
    def set_secret(self, sdk, name: str, variable: str = "", hidden: bool = True) -> bool:
        """Ask the person for a server's token, or (variable) one of its program's environment variables, in the
        front end's own question (hidden: a secret one), so it is never typed into a page. False when they did
        not answer."""
        if name not in self._servers():
            raise sdk.Failed(f"no MCP server named {name}", "not_found")
        variable = variable.strip()
        if variable and not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", variable):
            raise sdk.Failed("a variable's name is letters, digits and _, not starting with a digit", "invalid_argument")
        value = sdk.dialog.ask(f"{variable} for {name}" if variable else f"The token for {name}",
                               "The program reads it from its environment." if variable else
                               "Sent to the server as \"Authorization: Bearer <token>\".",
                               schema={"type": "string", "writeOnly": True} if hidden or not variable else {"type": "string"})
        if not value:
            return False
        self._keep_secret(sdk, name, variable, value)
        return True

    @capability("mcp", kind="page", label="remove a secret of an MCP server")
    def remove_secret(self, sdk, name: str, variable: str = "") -> None:
        """Forget a server's token, or one of its environment variables."""
        self._keep_secret(sdk, name, variable.strip(), None)

    def _keep_secret(self, sdk, name, variable, value):
        setting = "secret_env" if variable else "secret_tokens"
        held = dict(self.settings.get(setting) or {})
        if variable:
            mine = {k: v for k, v in (held.get(name) or {}).items() if k != variable}
            if value is not None:
                mine[variable] = value
            value = mine or None
        held.pop(name, None)
        if value is not None:
            held[name] = value
        sdk.config.write(setting, held)
        self._forget(sdk, [name])

    @capability("mcp", kind="page", label="find MCP servers to add")
    def find(self, sdk, query: str = "", cursor: str = "") -> dict:
        """Servers to add, each ready for the form (registry.py says what an entry holds): the known ones that
        match, then the MCP registry's, the publisher's own first. {servers, cursor}: cursor, when not "", gives
        the next page of the registry's. No query: the known ones only."""
        query = query.strip()
        has_google = "google" in (self.settings.get("secret_oauth") or {})
        found = [] if cursor else registry.known(query, has_google)
        if not query:
            return {"servers": found, "cursor": ""}
        # The registry matches part of the whole name, namespace too, so "github" matches every io.github.* server
        # and the publisher's own may not be in the first page: "<word>/" finds the namespaces that end in it.
        owners = [] if cursor or " " in query else self._registry(sdk, query + "/", "")[0]
        listed, cursor = self._registry(sdk, query, cursor)
        seen = {r.get("name") for r in owners}
        servers = [registry.entry_of(r, has_google) for r in owners + [r for r in listed if r.get("name") not in seen]]
        return {"servers": found + registry.rank(query, servers), "cursor": cursor}

    def _registry(self, sdk, search, cursor):
        """One page of the registry's active servers whose names hold search, and the cursor of the next."""
        params = {"search": search, "limit": str(registry.PAGE), "version": "latest", **({"cursor": cursor} if cursor else {})}
        answer = sdk.net.http(registry.ADDRESS, params=params, headers={"Accept": "application/json"}, parse="json",
                              timeout=QUICK)
        body = answer.get("body")
        if answer.get("status") != 200 or not isinstance(body, dict):
            raise sdk.Failed(f"the MCP registry did not answer (HTTP {answer.get('status')})", "unavailable", retryable=True)
        official = "io.modelcontextprotocol.registry/official"
        servers = [r["server"] for r in body.get("servers") or [] if isinstance(r, dict) and isinstance(r.get("server"), dict)
                   and ((r.get("_meta") or {}).get(official) or {}).get("status", "active") == "active"]
        return servers, str((body.get("metadata") or {}).get("nextCursor") or "")

    @capability("mcp", kind="page", label="remove an MCP server")
    def remove_server(self, sdk, name: str) -> None:
        """Remove a server, with its token, environment and sign-in."""
        servers = dict(self.settings.get("servers") or {})
        servers.pop(name, None)
        sdk.config.write("servers", servers)
        for setting in ("secret_tokens", "secret_env", "secret_signins"):
            held = dict(self.settings.get(setting) or {})
            if held.pop(name, None) is not None:
                sdk.config.write(setting, held)
        self._forget(sdk, [name])

    def _forget(self, sdk, names):
        """Let go of servers whose setting changed: reached afresh at next use."""
        with self._lock:
            stale = [self._live.pop(n) for n in names if n in self._live]
            for n in names:
                self._down.pop(n, None)
                self._needs.discard(n)
        self._keep_told(sdk, self._told - set(names))           # changed or gone: a new need is news again
        for state in stale:
            self._stop(sdk, state)

    @capability("mcp", kind="page", label="list the uploaded OAuth clients")
    def clients(self, sdk) -> list:
        """The OAuth clients uploaded, by name, with the provider each signs in at: [{name, provider}]. Never a
        client's id or secret."""
        held = self.settings.get("secret_oauth") or {}
        out = []
        for name, value in sorted(held.items() if isinstance(held, dict) else []):
            found = oauth.client_of(value)
            out.append({"name": name, "provider": (urllib.parse.urlsplit(found["auth_uri"]).hostname or "") if found else ""})
        return out

    @capability("mcp", kind="page", label="upload an OAuth client")
    def upload_client(self, sdk, name: str, data: dict) -> dict:
        """Keep an OAuth client the person made with a provider: data is its credentials file, as it is (Google's
        {"installed": {...}}). Stored as a secret; never shown again. {name, provider}."""
        name = name.strip()
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,30}", name):
            raise sdk.Failed("a client's name is letters, digits, - and _, 30 at most", "invalid_argument")
        found = oauth.client_of(data)
        if not found:
            raise sdk.Failed("that file holds no OAuth client (it has no client_id): download the client's JSON "
                             "from the provider's console", "invalid_argument")
        sdk.config.write("secret_oauth", {**(self.settings.get("secret_oauth") or {}), name: data})
        return {"name": name, "provider": urllib.parse.urlsplit(found["auth_uri"]).hostname or ""}

    @capability("mcp", kind="page", label="remove an uploaded OAuth client")
    def remove_client(self, sdk, name: str) -> None:
        held = dict(self.settings.get("secret_oauth") or {})
        if held.pop(name, None) is not None:
            sdk.config.write("secret_oauth", held)

    def _tell(self, sdk, text):
        """A notice for the person, on every front end; the web app's Notifications. Lost when none can show it."""
        try:
            sdk.conversations.notify("", {"type": "notice", "text": text})
        except sdk.Failed as exc:
            sdk.log.info(f"mcp: no front end was told ({exc}): {text}")

    # --- the servers --------------------------------------------------------------------------

    def _servers(self):
        servers = self.settings.get("servers")
        return {k: v for k, v in servers.items() if isinstance(v, dict) and (v.get("url") or _command(v))} \
            if isinstance(servers, dict) else {}

    def _split(self, sdk, name):
        server, _, tool = str(name or "").partition("/")
        if not server or not tool:
            raise sdk.Failed(f"{name!r} is not an MCP tool name like <server>/<tool> (drive/search_files)", "not_found")
        if server not in self._servers():
            raise sdk.Failed(f"no MCP server named {server!r} is configured (mcp.servers names them)", "not_found")
        return server, tool

    def _reachable(self, sdk):
        """[(server, state)] for each server that answers now; one that is down is left out this step. A stdio
        server not yet running is started in the background, so a step never waits for one (npx may be
        downloading it): it is in from the step after it answers."""
        out = []
        for server, spec in sorted(self._servers().items()):
            with self._lock:
                running = self._live.get(server, {}).get("spec") == spec
            if _command(spec) and not running:
                self._warm(sdk, server)
                continue
            try:
                out.append((server, self._connect(sdk, server)))
            except sdk.Failed:                 # logged when it was found down
                continue
        return out

    def _search(self, sdk, query):
        """The tools that best match a query, as text: each one's name, description and input schema. A
        <server>/<tool> name in the query is a match before any word; a word counts thrice in a tool's name."""
        named = set(re.findall(r"[A-Za-z0-9_-]+/[A-Za-z0-9_.-]+", query))
        words = [w for w in re.split(r"[^a-z0-9]+", query.lower()) if len(w) > 2]
        found = []
        for server, state in self._reachable(sdk):
            for t in _offered(state):
                full, desc = f"{server}/{t['name']}", str(t.get("description") or "").strip()
                score = 1000 if full in named else \
                    sum(3 * (w in full.lower()) + (w in desc[:DESCRIPTION_CAP].lower()) for w in words)
                if score:
                    found.append((-score, full, desc, t.get("inputSchema") or {"type": "object", "properties": {}}))
        if not found:
            return "No MCP tool matched. The context note lists every server's tools: search by their names."
        found.sort(key=lambda f: f[:2])
        shown = [f"{full}\n{desc[:DESCRIPTION_CAP]}\nargs: {json.dumps(schema, ensure_ascii=False)}"
                 for _, full, desc, schema in found[:SEARCH_LIMIT]]
        more = len(found) - SEARCH_LIMIT
        return "\n\n".join(shown) + (f"\n\n[{more} more matched: use more words, or name the tool]" if more > 0 else "")

    def _checked(self, sdk, server, tool, state, args):
        """Refuse a call to a tool the server does not have, or with arguments its schema rules out (a required
        one missing, one it does not name): the model is shown the schema, to try again."""
        t = next((t for t in _offered(state) if t["name"] == tool), None)
        if t is None:
            raise sdk.Failed(f"{server} has no tool {tool!r}; mcp_search finds tools", "not_found")
        schema = t.get("inputSchema") if isinstance(t.get("inputSchema"), dict) else {}
        props = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
        missing = [k for k in schema.get("required") or [] if k not in args]
        unknown = [k for k in args if props and k not in props]
        if missing or unknown:
            why = "; ".join(filter(None, [missing and "missing " + ", ".join(missing),
                                          unknown and "no argument named " + ", ".join(unknown)]))
            raise sdk.Failed(f"{server}/{tool}: {why}. Its arguments: {json.dumps(schema, ensure_ascii=False)}",
                             "invalid_argument")
        return t

    def _warm(self, sdk, server):
        """Start connecting to a stdio server on a thread of ours, unless that is under way or it is down."""
        with self._lock:
            when, _ = self._down.get(server, (0, ""))
            if server in self._starting or time.time() - when < RETRY_AFTER:
                return
            self._starting.add(server)
        sdk.threading.start("_warm_up", {"server": server})

    def _warm_up(self, sdk, server):
        try:
            self._connect(sdk, server, retry=True)
        except sdk.Failed:
            pass                                       # logged, and marked down, by _open
        finally:
            with self._lock:
                self._starting.discard(server)

    def _connect(self, sdk, server, retry=False):
        """The live state of a server; one caller at a time connects to each, so it is started once."""
        with self._lock:
            gate = self._gates.setdefault(server, Lock())
        with gate:
            return self._open(sdk, server, retry)

    def _open(self, sdk, server, retry):
        """The live state of a server: the one kept, if its spec is unchanged, else a new session and tool list."""
        spec = self._servers().get(server)
        if spec is None:
            raise sdk.Failed(f"no MCP server named {server!r} is configured (mcp.servers names them)", "not_found")
        with self._lock:
            state = self._live.get(server)
            if state is not None and state["spec"] == spec:
                return state
            if state is not None:              # its setting changed: a started one is ended
                del self._live[server]
            when, why = self._down.get(server, (0, ""))
        if state is not None:
            self._stop(sdk, state)
        if not retry and time.time() - when < RETRY_AFTER:
            raise sdk.Failed(why, "unavailable", retryable=True)
        state = {"name": server, "spec": spec, "session": None, "version": PROTOCOL, "tools": [], "pid": None}
        try:
            answer = self._rpc(sdk, state, "initialize", {"protocolVersion": PROTOCOL, "capabilities": {"elicitation": {}, "extensions": {UI: {"mimeTypes": [APP_TYPE]}}},
                                                          "clientInfo": {"name": "second-brain", "version": "1"}})
            state["version"] = str(answer.get("protocolVersion") or PROTOCOL)
            self._rpc(sdk, state, "notifications/initialized", notify=True)
            state["tools"] = self._list(sdk, state)
        except sdk.Failed as exc:
            self._stop(sdk, state)                # a started one that would not answer is not left running
            refused = isinstance(exc, sdk.Denied) and exc.code == "refused"
            why = f"{server} was not started: you said no; trying it again on the MCP page asks again" if refused \
                else str(exc) if exc.code == "sign_in" else f"{server} could not be reached: {exc}"
            with self._lock:                       # a no stands until it is tried again, so it is not asked every step
                self._down[server] = (float("inf") if refused else time.time(), why)
            sdk.log.warning("mcp: " + why)
            if exc.code == "sign_in":
                raise sdk.Failed(why, "sign_in") from None
            raise sdk.Failed(why, "unavailable", retryable=True) from None
        with self._lock:
            other = self._live.get(server)
            if other is None or other["spec"] != spec:
                self._live[server], other = state, None
            self._down.pop(server, None)
        if other is not None:                  # another call connected meanwhile: keep one server running
            self._stop(sdk, state)
            return other
        return state

    def _list(self, sdk, state):
        tools, cursor = [], None
        for _ in range(100):                   # pages; no sane server has more
            answer = self._rpc(sdk, state, "tools/list", {"cursor": cursor} if cursor else None)
            for t in answer.get("tools") or []:
                if isinstance(t, dict) and re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", str(t.get("name") or "")):
                    tools.append(t)
                elif isinstance(t, dict):
                    sdk.log.warning(f"mcp: {state['name']} offers a tool with a name a model cannot call, skipped: {str(t.get('name'))[:60]!r}")
            cursor = answer.get("nextCursor")
            if not cursor:
                break
        return tools

    def _request(self, sdk, server, method, params):
        """One request to a server (tools/call, resources/read): its result, once more on a fresh session if the
        server forgot ours."""
        try:
            return self._rpc(sdk, self._connect(sdk, server, retry=True), method, params)
        except sdk.Failed as exc:
            if exc.code != "session":
                raise sdk.Failed(f"{server}: {exc}", exc.code, retryable=exc.retryable) from None
        with self._lock:
            self._live.pop(server, None)
        return self._rpc(sdk, self._connect(sdk, server, retry=True), method, params)

    def _kept(self, sdk, block):
        """An image or audio block saved to a temporary file, so the model is shown it: its path, or None."""
        suffix = SHOWN.get(str(block.get("mimeType") or "").lower()) if block.get("type") in ("image", "audio") else None
        if not suffix:
            return None
        try:
            data = base64.b64decode(str(block.get("data") or ""), validate=True)
        except ValueError:
            return None
        path = sdk.fs.temp(suffix=suffix)
        sdk.fs.write_bytes(path, data)
        return path


def _ui(tool):
    """A tool's view, as (its ui:// address or "", who may call the tool: a set of "model" and "app"). The
    address is in _meta.ui.resourceUri, or the older _meta["ui/resourceUri"]; with no visibility, both may."""
    meta = tool.get("_meta") if isinstance(tool.get("_meta"), dict) else {}
    ui = meta.get("ui") if isinstance(meta.get("ui"), dict) else {}
    uri = str(ui.get("resourceUri") or meta.get("ui/resourceUri") or "")
    seen = ui.get("visibility")
    who = {v for v in seen if v in ("model", "app")} if isinstance(seen, list) else {"model", "app"}
    return (uri if uri.startswith("ui://") else ""), who


def _offered(state):
    """A server's tools the model is offered: all but those only its views may call."""
    return [t for t in state["tools"] if "model" in _ui(t)[1]]


def _block(block):
    """One content block as text: text as it is; anything else as a one-line note."""
    kind = block.get("type")
    if kind == "text":
        return str(block.get("text") or "")
    if kind == "resource":
        inner = block.get("resource") if isinstance(block.get("resource"), dict) else {}
        return str(inner.get("text") or f"[resource {inner.get('uri') or ''}]")
    size = len(str(block.get("data") or "")) * 3 // 4
    return f"[{kind or 'content'} {block.get('mimeType') or ''}, about {size} bytes]".replace("  ", " ")
