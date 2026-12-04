"""MCP, client side: the tools of MCP servers, offered to the agent as a toolbox.

No kernel code is involved. The plugin speaks MCP's two transports by hand, JSON-RPC 2.0 either way:
initialize, tools/list, tools/call.
  - Streamable HTTP, over sdk.net.http: the Mcp-Session-Id header round trip; a reply may be one
    JSON body or an event stream, whose notifications are passed over for the first response
    carrying the request's id.
  - stdio, a program this plugin starts (sdk.proc.start with stdio=True): one JSON message per line
    each way. A thread of the plugin's own (_pump) reads what the server says and hands each
    response to the call waiting for it; a call waits as long as an HTTP one would, and a /stop
    lets go of it (the server is told, notifications/cancelled). The server's own requests are
    answered (ping) or declined; its errors go to its log (sdk.proc.status). The tool list starts
    a server in the background, so no step waits for one (npx may be downloading it): its tools
    are offered from the step after it answers. Starting it asks the person, as any command does;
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
in button (or /mcp sign-in <server>) finds where (the server's protected-resource document, then its
authorization server's), takes the uploaded client or registers one on the spot, and opens a link with
PKCE. The browser comes back to /mcp/signed-in?code=...&state=... (this plugin's page), which finishes
it; on another device, where localhost is not Second Brain, the person pastes that address on the MCP
page (or into /mcp sign-in) instead. The tokens are kept as secrets; an access token is renewed a
minute before it runs out, or when the server refuses it.

Tools: each server tool is offered as mcp__<server>__<tool>, its description and input schema passed
through, the description prefixed with "[MCP server '<name>']". A call's result content is
flattened to text (text blocks as they are, other blocks as a one-line note); an image or audio block
is also saved to a temporary file and attached, so the model is shown it. Calling a tool asks the
person once per server and tool; "Always allow" stands for that server/tool pair. A server that is
not configured, down, or answers an error is a readable failure, never a silent success.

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
sign-in comes back to.

Command: /mcp lists the servers, whether each is reachable and its tools; /mcp refresh reconnects;
/mcp sign-in <server> and /mcp sign-out <server>.
"""

import base64
import json
import re
import secrets
import time
import urllib.parse
from threading import Event, Lock

from kernel import Plugin, capability, policy

from . import oauth, registry

PROTOCOL = "2025-06-18"                        # the revision offered; the server's answer is used after that
WAIT = 300                                     # seconds to wait for a tool call's reply, and between its lines
QUICK = 15                                     # seconds for initialize and tools/list: a slow server must not stall every turn
FIRST = 120                                    # seconds a stdio server has to answer initialize: npx or uvx may download it first
RETRY_AFTER = 60                               # seconds a server that was down is left alone by the tool list
SIGN_IN_LIFE = 900                             # seconds a sign-in link is good for
DESCRIPTION_CAP = 1000                        # characters of a server's tool description the model sees
RESULT_CAP = 200_000                           # characters of a result passed on before it is cut
SHOWN = {"image/png": ".png", "image/jpeg": ".jpg", "image/gif": ".gif", "image/webp": ".webp",
         "audio/wav": ".wav", "audio/x-wav": ".wav", "audio/mpeg": ".mp3"}   # blocks saved and attached for the model


class Mcp(Plugin):
    name = "mcp"
    description = "Calls tools on MCP servers, over HTTP or a program it starts, and offers them to the agent."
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
        self._needs = set()                    # servers that want the person to sign in (told once, in a notice)

    # --- the toolbox ----------------------------------------------------------------------------

    @capability("mcp", kind="toolbox", label="call a tool on an MCP server")
    def tools(self, sdk, name: str = "", args: dict | None = None):
        """With no arguments: every configured server's tools as [{name, description, parameters}],
        named mcp__<server>__<tool>. With a name and args: call that tool and return its text.

        Args:
            name: a tool's name from the list, e.g. "mcp__docs__search"; "" lists instead
            args: the tool's arguments, by name
        """
        if not name:
            return self._offered(sdk)
        server, tool = self._split(sdk, name)
        return self._call(sdk, server, tool, args if isinstance(args, dict) else {})

    @policy("mcp.tools")
    def tools_policy(self, sdk, request):
        """Listing is free. A call asks once per server and tool; "always" stands for that pair."""
        name = request["args"].get("name") or ""
        if not name:
            return None
        parts = str(name).split("__", 2)
        server, tool = (parts[1], parts[2]) if len(parts) == 3 and parts[0] == "mcp" else (name, "")
        grant = f"{server}/{tool}"
        if "*" in request["standing"]["allow"] or grant in request["standing"]["allow"]:
            return None
        shown = json.dumps(request["args"].get("args") or {}, ensure_ascii=False)
        return sdk.ask("Call an MCP tool", f"{tool} on '{server}' with {shown[:300]}", grant=[grant])

    # --- the person's command -----------------------------------------------------------------

    @capability("mcp", kind="command", usage="[refresh | sign-in <server> | sign-out <server>]")
    def mcp(self, sdk, args):
        """The MCP servers, whether each can be reached, and their tools; 'refresh' reconnects them all;
        'sign-in <server>' gives the link to sign in to one, and 'sign-in <the address it ended on>' finishes."""
        what, _, rest = args.strip().partition(" ")
        rest = rest.strip()
        if what == "sign-in" and ("code=" in rest or "error=" in rest):
            return self.signed_in(sdk, rest)
        if what == "sign-in" and rest:
            link = self._begin(sdk, rest)
            return (f"Open this link to sign in to {rest}:\n{link}\n"
                    "It ends on a page of Second Brain's. If that page does not load (you are not on the computer "
                    f"Second Brain runs on), copy its address and send it here: /mcp sign-in <that address>")
        if what == "sign-out" and rest:
            if rest not in self._signins():
                return f"{rest} is not signed in"
            self._keep_signin(sdk, rest, None)
            return f"Signed out of {rest}."
        if what in ("sign-in", "sign-out"):
            raise sdk.Failed(f"/mcp {what} <server>: which server", "invalid_argument")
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
                lines.append(f"{server}: needs you to sign in, on the MCP page or with /mcp sign-in {server}" if exc.code == "sign_in"
                             else f"{server}: down ({exc})")
                continue
            signed = ", signed in" if server in self._signins() else ""
            lines.append(f"{server}: reachable{signed}, {len(state['tools'])} tools (protocol {state['version']})")
            for t in state["tools"]:
                first = str(t.get("description") or "").strip().splitlines()
                lines.append(f"  mcp__{server}__{t['name']}" + (f" - {first[0]}" if first else ""))
        return "\n".join(lines)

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
        parts = str(name).split("__", 2)
        if len(parts) != 3 or parts[0] != "mcp" or not parts[1] or not parts[2]:
            raise sdk.Failed(f"{name!r} is not an MCP tool name like mcp__<server>__<tool>", "not_found")
        if parts[1] not in self._servers():
            raise sdk.Failed(f"no MCP server named {parts[1]!r} is configured (mcp.servers names them)", "not_found")
        return parts[1], parts[2]

    def _offered(self, sdk):
        """Every reachable server's tools for the model; a server that is down offers nothing this step.
        A stdio server not yet running is started in the background, so a step never waits for one
        (npx may be downloading it): its tools are offered from the step after it answers."""
        out = []
        for server, spec in sorted(self._servers().items()):
            with self._lock:
                running = self._live.get(server, {}).get("spec") == spec
            if _command(spec) and not running:
                self._warm(sdk, server)
                continue
            try:
                state = self._connect(sdk, server)
            except sdk.Failed:                 # logged when it was found down
                continue
            for t in state["tools"]:
                desc = str(t.get("description") or "").strip()
                out.append({"name": f"mcp__{server}__{t['name']}",
                            "description": f"[MCP server '{server}'] {desc[:DESCRIPTION_CAP]}",
                            "parameters": t.get("inputSchema") or {"type": "object", "properties": {}}})
        return out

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
            answer = self._rpc(sdk, state, "initialize", {"protocolVersion": PROTOCOL, "capabilities": {},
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

    def _call(self, sdk, server, tool, args):
        state = self._connect(sdk, server, retry=True)
        try:
            answer = self._rpc(sdk, state, "tools/call", {"name": tool, "arguments": args})
        except sdk.Failed as exc:
            if exc.code == "session":          # the server forgot us: once more on a fresh session
                with self._lock:
                    self._live.pop(server, None)
                answer = self._rpc(sdk, self._connect(sdk, server, retry=True), "tools/call",
                                   {"name": tool, "arguments": args})
            else:
                raise sdk.Failed(f"{server}: {exc}", exc.code, retryable=exc.retryable) from None
        blocks = [b for b in answer.get("content") or [] if isinstance(b, dict)]
        text = "\n".join(_block(b) for b in blocks)
        if answer.get("isError"):
            raise sdk.Failed(f"{tool} on {server} reported an error: {text or 'no details'}", "failed")
        if len(text) > RESULT_CAP:
            text = text[:RESULT_CAP] + f"\n[cut here: the result went on for {len(text) - RESULT_CAP} more characters]"
        files = [path for path in (self._kept(sdk, b) for b in blocks) if path]
        return {"text": text, "attachments": files} if files else text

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

    # --- the transport ------------------------------------------------------------------------

    def _rpc(self, sdk, state, method, params=None, notify=False):
        """One JSON-RPC request (or notification) to the server; its result, or Failed."""
        with self._lock:
            self._next_id += 1
            id = self._next_id
        message = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            message["params"] = params
        if not notify:
            message["id"] = id
        wait = WAIT if method == "tools/call" else FIRST if method == "initialize" and _command(state["spec"]) else QUICK
        send = self._stdio if _command(state["spec"]) else self._http
        reply = send(sdk, state, message, wait)
        if notify:
            return None
        if not isinstance(reply, dict) or reply.get("id") != id:
            raise sdk.Failed(f"no response to {method} in the reply", "failed")
        if "error" in reply:
            err = reply["error"] if isinstance(reply["error"], dict) else {"message": str(reply["error"])}
            raise sdk.Failed(f"{err.get('message') or 'error'} (code {err.get('code', '?')})", "failed")
        return reply.get("result") if isinstance(reply.get("result"), dict) else {}

    def _http(self, sdk, state, message, wait):
        """Streamable HTTP: one POST; the reply carrying the message's id (None for a notification). A server
        signed in to is sent its access token; refused (401), the token is renewed and the POST tried once more."""
        spec, id, name = state["spec"], message.get("id"), state["name"]
        headers = {str(k): str(v) for k, v in (spec.get("headers") or {}).items()}
        headers["Accept"] = "application/json, text/event-stream"
        headers["MCP-Protocol-Version"] = state["version"]
        tokens = self.settings.get("secret_tokens")
        fixed = tokens.get(name) if isinstance(tokens, dict) else None
        for renew in (False, True):
            if state["session"]:
                headers["Mcp-Session-Id"] = state["session"]
            token = fixed or self._bearer(sdk, name, renew)
            if token:
                headers["Authorization"] = f"Bearer {token}"
            elif renew:
                break                          # nothing to renew: the first refusal stands
            head, lines, reply = self._post(sdk, state, headers, message, wait)
            if head["status"] != 401 or fixed or not token:
                break
        if head["status"] == 401 and fixed:
            raise sdk.Failed(f"{name} refused its token (HTTP 401): check mcp.secret_tokens", "auth")
        if head["status"] == 401:                  # some servers list their tools to anyone, and refuse only a call
            self._challenges[name] = _header(head, "www-authenticate")
            with self._lock:
                new = name not in self._needs
                self._needs.add(name)
            if new:
                self._tell(sdk, f"The MCP server {name} needs you to sign in, on the computer Second Brain "
                                f"runs on: [sign in](/mcp?s={urllib.parse.quote(name)})")
            raise sdk.Failed(f"{name} needs you to sign in, on the MCP page (/mcp)", "sign_in")
        if id is None:
            return None
        if head["status"] == 404 and state["session"]:
            raise sdk.Failed("the session is gone", "session")
        if head["status"] >= 300:
            raise sdk.Failed(f"HTTP {head['status']} {''.join(lines).strip()[:200]}".strip(), "failed")
        if reply is None:
            reply = _parse("".join(lines))
            if isinstance(reply, list):        # a batch: the one with our id
                reply = next((r for r in reply if isinstance(r, dict) and r.get("id") == id), None)
        return reply

    def _post(self, sdk, state, headers, message, wait):
        """One POST: its head, the lines of a plain reply, and the response from an event stream (or None)."""
        head, lines, reply, id = None, [], None, message.get("id")
        try:
            for item in sdk.net.http(state["spec"]["url"], method="POST", headers=headers, json=message, stream=True,
                                     timeout=wait):
                if head is None:
                    head = item
                    session = _header(head, "mcp-session-id")
                    if session:
                        state["session"] = session
                    continue
                if head["status"] < 300 and "text/event-stream" in _header(head, "content-type"):
                    if item.startswith("data:"):
                        found = _parse(item[5:])
                        if found is not None and found.get("id") == id:
                            reply = found
                            break              # the response; whatever follows is not for us
                else:
                    lines.append(item)
        except sdk.Failed as exc:
            if exc.code == "too_large":
                raise sdk.Failed("the reply was too large to read (over 1 MB on one line)", "too_large") from None
            raise
        return head, lines, reply

    def _stdio(self, sdk, state, message, wait):
        """stdio: one line to the server; the response _pump hands over (None for a notification)."""
        if not state["pid"]:
            self._start(sdk, state)
        id, pid = message.get("id"), state["pid"]
        waiter = {"done": Event(), "reply": None, "pid": pid}
        if id is not None:
            with self._lock:
                self._waiting[id] = waiter
        try:
            sdk.proc.write(pid, json.dumps(message) + "\n")
            if id is None:
                return None
            deadline = time.monotonic() + wait
            while not waiter["done"].wait(0.25):       # in steps, so a /stop reaches a call left waiting
                if sdk.threading.cancelled() or time.monotonic() > deadline:
                    try:                               # tell the server to stop working on it
                        sdk.proc.write(pid, json.dumps({"jsonrpc": "2.0", "method": "notifications/cancelled",
                                                        "params": {"requestId": id}}) + "\n")
                    except sdk.Failed:
                        pass                           # it is gone already
                    if time.monotonic() > deadline:
                        raise sdk.Failed(f"{state['name']} did not answer in {wait} s", "timeout", retryable=True)
                    raise sdk.Failed(f"the call to {state['name']} was stopped", "cancelled")
        finally:
            with self._lock:
                self._waiting.pop(id, None)
        if waiter["reply"] is None:
            raise sdk.Failed(f"{state['name']} stopped; what it said last: /mcp, or its log", "failed")
        return waiter["reply"]

    def _start(self, sdk, state):
        """Start a stdio server (asking the person, as for any command), and a thread to read it."""
        envs = sdk.config.read("secret_env")
        env = envs.get(state["name"]) if isinstance(envs, dict) else None
        spec = state["spec"]
        started = sdk.proc.start(_command(spec), cwd=spec.get("cwd") or None, label=f"MCP server '{state['name']}'",
                                 stdio=True, env={str(k): str(v) for k, v in env.items()} if isinstance(env, dict) and env else None)
        state["pid"] = started["id"]
        sdk.threading.start("_pump", {"server": state["name"], "pid": started["id"]})

    def _pump(self, sdk, server, pid):
        """Read one stdio server for as long as it runs: each response to the call waiting for it.
        When it ends, the calls still waiting are let go and it is started afresh next time."""
        try:
            for line in sdk.proc.read(pid):
                found = _parse(line)
                if not isinstance(found, dict):
                    continue                       # not a message: a server's chatter belongs on its stderr
                if "method" in found and "id" in found:     # the server asks us: ping is answered, the rest declined
                    answer = {"result": {}} if found["method"] == "ping" else \
                        {"error": {"code": -32601, "message": f"{found['method']} is not supported by this client"}}
                    sdk.proc.write(pid, json.dumps({"jsonrpc": "2.0", "id": found["id"], **answer}) + "\n")
                    continue
                with self._lock:
                    waiter = self._waiting.get(found.get("id"))
                if waiter is not None and waiter["pid"] == pid:
                    waiter["reply"] = found
                    waiter["done"].set()
        except sdk.Failed as exc:
            sdk.log.warning(f"mcp: reading {server}: {exc}")
        finally:
            with self._lock:
                if self._live.get(server, {}).get("pid") == pid:
                    del self._live[server]
                stranded = [w for w in self._waiting.values() if w["pid"] == pid]
            for waiter in stranded:
                waiter["done"].set()                   # with no reply: the server stopped

    def _stop(self, sdk, state):
        """End a stdio server this plugin started; nothing for an HTTP one."""
        if state.get("pid"):
            try:
                sdk.proc.stop(state["pid"])
            except sdk.Failed:
                pass                                   # it had ended already


def _command(spec):
    """A stdio server's command line as a list of words, or None."""
    command = spec.get("command")
    return [str(w) for w in command] if isinstance(command, list) and command else None


def _header(head, name):
    """A reply header by name, however it was capitalised."""
    return next((str(v) for k, v in (head.get("headers") or {}).items() if k.lower() == name), "")


def _parse(text):
    try:
        found = json.loads(text)
    except ValueError:
        return None
    return found if isinstance(found, (dict, list)) else None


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
