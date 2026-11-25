"""MCP, client side: the tools of MCP servers reached over HTTP, offered to the agent as a toolbox.

No kernel code is involved. The plugin speaks MCP's Streamable HTTP transport by hand (JSON-RPC 2.0
over sdk.net.http): initialize, the Mcp-Session-Id header round trip, tools/list, tools/call. A
reply may be one JSON body or an event stream; notifications in it are passed over and the first
response carrying the request's id is taken. A JSON-RPC error becomes sdk.Failed with a plain message.

Settings:
  servers        name -> {"url": "http://host/mcp", "headers": {"X-Extra": "..."}}; the name is
                 yours ("github", "docs") and is what the tool names and the approvals use.
  secret_tokens  name -> bearer token, one per server that needs one; a secret, so it is set with
                 /config mcp.secret_tokens and never shown. The plugin puts it in the Authorization
                 header itself (it is its own secret), so the token is plain in that request's data.

Tools: each server tool is offered as mcp__<server>__<tool>, its description and input schema passed
through, the description prefixed with "[MCP server '<name>']". A call's result content is
flattened to text (text blocks as they are, other blocks as a one-line note). Calling a tool asks the
person once per server and tool; "Always allow" stands for that server/tool pair. A server that is
not configured, down, or answers an error is a readable failure, never a silent success.

Connections are opened at first use and kept (session id, protocol version, the tool list); a
changed setting, a lost session or /mcp refresh opens a new one. A server that could not be reached
is left alone for a minute before the tool list tries it again; a call to its tool tries at once.

Untrusted: everything a server sends is outside text. Its tool names, descriptions and schemas
reach the model unchecked (descriptions are cut at a fixed length), and so do its results. The
question before each new server/tool pair is the control; nothing a server says changes it.

Command: /mcp lists the servers, whether each is reachable and its tools; /mcp refresh reconnects.
"""

import json
import re
import time
from threading import Lock

from kernel import Plugin, capability, policy

PROTOCOL = "2025-06-18"                        # the revision offered; the server's answer is used after that
WAIT = 300                                     # seconds to wait for a tool call's reply, and between its lines
QUICK = 15                                     # seconds for initialize and tools/list: a slow server must not stall every turn
RETRY_AFTER = 60                               # seconds a server that was down is left alone by the tool list
DESCRIPTION_CAP = 1000                         # characters of a server's tool description the model sees
RESULT_CAP = 200_000                           # characters of a result passed on before it is cut


class Mcp(Plugin):
    name = "mcp"
    description = "Calls tools on MCP servers reached over HTTP, and offers them to the agent."
    settings = {
        "servers": {"default": {},
                    "description": "MCP servers by name: {\"docs\": {\"url\": \"http://127.0.0.1:8931/mcp\", "
                                   "\"headers\": {}}}. The name is what tools and approvals are called by."},
        "secret_tokens": {"default": {},
                          "description": "Bearer tokens by server name, for the servers that need one."},
    }

    def on_load(self, sdk):
        self._lock = Lock()
        self._live = {}                        # server -> {"spec", "session", "version", "tools"}
        self._down = {}                        # server -> (when, why) for a server that could not be reached
        self._next_id = 0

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

    @capability("mcp", kind="command", usage="[refresh]", show_to_model=False)
    def mcp(self, sdk, conversation, args):
        """The MCP servers, whether each can be reached, and their tools; 'refresh' reconnects them all."""
        if args.strip() == "refresh":
            with self._lock:
                self._live.clear()
                self._down.clear()
        servers = self._servers()
        if not servers:
            return "No MCP servers. Add one with /config mcp.servers, e.g. " \
                   '{"docs": {"url": "http://127.0.0.1:8931/mcp"}}; a token goes in /config mcp.secret_tokens.'
        lines = []
        for server in sorted(servers):
            try:
                state = self._connect(sdk, server, retry=True)
            except sdk.Failed as exc:
                lines.append(f"{server}: down ({exc})")
                continue
            lines.append(f"{server}: reachable, {len(state['tools'])} tools (protocol {state['version']})")
            for t in state["tools"]:
                first = str(t.get("description") or "").strip().splitlines()
                lines.append(f"  mcp__{server}__{t['name']}" + (f" - {first[0]}" if first else ""))
        return "\n".join(lines)

    # --- the servers --------------------------------------------------------------------------

    def _servers(self):
        servers = self.settings.get("servers")
        return {k: v for k, v in servers.items() if isinstance(v, dict) and v.get("url")} \
            if isinstance(servers, dict) else {}

    def _split(self, sdk, name):
        parts = str(name).split("__", 2)
        if len(parts) != 3 or parts[0] != "mcp" or not parts[1] or not parts[2]:
            raise sdk.Failed(f"{name!r} is not an MCP tool name like mcp__<server>__<tool>", "not_found")
        if parts[1] not in self._servers():
            raise sdk.Failed(f"no MCP server named {parts[1]!r} is configured (mcp.servers names them)", "not_found")
        return parts[1], parts[2]

    def _offered(self, sdk):
        """Every reachable server's tools for the model; a server that is down offers nothing this step."""
        out = []
        for server in sorted(self._servers()):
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

    def _connect(self, sdk, server, retry=False):
        """The live state of a server: the one kept, if its spec is unchanged, else a new session and tool list."""
        spec = self._servers().get(server)
        if spec is None:
            raise sdk.Failed(f"no MCP server named {server!r} is configured (mcp.servers names them)", "not_found")
        with self._lock:
            state = self._live.get(server)
            if state is not None and state["spec"] == spec:
                return state
            when, why = self._down.get(server, (0, ""))
        if not retry and time.time() - when < RETRY_AFTER:
            raise sdk.Failed(why, "unavailable", retryable=True)
        state = {"name": server, "spec": spec, "session": None, "version": PROTOCOL, "tools": []}
        try:
            answer = self._rpc(sdk, state, "initialize", {"protocolVersion": PROTOCOL, "capabilities": {},
                                                          "clientInfo": {"name": "second-brain", "version": "1"}})
            state["version"] = str(answer.get("protocolVersion") or PROTOCOL)
            self._rpc(sdk, state, "notifications/initialized", notify=True)
            state["tools"] = self._list(sdk, state)
        except sdk.Failed as exc:
            why = f"{server} could not be reached: {exc}"
            with self._lock:
                self._down[server] = (time.time(), why)
            sdk.log.warning("mcp: " + why)
            raise sdk.Failed(why, "unavailable", retryable=True) from None
        with self._lock:
            self._live[server] = state
            self._down.pop(server, None)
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
        text = "\n".join(_block(b) for b in answer.get("content") or [] if isinstance(b, dict))
        if answer.get("isError"):
            raise sdk.Failed(f"{tool} on {server} reported an error: {text or 'no details'}", "failed")
        if len(text) > RESULT_CAP:
            text = text[:RESULT_CAP] + f"\n[cut here: the result went on for {len(text) - RESULT_CAP} more characters]"
        return text

    # --- the transport ------------------------------------------------------------------------

    def _rpc(self, sdk, state, method, params=None, notify=False):
        """One JSON-RPC request (or notification) to the server; its result, or Failed."""
        spec = state["spec"]
        with self._lock:
            self._next_id += 1
            id = self._next_id
        message = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            message["params"] = params
        if not notify:
            message["id"] = id
        headers = {str(k): str(v) for k, v in (spec.get("headers") or {}).items()}
        headers["Accept"] = "application/json, text/event-stream"
        headers["MCP-Protocol-Version"] = state["version"]
        if state["session"]:
            headers["Mcp-Session-Id"] = state["session"]
        tokens = sdk.secrets.reveal("secret_tokens")
        token = tokens.get(state["name"]) if isinstance(tokens, dict) else None
        if token:
            headers["Authorization"] = f"Bearer {token}"
        head, lines, reply = None, [], None
        try:
            wait = WAIT if method == "tools/call" else QUICK
            for item in sdk.net.http(spec["url"], method="POST", headers=headers, json=message, stream=True, timeout=wait):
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
        if notify:
            return None
        if head["status"] == 404 and state["session"]:
            raise sdk.Failed("the session is gone", "session")
        if head["status"] >= 300:
            raise sdk.Failed(f"HTTP {head['status']} {''.join(lines).strip()[:200]}".strip(), "failed")
        if reply is None:
            reply = _parse("".join(lines))
            if isinstance(reply, list):        # a batch: the one with our id
                reply = next((r for r in reply if isinstance(r, dict) and r.get("id") == id), None)
        if not isinstance(reply, dict) or reply.get("id") != id:
            raise sdk.Failed(f"no response to {method} in the reply", "failed")
        if "error" in reply:
            err = reply["error"] if isinstance(reply["error"], dict) else {"message": str(reply["error"])}
            raise sdk.Failed(f"{err.get('message') or 'error'} (code {err.get('code', '?')})", "failed")
        return reply.get("result") if isinstance(reply.get("result"), dict) else {}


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
