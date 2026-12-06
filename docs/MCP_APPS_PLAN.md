# MCP Apps: plan

Status: built 2026-12-05 and taken out 2026-12-06. Views were drawn under the chat's answer, and a prototype loaded them from their own address so they could reach the sites they declare (tldraw and Excalidraw both drew). Henry found no server whose view did something Second Brain could not already do with a page of its own, so it is not worth the code. The work is commit 15918ec2, reverted. What follows is the plan as it was before. The experiments it rests on were run on Windows 11, in Chromium and WebKit (Playwright), against two of the official example servers.

## What an MCP App is

An MCP App is a view that an MCP server ships alongside a tool. It is defined by the extension `io.modelcontextprotocol/ui` (spec 2026-01-26).

- **A tool names its view.** In `tools/list`, the tool carries `_meta.ui.resourceUri`, a `ui://` address. For example, `get-system-info` names `ui://system-monitor/mcp-app.html`.
- **The view is one HTML file.** The host fetches it with `resources/read`, with MIME type `text/html;profile=mcp-app`. Both servers tried sent a single self-contained file of 240 KB and 450 KB, with no outside scripts.
- **The host draws it in a sandboxed iframe** and talks to it with JSON-RPC over `postMessage`. The view asks for `ui/initialize`; the host answers with its theme and context. The host then sends the tool's arguments (`ui/notifications/tool-input`) and its result (`ui/notifications/tool-result`).
- **The view can act afterwards,** always through the host:
  - `tools/call`: call the server's tools. The system monitor polls one every few seconds.
  - `resources/read`.
  - `ui/open-link`.
  - `ui/message`: put words into the chat.
  - `ui/update-model-context`: tell the model something for its next turn.
  - `ui/notifications/size-changed`: report its height.
- **Some tools are for the view only.** `visibility: ["app"]` (`poll-system-stats`, for example) means the host must not offer that tool to the model, and must let only that server's view call it.
- **A view declares the outside domains it needs** (`_meta.ui.csp`). With none declared, the host must block all outside connections. That is what our page frames do already.

So: the agent does not call an app. The agent calls a tool. When that tool has a view, the host can show the view for that call, and the person uses it. The view calls tools of its own server through the host.

## What the experiments showed

1. **A page of ours can host an app with no change to http.**
   - The approach: a page made under the frame CSP as it is creates a nested `<iframe sandbox="allow-scripts" srcdoc=...>`.
   - The nested frame runs scripts and posts messages to its parent, in Chromium and in WebKit (Safari's engine).
   - It inherits the page's CSP: no network, no origin, and `localStorage` throws.
   - This is the spec's own design for web hosts, a "sandbox proxy" in between. Here the mcp plugin's page plays the proxy.
2. **Real apps run that way.** `@modelcontextprotocol/server-basic-vanillajs` and `@modelcontextprotocol/server-system-monitor` both:
   - handshake;
   - take their tool's input and result;
   - size themselves.

   The system monitor drew its live CPU and memory charts, polling its app-only tool through the relay. Screenshots were taken in Chromium and WebKit.
3. **The app cannot reach the shell.** Its messages go to its parent, the mcp page. The shell answers only messages from its own frames' windows, and the app's window is not one of them.

## Where a view shows

**In a panel, opened from the chat.** The chat is a frame of the chat plugin, and its `sb.call` reaches only chat's own members. So it cannot relay an app's tool calls to mcp. The mcp plugin's own page can. A panel is that page at `/mcp/app?call=<id>`: the side panel on a computer, a sheet on a phone.

**How the person gets there.** The agent shows a view the way it shows a file: a line of its answer that is only `![System monitor](/mcp/app?call=k3)`.

- The tool's result tells the model that address: "It has a view: show it with ...".
- The chat draws a line whose address is a plugin page (`/<plugin>/<page>?...`) as a small card with an Open button, which calls `sb.panel`. Nothing in it names mcp, so any plugin's page can be shown this way.

The agent decides when a view is worth showing, as it does for files.

Not now:
- **A view inside the chat column**, as Claude does it. That needs the shell to put another plugin's page inside chat's frame, which means a change to http and to the frame CSP.
- **Opening a view on its own** whenever such a tool runs.

## What gets built

### 1. mcp plugin (Python, about 120 lines)

- **Advertise support** in `initialize`: `capabilities.extensions["io.modelcontextprotocol/ui"] = {"mimeTypes": ["text/html;profile=mcp-app"]}`. Without it, a server may leave its views out.
- **Hide app-only tools from the agent.** A tool whose `_meta.ui.visibility` lacks `"model"` is not offered. This applies today: `poll-system-stats` would be offered to the model now, which the spec forbids. It is one line.
- **Remember the calls that have a view.** When the agent calls a tool that names a view, keep `{server, tool, arguments, result, resourceUri}` under a short id. Keep the last 100 in the plugin's storage, so that a view from yesterday's chat still opens after a restart.
- **Say so in the result** the model gets: one line, `[It has a view: show it with ![<tool title>](/mcp/app?call=<id>)]`.
- **Page members:**
  - `app(call)` returns `{title, html, csp, tool, arguments, result}`. It fetches the HTML with `resources/read` each time, so no stale copy is kept.
  - `app_call(call, name, arguments)` is a `tools/call` from the view.
    - It is refused unless the tool is on the call's own server and its visibility includes `"app"`.
    - An app-only tool is free: it exists for the view.
    - A tool the model may also call is asked about as the agent's calls are, under the same "always" for that server and tool. So a view cannot send mail unasked.
  - `app_read(call, uri)` is a `resources/read` from the view, on the call's own server only.

### 2. mcp page `pages/app` (JavaScript, about 150 lines)

The host side of the protocol:

- Put the HTML in a nested `srcdoc` frame.
- Answer `ui/initialize` with the host context: theme, the kit's values for the standard CSS variable names, locale, time zone, platform, the tool. Display mode is `inline`, with no fixed height.
- After `ui/notifications/initialized`, send `tool-input`, then `tool-result`.
- Set the frame's height from `size-changed`; the panel scrolls.
- Relay these messages:

  | From the view | Goes to |
  |---|---|
  | `tools/call` | `app_call` |
  | `resources/read` | `app_read` |
  | `ui/open-link` | `sb.open` (asks first, as for any page) |
  | `ui/message` | `sb.say` (into the composer; never sent on its own) |
  | `ping` | answered |
  | `notifications/message` | the log |

- Decline `ui/update-model-context` and `ui/request-display-mode` for now, with a plain error.
- If the view declares outside domains, say so above it: "This view wants to reach api.example.com, which Second Brain does not allow yet". It still loads, and those requests fail.

### 3. chat (JavaScript, about 30 lines)

- A line `![label](/plugin/page?...)` becomes a card that opens the panel.

### 4. Docs

- `AGENT_GUIDE.md`: what a view is, and when to show one.
- `KERNEL.md`: the mcp row.
- `HTTP.md`: the nested-frame pattern, for any page that hosts outside HTML.

### Not in v1

- **Outside domains.** Allowing an app's declared domains needs a per-frame CSP: an http plugin change, with a question to the person ("Let this view reach api.example.com?"). Do it when a real app needs it.
- **`ui/update-model-context`:** keep what the view says and add it to the agent's next turn.
- **Fullscreen and picture-in-picture,** a view in the chat column, and `tool-input-partial` (streaming the arguments while the model writes them).

## Risks and open points

- **`localStorage`.** A view runs with no origin, so `localStorage` throws. The official examples don't use it; another app might, and would break.
- **Apps that need the network** do nothing useful until outside domains are allowed (see "Not in v1").
- **Only two servers tried,** both official examples, run locally over stdio. A remote server with views has not been tried. The relay is the same; the fetching is not.
- **The 100-call memory** is a guess at "enough". Old views fail with "That view is no longer kept: call the tool again".
- **No kernel change.** None of this changes http either.

## How to try it again

The official examples are on npm:

    npm install --ignore-scripts @modelcontextprotocol/server-system-monitor @modelcontextprotocol/server-basic-vanillajs
    # add as programs on the MCP page:
    node <folder>/node_modules/@modelcontextprotocol/server-system-monitor/dist/index.js --stdio

`npx -y @modelcontextprotocol/server-system-monitor --stdio` should work too. It was not tried, because the experiments ran the installed copies.
