# MCP Apps: plan

Status: built, 2026-12-05 (the 12-04 plan, changed where "Where a view shows" says). The experiments it rests on were run on Windows 11, in Chromium and WebKit (Playwright), against two of the official example servers.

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

**Under the answer whose turn made the call, by itself** (Henry, 2026-12-05). The 12-04 plan had the agent choose, with a line `![label](/mcp/app?call=...)`; that was dropped because servers write these tools expecting the view to be shown (their text result is often terse, the view carries the data), and an agent that forgets leaves the person seeing nothing.

- **The chat's newest view runs**, in the same square frame a shown file has, with its name, its server and `[ open ]`.
- **Each older one is one line**, `[] System monitor  monitor  [open]`, that opens it as a popup. A long chat never has a dozen views polling their servers at once.
- **A task's views** show the same way in its transcript, in the right panel.
- **The model is told** in the call's result that the person sees the view, so it need not repeat what the view shows.

**Inside the chat column, with no change to http.** The 12-04 plan said this needed one. It did not: the chat plugin passes the view's calls on to mcp, as it already passes a file preview's reads on to the viewer (`view_describe`...). The host is the kit's `/kit/v1/app.js`, shared by the chat and mcp's popup page, as `file.js` is shared.

## What was built (2026-12-05)

### 1. mcp plugin (Python)

- **Advertises support** in `initialize`: `capabilities.extensions["io.modelcontextprotocol/ui"] = {"mimeTypes": ["text/html;profile=mcp-app"]}`.
- **Hides tools only views may call** (`_meta.ui.visibility` without `"model"`) from the context note, the search, `mcp_call` and `/mcp`. A tool that says nothing may be called by both, as the standard says.
- **Keeps each call to a tool with a view made inside a turn**: `{view, conversation, turn, call, server, tool, title, uri}` in `views.json` (the newest 200), and the tool, arguments and result in `views/<id>.json`, all in its storage folder. Both address forms are read: `_meta.ui.resourceUri` and the older `_meta["ui/resourceUri"]`.
- **Page members:**
  - `views(turns)`: the views of these turns, for the chat's transcript.
  - `app(view)`: `{view, title, server, html, csp, prefers_border, tool, arguments, result}`. The HTML is fetched with `resources/read` each time.
  - `app_call(view, name, arguments)`: a `tools/call` from the view, to its own server only, and only a tool offered to views. Its `@policy`: a view-only tool is free; a tool the model is offered too asks, once per server and tool, with an "always" of its own (`mcp.app_call`, apart from the agent's `mcp.mcp_call`).
  - `app_read(view, uri)`: a `resources/read`, on its own server only.
- **A page of its own**, `pages/app`: `/mcp/app?view=<id>`, the popup.

### 2. The kit's `app.js` (`AppView`)

- Puts the HTML in a frame inside the page's (`sandbox="allow-scripts allow-forms"`, `srcdoc`).
- Answers `ui/initialize`: the protocol version 2026-01-26; host capabilities (open links, server tools and resources, logging, and messages when the page takes them); the host context (light or dark, every standard CSS variable worked out from `--sb-*` on the page, locale, time zone, `inline` as the one display mode, the tool).
- After `ui/notifications/initialized`, sends `tool-input`, then `tool-result`.
- Sets the frame's height from `size-changed`, up to a most (560 px in the chat), past which the view scrolls inside.
- Tells the view when light or dark changes (`host-context-changed`).
- Relays:

  | From the view | Goes to |
  |---|---|
  | `tools/call` | `app_call` |
  | `resources/read` | `app_read` |
  | `ui/open-link` | `sb.open` (asks first, as for any page) |
  | `ui/message` | the page's `onMessage`: in the chat, into that chat's composer, never sent by itself |
  | `ui/request-display-mode` | answered `inline` |
  | `ping` | answered |
  | `notifications/message` | the browser's console |

- Declines the rest (`ui/update-model-context`) with a plain error.
- If the view declares outside domains, says so above it: "This view wants to reach api.example.com, which Second Brain does not allow yet". It still loads, and those requests fail.

### 3. chat

- `transcript` gives each turn its `views` (`mcp.views`); members `app`, `app_call` and `app_read` pass on to mcp's.
- The page draws them under the answer (`AppCard`, and a line for each older one).

### 4. Checked

- `tests/plugins/test_mcp_plugin.py`: support advertised; a view-only tool kept from the model; a call with a view kept and drawn; a view's calls free for view-only tools, asked for the model's, refused for model-only ones; a view no longer kept is `not_found`.
- By hand, in headless Edge, against the two official examples run over stdio: the system monitor drew and kept polling its view-only tool through the relay; the basic example drew in our mono font and colours; an older view folded to a line; the popup page; a view no longer kept. Not tried: the buttons inside a view (Send Message, Open Link), a phone, light mode, a remote server with views.

### Not in v1

- **Outside domains.** Allowing an app's declared domains needs a per-frame CSP: an http plugin change, with a question to the person ("Let this view reach api.example.com?"). Do it when a real app needs it.
- **`ui/update-model-context`:** keep what the view says and add it to the agent's next turn.
- **Fullscreen and picture-in-picture,** and `tool-input-partial` (streaming the arguments while the model writes them).

## Risks and open points

- **`localStorage`.** A view runs with no origin, so `localStorage` throws. The official examples don't use it; another app might, and would break.
- **Apps that need the network** do nothing useful until outside domains are allowed (see "Not in v1").
- **Only two servers tried,** both official examples, run locally over stdio. A remote server with views has not been tried. The relay is the same; the fetching is not.
- **The 200-call memory** is a guess at "enough". An older view shows "that view is no longer kept: ask the agent to call its tool again".
- **No kernel change.** None of this changes http or the shell either.

## How to try it again

The official examples are on npm:

    npm install --ignore-scripts @modelcontextprotocol/server-system-monitor @modelcontextprotocol/server-basic-vanillajs
    # add as programs on the MCP page:
    node <folder>/node_modules/@modelcontextprotocol/server-system-monitor/dist/index.js --stdio

`npx -y @modelcontextprotocol/server-system-monitor --stdio` should work too. It was not tried, because the experiments ran the installed copies.
