// A view an MCP server ships with a tool (an MCP App: the extension io.modelcontextprotocol/ui, 2026-01-26), drawn
// for one call to that tool. The view is one HTML file of the server's; it runs in a frame inside the page's frame
// (sandbox allow-scripts, no origin, and the page's own rules: no network), as the standard's web hosts do it, with
// the page in between (its "sandbox proxy"). The page answers what the view asks, in JSON-RPC over postMessage:
// ui/initialize (our theme, our look as the standard's CSS variables, the tool), then sends it the call's
// arguments and result; tools/call and resources/read go to its own server, through page members; ui/open-link
// opens a link as sb.open does; ui/message hands words to the page (onMessage), never sent by itself; the view's
// height follows ui/notifications/size-changed, up to 'most' pixels (then it scrolls inside). Imported only by the
// pages that show views.
//
//   import { AppView } from "/kit/v1/app.js";
//   html`<${AppView} view=${id} onMessage=${(text) => ...} />`
//
// The reading half is page members (the mcp plugin's): app(view) gives {title, server, html, csp, prefers_border,
// tool, arguments, result}; app_call(view, name, arguments) and app_read(view, uri) are what the view asks of its
// server. A page reaches them through a source {call(name, args)}: by default its own plugin's members of those
// names; a page of another plugin passes one that goes through its own plugin to mcp's (as file.js's source does).

import { html, useState, useEffect, useRef, Callout } from "./ui.js";

const VERSION = "2026-01-26";            // the MCP Apps revision spoken
const FIRST_HEIGHT = 160;                // px of a view before it says its height

// The page's own plugin's app, app_call and app_read members.
export const ownSource = { call: (name, args) => sb.call(name, args) };

// The standard's CSS variables, in our tokens: worked out on the page (light-dark(), var()), so the view gets values.
const COLORS = {
  "--color-background-primary": "var(--sb-bg)", "--color-background-secondary": "var(--sb-surface)",
  "--color-background-tertiary": "var(--sb-card)", "--color-background-inverse": "var(--sb-fg)",
  "--color-background-ghost": "transparent", "--color-background-disabled": "var(--sb-surface)",
  "--color-background-info": "color-mix(in srgb, var(--sb-tint) 14%, var(--sb-bg))",
  "--color-background-danger": "color-mix(in srgb, var(--sb-bad) 14%, var(--sb-bg))",
  "--color-background-success": "color-mix(in srgb, light-dark(oklch(0.55 0.14 150), oklch(0.75 0.15 150)) 14%, var(--sb-bg))",
  "--color-background-warning": "color-mix(in srgb, var(--sb-caution) 14%, var(--sb-bg))",
  "--color-text-primary": "var(--sb-fg)", "--color-text-secondary": "var(--sb-muted)", "--color-text-tertiary": "var(--sb-muted)",
  "--color-text-inverse": "var(--sb-bg)", "--color-text-ghost": "var(--sb-muted)", "--color-text-disabled": "var(--sb-muted)",
  "--color-text-info": "var(--sb-tint)", "--color-text-danger": "var(--sb-bad)", "--color-text-warning": "var(--sb-caution)",
  "--color-text-success": "light-dark(oklch(0.5 0.14 150), oklch(0.78 0.15 150))",
  "--color-border-primary": "var(--sb-line)", "--color-border-secondary": "var(--sb-divider)", "--color-border-tertiary": "var(--sb-divider)",
  "--color-border-inverse": "var(--sb-bg)", "--color-border-ghost": "transparent", "--color-border-disabled": "var(--sb-divider)",
  "--color-border-info": "var(--sb-tint)", "--color-border-danger": "var(--sb-bad)", "--color-border-warning": "var(--sb-caution)",
  "--color-border-success": "light-dark(oklch(0.55 0.14 150), oklch(0.75 0.15 150))",
  "--color-ring-primary": "var(--sb-ring)", "--color-ring-secondary": "var(--sb-ring)", "--color-ring-inverse": "var(--sb-bg)",
  "--color-ring-info": "var(--sb-tint)", "--color-ring-danger": "var(--sb-bad)", "--color-ring-warning": "var(--sb-caution)",
  "--color-ring-success": "light-dark(oklch(0.55 0.14 150), oklch(0.75 0.15 150))",
};
const SIZES = {                          // lengths, as px
  "--font-text-xs-size": "var(--sb-text-xs)", "--font-text-sm-size": "var(--sb-text-sm)", "--font-text-md-size": "var(--sb-text)",
  "--font-text-lg-size": "1rem", "--font-heading-xs-size": "var(--sb-text)", "--font-heading-sm-size": "1rem",
  "--font-heading-md-size": "1.125rem", "--font-heading-lg-size": "1.25rem", "--font-heading-xl-size": "1.5rem",
  "--font-heading-2xl-size": "1.875rem", "--font-heading-3xl-size": "2.25rem",
  "--border-radius-xs": "calc(var(--sb-radius-control) / 2)", "--border-radius-sm": "var(--sb-radius-control)",
  "--border-radius-md": "var(--sb-radius-control)", "--border-radius-lg": "var(--sb-radius-surface)",
  "--border-radius-xl": "var(--sb-radius-surface)", "--border-radius-full": "var(--sb-radius-pill)",
  "--border-width-regular": "var(--sb-hairline)",
};
const AS_IS = {
  "--font-weight-normal": "400", "--font-weight-medium": "500", "--font-weight-semibold": "600", "--font-weight-bold": "700",
  "--font-text-xs-line-height": "1.4", "--font-text-sm-line-height": "1.5", "--font-text-md-line-height": "1.6",
  "--font-text-lg-line-height": "1.6", "--font-heading-xs-line-height": "1.4", "--font-heading-sm-line-height": "1.4",
  "--font-heading-md-line-height": "1.35", "--font-heading-lg-line-height": "1.3", "--font-heading-xl-line-height": "1.25",
  "--font-heading-2xl-line-height": "1.2", "--font-heading-3xl-line-height": "1.15",
};
const SHADOWS = { "--shadow-hairline": "0 0 0 var(--sb-hairline) var(--sb-line)", "--shadow-sm": "var(--sb-shadow-subtle)",
  "--shadow-md": "var(--sb-shadow)", "--shadow-lg": "var(--sb-shadow)" };

// Our look now, as the standard's variables, and light or dark.
function look() {
  const probe = document.createElement("div");
  probe.style.cssText = "position:absolute;visibility:hidden;pointer-events:none;width:0;height:0";
  document.body.append(probe);
  const read = (prop, value) => { probe.style[prop] = value; return getComputedStyle(probe)[prop]; };
  const variables = { ...AS_IS };
  for (const [k, v] of Object.entries(COLORS)) variables[k] = read("color", v);
  for (const [k, v] of Object.entries(SIZES)) variables[k] = read("width", `max(0px, ${v})`);
  for (const [k, v] of Object.entries(SHADOWS)) variables[k] = read("boxShadow", v);
  const root = getComputedStyle(document.documentElement);
  variables["--font-sans"] = root.getPropertyValue("--sb-font").trim() || "system-ui, sans-serif";
  variables["--font-mono"] = root.getPropertyValue("--sb-font-mono").trim() || "monospace";
  const theme = /dark/.test(root.colorScheme) || (!/light/.test(root.colorScheme) && matchMedia("(prefers-color-scheme: dark)").matches)
    ? "dark" : "light";
  const bg = read("color", "var(--sb-bg)");
  probe.remove();
  return { theme, styles: { variables }, bg };
}

// One call's view. most: the height it may grow to, in px (then it scrolls inside); onMessage(text): words the view
// wants said in the chat (without it, the view is told that is not offered here).
export function AppView({ view, source = ownSource, most = 640, onMessage, class: c }) {
  const [got, setGot] = useState({});                             // {app} or {error}
  const [height, setHeight] = useState(FIRST_HEIGHT);
  const frame = useRef(null);
  const said = useRef(onMessage);
  said.current = onMessage;

  useEffect(() => {
    let live = true;
    setGot({});
    source.call("app", { view }).then((app) => live && setGot({ app }), (error) => live && setGot({ error }));
    return () => { live = false; };
  }, [view]);

  const app = got.app;
  useEffect(() => {
    if (!app || !frame.current) return undefined;
    const win = () => frame.current && frame.current.contentWindow;
    const send = (message) => { const w = win(); if (w) w.postMessage({ jsonrpc: "2.0", ...message }, "*"); };
    const context = () => {
      const { theme, styles } = look();
      return { theme, styles, displayMode: "inline", availableDisplayModes: ["inline"], platform: "web",
        locale: navigator.language, timeZone: Intl.DateTimeFormat().resolvedOptions().timeZone,
        userAgent: "Second Brain", containerDimensions: { maxHeight: most, width: frame.current ? frame.current.clientWidth : 0 },
        deviceCapabilities: { touch: matchMedia("(pointer: coarse)").matches, hover: matchMedia("(hover: hover)").matches },
        toolInfo: { tool: app.tool || { name: "", inputSchema: { type: "object" } } } };
    };
    const asked = async (method, p) => {
      switch (method) {
        case "ui/initialize":
          return { protocolVersion: VERSION, hostInfo: { name: "Second Brain", version: "1" },
            hostCapabilities: { openLinks: {}, serverTools: {}, serverResources: {}, logging: {},
              ...(said.current ? { message: { text: {} } } : {}) },
            hostContext: context() };
        case "tools/call": return source.call("app_call", { view, name: String(p.name || ""), arguments: p.arguments || {} });
        case "resources/read": return source.call("app_read", { view, uri: String(p.uri || "") });
        case "ui/open-link": await sb.open(String(p.url || "")); return {};
        case "ui/message": {
          const text = (p.content || []).filter((b) => b && b.type === "text").map((b) => b.text).join("\n").trim();
          if (!said.current || !text) throw new Error("this page puts no words in a chat");
          said.current(text);
          return {};
        }
        case "ui/request-display-mode": return { mode: "inline" };
        case "ping": return {};
        default: throw Object.assign(new Error(`${method} is not offered here`), { rpc: -32601 });
      }
    };
    const heard = (e) => {
      if (e.source !== win() || !e.data || e.data.jsonrpc !== "2.0") return;
      const { id, method, params } = e.data;
      const p = params || {};
      if (method && id !== undefined) {
        Promise.resolve().then(() => asked(method, p)).then(
          (result) => send({ id, result: result || {} }),
          (err) => send({ id, error: { code: err.rpc || -32603, message: String((err && err.message) || err) } }));
      } else if (method === "ui/notifications/initialized") {
        send({ method: "ui/notifications/tool-input", params: { arguments: app.arguments || {} } });
        send({ method: "ui/notifications/tool-result", params: app.result || { content: [] } });
      } else if (method === "ui/notifications/size-changed" && Number(p.height) > 0) {
        setHeight(Math.ceil(Number(p.height)));
      } else if (method === "notifications/message") {
        console.log(`view ${app.title}:`, p.data !== undefined ? p.data : p);
      }
    };
    window.addEventListener("message", heard);
    const changed = () => send({ method: "ui/notifications/host-context-changed", params: context() });
    const scheme = new MutationObserver(changed);                 // the person picked light or dark
    scheme.observe(document.documentElement, { attributes: true, attributeFilter: ["data-scheme"] });
    const system = matchMedia("(prefers-color-scheme: dark)");
    system.addEventListener("change", changed);
    return () => {
      window.removeEventListener("message", heard);
      scheme.disconnect();
      system.removeEventListener("change", changed);
      send({ id: "teardown", method: "ui/resource-teardown", params: {} });   // a courtesy: the frame goes now
    };
  }, [app]);

  if (got.error) {
    return html`<${Callout} tone="bad" class=${c}>${got.error.code === "not_found" ? got.error.message
      : `The view could not be shown: ${got.error.message}`}<//>`;
  }
  if (!app) return html`<p class=${`sb-app-wait ${c || ""}`}><span class="sb-spinner" aria-label="Loading the view"></span></p>`;
  const outside = [...new Set([...(app.csp.connectDomains || []), ...(app.csp.resourceDomains || [])])];
  return html`<div class=${`sb-app ${app.prefers_border === false ? "" : "sb-app-border"} ${c || ""}`}>
    ${outside.length ? html`<p class="sb-app-note">This view wants to reach ${outside.join(", ")}, which Second Brain
      does not allow yet: what it reads from there will not show.</p>` : null}
    <iframe ref=${frame} title=${app.title} sandbox="allow-scripts allow-forms" srcdoc=${app.html}
      style=${{ height: `${Math.min(height, most)}px` }}></iframe>
  </div>`;
}
