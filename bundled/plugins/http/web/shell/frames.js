// Pages: a plugin's page runs in a frame of its own, at /<plugin>/<page> (docs/WEB_PLAN.md, "How a page is boxed").
// The shell asks for a key to the page's files, reads its index.html, puts sb.js and a <base> at the page's folder
// in front, and hands it to /shell/frame.html, a sandbox with no origin and no network. Everything the page does
// outside itself comes here as a message, and the shell does it: sb.call reaches only the page's own plugin.
//
// A page may open another page as a popup (sb.panel("/plugin/page")). The shell draws it, in a frame of its own
// beside the page's, never inside it: every frame talks to the shell alone, and is its own plugin. A popup's frame
// is kept after it closes (the last few), hidden but on screen, so opening it again is instant and finds it as it
// was left.

import { frameKey, pageCall, pageStamp, CallError } from "./api.js";
import { h } from "./dom.js";
import * as events from "./events.js";
import * as keep from "./keep.js";
import { toast } from "./notices.js";
import { pick } from "./picker.js";
import { go } from "./router.js";

const MAX_PENDING = 64;               // calls one frame may have waiting at once
const KEEP_PANELS = 3;                // popup frames kept alive after they close
export const SHORT = { "/settings": ["http", "settings"] };    // short addresses for the http plugin's own pages

// A box is one live frame: {where: "page" | "panel", plugin, page, search, frame, html, title, sent, pending, stamp,
// updated (its "was updated" toast), and for a panel: path, waiters (who awaits its closing), asked (when opened),
// ready (ms from asking to the page's sb.ready, the first time)}.
const boxes = new Set();
let current = null;                   // the page's box
const panels = new Map();             // path -> a popup's box, the most recently used last
let shown = null;                     // the popup on screen
let layer, sheet, heading, body;      // the popup's place, made once

// The kit's tokens come with the look (step 3); until then, a page gets these few, under the names it will keep,
// then the kit's base sheet, before its own styles.
const THEME = `:root{color-scheme:light dark;--sb-bg:#fff;--sb-card:#f5f5f5;--sb-fg:#161616;--sb-muted:#6b6b6b;
--sb-line:rgba(0,0,0,.12);--sb-accent:#161616;--sb-accent-fg:#fff;--sb-bad:#c62828;--sb-radius:10px;
--sb-font:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;--sb-font-mono:ui-monospace,"SF Mono",Menlo,Consolas,monospace}
@media (prefers-color-scheme:dark){:root{--sb-bg:#161616;--sb-card:#222;--sb-fg:#ededed;--sb-muted:#9a9a9a;
--sb-line:rgba(255,255,255,.14);--sb-accent:#ededed;--sb-accent-fg:#161616;--sb-bad:#ef5350}}
body{margin:0;background:var(--sb-bg);color:var(--sb-fg);font:15px/1.6 var(--sb-font)}`;

export function start() {
  addEventListener("message", heard);
  events.on("page_changed", (event) => {
    for (const box of boxes) if (event.plugin === box.plugin && (!event.page || event.page === box.page)) recheck(box);
  });
  // An edit made outside Second Brain (VS Code) is not heard: look at the files of what is on screen when the person
  // comes back from another window or tab. Clicking back into a page focuses its frame, not the shell: sb.js says
  // so ("sb/focus").
  const again = () => [current, shown].forEach((box) => box && recheck(box));
  addEventListener("focus", again);
  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "visible") again();
  });
  heading = h("h2", { class: "popup-title" });
  body = h("div", { class: "popup-body" });
  sheet = h("div", { class: "popup", role: "dialog", "aria-modal": "true" },
    h("div", { class: "popup-head" }, heading,
      h("button", { type: "button", class: "ghost popup-x", "aria-label": "Close", title: "Close", onclick: closePanel }, "×")),
    body);
  layer = h("div", { class: "popup-layer", onclick: (event) => { if (event.target === layer) closePanel(); } }, sheet);
  document.body.append(layer);
  addEventListener("keydown", (event) => {
    if (event.key === "Escape" && shown) closePanel();
  });
}

// --- loading a page into a frame ---------------------------------------------------------------------

function box(where, plugin, page, search) {
  return { where, plugin, page, search, frame: null, html: "", title: page, sent: false, pending: 0, stamp: "", updated: null };
}

// Its key, its index.html made ready, and the frame that will run it (not yet placed). Throws what went wrong.
async function fill(b) {
  const key = await frameKey(b.plugin, b.page);
  const reply = await fetch(key.base + "index.html", { cache: "no-store" });
  if (!reply.ok) throw new CallError(`the page could not be read (${reply.status})`, "error", reply.status);
  const html = await reply.text();
  const title = /<title[^>]*>([^<]*)<\/title>/i.exec(html);
  b.stamp = key.stamp;
  b.title = (title && title[1].trim()) || b.page;
  b.html = prepare(html, key.base);
  b.frame = h("iframe", { class: b.where === "page" ? "page-frame" : "popup-frame", src: "/shell/frame.html",
    sandbox: "allow-scripts allow-forms", title: b.title });
  boxes.add(b);
}

function drop(b) {
  if (!b) return;
  boxes.delete(b);
  if (b.updated) b.updated.remove();
  if (b.frame) b.frame.remove();
}

// sb.js and the page's folder first in its <head>, then the theme, so the page's own styles come after it.
function prepare(html, base) {
  const head = `<base href="${base}"><script src="/shell/sb.js"></script><style id="sb-theme">${THEME}</style>`
    + `<link rel="stylesheet" href="/kit/v1/base.css">`;
  const open = /<head(\s[^>]*)?>/i.exec(html);
  if (open) return html.slice(0, open.index + open[0].length) + head + html.slice(open.index + open[0].length);
  const doctype = /^\s*<!doctype[^>]*>/i.exec(html);
  return doctype ? doctype[0] + head + html.slice(doctype[0].length) : "<!DOCTYPE html>" + head + html;
}

// --- the page --------------------------------------------------------------------------------------

export async function show(app, plugin, page, search) {
  closePanel();
  drop(current);
  const mine = box("page", plugin, page, search);
  mine.app = app;
  current = mine;
  document.body.classList.add("framed");
  const holder = h("div", { class: "page-holder" }, h("p", { class: "muted" }, "Loading..."));
  app.replaceChildren(holder);
  try {
    await fill(mine);
  } catch (error) {
    if (current !== mine) return;
    close();
    app.replaceChildren(
      h("h1", {}, error.status === 404 ? "No page here" : "This page is not available"),
      h("p", { class: "problem" }, error.message),
      h("p", {}, h("a", { href: "/" }, "Home")));
    return;
  }
  if (current !== mine) return drop(mine);
  document.title = `${mine.title} - Second Brain`;
  holder.replaceChildren(mine.frame);
}

// The shell draws something else: no page is on screen.
export function close() {
  closePanel();
  drop(current);
  current = null;
  document.body.classList.remove("framed");
  document.title = "Second Brain";
}

// --- popups ----------------------------------------------------------------------------------------

// Open the page at 'path' ("/plugin/page", "/settings") as a popup; resolves when it closes, with {ready}: the ms
// from asking to its page's sb.ready, or null if its frame was kept from before (instant).
async function openPanel(path, waiters = []) {
  const url = new URL(path, location.origin);
  const parts = SHORT[url.pathname] || url.pathname.split("/").filter(Boolean).map(decodeURIComponent);
  if (parts.length !== 2) throw new CallError(`${path} is not a page: give "/plugin/page"`, "invalid_argument", 0);
  const id = `/${parts[0]}/${parts[1]}${url.search}`;
  let b = panels.get(id);
  if (b) {
    panels.delete(id);                   // the most recently used goes last
  } else {
    b = box("panel", parts[0], parts[1], url.search);
    b.path = id;
    b.asked = performance.now();
    try {
      await fill(b);
    } catch (error) {
      toast(`${path}: ${error.message}`, "error");
      throw error;
    }
    body.append(b.frame);                // placed at once, and on screen: a frame made off screen draws late
  }
  panels.set(id, b);
  for (const [other, o] of panels) {
    if (panels.size <= KEEP_PANELS) break;
    if (o !== b) {
      panels.delete(other);
      drop(o);
    }
  }
  if (shown && shown !== b) closePanel();
  shown = b;
  b.waiters = [...(b.waiters || []), ...waiters];
  for (const o of panels.values()) o.frame.classList.toggle("shown", o === b);
  heading.textContent = b.title;
  sheet.setAttribute("aria-label", b.title);
  layer.classList.add("open");
  b.frame.focus();
  return new Promise((resolve) => b.waiters.push(resolve));
}

function closePanel() {
  const b = shown;
  if (!b) return;
  shown = null;
  layer.classList.remove("open");
  b.frame.classList.remove("shown");
  if (b.updated) b.updated.remove();
  const waiters = b.waiters || [];
  b.waiters = [];
  const ready = b.readyFirst === undefined ? null : b.readyFirst;
  b.readyFirst = null;                   // told once: opened again, it was kept
  for (const resolve of waiters) resolve({ ready });
}

// --- files changed ----------------------------------------------------------------------------------

async function recheck(b) {
  if (!b.stamp || !boxes.has(b)) return;
  let gone = false;
  try {
    const { stamp } = await pageStamp(b.plugin, b.page);
    if (stamp === b.stamp) return;
    b.stamp = stamp;                     // offered once per change: Close means "not this one"
  } catch (error) {
    if (error.status !== 404) return;
    gone = true;                         // the page is gone
  }
  if (!boxes.has(b)) return;
  if (b.where === "panel" && b !== shown) {          // a kept popup: simply made afresh when next opened
    panels.delete(b.path);
    return drop(b);
  }
  offerReload(b, gone);
}

// The page's files changed (the agent edited it, say). Reloading on its own could lose what the person is doing in
// it, so they are offered a reload instead; what the page keeps with sb.keep comes back after it.
function offerReload(b) {
  if (b.updated && b.updated.isConnected) return;
  b.updated = toast(b.where === "page" ? "This page was updated." : `"${b.title}" was updated.`, "info", [{
    label: "Reload", run: () => {
      if (b.where === "page") return show(b.app, b.plugin, b.page, b.search);
      const waiters = b.waiters || [];
      b.waiters = [];
      shown = null;
      panels.delete(b.path);
      drop(b);
      openPanel(b.path, waiters).catch(() => {});
    },
  }]);
}

// --- what a frame asks ------------------------------------------------------------------------------

async function heard(event) {
  let b = null;
  for (const o of boxes) if (o.frame && event.source === o.frame.contentWindow) b = o;
  if (!b) return;
  const msg = event.data;
  if (msg && msg.type === "sb/frame") {                 // frame.html is ready for its page: once, never again
    if (!b.sent) {
      b.sent = true;
      event.source.postMessage({ type: "sb/page", html: b.html }, "*");
    }
    return;
  }
  if (!msg || msg.jsonrpc !== "2.0" || typeof msg.method !== "string") return;
  const reply = (answer) => {
    if (msg.id !== undefined) event.source.postMessage({ jsonrpc: "2.0", id: msg.id, ...answer }, "*");
  };
  try {
    reply({ result: await handle(b, msg.method, msg.params || {}) });
  } catch (error) {
    reply({ error: { code: -32000, message: error.message, data: { code: error.code || "error", status: error.status || 0 } } });
  }
}

async function handle(b, method, params) {
  const prefix = `page:${b.plugin}/${b.page}:`;
  switch (method) {
    case "ui/initialize": {
      if (b.where === "panel" && b.readyFirst === undefined) b.readyFirst = Math.round(performance.now() - b.asked);
      const kept = {};
      for (const key of keep.keys(prefix)) kept[key.slice(prefix.length)] = keep.get(key);
      return {
        url: { path: `/${b.plugin}/${b.page}`, search: b.search },
        displayMode: b.where === "panel" ? "popup" : "page",
        theme: matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light",
        platform: matchMedia("(pointer: coarse)").matches ? "mobile" : "web",
        locale: navigator.language,
        timeZone: Intl.DateTimeFormat().resolvedOptions().timeZone,
        shell: {                         // how the app around the page stands (the diagnostic page shows it)
          secure: isSecureContext,
          installed: matchMedia("(display-mode: standalone)").matches || navigator.standalone === true,
          serviceWorker: Boolean(navigator.serviceWorker && navigator.serviceWorker.controller),
          connection: events.state(),
          userAgent: navigator.userAgent,
        },
        kept,
      };
    }
    case "tools/call": {
      if (b.pending >= MAX_PENDING) throw new CallError(`more than ${MAX_PENDING} calls are waiting`, "too_many", 0);
      b.pending++;
      try {
        return await pageCall(b.plugin, String(params.name), params.arguments || {});
      } finally {
        b.pending--;
      }
    }
    case "ui/open-link": {
      const url = String(params.url || "");
      if (/^\/(?!\/)/.test(url)) {
        closePanel();
        go(url);
      } else if (/^https?:\/\//i.test(url)) {
        if (confirm(`Open ${url} in a new tab?`)) window.open(url, "_blank", "noopener,noreferrer");
      } else {
        throw new CallError(`cannot open ${url}: give a path like /plugin/page, or an http(s) address`, "invalid_argument", 0);
      }
      return {};
    }
    case "sb/panel":
      return openPanel(String(params.path || ""));
    case "sb/close":
      if (b === shown) closePanel();
      return {};
    case "sb/key":
      if (params.key === "Escape" && b === shown) closePanel();
      return {};
    case "sb/focus":
      recheck(b);
      return {};
    case "sb/pick": {
      if (params.kind !== "file" && params.kind !== "folder") throw new CallError('pick a "file" or a "folder"', "invalid_argument", 0);
      return pick(params.kind, String(params.start || ""));
    }
    case "sb/keep":
      keep.set(prefix + String(params.key), params.drop ? undefined : params.value);
      return {};
    default:
      throw new CallError(`the shell has no method ${method}`, "not_found", 0);
  }
}
