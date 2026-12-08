// Pages: a plugin's page runs in a frame of its own, at /<plugin>/<page> (docs/WEB_PLAN.md, "How a page is boxed").
// The shell asks for a key to the page's files, reads its index.html, puts sb.js and a <base> at the page's folder
// in front, and hands it to /shell/frame.html, a sandbox with no origin and no network. Everything the page does
// outside itself comes here as a message, and the shell does it: sb.call reaches only the page's own plugin.
//
// A page may open another page as a popup (sb.panel("/plugin/page")). The shell draws it, in a frame of its own
// beside the page's, never inside it: every frame talks to the shell alone, and is its own plugin. A popup's frame
// is kept after it closes (the last few), hidden but on screen, so opening it again is instant and finds it as it
// was left.
//
// Keeping a page in step: when its plugin is used (event "used": another tab or device wrote something, the agent
// called it, it reloaded) or the stream lost touch and caught up (a snapshot), the shell tells the page
// (sb.on("changed")), at most once a second. A page that never starts, or whose plugin stops, is covered with a
// note saying so; the page comes back by itself when its plugin runs again.

import { call, frameKey, pageCall, pageError, pageStamp, pageUrl, pages, CallError } from "./api.js";
import { crumbs } from "./bar.js";
import { h } from "./dom.js";
import * as events from "./events.js";
import * as keep from "./keep.js";
import { toast } from "./notices.js";
import { pick } from "./picker.js";
import { go, mark } from "./router.js";
import { toggle } from "./commands.js";
import * as scheme from "./scheme.js";
import * as streams from "./streams.js";

const MAX_PENDING = 64;               // calls one frame may have waiting at once
const MAX_STREAMS = 8;                // streams one frame may read at once
const KEEP_PANELS = 3;                // popup frames kept alive after they close
const CHANGE_GAP = 1000;              // ms between two "changed" told to one page: a page whose reads write (a loop)
                                      // reads once a second, not without end
const MAX_ADDRESS = 2000;             // characters in a page's query string (sb.go)
const MAX_KEEP = 256 * 1024;          // characters one page may keep on this device (sb.keep), keys and values
const MAX_CRUMBS = 8;                 // a page's own breadcrumbs (sb.crumbs), after its title
const MAX_ERRORS = 5;                 // a page's errors written to the log; the rest are dropped
const NAME = /^[A-Za-z0-9_-][A-Za-z0-9._-]*$/;      // a plugin's or a page's name, as the server checks it
const START_WAIT = 10000;             // ms a page has to start (its sb.js to say hello) before it is covered
const SWAP_WAIT = 1500;               // ms what was on screen stays while the next page loads and draws; after that
                                      // the next is shown as far as it got ("Loading...", or its frame)
const AHEAD_LIFE = 10000;             // ms a page read ahead (the pointer on its link) is kept for its click
export const SHORT = { "/settings": ["http", "settings"] };    // short addresses for the http plugin's own pages

// A box is one live frame: {where: "page" | "panel", plugin, page, search, frame, html, title, sent, pending, stamp,
// updated (its "was updated" toast), started (its page said hello), addressed (it follows its own address), crumbs
// (its own breadcrumbs: [{label, search}], search null for no link), cover and covered ("start" or "stopped"), the
// "changed" not yet told (reason, timer, toldAt), errors, and for a panel: path, waiters (who awaits its closing),
// asked (when opened), ready (ms from asking to the page's sb.ready, the first time)}.
const boxes = new Set();
let current = null;                   // the page's box
const panels = new Map();             // path -> a popup's box, the most recently used last
let shown = null;                     // the popup on screen
let layer, sheet, heading, body;      // the popup's place, made once
let waiting = null;                   // the page asked for while its plugin is not running: {app, plugin, page, search}
let leaving = null;                   // the page before the one coming, on screen until that one has drawn
const ahead = new Map();              // "plugin/page" -> {at, read}: its key and index.html, read ahead (readAhead)

// Something the shell draws over a popup (a dialog, the picker, the command bar): Escape is its, not the popup's.
const covered = () => !document.getElementById("dialog-layer").hidden || Boolean(document.querySelector(".picker, .cmd-layer"));

export function start() {
  addEventListener("message", heard);
  events.on("page_changed", (event) => {
    ahead.clear();
    for (const box of boxes) if (event.plugin === box.plugin && (!event.page || event.page === box.page)) recheck(box);
  });
  events.on("used", (event) => {
    for (const box of boxes) if (event.plugin === box.plugin) changed(box, "used");
  });
  events.on("snapshot", () => {
    for (const box of boxes) changed(box, "resync");
    running();
  });
  events.on("pages", () => {
    ahead.clear();
    running();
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
      h("button", { type: "button", class: "sb-ghost popup-x", "aria-label": "Close", title: "Close", onclick: closePanel }, "×")),
    body);
  layer = h("div", { class: "popup-layer", onclick: (event) => { if (event.target === layer) closePanel(); } }, sheet);
  layer.inert = true;                  // shut: nothing in it takes the keyboard (a kept frame stays drawn, unseen)
  document.body.append(layer);
  addEventListener("keydown", (event) => {      // not when the key was used already (a page's field, the command bar)
    if (event.key === "Escape" && shown && !event.defaultPrevented && !covered()) closePanel();
  });
}

// --- loading a page into a frame ---------------------------------------------------------------------

function box(where, plugin, page, search) {
  return { where, plugin, page, search, frame: null, html: "", title: page, sent: false, pending: 0, stamp: "",
    updated: null, started: false, crumbs: [], cover: null, covered: "", reason: "", timer: 0, toldAt: 0, errors: 0,
    streams: new Map() };              // the page's name for a stream it reads -> its member here ("" while opening)
}

// Its key, its index.html made ready, and the frame that will run it (not yet placed). Throws what went wrong.
async function fill(b) {
  const { key, html } = await read(b.plugin, b.page);
  const title = /<title[^>]*>([^<]*)<\/title>/i.exec(html);
  b.stamp = key.stamp;
  b.title = (title && title[1].trim()) || b.page;
  b.html = prepare(html, key.base);
  // Unseen ("unready") until frame.html says it is there: before that the frame is an empty document with no scheme,
  // which a browser paints white over a dark shell.
  b.frame = h("iframe", { class: `${b.where === "page" ? "page-frame" : "popup-frame"} unready`, src: `/shell/frame.html#${scheme.resolved()}`,
    sandbox: "allow-scripts allow-forms allow-downloads", title: b.title });
  boxes.add(b);
  b.startTimer = setTimeout(() => {
    if (!b.started && boxes.has(b)) {
      cover(b, "This page did not start", "Its scripts never reached Second Brain. Reloading it may help; if not, "
        + "the diagnostic page (/http/diagnostic) shows where it stops.", "start");
    }
  }, START_WAIT);
}

function drop(b) {
  if (!b) return;
  boxes.delete(b);
  clearTimeout(b.startTimer);
  clearTimeout(b.swapTimer);
  clearTimeout(b.timer);
  for (const member of b.streams.values()) if (member) streams.close(member);
  b.streams.clear();
  if (b.updated) b.updated.remove();
  if (b.cover) b.cover.remove();
  if (b.frame) b.frame.remove();
}

// Load the box's page again, from its files: a page in place, a popup reopened if it was open.
function reload(b) {
  if (b.where === "page") return show(b.app, b.plugin, b.page, b.search);
  const waiters = b.waiters || [];
  const path = `/${b.plugin}/${b.page}${b.search}`;          // where sb.go left it
  const open = b === shown;
  b.waiters = [];
  if (open) {
    shown = null;
    layer.classList.remove("open");
  }
  panels.delete(b.path);
  drop(b);
  if (open) openPanel(path, waiters).catch(() => {});
}

// A page's key and its index.html: {key, html}. What was read ahead is taken, once, if it is recent and worked.
async function read(plugin, page) {
  const id = `${plugin}/${page}`;
  const early = ahead.get(id);
  ahead.delete(id);
  if (early && performance.now() - early.at < AHEAD_LIFE) {
    try {
      return await early.read;
    } catch {
      // read again, now: what failed then (its plugin was off, say) may work now
    }
  }
  const key = await frameKey(plugin, page);
  const reply = await fetch(key.base + "index.html", { cache: "no-store" });
  if (!reply.ok) throw new CallError(`the page could not be read (${reply.status})`, "error", reply.status);
  return { key, html: await reply.text() };
}

// The pointer is on its way to a link to this page: its files are read now, and kept a moment for the click. Through
// the proxy that is most of a page's opening time, done before the press.
export function readAhead(plugin, page) {
  const id = `${plugin}/${page}`;
  const early = ahead.get(id);
  if (early && performance.now() - early.at < AHEAD_LIFE) return;
  if (current && current.plugin === plugin && current.page === page) return;
  const reading = read(plugin, page);
  reading.catch(() => {});
  ahead.set(id, { at: performance.now(), read: reading });
}

// sb.js and the page's folder first in its <head>, then the kit's tokens and base sheet, so the page's own styles
// come after them (and win: the kit's are in cascade layers, docs/HTTP.md "The kit"), and the kit's font, fetched
// at once rather than once tokens.css has come (a frame caches nothing). The scheme is filled in as the
// page is sent (sent()). Before them all, the scheme in use as a <meta>: until tokens.css arrives the page would
// otherwise have none, and be painted white over a dark shell. Any color-scheme in CSS, the kit's included, wins.
// At the very end, the kit's modules to fetch at once (below): after the page's own scripts, which go first.
function prepare(html, base) {
  const head = `<meta name="color-scheme" content="${THEME_MARK}">`
    + `<base href="${base}"><script src="/shell/sb.js" data-scheme="${SCHEME_MARK}"></script>`
    + `<link rel="stylesheet" href="/kit/v1/tokens.css"><link rel="stylesheet" href="/kit/v1/base.css">`
    + `<link rel="preload" href="/kit/v1/fonts/jetbrains-mono-400.woff2" as="font" type="font/woff2" crossorigin>`;
  const preload = KIT_MODULES.map((m) => `<link rel="modulepreload" href="/kit/v1/${m}">`).join("");
  const open = /<head(\s[^>]*)?>/i.exec(html);
  if (open) return html.slice(0, open.index + open[0].length) + head + html.slice(open.index + open[0].length) + preload;
  const doctype = /^\s*<!doctype[^>]*>/i.exec(html);
  return (doctype ? doctype[0] + head + html.slice(doctype[0].length) : "<!DOCTYPE html>" + head + html) + preload;
}

// The kit's modules, fetched by every page at once, side by side (modulepreload). A frame caches nothing (its origin
// is opaque) and a module's imports are found only once it has arrived, so otherwise each level of imports
// (ui.js, then preact.js, ...) is another round trip; through a proxy that is most of a page's opening time.
const KIT_MODULES = ["ui.js", "preact.js", "icons.js", "markdown.js", "code.js", "file.js", "dom.js", "form.js"];
const SCHEME_MARK = "sb-scheme-here";
const THEME_MARK = "sb-theme-here";

// The page as it is sent to its frame: with the scheme chosen now, which may have changed since it was read.
function sent(b) {
  return b.html.replace(THEME_MARK, scheme.resolved()).replace(SCHEME_MARK, scheme.choice());
}

// Every started page is told when the scheme in use changes (sb.js sets it; sb.on("scheme") hears it).
scheme.onChange(() => {
  for (const b of boxes) if (b.started) post(b, "sb/event", { type: "scheme", scheme: scheme.choice(), theme: scheme.resolved() });
});

// --- the page --------------------------------------------------------------------------------------

export async function show(app, plugin, page, search) {
  const b = current;
  waiting = null;
  if (b && b.plugin === plugin && b.page === page && b.search === search && b.started && !b.covered) {
    closePanel();                        // already here (its own breadcrumb): nothing is reloaded, nothing typed lost
    return;
  }
  if (b && b.plugin === plugin && b.page === page && b.search !== search && b.addressed && b.started && !b.covered) {
    closePanel();                        // the page follows its own address (sb.on("address")): told, not reloaded
    b.search = search;
    post(b, "sb/event", { type: "address", search });
    return;
  }
  closePanel();
  gone();
  // What is on screen stays there, untouchable, until the new page has drawn (arrived()): a page that has started,
  // or what the shell drew itself (Home). A page still loading, or covered, goes now.
  const before = b && b.started && !b.covered ? b : null;
  const stays = Boolean(before) || (!b && app.childElementCount > 0);
  if (before) {
    leaving = before;
    before.frame.inert = true;
    before.frame.classList.add("leaving");
  } else {
    drop(b);
  }
  const mine = box("page", plugin, page, search);
  mine.app = app;
  current = mine;
  where(mine);
  mine.holder = h("div", { class: "page-holder" }, stays ? null : h("p", { class: "sb-muted" }, "Loading..."));
  if (stays) {
    mine.arriving = true;
    mine.swapTimer = setTimeout(() => arrived(mine), SWAP_WAIT);
    document.body.classList.add("arriving");
    app.append(mine.holder);
  } else {
    document.body.classList.add("framed");
    app.replaceChildren(mine.holder);
  }
  try {
    await fill(mine);
  } catch (error) {
    if (current !== mine) return;
    close();
    if (error.code === "not_running") return notRunning(app, plugin, page, search, error);
    app.replaceChildren(
      h("h1", {}, error.status === 404 ? "No page here" : "This page is not available"),
      h("p", { class: "sb-problem" }, error.message),
      h("p", {}, h("a", { href: "/" }, "Home")));
    return;
  }
  if (current !== mine) return drop(mine);
  document.title = `${mine.title} - Second Brain`;
  where(mine);
  if (mine.arriving) mine.frame.classList.add("arriving");
  mine.holder.replaceChildren(mine.frame);
}

// The page coming has drawn (or did not start, and its cover says so): it replaces what was on screen.
function arrived(b) {
  if (!b.arriving) return;
  b.arriving = false;
  clearTimeout(b.swapTimer);
  if (b !== current) return;
  if (b.frame) b.frame.classList.remove("arriving");
  else b.holder.replaceChildren(h("p", { class: "sb-muted" }, "Loading..."));
  document.body.classList.add("framed");
  for (const node of [...b.app.childNodes]) if (node !== b.holder) node.remove();   // never the holder: a frame
  gone();                                                                           // taken out and put back reloads
}

// What was on screen before the page coming: gone now.
function gone() {
  document.body.classList.remove("arriving");
  if (leaving) drop(leaving);
  leaving = null;
}

// The bar's breadcrumbs for the page on screen: Home > its title > its own. Only places one can go: a plugin is not
// a page, so it is not one of them.
function where(b) {
  if (b !== current) return;
  const path = address(b.plugin, b.page);
  crumbs([{ label: "Home", href: "/" }, { label: b.title, href: path },
    ...b.crumbs.map((c) => ({ label: c.label, href: c.search === null ? "" : path + c.search }))]);
}

// A page's own address: its short one, "/<plugin>" for a page named index, else "/<plugin>/<page>".
function address(plugin, page) {
  return Object.keys(SHORT).find((k) => SHORT[k][0] === plugin && SHORT[k][1] === page)
    || (page === "index" ? `/${plugin}` : `/${plugin}/${page}`);
}

// A page's query string ("?c=5", "" for none), as the address bar spells it; throws if it cannot be one.
function query(search) {
  search = String(search || "");
  if (search && !search.startsWith("?")) {
    throw new CallError(`${search} is not a query string: give one like "?c=5" ("" for none)`, "invalid_argument", 0);
  }
  if (search.length > MAX_ADDRESS) throw new CallError(`an address is at most ${MAX_ADDRESS} characters`, "invalid_argument", 0);
  const url = new URL(search || "?", location.origin);
  if (url.searchParams.has("token")) throw new CallError("a page's address cannot carry a token", "invalid_argument", 0);
  return url.search;
}

// The shell draws something else: no page is on screen.
export function close() {
  waiting = null;
  closePanel();
  gone();
  drop(current);
  current = null;
  document.body.classList.remove("framed");
  document.title = "Second Brain";
}

// A page whose plugin is not running: why, a way to turn it on (the kernel asks the person), and the page itself
// as soon as the plugin runs (running(), on the "pages" event).
function notRunning(app, plugin, page, search, error) {
  waiting = { app, plugin, page, search };
  const why = error.message.replace(/^the plugin '[^']*' is not running: /, "").replace(/;\s*plugins\.enable turns it on\.?$/, "").replace(/\.$/, "");
  const problem = h("p", { class: "sb-problem", role: "alert" });
  const on = h("button", {
    type: "button", onclick: async () => {
      on.disabled = true;
      problem.textContent = "";
      try {
        await call("plugins", "enable", { name: plugin });
      } catch (failure) {
        problem.textContent = failure.message;
      }
      on.disabled = false;
    },
  }, "Turn it on");
  app.replaceChildren(
    h("h1", {}, `${plugin} is not running`),
    h("p", {}, `${why.charAt(0).toUpperCase()}${why.slice(1)}. The page opens here when it runs.`),
    h("div", { class: "frame-cover-actions" }, on, h("button", { type: "button", class: "sb-secondary", onclick: () => go("/") }, "Home")),
    problem);
}

// --- popups ----------------------------------------------------------------------------------------

// Open the page at 'path' ("/plugin/page", "/settings") as a popup; resolves when it closes, with {ready}: the ms
// from asking to its page's sb.ready, or null if its frame was kept from before (instant).
async function openPanel(path, waiters = []) {
  const url = new URL(path, location.origin);
  let parts = SHORT[url.pathname] || url.pathname.split("/").filter(Boolean).map(decodeURIComponent);
  if (parts.length === 1) parts = [parts[0], "index"];
  if (parts.length !== 2 || !parts.every((p) => NAME.test(p))) {
    throw new CallError('that is not a page: give "/plugin/page" or "/plugin"', "invalid_argument", 0);
  }
  const id = `/${parts[0]}/${parts[1]}${url.search}`;
  let b = panels.get(id);
  if (b) {
    panels.delete(id);                   // the most recently used goes last
    changed(b, "shown");                 // kept while closed: what it shows may be old (a count, a list)
  } else {
    b = box("panel", parts[0], parts[1], url.search);
    b.path = id;
    b.asked = performance.now();
    try {
      await fill(b);
    } catch (error) {
      toast(`/${parts[0]}/${parts[1]}: ${error.message}`, "error");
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
  for (const o of panels.values()) {
    o.frame.classList.toggle("shown", o === b);
    o.frame.inert = o !== b;             // a kept popup that is not open takes no keys
  }
  heading.textContent = b.title;
  sheet.setAttribute("aria-label", b.title);
  layer.inert = false;
  layer.classList.add("open");
  b.frame.focus();
  return new Promise((resolve) => b.waiters.push(resolve));
}

function closePanel() {
  const b = shown;
  if (!b) return;
  shown = null;
  const had = layer.contains(document.activeElement);
  layer.classList.remove("open");
  layer.inert = true;
  b.frame.classList.remove("shown");
  b.frame.inert = true;
  if (had) {                             // the keys go back to the page under it, not into the popup, now unseen
    if (current && current.frame) current.frame.focus();
    else document.activeElement.blur();
  }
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
    label: "Reload", run: () => reload(b),
  }]);
}

// --- keeping pages in step ----------------------------------------------------------------------------

// Tell the page what it shows may have changed; at most once every CHANGE_GAP, the last reason ("resync" first).
function changed(b, reason) {
  if (!b.started) return;                // not started yet: it reads afresh anyway
  b.reason = b.reason === "resync" ? "resync" : reason;
  if (b.timer) return;
  b.timer = setTimeout(() => {
    b.timer = 0;
    if (!boxes.has(b) || !b.frame.contentWindow) return;
    b.toldAt = performance.now();
    const told = b.reason;
    b.reason = "";
    post(b, "sb/event", { type: "changed", reason: told });
  }, Math.max(0, b.toldAt + CHANGE_GAP - performance.now()));
}

// One question to the person at a time from a page (the picker, "open this link?"): another while one is up is refused.
async function once(b, ask) {
  if (b.asking) throw new CallError("the person is already being asked something for this page", "busy", 0);
  b.asking = true;
  try {
    return await ask();
  } finally {
    b.asking = false;
  }
}

function post(b, method, params) {
  if (boxes.has(b) && b.frame.contentWindow) b.frame.contentWindow.postMessage({ jsonrpc: "2.0", method, params }, "*");
}

// After plugins changed: cover a page whose plugin stopped (or whose page is gone), and bring one back that runs
// again. A kept popup that is not open is simply let go.
async function running() {
  if (!boxes.size && !waiting) return;
  let listed;
  try {
    listed = await pages();
  } catch {
    return;
  }
  const w = waiting;
  if (w && listed.some((p) => p.plugin === w.plugin && p.page === w.page && p.running)) show(w.app, w.plugin, w.page, w.search);
  for (const b of [...boxes]) {
    if (!boxes.has(b)) continue;
    const entry = listed.find((p) => p.plugin === b.plugin && p.page === b.page);
    if (entry && entry.running) {
      if (b.covered === "stopped") reload(b);
    } else if (b.where === "panel" && b !== shown) {
      panels.delete(b.path);
      drop(b);
    } else if (b.covered !== "stopped") {
      cover(b, entry ? `${b.plugin} is not running` : "This page is gone", entry
        ? `${entry.error || `The plugin '${b.plugin}' is ${entry.state}.`} The page comes back here when it runs again.`
        : `The plugin '${b.plugin}' has no page '${b.page}' any more.`, "stopped");
    }
  }
}

// A note over the box's frame, in its place, with what can be done.
function cover(b, title, text, why) {
  if (b.cover) b.cover.remove();
  b.covered = why;
  const actions = [h("button", { type: "button", onclick: () => reload(b) }, "Reload")];
  actions.push(b.where === "page"
    ? h("button", { type: "button", class: "sb-secondary", onclick: () => go("/") }, "Home")
    : h("button", { type: "button", class: "sb-secondary", onclick: closePanel }, "Close"));
  b.cover = h("div", { class: `frame-cover ${b.where}`, role: "alert" },
    h("h2", {}, title), h("p", {}, text), h("div", { class: "frame-cover-actions" }, actions));
  b.frame.after(b.cover);
  arrived(b);                            // a page that did not start, or stopped: said at once
}

function uncover(b) {
  if (b.cover) b.cover.remove();
  b.cover = null;
  b.covered = "";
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
      b.frame.classList.remove("unready");              // drawn in the shell's scheme now (frame.html's #light/#dark)
      event.source.postMessage({ type: "sb/page", html: sent(b) }, "*");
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
      b.started = true;
      clearTimeout(b.startTimer);
      if (b.covered === "start") uncover(b);
      const kept = {};
      for (const key of keep.keys(prefix)) kept[key.slice(prefix.length)] = keep.get(key);
      return {
        url: { path: `/${b.plugin}/${b.page}`, search: b.search },
        displayMode: b.where === "panel" ? "popup" : "page",
        theme: scheme.resolved(),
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
    case "sb/url":
      return { url: (await pageUrl(b.plugin, b.page, String(params.name), params.arguments || {})).url };
    case "ui/open-link": {
      const url = String(params.url || "");
      if (/^\/(?!\/)/.test(url) && !/^\/api(\/|\?|#|$)/.test(url)) {
        closePanel();
        go(url);
      } else if (/^https?:\/\//i.test(url)) {
        await once(b, () => {                 // one question at a time: a page cannot stack them
          if (confirm(`Open ${url} in a new tab?`)) window.open(url, "_blank", "noopener,noreferrer");
        });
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
      if (params.key === "Escape" && b === shown && !covered()) closePanel();
      if (params.key === "command-bar") toggle();
      return {};
    case "sb/drawn":                     // its first frame is drawn (sb.js): it replaces what was on screen
      arrived(b);
      return {};
    case "sb/focus":
      recheck(b);
      return {};
    case "sb/error": {
      if (++b.errors > MAX_ERRORS) return {};          // sb.js stops at 5 too; a page posting its own is cut here
      const message = String(params.message || "an error").slice(0, 500);
      console.warn(`/${b.plugin}/${b.page}:`, message);
      pageError(b.plugin, b.page, message).catch(() => {});
      if (b.errors === 1) toast(`${b.title}: ${message}`, "error", [{ label: "Reload", run: () => reload(b) }]);
      return {};
    }
    case "sb/stream": {
      const name = String(params.stream || "");
      if (!name || b.streams.has(name)) throw new CallError("give each stream a name of its own", "invalid_argument", 0);
      if (b.streams.size >= MAX_STREAMS) throw new CallError(`more than ${MAX_STREAMS} streams are open`, "too_many", 0);
      b.streams.set(name, "");
      const post = (method, more) => {
        if (boxes.has(b) && b.frame.contentWindow) {
          b.frame.contentWindow.postMessage({ jsonrpc: "2.0", method, params: { stream: name, ...more } }, "*");
        }
      };
      let member;
      try {
        member = await streams.open(b.plugin, String(params.name), params.arguments || {}, {
          items: (items) => post("sb/stream-items", { items }),
          end: (error) => {
            b.streams.delete(name);
            post("sb/stream-end", { error });
          },
        });
      } catch (error) {
        b.streams.delete(name);
        throw error;
      }
      if (!boxes.has(b) || b.streams.get(name) !== "") {   // the page went, or stopped reading before it began
        streams.close(member);
        b.streams.delete(name);
      } else {
        b.streams.set(name, member);
      }
      return {};
    }
    case "sb/stream-close": {
      const member = b.streams.get(String(params.stream || ""));
      if (member) streams.close(member);
      if (member !== undefined) b.streams.set(String(params.stream), "closed");
      if (member) b.streams.delete(String(params.stream));
      return {};
    }
    case "sb/go": {
      // The page's own address: the query string after its path, so a reload, back and forward, and a link copied
      // from the address bar come back to what it shows. A popup has no address bar: it is only remembered.
      const search = query(params.search);
      b.search = search;
      if (b === current) mark(location.pathname + search, Boolean(params.replace));
      return {};
    }
    case "sb/crumbs": {
      // The page's own levels after its title (a conversation's name, a folder): the last is where the person is.
      const list = Array.isArray(params.crumbs) ? params.crumbs : [];
      if (list.length > MAX_CRUMBS) throw new CallError(`a page has at most ${MAX_CRUMBS} crumbs of its own`, "too_many", 0);
      b.crumbs = list.map((c) => {
        const label = String((c && typeof c === "object" ? c.label : c) ?? "").trim().slice(0, 100);
        if (!label) throw new CallError('a crumb is a label, or {label, search: "?c=5"}', "invalid_argument", 0);
        return { label, search: c && typeof c === "object" && c.search != null ? query(c.search) : null };
      });
      where(b);
      return {};
    }
    case "sb/listen":
      if (params.type === "address") b.addressed = !params.off;
      return {};
    case "sb/pick": {
      if (params.kind !== "file" && params.kind !== "folder") throw new CallError('pick a "file" or a "folder"', "invalid_argument", 0);
      return once(b, () => pick(params.kind, String(params.start || "")));
    }
    case "sb/keep": {
      const key = prefix + String(params.key);
      if (!params.drop) {
        let size = key.length + JSON.stringify(params.value ?? null).length;
        for (const k of keep.keys(prefix)) if (k !== key) size += k.length + JSON.stringify(keep.get(k) ?? null).length;
        if (size > MAX_KEEP) {                // the device's storage is shared with the shell's own drafts and token
          if (!b.overKept) pageError(b.plugin, b.page, `sb.keep: over ${MAX_KEEP} characters kept; '${params.key}' was not`).catch(() => {});
          b.overKept = true;
          return {};
        }
      }
      keep.set(key, params.drop ? undefined : params.value);
      return {};
    }
    default:
      throw new CallError(`the shell has no method ${method}`, "not_found", 0);
  }
}
