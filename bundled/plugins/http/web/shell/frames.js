// Pages: a plugin's page runs in a frame of its own, at /<plugin>/<page> (docs/HTTP.md, §5 "How a page is boxed").
// The shell asks for the page in one request (its key, its index.html and its own modules), puts sb.js and a <base>
// at the page's folder in front, and hands it to /shell/frame.html, a sandbox with no origin and no network.
// Everything the page does outside itself comes here as a message, and the shell does it: sb.call reaches only the
// page's own plugin.
//
// A page may open another page as a popup (sb.panel("/plugin/page")). The shell draws it, in a frame of its own
// beside the page's, never inside it: every frame talks to the shell alone, and is its own plugin.
//
// Pages stay loaded. Every frame, a page's or a popup's, is a box in one pool: the person's favorites (up to 4,
// starred on Home) are loaded at start and kept, and so are the last KEEP others they left, hidden, so going back
// to one is instant and finds it as it was left, its streams still open. A frame is never moved once placed (one
// taken out of the document and put back reloads): pages' frames live in #pages, popups' in the popup, and only
// which one is seen changes (paint()). Going to a page not loaded yet, what was on screen stays until the new page
// has drawn.
//
// Keeping a page in step: when its plugin is used (event "used": another tab or device wrote something, the agent
// called it, it reloaded) or the stream lost touch and caught up (a snapshot), the shell tells the page
// (sb.on("changed")), at most once a second; a hidden one is told once, when it is seen again. A page that never
// starts, or whose plugin stops, is covered with a note saying so; the page comes back by itself when its plugin
// runs again.

import { call, openPage, pageCall, pageError, pageStamp, pageUrl, web, CallError } from "./api.js";
import { crumbs } from "./bar.js";
import { fiber } from "./drawings.js";
import { h } from "./dom.js";
import * as events from "./events.js";
import * as keep from "./keep.js";
import * as pages from "./pages.js";
import { note, settle, toast } from "./notices.js";
import { pick } from "./picker.js";
import { record, steer } from "./recorder.js";
import { go, mark } from "./router.js";
import { scene } from "./scenes.js";
import { toggle } from "./commands.js";
import * as scheme from "./scheme.js";
import * as sockets from "./sockets.js";
import * as streams from "./streams.js";

const MAX_PENDING = 64;               // calls one frame may have waiting at once
const MAX_STREAMS = 8;                // streams one frame may read at once
const MAX_SOCKETS = 4;                // sockets one frame may have open at once
const KEEP = 3;                       // frames kept loaded besides the favorites and what is on screen
const CHANGE_GAP = 1000;              // ms between two "changed" told to one page: a page whose reads write (a loop)
                                      // reads once a second, not without end
const MAX_ADDRESS = 2000;             // characters in a page's query string (sb.go)
const MAX_KEEP = 256 * 1024;          // characters one page may keep on this device (sb.keep), keys and values
const MAX_CRUMBS = 8;                 // a page's own breadcrumbs (sb.crumbs), after its title
const DEFAULT_RECORD = 300;           // seconds sb.record records at most, unless the page says
const MAX_RECORD = 600;               // ...and at most what it may say: ten minutes of speech is about 5 MB
const MAX_ERRORS = 5;                 // a page's errors written to the log; the rest are dropped
const NAME = /^[A-Za-z0-9_-][A-Za-z0-9._-]*$/;      // a plugin's or a page's name, as the server checks it
const START_WAIT = 10000;             // ms a page has to start (its sb.js to say hello) before it is covered
const ALIVE_GAP = 3000;               // ms between asks of a page in sight whether its scripts still run (watch())
const HANG_WAIT = 10000;              // ms a page in sight may leave that unanswered before it is covered
const SWAP_WAIT = 1500;               // ms what was on screen stays while the next page loads and draws; after that
                                      // the next is shown as far as it got
const CHECK_LIFE = 3000;              // ms the answer to "did this page's files change?" stands (the pointer on a link asks,
                                      // then the click)
const AHEAD_LIFE = 10000;             // ms a page read ahead (the pointer on its link) is kept for its click
const LARGE = /<meta\s+name=["']sb-popup["']\s+content=["']large["']/i;   // a page that wants a popup the size of the
                                      // screen (a browser, a map) says so in its index.html
export const SHORT = { "/settings": ["http", "settings"] };    // short addresses for the http plugin's own pages

// A box is one live frame: {where: "page" | "panel", key (its place in the pool: "plugin/page" for a page,
// "/plugin/page?search" for a popup), plugin, page, search, frame, html, title, sent, pending, stamp, started (its
// page said hello), check (the last look at its files: {at, answer}), told (the stamp the person was told of, while it is
// on screen), addressed (it follows its own address), crumbs (its own breadcrumbs: [{label, search}], search
// null for no link), cover and covered ("start" or "stopped"), the "changed" not yet told (reason, timer, toldAt),
// stale (something changed while it was hidden), errors, filling (its page being read), old (the box it replaces,
// on screen until it has drawn), and for a panel: waiters (who awaits its closing), asked (when opened), ready (ms
// from asking to the page's sb.ready, the first time)}.
const boxes = new Set();              // every box, the pool's and one being replaced
const pool = new Map();               // key -> box, the least recently used first
let titles = new Map();               // "plugin/page" -> its title, a page whose plugin is off included (sync())
let favorites = new Set();            // "plugin/page" of the person's favorites that run: loaded at start, kept
let current = null;                   // the page's box the address names; null for the shell's own view (Home)
let onScreen = null;                  // the page's box on screen; null while #app is (Home, a "not found")
let arriving = null;                  // the page's box coming, drawn unseen until it has drawn (swap())
let swapTimer = 0;
let shown = null;                     // the popup on screen
let layer, sheet, heading, body;      // the popup's place, made once
let waiting = null;                   // the page asked for while its plugin is not running: {plugin, page, search, heard(entry): it was read again}
let tried = new Set();                // favorites that would not load since the pages were last read
let warming = false;                  // a favorite is being loaded (warm())
const ahead = new Map();              // "plugin/page" -> {at, read}: the page, read ahead (readAhead)
const app = document.getElementById("app");          // the shell's own views
const place = document.getElementById("pages");      // where pages' frames live

// Something the shell draws over a popup (a dialog, the picker, the command bar): Escape is its, not the popup's.
const covered = () => !document.getElementById("dialog-layer").hidden || Boolean(document.querySelector(".picker, .cmd-layer"));
const seen = (b) => b === onScreen || b === shown;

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
  });
  events.on("pages", () => ahead.clear());
  // An edit made outside Second Brain (VS Code) is not heard: look at the files of what is on screen when the person
  // comes back from another window or tab. Clicking back into a page focuses its frame, not the shell: sb.js says
  // so ("sb/focus").
  const again = () => [onScreen, shown].forEach((box) => box && recheck(box));
  addEventListener("focus", again);
  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "visible") again();
  });
  heading = h("h2", { class: "popup-title sb-title" });
  body = h("div", { class: "popup-body" });
  sheet = h("div", { class: "popup", role: "dialog", "aria-modal": "true" },
    h("div", { class: "popup-head" }, heading,
      h("button", { type: "button", class: "sb-ghost popup-x", "aria-label": "Close", title: "Close", onclick: closePanel }, "×")),
    body);
  // Clicking the title or its empty space must not take typing away from a field in the popup.
  heading.parentElement.addEventListener("mousedown", (event) => {
    if (!event.target.closest("button")) event.preventDefault();
  });
  setInterval(watch, ALIVE_GAP);
  layer = h("div", { class: "popup-layer", onclick: (event) => { if (event.target === layer) closePanel(); } }, sheet);
  layer.inert = true;                  // shut: nothing in it takes the keyboard (a kept frame stays drawn, unseen)
  document.body.append(layer);
  addEventListener("keydown", (event) => {      // not when the key was used already (a page's field, the command bar)
    if (event.key === "Escape" && shown && !event.defaultPrevented && !covered()) closePanel();
  });
  pages.follow(sync);                  // the favorites, loaded once what is on screen has drawn
}

// --- the pool --------------------------------------------------------------------------------------

function box(where, plugin, page, search) {
  const b = { where, key: where === "page" ? `${plugin}/${page}` : `/${plugin}/${page}${search}`, plugin, page, search,
    frame: null, html: "", title: titles.get(`${plugin}/${page}`) || page, sent: false, pending: 0, stamp: "", started: false, crumbs: [], cover: null,
    covered: "", reason: "", timer: 0, toldAt: 0, stale: false, errors: 0, filling: null, old: null,
    streams: new Map(),                // the page's name for a stream it reads -> its member here ("" while opening)
    sockets: new Map() };              // the page's name for a socket -> {send, close} here (null while opening)
  boxes.add(b);
  pool.set(b.key, b);
  return b;
}

// The most recently used goes last in the pool.
function touch(b) {
  if (pool.get(b.key) !== b) return;
  pool.delete(b.key);
  pool.set(b.key, b);
}

// Let go of the least recently used boxes past KEEP: never a favorite, nor what is on screen or coming.
function evict() {
  const spare = [...pool.values()].filter((b) => !(b.where === "page" && favorites.has(b.key))
    && b !== current && b !== onScreen && b !== arriving && b !== shown);
  for (const b of spare.slice(0, Math.max(0, spare.length - KEEP))) drop(b);
  for (const b of [...pool.values()]) if (b.told && !seen(b) && b !== current) drop(b);   // left: made afresh
}

function drop(b) {
  if (!b || !boxes.has(b)) return;
  boxes.delete(b);
  if (pool.get(b.key) === b) pool.delete(b.key);
  if (b.old) drop(b.old);
  if (b.told) settle(...updated(b));
  clearTimeout(b.startTimer);
  clearTimeout(b.timer);
  for (const member of b.streams.values()) if (member) streams.close(member);
  b.streams.clear();
  for (const s of b.sockets.values()) if (s) s.close();
  b.sockets.clear();
  if (b.cover) b.cover.remove();
  if (b.frame) b.frame.remove();
  if (b === onScreen) onScreen = null;
  if (b === arriving) arriving = null;
}

// Every frame as things stand: the page on screen and the popup open seen; the page coming drawn but unseen (opacity,
// not visibility: a browser may hold back drawing a frame it counts as hidden); the rest hidden, taking no keys. What
// was on screen stays untouchable while a page comes. #app is seen when no page is.
function paint() {
  for (const b of boxes) {
    if (!b.frame) continue;
    const on = seen(b);
    if (b.started && on !== b.wasSeen) post(b, "sb/event", { type: "seen", seen: on });   // sb.on("seen")
    b.wasSeen = on;
    b.frame.classList.toggle("shown", on);
    b.frame.classList.toggle("arriving", b === arriving);
    b.frame.inert = !on || (b === onScreen && Boolean(arriving));
    if (b.cover) b.cover.hidden = !on;
  }
  app.inert = Boolean(onScreen || arriving);
  document.body.classList.toggle("paged", Boolean(onScreen));
  document.body.classList.toggle("arriving", Boolean(arriving));
}

// --- loading a page into a frame ---------------------------------------------------------------------

// Its page read and made ready, and the frame that will run it, placed hidden. Throws what went wrong; false if the
// box was let go meanwhile.
function fill(b) {
  b.filling = b.filling || (async () => {
    const opened = await read(b.plugin, b.page);
    if (!boxes.has(b)) return false;
    b.stamp = opened.stamp;
    b.title = opened.title || b.page;
    b.html = prepare(opened.html, opened.base, opened.modules);
    // Unseen ("unready") until frame.html says it is there: before that the frame is an empty document with no
    // scheme, which a browser paints white over a dark shell. frame.html's address carries the shell's stamp, so the
    // browser keeps it (the server says it never changes at that address).
    b.frame = h("iframe", { class: `${b.where === "page" ? "page-frame" : "popup-frame"} unready`,
      src: `/shell/frame.html?w=${web}#${scheme.resolved()}`, sandbox: "allow-scripts allow-forms allow-downloads", title: b.title });
    b.frame.inert = true;
    (b.where === "page" ? place : body).append(b.frame);
    b.startTimer = setTimeout(() => {
      if (!b.started && boxes.has(b)) {
        cover(b, "This page did not start", "Its scripts never reached Second Brain. Reloading it may help; if not, "
          + "the diagnostic page (/http/diagnostic) shows where it stops.", "start");
      }
    }, START_WAIT);
    b.begun = new Promise((resolve) => { b.begin = resolve; });
    paint();
    return true;
  })();
  return b.filling;
}

// Load the box's page again, from its files, in its place: on screen, it stays until the fresh one has drawn; a popup
// is reopened if it was open; a hidden one is let go (made afresh when next asked for, or by warm()).
function reload(b) {
  if (b.where === "page" && (b === current || b === onScreen)) return load(b.plugin, b.page, b.search, b);
  const open = b === shown;
  const waiters = b.waiters || [];
  b.waiters = [];
  if (open) closePanel(false);
  drop(b);
  if (open) openPanel(`/${b.plugin}/${b.page}${b.search}`, waiters).catch(() => {});
  else warm();
}

// A page, made ready to run: {key, base, stamp, title, html, modules}. What was read ahead is taken, once, if it is
// recent and worked.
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
  return openPage(plugin, page);
}

// The pointer is on its way to a link to this page: it is read now, and kept a moment for the click. Through the
// proxy that is most of a page's opening time, done before the press. Of a page kept loaded, only whether its files are
// still the same.
export function readAhead(plugin, page) {
  const id = `${plugin}/${page}`;
  const early = ahead.get(id);
  if (early && performance.now() - early.at < AHEAD_LIFE) return;
  const kept = pool.get(id);
  if (kept && !kept.covered) {
    if (!seen(kept)) differs(kept);
    return;
  }
  const reading = read(plugin, page);
  reading.catch(() => {});
  ahead.set(id, { at: performance.now(), read: reading });
}

// sb.js and the page's folder first in its <head>, then the kit's tokens and base sheet, so the page's own styles
// come after them (and win: the kit's are in cascade layers, docs/HTTP.md "The kit"), and the kit's font, fetched
// at once rather than once tokens.css has come (a frame caches nothing). The scheme is filled in as the
// page is sent (sent()). Before them all, the scheme in use as a <meta>: until tokens.css arrives the page would
// otherwise have none, and be painted white over a dark shell. Any color-scheme in CSS, the kit's included, wins.
// At the very end, the page's own modules and the kit's, to fetch at once (below): after the page's own scripts,
// which go first.
function prepare(html, base, modules) {
  const head = `<meta name="color-scheme" content="${THEME_MARK}">`
    + `<base href="${base}"><script src="/shell/sb.js" data-scheme="${SCHEME_MARK}"></script>`
    + `<link rel="stylesheet" href="/kit/v1/tokens.css"><link rel="stylesheet" href="/kit/v1/base.css">`
    + `<link rel="preload" href="/kit/v1/fonts/jetbrains-mono-400.woff2" as="font" type="font/woff2" crossorigin>`;
  const preload = [...(modules || []).map((m) => base + m), ...KIT_MODULES.map((m) => `/kit/v1/${m}`)]
    .map((href) => `<link rel="modulepreload" href="${href}">`).join("");
  const open = /<head(\s[^>]*)?>/i.exec(html);
  if (open) return html.slice(0, open.index + open[0].length) + head + html.slice(open.index + open[0].length) + preload;
  const doctype = /^\s*<!doctype[^>]*>/i.exec(html);
  return (doctype ? doctype[0] + head + html.slice(doctype[0].length) : "<!DOCTYPE html>" + head + html) + preload;
}

// The modules every page fetches at once, side by side (modulepreload): its own (the server follows its imports) and
// the kit's. A frame caches nothing (its origin is opaque) and a module's imports are found only once it has arrived,
// so otherwise each level of imports (app.js, then chat.js, ui.js, then preact.js, ...) is another round trip;
// through a proxy that is most of a page's opening time.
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

// Put the page on screen: if it is kept loaded and started, as soon as its files are known to be the same (else it is
// made afresh, so the person never enters an old copy); if not, once it has drawn (swap()).
export function show(plugin, page, search) {
  waiting = null;
  closePanel();
  const b = pool.get(`${plugin}/${page}`);
  if (b && !b.covered && (b.search === search || (b.addressed && b.started))) {
    const here = b === onScreen;
    current = b;
    touch(b);
    if (b.search !== search) {           // the page follows its own address (sb.on("address")): told, not reloaded
      b.search = search;
      post(b, "sb/event", { type: "address", search });
    }
    where(b);
    if (b.started && (here || events.state() !== "online")) return arrived(b, true);
    swap(b);
    if (b.started) {
      differs(b).then((other) => {
        if (b !== current || !boxes.has(b)) return;
        if (!other) arrived(b);
        else if (b === onScreen) recheck(b);     // the answer took longer than SWAP_WAIT: the person is on it by now
        else load(plugin, page, b.search, b);
      });
    }
    return;
  }
  load(plugin, page, search, b);
}

// A new box for the page, on its way to the screen; 'old', the box it replaces, stays where it is until then.
async function load(plugin, page, search, old) {
  if (old) pool.delete(old.key);
  const mine = box("page", plugin, page, search);
  if (old && seen(old)) mine.old = old;
  else drop(old);
  current = mine;
  where(mine);
  if (!onScreen && !app.childElementCount) app.replaceChildren(h("p", { class: "sb-muted" }, "Loading..."));
  swap(mine);
  try {
    if (!await fill(mine)) return;
  } catch (error) {
    drop(mine);
    if (current !== mine) return;
    close();
    if (error.status === 401) return;    // the token form takes the screen (main.js)
    if (error.code === "not_running") return notRunning(plugin, page, search, error);
    if (error.status === 404) return notFound(error.message);
    app.replaceChildren(
      h("h1", {}, "This page is not available"),
      h("p", { class: "sb-problem" }, error.message),
      h("p", {}, h("a", { href: "/" }, "Home")));
    return;
  }
  if (current === mine) {
    document.title = `${mine.title} - Second Brain`;
    where(mine);
  }
  evict();
}

// What is on screen stays, untouchable, until the coming page has drawn (sb/drawn), is covered, or SWAP_WAIT passed.
function swap(b) {
  arriving = b;
  clearTimeout(swapTimer);
  swapTimer = setTimeout(() => arrived(b), SWAP_WAIT);
  paint();
}

// The page has drawn (or did not start, and its cover says so; or it was kept): on screen, in place of what was.
// at once: it was kept, and is shown now even if another was coming.
function arrived(b, now = false) {
  if (b !== arriving && !now) return;
  const rest = b.old && b.old.shownUntil ? b.old.shownUntil - performance.now() : 0;
  if (rest > 0 && b === current && !now) {     // the cover it comes in place of is still being mended
    clearTimeout(swapTimer);
    swapTimer = setTimeout(() => arrived(b), rest);
    return;
  }
  if (b === arriving || now) {
    clearTimeout(swapTimer);
    arriving = null;
  }
  if (b !== current || !boxes.has(b)) return paint();
  onScreen = b;
  if (b.old) {
    const old = b.old;
    b.old = null;
    drop(old);
  }
  document.title = `${b.title} - Second Brain`;
  paint();
  if (b.frame && !covered()) b.frame.focus({ preventScroll: true });   // the keys go where they were in it
  if (b.stale) {
    b.stale = false;
    changed(b, "shown");
  }
  evict();
  warm();
}

// The bar's breadcrumbs for the page on screen: Home > its title > its own. Only places one can go: a plugin is not
// a page, so it is not one of them. The last, where the person is, loads the page again when clicked.
function where(b) {
  if (b !== current) return;
  const path = address(b.plugin, b.page);
  crumbs([{ label: "Home", href: "/" }, { label: b.title, href: path },
    ...b.crumbs.map((c) => ({ label: c.label, href: c.search === null ? "" : path + c.search }))],
    { title: AGAIN, run: () => reload(b) });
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

// The shell draws something else in #app: no page is on screen. The pages stay loaded, hidden.
export function close() {
  waiting = null;
  closePanel();
  clearTimeout(swapTimer);
  current = onScreen = arriving = null;
  paint();
  document.title = "Second Brain";
  evict();
  warm();
}

// An address with nothing at it, and why: the kit's drawing of an empty place over it.
export function notFound(why) {
  document.title = "No page here - Second Brain";
  crumbs([{ label: "Home", href: "/" }, { label: "No page here" }]);
  app.replaceChildren(
    h("div", { class: "sb-nothing off-scene", "aria-hidden": "true" }),
    h("h1", {}, "No page here"),
    h("p", {}, `${why.charAt(0).toUpperCase()}${why.slice(1)}.`),
    h("div", { class: "frame-cover-actions" }, h("button", { type: "button", onclick: () => go("/") }, "Home")));
}

// A page whose plugin is not running: why, a way to turn it on (the kernel asks the person), and the page itself
// as soon as the plugin runs (sync()). It is called by its title, once the pages have been read. Over it is its plugin's
// cell, as on Home, which fills again when the plugin runs, while the page comes.
function notRunning(plugin, page, search, error) {
  const why = error.message.replace(/^the plugin '[^']*' is not running: /, "").replace(/;\s*plugins\.enable turns it on\.?$/, "").replace(/\.$/, "");
  const heading = h("h1"), field = h("div", { class: "off-scene cells-map" });
  let drawn = "", end = () => {};
  const draw = (kind, failed) => {
    const title = titles.get(`${plugin}/${page}`) || plugin, now = `${kind} ${failed} ${title}`;
    if (now === drawn) return;
    drawn = now;
    heading.textContent = title;
    document.title = `${title} - Second Brain`;
    crumbs([{ label: "Home", href: "/" }, { label: title }]);
    end();
    end = scene(field, kind, { name: plugin, page: title, failed });
  };
  waiting = { plugin, page, search, heard: (entry) => draw(entry.running ? "on" : "off", entry.running ? drawn.startsWith("off true") : entry.state === "failed") };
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
    field, heading,
    h("p", {}, `Not running: ${why.charAt(0).toLowerCase()}${why.slice(1)}. The page opens here when it runs.`),
    h("div", { class: "frame-cover-actions" }, on, h("button", { type: "button", class: "sb-secondary", onclick: () => go("/") }, "Home")),
    problem);
  draw("off", false);
  pages.follow((listed) => {                                 // why it is off may have been read already
    const entry = listed.find((p) => p.plugin === plugin && p.page === page);
    if (entry && !entry.running) draw("off", entry.state === "failed");
  })();
}

// --- the favorites -----------------------------------------------------------------------------------

// Load the favorites not loaded yet, hidden, one at a time, once what is on screen has drawn: each waits for the one
// before to start, so they never stand in the way of the page the person is looking at.
async function warm() {
  if (warming || arriving) return;
  const id = [...favorites].find((f) => !pool.has(f) && !tried.has(f));
  if (!id) return;
  warming = true;
  tried.add(id);
  const [plugin, page] = id.split("/");
  const b = box("page", plugin, page, "");
  try {
    if (await fill(b)) {
      tried.delete(id);
      await Promise.race([b.begun, new Promise((resolve) => setTimeout(resolve, START_WAIT))]);
    }
  } catch {
    drop(b);
  }
  warming = false;
  warm();
}

// The pages as the server lists them (pages.js: at start, and after plugins or pages changed): the favorites, a page whose plugin
// stopped covered (or let go, if hidden), one that runs again brought back, and the page waited for opened.
function sync(listed) {
  titles = new Map(listed.map((p) => [`${p.plugin}/${p.page}`, p.title]));
  favorites = new Set(listed.filter((p) => p.favorite && p.running).map((p) => `${p.plugin}/${p.page}`));
  tried = new Set();
  const w = waiting;
  const back = w && listed.find((p) => p.plugin === w.plugin && p.page === w.page);
  if (back) w.heard(back);
  if (back && back.running) show(w.plugin, w.page, w.search);
  for (const b of [...boxes]) {
    if (!boxes.has(b)) continue;
    const entry = listed.find((p) => p.plugin === b.plugin && p.page === b.page);
    if (entry && entry.running) {
      if (b.covered === "stopped") reload(b);
    } else if (!seen(b) && b !== current) {
      drop(b);
    } else if (b.covered !== "stopped") {
      cover(b, entry ? `${b.title} is not running` : "This page is gone", entry
        ? `${entry.error || `The plugin '${b.plugin}' is ${entry.state}.`} The page comes back here when it runs again.`
        : `The plugin '${b.plugin}' has no page '${b.page}' any more.`, "stopped");
    }
  }
  evict();
  warm();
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
  const key = `/${parts[0]}/${parts[1]}${url.search}`;
  let b = pool.get(key);
  if (b && b !== shown && b.started && events.state() === "online") {     // kept: made afresh if its files changed
    const other = await Promise.race([differs(b), new Promise((resolve) => setTimeout(resolve, SWAP_WAIT, false))]);
    if (other && b !== shown) drop(b);
    b = pool.get(key);
  }
  if (!b) {
    b = box("panel", parts[0], parts[1], url.search);
    b.asked = performance.now();
  }
  try {
    if (!await fill(b)) throw new CallError("it was closed", "gone", 0);
  } catch (error) {
    drop(b);
    toast(`/${parts[0]}/${parts[1]}: ${error.message}`);
    throw error;
  }
  if (shown && shown !== b) closePanel();
  touch(b);
  shown = b;
  b.waiters = [...(b.waiters || []), ...waiters];
  heading.textContent = b.title;
  sheet.setAttribute("aria-label", b.title);
  sheet.classList.toggle("large", LARGE.test(b.html));
  layer.inert = false;
  layer.classList.add("open");
  paint();
  evict();
  b.frame.focus();
  if (b.stale) {
    b.stale = false;
    changed(b, "shown");
  }
  return new Promise((resolve) => b.waiters.push(resolve));
}

// tell: its waiters are told it closed (not when it is closed only to be reopened, reload()).
function closePanel(tell = true) {
  const b = shown;
  if (!b) return;
  shown = null;
  const had = layer.contains(document.activeElement);
  layer.classList.remove("open");
  layer.inert = true;
  paint();
  if (had) {                             // the keys go back to the page under it, not into the popup, now unseen
    if (onScreen && onScreen.frame) onScreen.frame.focus();
    else document.activeElement.blur();
  }
  if (!tell) return;
  const waiters = b.waiters || [];
  b.waiters = [];
  const ready = b.readyFirst === undefined ? null : b.readyFirst;
  b.readyFirst = null;                   // told once: opened again, it was kept
  for (const resolve of waiters) resolve({ ready });
  if (b.told) drop(b);                   // its files changed while it was open: made afresh when next opened
}

// --- files changed ----------------------------------------------------------------------------------

// The stamp the page's files have now, if it is not the one the box was made from; "gone" if there is no such page;
// "" if nothing changed, or it could not be asked.
function differs(b) {
  if (!b.stamp) return Promise.resolve("");
  if (!b.check || performance.now() - b.check.at > CHECK_LIFE) {
    b.check = { at: performance.now(), answer: pageStamp(b.plugin, b.page).then(({ stamp }) => (stamp === b.stamp ? "" : stamp),
      (error) => (error.status === 404 ? "gone" : "")) };
  }
  return b.check.answer;
}

// The page's files may have changed: look. quietly: load it again without asking even if it is on screen.
async function recheck(b, quietly = false) {
  if (!b.stamp || !boxes.has(b)) return;
  b.check = null;
  const other = await differs(b);
  if (!other || (other === b.told && !quietly) || !boxes.has(b)) return;
  if (!seen(b) && b !== current) return reload(b);   // hidden: simply made afresh when next shown
  if (seen(b) && b !== shown && b !== current) return;       // another is taking its place already
  if (other === "gone") return;                      // sync() covers it
  if (quietly) return reload(b);
  // The page's files changed while the person is on it (the agent edited it, say). Reloading on its own could lose
  // what they are doing in it, so Notifications says so, with Reload; what the page keeps with sb.keep comes back
  // after it. Left and entered again, it is made afresh (evict(), show()).
  const first = !b.told;
  b.told = other;
  if (first) note(...updated(b));
}

const updated = (b) => {
  const about = { plugin: b.plugin, title: b.title };
  return [`The page "${b.title}" was updated.`, { ...about, reload: about }];
};

// Second Brain started again. A page from before has lost its streams and its sb.url addresses, so the
// hidden ones are let go, the favorites loaded afresh; one on screen is loaded again only if its files changed.
export function restarted() {
  ahead.clear();
  for (const b of [...boxes]) {
    if (seen(b) || b === current) recheck(b, true);
    else drop(b);
  }
  warm();
}

// Whether a popup is open over what is on screen.
export const open = () => Boolean(shown);

// --- keeping pages in step ----------------------------------------------------------------------------

// Tell the page what it shows may have changed; at most once every CHANGE_GAP, the last reason ("resync" first). A
// hidden page is told once, when it is seen again ("shown").
function changed(b, reason) {
  if (!b.started) return;                // not started yet: it reads afresh anyway
  if (!seen(b)) {
    b.stale = true;
    return;
  }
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
  if (boxes.has(b) && b.frame && b.frame.contentWindow) b.frame.contentWindow.postMessage({ jsonrpc: "2.0", method, params }, "*");
}

// A note over the box's frame, in its place, with what can be done.
function cover(b, title, text, why) {
  if (!b.frame) return;
  if (b.cover) b.cover.remove();
  b.covered = why;
  const field = h("div", { class: "draw fiber" }), drawn = fiber(field, b.plugin, b.title, why === "start");
  const again = () => {                  // its fiber grows together while the page loads, and is seen to
    b.shownUntil = performance.now() + drawn.heal();
    reload(b);
  };
  const actions = [h("button", { type: "button", onclick: again }, "Reload")];
  actions.push(b.where === "page"
    ? h("button", { type: "button", class: "sb-secondary", onclick: () => go("/") }, "Home")
    : h("button", { type: "button", class: "sb-secondary", onclick: closePanel }, "Close"));
  b.cover = h("div", { class: `frame-cover ${b.where}`, role: "alert" }, field,
    h("h2", { class: "sb-title" }, title), h("p", {}, text), h("div", { class: "frame-cover-actions" }, actions));
  b.endCover = drawn.end;
  b.frame.after(b.cover);
  paint();
  arrived(b);                            // a page that did not start, or stopped: said at once
}

function uncover(b) {
  if (b.cover) {
    b.endCover();
    b.cover.remove();
  }
  b.cover = null;
  b.covered = "";
}

// --- a page that stops answering ---------------------------------------------------------------------

// The page on screen and the popup open are asked every ALIVE_GAP whether their scripts still run, and sb.js answers
// ("sb/alive"). One silent for HANG_WAIT (stuck in a loop, out of memory, its frame crashed) is covered with Reload,
// and uncovered if it answers after all. Chrome runs the pages' frames in a process apart from the shell, so the shell
// still answers the person when a page does not. But it is one process for every page, reused by a reload, the app
// reloaded, even a new tab: while it is stuck, only ending it (the browser's Task manager) brings the pages back,
// which the cover says. Nothing is asked while this tab is out of sight: a browser lets its frames sleep then.
const AGAIN = "Load this page again. Only the page: what it shows is kept (a browser tab and what is typed into it, a conversation).";

function watch() {
  const now = performance.now();
  for (const b of boxes) {
    if (!b.started || !seen(b) || document.hidden) {
      b.pinged = 0;
    } else if (!b.pinged) {
      b.pinged = now;
      post(b, "sb/ping", {});
    } else if (now - b.pinged > HANG_WAIT && !b.covered) {
      cover(b, "This page stopped responding", "Its scripts are stuck, or it ran out of memory. Reload starts it "
        + "again. Only the page is reloaded: what it shows is kept, such as a browser tab and what is typed into it. "
        + "If it does not come back, the process every page here runs in is stuck, and reloading the app will not "
        + "help either. In Chrome or Edge, open the browser's Task manager (Shift+Esc, or on a Mac the Window menu), "
        + "end the line that begins with \"Subframe\", then Reload.", "hung");
    }
  }
}

// --- what a frame asks ------------------------------------------------------------------------------

async function heard(event) {
  let b = null;
  for (const o of boxes) if (o.frame && event.source === o.frame.contentWindow) b = o;
  if (!b) return;
  const msg = event.data;
  if (msg && msg.type === "sb/alive") {                 // it answered watch(): its scripts run
    b.pinged = 0;
    if (b.covered === "hung") uncover(b);
    return;
  }
  if (msg && msg.type === "sb/frame") {                 // frame.html is ready for its page: once, never again
    if (!b.sent) {
      b.sent = true;
      b.frame.classList.remove("unready");              // drawn in the shell's scheme now (frame.html's #light/#dark)
      event.source.postMessage({ type: "sb/page", html: sent(b) }, "*");
      if (b === shown && !covered()) b.frame.focus();   // a popup's: unseen until now, it could not take the keyboard
    }
    return;
  }
  if (!msg || msg.jsonrpc !== "2.0" || typeof msg.method !== "string") return;
  const reply = (answer) => {
    if (msg.id !== undefined && event.source) event.source.postMessage({ jsonrpc: "2.0", id: msg.id, ...answer }, "*");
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
      b.begin();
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
      if (b.errors === 1) toast(`${b.title}: ${message}`, [{ label: "Reload", run: () => reload(b) }]);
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
    case "sb/socket": {
      const name = String(params.socket || "");
      if (!name || b.sockets.has(name)) throw new CallError("give each socket a name of its own", "invalid_argument", 0);
      if (b.sockets.size >= MAX_SOCKETS) throw new CallError(`more than ${MAX_SOCKETS} sockets are open`, "too_many", 0);
      b.sockets.set(name, null);
      const post = (method, more, moved) => {
        if (boxes.has(b) && b.frame.contentWindow) {
          b.frame.contentWindow.postMessage({ jsonrpc: "2.0", method, params: { socket: name, ...more } }, "*", moved || []);
        }
      };
      let s;
      try {
        s = await sockets.open(b.plugin, String(params.name), params.arguments || {}, String(params.receiver || ""), {
          open: () => post("sb/socket-open", {}),
          message: (data) => post("sb/socket-message", { data }, data instanceof ArrayBuffer ? [data] : data?.bitmap ? [data.bitmap] : []),
          closed: (why) => {
            b.sockets.delete(name);
            post("sb/socket-closed", why);
          },
        });
      } catch (error) {
        b.sockets.delete(name);
        throw error;
      }
      if (!boxes.has(b) || b.sockets.get(name) !== null) s.close();   // the page went, or closed it while it opened
      else b.sockets.set(name, s);
      return {};
    }
    case "sb/socket-send": {
      const s = b.sockets.get(String(params.socket || ""));
      if (s && (typeof params.data === "string" || params.data instanceof ArrayBuffer)) s.send(params.data);
      return {};
    }
    case "sb/socket-close": {
      const name = String(params.socket || "");
      const s = b.sockets.get(name);
      if (s) s.close();
      if (b.sockets.has(name)) b.sockets.set(name, "closed");
      if (s) b.sockets.delete(name);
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
    case "sb/record": {
      // The shell records for the page (its frame may not): a File, or null when the person cancelled. over: a box
      // of the page's for the recorder to cover, in the frame's own coordinates; moved here into the window's.
      // held: the page saw a press, and steers the recording with sb/recording until it is released.
      const most = Number.isInteger(params.most) ? Math.min(Math.max(params.most, 1), MAX_RECORD) : DEFAULT_RECORD;
      const o = params.over, f = b.frame && b.frame.getBoundingClientRect();
      const over = f && o && ["x", "y", "width", "height"].every((k) => Number.isFinite(o[k]))
        ? { left: f.left + o.x, top: f.top + o.y, width: o.width, height: o.height } : null;
      return once(b, () => record(b.title, most, over, params.held === true, b));
    }
    case "sb/recording": {
      // at: where the page's pointer is, in the frame's coordinates; moved here into the window's, as over was.
      const p = params.at, f = b.frame && b.frame.getBoundingClientRect();
      const at = f && p && Number.isFinite(p.x) && Number.isFinite(p.y) ? { x: f.left + p.x, y: f.top + p.y } : null;
      if (!steer(b, String(params.state), at)) throw new CallError("this page is not recording", "not_found", 0);
      return null;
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
