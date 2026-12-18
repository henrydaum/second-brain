// One viewer and the agent can both interact. Never replay input after a reconnect.
const notice = document.getElementById("notice");
const screen = document.getElementById("screen");
const live = document.getElementById("live");
const pen = live.getContext("2d");
const status = document.getElementById("status");
const keys = document.getElementById("keys");
const at = document.getElementById("at");
const back = document.getElementById("back");
const forward = document.getElementById("forward");
const again = document.getElementById("again");
const anew = document.getElementById("anew");
const none = document.getElementById("none");
const smaller = document.getElementById("smaller");
const larger = document.getElementById("larger");
const level = document.getElementById("zoom");
const strip = document.getElementById("strip");
const list = document.getElementById("tabs");
const plus = document.getElementById("plus");
const menu = document.getElementById("menu");
const more = document.getElementById("more");
const panel = document.getElementById("panel");
const detail = document.getElementById("detail");
const caution = document.getElementById("caution");

const ctx = await sb.ready();
const full = ctx.displayMode !== "popup";  // the page itself, with every tab; a popup has the one it opened on
if (full) none.textContent = "No tab is open. Open one with +, or ask the agent to.";
const mac = /Mac|iPhone|iPad/.test(navigator.platform);
const fine = matchMedia("(pointer: fine)").matches;

let tab = null;                          // {key, name, url}: the tab shown
let chosen = { key: "", name: new URLSearchParams(ctx.url.search).get("tab") || "" };   // which: none, the latest
let listing = null;                      // the tabs open as they change (the tabs_open stream), on the page itself
let listed = [];
let run = 0;                             // which showing this is: one that was replaced stops
let sock = null;                         // this view's socket (watch): its pictures and news come on it
let head = null;                         // the head of the picture coming next
let onScreen = null;                     // the head of the picture drawn: {n, w, h}, the tab's CSS pixels it shows
let tries = 0;                           // connections made again in a row: the pause before the next grows
let down = false;
let inControl = false;
let lastInput = "";
let busy = false;
let changing = false;
let newTab = "";
let seq = 0;
const waiting = new Map();               // sequence -> time and kind, never keys or text
let painted = 0;
let resuming = false;
let resume = 0;
let delayed = false;
let video = false;
let resizing = 0;
let lastFit = "";
let layoutSeq = 0;
let failures = 0;
let failedPicture = false;
const icons = new Map();                 // key -> its site's icon (tabs_open sends one only when it changed)
let queue = [];                          // what the person did, not yet sent
let flushing = 0;
let selection = "";                      // what is selected in the tab now, for the person's Ctrl+C
let editable = false;                    // whether a field in the tab has the focus (a Mac's Cmd+Left is then a key)
let clicks = { n: 0, at: 0, x: 0, y: 0, button: -1 };
let wanted = [0, 0];                     // the size this page last gave the tab
let fields = [];                         // a phone's: where the tab's text fields are, for its keyboard (touchend)
let address = "";                        // where the tab is: the address line shows it unless the person is typing
let agent = false;                       // the agent is working on the tab shown

// --- showing a tab ---------------------------------------------------------------------------------

const SILENT = 6000;                     // ms allowed without a paint or confirmation before the view is
const PAUSES = [1000, 2000, 4000, 8000, 10000];   // made again, after these pauses in turn

async function show() {
  const mine = ++run;
  fields = [];
  closeView();
  // A tab the strip lists is shown without asking the plugin first: a round trip less, which a phone feels. Once a
  // view failed (tries), the plugin is asked: the list may be behind.
  const listedNow = !tries && chosen.key && listed.find((t) => t.key === chosen.key);
  const found = listedNow ? { key: listedNow.key, name: listedNow.name, url: listedNow.url }
    : await sb.call("view", { tab: chosen.name, key: chosen.key }).catch(() => undefined);
  if (mine !== run) return;
  if (found === undefined) return retry(mine);   // losing contact does not mean the tab closed
  tab = found;
  if (!tab && full && (chosen.key || chosen.name)) return choose(null);   // it closed: the latest instead
  if (!tab && !full && chosen.key) return sb.close();   // a popup's tab closed (a sign-in done): nothing more to show
  drawTabs();
  if (!tab) {
    showAddress("");
    blank();
    down = false;
    tries = 0;                    // nothing to reconnect to
    say("");
    usable(false);
    none.hidden = false;
    setTimeout(() => { if (mine === run) show(); }, 2000);
    return;
  }
  blank();
  chosen = { key: tab.key, name: tab.name };
  none.hidden = true;
  usable(false);
  showAddress(tab.url);
  connect(mine);
}

// The bar stays, so Reconnect is always there: with no tab, the rest of it is turned off.
function usable(on) {
  for (const button of [again, smaller, level, larger]) button.disabled = !on;
  at.readOnly = !on;
  keys.disabled = !on;
  back.disabled = !on || !canBack;
  forward.disabled = !on || !canForward;
  smaller.disabled ||= zoom === ZOOMS[0];
  larger.disabled ||= zoom === ZOOMS.at(-1);
}

let canBack = false, canForward = false;
function active() {
  return inControl && !resuming && !failedPicture && !changing && !resizing && sock?.open && !stale();
}

function controls() {
  usable(active());
  sayNow();
}

function warn(text) {
  notice.textContent = text;
  notice.hidden = false;
}
notice.onclick = () => { notice.hidden = true; };

// While the agent works on the tab: a frame round the picture, the status says so, and the panel says to take care.
function showAgent(on) {
  agent = Boolean(on);
  live.classList.toggle("agent", agent);
  caution.hidden = !agent;
  sayNow();
}

function request(t, data = {}) {
  const id = ++seq;
  waiting.set(id, { t, time: performance.now() });
  if (t === "input") setTimeout(() => {
    if (waiting.has(id)) {
      delayed = true;
      sayNow();
    }
  }, 150);
  sock.send({ t, seq: id, ...data });
  return id;
}

function claim(transfer = false) {
  if (!sock?.open || !onScreen || inControl || changing || (busy && !transfer) || document.hidden) return;
  changing = true;
  request("take", { transfer });
  controls();
}

function ownership(m) {
  busy = m.busy;
  if (!busy && !inControl) claim();
  if (inControl !== m.mine) {
    inControl = m.mine;
    changing = false;
    lastFit = "";
    resizing = 0;
    if (inControl) fitNow();
    else {
      video = false;
      resetInput();
    }
  }
  controls();
}

function receipt(m) {
  const job = waiting.get(m.seq);
  waiting.delete(m.seq);
  if (job?.t === "input") {
    lastInput = "Last input round trip to Chrome took " + Math.round(performance.now() - job.time) + " ms.";
    if (delayed && ![...waiting.values()].some((item) => item.t === "input")) delayed = false;
    sayNow();
  }
  if (!m.error) return;
  if (job?.t === "take") {
    changing = false;
    const current = sock;
    setTimeout(() => { if (sock === current) claim(); }, 350);
    controls();
    return;
  }
  // An input or resize already in flight can arrive after another viewer took over.
  if (!inControl && busy) {
    if (job?.t === "input") warn("View switched. Check the page before trying again.");
    return;
  }
  retry(run);
  warn(m.error);
}

// Reconnect, on the bar: the view made afresh at once, whatever it is stuck in (a picture that stopped, a tab strip
// that stopped changing, a tab laid out for another screen): a new socket and filming, control released, the
// tabs listed again. The site is untouched: what is typed into it stays.
function reconnect() {
  hide();
  down = false;
  tries = 0;
  say("Connecting");
  show();
  watchTabs();
}
anew.addEventListener("click", () => {
  closePanel();
  reconnect();
});

function connect(mine) {
  const s = sock = sb.socket("watch", { key: tab.key }, "watch_said");
  loads(false);                          // a fresh view: the plugin says so if this tab is loading
  painted = performance.now();
  s.on("message", (m) => {
    if (s !== sock) return;
    if (m instanceof ArrayBuffer) return draw(m, head, s);
    if (m.t === "video") {
      if (!m.bitmap) {
        video = false;
        sayNow();
        return;
      }
      if (m.layout !== layoutSeq || document.hidden) return m.bitmap.close();
      if (resuming) {
        resuming = false;
        controls();
        if (fine && active() && document.activeElement !== at) keys.focus({ preventScroll: true });
      }
      if (!active()) return m.bitmap.close();
      paint(m.bitmap);
      painted = performance.now();
      if (!video) {
        video = true;
        s.send({ t: "media", layout: layoutSeq, playing: true });
        sayNow();
      }
      return;
    }
    if (m.t === "ready" || m.t === "control") showAgent(m.agent);
    if (m.t === "ready") {
      busy = m.busy;
      if (document.hidden) s.send({ t: "visibility", hidden: true });
      fitNow();
    } else if (m.t === "control") ownership(m);
    else if (m.t === "ack") receipt(m);
    else if (m.t === "frame") head = m;
    else if (m.t === "tab") {
      showAddress(m.url);
      canBack = m.back;
      canForward = m.forward;
      controls();
    } else if (m.t === "state" && inControl) took(m);
    else if (m.t === "loading") loads(m.on);
    else if (m.t === "closed") {
      listed = listed.filter((t) => t.key !== tab.key);
      show();
    }
  });
  s.on("close", () => { if (s === sock) retry(mine); });
}

// The socket went (the connection dropped, Second Brain restarted, the plugin reloaded) or fell silent: the last
// picture stays, the bar says Connecting, and the view is made again after a pause.
function retry(mine) {
  closeView();
  if (mine !== run) return;
  down = true;
  sayNow();
  setTimeout(() => { if (mine === run) show(); }, PAUSES[Math.min(tries++, PAUSES.length - 1)]);
}

// Animation frames stop in a background tab. Pause its stream instead of mistaking the lack of
// paints for a broken connection. Keep control and wait for a fresh frame before accepting clicks.
document.addEventListener("visibilitychange", () => {
  if (!sock?.open) return;
  if (!document.hidden) {
    painted = performance.now();
    resuming = true;
    resume++;
    claim();
    controls();
  }
  sock.send({ t: "visibility", hidden: document.hidden, resume });
});

// A socket silent too long, or a picture come and not drawn for as long (its drawing stuck, and every one after it
// waiting): the view is made again, as when it drops.
setInterval(() => {
  const now = performance.now();
  if (video && !document.hidden && now - painted > 3500) {
    video = false;
    sock?.send({ t: "media", layout: layoutSeq, stop: true });
    sayNow();
  }
  const first = waiting.values().next().value;
  if (sock && !document.hidden && (now - painted > SILENT || (first && now - first.time > SILENT)
      || (resizing && now - resizing > SILENT))) retry(run);
}, 1000);

function closeView() {
  showAgent(false);
  if (sock) {
    const s = sock;
    sock = null;
    s.close();
  }
  if ([...waiting.values()].some((job) => job.t === "input")) warn("Input unconfirmed. Check the page before trying again.");
  waiting.clear();
  inControl = changing = busy = canBack = canForward = false;
  resetInput();
  lastFit = "";
  video = resuming = delayed = false;
  lastInput = "";
  resume = 0;
  failedPicture = false;
  failures = resizing = 0;
  head = onScreen = null;
  controls();
  drawing = Promise.resolve();           // a drawing stuck in the old view holds up none of the new one's
  cancelAnimationFrame(showing);         // the old view's pictures not yet drawn are let go
  showing = 0;
  for (const old of ready) old.picture.close();
  ready = [];
  quickest = Infinity;
}

function resetInput() {
  touch = asked = switchTap = null;
  pressed = editable = false;
  fields = [];
  selection = live.style.cursor = "";
  clearTimeout(resting);
  cancelAnimationFrame(flushing);
  cancelAnimationFrame(glide);
  flushing = glide = 0;
  queue = [];
  closeMenu();
}

function blank() {
  live.classList.add("blank");
  onScreen = null;
}

// A picture, made ready in order (decoded), and then the plugin told, so the next may come. It is drawn on the
// screen's next refresh after it is due: as long after the browser made it as the pictures take to come here, at the
// quickest of late, and HOLD more. So pictures that come unevenly (the network, Second Brain's own threads) are still
// shown as evenly as the browser made them, and a late one draws at once.
const HOLD = 12;                         // ms a picture may be held, to keep the ones before and after it even: 95 in
                                         // 100 came within 6 to 12 ms of their place (2026-12-17, at sharpness 1)
const SLACK = 0.5;                       // ms the quickest-of-late rises by at each picture, so a slower path is learnt
let drawing = Promise.resolve();
let ready = [];                          // {picture, h, due}: ready, not drawn yet, in order
let quickest = Infinity;                 // ms from the browser's clock to this page's: the least of late (+ SLACK)
let showing = 0;                         // the animation frame that draws them
function draw(buf, h, s) {
  drawing = drawing.then(async () => {
    if (document.hidden) return;
    const picture = await createImageBitmap(new Blob([buf], { type: "image/jpeg" }));
    if (s !== sock) return picture.close();
    const now = performance.now();
    let due = now;
    if (h && typeof h.at === "number") {
      const lag = now - h.at * 1000;
      quickest = Math.min(lag, quickest + SLACK);
      due = h.at * 1000 + quickest + HOLD;   // never past now + HOLD: quickest is at most this one's lag
    }
    failures = 0;
    ready.push({ picture, h, due });
    if (ready.length > 3) ready.shift().picture.close();
    if (!showing) showing = requestAnimationFrame(showReady);
  }).catch(() => {
    if (s !== sock) return;
    failedPicture = true;
    sayNow();
    if (++failures >= 2) retry(run);
  }).finally(() => {
    // Even a corrupt picture consumes a slot. Return it or the stream can stall forever.
    if (s === sock && h) s.send({ t: "drawn", n: h.n });
  });
}

function paint(picture) {
  if (live.width !== picture.width || live.height !== picture.height) {
    live.width = picture.width;
    live.height = picture.height;
  }
  pen.drawImage(picture, 0, 0);
  picture.close();
  live.classList.remove("blank");
}

// At each refresh, the newest picture that is due is drawn, and any older one due with it is let go.
function showReady(now) {
  showing = 0;
  let last = -1;
  while (last + 1 < ready.length && ready[last + 1].due <= now + 4) last++;   // due by this refresh, about
  if (last >= 0) {
    const shown = ready[last];
    for (const old of ready.splice(0, last + 1)) if (old !== shown) old.picture.close();
    if (video && !resuming && !resizing) {
      shown.picture.close();
      if (ready.length) showing = requestAnimationFrame(showReady);
      return;
    }
    paint(shown.picture);
    const previous = onScreen;
    onScreen = shown.h;
    painted = performance.now();
    down = false;
    tries = 0;
    if (resuming && shown.h.resume === resume) {
      resuming = false;
      controls();
      if (fine && active() && document.activeElement !== at) keys.focus({ preventScroll: true });
    }
    if (resizing && (shown.h.layout === layoutSeq || shown.h.layout === null) && !stale()) {
      resizing = 0;
      controls();
      lookForFields();
      if (newTab === tab.key) {
        newTab = "";
        at.focus();
      } else if (fine) keys.focus({ preventScroll: true });
    } else if (!previous || (inControl && (previous.w !== onScreen.w || previous.h !== onScreen.h))) controls();
    if (failedPicture) { failedPicture = false; controls(); }
    if (!previous) claim();
  }
  if (ready.length) showing = requestAnimationFrame(showReady);
}

// The connection can stay live while a site loads or Chrome changes transports.
const LOAD_SHOWN = 10000;
let loading = false;
let loadTimer = 0;
function loads(on) {
  clearTimeout(loadTimer);
  loading = on;
  if (on) loadTimer = setTimeout(() => loads(false), LOAD_SHOWN);
  sayNow();
}

// The status word, and what it means in the panel (a phone has no tooltips). A word must say by itself what is going
// on: a problem is in the foreground colour, the agent at work in the caution colour.
function say(text, why = "", look = "") {
  if (status.textContent !== text) status.textContent = text;
  const words = [why, lastInput].filter(Boolean).join(" ");
  status.title = words;
  if (detail.textContent !== words) detail.textContent = words;
  status.classList.toggle("problem", look === "problem");
  status.classList.toggle("agent", look === "agent");
}
function sayNow() {
  const use = fine ? "Click to use" : "Tap to use";
  if (down) say("Reconnecting", "The connection dropped. Reconnecting to the same tab.", "problem");
  else if (failedPicture) say("Picture failed", "Trying to recover the picture.", "problem");
  else if (!onScreen) say(tab ? "Connecting" : "", tab ? "Waiting for the first picture." : "");
  else if (busy && !inControl && !changing)
    say(use, "Another view has the input. The first " + (fine ? "click" : "tap") + " on the page only moves it here.",
      "problem");
  else if (!active()) say("Connecting", "Waiting for the current picture before accepting input.");
  else if (delayed) say("Sending", "Waiting for Chrome to confirm input.", "problem");
  else if (fine && document.hasFocus() && document.activeElement !== keys && document.activeElement !== at
      && !panel.contains(document.activeElement))
    say(use, "Keys are not going to the page. Click it to type into it.", "problem");
  else {
    const how = (video ? "Live: direct video." : "Live: JPEG stream.") + (loading ? " The site is loading." : "");
    say(agent ? "Agent active" : "Live", how, agent ? "agent" : "");
  }
}

window.addEventListener("blur", sayNow);
window.addEventListener("focus", sayNow);
document.addEventListener("focusin", sayNow);
// Keep typing in the page when a mouse operates the toolbar. Tab still focuses buttons.
document.getElementById("bar").addEventListener("mousedown", (e) => {
  if (e.button === 0 && e.target.closest("button")) e.preventDefault();
});

// --- the panel: zoom, Reconnect, and what the status means --------------------------------------------

// Under the bar's last button, its right edge on the button's.
function placePanel() {
  const r = more.getBoundingClientRect(), w = panel.getBoundingClientRect().width;
  panel.style.top = r.bottom + "px";
  panel.style.left = Math.max(0, Math.min(r.right - w, innerWidth - w)) + "px";
}
function openPanel(byKeys) {
  closeMenu();
  panel.hidden = false;
  more.setAttribute("aria-expanded", "true");
  placePanel();
  if (byKeys) panel.querySelector("button:not(:disabled)")?.focus();
}
function closePanel(focusBack = false) {
  if (panel.hidden) return;
  panel.hidden = true;
  more.setAttribute("aria-expanded", "false");
  if (focusBack) more.focus();
  else if (fine && active() && panel.contains(document.activeElement)) keys.focus({ preventScroll: true });
}
for (const opener of [more, status]) {
  opener.addEventListener("click", (e) => {
    if (panel.hidden) openPanel(e.detail === 0);
    else closePanel();
  });
}
window.addEventListener("pointerdown", (e) => {
  if (!panel.contains(e.target) && !more.contains(e.target) && !status.contains(e.target)) closePanel();
}, true);
// Escape closes it, wherever the focus is: the keys keep it while the mouse works the panel, and the tab is not sent
// this Escape.
window.addEventListener("keydown", (e) => {
  if (e.key !== "Escape" || panel.hidden) return;
  e.preventDefault();
  e.stopImmediatePropagation();
  closePanel(panel.contains(document.activeElement));
}, true);
window.addEventListener("blur", () => closePanel());
window.addEventListener("resize", () => { if (!panel.hidden) placePanel(); });
document.addEventListener("click", (e) => {
  const panelKeys = e.detail === 0 && [panel, more, status].some((part) => part.contains(e.target));  // a keyboard's
  if (fine && active() && e.target !== at && !menu.contains(e.target) && !panelKeys) keys.focus({ preventScroll: true });
});
window.addEventListener("keydown", (e) => {
  if ((down || changing || resizing || resuming) && (e.key.length === 1 || e.key === "Backspace") && !e.ctrlKey && !e.metaKey) {
    warn("Waiting for the picture. Typing was not sent.");
  }
});

// What the tab said after the person acted, or when asked (look): the cursor, the selection, the focus.
function took(m) {
  if (m.fields) fields = m.fields;
  if (m.cursor) live.style.cursor = m.cursor;
  if (typeof m.selection === "string") selection = m.selection;
  if (typeof m.editable === "boolean") editable = m.editable;
  if (m.menu) openMenu(m.menu);
}

// The person picks a tab (t), or none (the latest). Its name goes in the page's address, so a reload keeps it.
function choose(t) {
  chosen = t ? { key: t.key, name: t.name } : { key: "", name: "" };
  if (full) sb.go(t && t.name ? "?tab=" + encodeURIComponent(t.name) : "", { replace: true });
  show();
}

sb.on("address", ({ search }) => {
  chosen = { key: "", name: new URLSearchParams(search).get("tab") || "" };
  show();
});

// --- the tab strip -----------------------------------------------------------------------------------

async function watchTabs() {
  if (!full || listing) return;
  const mine = listing = sb.stream("tabs_open");
  strip.hidden = false;
  try {
    for await (const now of mine) {
      for (const t of now) if ("icon" in t) icons.set(t.key, t.icon);
      const open = new Set(now.map((t) => t.key));
      for (const key of icons.keys()) if (!open.has(key)) icons.delete(key);
      listed = now;
      drawTabs();
    }
  } catch {
    // the connection went: asked again below, if still wanted
  }
  if (listing === mine) {
    listing = null;
    setTimeout(watchTabs, 2000);
  }
}

// A tab's label: its title, else its site; a blank one is a new tab.
function labelOf(t) {
  if (!t.url || t.url === "about:blank") return "New tab";
  if (t.title && t.title !== t.url.replace(/^[a-z]+:\/\//, "")) return t.title;
  try {
    return new URL(t.url).host || t.url;
  } catch {
    return t.url;
  }
}

const LOCK = '<svg viewBox="0 0 24 24" width="12" height="12" fill="none" stroke="currentColor" stroke-width="2" '
  + 'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="5" y="11" width="14" height="10"/>'
  + '<path d="M8 11V7a4 4 0 0 1 8 0v4"/></svg>';
const CROSS = '<svg viewBox="0 0 24 24" width="12" height="12" fill="none" stroke="currentColor" stroke-width="2" '
  + 'stroke-linecap="round" aria-hidden="true"><path d="M6 6l12 12M18 6 6 18"/></svg>';

// A tab loading for longer than LOAD_SHOWN (a site that keeps requests open) shows its icon again.
const loadingSince = new Map();          // key -> when it was first listed loading
function tooLong(t) {
  if (!loadingSince.has(t.key)) {
    loadingSince.set(t.key, performance.now());
    setTimeout(drawTabs, LOAD_SHOWN);
  }
  return performance.now() - loadingSince.get(t.key) >= LOAD_SHOWN;
}

function drawTabs() {
  for (const t of listed) if (!t.loading) loadingSince.delete(t.key);
  if (!full) return;
  list.replaceChildren(...listed.map((t) => {
    const label = labelOf(t);
    const item = document.createElement("div");
    item.className = "tab" + (tab && t.key === tab.key ? " on" : "");
    const pick = document.createElement("button");
    pick.type = "button";
    pick.className = "tab-pick";
    pick.setAttribute("role", "tab");
    pick.setAttribute("aria-selected", String(Boolean(tab && t.key === tab.key)));
    pick.title = label + (t.url && t.url !== "about:blank" ? "\n" + t.url : "")
      + (t.private ? "\nPrivate: a sign-in, forgotten when it closes" : "")
      + (t.latest ? "\nThe one the agent used last" : "");
    if (t.latest) pick.append(Object.assign(document.createElement("span"), { className: "tab-latest" }));
    if (t.private) pick.insertAdjacentHTML("beforeend", LOCK);
    if (t.loading && !tooLong(t)) pick.append(Object.assign(document.createElement("span"), { className: "tab-busy", role: "img", ariaLabel: "Loading" }));
    else if (icons.get(t.key)) pick.append(Object.assign(document.createElement("img"), { className: "tab-icon", src: icons.get(t.key), alt: "" }));
    pick.append(Object.assign(document.createElement("span"), { className: "tab-name", textContent: label }));
    pick.addEventListener("click", () => { if (!tab || t.key !== tab.key) choose(t); });
    const shut = document.createElement("button");
    shut.type = "button";
    shut.className = "tab-close";
    shut.title = "Close";
    shut.setAttribute("aria-label", "Close " + label);
    shut.innerHTML = CROSS;
    shut.addEventListener("click", () => {
      if (inControl && t.key === tab?.key) request("close");
      else sb.call("close_tab", { key: t.key }).catch(() => warn("Could not close this tab."));
      if (fine) keys.focus({ preventScroll: true });     // the keys go back to the tab, not a button soon gone
    });
    item.append(pick, shut);
    return item;
  }));
}

plus.addEventListener("click", async () => {
  const t = await sb.call("new_tab").catch(() => null);
  if (!t) return;
  newTab = t.key;
  choose(t);
});

// The zoom: how large the tab's pages look here, as a browser's zoom does. It never changes the window onto the tab,
// only how many of the tab's pixels it holds: at 100% the tab is the window's own size, and on a dense screen the
// picture is stretched (sharp type made blurry); lower, the tab is larger and its picture sharper, but its type
// smaller. A computer starts near the square root of its density, half way between; a phone at 100%, since its type
// would be too small. Kept on this device, as the person's own choice for this screen.
const ZOOMS = [50, 67, 75, 80, 90, 100, 110, 125, 150];
const half = 100 / Math.sqrt(window.devicePixelRatio || 1);
const usual = fine ? ZOOMS.reduce((a, b) => (Math.abs(b - half) < Math.abs(a - half) ? b : a)) : 100;
let zoom = ZOOMS.includes(sb.keep("zoom")) ? sb.keep("zoom") : usual;

function zoomTo(z) {
  zoom = z;
  sb.keep("zoom", z === usual ? undefined : z);
  level.textContent = z + "%";
  smaller.disabled = !active() || z === ZOOMS[0];
  larger.disabled = !active() || z === ZOOMS[ZOOMS.length - 1];
  fit(true);
}
function zoomBy(to, byKeys = false) {
  zoomTo(to === 0 ? usual : ZOOMS[Math.max(0, Math.min(ZOOMS.length - 1, ZOOMS.indexOf(zoom) + to))]);
  if (fine && !byKeys) keys.focus({ preventScroll: true });       // the keys go back to the tab
}
// The panel stays open, so the zoom can be stepped more than once. A keyboard keeps its place in the panel.
smaller.addEventListener("click", (e) => zoomBy(-1, e.detail === 0));
larger.addEventListener("click", (e) => zoomBy(1, e.detail === 0));
level.addEventListener("click", (e) => zoomBy(0, e.detail === 0));

// Spectators scale the image locally. Only the controller can cause a layout change.
let fitting = 0;
let tall = 0;                            // a phone's: the window's height with no keyboard up
function fit(now) {
  clearTimeout(fitting);
  fitting = setTimeout(fitNow, now ? 0 : 200);
}

function fitNow() {
  clearTimeout(fitting);
  const box = screen.getBoundingClientRect();
  if (!tab || box.width <= 0 || box.height <= 0) return;
  const width = Math.floor(box.width) - 2;
  let height = Math.floor(box.height) - 2;
  // A phone's keyboard takes the bottom of its screen while it is up (for the address line or the tab's own fields):
  // the tab keeps the height it had without it, or a new tab, fitted with the keyboard up, would be short and wide,
  // and a page laid out again each time it came and went. It is fitted again as the keyboard goes (below).
  const typing = !fine && (document.activeElement === at || document.activeElement === keys);
  if (!typing || height > tall) tall = height;
  else height = tall;
  const k = 100 / zoom;
  wanted = [width, height].map((n) => Math.max(200, Math.min(4000, Math.round(n * k))));
  live.style.width = width + "px";
  if (!sock || !sock.open) return;       // said once it is open
  const dpr = window.devicePixelRatio || 1;
  sock.send({ t: "hello", w: width, h: height, dpr });            // this view's pictures: this many of its pixels
  const layout = wanted.join("x");
  if (!inControl || changing || layout === lastFit) return;
  lastFit = layout;
  resizing = performance.now();
  video = false;
  layoutSeq = request("fit", { w: wanted[0], h: wanted[1], video: true });
  controls();
  setTimeout(lookForFields, 300);        // the tab's page laid out anew
}

// Whether the picture shown is of another size than this page gives the tab: another screen's, or one from before
// the window changed. (A press on it is not sent on by the plugin, which says so.)
function stale() {
  if (onScreen?.layout === null) return false;  // the agent sized the page, drawn to fit
  return !onScreen || Math.abs(onScreen.w - wanted[0]) > 2 || Math.abs(onScreen.h - wanted[1]) > 2;
}

new ResizeObserver(() => fit(false)).observe(screen);
if (!fine) {                             // a phone's keyboard gone: the window is its whole height again
  for (const field of [at, keys]) field.addEventListener("blur", () => setTimeout(() => fit(true), 400));
  if (window.visualViewport) visualViewport.addEventListener("resize", () => fit(false));
}
zoomTo(zoom);

// --- sending what the person does --------------------------------------------------------------------

// A press, a key, text, a step or an address goes at once, with what waited before it: waiting for the next animation
// frame would hold each up to 16 ms. Pointer moves and scrolling wait for it, merged.
const AT_ONCE = new Set(["down", "up", "key", "text", "go", "open"]);
function send(ev) {
  if (!active()) {
    if (AT_ONCE.has(ev.t) && !ev.up && ev.t !== "up") {
      warn(inControl ? "Waiting for the picture. Input not sent." : "This view is read-only. Input not sent.");
    }
    return;
  }
  const last = queue[queue.length - 1];
  if (ev.t === "move" && last && last.t === "move") queue[queue.length - 1] = ev;
  else if (ev.t === "wheel" && last && last.t === "wheel") { last.dx += ev.dx; last.dy += ev.dy; }
  else queue.push(ev);
  if (AT_ONCE.has(ev.t)) {
    cancelAnimationFrame(flushing);
    flush();
  } else if (!flushing) flushing = requestAnimationFrame(flush);
}

// What the person did since the last batch went, as one batch, against the picture on screen. While the picture is
// not live, nothing is sent: the bar says so.
function flush() {
  flushing = 0;
  const batch = queue;
  queue = [];
  if (!batch.length || !active()) return;
  const data = { events: batch, fw: onScreen.w, fh: onScreen.h, fields: !fine };
  if (batch.some((ev) => AT_ONCE.has(ev.t))) request("input", data);
  else sock.send({ t: "input", ...data });
}

// Where the pointer is: the tab says what is under it (the cursor), at most every LOOK_EVERY while it moves, so the
// cursor follows it, and once more where it stops.
const LOOK_EVERY = 80;
let resting = 0;
let looked = 0;                          // when the tab was last asked
function rest(p) {
  clearTimeout(resting);
  resting = setTimeout(() => {
    looked = performance.now();
    if (sock && sock.open) sock.send({ t: "look", x: p.x, y: p.y, fields: false });
  }, Math.max(0, LOOK_EVERY - (performance.now() - looked)));
}

// The picture as drawn: inside the canvas, letterboxed when another screen sized the tab; k is the tab's CSS pixels
// to one of this page's (the picture's own pixels may be twice as many).
function drawn() {
  const r = live.getBoundingClientRect();
  const nw = onScreen ? onScreen.w : live.width || r.width, nh = onScreen ? onScreen.h : live.height || r.height;
  const s = Math.min(r.width / nw, r.height / nh);
  return { left: r.left + (r.width - nw * s) / 2, top: r.top + (r.height - nh * s) / 2, width: nw * s, height: nh * s,
    k: 1 / s };
}

// Where the pointer is, as fractions of the picture.
function point(e) {
  const d = drawn();
  return { x: (e.clientX - d.left) / d.width, y: (e.clientY - d.top) / d.height };
}

function mods(e) {
  return (e.altKey ? 1 : 0) | (e.ctrlKey ? 2 : 0) | (e.metaKey ? 4 : 0) | (e.shiftKey ? 8 : 0);
}

// --- the mouse ---------------------------------------------------------------------------------------

const BUTTONS = ["left", "middle", "right"];
let switchTap = null;                    // never replay a tap after fitting a different screen
let pressed = false;                     // a button's press was sent, so its release is too


live.addEventListener("pointerdown", (e) => {
  e.preventDefault();
  switchTap = null;
  if (!inControl && busy) {
    if (e.isPrimary && e.button === 0) switchTap = e;
    return;
  }
  if (!active()) {
    warn("Waiting for the picture. Click again when live.");
    return;
  }
  if (e.pointerType === "touch") return touchDown(e);
  keys.focus({ preventScroll: true });
  if (e.button === 3 || e.button === 4) return;            // the tab's back and forward (below)
  if (e.button === 2) asked = { x: e.clientX, y: e.clientY, at: performance.now() };
  pressed = true;
  live.setPointerCapture(e.pointerId);
  const p = point(e);
  const again = e.button === clicks.button && e.timeStamp - clicks.at < 500
    && Math.abs(e.clientX - clicks.x) < 5 && Math.abs(e.clientY - clicks.y) < 5;
  clicks = { n: again ? clicks.n + 1 : 1, at: e.timeStamp, x: e.clientX, y: e.clientY, button: e.button };
  send({ t: "down", ...p, button: BUTTONS[e.button] || "left", n: clicks.n, b: e.buttons, m: mods(e) });
});

live.addEventListener("pointermove", (e) => {
  if (!active()) return;
  if (e.pointerType === "touch") return touchMove(e);
  const p = point(e);
  send({ t: "move", ...p, b: e.buttons, m: mods(e) });
  rest(p);
});

live.addEventListener("pointerup", (e) => {
  if (switchTap?.pointerId === e.pointerId) {
    const start = switchTap;
    switchTap = null;
    if (Math.hypot(e.clientX - start.clientX, e.clientY - start.clientY) < 8) claim(true);
    return;
  }
  if (e.pointerType === "touch") return touchUp(e);
  if (e.button === 3 || e.button === 4 || !pressed) return;
  pressed = e.buttons !== 0;
  send({ t: "up", ...point(e), button: BUTTONS[e.button] || "left", n: clicks.n, b: e.buttons, m: mods(e) });
});

live.addEventListener("contextmenu", (e) => e.preventDefault());      // a right click is the tab's

live.addEventListener("wheel", (e) => {
  e.preventDefault();
  const step = e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? screen.clientHeight : 1;
  const k = drawn().k;
  send({ t: "wheel", ...point(e), dx: e.deltaX * step * k, dy: e.deltaY * step * k, m: mods(e) });
}, { passive: false });

// --- a finger: a tap clicks, a drag scrolls, a swipe glides on --------------------------------------------

let touch = null;
let dragged = false;                     // the last touch scrolled rather than tapped

// Where the tab's text fields are now: asked as a finger comes down, with whatever it does, and every second
// besides, as pages load and change on their own, so the answer is there when the finger lifts.
function lookForFields() {
  if (fine || !active() || document.hidden) return;
  sock.send({ t: "look", x: null, y: null, fields: true });
}
if (!fine) setInterval(lookForFields, 1000);

// A finger lifted is the tap's end, and only then may a page raise a phone's keyboard: before the tab could say what
// was tapped. So the keys take the focus, and the keyboard comes up, when the tap is on a text field the tab last
// said was there, and go down on a tap anywhere else, as on any page. Left to itself, iOS would move the focus to
// the picture, which takes no keys. (The tap itself goes to the tab in touchUp.)
live.addEventListener("touchend", (e) => {
  e.preventDefault();
  if (!active()) return;
  const t = e.changedTouches[0];
  if (fine) return keys.focus({ preventScroll: true });
  if (!t || dragged) return;
  const d = drawn();
  const x = (t.clientX - d.left) / d.width, y = (t.clientY - d.top) / d.height;
  if (fields.some(([l, top, r, b]) => x >= l && x <= r && y >= top && y <= b)) keys.focus({ preventScroll: true });
  else if (document.activeElement === keys) keys.blur();
}, { passive: false });

// A swipe glides on once the finger lifts, at the speed it had over its last SWIPE ms, slowing as a phone's own
// scrolling does (iOS's rate, GLIDE a ms). A finger that stopped before lifting, or a slow drag, does not glide; the
// next touch stops a glide, and is no tap.
const SWIPE = 100;
const GLIDE = 0.998;
let glide = 0;                           // the animation frame of a glide going on
function startGlide(vx, vy, at) {        // px a ms of this page, as the drag's own (finger up, page down)
  if (Math.hypot(vx, vy) < 0.3) return;
  let last = performance.now();
  const step = (now) => {
    const dt = Math.min(50, now - last);
    last = now;
    vx *= GLIDE ** dt;
    vy *= GLIDE ** dt;
    if (Math.hypot(vx, vy) < 0.02 || !sock || !sock.open) return void (glide = 0);
    const k = drawn().k;
    send({ t: "wheel", ...at, dx: vx * dt * k, dy: vy * dt * k });
    glide = requestAnimationFrame(step);
  };
  glide = requestAnimationFrame(step);
}

// A finger held still is a right click, as a long press is on a phone: the site's menu, or this page's.
const LONG_PRESS = 500;
function touchDown(e) {
  dragged = Boolean(glide);              // a touch that stops a glide raises no keyboard
  const stopped = Boolean(glide);
  cancelAnimationFrame(glide);
  glide = 0;
  lookForFields();
  const t = touch = { x: e.clientX, y: e.clientY, lastX: e.clientX, lastY: e.clientY, moved: false, id: e.pointerId,
    stopped, trail: [{ at: performance.now(), x: e.clientX, y: e.clientY }] };
  setTimeout(() => {
    if (touch !== t || t.moved) return;
    t.held = dragged = true;               // no tap when it lifts, and no keyboard
    asked = { x: t.x, y: t.y, at: performance.now() };
    const p = point({ clientX: t.x, clientY: t.y });
    send({ t: "move", ...p, b: 0 });
    send({ t: "down", ...p, button: "right", n: 1, b: 2 });
    send({ t: "up", ...p, button: "right", n: 1, b: 0 });
  }, LONG_PRESS);
}

function touchMove(e) {
  if (!touch || e.pointerId !== touch.id || touch.held) return;
  if (!touch.moved && Math.hypot(e.clientX - touch.x, e.clientY - touch.y) < 8) return;
  touch.moved = true;
  dragged = true;
  const k = drawn().k;
  send({ t: "wheel", ...point({ clientX: touch.x, clientY: touch.y }),
    dx: (touch.lastX - e.clientX) * k, dy: (touch.lastY - e.clientY) * k });
  touch.lastX = e.clientX;
  touch.lastY = e.clientY;
  const now = performance.now();
  touch.trail.push({ at: now, x: e.clientX, y: e.clientY });
  while (touch.trail.length > 2 && now - touch.trail[0].at > SWIPE) touch.trail.shift();
}

function touchUp(e) {
  if (!touch || e.pointerId !== touch.id) return;
  if (!touch.moved && !touch.held && !touch.stopped) {
    const p = point(e);
    send({ t: "move", ...p, b: 0 });
    send({ t: "down", ...p, button: "left", n: 1, b: 1 });
    send({ t: "up", ...p, button: "left", n: 1, b: 0 });
  }
  const now = performance.now(), from = touch.trail[0], end = touch.trail[touch.trail.length - 1];
  if (touch.moved && now - end.at < 50 && now > from.at) {     // still moving as it lifted
    startGlide((from.x - e.clientX) / (now - from.at), (from.y - e.clientY) / (now - from.at),
      point({ clientX: touch.x, clientY: touch.y }));
  }
  touch = null;
}

// --- the menu ----------------------------------------------------------------------------------------

// A right click goes to the site, and the tab says, in its next state, whether the site showed a menu of its own. If it
// did not, this page shows one where the click was: what can be done with the selection and the link it was on. No
// Paste: a click brings no clipboard, as Ctrl+V's key does, and a page may not read it.
let asked = null;                        // the last right click (a long press): where, and when
function openMenu(said) {
  const was = asked;
  asked = null;
  if (said.prevented || !was || performance.now() - was.at > 3000) return;
  const items = [];
  if (selection && editable) items.push(["Cut", () => { copy(selection); press("Delete", "Delete", 46); }]);
  if (selection) items.push(["Copy", () => copy(selection)]);
  items.push(["Select all", () => {
    for (const up of [false, true]) send({ t: "key", up, key: "a", code: "KeyA", kc: 65, text: "", loc: 0, m: 0, p: true });
  }]);
  if (said.link && full) items.push(["Open link in new tab", () => sb.call("new_tab", { url: said.link }).catch(() => {})]);
  if (said.link) items.push(["Copy link address", () => copy(said.link)]);
  menu.replaceChildren(...items.map(([label, act]) => {
    const item = document.createElement("button");
    item.type = "button";
    item.setAttribute("role", "menuitem");
    item.textContent = label;
    item.addEventListener("click", () => {
      closeMenu();
      act();
      if (fine) keys.focus({ preventScroll: true });
    });
    return item;
  }));
  menu.hidden = false;
  const r = menu.getBoundingClientRect();
  menu.style.left = Math.max(0, Math.min(was.x, innerWidth - r.width)) + "px";
  menu.style.top = Math.max(0, Math.min(was.y, innerHeight - r.height)) + "px";
}

function closeMenu() {
  menu.hidden = true;
}
for (const kind of ["pointerdown", "keydown", "wheel"]) {
  window.addEventListener(kind, (e) => { if (!menu.contains(e.target)) closeMenu(); }, true);
}
window.addEventListener("blur", closeMenu);
// The person's own browser's menu never opens over this one: the tab's Chrome on a Mac says a right click on its press,
// so this menu may be under the pointer before the person's button is let go, which is when Windows opens its menu.
menu.addEventListener("contextmenu", (e) => e.preventDefault());

// Text onto the person's clipboard from a click: the copy it raises is given the text, and not the tab's selection
// (the keys' own copy, below).
function copy(text) {
  const put = (e) => {
    e.preventDefault();
    e.stopImmediatePropagation();
    e.clipboardData.setData("text/plain", text);
  };
  document.addEventListener("copy", put, { capture: true });
  try { document.execCommand("copy"); } finally { document.removeEventListener("copy", put, { capture: true }); }
}

// --- the keyboard ------------------------------------------------------------------------------------

function keyOf(e, up, primary) {
  const shortcut = (e.ctrlKey || e.metaKey) && !(e.ctrlKey && e.altKey);    // Ctrl and Alt together is AltGr
  const text = up ? "" : e.key === "Enter" ? "\r" : e.key.length === 1 && !shortcut ? e.key : "";
  return { t: "key", up, key: e.key, code: e.code, kc: e.keyCode, text, loc: e.location, rep: e.repeat,
    m: mods(e), p: primary };
}

const SENTINEL = " ";                    // kept in the textarea, so a phone's Backspace has something to delete
function reset() {
  keys.value = SENTINEL;
  keys.setSelectionRange(1, 1);
}
reset();

keys.addEventListener("keydown", (e) => {
  if (e.isComposing || e.keyCode === 229) return;          // a phone's keyboard or an input method: input events
  const primary = mac ? e.metaKey && !e.ctrlKey : e.ctrlKey && !e.metaKey;
  const letter = e.key.length === 1 ? e.key.toLowerCase() : "";
  if (primary && !e.altKey && letter === "v") return;      // the paste event brings the person's clipboard
  if (e.key === "F5" || (primary && letter === "r")) {
    e.preventDefault();
    return send({ t: "go", to: 0 });
  }
  if (!(primary && !e.altKey && (letter === "c" || letter === "x"))) e.preventDefault();   // copy and cut fire here
  send(keyOf(e, false, primary));
});

keys.addEventListener("keyup", (e) => {
  if (e.isComposing || e.keyCode === 229) return;
  e.preventDefault();
  send(keyOf(e, true, mac ? e.metaKey && !e.ctrlKey : e.ctrlKey && !e.metaKey));
});

function press(key, code, kc) {
  send({ t: "key", up: false, key, code, kc, text: key === "Enter" ? "\r" : "", loc: 0, m: 0 });
  send({ t: "key", up: true, key, code, kc, text: "", loc: 0, m: 0 });
}

keys.addEventListener("input", (e) => {
  if (e.isComposing || e.inputType === "insertCompositionText") return;     // compositionend sends it
  if (e.inputType === "deleteContentBackward") press("Backspace", "Backspace", 8);
  else if (e.inputType === "insertLineBreak" || e.inputType === "insertParagraph") press("Enter", "Enter", 13);
  else if (e.data) send({ t: "text", text: e.data });
  reset();
});

keys.addEventListener("compositionend", (e) => {
  if (e.data) send({ t: "text", text: e.data });
  reset();
});

keys.addEventListener("paste", (e) => {
  e.preventDefault();
  const text = e.clipboardData ? e.clipboardData.getData("text/plain") : "";
  if (text.length > 100000) warn("Paste too long. Send up to 100,000 characters at once.");
  else if (text) send({ t: "text", text });
});

for (const kind of ["copy", "cut"]) {
  keys.addEventListener(kind, (e) => {
    e.preventDefault();
    if (e.clipboardData && selection) e.clipboardData.setData("text/plain", selection);
  });
}

// --- the address line --------------------------------------------------------------------------------

function showAddress(url) {
  address = url === "about:blank" ? "" : url;
  if (document.activeElement !== at) at.value = address;
}

at.addEventListener("focus", () => at.select());
at.addEventListener("blur", () => { at.value = address; });
at.addEventListener("keydown", (e) => {
  if (!active() || e.isComposing || (e.key !== "Enter" && e.key !== "Escape")) return;
  e.preventDefault();
  if (e.key === "Enter" && at.value.trim() && at.value !== address) send({ t: "open", text: at.value });
  at.value = address;
  if (fine) keys.focus({ preventScroll: true });
  else at.blur();
});

// --- back, forward and reload ------------------------------------------------------------------------

function step(to) {
  send({ t: "go", to });
  if (fine) keys.focus({ preventScroll: true });
}
back.addEventListener("click", () => step(-1));
forward.addEventListener("click", () => step(1));
again.addEventListener("click", () => step(0));

// The mouse's back and forward buttons, anywhere on the page: the tab steps, and the person's own browser, which
// would step on their release, is stopped.
for (const kind of ["pointerdown", "mousedown", "pointerup", "mouseup", "auxclick"]) {
  window.addEventListener(kind, (e) => {
    if (e.button !== 3 && e.button !== 4) return;
    e.preventDefault();
    e.stopPropagation();
    if (kind === "pointerdown") step(e.button === 3 ? -1 : 1);
  }, true);
}

// The keys that step a browser: Alt+Left and Alt+Right (Cmd+[ and Cmd+] on a Mac, and Cmd+Left and Cmd+Right there
// when no field has the focus), and a keyboard's own Back and Forward keys.
function stepOf(e) {
  if (e.key === "BrowserBack") return -1;
  if (e.key === "BrowserForward") return 1;
  const only = mac ? e.metaKey && !e.ctrlKey && !e.altKey && !e.shiftKey : e.altKey && !e.ctrlKey && !e.metaKey && !e.shiftKey;
  if (!only) return 0;
  const typing = editable || document.activeElement === at;
  if ((mac && e.key === "[") || (e.key === "ArrowLeft" && !(mac && typing))) return -1;
  if ((mac && e.key === "]") || (e.key === "ArrowRight" && !(mac && typing))) return 1;
  return 0;
}

window.addEventListener("keydown", (e) => {
  const primary = mac ? e.metaKey && !e.ctrlKey : e.ctrlKey && !e.metaKey;
  if (e.key === "F6" || (primary && !e.altKey && !e.shiftKey && e.key.toLowerCase() === "l")) {
    e.preventDefault();                  // a browser's own key for its address line: this one's
    e.stopImmediatePropagation();
    return at.focus();
  }
  // A browser's own zoom keys zoom this view (the tab's Chrome does not zoom on keys sent to it).
  const zoomKey = { "=": 1, "+": 1, "-": -1, "_": -1, "0": 0 }[e.key];
  if (primary && !e.altKey && zoomKey !== undefined) {
    e.preventDefault();
    e.stopImmediatePropagation();
    if (active()) zoomBy(zoomKey, true);
    return;
  }
  const to = stepOf(e);
  if (!to) return;
  e.preventDefault();
  e.stopImmediatePropagation();
  if (!e.repeat) step(to);
}, true);

// --- start; stop while out of sight (another page, or this popup closed: it stays loaded) ----------

function hide() {
  run++;
  closeView();                           // the socket closes, and the tab is filmed for this view no more
  tab = null;                            // nor sized to this page while it is out of sight
  if (listing) listing.return();
  listing = null;
}

let visible = true;
sb.on("seen", ({ seen }) => {
  if (seen === visible) return;
  visible = seen;
  if (!seen) return hide();
  show();
  watchTabs();
});
show();
watchTabs();
