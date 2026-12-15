// The browser page: Second Brain's browser, live, to use as any browser is used, while the agent may be using it
// too. ?tab=<name> picks the tab; with none, the one the agent last used. Nothing else is on the page: the tab strip
// (every tab open, + for a new one, x to close one; the page itself only, since a popup shows one tab, the one a
// chat card or a sign-in opened it on), the picture, and one line with back, forward, reload, the address (so a
// sign-in page shows its real one, and to type another: Enter goes, Escape leaves it) and the zoom. The tab shown is
// the person's to pick: it stays when the agent moves to another. Back and forward by mouse button or key, anywhere
// on the page, are the tab's too, never the person's own browser's.
//
// The picture is the tab filmed (the plugin's picture member, read through sb.url as a live JPEG stream: each frame
// is the newest the network can carry). What the person does goes to the plugin's input member in batches, in order,
// one batch at a time: pointer moves and scrolling that pile up while one is on its way are merged into one. Keys
// land in a hidden textarea, which also gives a phone its keyboard, input methods their compositions, and the
// person's clipboard its paste and copy (the tab's selection comes back with each batch).

const screen = document.getElementById("screen");
const img = document.getElementById("live");
const keys = document.getElementById("keys");
const at = document.getElementById("at");
const bar = document.getElementById("bar");
const back = document.getElementById("back");
const forward = document.getElementById("forward");
const again = document.getElementById("again");
const none = document.getElementById("none");
const smaller = document.getElementById("smaller");
const larger = document.getElementById("larger");
const level = document.getElementById("zoom");
const strip = document.getElementById("strip");
const list = document.getElementById("tabs");
const plus = document.getElementById("plus");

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
let following = null;                    // the tab's address as it changes (the follow stream)
let queue = [];                          // what the person did, not yet sent
let sending = false;
let selection = "";                      // what is selected in the tab now, for the person's Ctrl+C
let editable = false;                    // whether a field in the tab has the focus (a Mac's Cmd+Left is then a key)
let clicks = { n: 0, at: 0, x: 0, y: 0, button: -1 };
let wanted = [0, 0];                     // the size this page last gave the tab
let fields = [];                         // a phone's: where the tab's text fields are, for its keyboard (touchend)
let address = "";                        // where the tab is: the address line shows it unless the person is typing

// --- showing a tab ---------------------------------------------------------------------------------

async function show() {
  const mine = ++run;
  fields = [];
  tab = await sb.call("view", { tab: chosen.name, key: chosen.key }).catch(() => null);
  if (mine !== run) return;
  if (!tab && full && (chosen.key || chosen.name)) return choose(null);   // it closed: the latest instead
  drawTabs();
  if (!tab) {
    img.removeAttribute("src");
    bar.hidden = true;
    none.hidden = false;
    setTimeout(() => { if (mine === run) show(); }, 2000);
    return;
  }
  chosen = { key: tab.key, name: tab.name };
  lookForFields();
  none.hidden = true;
  bar.hidden = false;
  showAddress(tab.url);
  await fitNow();                        // first: a new tab's first picture is of the window it opened in, and Safari
  if (mine !== run) return;              // keeps the shape of a live picture's first frame
  img.src = await picture();
  if (fine && document.activeElement !== at) keys.focus({ preventScroll: true });
  if (following) following.return();
  following = sb.stream("follow", { key: tab.key });
  let broke = false;
  try {
    for await (const now of following) {
      if (mine !== run) return;
      showAddress(now.url);
      back.disabled = !now.back;
      forward.disabled = !now.forward;
    }
  } catch {
    broke = true;                        // the tab or the connection went, or the stream was refused: looked at again
  }                                      // below, after a pause, or a refusal would open a new picture without end
  if (broke) await new Promise((resolve) => setTimeout(resolve, 2000));
  if (mine !== run) return;
  if (!full && await sb.call("view", { key: tab.key }).catch(() => null) === null) {
    sb.close();                          // its tab closed (a sign-in done): the popup has nothing more to show
    return;
  }
  show();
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

function drawTabs() {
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
    pick.append(Object.assign(document.createElement("span"), { className: "tab-name", textContent: label }));
    pick.addEventListener("click", () => { if (!tab || t.key !== tab.key) choose(t); });
    const shut = document.createElement("button");
    shut.type = "button";
    shut.className = "tab-close";
    shut.title = "Close";
    shut.setAttribute("aria-label", "Close " + label);
    shut.innerHTML = CROSS;
    shut.addEventListener("click", () => {
      sb.call("close_tab", { key: t.key }).catch(() => {});
      if (fine) keys.focus({ preventScroll: true });     // the keys go back to the tab, not a button soon gone
    });
    item.append(pick, shut);
    return item;
  }));
}

plus.addEventListener("click", async () => {
  const t = await sb.call("new_tab").catch(() => null);
  if (!t) return;
  at.value = "";
  at.focus();                            // the address line, empty, for where it should go
  choose(t);
});

// A picture that broke (the connection dropped): asked for again, if this is still the tab shown.
img.addEventListener("error", () => {
  const mine = run;
  setTimeout(async () => {
    if (mine === run && tab) img.src = await picture();
  }, 1000);
});

// An address of its own each time (n): the same one again would hand the <img> the reading it let go of.
let pictures = 0;
function picture() {
  return sb.url("picture", { key: tab.key, n: ++pictures });
}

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
  smaller.disabled = z === ZOOMS[0];
  larger.disabled = z === ZOOMS[ZOOMS.length - 1];
  fit(true);
}
function zoomBy(to) {
  zoomTo(to === 0 ? usual : ZOOMS[Math.max(0, Math.min(ZOOMS.length - 1, ZOOMS.indexOf(zoom) + to))]);
  if (fine) keys.focus({ preventScroll: true });       // the keys go back to the tab
}
smaller.addEventListener("click", () => zoomBy(-1));
larger.addEventListener("click", () => zoomBy(1));
level.addEventListener("click", () => zoomBy(0));

// The tab takes the size of the window onto it, at the zoom, so its pages lay out for it. A tab has one size: when
// two screens watch it (a computer and a phone), the one used last sets it (claim), and the other shows it
// letterboxed.
let fitting = 0;
let tall = 0;                            // a phone's: the window's height with no keyboard up
function fit(now) {
  clearTimeout(fitting);
  fitting = setTimeout(fitNow, now ? 0 : 200);
}

async function fitNow() {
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
  img.style.width = width + "px";
  try {
    await sb.call("fit", { key: tab.key, width: wanted[0], height: wanted[1] });
    setTimeout(lookForFields, 300);      // the tab's page laid out anew
  } catch {
    // the tab closed: show() notices
  }
}

// Whether the picture shown is still of another size than this page gave the tab: another screen's, or one from
// before the window changed. A click on it would land where the tab no longer is, so it is not sent.
function stale() {
  return Math.abs(img.naturalWidth - wanted[0]) > 2 || Math.abs(img.naturalHeight - wanted[1]) > 2;
}

// The person reaches for the tab here (the pointer comes onto it, a finger touches it): it takes this page's size.
function claim() {
  if (tab && stale()) fit(true);
}
new ResizeObserver(() => fit(false)).observe(screen);
if (!fine) {                             // a phone's keyboard gone: the window is its whole height again
  for (const field of [at, keys]) field.addEventListener("blur", () => setTimeout(() => fit(true), 400));
  if (window.visualViewport) visualViewport.addEventListener("resize", () => fit(false));
}
zoomTo(zoom);

// --- sending what the person does --------------------------------------------------------------------

function send(ev) {
  const last = queue[queue.length - 1];
  if (ev.t === "move" && last && last.t === "move") queue[queue.length - 1] = ev;
  else if (ev.t === "wheel" && last && last.t === "wheel") { last.dx += ev.dx; last.dy += ev.dy; }
  else queue.push(ev);
  pump();
}

async function pump() {
  if (sending || !queue.length || !tab) return;
  sending = true;
  const batch = queue;
  queue = [];
  try {
    const got = await sb.call("input", { key: tab.key, events: batch, fields: !fine });
    if (got.fields) fields = got.fields;
    if (got.cursor) img.style.cursor = got.cursor;
    if (typeof got.selection === "string") selection = got.selection;
    if (typeof got.editable === "boolean") editable = got.editable;
    // A phone's keyboard goes down when a press or a key left no field with the focus. Not on a reply to a move alone:
    // a tap's move can go ahead of its press, and the field is not yet focused when it is answered.
    const acted = batch.some((ev) => ev.t === "down" || ev.t === "key");
    if (!fine && acted && got.editable === false && document.activeElement === keys) keys.blur();
  } catch {
    // the tab closed under it: show() notices
  }
  sending = false;
  pump();
}

// The picture as drawn: inside the <img>, letterboxed when another screen sized the tab; k is the tab's CSS pixels
// to one of this page's.
function drawn() {
  const r = img.getBoundingClientRect();
  const nw = img.naturalWidth || r.width, nh = img.naturalHeight || r.height;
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
let pressed = false;                     // a button's press was sent, so its release is too

img.addEventListener("pointerenter", claim);

img.addEventListener("pointerdown", (e) => {
  e.preventDefault();
  claim();
  if (e.pointerType === "touch") return touchDown(e);
  keys.focus({ preventScroll: true });
  if (e.button === 3 || e.button === 4) return;            // the tab's back and forward (below)
  if (stale()) return;
  pressed = true;
  img.setPointerCapture(e.pointerId);
  const p = point(e);
  const again = e.button === clicks.button && e.timeStamp - clicks.at < 500
    && Math.abs(e.clientX - clicks.x) < 5 && Math.abs(e.clientY - clicks.y) < 5;
  clicks = { n: again ? clicks.n + 1 : 1, at: e.timeStamp, x: e.clientX, y: e.clientY, button: e.button };
  send({ t: "down", ...p, button: BUTTONS[e.button] || "left", n: clicks.n, b: e.buttons, m: mods(e) });
});

img.addEventListener("pointermove", (e) => {
  if (e.pointerType === "touch") return touchMove(e);
  send({ t: "move", ...point(e), b: e.buttons, m: mods(e) });
});

img.addEventListener("pointerup", (e) => {
  if (e.pointerType === "touch") return touchUp(e);
  if (e.button === 3 || e.button === 4 || !pressed) return;
  pressed = e.buttons !== 0;
  send({ t: "up", ...point(e), button: BUTTONS[e.button] || "left", n: clicks.n, b: e.buttons, m: mods(e) });
});

img.addEventListener("contextmenu", (e) => e.preventDefault());      // a right click is the tab's

img.addEventListener("wheel", (e) => {
  e.preventDefault();
  const step = e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? screen.clientHeight : 1;
  const k = drawn().k;
  send({ t: "wheel", ...point(e), dx: e.deltaX * step * k, dy: e.deltaY * step * k, m: mods(e) });
}, { passive: false });

// --- a finger: a tap clicks, a drag scrolls ----------------------------------------------------------

let touch = null;
let dragged = false;                     // the last touch scrolled rather than tapped

// Where the tab's text fields are now: asked as a finger comes down, with whatever it does, and every second
// besides, as pages load and change on their own, so the answer is there when the finger lifts.
function lookForFields() {
  if (fine || !tab || document.hidden) return;
  sb.call("input", { key: tab.key, events: [], fields: true }).then((got) => {
    if (got.fields) fields = got.fields;
  }, () => {});
}
if (!fine) setInterval(lookForFields, 1000);

// A finger lifted is the tap's end, and only then may a page raise a phone's keyboard: before the tab could say what
// was tapped. So the keys take the focus, and the keyboard comes up, when the tap is on a text field the tab last
// said was there, and go down on a tap anywhere else, as on any page. Left to itself, iOS would move the focus to
// the picture, which takes no keys. (The tap itself goes to the tab in touchUp.)
img.addEventListener("touchend", (e) => {
  e.preventDefault();
  const t = e.changedTouches[0];
  if (fine) return keys.focus({ preventScroll: true });
  if (!t || dragged) return;
  const d = drawn();
  const x = (t.clientX - d.left) / d.width, y = (t.clientY - d.top) / d.height;
  if (fields.some(([l, top, r, b]) => x >= l && x <= r && y >= top && y <= b)) keys.focus({ preventScroll: true });
  else if (document.activeElement === keys) keys.blur();
}, { passive: false });

function touchDown(e) {
  dragged = false;
  lookForFields();
  touch = { x: e.clientX, y: e.clientY, lastX: e.clientX, lastY: e.clientY, moved: false, id: e.pointerId };
}

function touchMove(e) {
  if (!touch || e.pointerId !== touch.id) return;
  if (!touch.moved && Math.hypot(e.clientX - touch.x, e.clientY - touch.y) < 8) return;
  touch.moved = true;
  dragged = true;
  const k = drawn().k;
  send({ t: "wheel", ...point({ clientX: touch.x, clientY: touch.y }),
    dx: (touch.lastX - e.clientX) * k, dy: (touch.lastY - e.clientY) * k });
  touch.lastX = e.clientX;
  touch.lastY = e.clientY;
}

function touchUp(e) {
  if (!touch || e.pointerId !== touch.id) return;
  if (!touch.moved && !stale()) {
    const p = point(e);
    send({ t: "move", ...p, b: 0 });
    send({ t: "down", ...p, button: "left", n: 1, b: 1 });
    send({ t: "up", ...p, button: "left", n: 1, b: 0 });
  }
  touch = null;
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
  if (text) send({ t: "text", text });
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
  if (e.isComposing || (e.key !== "Enter" && e.key !== "Escape")) return;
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
  const to = stepOf(e);
  if (!to) return;
  e.preventDefault();
  e.stopImmediatePropagation();
  if (!e.repeat) step(to);
}, true);

// --- start; stop while out of sight (another page, or this popup closed: it stays loaded) ----------

function hide() {
  run++;
  if (following) following.return();
  following = null;
  img.removeAttribute("src");            // the picture's connection closes, and the tab is filmed no more
  tab = null;                            // nor sized to this page while it is out of sight
  queue = [];
  if (listing) listing.return();
  listing = null;
}

sb.on("seen", ({ seen }) => {
  if (!seen) return hide();
  show();
  watchTabs();
});
show();
watchTabs();
