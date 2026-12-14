// The browser page: one tab of Second Brain's browser, live, to use as any browser is used, while the agent may be
// using it too. ?tab=<name> picks the tab; with none, the one the agent last used. Nothing else is on the page: the
// picture, and one line with back, forward and where the tab is (so a sign-in page shows its real address). Back and
// forward by mouse button or key, anywhere on the page, are the tab's too, never the person's own browser's.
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
const none = document.getElementById("none");

const ctx = await sb.ready();
const asked = new URLSearchParams(ctx.url.search).get("tab") || "";
const mac = /Mac|iPhone|iPad/.test(navigator.platform);
const fine = matchMedia("(pointer: fine)").matches;

let tab = null;                          // {key, name, url}: the tab shown
let run = 0;                             // which showing this is: one that was replaced stops
let following = null;                    // the tab's address as it changes (the follow stream)
let queue = [];                          // what the person did, not yet sent
let sending = false;
let selection = "";                      // what is selected in the tab now, for the person's Ctrl+C
let editable = false;                    // whether a field in the tab has the focus (a Mac's Cmd+Left is then a key)
let clicks = { n: 0, at: 0, x: 0, y: 0, button: -1 };
let wanted = [0, 0];                     // the size this page last gave the tab

// --- showing a tab ---------------------------------------------------------------------------------

async function show() {
  const mine = ++run;
  tab = await sb.call("view", { tab: asked }).catch(() => null);
  if (mine !== run) return;
  if (!tab) {
    img.removeAttribute("src");
    bar.hidden = true;
    none.hidden = false;
    setTimeout(() => { if (mine === run) show(); }, 2000);
    return;
  }
  none.hidden = true;
  bar.hidden = false;
  at.textContent = tab.url;
  fit(true);
  img.src = await picture();
  if (fine) keys.focus({ preventScroll: true });
  if (following) following.return();
  following = sb.stream("follow", { key: tab.key });
  try {
    for await (const now of following) {
      if (mine !== run) return;
      at.textContent = now.url;
      back.disabled = !now.back;
      forward.disabled = !now.forward;
    }
  } catch {
    // the tab or the connection went: looked at again below
  }
  if (mine !== run) return;
  if (ctx.displayMode === "popup" && await sb.call("view", { tab: tab.name }).catch(() => null) === null) {
    sb.close();                          // its tab closed (a sign-in done): the popup has nothing more to show
    return;
  }
  show();
}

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

// The tab takes the size of the window onto it, so its pages lay out for it. A tab has one size: when two screens
// watch it (a computer and a phone), the one used last sets it (claim), and the other shows it letterboxed. On a
// dense screen the tab is made the window's size times the square root of the density: half way between the
// person's own size (sharp type stretched blurry) and the screen's real pixels (sharp, but small). A phone keeps
// its own size, since its type would be too small.
let fitting = 0;
function fit(now) {
  clearTimeout(fitting);
  fitting = setTimeout(() => {
    const box = screen.getBoundingClientRect();
    if (tab && box.width > 0 && box.height > 0) {
      const width = Math.floor(box.width) - 2, height = Math.floor(box.height) - 2;
      const k = fine ? Math.sqrt(window.devicePixelRatio || 1) : 1;
      wanted = [width, height].map((n) => Math.max(200, Math.min(4000, Math.round(n * k))));
      img.style.width = width + "px";
      sb.call("fit", { key: tab.key, width: wanted[0], height: wanted[1] }).catch(() => {});
    }
  }, now ? 0 : 200);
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
    const got = await sb.call("input", { key: tab.key, events: batch });
    if (got.cursor) img.style.cursor = got.cursor;
    if (typeof got.selection === "string") selection = got.selection;
    if (typeof got.editable === "boolean") editable = got.editable;
    if (!fine && got.editable === false && document.activeElement === keys) keys.blur();   // a phone's keyboard down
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
  keys.focus({ preventScroll: true });
  claim();
  if (e.pointerType === "touch") return touchDown(e);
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

function touchDown(e) {
  touch = { x: e.clientX, y: e.clientY, lastX: e.clientX, lastY: e.clientY, moved: false, id: e.pointerId };
}

function touchMove(e) {
  if (!touch || e.pointerId !== touch.id) return;
  if (!touch.moved && Math.hypot(e.clientX - touch.x, e.clientY - touch.y) < 8) return;
  touch.moved = true;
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

// --- back and forward ----------------------------------------------------------------------------------

function step(to) {
  send({ t: "go", to });
  if (fine) keys.focus({ preventScroll: true });
}
back.addEventListener("click", () => step(-1));
forward.addEventListener("click", () => step(1));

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
  if ((mac && e.key === "[") || (e.key === "ArrowLeft" && !(mac && editable))) return -1;
  if ((mac && e.key === "]") || (e.key === "ArrowRight" && !(mac && editable))) return 1;
  return 0;
}

window.addEventListener("keydown", (e) => {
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
}

sb.on("seen", ({ seen }) => (seen ? show() : hide()));
show();
