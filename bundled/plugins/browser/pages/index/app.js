// The browser page: one tab of Second Brain's browser, live, to use as any browser is used, while the agent may be
// using it too. ?tab=<name> picks the tab; with none, the one the agent last used. Nothing else is on the page: the
// picture, and one line saying where the tab is (so a sign-in page shows its real address).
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
let clicks = { n: 0, at: 0, x: 0, y: 0, button: -1 };

// --- showing a tab ---------------------------------------------------------------------------------

async function show() {
  const mine = ++run;
  tab = await sb.call("view", { tab: asked }).catch(() => null);
  if (mine !== run) return;
  if (!tab) {
    img.removeAttribute("src");
    at.textContent = "";
    none.hidden = false;
    setTimeout(() => { if (mine === run) show(); }, 2000);
    return;
  }
  none.hidden = true;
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

// The tab takes the size of the window onto it, so its pages lay out as they would for the person.
let fitting = 0;
function fit(now) {
  clearTimeout(fitting);
  fitting = setTimeout(() => {
    const box = screen.getBoundingClientRect();
    if (tab && box.width > 0 && box.height > 0) {
      sb.call("fit", { key: tab.key, width: Math.floor(box.width) - 2, height: Math.floor(box.height) - 2,
        scale: Math.min(2, window.devicePixelRatio || 1) }).catch(() => {});
    }
  }, now ? 0 : 200);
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
    if (!fine && got.editable === false && document.activeElement === keys) keys.blur();   // a phone's keyboard down
  } catch {
    // the tab closed under it: show() notices
  }
  sending = false;
  pump();
}

// Where the pointer is, as fractions of the picture.
function point(e) {
  const r = img.getBoundingClientRect();
  return { x: (e.clientX - r.left) / r.width, y: (e.clientY - r.top) / r.height };
}

function mods(e) {
  return (e.altKey ? 1 : 0) | (e.ctrlKey ? 2 : 0) | (e.metaKey ? 4 : 0) | (e.shiftKey ? 8 : 0);
}

// --- the mouse ---------------------------------------------------------------------------------------

const BUTTONS = ["left", "middle", "right"];

img.addEventListener("pointerdown", (e) => {
  e.preventDefault();
  keys.focus({ preventScroll: true });
  if (e.pointerType === "touch") return touchDown(e);
  if (e.button === 3 || e.button === 4) return send({ t: "go", to: e.button === 3 ? -1 : 1 });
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
  if (e.button === 3 || e.button === 4) return;
  send({ t: "up", ...point(e), button: BUTTONS[e.button] || "left", n: clicks.n, b: e.buttons, m: mods(e) });
});

img.addEventListener("contextmenu", (e) => e.preventDefault());      // a right click is the tab's

img.addEventListener("wheel", (e) => {
  e.preventDefault();
  const step = e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? screen.clientHeight : 1;
  send({ t: "wheel", ...point(e), dx: e.deltaX * step, dy: e.deltaY * step, m: mods(e) });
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
  const r = img.getBoundingClientRect();
  const k = (img.naturalWidth || r.width) / r.width / Math.min(2, window.devicePixelRatio || 1);
  send({ t: "wheel", ...point({ clientX: touch.x, clientY: touch.y }),
    dx: (touch.lastX - e.clientX) * k, dy: (touch.lastY - e.clientY) * k });
  touch.lastX = e.clientX;
  touch.lastY = e.clientY;
}

function touchUp(e) {
  if (!touch || e.pointerId !== touch.id) return;
  if (!touch.moved) {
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
  if (e.altKey && !primary && (e.key === "ArrowLeft" || e.key === "ArrowRight") && !mac) {
    e.preventDefault();
    return send({ t: "go", to: e.key === "ArrowLeft" ? -1 : 1 });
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

// --- start; stop while out of sight (another page, or this popup closed: it stays loaded) ----------

function hide() {
  run++;
  if (following) following.return();
  following = null;
  img.removeAttribute("src");            // the picture's connection closes, and the tab is filmed no more
}

sb.on("seen", ({ seen }) => (seen ? show() : hide()));
show();
