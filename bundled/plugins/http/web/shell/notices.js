// The right end of the bar: "Notifications", which opens the list of notices, and for a moment a toast: beside it on a
// wide screen, in its place on a narrow one (shell.css).
// Notices are kept on this device, so a reload keeps them. A notice marked quiet (a new page) comes with no toast: the
// count on "Notifications" says it came. This device's own (the web app was updated) are added with note().
// At the top of the list, when the push plugin runs: whether this device gets notifications with the app closed, and
// the buttons to turn them on, test them or turn them off (push.js).

import * as events from "./events.js";
import * as keep from "./keep.js";
import * as push from "./push.js";
import { h } from "./dom.js";

const MAX = 50;
const LINK = /\[([^\]\n]+)\]\(([^)\s]+)\)/g;                     // [label](address), as in markdown
const GOES = /^(\/(?!\/)(?!api(\/|\?|#|$))|https?:\/\/)/i;          // a page here ("/settings?key=x"), or a site
const panel = document.getElementById("notices");
const bell = document.getElementById("bell");
const slot = document.getElementById("toast");
const up = [];                        // the toasts not yet gone, oldest first; the newest is shown
const device = h("div", { class: "notice-device" });   // this device's notifications (drawDevice)
device.hidden = true;

// A message in the bar, by "Notifications", for a few seconds; a tap closes it (or does 'open', if given).
// With actions ([{label, run}]) it stays until one is chosen or it is dismissed, both after it in brackets ("This page
// was updated (reload, dismiss)"): for a question about what is on
// screen ("This page was updated"), not a record of what happened, which is a notice. Returns a handle:
// .remove() takes it away, .isConnected says whether it is still up.
export function toast(text, kind = "info", actions = [], open = null) {
  const t = {
    text, kind, actions, open,
    remove() {
      const at = up.indexOf(t);
      if (at < 0) return;
      up.splice(at, 1);
      clearTimeout(t.timer);
      draw();
    },
    get isConnected() { return up.includes(t); },
  };
  up.push(t);
  if (!actions.length) t.timer = setTimeout(() => t.remove(), kind === "error" ? 8000 : 5000);
  draw(true);
  return t;
}

// The newest toast in the slot, or none.
function draw(fresh = false) {
  const t = up[up.length - 1];
  slot.hidden = !t;
  if (!t) return slot.replaceChildren();
  const tap = () => {
    t.remove();
    if (t.open) t.open();
  };
  slot.className = `bar-toast ${t.kind}${fresh ? " fresh" : ""}`;
  slot.setAttribute("role", t.kind === "error" ? "alert" : "status");
  slot.replaceChildren(
    t.actions.length ? h("span", { class: "toast-text", title: t.text }, h("span", {}, t.text.replace(/\.$/, "")))
      : h("button", { type: "button", class: "bar-text toast-text", title: t.text, onclick: tap }, h("span", {}, t.text)),
    ...(t.actions.length ? [h("span", { class: "toast-actions" }, "(",
      ...[...t.actions, { label: "dismiss", run: () => {} }].flatMap((a, i) => [i ? ", " : "",
        h("button", { type: "button", class: "bar-text toast-action", onclick: () => { t.remove(); a.run(); } }, a.label)]),
      ")")] : []));
  if (fresh) {
    void slot.offsetWidth;             // start the flash again for a toast that replaced another
    slot.classList.add("fresh");
  }
}

export function start() {
  // Another tab of this browser kept a notice, or read them: show the same list and count here.
  addEventListener("storage", (event) => {
    if (event.key && event.key.startsWith("sb.keep.notices")) list();
  });
  events.on("notice", (notice, id) => {
    const kept = keep.get("notices", []);
    if (id && kept.some((n) => n.id === id)) return;     // replayed after a reconnect: already here
    const text = describe(notice);
    keep.set("notices", [{ id, text, url: notice.url || "", time: Date.now() }, ...kept].slice(0, MAX));
    keep.set("notices.unread", keep.get("notices.unread", 0) + 1);
    if (!notice.quiet) toast(plain(text), "info", [], () => openList(true));
    list();
  });
  // A reload was offered and this tab is the reload, or another tab's: the offer is done with.
  const kept = keep.get("notices", []);
  if (kept.some((n) => n.reload)) {
    keep.set("notices", kept.filter((n) => !n.reload));
    keep.set("notices.unread", Math.max(0, keep.get("notices.unread", 0) - kept.filter((n) => n.reload && n.unread).length));
  }
  bell.addEventListener("click", () => openList(panel.hidden));
  panel.addEventListener("click", (event) => {             // a link followed: the list goes
    if (event.target.closest && event.target.closest("a")) openList(false);
  });
  addEventListener("keydown", (event) => {
    if (event.key === "Escape" && !panel.hidden && !event.defaultPrevented) {
      event.preventDefault();                              // used: not a popup's Escape too
      openList(false);
    }
  });
  document.addEventListener("click", (event) => {         // a tap anywhere else closes it (the path: a toast tapped
    const path = event.composedPath();                     // is gone from the page by now)
    if (!panel.hidden && ![panel, bell, slot].some((el) => path.includes(el))) openList(false);
  });
  addEventListener("blur", () => openList(false));       // a tap into the page's frame
  list();
}

// A notice of this device's own, quiet: reload: true gives it a Reload button, and it goes once the shell loads again.
// One with the same text already in the list is left as it is.
export function note(text, { reload = false } = {}) {
  const kept = keep.get("notices", []);
  if (kept.some((n) => n.text === text)) return;
  keep.set("notices", [{ id: "", text, url: "", time: Date.now(), reload, unread: true }, ...kept].slice(0, MAX));
  keep.set("notices.unread", keep.get("notices.unread", 0) + 1);
  list();
}

function openList(open) {
  panel.hidden = !open;
  if (open) drawDevice();
  bell.setAttribute("aria-expanded", String(open));
  if (open) {
    keep.set("notices.unread", 0);
    const kept = keep.get("notices", []);
    if (kept.some((n) => n.unread)) keep.set("notices", kept.map(({ unread, ...n }) => n));
    for (const t of up.filter((t) => t.open)) t.remove();   // the notices' own toasts: the list has them all
  }
  list();
}

function describe(notice) {
  return notice.title || notice.text || notice.body || notice.message || "Something needs your attention";
}

function list() {
  const kept = keep.get("notices", []);
  const unread = keep.get("notices.unread", 0);
  bell.textContent = unread ? `Notifications (${unread})` : "Notifications";
  bell.classList.toggle("unread", unread > 0);
  if (panel.hidden) return;
  panel.replaceChildren(
    device,
    kept.length
      ? h("ul", {}, kept.map((n) => h("li", {},
        h("span", { class: "notice-time" }, when(n.time)),
        GOES.test(n.url || "") && !n.text.match(LINK) ? h("a", { href: n.url }, n.text) : h("span", {}, linked(n.text)),
        n.reload ? h("button", { type: "button", class: "bar-text notice-act", onclick: () => location.reload() }, "Reload") : "")))
      : h("p", { class: "notice-none" }, "Nothing yet."),
    ...(kept.length ? [h("button", { type: "button", class: "bar-text notice-clear", onclick: () => { keep.set("notices", []); list(); } }, "Clear")] : []));
}

// A notice's text with its [label](address) links made links: only to a page here or to a site, which opens in a
// new tab; any other is left as it was written. Text stays text (h puts it in as text).
function linked(text) {
  const out = [];
  let at = 0;
  for (const m of text.matchAll(LINK)) {
    out.push(text.slice(at, m.index), GOES.test(m[2])
      ? h("a", m[2].startsWith("/") ? { href: m[2] } : { href: m[2], target: "_blank", rel: "noopener noreferrer" }, m[1]) : m[0]);
    at = m.index + m[0].length;
  }
  out.push(text.slice(at));
  return out;
}

// The same without the addresses, for a toast (a tap on it opens the list, where the links are).
const plain = (text) => text.replace(LINK, (whole, label, href) => (GOES.test(href) ? label : whole));

// "14:05" today, "Nov 30 14:05" before.
function when(time) {
  const d = new Date(time);
  const clock = d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  return d.toDateString() === new Date().toDateString() ? clock : `${d.toLocaleDateString([], { month: "short", day: "numeric" })} ${clock}`;
}

// This device's line at the top of the list: nothing without the push plugin (or in a browser with no push); in
// Safari on an iPhone, how to get the Home Screen app; else on or off, with its buttons. 'said' is what the last
// button press came to.
async function drawDevice(said = "") {
  let s;
  try {
    s = await push.state();
  } catch (error) {
    s = { available: false, why: "browser" };
  }
  const button = (label, run) => h("button", { type: "button", class: "bar-text notice-act", onclick: () => act(run) }, label);
  const parts = !s.available && s.why === "home"
    ? [h("span", {}, "For notifications on this device, open Second Brain from the Home Screen (Share, then Add to Home Screen).")]
    : !s.available ? null
    : s.permission === "denied"
      ? [h("span", {}, "Notifications are blocked for Second Brain on this device: allow them in its settings.")]
      : s.subscribed
        ? [h("span", {}, "This device gets notifications."), button("Test", () => push.test(s.endpoint).then(sent)),
          button("Turn off", () => push.turnOff().then(() => "Turned off."))]
        : [h("span", {}, "Notifications on this device are off."), button("Turn on", () => push.turnOn().then(sent))];
  device.hidden = !parts;
  if (parts) device.replaceChildren(...parts, ...(said ? [h("span", { class: "notice-said" }, said)] : []));
}

async function act(run) {
  let said;
  try {
    said = await run();
  } catch (error) {
    said = `Could not: ${error.message || error}`;
  }
  drawDevice(said);
}

// What a send came to, in words: "Sent." or why not.
function sent(results) {
  const all = Array.isArray(results) ? results : [results];
  const bad = all.filter((r) => r && !r.ok);
  return !all.length ? "No device to send to." : bad.length ? `Not sent: ${bad.map((r) => r.text).join("; ")}` : "Sent.";
}
