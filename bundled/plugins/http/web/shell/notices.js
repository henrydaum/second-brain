// The right end of the bar: "Notifications", which opens the list of notices, and for a moment a toast: beside it on a
// wide screen, in its place on a narrow one (shell.css).
// Notices are kept on this device, so a reload keeps them. None comes with a toast: the count on "Notifications" says
// it came, and cards.js shows what became of a plugin or a page. This device's own (the web app was updated) are added with note(). A toast is only for an urgent error.

import * as cards from "./cards.js";
import * as events from "./events.js";
import * as keep from "./keep.js";
import { h } from "./dom.js";

const MAX = 50;
const LINK = /\[([^\]\n]+)\]\(([^)\s]+)\)/g;                     // [label](address), as in markdown
const GOES = /^(\/(?![\/\\])(?!api(\/|\?|#|$))|https?:\/\/)/i;          // a page here ("/settings?key=x"), or a site
const goes = (url) => (url.startsWith("/") ? { href: url } : { href: url, target: "_blank", rel: "noopener noreferrer" });   // a site: in a new tab
const panel = document.getElementById("notices");
const bell = document.getElementById("bell");
const slot = document.getElementById("toast");
const up = [];                        // the toasts not yet gone, oldest first; the newest is shown

// An urgent error, in the bar by "Notifications": what the person just did failed, or the page on screen broke. It
// stays a few seconds; a tap closes it. With actions ([{label, run}]) it stays until one is chosen or it is
// dismissed, both after it in brackets ("Tools: x is not defined (reload, dismiss)"). Anything else is a notice.
// Returns a handle: .remove() takes it away, .isConnected says whether it is still up.
export function toast(text, actions = []) {
  const t = {
    text, actions,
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
  if (!actions.length) t.timer = setTimeout(() => t.remove(), 8000);
  draw(true);
  return t;
}

// The newest toast in the slot, or none.
function draw(fresh = false) {
  const t = up[up.length - 1];
  slot.hidden = !t;
  if (!t) return slot.replaceChildren();
  slot.className = `bar-toast${fresh ? " fresh" : ""}`;
  slot.setAttribute("role", "alert");
  slot.replaceChildren(
    t.actions.length ? h("span", { class: "toast-text", title: t.text }, h("span", {}, t.text.replace(/\.$/, "")))
      : h("button", { type: "button", class: "bar-text toast-text", title: t.text, onclick: () => t.remove() }, h("span", {}, t.text)),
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
    list();
    cards.tell(notice, id);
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

// A notice of this device's own: reload: {plugin, title} (of the page to load again; {} for the web app itself) gives it
// a Reload button, here and in a card, and it goes once the shell loads again. One with the same text already in the
// list is left as it is.
export function note(text, { reload = null } = {}) {
  const kept = keep.get("notices", []);
  if (kept.some((n) => n.text === text)) return;
  keep.set("notices", [{ id: "", text, url: "", time: Date.now(), reload: Boolean(reload), unread: true }, ...kept].slice(0, MAX));
  keep.set("notices.unread", keep.get("notices.unread", 0) + 1);
  list();
  if (reload) cards.reload(reload.plugin || "", reload.title || "");
}

// The page a reload was offered of was made afresh, or left: its notice and its card go.
export function settle(text, { plugin, title }) {
  const kept = keep.get("notices", []);
  const [gone] = kept.filter((n) => n.reload && n.text === text);
  if (gone) {
    keep.set("notices", kept.filter((n) => n !== gone));
    if (gone.unread) keep.set("notices.unread", Math.max(0, keep.get("notices.unread", 0) - 1));
    list();
  }
  cards.settle(plugin, title);
}

function openList(open) {
  panel.hidden = !open;
  bell.setAttribute("aria-expanded", String(open));
  if (open) {
    keep.set("notices.unread", 0);
    const kept = keep.get("notices", []);
    if (kept.some((n) => n.unread)) keep.set("notices", kept.map(({ unread, ...n }) => n));
  }
  list();
}

// "Main chat: the start of its answer", or what there is of a title and a text.
function describe(notice) {
  const words = notice.text || notice.body || notice.message || "";
  if (notice.title && words) return `${notice.title}: ${words}`;
  return notice.title || words || "Something needs your attention";
}

function list() {
  const kept = keep.get("notices", []);
  const unread = keep.get("notices.unread", 0);
  bell.textContent = unread ? `Notifications (${unread})` : "Notifications";
  bell.classList.toggle("unread", unread > 0);
  if (panel.hidden) return;
  panel.replaceChildren(
    kept.length
      ? h("ul", {}, kept.map((n) => h("li", {},
        h("span", { class: "notice-time" }, when(n.time)),
        GOES.test(n.url || "") && !n.text.match(LINK) ? h("a", goes(n.url), n.text) : h("span", {}, linked(n.text)),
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
    out.push(text.slice(at, m.index), GOES.test(m[2]) ? h("a", goes(m[2]), m[1]) : m[0]);
    at = m.index + m[0].length;
  }
  out.push(text.slice(at));
  return out;
}

// The same without the addresses, for a toast (a tap on it opens the list, where the links are).

// "14:05" today, "Nov 30 14:05" before.
function when(time) {
  const d = new Date(time);
  const clock = d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  return d.toDateString() === new Date().toDateString() ? clock : `${d.toLocaleDateString([], { month: "short", day: "numeric" })} ${clock}`;
}
