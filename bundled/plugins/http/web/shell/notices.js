// Toasts, and the notices panel behind the bell. Notices are kept on this device, so a reload keeps them.

import * as events from "./events.js";
import * as keep from "./keep.js";
import { h } from "./dom.js";

const MAX = 50;
const toasts = document.getElementById("toasts");
const panel = document.getElementById("notices");
const bell = document.getElementById("bell");
const count = document.getElementById("bell-count");

// A message at the foot of the screen; a tap closes it. With actions ([{label, run}]) it stays until one is
// chosen or it is closed, and has a Close button: for a question about what is on screen ("This page was
// updated"), not a record of what happened, which is a notice. Returns the element (el.remove() takes it away).
export function toast(text, kind = "info", actions = []) {
  const el = h("div", { class: `toast ${kind}`, role: kind === "error" ? "alert" : "status",
    onclick: actions.length ? undefined : () => el.remove() },
  h("span", {}, text),
  actions.length ? h("span", { class: "toast-actions" },
    actions.map((a) => h("button", { type: "button", onclick: () => { el.remove(); a.run(); } }, a.label)),
    h("button", { type: "button", class: "secondary", onclick: () => el.remove() }, "Close")) : null);
  toasts.append(el);
  if (!actions.length) setTimeout(() => el.remove(), kind === "error" ? 8000 : 5000);
  return el;
}

export function start() {
  // Another tab of this browser kept a notice, or read them: show the same list and count here.
  addEventListener("storage", (event) => {
    if (event.key && event.key.startsWith("sb.keep.notices")) draw();
  });
  events.on("notice", (notice, id) => {
    const kept = keep.get("notices", []);
    if (id && kept.some((n) => n.id === id)) return;     // replayed after a reconnect: already here
    const text = describe(notice);
    keep.set("notices", [{ id, text, url: notice.url || "", time: Date.now() }, ...kept].slice(0, MAX));
    keep.set("notices.unread", keep.get("notices.unread", 0) + 1);
    toast(text);
    draw();
  });
  bell.addEventListener("click", () => {
    panel.hidden = !panel.hidden;
    bell.setAttribute("aria-expanded", String(!panel.hidden));
    if (!panel.hidden) keep.set("notices.unread", 0);
    draw();
  });
  draw();
}

function describe(notice) {
  return notice.title || notice.text || notice.body || notice.message || "Something needs your attention";
}

function draw() {
  const kept = keep.get("notices", []);
  const unread = keep.get("notices.unread", 0);
  count.textContent = unread ? ` ${unread}` : "";
  if (panel.hidden) return;
  panel.replaceChildren(
    h("div", { class: "panel-head" },
      h("h2", {}, "Notices"),
      kept.length ? h("button", { type: "button", class: "ghost", onclick: () => { keep.set("notices", []); draw(); } }, "Clear") : null),
    kept.length
      ? h("ul", { class: "list" }, kept.map((n) => h("li", {},
        n.url ? h("a", { href: n.url }, n.text) : n.text,
        h("span", { class: "muted time" }, new Date(n.time).toLocaleString()))))
      : h("p", { class: "muted" }, "Nothing yet."));
}
