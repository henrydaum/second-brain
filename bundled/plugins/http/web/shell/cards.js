// The shell's cards: what became of a plugin or a page, over whatever is on screen, with a small scene of the cells it
// happened to (scenes.js). A new plugin, a new page, a plugin deleted, and a page (or the web app) whose files changed,
// with a Reload button. The same is in Notifications, which keeps it.
//
// One card at a time. What comes together is one card ("3 new plugins"). It waits until somebody is looking, shows in
// one tab only, and leaves by itself, but for one with a Reload button, which waits for an answer. A plugin edited has
// none: an agent at work on one edits it many times, and Home's map shows it. Nor has one deleted while Home's map is
// in view, where it is seen to go.

import { call } from "./api.js";
import { lookInto, watched } from "./cells.js";
import { h } from "./dom.js";
import * as keep from "./keep.js";
import { go } from "./router.js";
import { scene } from "./scenes.js";

const GATHER = 900;                    // ms in which what comes counts as together
const AFTER = 400;                     // ms more in a window not being used: with two in view, the one in use shows it
const STAY = 15000;                    // ms a card stays, not counting while the pointer is on it or nobody looks
const NAMED = 4;                       // names in a card, before "and 7 more"

const came = [];                       // notices not yet in a card: {id, plugin, change, page, title}
const reloads = [];                    // what waits for a reload: {title: "" for the web app, plugin}
let card = null;                       // the one on screen: {box, kind, about, close, end}
let timer = 0;

// A notice came. (notices.js: only once each.)
export function tell(notice, id) {
  if (!notice.change || !notice.plugin || notice.change === "edited") return;
  if (notice.change === "removed" && watched()) return;
  came.push({ ...notice, id });
  soon();
}

// A page's files changed (title: its title), or the web app's own (title: "").
export function reload(plugin, title) {
  if (reloads.some((r) => r.plugin === plugin && r.title === title)) return;
  reloads.push({ plugin, title });
  soon();
}

// That page was made afresh, or left: its card goes, or never comes.
export function settle(plugin, title) {
  const same = (about) => about.name === plugin && about.page === title;
  for (const list of [reloads, waiting]) {
    const at = list.findIndex((r) => (r.about ? r.kind === "updated" && same(r.about) : same({ name: r.plugin, page: r.title })));
    if (at >= 0) list.splice(at, 1);
  }
  if (card && card.kind === "updated" && same(card.about)) card.close();
}

function soon() {
  clearTimeout(timer);
  timer = setTimeout(next, GATHER + (document.hasFocus() ? 0 : AFTER));
}
document.addEventListener("visibilitychange", () => { if (!document.hidden) soon(); });

async function next() {
  if (card || document.hidden) return;
  const shown = keep.get("cards.shown", []);                 // in another tab, already
  const list = came.splice(0).filter((n) => !n.id || !shown.includes(n.id));
  if (list.length) {
    keep.set("cards.shown", [...list.map((n) => n.id).filter(Boolean), ...shown].slice(0, 60));
    keep.flush();
    const known = await call("plugins", "list").catch(() => []);
    for (const made of [...news(list, known)].reverse()) waiting.unshift(made);
  }
  if (!waiting.length && reloads.length) waiting.push(offer(reloads.shift()));
  if (!card && waiting.length) show(waiting.shift());
}
const waiting = [];                    // cards made, one after the other: {kind, about, title, text, acts: [{label, run}], stays}

const names = (list) => {
  const some = list.length > NAMED + 1 ? list.slice(0, NAMED) : list, rest = list.length - some.length;
  const words = rest ? [...some, `${rest} more`] : some;
  return words.length < 2 ? words.join("") : `${words.slice(0, -1).join(", ")} and ${words.at(-1)}`;
};
const firstLine = (text) => String(text || "").trim().split(/\r?\n/)[0];

function news(list, known) {
  const of = (change, page) => [...new Map(list.filter((n) => n.change === change && Boolean(n.page) === page).map((n) => [n.page || n.plugin, n])).values()];
  const there = (n) => known.find((p) => p.name === n.plugin), out = [];
  const born = of("new", false).filter(there), left = of("removed", false).filter((n) => !there(n));        // as it is by now
  const pages = of("new", true).filter((n) => !born.some((b) => b.plugin === n.plugin));
  if (born.length) {
    const p = there(born[0]), needed = known.find((q) => q !== p && (p.requires || []).some((need) => q.name === need || (q.provides || []).includes(need)));
    const page = of("new", true).find((n) => n.plugin === p.name), one = born.length === 1;
    out.push({
      kind: "born", about: { name: p.name, from: needed ? needed.name : "" },
      title: one ? `New plugin: ${p.name}` : `${born.length} new plugins`,
      text: one ? firstLine(p.description) + (p.running ? "" : ` It is not running${p.error ? `: ${p.error}` : "."}`) : `${names(born.map((n) => n.plugin))}.`,
      acts: [...one && page ? [{ label: "Open", run: () => go(page.page) }] : [],
        { label: "Look inside", run: () => { go("/"); lookInto(p.name); } }],
    });
  }
  if (pages.length) {
    const one = pages.length === 1, [page] = pages;
    out.push({
      kind: "page", about: { name: page.plugin, page: page.title },
      title: one ? `New page: ${page.title}` : `${pages.length} new pages`,
      text: one ? `In the plugin ${page.plugin}.` : `${names(pages.map((n) => n.title))}.`,
      acts: one ? [{ label: "Open", run: () => go(page.page) }] : [{ label: "Go to Home", run: () => go("/") }],
    });
  }
  if (left.length) {
    const one = left.length === 1;
    out.push({ kind: "deleted", about: { name: left[0].plugin }, title: one ? `Plugin deleted: ${left[0].plugin}` : `${left.length} plugins deleted`,
      text: one ? "Its pages and tools are gone with it." : `${names(left.map((n) => n.plugin))}.`, acts: [] });
  }
  return out;
}

const offer = ({ plugin, title }) => ({
  kind: title ? "updated" : "shell", about: { name: plugin, page: title }, stays: true,
  title: title ? `Page updated: ${title}` : "Second Brain's web app was updated",
  text: "Reload to use the new version.", acts: [{ label: "Reload", run: () => location.reload() }],
});

function show({ kind, about, title, text, acts, stays }) {
  const field = h("div", { class: "card-scene cells-map" });
  const button = (label, run, main) => h("button", { type: "button", class: `sb-btn sb-sm ${main ? "sb-primary" : "sb-secondary"}`, onclick: () => { close(); if (run) run(); } }, label);
  const box = h("aside", { class: "card", role: "status", "data-kind": kind }, field,
    h("div", { class: "card-words" }, h("h2", { class: "sb-title" }, title), h("p", {}, text),
      h("div", { class: "card-acts" }, ...acts.map((a, i) => button(a.label, a.run, i === 0)), button(stays ? "Later" : "Close"))));
  document.body.append(box);
  let left = STAY, tick = 0;
  const end = scene(field, kind, about);
  if (!stays) tick = setInterval(() => { if (!document.hidden && !box.matches(":hover, :focus-within") && (left -= 500) <= 0) close(); }, 500);
  const mine = card = { box, kind, about, close, end: () => { clearInterval(tick); end(); box.remove(); } };
  function close() {
    if (card !== mine) return;
    card.end();
    card = null;
    timer = setTimeout(next, 250);
  }
}
