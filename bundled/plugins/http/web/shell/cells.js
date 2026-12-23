// The map on Home: every plugin is a cell, and its pages are in it, links to them. The favorites are the largest,
// green, along the top. A plugin that is off is filled in, one that failed is red.
//
// The dot in a cell is the plugin itself. Pressed (or a page held with a finger, or anywhere on a cell with no page),
// the cell swells and is looked into: its switch, what it does, and its pages with a star each. The others make room,
// and the open cell grows dendrites to the plugins it needs, as those that need it do to it, each in its own cell's
// color, through the space between the cells (wires.js). While the kernel asks whether to turn one off, what would stop
// with it is dashed.
//
// A plugin at work turns a livelier teal, and fades (the server's "work" events). The few that say most are lit; the
// others are only tinted, so the map stays calm however much goes on.
//
// A plugin's name is in its cell only when it matters: near the pointer (or the finger), when it failed, when it is
// lit, or beside an open one; the line under the map says the rest.
//
// It shows what becomes of the plugins, too: a new one grows from a dot and the others make room, one whose files changed
// renews itself from its nucleus, one that is deleted comes apart and the others close over it. When Second Brain stops
// (power.js), every cell draws into its nucleus, and grows out of it once its plugin runs again; while it updates, a
// slow wave goes through them. What happens while nobody looks is shown when somebody does.
//
// How it moves: foam.js says where every cell belongs. Each is drawn there by springs (skin.js), along the way that layout
// settled, with a core no neighbor's wall may cover, and its walls are worked out anew for each picture, so cells push
// each other and never overlap. Its edge has a wobble of its own. Pictures are drawn only while something moves; for a
// person who asked for less motion, everything is simply there. The rest of Home is Blocky and moves at once: this
// map is the one thing on it that looks alive.

import { html, useEffect, useRef } from "/kit/v1/ui.js";
import { h } from "./dom.js";
import { toast } from "./notices.js";
import { FAVORITES } from "./pages.js";
import * as events from "./events.js";
import * as power from "./power.js";
import * as foam from "./foam.js";
import { N, DIR, WALL, FLOOR, clamp, smooth, reach, roomFor, corners, round } from "./foam.js";
import { ways, taken, counted, line, thread } from "./wires.js";
import { TITLE, NAME, PULL, DAMP, STEP, still, pen, fonts, el, writing, put, fitted, outline, at, spring, edge, wobble, stretch, FILLS, renewal, remains } from "./skin.js";

const NAMED = 5;                       // plugins named in a sentence, before "and 7 more"
const HOLD = 430;                      // ms a finger rests on a page to look into its plugin
const PANEL = 268;                     // what an open cell holds is this wide, px
const LINGER = 1600;                   // ms the names stay after the finger has gone
const LIT = 4;                         // plugins at work that are lit and named; the others are tinted
const LOOK = 500, KEEP = 1600;         // ms between two looks at which they are, and that one stays lit at least

const TRAVEL = 0.46, SWAP = 0.2;       // seconds from one map to another, and between two with the same cell open
const FLOW = 1.15;                     // seconds the map takes to make room for a new plugin, or to close over one that is gone
const NEWS = 7000;                     // ms the line under the map tells of one

const SAID = {                         // what the line under the map says of Second Brain itself (power.js)
  updating: "Updating Second Brain.",
  quitting: "Shutting down, each plugin before those it needs.",
  restarting: "Restarting.",
  off: "Second Brain is off. This page wakes when it is started again.",
};

let onHome = null;                     // the map on Home, once drawn
let wanted = "";                       // the plugin to look into, when there is a map

events.on("work", ({ plugins }) => onHome && onHome.work(plugins));
events.on("notice", ({ plugin, change }) => { if (onHome && change === "edited") onHome.renew(plugin); });
power.follow((now, was) => onHome && onHome.power(now, was));

// Is the person looking at the map? What it shows by itself (a plugin that is gone) then needs no card (cards.js).
export const watched = () => Boolean(onHome) && onHome.watched();

// Look into a plugin on Home's map, now or as soon as it is drawn (the command bar).
export function lookInto(name) {
  wanted = name;
  if (onHome) onHome.answer();
}

// plugins: as plugins.list gives them; pages: pages.js's list; star(path); flip(plugin): turn it on or off, done when
// the plugins have been read again.
export function Cells({ plugins, pages, star, flip }) {
  const box = useRef(null), map = useRef(null), act = useRef({});
  act.current = { star, flip };
  useEffect(() => {
    let live = true;
    const go = () => {
      if (!live) return;
      map.current = onHome = draw(box.current, act);
      map.current.update(plugins, pages);
    };
    fonts().then(go, go);
    return () => {
      live = false;
      if (map.current) map.current.end();
      if (onHome === map.current) onHome = null;
    };
  }, []);
  useEffect(() => { if (map.current) map.current.update(plugins, pages); }, [plugins, pages]);
  return html`<div class="cells" ref=${box}></div>`;
}

// --- what the plugins are to each other ------------------------------------------------------------------------------

// The plugins with their pages, [{name, about, on, running, failed, error, requires, provides, pages}]. A hidden page (one only
// other pages or a sign-in lead to) is left out, unless starred. (plugins is empty if they could not be read.)
function listed(plugins, pages) {
  const shown = pages.filter((p) => !p.hidden || p.favorite);
  const known = new Set(plugins.map((p) => p.name));
  const only = [...new Set(shown.map((p) => p.plugin))].filter((name) => !known.has(name))
    .map((name) => ({ name, running: shown.some((p) => p.plugin === name && p.running) }));
  return [...plugins, ...only].map((p) => ({
    name: p.name, about: p.description || "", on: p.enabled !== false, running: Boolean(p.running), failed: p.state === "failed",
    error: p.error || "", requires: p.requires || [], provides: p.provides || [], pages: shown.filter((page) => page.plugin === p.name),
  }));
}

const gives = (p, need) => p.name === need || p.provides.includes(need);
const needsOf = (p, all) => all.filter((q) => q !== p && p.requires.some((need) => gives(q, need)));
const usersOf = (p, all) => all.filter((q) => q !== p && needsOf(q, all).includes(p));

// The running plugins that would stop with p, as the kernel's question names them; each with how far down the chain it is.
function stopsWith(p, all) {
  const found = new Map([[p, 0]]);
  for (const [q, far] of found) for (const user of usersOf(q, all)) if (user.running && !found.has(user)) found.set(user, far + 1);
  found.delete(p);
  return found;
}

// A page stays inside its cell: where it would poke out (it trails a little), it is flattened.
function keepIn(page, c, cell) {
  const out = (i, r) => {
    const x = c.x + DIR[i][0] * r - cell.c.x, y = c.y + DIR[i][1] * r - cell.c.y;
    return Math.hypot(x, y) > reach(cell.edge.r, x, y) - 5;
  };
  const { r } = page.edge;
  for (let i = 0; i < N; i++) {
    if (!out(i, r[i])) continue;
    let least = 0, most = r[i];
    for (let step = 0; step < 7; step++) { const mid = (least + most) / 2; if (out(i, mid)) most = mid; else least = mid; }
    r[i] = Math.max(2, least);
  }
}

// --- the map -------------------------------------------------------------------------------------------------------

function draw(box, act) {
  const svg = el("svg", {}), stage = h("div", { class: "cells-map" }, svg), said = h("p", { class: "cells-said" });
  box.replaceChildren(stage, said);

  const under = el("g", { class: "cell-wires" });            // drawn first: what a cell covers is not seen
  let plugins = [], cells = [];        // the plugins, and a cell for each, in the same order
  let favorites = [], laid = [];       // the starred pages, and those the map is laid out for: it waits until no cell is open
  let shape = "";                      // which plugins and pages there are: others, and the map is made anew
  let open = "";                       // the plugin looked into
  let asked = false, flipping = "";    // the kernel is asking about turning it off; the plugin being turned on or off
  let width = 0;
  const height = { ...at(), to: 0 };
  let kept = new Map();                // layouts made, by what they are of
  let goal = null;                     // the layout to be in
  const routes = new Map();            // the ways being gone, by the plugin open in each: {to, s: how far, was, mix}
  let clock = 0, since = 0;            // seconds of motion, and when the map last changed
  let picture = 0, last = 0, quiet = 0;
  let trees = [], grown = null;        // the dendrites (grow), and the layout they were last made for
  let looking = 0;                     // the timer that looks at who is at work (rank)
  let gone = [];                       // plugins deleted, while they come apart: {x, y, weight, area, t, rest: skin.js's remains}
  let later = null;                    // [plugins, pages] that came while nobody looked: shown when somebody does
  let renewed = new Set();             // plugins edited meanwhile
  let state = "", woken = false;       // Second Brain's own (power.js); it is back, and some still have to wake
  let patience = 0;                    // until when a plugin that does not run is taken for one not loaded yet
  let wave = 0, front = 0;             // an update under way: how strong its wave is, and where
  let news = null;                     // what the line under the map tells of: {say: () => [...], until}
  const pointer = { x: 0, y: 0, near: 0, to: 0, touch: false, on: "" };      // near: 0 to 1, how much it is there

  const cellOf = (name) => cells.find((c) => c.plugin.name === name);
  const chosen = () => plugins.find((p) => p.name === open);
  const starred = (page) => favorites.includes(page.path);
  const near = () => {                                       // the plugins shown with the open one
    const p = chosen();
    return !p ? [] : asked ? [...stopsWith(p, plugins).keys()] : [...needsOf(p, plugins), ...usersOf(p, plugins)];
  };

  // --- what there is

  const unseen = () => document.hidden || document.body.classList.contains("paged");

  function update(list, pages) {
    if (asleep()) return;                                    // what it had stays, until Second Brain is back
    if (goal && unseen()) { later = [list, pages]; return; } // what came or went is shown to somebody
    later = null;
    let next = listed(list, pages);
    const now = JSON.stringify(next.map((p) => [p.name, p.pages.map((page) => [page.path, page.title])]));
    favorites = pages.filter((p) => p.favorite).sort((a, b) => a.favorite - b.favorite).map((p) => p.path);
    if (now !== shape) {
      const rank = (p) => (p.pages.some((page) => page.favorite) ? 0 : p.pages.length ? 1 : 2);      // the order Tab goes in
      const before = goal && width ? cells : null;
      plugins = next.sort((a, b) => rank(a) - rank(b));
      shape = now;
      if (!chosen()) open = "";
      build();
      if (before) { flow(before); tell(before); } else if (width) show({ snap: true });
    } else {
      plugins = plugins.map((p) => next.find((q) => q.name === p.name));
      cells.forEach((cell, i) => {
        cell.plugin = plugins[i];
        cell.pages.forEach((page, k) => { page.page = plugins[i].pages[k]; });
      });
      if (!flipping) asked = false;
      show({ changed: true });
    }
    if (woken) wakeUp();
    renewAll();
    if (wanted) answer();
  }
  function seenAgain() {                                     // what happened meanwhile is shown now
    if (unseen()) return;
    if (later) update(...later);
    else renewAll();
  }

  // What came and what went, in words.
  function tell(before) {
    if (woken) return;
    const had = before.map((c) => c.plugin.name), fresh = plugins.filter((p) => !had.includes(p.name)), left = had.filter((name) => !cellOf(name));
    if (fresh.length === 1) announce(() => ["New plugin: ", ...links(fresh), `. ${fresh[0].about}`]);
    else if (fresh.length) announce(() => sentence("New plugins: ", fresh));
    else if (left.length) announce(() => [h("strong", {}, left.join(", ")), left.length > 1 ? " were deleted." : " was deleted."]);
  }
  function announce(words) {
    const mine = news = { say: words };
    setTimeout(() => { if (news === mine) { news = null; say(); } }, NEWS);
    say();
  }

  function build() {
    for (const cell of cells) if (cell.panel) cell.panel.box.remove();
    kept = new Map();
    routes.clear();
    for (const ghost of gone) ghost.rest.end();
    gone = [];
    svg.replaceChildren(under);
    under.replaceChildren();
    trees = [];
    grown = null;
    cells = plugins.map((plugin) => {
      const group = el("g", {}, svg), pick = { "data-pick": plugin.name };
      const body = el("path", { class: "cell-body", role: "button", tabindex: 0, ...pick }, group);
      const pages = plugin.pages.map((page) => {
        const link = el("a", { class: "cell-page", "aria-label": page.title }, group);
        return { page, link, path: el("path", {}, link), title: null, edge: edge(), x: at(), y: at(), size: 0 };
      });
      const hit = el("circle", { class: "cell-hit", r: pages.length ? 19 : 0, ...pick }, group);     // a finger's width around the dot
      const dot = el("circle", { class: "cell-dot" }, group), name = writing(pages.length ? [plugin.name] : foam.nameLines(plugin.name), NAME, "cell-name");
      group.append(name.text);
      return { plugin, group, body, pages, hit, dot, name, panel: null, edge: edge(), kicks: [], shown: 0, held: 0, c: null, to: null,
        x: at(), y: at(), weight: at(), swell: at(), dotX: at(), dotY: at(), dotR: at(), points: null, rest: 0, area: 0, claim: 0, core: 0,
        work: 0, lit: 0, since: 0, drift: null, renew: null, awake: at(1), up: 1, turn: 0 };
    });
  }

  // --- where everything belongs

  function layout() {
    const rest = keep(`${laid}`, () => foam.atRest(plugins, laid, width)), by = near();
    const panel = open ? cellOf(open).panel : null;
    const key = [laid, open, asked, panel && `${panel.w}x${panel.h}`, plugins.map((p) => (p.failed ? 2 : Number(p.running))).join("")].join("|");
    return { rest, to: keep(key, () => foam.squeezed(rest, plugins, laid, width, { open, near: new Set(by.map((p) => p.name)), panel })) };
  }
  function keep(key, make) {
    if (!kept.has(key)) kept.set(key, make());
    return kept.get(key);
  }

  // Everything drawn as it is now, and set off for its place. changed: the plugins may have.
  function show({ snap = false, changed = false } = {}) {
    if (!width || !cells.length) return;
    if (!open) laid = favorites;
    panels();
    dress(changed);
    const { rest, to } = layout(), route = routes.get(open);
    if (!route) routes.set(open, { to, s: 0, mix: 1 });
    else if (route.to !== to) Object.assign(route, { was: route.to, to, mix: 0 });          // the same cell open: straight there
    if (to !== goal) since = clock;
    goal = to;
    height.to = to.h;
    cells.forEach((cell, i) => {
      cell.rest = rest.areas[i];
      cell.area = to.areas[i];
      cell.points = foam.pagesAt(rest.cells[i], cell.plugin.pages, laid);
      if (cell.pages.length && !cell.pages[0].title) titles(cell, rest.cells[i]);
    });
    if (snap || still.matches) jump();
    else wake();
  }

  // Each page's title, broken into lines the way that lets it be largest.
  function titles(cell, at) {
    const bottom = at.m.y + reach(round(at.m, at.walls, [WALL], 6), 0, 1);
    foam.pageRooms(at, cell.points, bottom, 1).forEach((room, i) => {
      const page = cell.pages[i];
      page.title = fitted(page.page.title, round(room.c, room.walls, room.insets, 6));
      page.link.append(page.title.text);
    });
  }

  // Where each cell is headed at this moment: along the way to the layout wanted, and back along the ways to others.
  function steer(dt) {
    for (const [key, route] of routes) {
      route.s = clamp(route.s + (route.to === goal ? dt : -dt) / TRAVEL, 0, 1);
      route.mix = Math.min(1, route.mix + dt / SWAP);
      if (!route.s && route.to !== goal) routes.delete(key);
    }
    const along = ({ way }, s, i) => {
      const f = s ** 0.85 * (way.length - 1), k = Math.min(way.length - 2, Math.floor(f)), a = way[k][i], b = way[k + 1][i], from = way[0][i];
      return ["x", "y", "weight"].map((what) => a[what] + (b[what] - a[what]) * (f - k) - from[what]);
    };
    const rest = kept.get(`${laid}`).points;
    cells.forEach((cell, i) => {
      const to = [rest[i].x, rest[i].y, rest[i].weight];
      for (const route of routes.values()) {
        const now = along(route.to, route.s, i), before = route.mix < 1 ? along(route.was, route.s, i) : now, t = smooth(route.mix);
        now.forEach((v, k) => { to[k] += before[k] + (v - before[k]) * t; });
      }
      if (cell.drift) {                                      // from where it was, when there was one plugin more or less
        cell.drift.t = Math.min(1, cell.drift.t + dt / FLOW);
        const left = 1 - smooth(cell.drift.t);
        cell.drift.by.forEach((v, k) => { to[k] += v * left; });
        if (!left) cell.drift = null;
      }
      cell.to = { x: to[0], y: to[1], weight: to[2] };
    });
  }

  // Everything in its place at once.
  function jump() {
    routes.clear();
    routes.set(open, { to: goal, s: 1, mix: 1 });
    steer(0);
    since = clock - 9;
    for (const cell of cells) {
      Object.assign(cell, { x: at(cell.to.x), y: at(cell.to.y), weight: at(cell.to.weight), kicks: [] });
    }
    Object.assign(height, at(height.to));
    paint(0);
    wake();
  }

  // The plugins or their pages are others than they were: the map goes from how it was to how it is now, the cells of
  // plugins that are new growing from a dot, and those of plugins that are gone coming apart (skin.js).
  function flow(before) {
    if (still.matches || !before.length || !before[0].c) return show({ snap: true });
    const were = new Map(before.map((c) => [c.plugin.name, c]));
    show();
    routes.clear();
    routes.set(open, { to: goal, s: 1, mix: 1 });
    steer(0);
    for (const cell of cells) {
      const old = were.get(cell.plugin.name), to = cell.to;
      were.delete(cell.plugin.name);
      const from = old ? { x: old.x.x, y: old.y.x, weight: old.weight.x } : { ...to, weight: to.weight - cell.area * 0.32 };
      Object.assign(cell, { x: at(from.x), y: at(from.y), weight: at(from.weight) });
      cell.drift = { t: 0, by: [from.x - to.x, from.y - to.y, from.weight - to.weight] };
      if (!old) { Object.assign(cell, { awake: at(0), up: 1, turn: clock + 0.3, fresh: clock }); continue; }
      for (const key of ["c", "swell", "dotX", "dotY", "dotR", "shown", "work", "lit", "since", "awake", "up", "turn"]) cell[key] = old[key];
      cell.edge = { ...old.edge, kind: "other" };            // its skin goes on from what it was
      for (const page of cell.pages) {
        const same = old.pages.find((q) => q.page.path === page.page.path);
        if (same) Object.assign(page, { edge: { ...same.edge, kind: "other" }, x: same.x, y: same.y, size: same.size });
        else Object.assign(page, { edge: { ...edge(), r: new Float64Array(N).fill(2), kind: "none" }, size: 1 });
      }
    }
    for (const old of were.values()) {
      if (!old.c || !old.edge.r) continue;
      gone.push({ x: old.x.x, y: old.y.x, weight: old.weight.x, area: old.c.area, t: 0,
        rest: remains(under, old.plugin.name, { ...old.c }, [...old.edge.r], old.plugin.failed ? "failed" : old.plugin.running ? "" : "off") });
    }
    dress(false);
    steer(0);
    since = clock;
    wake();
  }

  // --- one picture

  // A cell swings about its way, but never so far that it ends up behind a neighbor.
  function leash(cell) {
    const dx = cell.x.x - cell.to.x, dy = cell.y.x - cell.to.y, d = Math.hypot(dx, dy), most = clamp(0.42 * Math.sqrt(cell.area), 20, 56);
    if (d <= most) return;
    const ux = dx / d, uy = dy / d, out = Math.max(0, cell.x.v * ux + cell.y.v * uy);
    cell.x = { x: cell.to.x + ux * most, v: cell.x.v - out * ux };
    cell.y = { x: cell.to.y + uy * most, v: cell.y.v - out * uy };
  }

  // While things move, each cell has a core no neighbor's wall may cover: what grows pushes the others out of its way,
  // and where they have no room left to go, they push back. (claim: a cell's weight, as the walls are drawn from.)
  function push() {
    const firm = 1 - smooth((clock - since - 0.8) / 0.7);
    for (const cell of cells) {
      const size = Math.sqrt(cell.area);
      cell.claim = cell.weight.x + cell.swell.x * size * (cell.pages.length ? 7 : 13);
      cell.core = firm * Math.min(22, 0.2 * size);
    }
    if (!firm) return;
    for (let round = 0, moved = 1; round < 6 && moved > 0.3; round++) {
      moved = 0;
      for (const cell of cells) {
        let x = cell.x.x, y = cell.y.x;
        for (const other of cells) {
          if (other === cell) continue;
          const more = other.claim - cell.claim + cell.core ** 2;
          const need = Math.max(cell.core * 2, other.core * 2, more > 0 ? cell.core + Math.sqrt(more) : 0);
          let dx = x - other.x.x, dy = y - other.y.x;
          if (dx * dx + dy * dy >= need * need) continue;
          if (Math.hypot(dx, dy) < 0.5) { dx = foam.chance(cell.plugin.name) - 0.5; dy = 0.5; }       // one on the other: any way apart
          const d = Math.hypot(dx, dy);
          x = other.x.x + (dx / d) * need;
          y = other.y.x + (dy / d) * need;
        }
        const off = Math.max(4, cell.core - WALL);
        x = clamp(x, off, width - off);
        y = clamp(y, off, height.x - off);
        const far = Math.hypot(x - cell.x.x, y - cell.y.x);
        if (far < 0.01) continue;
        const ux = (x - cell.x.x) / far, uy = (y - cell.y.x) / far, into = Math.min(0, cell.x.v * ux + cell.y.v * uy);
        cell.x = { x, v: cell.x.v - into * ux };
        cell.y = { x: y, v: cell.y.v - into * uy };
        moved = Math.max(moved, far);
      }
    }
    for (let round = 0, raised = true; round < 12 && raised; round++) {
      raised = false;
      for (const cell of cells) for (const other of cells) {
        if (other === cell) continue;
        const d = Math.hypot(cell.x.x - other.x.x, cell.y.x - other.y.x), least = other.claim - d * d + 2 * d * cell.core;
        if (cell.claim < least - 1) { cell.claim = least; raised = true; }
      }
    }
  }

  // A press sends a ripple through the cells around it: what it hits is dented, the rest are pushed.
  function ripple(x, y) {
    if (still.matches) return;
    for (const cell of cells) {
      const d = Math.hypot(cell.x.x - x, cell.y.x - y);
      if (d < 260) cell.kicks.push({ at: clock + d * 0.0006, x, y, by: Math.exp(-d / 95) });
    }
    wake();
  }
  function kicked(cell) {
    const { r, R, v } = cell.edge;
    cell.kicks = cell.kicks.filter((kick) => {
      if (clock < kick.at || !r) return true;
      const dx = kick.x - cell.c.x, dy = kick.y - cell.c.y, d = Math.hypot(dx, dy) || 1, inside = d < reach(R, dx, dy);
      for (let i = 0; i < N; i++) {
        const toward = Math.max(0, (DIR[i][0] * dx + DIR[i][1] * dy) / d) ** 2;
        v[i] -= kick.by * (inside ? 150 + (260 * toward * d) / R[i] : 330 * toward);
      }
      return false;
    });
  }

  // Draws the map dt seconds on (0: as it is, at rest). True while anything still moves.
  function paint(dt) {
    const steps = Math.max(1, Math.ceil(dt / STEP)), step = dt / steps;
    for (let i = 0; i < steps; i++) {
      clock += step;
      steer(step);
      grow(step);
      pass(step);
      spring(height, height.to, PULL, 0.85, step);
      for (const cell of cells) {
        const damp = cell.plugin.name === open ? 0.72 : DAMP;
        spring(cell.x, cell.to.x, PULL * 1.25, damp, step);
        spring(cell.y, cell.to.y, PULL * 1.25, damp, step);
        leash(cell);
        spring(cell.weight, cell.to.weight, PULL, damp, step);
        const under = pointer.to && !pointer.touch && pointer.on === cell.plugin.name && pointer.on !== open;
        cell.passing = wave > 0.01 ? wave * Math.exp(-(((cell.x.x - front) / (width * 0.14)) ** 2)) : 0;
        spring(cell.swell, Math.max(under ? 1 : 0, cell.held * 2.2, cell.passing * 1.9), PULL * 1.3, DAMP, step);
        const up = clock < cell.turn ? 1 - cell.up : cell.up;                  // it draws into its nucleus, or grows out of it
        spring(cell.awake, up, up ? 9 : 10.5, up ? 0.62 : 0.86, step);
      }
      push();
    }
    pointer.near += (pointer.to - pointer.near) * (dt ? 1 - Math.exp(-dt * 11) : 1);
    svg.setAttribute("width", width);
    svg.setAttribute("height", height.x.toFixed(1));
    const points = cells.map((c) => ({ x: c.x.x, y: c.y.x, weight: c.claim }));
    gone = gone.filter((ghost) => {                          // its place is given up little by little
      ghost.t += dt;
      if (!ghost.rest.draw(ghost.t)) { ghost.rest.end(); return false; }
      if (ghost.t < 1) points.push({ x: ghost.x, y: ghost.y, weight: ghost.weight - ghost.area * 0.95 * smooth((ghost.t - 0.1) / 0.9) });
      return true;
    });
    const drawn = foam.foam(points, width, height.x);
    const focus = document.activeElement && stage.contains(document.activeElement) && document.activeElement.matches(":focus-visible")
      ? document.activeElement.closest(".cell") : null;
    let busy = routes.size > 1 || [...routes.values()].some((route) => route.s < 1 || route.mix < 1)
      || Math.abs(height.x - height.to) > 0.3 || Math.abs(pointer.to - pointer.near) > 0.01;
    cells.forEach((cell, i) => { if (paintCell(cell, drawn[i], dt, steps, step, focus === cell.group)) busy = true; });
    if (wires()) busy = true;
    if (gone.length || ((state === "updating" || state === "restarting") && !still.matches) || cells.some((c) => c.drift || c.renew || clock < c.turn)) busy = true;
    quiet = busy ? 0 : quiet + 1;
    if (quiet === 6 && open) place(cellOf(open), 1, true);
    return quiet < 8;
  }

  function paintCell(cell, now, dt, steps, step, focused) {
    if (!now.m) return true;
    const isOpen = cell.plugin.name === open && cell.panel, m = cell.c = now.m, paged = cell.pages.length > 0;
    const spun = (s, to, pull, damp) => { if (!dt) Object.assign(s, at(to)); else for (let i = 0; i < steps; i++) spring(s, to, pull, damp, step); };
    round(m, now.walls, [WALL], isOpen ? 8 : paged ? 6 : 4.6, cell.edge.R);
    kicked(cell);
    if (!isOpen) stretch(cell.edge.R, cell.x.v, cell.y.v);
    wobble(cell.edge, step, steps, WALL * 0.75, isOpen ? "open" : "");
    cell.body.setAttribute("d", outline(m, cell.edge.r));

    let scale = 0;                                           // the panel grows with its cell
    if (isOpen) {
      scale = clamp(roomFor(cell.edge.r, corners(cell.panel.w + 6, cell.panel.h + 6)), 0.05, 1);
      place(cell, scale);
    }
    const bottom = m.y + reach(cell.edge.r, 0, 1);
    const rooms = isOpen || !paged ? null : foam.pageRooms(now, cell.points, bottom, Math.sqrt(m.area / cell.rest));
    cell.pages.forEach((page, i) => {
      let x, y;
      if (isOpen) {                                          // a button, where the panel left room for it
        const slot = cell.panel.slots[i], w = (slot.w / 2) * Math.max(scale, 0.6), tall = (slot.h / 2) * Math.max(scale, 0.6);
        x = slot.x * scale;
        y = slot.y * scale;
        round({ x: 0, y: 0 }, [{ nx: 1, ny: 0, w }, { nx: -1, ny: 0, w }, { nx: 0, ny: 1, w: tall }, { nx: 0, ny: -1, w: tall }], [0], 3.6, page.edge.R);
      } else {                                               // in its cell, a little behind it
        x = rooms[i].c.x - m.x - cell.x.v * 0.006;
        y = rooms[i].c.y - m.y - cell.y.v * 0.006;
        round(rooms[i].c, rooms[i].walls, rooms[i].insets, 6, page.edge.R);
      }
      spun(page.x, x, PULL * 2.2, 0.7);
      spun(page.y, y, PULL * 2.2, 0.7);
      wobble(page.edge, step, steps, 0, isOpen ? "open" : "");
      const c = { x: m.x + page.x.x, y: m.y + page.y.x }, most = !isOpen && starred(page.page) ? 42 : 23;
      if (!isOpen) keepIn(page, c, cell);
      page.size = page.size && dt ? page.size + (most - page.size) * (1 - Math.exp(-dt * 10)) : most;
      page.path.setAttribute("d", outline(c, page.edge.r));
      put(page.title, c.x, c.y, Math.min(page.size, roomFor(page.edge.r, page.title.points) * 17.4));
    });

    // The plugin itself: a dot, its name in the dot's place when that matters, the knob of its switch when it is open.
    const want = isOpen ? 0 : named(cell, focused);
    cell.shown += (want - cell.shown) * (dt ? 1 - Math.exp(-dt * 14) : 1);
    const y = paged ? bottom - 11.5 : m.y, size = paged ? strip(cell, y - m.y) : Math.min(12.5, roomFor(cell.edge.r, cell.name.points) * 18);
    const seen = cell.shown * (paged ? 1 : smooth((size - 6.9) / 0.8));           // too small to read: the dot stays
    put(cell.name, m.x, y, size);
    cell.name.text.style.opacity = seen.toFixed(2);
    const { knob } = isOpen || {}, side = cell.plugin.on ? 11 : -11;
    spun(cell.dotX, knob ? (knob.x + side) * scale : 0, knob ? PULL * 1.9 : 45, knob ? DAMP : 1);
    spun(cell.dotY, knob ? knob.y * scale : y - m.y, knob ? PULL * 1.9 : 45, knob ? DAMP : 1);
    spun(cell.dotR, knob ? 9 * scale : (paged ? 4 : 5.5) * (1 - seen), 24, 0.8);
    cell.dot.setAttribute("cx", (m.x + cell.dotX.x).toFixed(1));
    cell.dot.setAttribute("cy", (m.y + cell.dotY.x).toFixed(1));
    cell.dot.setAttribute("r", Math.max(0, cell.dotR.x).toFixed(2));
    cell.hit.setAttribute("cx", m.x.toFixed(1));
    cell.hit.setAttribute("cy", (bottom - 13).toFixed(1));

    if (cell.renew) {
      const { renew } = cell, before = renew.t;
      renew.t += dt;
      if (renew.t > 0 && !renew.skin) renew.skin = renewal(cell.group, cell.body.nextSibling);
      if (renew.t > 0 && !renew.skin.draw(renew.t, { x: m.x + cell.dotX.x, y: m.y + cell.dotY.x }, m, cell.edge.r)) { renew.skin.end(); cell.renew = null; }
      if (before < FILLS * 0.7 && renew.t >= FILLS * 0.7) for (let i = 0; i < N; i++) cell.edge.v[i] += 70;      // it fills the old one, and a little more
    }
    asDot(cell, m);
    if ((cell.passing > 0.45) !== Boolean(cell.tinted)) {
      cell.tinted = !cell.tinted;
      cell.group.classList.toggle("passed", cell.tinted);
      cell.group.classList.toggle("cooling", !cell.tinted);
    }

    const speeds = [cell.awake.v * 60, (cell.awake.x - (clock < cell.turn ? 1 - cell.up : cell.up)) * 60, cell.x.v, cell.y.v, cell.weight.v / 60, cell.swell.v * 8, (want - cell.shown) * 40, cell.dotX.v, cell.dotR.v,
      ...cell.edge.v, ...cell.pages.flatMap((page) => [page.x.v, page.y.v])];
    return cell.kicks.length > 0 || cell.held > 0 || speeds.some((v) => Math.abs(v) > 0.6);
  }

  // A cell that sleeps is drawn into its nucleus, which stays; the nuclei of a restart breathe, one after another.
  function asDot(cell, m) {
    const a = clamp(cell.awake.x, 0.012, 1.05), small = 1 - clamp(a, 0, 1);
    if (small < 0.004) {
      if (cell.scaled) { cell.group.removeAttribute("transform"); cell.group.classList.remove("dot", "bare"); }
      cell.scaled = false;
      return;
    }
    cell.scaled = true;
    cell.group.classList.toggle("dot", small > 0.5);
    cell.group.classList.toggle("bare", small > 0.97);
    const x = m.x + cell.dotX.x, y = m.y + cell.dotY.x;
    const breath = state === "restarting" && !still.matches ? Math.max(0, Math.sin(clock * 2.7 - Math.hypot(x - width / 2, y - height.x / 2) * 0.011)) ** 3 : 0;
    cell.group.setAttribute("transform", `translate(${(x * (1 - a)).toFixed(2)} ${(y * (1 - a)).toFixed(2)}) scale(${a.toFixed(4)})`);
    const own = Math.max(0, cell.dotR.x) * a, r = own + (4.6 + 2.6 * breath - own) * smooth(small * 1.4);
    cell.dot.setAttribute("r", (r / a).toFixed(2));
  }

  // Whether a cell shows its plugin's name, 0 to 1. The small ones around the pointer do, the nearer the more.
  function named(cell, focused) {
    if (cell.awake.x < 0.5) return 0;
    if (cell.renew || (cell.fresh !== undefined && clock - cell.fresh < 6)) return 1;
    if (cell.plugin.failed || focused || cell.beside || cell.lit === 2) return 1;
    if (cell.pages.length) return pointer.on === cell.plugin.name ? pointer.near : 0;
    if (pointer.near < 0.01) return 0;
    const off = Math.hypot(pointer.x - cell.c.x, pointer.y - cell.c.y) - Math.sqrt(cell.c.area / Math.PI);
    return pointer.near * smooth(((pointer.touch ? 85 : 70) - off) / 45);
  }

  // The size of a plugin's name under its pages, y below the cell's middle: what fits there.
  function strip(cell, y) {
    const half = cell.name.points[1][0] / 20;
    for (let size = 11; size > 7; size -= 0.25) {
      if ([-1, 1].every((side) => Math.hypot(half * size, y + 3) < reach(cell.edge.r, side * half * size, y + 3) - 3)) return size;
    }
    return 7;
  }

  // The panel over its cell. Once all is still, on whole pixels: its words are sharp there.
  function place({ c, panel }, scale, exact = false) {
    const x = c.x - panel.w / 2, y = c.y - panel.h / 2;
    panel.box.style.transform = exact ? `translate(${Math.round(x)}px, ${Math.round(y)}px)`
      : `translate(${x.toFixed(1)}px, ${y.toFixed(1)}px) scale(${scale.toFixed(3)})`;
    panel.box.style.opacity = smooth((scale - 0.45) / 0.4).toFixed(2);
  }

  function wake() {
    if (picture || !goal) return;
    last = 0;
    picture = requestAnimationFrame(frame);
  }
  function frame(now) {
    const dt = last ? Math.min(0.034, (now - last) / 1000) : 1 / 60;
    last = now;
    picture = paint(dt) ? requestAnimationFrame(frame) : 0;
  }

  // --- what an open cell holds

  function inside(p) {
    const full = favorites.length >= FAVORITES;
    pen.font = `23px ${TITLE}`;
    return h("div", { class: "cell-panel", role: "group", "aria-label": p.name },
      h("div", { class: "cell-head" }, h("strong", {}, p.name),
        h("button", { type: "button", class: "cell-switch", role: "switch", "aria-checked": String(p.on), "aria-label": p.name, "data-do": "flip" }),
        h("button", { type: "button", class: "cell-close", "aria-label": "Close", "data-do": "close" }, "×")),
      p.on && p.error && h("p", { class: p.running || p.failed ? "sb-problem" : "" }, p.error),
      h("p", {}, p.about),
      p.pages.map((page) => h("div", { class: "cell-row" }, h("span", { class: "cell-slot", "data-wide": Math.ceil(pen.measureText(page.title).width / 0.8) + 14 }),
        h("button", { type: "button", class: "cell-star", "data-star": page.path, "aria-pressed": String(starred(page)), "aria-label": `${page.title}, a favorite`,
          title: starred(page) ? "A favorite: first here, and kept loaded" : full ? `${FAVORITES} favorites at most` : "Make it a favorite: first here, and kept loaded" },
        starred(page) ? "★" : "☆"))));
  }

  // The open cell's panel, made again when what it says changed (the focus stays on the same button). Another's goes.
  function panels() {
    for (const cell of cells) {
      const old = cell.panel;
      if (cell.plugin.name !== open) {
        cell.panel = null;
        if (old) {
          old.box.inert = true;
          old.box.classList.add("going");
          old.box.style.opacity = 0;
          setTimeout(() => old.box.remove(), 160);
        }
        continue;
      }
      const made = inside(cell.plugin);
      for (const slot of made.querySelectorAll(".cell-slot")) slot.style.width = `${slot.dataset.wide}px`;
      if (old && old.of === made.outerHTML) continue;
      const of = made.outerHTML, focus = old && old.box.contains(document.activeElement) ? document.activeElement.dataset : null;
      made.style.width = `${Math.min(PANEL, width - 70)}px`;
      made.style.opacity = old ? old.box.style.opacity : 0;
      if (old) old.box.replaceWith(made);
      else stage.append(made);
      const w = made.offsetWidth, tall = made.offsetHeight, middle = (node) => ({ w: node.offsetWidth, h: node.offsetHeight,
        x: node.offsetLeft + node.offsetWidth / 2 - w / 2, y: node.offsetTop + node.offsetHeight / 2 - tall / 2 });
      cell.panel = { box: made, of, w, h: tall, slots: [...made.querySelectorAll(".cell-slot")].map(middle), knob: middle(made.querySelector(".cell-switch")) };
      const again = focus && [...made.querySelectorAll("button")].find((b) => b.dataset.do === focus.do && b.dataset.star === focus.star);
      if (again) again.focus({ preventScroll: true });
    }
  }

  // --- how it looks, and what it says

  // The cells' looks (shell.css). Plugins that stopped or started change color one after another, down the chain.
  function dress(changed) {
    const beside = new Set(near()), p = chosen();
    const chain = changed && p ? stopsWith(p, plugins.map((q) => (q === p ? q : { ...q, running: true }))) : [];
    const steps = new Map([...chain].map(([q, far]) => [q.name, far]));
    for (const cell of cells) {
      const p = cell.plugin;
      cell.beside = beside.has(p);
      cell.group.setAttribute("class", ["cell", p.failed ? "failed" : !p.running && "off", p.name === open && "open",
        cell.beside && (asked ? "stops" : "near"), ["", "warm", "lit"][cell.lit], cell.scaled && cell.awake.x < 0.5 && "dot", cell.scaled && cell.awake.x < 0.03 && "bare"].filter(Boolean).join(" "));
      cell.group.style.setProperty("--wait", `${(steps.get(p.name) || 0) * 90}ms`);
      cell.body.setAttribute("aria-label", `${p.name}, ${p.failed ? "failed" : p.running ? "running" : p.on ? "not running" : "off"}`);
      cell.body.setAttribute("aria-expanded", String(p.name === open));
      for (const { page, link } of cell.pages) {
        link.classList.toggle("favorite", starred(page));
        if (page.running) {
          link.setAttribute("href", page.path);
          for (const key of ["data-pick", "role", "tabindex"]) link.removeAttribute(key);
        } else {                                             // stopped: it leads to its plugin
          link.removeAttribute("href");
          for (const [key, value] of [["data-pick", p.name], ["role", "button"], ["tabindex", 0]]) link.setAttribute(key, value);
        }
      }
    }
    say();
  }

  // "a, b and c", or "a, b, c, d, e and 7 more": each a button that looks into it.
  function links(list) {
    const some = list.length > NAMED + 1 ? list.slice(0, NAMED) : list;
    const words = some.map((p) => h("button", { type: "button", class: "cell-link", "data-pick": p.name }, p.name));
    if (some.length < list.length) words.push(`${list.length - some.length} more`);
    return words.flatMap((word, i) => (i === 0 ? [word] : [i === words.length - 1 ? " and " : ", ", word]));
  }

  function say() {
    const p = chosen(), over = !pointer.touch && plugins.find((q) => q.name === pointer.on);
    if (SAID[state]) said.replaceChildren(SAID[state]);
    else if (p && asked) said.replaceChildren(...sentence("Would stop too: ", near()));
    else if (p) {
      const needs = needsOf(p, plugins), users = usersOf(p, plugins);
      said.replaceChildren(...sentence("Needs ", needs), needs.length && users.length ? " " : "", ...sentence("Needed by ", users),
        needs.length ? (users.length ? "" : " No other plugin needs it.") : users.length ? "" : "Needs no other plugin, and none needs it.");
      const cut = [...cellOf(open).panel.box.querySelectorAll("p")].filter((q) => q.scrollHeight > q.clientHeight + 2);
      for (const q of cut) said.append(" ", q.textContent);  // what did not fit in its cell
    } else if (news) said.replaceChildren(...news.say());
    else if (over) said.replaceChildren(h("strong", {}, over.name), ` ${over.failed ? over.error : over.about}`);
    else if (cells.some((c) => c.lit === 2)) {
      const lit = cells.filter((c) => c.lit === 2).sort((a, b) => a.since - b.since);
      said.replaceChildren(...sentence("Working: ", lit.map((c) => c.plugin)));
    } else {
      const failed = plugins.filter((q) => q.failed);
      said.replaceChildren(...failed.length ? [h("span", { class: "sb-problem" }, ...links(failed), " failed."), " "] : [],
        "Press a page to open it. Press a dot to look inside its plugin", h("span", { class: "cells-touch" }, ", or hold the page"), ".");
    }
  }
  const sentence = (start, list) => (list.length ? [start, ...links(list), "."] : []);

  // --- dendrites

  // The open cell's reach for the plugins it needs, and those that need it send theirs. They start once the map has made
  // room for it, and draw back when it closes. A tree: {of: the open plugin, needs: which of the two, t: how far grown,
  // 0 to 1, list: its ways, paths}. A plugin that is not running has none.
  function grow(dt) {
    const route = routes.get(open), p = chosen();
    if (!open) grown = null;
    else if (grown !== goal && route.to === goal && route.s > 0.8 && route.mix === 1) {
      grown = goal;
      const from = plugins.indexOf(p), running = (list) => (p.running ? list.filter((q) => q.running).map((q) => plugins.indexOf(q)) : []);
      const out = counted(ways(goal, from, running(needsOf(p, plugins)))), into = counted(ways(goal, from, running(usersOf(p, plugins)), taken(out)));
      for (const [needs, list] of [[true, out], [false, into]]) {
        const old = trees.find((tree) => tree.of === open && tree.needs === needs);
        if (!list.length) { if (old) old.of = ""; continue; }                     // it has none now: they draw back
        if (old) cut(old);
        trees.push({ of: open, needs, t: old ? old.t : 0, list, paths: list.map(() => el("path", { class: needs ? "wire-out" : "wire-in" }, under)) });
      }
    }
    for (const tree of trees) {
      const there = Boolean(open) && tree.of === open;
      tree.t = still.matches ? Number(there) : clamp(tree.t + (there ? dt / (tree.needs ? 0.75 : 0.95) : -dt / 0.24), 0, 1);
      if (!tree.t && !there) cut(tree);
    }
  }
  function cut(tree) {
    for (const path of tree.paths) path.remove();
    trees = trees.filter((other) => other !== tree);
  }

  // Draws them as they are now, each as far as it has grown from its own cell. True while they grow or draw back.
  function wires() {
    for (const { needs, t, list, paths } of trees) {
      const lines = list.map((way) => line(way, cells)), far = Math.max(...lines.map((points) => points.at(-1).s)) * (1 - (1 - t) ** 2.2);
      lines.forEach((points, i) => {
        const all = points.at(-1).s, tip = far < all;
        paths[i].setAttribute("d", needs ? thread(points, 0, Math.min(all, far), [false, tip]) : thread(points, Math.max(0, all - far), all, [tip, false]));
      });
    }
    return trees.some((tree) => tree.t < 1 || tree.of !== open);
  }

  // --- who is at work

  // The server names the plugins at work twice a second, {name: whether another was working for it}.
  function work(names) {
    if (unseen() || asleep()) return;
    for (const cell of cells) if (cell.plugin.name in names) cell.work = Math.max(cell.work, names[cell.plugin.name] ? 3 : 1.5);
    if (!looking) looking = setInterval(() => { for (const cell of cells) cell.work *= 0.57; rank(); }, LOOK);
    rank();
  }

  // Which are lit, and which tinted. One that is lit stays so a while, and is not lightly passed over for another: nothing
  // may flicker. What much else rests on (the database) is nearly always at work and says little: it counts for less.
  function rank() {
    const now = performance.now(), active = cells.filter((c) => c.work > 0.25);
    const says = new Map(active.map((c) => [c, (c.work / (1 + 0.15 * usersOf(c.plugin, plugins).length)) * (c.lit === 2 ? 1.7 : 1)
      + (c.lit === 2 && now - c.since < KEEP ? 1000 : 0)]));
    active.sort((a, b) => says.get(b) - says.get(a));
    let changed = false;
    for (const cell of cells) {
      const place = active.indexOf(cell), lit = place < 0 ? 0 : place < LIT ? 2 : 1;
      if (lit === cell.lit) continue;
      if (lit === 2) cell.since = now;
      cell.lit = lit;
      cell.group.classList.toggle("lit", lit === 2);
      cell.group.classList.toggle("warm", lit === 1);
      cell.group.classList.toggle("cooling", !lit);
      changed = true;
    }
    if (changed) {
      if (!open && !said.matches(":hover, :focus-within")) say();                   // not from under the pointer
      wake();
    }
    if (!active.length) looking = clearInterval(looking) || 0;
  }

  // --- a plugin renewed, and Second Brain itself

  // Its files changed: it renews itself, from its nucleus. Several do it one after another.
  function renew(name) {
    if (asleep() || unseen()) { renewed.add(name); return; }
    const cell = cellOf(name), going = cells.filter((c) => c.renew);
    if (!cell || cell.renew) return;
    const all = [...going.map((c) => c.plugin), cell.plugin];
    if (!still.matches && name !== open) cell.renew = { t: -0.16 * going.filter((c) => c.renew.t <= 0.16).length, skin: null };
    announce(() => [...links(all), all.length > 1 ? " were updated." : " was updated."]);
    wake();
  }

  function renewAll() {
    const names = renewed;
    renewed = new Set();
    for (const name of names) renew(name);
  }

  const asleep = () => state === "quitting" || state === "restarting" || state === "off";

  // How far each plugin is from the end of the chain: those it needs, or (over: true) those that need it.
  function depths(over) {
    const deep = new Map(), of = (p, seen) => {
      if (deep.has(p) || seen.includes(p)) return deep.get(p) || 0;
      const next = over ? usersOf(p, plugins) : needsOf(p, plugins);
      const far = next.length ? 1 + Math.max(...next.map((q) => of(q, [...seen, p]))) : 0;
      deep.set(p, far);
      return far;
    };
    for (const p of plugins) of(p, []);
    return deep;
  }

  // Second Brain stops as the kernel stops it, a plugin before those it needs: each cell draws into its nucleus. Back
  // again, each grows out of it, first what the others need.
  function follows(now) {
    const slept = asleep();
    state = now;
    stage.classList.toggle("dark", now === "off");
    stage.inert = asleep();
    if (asleep() && !slept) {
      if (open) look(open);
      woken = false;
      const deep = depths(true);
      for (const cell of cells) Object.assign(cell, { up: 0, turn: clock + deep.get(cell.plugin) * 0.19 + foam.chance(cell.plugin.name) * 0.34, work: 0 });
      if (still.matches) for (const cell of cells) Object.assign(cell, { awake: at(0), turn: 0 });
    } else if (slept && !asleep()) {                         // the plugins are read again now (home.js), then they wake
      woken = true;
      patience = Date.now() + 8000;
      setTimeout(() => { if (woken && !asleep()) wakeUp(); }, 8100);
    }
    say();
    wake();
  }
  function wakeUp() {
    const deep = depths(false);
    let all = true;
    for (const cell of cells) {
      const coming = cell.plugin.on && !cell.plugin.running && !cell.plugin.failed;             // not loaded yet, or never will be
      if (cell.up || (coming && Date.now() < patience)) { all = all && cell.up; continue; }
      Object.assign(cell, { up: 1, turn: clock + deep.get(cell.plugin) * 0.13 + foam.chance(cell.plugin.name) * 0.3 });
      if (still.matches) Object.assign(cell, { awake: at(1), turn: 0 });
    }
    if (all) woken = false;
    wake();
  }

  // An update: a slow wave goes through the cells, from left to right, for as long as it takes. Not while the kernel asks.
  function pass(dt) {
    const on = state === "updating" && !still.matches && document.getElementById("dialog-layer").hidden;
    wave += ((on ? 1 : 0) - wave) * (1 - Math.exp(-dt * 4));
    if (!on && wave < 0.01) front = -0.3 * width;
    front += dt * width * 0.5;
    if (front > width * 1.35) front = -0.35 * width;
  }

  // --- hands

  // Look into a plugin; into the one that is open: close it. byKey: the focus goes in with it, and out again.
  function look(name, byKey = false) {
    const from = open;
    open = open === name ? "" : name;
    asked = false;
    if (!open && (byKey || stage.querySelector(".cell-panel:focus-within"))) cellOf(from).body.focus({ preventScroll: true });
    laid = favorites;
    show();
    if (!open) return;
    const { panel } = cellOf(open);
    if (byKey) panel.box.querySelector(".cell-switch").focus({ preventScroll: true });
    const view = box.closest("main"), middle = goal.points[plugins.indexOf(chosen())].y + stage.getBoundingClientRect().top;     // all of it in view
    const { top, bottom } = view.getBoundingClientRect(), above = middle - panel.h / 2 - 50 - top, below = middle + panel.h / 2 + 50 - bottom;
    const by = below > 0 ? Math.min(below, above) : Math.min(above, 0);
    if (by) view.scrollBy({ top: by, behavior: still.matches ? "auto" : "smooth" });
  }

  function answer() {                                        // the command bar asked for one
    const cell = cellOf(wanted);
    if (!cell || !width) return;
    wanted = "";
    if (open !== cell.plugin.name) look(cell.plugin.name);
  }

  // Turn the open one on or off. The kernel asks the person first: a moment later, if it has not answered by then,
  // the map shows what would stop.
  async function flip() {
    const p = chosen();
    if (flipping) return;
    flipping = p.name;
    const asking = p.on && setTimeout(() => { if (open === p.name) { asked = true; show(); } }, 200);
    await act.current.flip(p);
    clearTimeout(asking);
    flipping = "";
    setTimeout(() => { if (asked && !flipping) { asked = false; show(); } }, 120);        // sooner, if the plugins changed (update)
  }

  function star(path) {
    if (!favorites.includes(path) && favorites.length >= FAVORITES) return toast(`${FAVORITES} favorites at most: take one back first.`);
    const page = cellOf(open).pages.find((q) => q.page.path === path);
    for (let i = 0; i < N; i++) page.edge.v[i] += favorites.includes(path) ? -120 : 160;       // it shrinks, or swells
    return act.current.star(path);
  }

  function press(on, byKey) {
    const { pick, star: path, do: what } = on.dataset;
    if (pick) look(pick, byKey);
    else if (path) star(path);
    else if (what === "flip") flip();
    else if (what === "close") look(open, byKey);
  }

  const PRESSED = "[data-pick], [data-star], [data-do]";
  let down = null;                     // the press under way: {on, x, y, cell, timer}
  let acted = false;                   // this press did something: its click does nothing more
  let linger = 0;

  function glance(x, y, touch) {
    const map = svg.getBoundingClientRect();
    Object.assign(pointer, { x: x - map.left, y: y - map.top, to: 1, touch });
    clearTimeout(linger);
    if (touch) linger = setTimeout(() => { pointer.to = 0; wake(); }, LINGER);
    wake();
  }
  function release() {
    if (!down) return;
    clearTimeout(down.timer);
    if (down.cell) down.cell.held = 0;
    down = null;
    wake();
  }
  const hands = {
    pointerdown(event) {
      release();
      acted = false;
      if (event.button) return;
      const group = event.target.closest(".cell"), cell = group && cells.find((c) => c.group === group), on = event.target.closest(PRESSED);
      const map = svg.getBoundingClientRect(), touch = event.pointerType === "touch";
      if (cell) ripple(event.clientX - map.left, event.clientY - map.top);
      if (touch) glance(event.clientX, event.clientY, true);
      down = { on, x: event.clientX, y: event.clientY, cell };
      if (touch && cell && event.target.closest("a[href]") && cell.plugin.name !== open) {       // held: it swells under the finger, then opens
        const mine = down;
        down.timer = setTimeout(() => {
          cell.held = 1;
          wake();
          mine.timer = setTimeout(() => { release(); acted = true; look(cell.plugin.name); }, HOLD - 130);
        }, 130);
      }
    },
    pointerup(event) {                                       // not the click: the cell may have moved from under the pointer since
      if (!down) return;
      const { on, x, y } = down;
      release();
      if (!on || !on.isConnected || Math.hypot(event.clientX - x, event.clientY - y) > 12) return;
      acted = true;
      press(on);
    },
    pointercancel: release,
    pointermove(event) {
      if (event.pointerType !== "mouse") return;
      const group = event.target.closest(".cell"), cell = group && cells.find((c) => c.group === group), on = cell ? cell.plugin.name : "";
      glance(event.clientX, event.clientY, false);
      if (on === pointer.on) return;
      pointer.on = on;
      if (!open) say();
    },
    pointerleave() {
      if (pointer.touch) return;
      Object.assign(pointer, { to: 0, on: "" });
      if (!open) say();
      wake();
    },
    click(event) {                                           // from the keyboard, or a screen reader; a held page's is not followed
      if (acted && event.detail) return event.preventDefault();
      const on = event.target.closest(PRESSED);
      if (on) press(on, event.detail === 0);
    },
    keydown(event) {
      if (event.key === "Escape" && open) return look(open, true);
      const on = (event.key === "Enter" || event.key === " ") && event.target.closest("svg") && event.target.closest(PRESSED);
      if (!on) return;
      event.preventDefault();
      press(on, true);
    },
    contextmenu(event) { if (pointer.touch && event.target.closest(".cell-page")) event.preventDefault(); },       // a finger held on it
    dragstart(event) { event.preventDefault(); },
    focusin: wake,
    focusout: wake,
  };
  for (const [name, fn] of Object.entries(hands)) (name === "pointermove" || name === "pointerleave" ? stage : box).addEventListener(name, fn);
  stage.addEventListener("touchmove", (event) => glance(event.touches[0].clientX, event.touches[0].clientY, true), { passive: true });    // while it scrolls, too

  // Escape closes a cell the mouse opened too: nothing has the focus then, so the map itself hears no key.
  const escape = (event) => {
    if (event.key !== "Escape" || !open || event.target !== document.body || event.defaultPrevented) return;
    if (!document.body.classList.contains("paged") && document.getElementById("dialog-layer").hidden) look(open);
  };
  document.addEventListener("keydown", escape);

  const seen = new ResizeObserver(() => {
    if (!stage.clientWidth || stage.clientWidth === width) return;
    width = stage.clientWidth;
    build();
    show({ snap: true });
    if (wanted) answer();
  });
  seen.observe(stage);

  document.addEventListener("visibilitychange", seenAgain);
  const watched = () => {
    const at = stage.getBoundingClientRect(), seen = Math.min(at.bottom, innerHeight) - Math.max(at.top, 0);
    return !unseen() && seen > Math.min(at.height, innerHeight) * 0.5;
  };

  follows(power.state());
  return { update, answer, work, renew, watched, power: follows, end() { document.removeEventListener("visibilitychange", seenAgain); clearInterval(looking); document.removeEventListener("keydown", escape); seen.disconnect(); cancelAnimationFrame(picture); clearTimeout(linger); release(); } };
}
