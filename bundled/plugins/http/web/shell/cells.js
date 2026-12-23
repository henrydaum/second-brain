// The map on Home: every plugin is a cell, and its pages are in it, links to them. The favorites are the largest,
// green, along the top. A plugin that is off is filled in, one that failed is red.
//
// The dot in a cell is the plugin itself. Pressed (or a page held with a finger, or anywhere on a cell with no page),
// the cell swells and is looked into: its switch, what it does, and its pages with a star each. The others make room,
// and the plugins it needs and those that need it are ringed and named. While the kernel asks whether to turn one
// off, what would stop with it is dashed. A plugin's name is in its cell only when it matters: near the pointer (or
// the finger), when it failed, or as above; the line under the map says the rest.
//
// How it moves: foam.js says where every cell belongs. Each is drawn there by springs, along the way that layout
// settled, with a core no neighbor's wall may cover, and its walls are worked out anew for each picture, so cells push
// each other and never overlap. Its edge has a wobble of its own. Pictures are drawn only while something moves; for a
// person who asked for less motion, everything is simply there. The rest of Home is Blocky and moves at once: this
// map is the one thing on it that looks alive.

import { html, useEffect, useRef } from "/kit/v1/ui.js";
import { h } from "./dom.js";
import { toast } from "./notices.js";
import { FAVORITES } from "./pages.js";
import * as foam from "./foam.js";
import { N, DIR, WALL, FLOOR, clamp, smooth, reach, roomFor, corners, round } from "./foam.js";

const TITLE = '"Second Brain Display"', NAME = '"JetBrains Mono"';      // the pages' and the plugins' (shell.css: .cell text)
const NAMED = 5;                       // plugins named in a sentence, before "and 7 more"
const HOLD = 430;                      // ms a finger rests on a page to look into its plugin
const PANEL = 268;                     // what an open cell holds is this wide, px
const LINGER = 1600;                   // ms the names stay after the finger has gone

// The motion: how hard a cell is pulled to its place, how soon it stops swinging (1: at once), and the same of its edge.
const PULL = 12.5, DAMP = 0.64, SKIN = 27, LOOSE = 0.3;
const TRAVEL = 0.46, SWAP = 0.2;       // seconds from one map to another, and between two with the same cell open
const STEP = 0.0084;                   // the longest step of a spring, seconds

const still = matchMedia("(prefers-reduced-motion: reduce)");
const pen = document.createElement("canvas").getContext("2d");      // measures the words

let onHome = null;                     // the map on Home, once drawn
let wanted = "";                       // the plugin to look into, when there is a map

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
    Promise.all([document.fonts.load(`20px ${TITLE}`), document.fonts.load(`20px ${NAME}`)]).then(go, go);   // they are measured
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

// --- drawing -------------------------------------------------------------------------------------------------------

function el(tag, attrs, parent) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  if (parent) parent.append(node);
  return node;
}

// Lines of text, drawn at 20 px around their middle, then placed and scaled (put): {text, points: what must fit}.
function writing(lines, face, look) {
  const text = el("text", { class: look }), lead = face === NAME ? 23 : 20, drop = face === NAME ? 6.6 : 5.4;
  pen.font = `20px ${face}`;
  const points = lines.flatMap((line, i) => {
    const y = (i - (lines.length - 1) / 2) * lead, x = pen.measureText(line).width / 2;
    el("tspan", { x: 0, y: y + drop }, text).textContent = line;
    return [[-x, y - 8], [x, y - 8], [x, y + 8], [-x, y + 8]];
  });
  return { text, points };
}
function put({ text }, x, y, size) {
  text.setAttribute("transform", `translate(${x.toFixed(1)} ${y.toFixed(1)}) scale(${(size / 20).toFixed(3)})`);
}

// Every way to break words into n lines.
function broken(words, n) {
  if (n === 1) return [[words.join(" ")]];
  return words.slice(1).flatMap((_, i) => broken(words.slice(i + 1), n - 1).map((rest) => [words.slice(0, i + 1).join(" "), ...rest]));
}

// The outline of a round shape around c.
function outline(c, r) {
  const at = (i) => [c.x + DIR[i % N][0] * r[i % N], c.y + DIR[i % N][1] * r[i % N]];
  const middle = (i) => { const [a, b] = at(i), [e, f] = at(i + 1); return `${((a + e) / 2).toFixed(1)} ${((b + f) / 2).toFixed(1)}`; };
  let d = `M${middle(0)}`;
  for (let i = 1; i <= N; i++) { const [x, y] = at(i); d += `Q${x.toFixed(1)} ${y.toFixed(1)} ${middle(i)}`; }
  return `${d}Z`;
}

// --- moving --------------------------------------------------------------------------------------------------------

const at = (x = 0) => ({ x, v: 0 });                         // a number on a spring
function spring(s, to, pull, damp, dt) {
  s.v += ((to - s.x) * pull * pull - 2 * damp * pull * s.v) * dt;
  s.x += s.v * dt;
}

// The edge of a cell or a page, {R: its true shape, r: as drawn, e: the difference, v}: a wobble on top of the true
// shape, every point on a spring and tied to the two beside it, as a skin is. A new kind of shape (a page becoming
// a button) starts from the old one.
const edge = () => ({ R: new Float64Array(N), r: null, e: new Float64Array(N), v: new Float64Array(N), kind: "" });
function wobble(o, dt, steps, most, kind) {
  const { R, e, v } = o;
  if (!o.r || !dt) {
    e.fill(0);
    v.fill(0);
    o.r = Float64Array.from(R);
  } else if (o.kind !== kind) for (let i = 0; i < N; i++) e[i] = o.r[i] - R[i];
  o.kind = kind;
  const back = SKIN * SKIN, tie = back * 1.4, slow = 2 * LOOSE * SKIN;
  for (let step = 0; dt && step < steps; step++) {
    for (let i = 0; i < N; i++) v[i] += (tie * (e[(i + N - 1) % N] + e[(i + 1) % N] - 2 * e[i]) - back * e[i] - slow * v[i]) * dt;
    for (let i = 0; i < N; i++) e[i] += v[i] * dt;
  }
  for (let i = 0; i < N; i++) {
    if (most && e[i] > most) { e[i] = most; v[i] *= -0.2; }                       // not into the neighbor
    if (e[i] < -R[i] / 2) { e[i] = -R[i] / 2; v[i] = 0; }
    o.r[i] = R[i] + e[i];
  }
}

// A moving cell is thinner across the way it goes.
function stretch(R, vx, vy) {
  const speed = Math.hypot(vx, vy), by = Math.min(0.16, speed / 5200) * 1.2;
  if (by < 0.005) return;
  for (let i = 0; i < N; i++) R[i] *= 1 - by * (1 - ((DIR[i][0] * vx + DIR[i][1] * vy) / speed) ** 2);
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
  const pointer = { x: 0, y: 0, near: 0, to: 0, touch: false, on: "" };      // near: 0 to 1, how much it is there

  const cellOf = (name) => cells.find((c) => c.plugin.name === name);
  const chosen = () => plugins.find((p) => p.name === open);
  const starred = (page) => favorites.includes(page.path);
  const near = () => {                                       // the plugins shown with the open one
    const p = chosen();
    return !p ? [] : asked ? [...stopsWith(p, plugins).keys()] : [...needsOf(p, plugins), ...usersOf(p, plugins)];
  };

  // --- what there is

  function update(list, pages) {
    let next = listed(list, pages);
    const now = JSON.stringify(next.map((p) => [p.name, p.pages.map((page) => [page.path, page.title])]));
    favorites = pages.filter((p) => p.favorite).sort((a, b) => a.favorite - b.favorite).map((p) => p.path);
    if (now !== shape) {
      const rank = (p) => (p.pages.some((page) => page.favorite) ? 0 : p.pages.length ? 1 : 2);      // the order Tab goes in
      plugins = next.sort((a, b) => rank(a) - rank(b));
      shape = now;
      if (!chosen()) open = "";
      build();
      if (width) show({ snap: true });
    } else {
      plugins = plugins.map((p) => next.find((q) => q.name === p.name));
      cells.forEach((cell, i) => {
        cell.plugin = plugins[i];
        cell.pages.forEach((page, k) => { page.page = plugins[i].pages[k]; });
      });
      if (!flipping) asked = false;
      show({ changed: true });
    }
    if (wanted) answer();
  }

  function build() {
    for (const cell of cells) if (cell.panel) cell.panel.box.remove();
    kept = new Map();
    routes.clear();
    svg.replaceChildren();
    cells = plugins.map((plugin) => {
      const group = el("g", {}, svg), pick = { "data-pick": plugin.name };
      const body = el("path", { class: "cell-body", role: "button", tabindex: 0, ...pick }, group);
      const pages = plugin.pages.map((page) => {
        const link = el("a", { class: "cell-page", "aria-label": page.title }, group);
        return { page, link, path: el("path", {}, link), title: null, edge: edge(), x: at(), y: at(), size: 0 };
      });
      const hit = el("circle", { class: "cell-hit", r: pages.length ? 19 : 0, ...pick }, group);     // a finger's width around the dot
      const dot = el("circle", { class: "cell-dot" }, group), name = writing(foam.nameLines(plugin.name), NAME, "cell-name");
      group.append(name.text);
      return { plugin, group, body, pages, hit, dot, name, panel: null, edge: edge(), kicks: [], shown: 0, held: 0, c: null, to: null,
        x: at(), y: at(), weight: at(), swell: at(), dotX: at(), dotY: at(), dotR: at(), points: null, rest: 0, area: 0, claim: 0, core: 0 };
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
      const page = cell.pages[i], r = round(room.c, room.walls, room.insets, 6), words = page.page.title.split(/\s+/);
      const ways = [1, 2, 3].filter((n) => n <= words.length).flatMap((n) => broken(words, n)).map((lines) => {
        const title = writing(lines, TITLE, "");
        return { title, room: roomFor(r, title.points) - lines.length * 0.02 };
      });
      page.title = ways.reduce((a, b) => (b.room > a.room ? b : a)).title;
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
      spring(height, height.to, PULL, 0.85, step);
      for (const cell of cells) {
        const damp = cell.plugin.name === open ? 0.72 : DAMP;
        spring(cell.x, cell.to.x, PULL * 1.25, damp, step);
        spring(cell.y, cell.to.y, PULL * 1.25, damp, step);
        leash(cell);
        spring(cell.weight, cell.to.weight, PULL, damp, step);
        const under = pointer.to && !pointer.touch && pointer.on === cell.plugin.name && pointer.on !== open;
        spring(cell.swell, Math.max(under ? 1 : 0, cell.held * 2.2), PULL * 1.3, DAMP, step);
      }
      push();
    }
    pointer.near += (pointer.to - pointer.near) * (dt ? 1 - Math.exp(-dt * 11) : 1);
    svg.setAttribute("width", width);
    svg.setAttribute("height", height.x.toFixed(1));
    const drawn = foam.foam(cells.map((c) => ({ x: c.x.x, y: c.y.x, weight: c.claim })), width, height.x);
    const focus = document.activeElement && stage.contains(document.activeElement) && document.activeElement.matches(":focus-visible")
      ? document.activeElement.closest(".cell") : null;
    let busy = routes.size > 1 || [...routes.values()].some((route) => route.s < 1 || route.mix < 1)
      || Math.abs(height.x - height.to) > 0.3 || Math.abs(pointer.to - pointer.near) > 0.01;
    cells.forEach((cell, i) => { if (paintCell(cell, drawn[i], dt, steps, step, focus === cell.group)) busy = true; });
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

    const speeds = [cell.x.v, cell.y.v, cell.weight.v / 60, cell.swell.v * 8, (want - cell.shown) * 40, cell.dotX.v, cell.dotR.v,
      ...cell.edge.v, ...cell.pages.flatMap((page) => [page.x.v, page.y.v])];
    return cell.kicks.length > 0 || cell.held > 0 || speeds.some((v) => Math.abs(v) > 0.6);
  }

  // Whether a cell shows its plugin's name, 0 to 1. The small ones around the pointer do, the nearer the more.
  function named(cell, focused) {
    if (cell.plugin.failed || focused || cell.beside) return 1;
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
        cell.beside && (asked ? "stops" : "near")].filter(Boolean).join(" "));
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
    if (p && asked) said.replaceChildren(...sentence("Would stop too: ", near()));
    else if (p) {
      const needs = needsOf(p, plugins), users = usersOf(p, plugins);
      said.replaceChildren(...sentence("Needs ", needs), needs.length && users.length ? " " : "", ...sentence("Needed by ", users),
        needs.length ? (users.length ? "" : " No other plugin needs it.") : users.length ? "" : "Needs no other plugin, and none needs it.");
      const cut = [...cellOf(open).panel.box.querySelectorAll("p")].filter((q) => q.scrollHeight > q.clientHeight + 2);
      for (const q of cut) said.append(" ", q.textContent);  // what did not fit in its cell
    } else if (over) said.replaceChildren(h("strong", {}, over.name), ` ${over.failed ? over.error : over.about}`);
    else {
      const failed = plugins.filter((q) => q.failed);
      said.replaceChildren(...failed.length ? [h("span", { class: "sb-problem" }, ...links(failed), " failed."), " "] : [],
        "Press a page to open it. Press a dot to look inside its plugin", h("span", { class: "cells-touch" }, ", or hold the page"), ".");
    }
  }
  const sentence = (start, list) => (list.length ? [start, ...links(list), "."] : []);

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

  const seen = new ResizeObserver(() => {
    if (!stage.clientWidth || stage.clientWidth === width) return;
    width = stage.clientWidth;
    build();
    show({ snap: true });
    if (wanted) answer();
  });
  seen.observe(stage);

  return { update, answer, end() { seen.disconnect(); cancelAnimationFrame(picture); clearTimeout(linger); release(); } };
}
