// The geometry of the map on Home (cells.js draws it): the plugins as foam, every one a cell among thick walls.
//
// The cells are a power diagram: each has a point and a weight, and the wall between two is where their claims are
// equal, so cells never overlap and leave no gap, wherever the points are. To lay the map out, the points settle: again
// and again each moves to its cell's middle and gains or loses weight, until every cell has about its size. The steps
// of that are kept (a layout's `way`): along them no cell runs into another, so the map moves along them too.

export const WALL = 5;                 // half a wall's thickness, px
export const FLOOR = 21;               // what a cell keeps under its pages, for the plugin's own dot, px
const RIM = 9;                         // what it keeps around them
export const FAVORITE = 5.2;           // a favorite's size (another page's is 2.2 or more, a small plugin's about 0.8)
const SOFT = 40;                       // the rounds over which a cell that opens swells

// A round shape is a length for each of N directions from a point.
export const N = 48;
export const DIR = [...Array(N)].map((_, k) => [Math.cos((k / N) * 2 * Math.PI), Math.sin((k / N) * 2 * Math.PI)]);

export const clamp = (v, least, most) => Math.max(least, Math.min(most, v));
export const smooth = (t) => { t = clamp(t, 0, 1); return t * t * (3 - 2 * t); };
export const narrow = (w) => w < 480;                        // a phone: fewer in a row, and smaller
const sum = (list) => list.reduce((a, b) => a + b, 0);

// A number from 0 to 1 that is always the same for the same words: the map looks thrown together, but never changes.
export function chance(words) {
  let h = 2166136261;
  for (const c of words) h = Math.imul(h ^ c.charCodeAt(0), 16777619);
  return ((h >>> 0) % 9973) / 9973;
}

// --- walls and shapes ----------------------------------------------------------------------------------------------

// A wall is {nx, ny, w}: the points p with nx * p.x + ny * p.y < w are on this side of it. The one between a and b, from a's side:
export function wallOf(a, b) {
  const dx = b.x - a.x, dy = b.y - a.y, d = Math.hypot(dx, dy) || 0.01;
  return { nx: dx / d, ny: dy / d, w: (b.x ** 2 + b.y ** 2 - a.x ** 2 - a.y ** 2 + a.weight - b.weight) / (2 * d) };
}
const edges = (w, h) => [{ nx: 1, ny: 0, w: w + WALL }, { nx: -1, ny: 0, w: WALL }, { nx: 0, ny: 1, w: h + WALL }, { nx: 0, ny: -1, w: WALL }];

// The part of a shape (its corners) on this side of a wall.
function half(shape, { nx, ny, w }) {
  const kept = [];
  for (let i = 0; i < shape.length; i++) {
    const p = shape[i], q = shape[(i + 1) % shape.length], a = p.x * nx + p.y * ny - w, b = q.x * nx + q.y * ny - w;
    if (a <= 0) kept.push(p);
    if (a * b < 0) kept.push({ x: p.x + ((q.x - p.x) * a) / (a - b), y: p.y + ((q.y - p.y) * a) / (a - b) });
  }
  return kept;
}

// Its middle and its area, {x, y, area}, or null if nothing is left of it.
function measure(shape) {
  let x = 0, y = 0, a = 0;
  shape.forEach((p, i) => {
    const q = shape[(i + 1) % shape.length], c = p.x * q.y - q.x * p.y;
    a += c;
    x += (p.x + q.x) * c;
    y += (p.y + q.y) * c;
  });
  return shape.length < 3 || Math.abs(a) < 1 ? null : { x: x / (3 * a), y: y / (3 * a), area: Math.abs(a) / 2 };
}

// Every point's cell in a map w by h: {shape, walls (the map's edges too), m: its middle and area, or null}.
export function foam(points, w, h) {
  const all = [{ x: -WALL, y: -WALL }, { x: w + WALL, y: -WALL }, { x: w + WALL, y: h + WALL }, { x: -WALL, y: h + WALL }];
  return points.map((a) => {
    const walls = points.filter((b) => b !== a).map((b) => wallOf(a, b));
    const shape = walls.reduce((s, wall) => (s.length ? half(s, wall) : s), all);
    return { shape, walls: [...walls, ...edges(w, h)], m: measure(shape) };
  });
}

// The round shape inside walls, seen from c, kept off each wall by its inset (the last inset is for the walls after it
// too). Every wall has a say in every direction, less the further it is, so a shape changes smoothly while walls
// come and go, and never crosses one. The higher `square`, the further it fills the corners.
export function round(c, walls, insets, square, out = new Float64Array(N)) {
  const near = walls.map((l, i) => {
    const d = Math.max(2, l.w - l.nx * c.x - l.ny * c.y - insets[Math.min(i, insets.length - 1)]);
    return [l.nx / d, l.ny / d];
  });
  for (let k = 0; k < N; k++) {
    const [x, y] = DIR[k];
    let top = 1e-6, all = 0;
    for (const l of near) top = Math.max(top, l[0] * x + l[1] * y);
    for (const l of near) {
      const u = (l[0] * x + l[1] * y) / top;
      if (u > 0.2) all += u ** square;
    }
    out[k] = 1 / (top * (all || 1) ** (1 / square));
  }
  return out;
}

// How far a round shape goes toward (x, y); and how large some points around its middle can be drawn and stay inside.
export function reach(r, x, y) {
  const a = ((Math.atan2(y, x) / (2 * Math.PI) + 1) % 1) * N, i = Math.floor(a), t = a - i;
  return r[i % N] * (1 - t) + r[(i + 1) % N] * t;
}
export const roomFor = (r, points) => Math.min(...points.map(([x, y]) => reach(r, x, y) / Math.hypot(x, y)));
export const corners = (w, h) => [[-1, -1], [0, -1], [1, -1], [1, 0], [1, 1], [0, 1], [-1, 1], [-1, 0]].map(([x, y]) => [(x * w) / 2, (y * h) / 2]);

// --- settling ------------------------------------------------------------------------------------------------------

// A layout: {h, points, way: [points...], cells, from: the points these cells are of, areas}. open: {at, points (what its cell must hold), was, need (its
// size before and after), shift (how far each point is moved to make room)}.
export function settle(w, h, points, sizes, rounds, open) {
  const way = [];
  const level = (list) => {                                  // only the differences between weights count
    const mean = sum(list.map((p) => p.weight)) / list.length;
    return list.map((p) => ({ ...p, weight: p.weight - mean }));
  };
  let cells, from;
  for (let r = 0; ; r++) {
    if (open && r < SOFT) {                                  // it swells: at once, it would swallow the small ones
      sizes[open.at] = open.was + ((open.need - open.was) * (r + 1)) / SOFT;
      points = points.map((p, i) => ({ ...p, x: p.x + open.shift[i][0] / SOFT, y: p.y + open.shift[i][1] / SOFT }));
    }
    cells = foam(points, w, h);
    from = points;
    if (r % 4 === 0) way.push(level(points));
    const unit = ((w + 2 * WALL) * (h + 2 * WALL)) / sum(sizes);
    if (r >= rounds && (r > rounds + 200 || cells.every(({ m }, i) => m && m.area > unit * sizes[i] * 0.6))) break;
    points = points.map((p, i) => {
      const want = unit * sizes[i], { m } = cells[i];
      if (!m) return { ...p, weight: p.weight + want * 0.5 };                     // squeezed out: let it back in
      return { x: p.x + (m.x - p.x) * 0.7, y: p.y + (m.y - p.y) * 0.7, weight: p.weight + (want - m.area) * (m.area < want * 0.5 ? 0.3 : 0.12) };
    });
    if (open && r >= SOFT + 8 && r % 5 === 4) {              // larger, until what it must hold fits
      const { m, walls } = cells[open.at], grown = m && m.area > unit * sizes[open.at] * 0.94;       // it is as large as was asked
      if (grown && roomFor(round(m, walls, [WALL], 8), open.points) < 1.04) {
        sizes[open.at] *= 1.05;
        if (r > rounds - 20 && rounds < 260) rounds += 5;
      }
    }
  }
  points = level(points);
  way.push(points);
  return { h, points, way, cells, from, areas: cells.map((c) => (c.m ? c.m.area : 0)) };
}

// --- the map -------------------------------------------------------------------------------------------------------

const longest = (words) => Math.max(...words.map((word) => word.length));
const pageSize = (page, favorites) => (favorites.includes(page.path) ? FAVORITE
  : 2.2 + clamp((longest(page.title.split(" ")) - 7) * 0.16, 0, 1.2));
// A plugin's name, on two lines if it is long and has an underscore.
export const nameLines = (name) => (name.length > 9 && name.includes("_") ? name.split(/(?<=_)/) : [name]);
function sizeOf({ name, pages }, favorites) {
  if (pages.length) return sum(pages.map((page) => pageSize(page, favorites))) * (pages.length > 1 ? 1.3 : 1.1) + 0.7;
  const letters = longest(nameLines(name));
  return 0.48 + 0.05 * letters + 0.06 * Math.max(0, letters - 9);
}

// Where every plugin is while none is open. plugins: [{name, pages: [{path, title}]}]; favorites: paths, in order.
// The plugins of the favorites are along the top (two by two on a phone). Every other one starts from a place of its
// own, so that starring a page moves the others little, and the map is the same at every visit.
export function atRest(plugins, favorites, w) {
  const sizes = plugins.map((p) => sizeOf(p, favorites)), all = sum(sizes);
  const h = Math.round((all * (narrow(w) ? 4300 : 5700)) / w);
  const rank = (p) => Math.min(...p.pages.map((page) => (favorites.includes(page.path) ? favorites.indexOf(page.path) : Infinity)));
  const tops = plugins.filter((p) => rank(p) < Infinity).sort((a, b) => rank(a) - rank(b));
  const paged = plugins.filter((p) => p.pages.length).sort((a, b) => (a.name < b.name ? -1 : 1));
  const top = sum(tops.map((p) => sizes[plugins.indexOf(p)])) / all;             // the favorites' part of the height
  const across1 = narrow(w) ? Math.min(2, tops.length) : tops.length, down1 = Math.ceil(tops.length / across1);
  const across2 = narrow(w) ? 3 : 5, down2 = Math.ceil(paged.length / across2);
  const start = (p) => {
    const dx = chance(p.name) - 0.5, dy = chance(`${p.name}.`) - 0.5;
    if (tops.includes(p)) {
      const column = tops.indexOf(p) % across1, row = Math.floor(tops.indexOf(p) / across1);
      return { x: (w * (column + 0.5 + dx * 0.3)) / across1, y: (h * top * (row + 0.5 + (column % 2 ? 0.16 : -0.16) + dy * 0.2)) / down1 };
    }
    if (p.pages.length) {                                    // in rows under them, every second one shifted
      const column = paged.indexOf(p) % across2, row = Math.floor(paged.indexOf(p) / across2);
      return { x: (w * (column + 0.5 + (row % 2 ? 0.22 : -0.22) + dx * 0.3)) / across2, y: h * (top + ((1 - top) * (row + 0.5 + dy * 0.4)) / down2) };
    }
    return { x: (dx + 0.5) * w, y: h * (top * 0.55 + (1 - top * 0.55) * (dy + 0.5)) };          // the small ones, anywhere
  };
  return settle(w, h, plugins.map((p, i) => ({ ...start(p), weight: sizes[i] * 1200 })), sizes, 200);
}

// The same map with some plugins stopped (smaller) or failed (larger, for the name), and one open, which the others
// make room for. rest: atRest's; open: the open one's name, or ""; near: the names shown with it; panel: {w, h},
// what its cell must hold.
export function squeezed(rest, plugins, favorites, w, { open, near, panel }) {
  const base = plugins.map((p) => sizeOf(p, favorites)), unit = (w * rest.h) / sum(base);
  const sizes = plugins.map((p, i) => {
    let size = base[i];
    if (p.name === open) return size;
    if (p.failed && !p.pages.length) size *= 1.5;
    else if (!p.running) size *= p.pages.length ? 0.72 : 0.8;
    if (open && !near.has(p.name)) size *= p.pages.length ? 0.72 : 0.6;
    else if (open && !p.pages.length) size *= !narrow(w) ? 1.25 : p.name.length > 9 ? 2.2 : 1.7;
    return size;
  });
  let layout;
  const at = plugins.findIndex((p) => p.name === open);
  if (at < 0) layout = settle(w, rest.h, rest.points, sizes, 70);
  else {
    const need = 0.85 * ((panel.w + 16) ** 2 + (panel.h + 16) ** 2), mid = rest.points[at], others = (sum(sizes) - sizes[at]) * unit;
    const h = Math.round(Math.max(rest.h, (need + others) / w)), more = h - rest.h, spare = Math.max(1, (w * h - need) / others);
    sizes.forEach((size, i) => { if (i !== at) sizes[i] = size * spare; });       // they give up no more than it needs
    const across = clamp(mid.x, Math.min(w / 2, panel.w / 2 + 24), Math.max(w / 2, w - panel.w / 2 - 24));
    const down = clamp(mid.y + more / 2, panel.h / 2 + 24, h - panel.h / 2 - 24);
    const shift = rest.points.map((p, i) => (i === at ? [across - mid.x, down - mid.y] : [0, more * smooth((p.y - mid.y + 40) / 80)]));
    layout = settle(w, h, rest.points, sizes, 130, { at, points: corners(panel.w, panel.h), was: sizes[at], need: need / unit, shift });
  }
  layout.way.unshift(rest.points);
  return layout;
}

// --- the pages in a cell -------------------------------------------------------------------------------------------

// Where a plugin's pages are in its resting cell: a point for each, from the cell's middle. One above the other, or
// side by side in a wide cell.
export function pagesAt({ shape, walls, m }, pages, favorites) {
  if (pages.length < 2) return null;
  const r = round(m, walls, [WALL], 6), wide = reach(r, 1, 0) + reach(r, -1, 0), tall = reach(r, 0, 1) + reach(r, 0, -1);
  const beside = wide > tall * 1.6, room = half(shape, { nx: 0, ny: 1, w: m.y + reach(r, 0, 1) - FLOOR + 4 });
  const sizes = pages.map((page) => pageSize(page, favorites)), unit = measure(room).area / sum(sizes);
  let points = pages.map((_, i) => {
    const part = (i + 0.5) / pages.length - 0.5;
    return { x: m.x + (beside ? part * wide * 0.7 : 0), y: beside ? m.y - FLOOR / 2 : m.y + part * tall * 0.7, weight: 0 };
  });
  for (let round = 0; round < 60; round++) {
    points = points.map((a, i) => {
      const mine = measure(points.reduce((s, b) => (a === b ? s : half(s, wallOf(a, b))), room));
      if (!mine) return { ...a, weight: a.weight + 300 };
      return { x: beside ? a.x + (mine.x - a.x) * 0.6 : a.x, y: beside ? a.y : a.y + (mine.y - a.y) * 0.6,
        weight: a.weight + (unit * sizes[i] - mine.area) * 0.1 };
    });
  }
  return points.map((p) => ({ x: p.x - m.x, y: p.y - m.y, weight: p.weight }));
}

// The room each of them has now, [{c: its middle, walls, insets}], for round(): in a cell whose lowest point is at
// `bottom`, `grown` times as wide as at rest.
export function pageRooms({ shape, walls, m }, points, bottom, grown) {
  const floor = { nx: 0, ny: 1, w: bottom - FLOOR }, all = [...walls, floor], insets = [...walls.map(() => WALL + RIM), 0];
  if (!points) return [{ c: { x: m.x, y: m.y - FLOOR * 0.28 }, walls: all, insets }];
  const now = points.map((p) => ({ x: m.x + p.x * grown, y: m.y + p.y * grown, weight: p.weight * grown * grown }));
  const room = half(shape, { ...floor, w: floor.w + 4 });
  return now.map((a) => {
    const between = now.filter((b) => b !== a).map((b) => wallOf(a, b));
    return { c: measure(between.reduce(half, room)) || m, walls: [...all, ...between], insets: [...insets, ...between.map(() => 2.5)] };
  });
}
