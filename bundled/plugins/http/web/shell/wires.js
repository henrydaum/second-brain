// The dendrites of the map on Home (cells.js draws them): the ways from an open cell to the plugins it needs, and from
// those that need it.
//
// They run in the empty space between the cells. A place where three cells meet is a crossing, a wall between two
// crossings a street, and a way is the shortest along the streets. It is kept as the cells that meet at each crossing,
// not as places: where three cells meet is worked out anew for each picture, so a way moves with the cells.

import { smooth, reach } from "./foam.js";

const power = (p, x, y) => (p.x - x) ** 2 + (p.y - y) ** 2 - p.weight;
const streets = new WeakMap();
function crossings(L) {
  if (streets.has(L)) return streets.get(L);
  const all = new Map(), points = L.from;
  const crossing = (p) => {
    const by = points.map((q, i) => [power(q, p.x, p.y), i]).sort((a, b) => a[0] - b[0]).slice(0, 3);
    if (by.length < 3 || by[2][0] - by[0][0] > 3) return null;                     // on the map's edge
    const ids = by.map((b) => b[1]).sort((a, b) => a - b), key = ids.join();
    if (!all.has(key)) all.set(key, { key, ids, x: p.x, y: p.y, next: new Map() });
    return all.get(key);
  };
  L.cells.forEach(({ shape }, i) => {
    const mine = shape.map(crossing);
    mine.forEach((a, k) => {
      const b = mine[(k + 1) % mine.length];
      if (!a || !b || a === b) return;
      const len = Math.hypot(a.x - b.x, a.y - b.y);
      a.next.set(b.key, { to: b, len });
      b.next.set(a.key, { to: a, len });
    });
  });
  streets.set(L, all);
  return all;
}

// The ways from one cell to others, as a tree: they share a stem for as long as they can. avoid: streets already taken.
export function ways(L, from, targets, avoid = new Set()) {
  const all = crossings(L), far = new Map(), back = new Map(), left = new Set();
  for (const c of all.values()) if (c.ids.includes(from)) { far.set(c, 0); left.add(c); }
  while (left.size) {
    let c = null;
    for (const q of left) if (!c || far.get(q) < far.get(c)) c = q;
    left.delete(c);
    for (const { to, len } of c.next.values()) {
      if (to.ids.includes(from)) continue;                   // its own wall: it would rather start further on
      const d = far.get(c) + len + 6 + (avoid.has([c.key, to.key].sort().join("|")) ? 160 : 0);
      if (d < (far.has(to) ? far.get(to) : Infinity)) { far.set(to, d); back.set(to, c); left.add(to); }
    }
  }
  return targets.map((target) => {
    let end = null;
    for (const c of far.keys()) if (c.ids.includes(target) && (!end || far.get(c) < far.get(end))) end = c;
    if (!end) return null;
    const way = [];
    for (let c = end; c; c = back.get(c)) way.unshift(c);
    return { from, target, way, place: way.map((c) => ({ x: c.x, y: c.y })) };
  }).filter(Boolean);
}
export const taken = (list) => new Set(list.flatMap(({ way }) => way.slice(1).map((c, i) => [way[i].key, c.key].sort().join("|"))));

// How many ways go through each piece of the tree: its thickness, by Rall's rule for dendrites (a stem's thickness to
// the power 3/2 is the sum of its branches').
export function counted(list) {
  const count = new Map(), key = (way, i) => `${i ? way[i - 1].key : ""}|${way[i].key}`;
  for (const { way } of list) way.forEach((_, i) => count.set(key(way, i), (count.get(key(way, i)) || 0) + 1));
  for (const w of list) w.thick = [...w.way.map((_, i) => count.get(key(w.way, i))), 1].map((n) => Math.min(5.4, 2.7 * n ** (2 / 3)));
  return list;
}

// Where three cells meet now; while they do not (the map is on the move), where they were, or where they will.
function meet(cells, ids, was, will) {
  const [a, b, c] = ids.map((i) => ({ x: cells[i].x.x, y: cells[i].y.x, w: cells[i].claim }));
  const row = (p, q) => [2 * (q.x - p.x), 2 * (q.y - p.y), q.x ** 2 + q.y ** 2 - p.x ** 2 - p.y ** 2 + p.w - q.w];
  const [e, f, g] = row(a, b), [h, i, j] = row(a, c), det = e * i - f * h;
  if (Math.abs(det) < 1) return was;
  const x = (g * i - f * j) / det, y = (e * j - g * h) / det;
  const far = (p) => Math.hypot(x - p.x, y - p.y) > 70;
  return !far(will) || !far(was) ? { x, y } : will;
}

// The line of a way as it is now: [{x, y, s: how far along, w: how thick}], every 4 px, its corners rounded.
export function line(way, cells) {
  way.place = way.way.map((c, i) => meet(cells, c.ids, way.place[i], c));
  const rim = (i, p, under) => {                             // a little under the skin of a cell, toward p
    const { c, edge } = cells[i], dx = p.x - c.x, dy = p.y - c.y, d = Math.hypot(dx, dy) || 1, r = Math.max(2, reach(edge.r, dx, dy) - under);
    return { x: c.x + (dx / d) * r, y: c.y + (dy / d) * r };
  };
  const P = [rim(way.from, way.place[0], 10), ...way.place, rim(way.target, way.place.at(-1), 6)];
  const raw = [];
  const add = (x, y, w) => raw.push({ x, y, w });
  add(P[0].x, P[0].y, way.thick[0]);
  for (let i = 1; i < P.length - 1; i++) {
    const a = P[i - 1], v = P[i], b = P[i + 1], la = Math.hypot(v.x - a.x, v.y - a.y) || 1, lb = Math.hypot(b.x - v.x, b.y - v.y) || 1;
    const ra = Math.min(15, la / 2) / la, rb = Math.min(15, lb / 2) / lb;
    const p = { x: v.x + (a.x - v.x) * ra, y: v.y + (a.y - v.y) * ra }, q = { x: v.x + (b.x - v.x) * rb, y: v.y + (b.y - v.y) * rb };
    const wa = way.thick[i - 1], wb = way.thick[i];
    for (let t = 0; t <= 1; t += 1 / 6) add((1 - t) ** 2 * p.x + 2 * t * (1 - t) * v.x + t * t * q.x, (1 - t) ** 2 * p.y + 2 * t * (1 - t) * v.y + t * t * q.y, wa + (wb - wa) * smooth(t));
  }
  add(P.at(-1).x, P.at(-1).y, way.thick.at(-1));
  const out = [{ ...raw[0], s: 0 }];
  let s = 0;
  for (let i = 1; i < raw.length; i++) {
    const a = raw[i - 1], b = raw[i], d = Math.hypot(b.x - a.x, b.y - a.y), n = Math.ceil(d / 4);
    for (let k = 1; k <= n; k++) out.push({ x: a.x + ((b.x - a.x) * k) / n, y: a.y + ((b.y - a.y) * k) / n, w: a.w + ((b.w - a.w) * k) / n, s: s + (d * k) / n });
    s += d;
  }
  return out;
}

// A line as a shape, from `start` to `end` of its length: a living thread, a little uneven, wide where it leaves its
// cell and where it takes hold. tips: [the start is a growing tip, the end is].
export function thread(pts, start, end, tips) {
  const all = pts.at(-1).s, left = [], right = [];
  if (end - start < 3) return "";
  const inside = pts.filter((p) => p.s >= start && p.s <= end);
  if (inside.length < 3) return "";
  inside.forEach((p, i) => {
    const a = inside[Math.max(0, i - 1)], b = inside[Math.min(inside.length - 1, i + 1)], d = Math.hypot(b.x - a.x, b.y - a.y) || 1;
    const nx = -(b.y - a.y) / d, ny = (b.x - a.x) / d, calm = smooth((p.s - 14) / 26) * smooth((all - p.s - 10) / 26);
    const lean = calm * (0.9 * Math.sin(p.s / 15) + 0.5 * Math.sin(p.s / 6.7 + 1));
    let w = p.w * (1 + calm * 0.16 * Math.sin(p.s / 9.5 + 2)) + 8 * Math.exp(-Math.max(0, p.s - 8) / 4.5) + 4 * Math.exp(-Math.max(0, all - 5 - p.s) / 3);
    if (tips[0]) w *= smooth((p.s - start + 2) / 20);
    if (tips[1]) w *= smooth((end - p.s + 2) / 20);
    w = Math.max(0.5, w) / 2;
    left.push([p.x + nx * (lean + w), p.y + ny * (lean + w)]);
    right.push([p.x + nx * (lean - w), p.y + ny * (lean - w)]);
  });
  const go = (list) => list.map(([x, y]) => `${x.toFixed(1)} ${y.toFixed(1)}`).join("L");
  return `M${go(left)}L${go(right.reverse())}Z`;
}
