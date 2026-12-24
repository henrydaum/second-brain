// The drawing over an approval (dialogs.js): the call as a signal, on its way from who started it, through each plugin it
// passed, to the one that asks. That one reaches for what it wants and stops short of it. The gap is the kernel.
//
//   once     the two sides fuse, and the signal crosses
//   always   the same, and the join stays, and thickens
//   no       the branch draws back, and the signal with it
//   never    the same, and what it reached for goes dark
//
// The person is green. Work a plugin started by itself has no green in it: the plugin that started it comes first. One
// that asks and is not of the bundled tree is hollow.
//
// Every cell is a distance: how far a point is from its skin. What is drawn is the line where that is 0, so cells that
// touch are one, a swelling can travel through them, and two of them can fuse. The signal takes under a second however
// long the chain, and then nothing is drawn: the person sees this many times a day.
//
// The plugins between are beads. The one the pointer is at, or a finger touched, swells into a cell with its name.

import { N, DIR, clamp, smooth, chance, nameLines } from "./foam.js";
import { TITLE, NAME, STEP, still, fonts, el, writing, put, outline, at, spring } from "./skin.js";

const G = 3;                           // px between the points the distance is worked out at
const CLEFT = 6.5;                     // px between the two sides, while nobody has answered
const DENT = 9;                        // px the branch goes into the dent it makes
const THIN = 2.6;                      // half a branch's thickness, px
const RUN = 0.85;                      // seconds the signal takes, however long the chain
const OVER = 0.72;                     // seconds an answer is shown for
const LEAST = 0.55;                    // how small a chain too long for its room is drawn
const NEAR = 20;                       // px from a bead a finger may touch
// What a call is after, by its capability; one that is not here (a plugin's) by its own name.
const WANTS = { net: "Internet", fs: "Files", proc: "Programs", plugins: "Plugins", config: "Settings", scripts: "Scripts", approvals: "Permissions", app: "Second Brain", "": "Code" };
const wants = (capability) => WANTS[capability] ?? capability.replace(/_/g, " ").replace(/^./, (c) => c.toUpperCase());

const mix = (a, b, t) => a + (b - a) * t;
const near = (a, b, k) => {            // the smaller of two distances, the corner between them filled to about k
  if (k < 0.01) return Math.min(a, b);
  const h = Math.max(k - Math.abs(a - b), 0) / k;
  return Math.min(a, b) - (h * h * k) / 4;
};
const oval = (dx, dy, a, b, p = 2.7) => {                    // a cell's shape: between an ellipse and a box, as on the map
  const u = Math.abs(dx) / a, v = Math.abs(dy) / b, f = (u ** p + v ** p) ** (1 / p);
  if (f < 0.05) return -Math.min(a, b);
  return ((f - 1) * f ** (p - 1)) / Math.hypot(u ** (p - 1) / a, v ** (p - 1) / b);
};

// The edge of one cell by itself, for outline(): the same shape, a little uneven.
const oneOf = ({ a, b, one }) => DIR.map(([dx, dy], i) => (1 + 0.04 * Math.sin((i / N) * 12.6 + one)) / ((Math.abs(dx) / a) ** 2.7 + (Math.abs(dy) / b) ** 2.7) ** (1 / 2.7));

// Draws it in box. request: the approval's detail (Question.data, kernel/security.py).
// Returns {answer(which): plays how it ends, and resolves when that is over; end(): stops it}.
export function signal(box, request) {
  let ended = false;
  const playing = fonts().then(() => {}, () => {}).then(() => (ended || !box.clientWidth || !request.chain.links.length ? null : draw(box, request)))
    .catch((error) => { console.error("an approval's drawing:", error); return null; });      // the approval itself goes on
  return {
    answer: (which) => playing.then((p) => p && p.answer(which)),
    end() { ended = true; playing.then((p) => p && p.end()); },
  };
}

function draw(box, request, scale = 1) {
  const { chain, caller, capability } = request;
  const W = box.clientWidth / scale, H = box.clientHeight / scale, small = box.clientWidth < 420, cols = Math.ceil(W / G) + 3, rows = Math.ceil(H / G) + 3;
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, "aria-hidden": "true" });
  box.replaceChildren(svg);
  const path = (look) => el("path", { class: look }, svg);
  const around = path("sig-around"), shapes = { you: path("sig-you"), cells: path("sig-cell"), wanted: path("sig-wanted"), hollow: path("sig-hollow"), lit: path("sig-lit"), page: path("sig-page") };
  const over = el("g", {}, svg);

  // --- who stands where

  const mine = chain.root === "user", names = chain.links, asks = names.at(-1);
  const label = (lines, face, look, most, parent = over) => {          // at most this large, and no wider than a third of the picture
    const made = writing(lines, face, look), size = Math.min(most, (W * 3.2) / Math.max(...made.points.map((p) => p[0])));
    parent.append(made.text);
    return { ...made, size, wide: (Math.max(...made.points.map((p) => p[0])) * size) / 20, tall: (Math.max(...made.points.map((p) => p[1])) * size) / 20 };
  };
  const cell = (name, a, b, more) => ({ name, a, b, x: 0, y: 0, swell: 0, one: chance(name) * 6.3, two: chance(`${name}.`) * 6.3, ...more });
  const nodes = [];
  if (mine) nodes.push(cell("You", small ? 24 : 33, small ? 24 : 33, { green: true, words: label(["You"], TITLE, "sig-word you", small ? 15 : 20) }));
  const plugin = (name, more) => {
    const words = label(nameLines(name), NAME, `sig-word ${more.foreign ? "foreign" : ""}`, small ? 11 : 13);
    nodes.push(cell(name, Math.max(small ? 28 : 38, words.wide + (small ? 10 : 16)), Math.max(small ? 27 : 36, words.tall + 14), { words, ...more }));
    return nodes.at(-1);
  };
  names.slice(0, -1).forEach((name, i) => (i || mine ? nodes.push(cell(name, 10, 10, { middle: true })) : plugin(name, {})));
  const asking = plugin(asks, { foreign: Boolean(caller.tree) && caller.tree !== "bundled" });
  const thing = wants(capability), title = label(thing.split(" "), TITLE, "sig-word wanted", small ? 16 : 22);
  const wanted = cell(thing, title.wide + (small ? 17 : 25), Math.max(small ? 33 : 45, title.tall + 20), { words: title });

  const middles = nodes.filter((n) => n.middle).length, links = nodes.length - 1, pad = small ? 10 : 16, arm = middles > 3 ? (small ? 19 : 32) : small ? 25 : 40;
  const bodies = nodes.reduce((s, n) => s + 2 * n.a, 0) + 2 * wanted.a, tip = small ? 10 : 13;
  const free = W - 2 * pad - bodies - arm - 2 * tip - CLEFT + DENT;
  if (middles && free / links < 9) for (const n of nodes) if (n.middle) n.a = n.b = clamp(10 - ((9 - free / links) * links) / (2 * middles), 3.5, 10);
  const least = nodes.reduce((s, n) => s + 2 * n.a, 0) + 2 * wanted.a + arm + 2 * tip + CLEFT - DENT + 3 * links + 2 * pad;
  if (least > W + 1 && scale > LEAST) return draw(box, request, Math.max(LEAST, scale * 0.98 * (W / least)));
  const used = nodes.reduce((s, n) => s + 2 * n.a, 0) + 2 * wanted.a + arm + 2 * tip + CLEFT - DENT;
  const gap = links ? clamp((W - 2 * pad - used) / links, 3, middles ? 44 : 76) : 0;
  let x = (W - used - gap * links) / 2;
  nodes.forEach((n, i) => {
    n.x = x + n.a;
    n.y = H / 2 + (n.middle ? (i % 2 ? -1 : 1) * Math.min(small ? 4 : 6, (2 * n.a + gap) * 0.24) * (0.7 + 0.6 * chance(`${n.name}y`)) : n.green ? 5 : 3);
    x += 2 * n.a + gap;
  });
  x += arm - gap;
  const bulb = { x: x + tip, y: H / 2 - 2, a: tip, b: tip * 1.4 };
  wanted.x = x + 2 * tip + CLEFT - DENT + wanted.a;             // it is dented where the branch comes to it
  wanted.y = H / 2 - 3;

  // --- the branches, and the way the signal goes: [{x, y, s: how far along}]

  const branch = (p, q, bend) => [...Array(13)].map((_, i) => {
    const t = i / 12, u = 1 - t, dx = (q.x - p.x) * 0.45;
    const [b, c] = [{ x: p.x + dx, y: p.y + bend }, { x: q.x - dx, y: q.y - bend * 0.4 }];
    return { x: u ** 3 * p.x + 3 * u * u * t * b.x + 3 * u * t * t * c.x + t ** 3 * q.x, y: u ** 3 * p.y + 3 * u * u * t * b.y + 3 * u * t * t * c.y + t ** 3 * q.y };
  });
  const branches = nodes.map((n, i) => branch(n, nodes[i + 1] || bulb, (nodes[i + 1] ? 3 : 9) * (chance(`${n.name}b`) > 0.5 ? 1 : -1)));
  const way = [{ ...nodes[0], s: 0 }];
  for (const list of branches) for (const p of list.slice(1)) way.push({ x: p.x, y: p.y, s: way.at(-1).s + Math.hypot(p.x - way.at(-1).x, p.y - way.at(-1).y) });
  way.push({ x: wanted.x, y: wanted.y, s: way.at(-1).s + wanted.x - bulb.x });
  let k = 0;
  for (const list of branches) for (let i = 0; i < 13; i++) { list[i].s = way[k].s; if (i < 12) k++; }
  for (const n of nodes) n.s = way.reduce((a, b) => (Math.hypot(b.x - n.x, b.y - n.y) < Math.hypot(a.x - n.x, a.y - n.y) ? b : a)).s;
  const stop = way.at(-2).s;                                 // the end of the branch: this far without an answer
  const along = (s) => {
    const i = clamp(way.findIndex((p) => p.s >= s), 1, way.length - 1), a = way[i - 1], b = way[i], t = clamp((s - a.s) / (b.s - a.s || 1), 0, 1);
    return { x: mix(a.x, b.x, t), y: mix(a.y, b.y, t) };
  };
  for (const n of nodes) if (n.middle) n.dot = el("circle", { class: "sig-dot", r: Math.min(2.8, Math.max(1.6, n.a * 0.32)) }, over);

  // The cells it passes between, at the edges of the picture.
  const beside = [0, 1].flatMap((side) => [...Array(Math.round(W / (small ? 62 : 76)) + 1)].map((_, i, all) => {
    const c = (what) => chance(`${asks}${side}${i}${what}`), a = (small ? 24 : 30) * (0.8 + 0.4 * c("a"));
    return cell(`${side}${i}`, a, a * (0.85 + 0.3 * c("b")), { x: (W * (i + 0.1 + 0.5 * side + 0.3 * c("x"))) / (all.length - 1), y: side ? H + (small ? 10 : 9) + 8 * c("y") : -(small ? 10 : 9) - 8 * c("y") });
  }));

  // --- the beads' names

  const beads = nodes.filter((n) => n.middle);
  let named = null;                                          // the bead whose name is shown
  function name(n) {
    if (n === named || now.ended) return;
    named = n;
    if (n && !n.tag) {
      const group = el("g", { class: "sig-tag" }), skin = el("path", {}, group), words = label(nameLines(n.name), NAME, "sig-word", (small ? 12 : 13) / scale, group);
      const a = words.wide + 14 / scale, b = words.tall + 13 / scale;
      n.tag = { group, skin, words, a, b, x: clamp(n.x, a + 4, W - a - 4), grown: at() };
    }
    if (n) svg.append(n.tag.group);                          // in front of the others
    if (still.matches) settle();
    else if (!picture) picture = requestAnimationFrame(frame);
  }
  const under = (event) => {
    const { left, top, width } = svg.getBoundingClientRect(), x = ((event.clientX - left) * W) / width, y = ((event.clientY - top) * W) / width;
    const n = beads.reduce((a, b) => (a && Math.abs(a.x - x) < Math.abs(b.x - x) ? a : b), null);
    return n && Math.abs(n.x - x) < Math.max(n.a + 3, event.pointerType === "mouse" ? 0 : NEAR / scale) && Math.abs(n.y - y) < 30 / scale ? n : null;
  };
  svg.addEventListener("pointermove", (event) => { if (event.pointerType === "mouse") name(under(event)); });
  svg.addEventListener("pointerleave", (event) => { if (event.pointerType === "mouse") name(null); });
  svg.addEventListener("pointerdown", (event) => { if (event.pointerType !== "mouse") { const n = under(event); name(n === named ? null : n); } });

  // --- how it is now

  const now = { t: 0, s: 0, strength: 1, press: at(), join: at(), neck: at(), back: at(), dark: at(), wide: at(), ended: "", since: 0 };

  const field = () => new Float32Array(cols * rows).fill(99);
  // d(x, y) taken into a field, only where it can matter.
  function into(f, x0, y0, x1, y1, k, d) {
    for (let j = clamp(Math.floor(y0 / G), 0, rows - 1); j <= clamp(Math.ceil(y1 / G) + 1, 0, rows - 1); j++) {
      for (let i = clamp(Math.floor(x0 / G), 0, cols - 1); i <= clamp(Math.ceil(x1 / G) + 1, 0, cols - 1); i++) {
        const at = j * cols + i;
        f[at] = near(f[at], d((i - 1) * G, (j - 1) * G), k);
      }
    }
  }
  const body = (f, n, k, grow = 0) => {                      // a cell: an oval, a little uneven, each in its own way
    const a = n.a + grow, b = n.b + grow, m = 26;
    into(f, n.x - a - m, n.y - b - m, n.x + a + m, n.y + b + m, k, (x, y) => {
      const dx = x - n.x, dy = y - n.y, turn = Math.atan2(dy, dx);
      return oval(dx, dy, a, b) - Math.min(a, b) * (0.03 * Math.sin(2 * turn + n.one) + 0.03 * Math.sin(3 * turn + n.two));
    });
  };
  const bump = (s) => now.strength * Math.exp(-(((s - now.s) / 15) ** 2));
  function limb(f, list, k, thick, upto = 1) {               // a branch, thicker where the signal is; upto: how much of it is out
    const count = 12 * upto;
    for (let i = 0; i < count; i++) {
      const p = list[i], part = Math.min(1, count - i), e = list[i + 1], q = { x: mix(p.x, e.x, part), y: mix(p.y, e.y, part) };
      const ra = thick(i / 12) + 4.4 * bump(p.s), rb = thick((i + part) / 12) + 4.4 * bump(mix(p.s, e.s, part)), m = 24 + Math.max(ra, rb);
      const vx = q.x - p.x, vy = q.y - p.y, long = vx * vx + vy * vy || 1;
      into(f, Math.min(p.x, q.x) - m, Math.min(p.y, q.y) - m, Math.max(p.x, q.x) + m, Math.max(p.y, q.y) + m, i ? 0 : k, (x, y) => {
        const t = clamp(((x - p.x) * vx + (y - p.y) * vy) / long, 0, 1);
        return Math.hypot(x - p.x - vx * t, y - p.y - vy * t) - mix(ra, rb, t);
      });
    }
  }

  // The line where a field is 0 (marching squares), as one smooth path.
  function skin(f, level = 0) {
    const next = new Map(), points = new Map();
    const cut = (i, j, down) => {                            // where it crosses the side from (i, j) to the right, or down
      const key = (j * cols + i) * 2 + down;
      if (!points.has(key)) {
        const a = f[j * cols + i] - level, b = f[(j + down) * cols + i + 1 - down] - level, t = clamp(a / (a - b), 0.02, 0.98);
        points.set(key, [(i - 1 + (down ? 0 : t)) * G, (j - 1 + (down ? t : 0)) * G]);
      }
      return key;
    };
    for (let j = 0; j < rows - 1; j++) {
      for (let i = 0; i < cols - 1; i++) {
        const o = j * cols + i, a = f[o] < level, b = f[o + 1] < level, c = f[o + cols + 1] < level, d = f[o + cols] < level;
        if (a === b && b === c && c === d) continue;
        const top = () => cut(i, j, 0), right = () => cut(i + 1, j, 1), low = () => cut(i, j + 1, 0), left = () => cut(i, j, 1);
        const go = (from, to) => next.set(from(), to());     // the inside is always on the same hand
        if (a && c && !b && !d) { go(left, low); go(right, top); }
        else if (b && d && !a && !c) { go(top, left); go(low, right); }
        else {
          const sides = [[a, b, top], [b, c, right], [c, d, low], [d, a, left]];
          go(sides.find(([p, q]) => !p && q)[2], sides.find(([p, q]) => p && !q)[2]);
        }
      }
    }
    let out = "";
    while (next.size) {
      const loop = [], first = next.keys().next().value;
      for (let at = first; next.has(at);) { const to = next.get(at); loop.push(points.get(at)); next.delete(at); at = to; }
      if (loop.length < 5) continue;
      const mid = (p, q) => `${((p[0] + q[0]) / 2).toFixed(1)} ${((p[1] + q[1]) / 2).toFixed(1)}`;
      out += `M${mid(loop.at(-1), loop[0])}${loop.map((p, i) => `Q${p[0].toFixed(1)} ${p[1].toFixed(1)} ${mid(p, loop[(i + 1) % loop.length])}`).join("")}Z`;
    }
    return out;
  }

  // --- one picture

  function paint() {
    const { join, neck, back, press, dark, wide } = now, out = clamp(1 - back.x, 0, 1.1), lit = now.back.x > 0.001 ? { x: mix(bulb.x, asking.x, clamp(now.back.x, 0, 1)), y: mix(bulb.y, asking.y, clamp(now.back.x, 0, 1)) } : along(now.s);
    const cells = field(), you = field(), goal = field();
    for (const n of nodes) body(n.green ? you : cells, n, n.middle ? 5 : 14, 3.2 * bump(n.s) + (n.middle ? 0 : 0.6 * bump(n.s)));
    branches.forEach((list, i) => {
      const end = i === branches.length - 1;
      if (!end) limb(nodes[i].green ? you : cells, list, nodes[i].middle ? 5 : 15, () => THIN);
      else if (out > 0.04) limb(cells, list, 17, (t) => THIN + 1.2 * t + neck.x * 8, Math.min(1, out));
    });
    const tipAt = { x: mix(asking.x, bulb.x, out) + press.x + join.x * 5, y: mix(asking.y, bulb.y, out) }, full = smooth((out - 0.1) / 0.6);
    const held = bump(stop) * 1.6, ta = (bulb.a + held) * full, tb = (bulb.b + held + neck.x * 5) * full;
    const face = (x, y) => oval(x - tipAt.x, y - tipAt.y, Math.max(1, ta), Math.max(1, tb));
    if (full > 0.02) into(cells, tipAt.x - 60, tipAt.y - 60, tipAt.x + 60, tipAt.y + 60, 10, face);
    body(goal, wanted, 0, wide.x * 3.5);
    const open = CLEFT * (1 - clamp(join.x, 0, 1.4));
    if (full > 0.02) for (let j = 0; j < rows; j++) for (let i = 0; i < cols; i++) {       // dented by the branch that comes to it
      const o = j * cols + i;
      if (goal[o] < 6) goal[o] = -near(-goal[o], face((i - 1) * G, (j - 1) * G) - open, 5 * (1 - clamp(join.x, 0, 1)));
    }
    const all = cells.map((d, o) => (dark.x > 0.98 ? d : near(d, goal[o], 1 + 22 * clamp(join.x, 0, 1.3))));
    shapes.you.setAttribute("d", skin(you));
    shapes.cells.setAttribute("d", skin(all));
    shapes.wanted.setAttribute("d", dark.x > 0.02 ? skin(goal) : "");
    shapes.wanted.style.opacity = clamp(dark.x, 0, 1).toFixed(2);
    const inner = field();
    body(inner, { ...wanted, a: wanted.a - (small ? 6 : 8), b: wanted.b - (small ? 6 : 8) }, 0, wide.x * 2);
    for (let o = 0; o < inner.length; o++) inner[o] = Math.max(inner[o], goal[o] + (small ? 4.5 : 6));
    shapes.page.setAttribute("d", skin(inner));
    if (asking.foreign) {
      const room = field();
      body(room, asking, 0);
      shapes.hollow.setAttribute("d", skin(room, -5));
    }
    const spread = clamp(wide.x, 0, 1) * Number(now.s > stop + 4), R = 18 * now.strength + spread * (wanted.a + (now.ended === "always" ? arm + 2 * tip : 0));
    if (R > 1) {
      const bright = field();
      for (let j = 0; j < rows; j++) for (let i = 0; i < cols; i++) {
        const o = j * cols + i, d = Math.min(all[o], you[o]);
        if (d >= 3) continue;
        const x = (i - 1) * G, y = (j - 1) * G;
        bright[o] = -near(-(d + 2.6), R - Math.hypot(x - lit.x, y - lit.y), 5);
        if (spread) bright[o] = -near(-bright[o], oval(x - asking.x, y - asking.y, asking.a, asking.b) - 5, 5);      // it has left it
      }
      shapes.lit.setAttribute("d", skin(bright));
    } else shapes.lit.setAttribute("d", "");
    for (const n of nodes) {
      if (n.words) put(n.words, n.x, n.y, n.words.size * (1 + 0.05 * bump(n.s)));
      if (n.dot) { n.dot.setAttribute("cx", n.x.toFixed(1)); n.dot.setAttribute("cy", n.y.toFixed(1)); }
    }
    put(title, wanted.x + (small ? 1 : 2), wanted.y, title.size);
    for (const { tag, x, y, a, b, one } of beads) {
      if (!tag) continue;
      const s = Math.max(0, tag.grown.x), seen = smooth((s - 0.4) / 0.4), c = { x: mix(x, tag.x, s), y, a: mix(a, tag.a, s), b: mix(b, tag.b, s), one };
      tag.group.style.display = s > 0.02 ? "" : "none";
      tag.skin.setAttribute("d", outline(c, oneOf(c)));
      put(tag.words, c.x, c.y, tag.words.size * Math.max(0.1, s));
      tag.words.text.style.opacity = seen.toFixed(2);
    }
    svg.classList.toggle("dark", dark.x > 0.4);
  }

  function step(dt) {
    now.t += dt;
    const e = now.ended, yes = e === "once" || e === "always", no = e === "no" || e === "never", since = now.t - now.since;
    if (!e) {
      const p = clamp((now.t - 0.12) / RUN, 0, 1), was = now.s;
      now.s = stop * (p < 0.5 ? 2 * p * p : 1 - (1 - p) ** 2 * 2) * 0.6 + stop * p * 0.4;
      if (was < stop && now.s >= stop) now.press.v += 95;    // it runs up against the gap
    } else if (yes) now.s = mix(stop, way.at(-1).s, smooth((since - 0.12) / 0.3));
    else { now.s = stop; now.strength = 1 - smooth((since - 0.2) / 0.22); }
    spring(now.press, 0, 26, 0.42, dt);
    spring(now.join, yes ? 1 : 0, 22, 0.62, dt);
    spring(now.neck, e === "always" && since > 0.18 ? 1 : 0, 17, 0.5, dt);
    spring(now.back, no ? 1 : 0, 17, 0.8, dt);
    spring(now.wide, yes && since > 0.2 ? 1 : 0, 15, 0.55, dt);
    spring(now.dark, e === "never" && since > 0.16 ? 1 : 0, 16, 1, dt);
    for (const n of beads) if (n.tag) spring(n.tag.grown, n === named ? 1 : 0, 21, 0.62, dt);
  }
  const moves = () => (!now.ended ? now.t < RUN + 0.2 : now.t - now.since < 0.6) || ["press", "join", "neck", "back", "wide", "dark"].some((key) => Math.abs(now[key].v) > 0.02)
    || beads.some((n) => n.tag && (Math.abs(n.tag.grown.v) > 0.02 || Math.abs(n.tag.grown.x - Number(n === named)) > 0.01));

  around.setAttribute("d", beside.map((n) => outline(n, oneOf(n))).join(""));

  let picture = 0, last = 0, done = () => {};
  function frame(time) {
    const dt = Math.min(0.034, last ? (time - last) / 1000 : 1 / 60), n = Math.max(1, Math.ceil(dt / STEP));
    last = time;
    for (let i = 0; i < n; i++) step(dt / n);
    paint();
    picture = moves() ? requestAnimationFrame(frame) : 0;
    if (now.ended && now.t - now.since > OVER) done();
    if (!picture) { last = 0; if (now.ended) done(); }
  }
  const settle = () => { for (let i = 0; i < 400; i++) step(0.008); paint(); };
  if (still.matches) settle();
  else { paint(); picture = requestAnimationFrame(frame); }

  return {
    answer(which) {
      name(null);
      Object.assign(now, { s: stop, ended: which, t: RUN + 0.2, since: RUN + 0.2 });      // answered before it arrived: it is there
      if (still.matches) { settle(); return Promise.resolve(); }
      if (!picture) picture = requestAnimationFrame(frame);
      return new Promise((resolve) => { done = resolve; });
    },
    end() { cancelAnimationFrame(picture); },
  };
}
