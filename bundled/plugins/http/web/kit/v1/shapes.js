// Organic shapes that touch, swell, fuse and come apart, in Second Brain's own look: what the drawings over an approval,
// a page that stopped, the sign-in and a summarized chat are made of. The skill draw-with-cells says when to draw.
//
//     import { drawing, clamp, smooth } from "/kit/v1/shapes.js";
//     drawing(box, ({ W, H, path, field, cell, limb, skin }) => {
//       const body = path("my-cell"), f = field();                     // a class of your own, for its colour
//       cell(f, { id: "a", x: 60, y: H / 2, a: 40, b: 34 });
//       limb(f, walk([[60, H / 2], [W, H / 3]]).map((p) => ({ ...p, r: 5 })), 12);
//       return { paint() { body.setAttribute("d", skin(f)); } };
//     });
//
// A shape is a distance: a field holds how far each point of the picture is from its edge, less than 0 inside. What is
// drawn is the line where that is 0 (skin), so shapes put into one field are one where they touch.

export const clamp = (v, least, most) => Math.max(least, Math.min(most, v));
export const smooth = (t) => { t = clamp(t, 0, 1); return t * t * (3 - 2 * t); };
export const mix = (a, b, t) => a + (b - a) * t;
export const bell = (x, wide) => Math.exp(-((x / wide) ** 2));
// A number from 0 to 1 that is always the same for the same words: a drawing looks thrown together, but never changes.
export function chance(words) {
  let h = 2166136261;
  for (const c of words) h = Math.imul(h ^ c.charCodeAt(0), 16777619);
  return ((h >>> 0) % 9973) / 9973;
}

// A number on a spring: pull is how hard it goes to its place, damp how soon it stops swinging (1: at once).
export const STEP = 0.0084;            // the longest step of a spring, seconds
export const at = (x = 0) => ({ x, v: 0 });
export function spring(s, to, pull, damp, dt) {
  s.v += ((to - s.x) * pull * pull - 2 * damp * pull * s.v) * dt;
  s.x += s.v * dt;
}
export const calm = (s, to) => Math.abs(s.v) < 0.02 && Math.abs(s.x - to) < 0.004;
export const still = matchMedia("(prefers-reduced-motion: reduce)");

export function el(tag, attrs, parent) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  if (parent) parent.append(node);
  return node;
}

// The smaller of two distances, the corner between them filled to about k. The larger, the same way: -near(-a, -b, k).
export const near = (a, b, k) => {
  if (k < 0.01) return Math.min(a, b);
  const h = Math.max(k - Math.abs(a - b), 0) / k;
  return Math.min(a, b) - (h * h * k) / 4;
};
// How far (dx, dy) is from the edge of an oval around 0. p: 2 is an ellipse, more is boxier.
export const oval = (dx, dy, a, b, p = 2.2) => {
  const u = Math.abs(dx) / a, v = Math.abs(dy) / b, f = (u ** p + v ** p) ** (1 / p);
  if (f < 0.05) return -Math.min(a, b);
  return ((f - 1) * f ** (p - 1)) / Math.hypot(u ** (p - 1) / a, v ** (p - 1) / b);
};

// The points of a smooth line through [x, y]s, one every so many px: [{x, y, s: how far along}].
export function walk(points, every = 5) {
  const raw = [], P = [points[0], ...points, points.at(-1)];
  for (let i = 1; i < P.length - 2; i++) {
    const [a, b, c, d] = [P[i - 1], P[i], P[i + 1], P[i + 2]];
    for (let t = 0; t < 1; t += 0.05) {
      const on = (k) => 0.5 * (2 * b[k] + (c[k] - a[k]) * t + (2 * a[k] - 5 * b[k] + 4 * c[k] - d[k]) * t * t + (3 * b[k] - a[k] - 3 * c[k] + d[k]) * t ** 3);
      raw.push({ x: on(0), y: on(1) });
    }
  }
  raw.push({ x: points.at(-1)[0], y: points.at(-1)[1] });
  const out = [{ ...raw[0], s: 0 }];
  let s = 0, next = every;
  for (let i = 1; i < raw.length; i++) {
    const a = raw[i - 1], b = raw[i], d = Math.hypot(b.x - a.x, b.y - a.y);
    for (; next <= s + d; next += every) out.push({ x: mix(a.x, b.x, (next - s) / d), y: mix(a.y, b.y, (next - s) / d), s: next });
    s += d;
  }
  out.push({ ...raw.at(-1), s });
  return out;
}

// What fields of a W x H picture are made and drawn with. G: px between the points a distance is worked out at.
export function shapes(W, H, G = 2) {
  const cols = Math.ceil(W / G) + 3, rows = Math.ceil(H / G) + 3;
  const field = () => new Float32Array(cols * rows).fill(99);
  // The distance d(x, y) taken into a field, only where it can matter.
  function into(f, x0, y0, x1, y1, k, d) {
    for (let j = clamp(Math.floor(y0 / G), 0, rows - 1); j <= clamp(Math.ceil(y1 / G) + 1, 0, rows - 1); j++) {
      for (let i = clamp(Math.floor(x0 / G), 0, cols - 1); i <= clamp(Math.ceil(x1 / G) + 1, 0, cols - 1); i++) {
        const o = j * cols + i;
        f[o] = near(f[o], d((i - 1) * G, (j - 1) * G), k);
      }
    }
  }
  // A cell around (x, y), a and b half its width and height: an oval, a little uneven, each id in its own way.
  function cell(f, { id = "", x, y, a, b }, k = 0) {
    const one = chance(id) * 6.3, two = chance(`${id}.`) * 6.3;
    into(f, x - a - 24, y - b - 24, x + a + 24, y + b + 24, k, (px, py) => {
      const dx = px - x, dy = py - y, turn = Math.atan2(dy, dx);
      return oval(dx, dy, a, b) - Math.min(a, b) * (0.035 * Math.sin(2 * turn + one) + 0.03 * Math.sin(3 * turn + two));
    });
  }
  // A branch through points {x, y, r}: r is half its thickness there, and where it is less than -2 there is none.
  function limb(f, list, k = 4) {
    for (let i = 0; i < list.length - 1; i++) {
      const p = list[i], q = list[i + 1], m = 10 + Math.max(p.r, q.r, 0) + k;
      if (p.r < -2 && q.r < -2) continue;
      const vx = q.x - p.x, vy = q.y - p.y, long = vx * vx + vy * vy || 1;
      into(f, Math.min(p.x, q.x) - m, Math.min(p.y, q.y) - m, Math.max(p.x, q.x) + m, Math.max(p.y, q.y) + m, i ? 0.6 : k, (x, y) => {
        const t = clamp(((x - p.x) * vx + (y - p.y) * vy) / long, 0, 1);
        return Math.hypot(x - p.x - vx * t, y - p.y - vy * t) - mix(p.r, q.r, t);
      });
    }
  }
  // A new field from another: fn(distance, x, y).
  function map(f, fn) {
    const out = new Float32Array(f.length);
    for (let j = 0, o = 0; j < rows; j++) for (let i = 0; i < cols; i++, o++) out[o] = fn(f[o], (i - 1) * G, (j - 1) * G);
    return out;
  }

  // The line where a field is `level` (marching squares), as one smooth path. A shape that runs off the picture is
  // closed just outside it.
  function skin(from, level = 0) {
    const f = new Float32Array(from.length), next = new Map(), points = new Map();
    for (let o = 0; o < f.length; o++) f[o] = from[o] - level;
    for (let i = 0; i < cols; i++) for (const o of [i, (rows - 1) * cols + i]) f[o] = Math.max(f[o], 1);
    for (let j = 0; j < rows; j++) for (const o of [j * cols, j * cols + cols - 1]) f[o] = Math.max(f[o], 1);
    const cut = (i, j, down) => {                            // where it crosses the side from (i, j) to the right, or down
      const key = (j * cols + i) * 2 + down;
      if (!points.has(key)) {
        const a = f[j * cols + i], b = f[(j + down) * cols + i + 1 - down], t = clamp(a / (a - b), 0.02, 0.98);
        points.set(key, [(i - 1 + (down ? 0 : t)) * G, (j - 1 + (down ? t : 0)) * G]);
      }
      return key;
    };
    for (let j = 0; j < rows - 1; j++) {
      for (let i = 0; i < cols - 1; i++) {
        const o = j * cols + i, a = f[o] < 0, b = f[o + 1] < 0, c = f[o + cols + 1] < 0, d = f[o + cols] < 0;
        if (a === b && b === c && c === d) continue;
        const top = () => cut(i, j, 0), right = () => cut(i + 1, j, 1), low = () => cut(i, j + 1, 0), left = () => cut(i, j, 1);
        const go = (start, end) => next.set(start(), end());     // the inside is always on the same hand
        if (a && c && !b && !d) { go(left, low); go(right, top); }
        else if (b && d && !a && !c) { go(top, left); go(low, right); }
        else {
          const sides = [[a, b, top], [b, c, right], [c, d, low], [d, a, left]];
          go(sides.find(([p, q]) => !p && q)[2], sides.find(([p, q]) => p && !q)[2]);
        }
      }
    }
    let out = "";
    const mid = (p, q) => `${((p[0] + q[0]) / 2).toFixed(1)} ${((p[1] + q[1]) / 2).toFixed(1)}`;
    while (next.size) {
      const loop = [], first = next.keys().next().value;
      for (let key = first; next.has(key);) { const to = next.get(key); loop.push(points.get(key)); next.delete(key); key = to; }
      const area = Math.abs(loop.reduce((sum, p, i) => { const q = loop[(i + 1) % loop.length]; return sum + p[0] * q[1] - q[0] * p[1]; }, 0)) / 2;
      if (area < 26) continue;                               // a speck, or a pinhole where two branches meet
      out += `M${mid(loop.at(-1), loop[0])}${loop.map((p, i) => `Q${p[0].toFixed(1)} ${p[1].toFixed(1)} ${mid(p, loop[(i + 1) % loop.length])}`).join("")}Z`;
    }
    return out;
  }
  return { cols, rows, field, into, cell, limb, map, skin };
}

// A drawing that fills a box. make is given {W, H, svg, path(class): a new <path>, over the ones before it, and shapes()'s}
// and returns {paint(): draws it as it is now, step(dt): moves it on by dt seconds, busy(): is anything still moving},
// the last two only if it moves. Returns what make did, with wake() (something was set in motion) and end(). Nothing is
// drawn at rest, and a person who asked for less motion is shown only how it ends.
export function drawing(box, make) {
  const W = box.clientWidth, H = box.clientHeight, svg = el("svg", { viewBox: `0 0 ${W} ${H}`, preserveAspectRatio: "xMidYMid slice", "aria-hidden": "true" });
  svg.style.cssText = "display: block; width: 100%; height: 100%";
  box.replaceChildren(svg);
  const made = make({ W, H, svg, path: (look) => el("path", { class: look }, svg), ...shapes(W, H) });
  let picture = 0, last = 0;
  function frame(now) {
    const dt = Math.min(0.034, last ? (now - last) / 1000 : 1 / 60), n = Math.max(1, Math.ceil(dt / STEP));
    last = now;
    for (let i = 0; i < n; i++) made.step(dt / n);
    made.paint();
    picture = made.busy() ? requestAnimationFrame(frame) : 0;
    if (!picture) last = 0;
  }
  made.paint();
  return {
    ...made,
    wake() {
      if (still.matches) {
        for (let i = 0; i < 600; i++) made.step(STEP);
        made.paint();
      } else if (!picture) picture = requestAnimationFrame(frame);
    },
    end() { cancelAnimationFrame(picture); },
  };
}
