// What the cells are drawn and moved with: the map on Home (cells.js) and the small scenes in the shell's cards
// (scenes.js) are made of the same thing. foam.js says where cells are; this is their skin, their words and their springs.

import { N, DIR, clamp, smooth, chance, reach, roomFor } from "./foam.js";

export const TITLE = '"Second Brain Display"', NAME = '"JetBrains Mono"';      // the pages' and the plugins' (shell.css: .cell text)
// How hard a cell is pulled to its place, how soon it stops swinging (1: at once), and the same of its edge.
export const PULL = 12.5, DAMP = 0.64;
const SKIN = 27, LOOSE = 0.3;
export const STEP = 0.0084;            // the longest step of a spring, seconds

export const still = matchMedia("(prefers-reduced-motion: reduce)");
export const pen = document.createElement("canvas").getContext("2d");      // measures the words
export const fonts = () => Promise.all([document.fonts.load(`20px ${TITLE}`), document.fonts.load(`20px ${NAME}`)]);   // measured only once they are there

// --- drawing -------------------------------------------------------------------------------------------------------

export function el(tag, attrs, parent) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  if (parent) parent.append(node);
  return node;
}

// Lines of text, drawn at 20 px around their middle, then placed and scaled (put): {text, points: what must fit}.
export function writing(lines, face, look) {
  const text = el("text", { class: look }), lead = face === NAME ? 23 : 20, drop = face === NAME ? 6.6 : 5.4;
  pen.font = `20px ${face}`;
  const points = lines.flatMap((line, i) => {
    const y = (i - (lines.length - 1) / 2) * lead, x = pen.measureText(line).width / 2;
    el("tspan", { x: 0, y: y + drop }, text).textContent = line;
    return [[-x, y - 8], [x, y - 8], [x, y + 8], [-x, y + 8]];
  });
  return { text, points };
}
export function put({ text }, x, y, size) {
  text.setAttribute("transform", `translate(${x.toFixed(1)} ${y.toFixed(1)}) scale(${(size / 20).toFixed(3)})`);
}

// Every way to break words into n lines.
function broken(words, n) {
  if (n === 1) return [[words.join(" ")]];
  return words.slice(1).flatMap((_, i) => broken(words.slice(i + 1), n - 1).map((rest) => [words.slice(0, i + 1).join(" "), ...rest]));
}

// The outline of a round shape around c.
export function outline(c, r) {
  const at = (i) => [c.x + DIR[i % N][0] * r[i % N], c.y + DIR[i % N][1] * r[i % N]];
  const middle = (i) => { const [a, b] = at(i), [e, f] = at(i + 1); return `${((a + e) / 2).toFixed(1)} ${((b + f) / 2).toFixed(1)}`; };
  let d = `M${middle(0)}`;
  for (let i = 1; i <= N; i++) { const [x, y] = at(i); d += `Q${x.toFixed(1)} ${y.toFixed(1)} ${middle(i)}`; }
  return `${d}Z`;
}

// A page's title, broken into lines the way that lets it be largest in a round shape.
export function fitted(title, r) {
  const words = title.split(/\s+/);
  const ways = [1, 2, 3].filter((n) => n <= words.length).flatMap((n) => broken(words, n)).map((lines) => {
    const made = writing(lines, TITLE, "");
    return { made, room: roomFor(r, made.points) - lines.length * 0.02 };
  });
  return ways.reduce((a, b) => (b.room > a.room ? b : a)).made;
}

// --- moving --------------------------------------------------------------------------------------------------------

export const at = (x = 0) => ({ x, v: 0 });                         // a number on a spring
export function spring(s, to, pull, damp, dt) {
  s.v += ((to - s.x) * pull * pull - 2 * damp * pull * s.v) * dt;
  s.x += s.v * dt;
}

// The edge of a cell or a page, {R: its true shape, r: as drawn, e: the difference, v}: a wobble on top of the true
// shape, every point on a spring and tied to the two beside it, as a skin is. A new kind of shape (a page becoming
// a button) starts from the old one.
export const edge = () => ({ R: new Float64Array(N), r: null, e: new Float64Array(N), v: new Float64Array(N), kind: "" });
export function wobble(o, dt, steps, most, kind) {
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
export function stretch(R, vx, vy) {
  const speed = Math.hypot(vx, vy), by = Math.min(0.16, speed / 5200) * 1.2;
  if (by < 0.005) return;
  for (let i = 0; i < N; i++) R[i] *= 1 - by * (1 - ((DIR[i][0] * vx + DIR[i][1] * vy) / speed) ** 2);
}

// --- a cell renewed, and one that goes -------------------------------------------------------------------------------

// A cell renewed: a new body grows from its nucleus until it fills the old one, then takes on its color. draw(t, from:
// the nucleus, c and r: the cell as it is now) is false once it is over; `filled` says when it reaches the edge.
export const FILLS = 0.95;             // seconds until it does
export function filling(t) {           // how far it has grown, 0 to 1: quick, a little too far and back
  const part = clamp(t / FILLS, 0, 1);
  return 1 - (1 - part) ** 3 * Math.cos(part * 1.9);
}
export function renewal(parent, before) {
  const path = el("path", { class: "cell-renew" });
  parent.insertBefore(path, before);
  return {
    draw(t, from, c, r) {
      const s = Math.max(0.02, filling(t));
      path.setAttribute("d", outline({ x: from.x + (c.x - from.x) * s, y: from.y + (c.y - from.y) * s }, r.map((v) => v * s)));
      path.style.opacity = (1 - smooth((t - FILLS - 0.35) / 1.1)).toFixed(2);
      return t < FILLS + 1.45;
    },
    end() { path.remove(); },
  };
}

// What is left of a cell: it draws in, its skin blisters, and it comes apart into drops that are gone before they reach
// the others. draw(t) is false once nothing is left.
export function remains(parent, name, c, r, look = "") {
  const group = el("g", { class: `cell-gone ${look}` }, parent), body = el("path", {}, group);
  const size = Math.min(...r) * 0.5 + Math.max(...r) * 0.3, any = (i) => chance(`${name}${i}`);
  const drops = [...Array(8)].map((_, i) => ({ node: el("circle", { r: 0 }, group), a: ((i + any(i) * 0.7) / 8) * 2 * Math.PI, far: 0.55 + 0.5 * any(i + 20),
    r: size * (0.1 + 0.13 * any(i + 40)), late: 0.16 * any(i + 60) }));
  return {
    draw(t) {
      const s = 1 - smooth((t - 0.1) / 0.6), rough = 0.1 * smooth(t / 0.45);
      const blister = (k) => { const a = (k / N) * 2 * Math.PI; return Math.sin(3 * a + any(1) * 6 + t * 2) + 0.7 * Math.sin(5 * a + any(2) * 6 - t * 3) + 0.4 * Math.sin(8 * a + any(3) * 6); };
      body.setAttribute("d", s > 0.02 ? outline(c, r.map((v, k) => v * s * (1 + rough * blister(k)))) : "");
      for (const drop of drops) {
        const go = clamp((t - 0.22 - drop.late) / 0.95, 0, 1), d = size * (0.3 + (drop.far - 0.3) * (1 - (1 - go) ** 2));
        drop.node.setAttribute("cx", (c.x + Math.cos(drop.a) * d).toFixed(1));
        drop.node.setAttribute("cy", (c.y + Math.sin(drop.a) * d).toFixed(1));
        drop.node.setAttribute("r", (drop.r * smooth(go / 0.25) * (1 - smooth((go - 0.35) / 0.65))).toFixed(2));
      }
      return t < 1.4;
    },
    end() { group.remove(); },
  };
}
