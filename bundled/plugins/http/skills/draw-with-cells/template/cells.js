// Cells on teal ground, as on Second Brain's Home: a drawing of a few things, each a cell whose size, look or place says
// something. Copy this file and cells.css beside your page's app.js.
//
//   const drawing = cells(box, { says: "Five plants. The fern is the driest." });
//   drawing.show([{ id: "fern", label: "Fern", size: 4, look: "mine" }, ...]);      // again whenever the data changes
//
// id: its name to the drawing, the same from one show() to the next. size: its share of the room, about 0.6 to 6.
// label: the words in it, if any (a cell without them has only its nucleus). look: "" (a plain cell), "mine" (the
// person's: green), "page" (white: the one the drawing is about), "off", "failed", or "empty" (a place with nothing in
// it). Faint cells with no meaning are added until there are enough for two rows or so: a few alone in a wide strip line
// up like buttons. They have no nucleus: what looks like the data must be the data. `around` sets how many.
//
// The cells are a power diagram: each has a point and a weight, and the wall between two is where their claims are
// equal. So they never overlap, they leave no gaps, and one that grows pushes the others. Points move on springs and
// the walls are worked out again for each picture. Once nothing moves, nothing is drawn.

const N = 48, WALL = 5;                // the directions a shape is measured in, and half a wall's thickness, px
const PULL = 12.5, DAMP = 0.64;        // how hard a cell is pulled to its place, and how soon it stops swinging (1: at once)
const LEAST = 11;                      // px: a label that would be smaller is left out, and the nucleus shown
const DIR = [...Array(N)].map((_, k) => [Math.cos((k / N) * 2 * Math.PI), Math.sin((k / N) * 2 * Math.PI)]);
const still = matchMedia("(prefers-reduced-motion: reduce)");
const pen = document.createElement("canvas").getContext("2d");

// 0 to 1, always the same for the same words: it looks thrown together, and is the same at every visit.
export function chance(words) {
  let h = 2166136261;
  for (const c of words) h = Math.imul(h ^ c.charCodeAt(0), 16777619);
  return ((h >>> 0) % 9973) / 9973;
}

// --- the geometry ----------------------------------------------------------------------------------------------------

function wallOf(a, b) {                // {nx, ny, w}: the points p with nx * p.x + ny * p.y < w are a's
  const dx = b.x - a.x, dy = b.y - a.y, d = Math.hypot(dx, dy) || 0.01;
  return { nx: dx / d, ny: dy / d, w: (b.x ** 2 + b.y ** 2 - a.x ** 2 - a.y ** 2 + a.weight - b.weight) / (2 * d) };
}
function cut(shape, { nx, ny, w }) {
  const kept = [];
  shape.forEach((p, i) => {
    const q = shape[(i + 1) % shape.length], a = p.x * nx + p.y * ny - w, b = q.x * nx + q.y * ny - w;
    if (a <= 0) kept.push(p);
    if (a * b < 0) kept.push({ x: p.x + ((q.x - p.x) * a) / (a - b), y: p.y + ((q.y - p.y) * a) / (a - b) });
  });
  return kept;
}
function middle(shape) {               // {x, y, area}, or null if nothing is left of it
  let x = 0, y = 0, a = 0;
  shape.forEach((p, i) => {
    const q = shape[(i + 1) % shape.length], c = p.x * q.y - q.x * p.y;
    a += c; x += (p.x + q.x) * c; y += (p.y + q.y) * c;
  });
  return shape.length < 3 || Math.abs(a) < 1 ? null : { x: x / (3 * a), y: y / (3 * a), area: Math.abs(a) / 2 };
}
function foam(points, w, h) {          // every point's cell: {m: its middle, walls}
  const all = [{ x: -WALL, y: -WALL }, { x: w + WALL, y: -WALL }, { x: w + WALL, y: h + WALL }, { x: -WALL, y: h + WALL }];
  const sides = [{ nx: 1, ny: 0, w: w + WALL }, { nx: -1, ny: 0, w: WALL }, { nx: 0, ny: 1, w: h + WALL }, { nx: 0, ny: -1, w: WALL }];
  return points.map((a) => {
    const walls = points.filter((b) => b !== a).map((b) => wallOf(a, b));
    return { m: middle(walls.reduce((s, wall) => (s.length ? cut(s, wall) : s), all)), walls: [...walls, ...sides] };
  });
}
// Each point goes to its cell's middle, and gains or loses weight, until every cell has about its size.
function settle(points, sizes, w, h, rounds) {
  const unit = ((w + 2 * WALL) * (h + 2 * WALL)) / sizes.reduce((a, b) => a + b, 0);
  for (let r = 0; r < rounds; r++) {
    const made = foam(points, w, h);
    points = points.map((p, i) => {
      const want = unit * sizes[i], { m } = made[i];
      if (!m) return { ...p, weight: p.weight + want * 0.5 };
      return { x: p.x + (m.x - p.x) * 0.7, y: p.y + (m.y - p.y) * 0.7, weight: p.weight + (want - m.area) * (m.area < want * 0.5 ? 0.3 : 0.12) };
    });
  }
  return points;
}
// The round shape inside walls, seen from c: every wall has a say in every direction, less the further it is.
function round(c, walls, inset) {
  const near = walls.map((l) => { const d = Math.max(2, l.w - l.nx * c.x - l.ny * c.y - inset); return [l.nx / d, l.ny / d]; });
  return DIR.map(([x, y]) => {
    let top = 1e-6, all = 0;
    for (const l of near) top = Math.max(top, l[0] * x + l[1] * y);
    for (const l of near) { const u = (l[0] * x + l[1] * y) / top; if (u > 0.2) all += u ** 5; }
    return 1 / (top * (all || 1) ** 0.2);
  });
}
function outline(c, r) {
  const at = (i) => [c.x + DIR[i % N][0] * r[i % N], c.y + DIR[i % N][1] * r[i % N]];
  const mid = (i) => { const [a, b] = at(i), [e, f] = at(i + 1); return `${((a + e) / 2).toFixed(1)} ${((b + f) / 2).toFixed(1)}`; };
  return `M${mid(0)}${DIR.map((_, i) => `Q${at(i + 1).map((v) => v.toFixed(1)).join(" ")} ${mid(i + 1)}`).join("")}Z`;
}
function reach(r, x, y) {              // how far the shape goes toward (x, y)
  const a = ((Math.atan2(y, x) / (2 * Math.PI) + 1) % 1) * N, i = Math.floor(a);
  return r[i % N] * (1 - a + i) + r[(i + 1) % N] * (a - i);
}

// --- the drawing -----------------------------------------------------------------------------------------------------

function el(tag, attrs, parent) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  if (parent) parent.append(node);
  return node;
}
const spring = (s, to, dt) => { s.v += ((to - s.x) * PULL * PULL - 2 * DAMP * PULL * s.v) * dt; s.x += s.v * dt; };
const lines = (label) => {             // two lines where that is squarer
  const words = label.split(" ");
  if (words.length < 2 || label.length < 9) return [label];
  const ways = words.slice(1).map((_, i) => [words.slice(0, i + 1).join(" "), words.slice(i + 1).join(" ")]);
  return ways.reduce((a, b) => (Math.max(...b.map((s) => s.length)) < Math.max(...a.map((s) => s.length)) ? b : a));
};

// box: an element with a width and a height (class "cells", cells.css). says: the drawing in words, for who cannot see it.
export function cells(box, { says = "", around = null, most = 22 } = {}) {
  const svg = el("svg", { role: "img", "aria-label": says });
  box.append(svg);
  const all = new Map();                 // id -> {parts, x, y, weight: springs, to: where it belongs}
  let items = [], w = 0, h = 0, picture = 0, last = 0, ready = false;

  function part(id) {
    const group = el("g", { "data-id": id }, svg);
    return { group, body: el("path", { class: "body" }, group), dot: el("circle", { class: "dot", r: 5 }, group), text: el("text", {}, group), words: null, points: [] };
  }
  function write(cell, label) {          // set at 20 px, scaled when drawn
    if (cell.words === label) return;
    cell.words = label;
    cell.points = [];
    pen.font = '20px "Second Brain Display"';
    cell.text.replaceChildren(...(label ? lines(label) : []).map((line, i, list) => {
      const y = (i - (list.length - 1) / 2) * 21, x = pen.measureText(line).width / 2 + 2, node = el("tspan", { x: 0, y: y + 5.4 });
      cell.points.push([x, y - 9], [x, y + 9]);
      node.textContent = line;
      return node;
    }));
  }

  function layout(rounds) {
    const extra = around ?? Math.max(0, Math.ceil((2.6 * w) / h) - items.length);
    const list = [...items, ...[...Array(extra)].map((_, i) => ({ id: `~${i}`, look: "beside", size: 0.7 + 0.7 * chance(`~${i}s`) }))];
    const across = Math.max(1, Math.round(Math.sqrt((list.length * w) / h))), down = Math.ceil(list.length / across);
    const mixed = [...list].sort((a, b) => chance(a.id) - chance(b.id));     // where each starts is its own, not the list's order
    const start = (item) => {
      const i = mixed.indexOf(item), column = i % across, row = Math.floor(i / across);
      return { x: (w * (column + 0.5 + 0.5 * (chance(`${item.id}x`) - 0.5) + (row % 2 ? 0.2 : -0.2))) / across, y: (h * (row + 0.5 + 0.5 * (chance(`${item.id}y`) - 0.5))) / down, weight: 0 };
    };
    const ends = settle(list.map((item) => (all.has(item.id) && !all.get(item.id).gone ? { ...all.get(item.id).to } : start(item))), list.map((item) => item.size || 1), w, h, rounds);
    const mean = ends.reduce((s, p) => s + p.weight, 0) / (ends.length || 1);
    for (const [id, cell] of all) if (!list.some((item) => item.id === id)) { cell.gone = true; cell.to = { ...cell.to, weight: cell.to.weight - w * h * 0.2 }; }
    list.forEach((item, i) => {
      const to = { ...ends[i], weight: ends[i].weight - mean };
      let cell = all.get(item.id);
      if (!cell) {                         // a new one grows from a dot
        cell = { ...part(item.id), x: { x: to.x, v: 0 }, y: { x: to.y, v: 0 }, weight: { x: ready ? to.weight - w * h * 0.1 : to.weight, v: 0 } };
        all.set(item.id, cell);
      }
      cell.gone = false;
      cell.to = to;
      cell.group.setAttribute("class", `cell ${item.look || ""}`);
      write(cell, item.label || "");
    });
  }

  function step(dt) {
    for (const cell of all.values()) for (const key of ["x", "y", "weight"]) spring(cell[key], cell.to[key], dt);
  }
  function paint() {
    const list = [...all.values()], made = foam(list.map((c) => ({ x: c.x.x, y: c.y.x, weight: c.weight.x })), w, h);
    let moving = false;
    list.forEach((cell, i) => {
      const { m, walls } = made[i], seen = Boolean(m) && m.area > 450;
      cell.group.style.display = seen ? "" : "none";
      if (cell.gone && !seen) { cell.group.remove(); for (const [id, c] of all) if (c === cell) all.delete(id); return; }
      if (Math.abs(cell.x.v) + Math.abs(cell.y.v) + Math.abs(cell.weight.v) / 60 > 0.6 || Math.abs(cell.weight.x - cell.to.weight) > 60) moving = true;
      if (!seen) return;
      const { classList } = cell.group, empty = classList.contains("empty"), r = round(m, walls, empty ? WALL + 2 : WALL);
      const size = cell.points.length ? Math.min(most, 20 * 0.9 * Math.min(...cell.points.flatMap(([x, y]) => [reach(r, x, y), reach(r, -x, y)].map((room) => room / Math.hypot(x, y))))) : 0;
      const named = size >= LEAST;
      cell.body.setAttribute("d", outline(m, r));
      cell.dot.style.display = named || empty || classList.contains("beside") ? "none" : "";
      cell.text.style.display = named ? "" : "none";
      cell.dot.setAttribute("cx", m.x.toFixed(1));
      cell.dot.setAttribute("cy", m.y.toFixed(1));
      cell.text.setAttribute("transform", `translate(${m.x.toFixed(1)} ${m.y.toFixed(1)}) scale(${(size / 20).toFixed(3)})`);
    });
    return moving;
  }
  function frame(time) {
    const dt = last ? Math.min(0.034, (time - last) / 1000) : 1 / 60, n = Math.ceil(dt / 0.0084);
    last = time;
    for (let i = 0; i < n; i++) step(dt / n);
    picture = paint() ? requestAnimationFrame(frame) : 0;
    if (!picture) last = 0;
  }
  function land() {                      // everything where it belongs, at once
    cancelAnimationFrame(picture);
    picture = last = 0;
    for (const cell of all.values()) for (const key of ["x", "y", "weight"]) cell[key] = { x: cell.to[key], v: 0 };
    paint();
  }
  function draw() {
    if (!w || !h) return;
    layout(ready ? 90 : 220);
    if (!ready || still.matches) land();
    else if (!picture) picture = requestAnimationFrame(frame);
    ready = true;
  }

  const fonts = document.fonts.load('20px "Second Brain Display"').catch(() => {});      // measured only once it is there
  const sizes = new ResizeObserver(() => {
    if (box.clientWidth === w && box.clientHeight === h) return;
    w = box.clientWidth;
    h = box.clientHeight;
    svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
    for (const cell of all.values()) cell.group.remove();
    all.clear();
    ready = false;                       // another size is another drawing, not a movement
    fonts.then(draw);
  });
  sizes.observe(box);

  return {
    show(next, words) { items = next; if (words) svg.setAttribute("aria-label", words); if (ready) draw(); },
    end() { cancelAnimationFrame(picture); sizes.disconnect(); svg.remove(); },
  };
}
