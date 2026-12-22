// The map on Home: every plugin a cell in one tissue, its walls thick where three meet, as on the poster. It is drawn
// from what is running: a plugin that is off is filled in, one that failed is red. Pressed, a cell is green, the
// plugins it needs and those that need it are tinted, and the line under the map says which. Only a picture beside
// the list under Plugins, which has all of this in words: the keyboard and a screen reader are sent there.
//
// The cells are a power diagram: each plugin has a point and a size (what its name needs), and the points settle
// until every cell has about its size. A name always starts from the same place, so the map keeps its shape.

import { html, useState, useEffect, useMemo, useRef } from "/kit/v1/ui.js";

const WALL = 5;                        // half a wall's thickness, px
const CHAR = 6.65;                     // a letter's width in the labels, px (shell.css: .cell text)
const LINE = 13;                       // a label's line height, px
const ROUNDS = 150;                    // how long the points settle (some 15 ms)
const NARROW = 480;                    // px: under this, a phone, the names have no room, and the map is a band without them

export function Cells({ plugins }) {
  const box = useRef(null);
  const [width, setWidth] = useState(0);
  const [picked, setPicked] = useState("");
  useEffect(() => {
    const seen = new ResizeObserver(() => box.current && setWidth(box.current.clientWidth));
    seen.observe(box.current);
    return () => seen.disconnect();
  }, []);
  const names = plugins.map((p) => p.name).join(" ");
  const narrow = width < NARROW, height = narrow ? 170 : 320;
  const cells = useMemo(() => (width && names ? tissue(names.split(" "), width, height) : []), [names, width, height]);
  const chosen = plugins.find((p) => p.name === picked);
  const needs = chosen ? neededBy(chosen, plugins) : [];
  const users = chosen ? plugins.filter((p) => p !== chosen && neededBy(p, plugins).includes(chosen.name)).map((p) => p.name) : [];
  const near = new Set([...needs, ...users]);
  const look = (p) => ["cell", p.state === "failed" ? "failed" : p.running ? "" : "off",
    p.name === picked ? "picked" : near.has(p.name) ? "near" : ""].filter(Boolean).join(" ");
  return html`<div class="cells" ref=${box}>
    <svg width=${width} height=${height} aria-hidden="true">
      ${cells.map((c) => {
        const p = plugins.find((x) => x.name === c.name);
        return p && html`<g key=${c.name} class=${look(p)} onClick=${() => setPicked(picked === c.name ? "" : c.name)}>
          <path d=${c.path} />
          ${!narrow && html`<text>${c.lines.map((line, i) => html`<tspan x=${c.x} y=${c.y + 4 + (i - (c.lines.length - 1) / 2) * LINE}>${line}</tspan>`)}</text>`}
        </g>`;
      })}
    </svg>
    <p class="cells-said">${chosen
      ? html`<strong>${chosen.name}</strong> ${chosen.running ? "" : "(not running) "}${needs.length ? `needs ${listed(needs)}` : "needs no other plugin"}, and ${users.length
        ? `${listed(users)} ${users.length === 1 ? "needs" : "need"} it` : "none needs it"}. <a href="#" onClick=${(event) => show(event, chosen.name)}>Show it in the list</a>`
      : narrow ? "Your plugins. Press one to see what it is." : "Press a plugin to see which ones it works with."}</p>
  </div>`;
}

// The plugins that provide what this one requires (it names capabilities: "db" is the database plugin's).
function neededBy(plugin, plugins) {
  return plugins.filter((p) => p !== plugin && (plugin.requires || []).some((need) => need === p.name || (p.provides || []).includes(need)))
    .map((p) => p.name);
}

const listed = (names) => (names.length < 2 ? names.join("") : `${names.slice(0, -1).join(", ")} and ${names[names.length - 1]}`);

function show(event, name) {
  event.preventDefault();
  const row = document.getElementById(`plugin-${name}`);
  if (row) row.scrollIntoView({ block: "center" });
}

// --- the geometry --------------------------------------------------------------------------------------------------

// [{name, path, x, y, lines}]: each plugin's outline, and its label with where it goes ([] when it does not fit).
function tissue(names, w, h) {
  const edge = [[-WALL, -WALL], [w + WALL, -WALL], [w + WALL, h + WALL], [-WALL, h + WALL]].map(([x, y]) => ({ x, y }));
  const sizes = names.map((name) => 5 + Math.max(...split(name).map((line) => line.length)));
  const unit = Math.abs(area(edge)) / sizes.reduce((sum, size) => sum + size, 0);
  let points = names.map((name) => ({ x: chance(name) * w, y: chance(`${name}.`) * h, weight: 0 }));
  let shapes = [];
  for (let round = 0; ; round++) {
    shapes = points.map((a) => points.reduce((shape, b) => (a === b || !shape.length ? shape : cut(shape, a, b)), edge));
    if (round === ROUNDS) break;
    points = points.map((p, i) => {
      if (shapes[i].length < 3) return { ...p, weight: p.weight + unit };       // squeezed out: let it back in
      return { ...middle(shapes[i]), weight: p.weight + (unit * sizes[i] - Math.abs(area(shapes[i]))) * 0.12 };
    });
  }
  return names.map((name, i) => ({ name, i })).filter(({ i }) => shapes[i].length > 2).map(({ name, i }) => {
    const { y } = middle(shapes[i]);
    const [left, right] = across(shapes[i], y), x = (Math.max(left, 0) + Math.min(right, w)) / 2;       // of what is in view
    const fits = (lines) => lines.every((line, n) => {
      const at = y + (n - (lines.length - 1) / 2) * LINE, half = (line.length * CHAR) / 2 + WALL + 5;
      return [at - 5, at + 5].every((level) => { const [from, to] = across(shapes[i], level); return x - half > Math.max(from, 0) && x + half < Math.min(to, w); });
    });
    return { name, x, y, path: outline(shapes[i]), lines: [[name], split(name)].find(fits) || [] };
  });
}

// "auto_approve" on two lines, broken after the underscore.
const split = (name) => (name.includes("_") ? name.split(/(?<=_)/) : [name]);

// A number from 0 to 1 that is always the same for the same words.
function chance(words) {
  let hash = 2166136261;
  for (const c of words) hash = Math.imul(hash ^ c.charCodeAt(0), 16777619);
  return ((hash >>> 0) % 9973) / 9973;
}

// The part of a shape on a's side of the wall between a and b.
function cut(shape, a, b) {
  const nx = b.x - a.x, ny = b.y - a.y;
  const wall = (b.x ** 2 + b.y ** 2 - a.x ** 2 - a.y ** 2 + a.weight - b.weight) / 2;
  const kept = [];
  shape.forEach((p, i) => {
    const q = shape[(i + 1) % shape.length];
    const from = p.x * nx + p.y * ny - wall, to = q.x * nx + q.y * ny - wall;
    if (from <= 0) kept.push(p);
    if (from * to < 0) kept.push(between(p, q, from / (from - to)));
  });
  return kept;
}

const between = (p, q, t) => ({ x: p.x + (q.x - p.x) * t, y: p.y + (q.y - p.y) * t });
const pairs = (shape) => shape.map((p, i) => [p, shape[(i + 1) % shape.length]]);
const area = (shape) => pairs(shape).reduce((sum, [p, q]) => sum + p.x * q.y - q.x * p.y, 0) / 2;

function middle(shape) {
  let x = 0, y = 0;
  for (const [p, q] of pairs(shape)) {
    const cross = p.x * q.y - q.x * p.y;
    x += (p.x + q.x) * cross;
    y += (p.y + q.y) * cross;
  }
  const all = 6 * area(shape);
  return { x: x / all, y: y / all };
}

// Where a level line enters and leaves a shape.
function across(shape, y) {
  const xs = pairs(shape).filter(([p, q]) => (p.y > y) !== (q.y > y)).map(([p, q]) => between(p, q, (y - p.y) / (q.y - p.y)).x);
  return xs.length ? [Math.min(...xs), Math.max(...xs)] : [0, 0];
}

// The shape as a soft closed curve inside its walls: through the middle of each side, bending near each corner, so
// what is left between three cells is the thick joint.
function outline(shape) {
  const centre = middle(shape);
  const corners = pairs(shape).filter(([p, q]) => Math.hypot(p.x - q.x, p.y - q.y) > 7)
    .map(([p]) => between(p, centre, WALL / Math.max(WALL, Math.hypot(p.x - centre.x, p.y - centre.y))));
  const sides = pairs(corners).map(([p, q]) => between(p, q, 0.5));
  const at = (p) => `${p.x.toFixed(1)} ${p.y.toFixed(1)}`;
  return `M${at(sides[sides.length - 1])}${corners.map((corner, i) => {
    const from = sides[(i + sides.length - 1) % sides.length];
    return `C${at(between(from, corner, 0.65))} ${at(between(sides[i], corner, 0.65))} ${at(sides[i])}`;
  }).join("")}Z`;
}
