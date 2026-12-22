// The map on Home: the pages and the plugins as one tissue, its walls thick where three cells meet, as on the poster.
// A page is a large cell with its title, a link to it; the favorites are the largest, green, along the top. A plugin
// with no page is a small cell among them, without a name. One that is off is filled in, one that failed is red.
// Pointed at (or reached with the keyboard), a cell rings the plugins its own needs and those that need it, and the
// line under the map says it in words; a small cell, or a stopped page, is pressed for that, and stays. While editing
// (star given), a page's cell is a button that makes it a favorite or takes that back. The small cells are only a
// picture of the list under Plugins, which has all of this in words: a screen reader is sent there.
//
// The cells are a power diagram: each has a point and a size, and the points settle until every cell has about its
// size. A page starts from its own place in the list of pages, a favorite or not, so starring one moves the others
// little, and the map is the same at every visit.

import { html, useState, useEffect, useMemo, useRef } from "/kit/v1/ui.js";
import { FAVORITES } from "./pages.js";

const WALL = 5;                        // half a wall's thickness, px
const FACE = '"Second Brain Display", monospace';      // the titles (shell.css: .cell text)
const ROUNDS = 220;                    // how long the points settle
const NARROW = 480;                    // px: under this, a phone: fewer in a row, and smaller
const NAMED = 4;                       // plugins named in the line under the map, before "and 7 more"
const pen = document.createElement("canvas").getContext("2d");      // measures the titles

export function Cells({ plugins, pages, star }) {
  const box = useRef(null);
  const [width, setWidth] = useState(0);
  const [ready, setReady] = useState(false);              // the titles' font has come: they are measured in it
  const [picked, setPicked] = useState("");               // the plugin pressed
  const [pointed, setPointed] = useState("");             // the plugin of the cell under the mouse, or with the focus
  useEffect(() => {
    let live = true;
    const go = () => live && setReady(true);
    document.fonts.load(`20px ${FACE}`).then(go, go);
    const seen = new ResizeObserver(() => box.current && setWidth(box.current.clientWidth));
    seen.observe(box.current);
    return () => { live = false; seen.disconnect(); };
  }, []);
  const items = listed(plugins, pages);
  const shape = JSON.stringify(items.map(({ key, title, favorite }) => [key, title, favorite]));
  const { cells, height } = useMemo(() => (width && ready ? tissue(items, width) : { cells: [], height: 0 }), [shape, width, ready]);
  const full = items.filter((i) => i.favorite).length >= FAVORITES;
  const chosen = !star && plugins.find((p) => p.name === (pointed || picked));
  const needs = chosen ? neededBy(chosen, plugins) : [];
  const users = chosen ? plugins.filter((p) => p !== chosen && neededBy(p, plugins).includes(chosen.name)).map((p) => p.name) : [];
  const near = new Set([...needs, ...users]);

  const cell = ({ key, path, x, y, size, lines }) => {
    const item = items.find((i) => i.key === key);
    if (!item) return null;
    const { page, plugin, favorite, running, failed } = item;
    const look = ["cell", favorite && "favorite", !page && "small", failed ? "failed" : !running && "off",
      near.has(plugin) && "near", !star && !page && picked === plugin && "picked"].filter(Boolean).join(" ");
    const inside = html`<path d=${path} />
      ${page && html`<text style=${`font-size: ${size}px`}>${lines.map((line, i) => html`<tspan x=${x} y=${y + size * 0.27 + (i - (lines.length - 1) / 2) * size}>${line}</tspan>`)}</text>`}
      ${page && star && (favorite || !full) && html`<text class="cell-star" aria-hidden="true" x=${x} y=${y - lines.length * size * 0.5 - 6}>${favorite ? "★" : "☆"}</text>`}`;
    if (star) {
      if (!page) return html`<g key=${key} class=${look} aria-hidden="true">${inside}</g>`;
      const flip = () => (favorite || !full) && star(page.path);
      return html`<g key=${key} class=${look} role="button" tabindex="0" aria-label=${`${page.title}, a favorite`} aria-pressed=${favorite ? "true" : "false"}
        aria-disabled=${!favorite && full ? "true" : "false"} onClick=${flip} onKeyDown=${(event) => pressedKey(event, flip)}>${inside}</g>`;
    }
    const pointing = {
      onPointerEnter: (event) => event.pointerType === "mouse" && setPointed(plugin),
      onPointerLeave: () => setPointed(""),
      onFocus: (event) => event.currentTarget.matches(":focus-visible") && setPointed(plugin),
      onBlur: () => setPointed(""),
    };
    if (page && running) return html`<a key=${key} class=${look} href=${page.path} ...${pointing}>${inside}</a>`;
    return html`<g key=${key} class=${look} aria-hidden=${page ? null : "true"} ...${pointing}
      onClick=${() => setPicked(picked === plugin ? "" : plugin)}>${inside}</g>`;
  };

  return html`<div class=${star ? "cells editing" : "cells"} ref=${box}>
    <svg width=${width} height=${height}>${cells.map(cell)}</svg>
    <p class="cells-said">${star
      ? full ? `${FAVORITES} favorites, the most there can be. Press one to take it back.`
        : `Press a page to make it a favorite, or to take it back. Up to ${FAVORITES}: they come first here, and stay loaded.`
      : chosen ? html`<strong>${chosen.name}</strong>${chosen.running ? "" : chosen.state === "failed" ? " (failed)" : " (not running)"} ${
        needs.length ? `needs ${named(needs)}` : "needs no other plugin"}, and ${users.length
        ? `${named(users)} ${users.length === 1 ? "needs" : "need"} it` : "none needs it"}. ${chosen.description || ""} ${
        chosen.name === picked && html`<a href="#" onPointerDown=${(event) => event.preventDefault()} onClick=${(event) => show(event, chosen.name)}>Show it in the list</a>`}`
      : "The small cells are plugins with no page of their own. Press one to see what it does."}</p>
  </div>`;
}

// What the cells are, [{key, plugin, page, title, favorite, slot, running, failed}]: the favorites, the other pages,
// and the plugins with neither. A hidden page (one only other pages or a sign-in lead to) is left out, unless starred.
function listed(plugins, pages) {
  const shown = pages.filter((p) => !p.hidden || p.favorite);
  const paged = new Set(shown.map((p) => p.plugin));
  const failed = new Set(plugins.filter((p) => p.state === "failed").map((p) => p.name));
  const large = shown.map((page, slot) => ({ key: page.path, plugin: page.plugin, page, title: page.title, favorite: page.favorite, slot,
    running: page.running, failed: failed.has(page.plugin) }));
  return [...large.filter((i) => i.favorite).sort((a, b) => a.favorite - b.favorite), ...large.filter((i) => !i.favorite),
    ...plugins.filter((p) => !paged.has(p.name)).map((p) => ({ key: p.name, plugin: p.name, running: p.running, failed: failed.has(p.name) }))];
}

// The plugins that provide what this one requires (it names capabilities: "db" is the database plugin's).
function neededBy(plugin, plugins) {
  return plugins.filter((p) => p !== plugin && (plugin.requires || []).some((need) => need === p.name || (p.provides || []).includes(need)))
    .map((p) => p.name);
}

// "a, b and c", or "a, b, c, d and 7 more" (the rings show which).
function named(names) {
  const some = names.length > NAMED + 1 ? [...names.slice(0, NAMED), `${names.length - NAMED} more`] : names;
  return some.length < 2 ? some.join("") : `${some.slice(0, -1).join(", ")} and ${some[some.length - 1]}`;
}

// Enter or Space on a cell that is a button. Starred, it moves in the document, which would lose it the focus.
function pressedKey(event, act) {
  if (event.key !== "Enter" && event.key !== " ") return;
  event.preventDefault();
  const on = event.currentTarget;
  act();
  setTimeout(() => on.focus(), 50);
}

// To the plugin's row under Plugins. (The link's press is taken too: the router follows a mouse's press.)
function show(event, name) {
  event.preventDefault();
  const row = document.getElementById(`plugin-${name}`);
  if (row) row.scrollIntoView({ block: "center" });
}

// --- the geometry --------------------------------------------------------------------------------------------------

// How large a cell is beside the others: a favorite, a page (more for a long word), a plugin with none.
const longest = (title) => Math.max(...title.split(" ").map((word) => word.length));
const pageSize = (item) => 2.2 + Math.min(1.2, Math.max(0, longest(item.title) - 7) * 0.16);
const FAVORITE = 5.2, SMALL = 0.42;
const sizeOf = (item) => (item.favorite ? FAVORITE : item.page ? pageSize(item) : SMALL);

// {height, cells: [{key, path, x, y, size, lines}]}: the map's height, each cell's outline, and its title's lines,
// with their middle and font size.
function tissue(items, w) {
  const narrow = w < NARROW;
  const pages = items.filter((i) => i.page).length, favorites = items.filter((i) => i.favorite).length;
  // The height is as if all the favorites were taken, so that starring a page does not move what is under the map.
  const all = items.reduce((sum, i) => sum + (i.page ? pageSize(i) : SMALL), 0) + Math.min(FAVORITES, pages) * (FAVORITE - 2.4);
  const h = Math.round(Math.max(150, (all * (narrow ? 3900 : 6000)) / w));
  const edge = [[-WALL, -WALL], [w + WALL, -WALL], [w + WALL, h + WALL], [-WALL, h + WALL]].map(([x, y]) => ({ x, y }));
  const sizes = items.map(sizeOf), sum = sizes.reduce((a, b) => a + b, 0), unit = area(edge) / sum;

  // Where each starts: the favorites in a row (two of two on a phone), the other pages in rows under them, every
  // second one shifted, the small cells anywhere under the favorites' middle. None quite in line.
  const top = (favorites * FAVORITE) / sum;                               // the favorites' part of the height
  const across1 = narrow ? Math.min(2, favorites) : favorites, down1 = Math.ceil(favorites / across1);
  const across2 = narrow ? 3 : 5, down2 = Math.ceil(pages / across2);
  const start = (item, i) => {
    const dx = chance(item.key) - 0.5, dy = chance(`${item.key}.`) - 0.5;
    if (item.favorite) {
      const column = i % across1, row = Math.floor(i / across1);
      return { x: (w * (column + 0.5 + dx * 0.3)) / across1, y: (h * top * (row + 0.5 + (column % 2 ? 0.16 : -0.16) + dy * 0.2)) / down1 };
    }
    if (item.page) {
      const column = item.slot % across2, row = Math.floor(item.slot / across2);
      return { x: (w * (column + 0.5 + (row % 2 ? 0.22 : -0.22) + dx * 0.3)) / across2, y: h * (top + ((1 - top) * (row + 0.5 + dy * 0.4)) / down2) };
    }
    return { x: (dx + 0.5) * w, y: h * (top * 0.55 + (1 - top * 0.55) * (dy + 0.5)) };
  };
  let points = items.map((item, i) => ({ ...start(item, i), weight: sizes[i] * unit * 0.3 }));
  let shapes = [];
  for (let round = 0; ; round++) {
    shapes = points.map((a) => points.reduce((shape, b) => (a === b || !shape.length ? shape : cut(shape, a, b)), edge));
    if (round === ROUNDS) break;
    points = points.map((p, i) => {
      const want = unit * sizes[i];
      if (shapes[i].length < 3) return { ...p, weight: p.weight + want * 0.5 };     // squeezed out: let it back in
      const to = middle(shapes[i]);
      return { ...between(p, to, 0.7), weight: p.weight + (want - Math.abs(area(shapes[i]))) * 0.12 };
    });
  }
  const cells = items.map((item, i) => ({ item, shape: shapes[i] })).filter(({ shape }) => shape.length > 2)
    .map(({ item, shape }) => ({ key: item.key, path: outline(shape), ...(item.page ? label(item, shape, w, h) : {}) }));
  return { height: h, cells };
}

// A page's title in its cell, as large as it goes, on the lines that let it be largest; one too long even at the
// smallest is cut short.
function label(item, shape, w, h) {
  const { y } = middle(shape);
  const [left, right] = across(shape, y), x = (Math.max(left, 0) + Math.min(right, w)) / 2;       // of what is in view
  const ways = [1, 2, 3].flatMap((count) => broken(item.title.split(" "), count));
  const room = item.favorite ? 14 : w < NARROW ? 6 : 9;
  const fits = (lines, size) => lines.every((line, i) => {
    const at = y + (i - (lines.length - 1) / 2) * size, half = pen.measureText(line).width / 2 + WALL + room;
    return [at - size * 0.4, at + size * 0.4].every((level) => {
      const [from, to] = across(shape, level);
      return level > WALL && level < h - WALL && x - half > Math.max(from, 0) && x + half < Math.min(to, w);
    });
  });
  const smallest = 13;
  for (let size = item.favorite ? 46 : 24; size >= smallest; size--) {
    pen.font = `${size}px ${FACE}`;
    const lines = ways.find((way) => fits(way, size));
    if (lines) return { x, y, size, lines };
  }
  let short = item.title;
  while (short.length > 3 && !fits([`${short}...`], smallest)) short = short.slice(0, -1).trimEnd();
  return { x, y, size: smallest, lines: [`${short}...`] };
}

// Every way to break words into so many lines.
function broken(words, count) {
  if (count === 1) return [[words.join(" ")]];
  return words.slice(1).flatMap((_, i) => broken(words.slice(i + 1), count - 1).map((rest) => [words.slice(0, i + 1).join(" "), ...rest]));
}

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
