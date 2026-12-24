// The small scenes in the shell's cards (cards.js): a handful of cells, made of what the map on Home is made of
// (foam.js, skin.js), in which one thing happens and then all is still.
//
//   born     a plugin is new: the cell of one it needs swells, its nucleus becomes two, and it divides
//   page     a page is new: it grows in its plugin's cell
//   updated  a page's files changed: the new one grows out of the nucleus and covers the old
//   shell    the web app itself changed: every cell is renewed, from the middle outward
//   deleted  a plugin is gone: its cell comes apart, and the others close over it
//   off      a page's plugin is not running: its cell as it is on Home, dark and its dot hollow, or red. Nothing moves
//   on       the same cell once the plugin runs: it is filled again, from the nucleus
//
// A scene is its cells, each on springs, and a script: what they are to do at t seconds. Nothing is drawn once all is
// still. For a person who asked for less motion there is only the last picture.

import * as foam from "./foam.js";
import { N, WALL, clamp, smooth, chance, reach, roomFor, round } from "./foam.js";
import { NAME, PULL, DAMP, STEP, still, fonts, el, writing, put, fitted, outline, at, spring, edge, wobble, stretch, FILLS, filling, renewal, remains } from "./skin.js";

const AROUND = 9;                      // the cells without a name around the one it is about
const mix = (a, b, t) => a + (b - a) * t;
const ramp = (t, from, long) => smooth((t - from) / long);

// Plays a scene in box. about: {name: the plugin, page: the page's title, from: the plugin a new one divides from,
// failed: it is not running because it failed}.
// Returns a function that ends it.
export function scene(box, kind, about) {
  let ended = false, stop = () => {};
  fonts().then(() => {}, () => {}).then(() => { if (!ended && box.isConnected) stop = play(box, kind, about); });
  return () => { ended = true; stop(); };
}

function play(box, kind, { name = "", page = "", from = "", failed = false }) {
  const w = box.clientWidth, h = box.clientHeight, svg = el("svg", { width: w, height: h, "aria-hidden": "true" }), under = el("g", {}, svg);
  const over = el("g", { class: "cell" });                   // the nuclei, and the names: over every cell
  box.replaceChildren(svg);
  const cells = [], gone = [];
  let clock = 0, last = 0, picture = 0, quiet = 0;

  function add(words, look = "") {
    const group = el("g", { class: `cell ${look}` }), body = el("path", { class: "cell-body" }, group), pages = el("g", {}, group);
    svg.append(group, over);
    const dot = el("circle", { class: "cell-dot", r: 5 }, over), label = words ? writing(foam.nameLines(words), NAME, "cell-name") : null;
    if (label) { over.append(label.text); label.text.style.opacity = 0; }
    const cell = { group, body, pages, dot, label, edge: edge(), c: null, x: at(), y: at(), weight: at(), to: null, named: 0, says: 0, dotR: 5, page: null };
    cells.push(cell);
    return cell;
  }
  const drop = (cell) => { for (const part of [cell.group, cell.dot, cell.label && cell.label.text]) if (part) part.remove(); cells.splice(cells.indexOf(cell), 1); };
  // Points settled into cells of these sizes: a function of how far, 0 to 1, along the way they settled, on which no cell
  // runs into another.
  function lay(points, sizes) {
    const { way } = foam.settle(w, h, points.map((p, i) => ({ ...p, weight: p.weight ?? sizes[i] * 900 })), [...sizes], 160);
    return (far = 1) => {
      const f = clamp(far, 0, 1) ** 0.85 * (way.length - 1), k = Math.min(way.length - 2, Math.floor(f));
      return way[k].map((p, i) => ({ x: mix(p.x, way[k + 1][i].x, f - k), y: mix(p.y, way[k + 1][i].y, f - k), weight: mix(p.weight, way[k + 1][i].weight, f - k) }));
    };
  }
  const to = (list) => list.forEach((p, i) => { if (cells[i]) cells[i].to = { ...p }; });
  const settled = () => { for (const cell of cells) if (cell.to) Object.assign(cell, { x: at(cell.to.x), y: at(cell.to.y), weight: at(cell.to.weight) }); };

  // The others stand around the middle, no two scenes' alike but each plugin's always the same.
  const ring = [...Array(AROUND)].map((_, i) => {
    const a = ((i + 0.55 * chance(`${name}${i}`)) / AROUND) * 2 * Math.PI, far = 0.72 + 0.3 * chance(`${name}.${i}`);
    return { x: w / 2 + Math.cos(a) * w * 0.44 * far, y: h / 2 + Math.sin(a) * h * 0.46 * far };
  });
  const small = ring.map((_, i) => 0.55 + 0.5 * chance(`${name}-${i}`));
  const script = SCRIPTS[kind]({ w, h, add, lay, to, settled, ring, small, cells, gone, under, drop, name, page, from, failed });

  // --- one picture

  function step(dt) {
    clock += dt;
    script.at(clock);
    for (const cell of cells) {
      if (!cell.to) continue;
      spring(cell.x, cell.to.x, PULL * 1.1, DAMP, dt);
      spring(cell.y, cell.to.y, PULL * 1.1, DAMP, dt);
      spring(cell.weight, cell.to.weight, PULL, DAMP, dt);
      cell.named += (cell.says - cell.named) * (1 - Math.exp(-dt * 9));
    }
  }
  function paint(dt, steps) {
    const points = cells.map((c) => ({ x: c.x.x, y: c.y.x, weight: c.weight.x }));
    for (const ghost of gone) {
      ghost.t += dt;
      ghost.over = !ghost.rest.draw(ghost.t);
      if (ghost.t < 1.1) points.push({ ...ghost.at, weight: ghost.at.weight - ghost.area * 0.95 * smooth((ghost.t - 0.1) / 1) });
    }
    const drawn = foam.foam(points, w, h);
    let busy = clock < script.long || gone.some((ghost) => !ghost.over);
    cells.forEach((cell, i) => {
      const { m, walls } = drawn[i], seen = Boolean(m) && m.area > 420;
      for (const part of [cell.group, cell.dot]) part.style.display = seen ? "" : "none";
      if (!seen) return;
      const insets = walls.map(() => WALL);
      if (cell.bond) insets[cells.indexOf(cell.twin) - (cells.indexOf(cell.twin) > i ? 1 : 0)] = mix(WALL, -150, cell.bond);     // one cell with its twin, still
      cell.c = m;
      round(m, walls, insets, 5, cell.edge.R);
      if (!cell.bond) stretch(cell.edge.R, cell.x.v, cell.y.v);
      wobble(cell.edge, dt / steps, steps, WALL * 0.7, cell.kind || "");
      cell.body.setAttribute("d", outline(m, cell.edge.r));
      const low = cell.page ? reach(cell.edge.r, 0, 1) - 12 : 0, spot = cell.spot || { x: m.x, y: m.y + low };
      cell.dot.setAttribute("cx", spot.x.toFixed(1));
      cell.dot.setAttribute("cy", spot.y.toFixed(1));
      cell.dot.setAttribute("r", (cell.dotR * (cell.page ? 1 : 1 - cell.named)).toFixed(2));
      if (cell.label) {
        const { x, y } = cell.bond ? cell.middle : m;
        put(cell.label, x, y + low, cell.page ? 11 : Math.min(15, roomFor(cell.edge.r, cell.label.points) * 17));
        cell.label.text.style.opacity = cell.page ? 0 : cell.named.toFixed(2);
      }
      if (cell.page) cell.page.draw(clock, dt, steps, cell, drawn[i], spot);
      if (cell.renew && !cell.renew.over) {
        cell.renew.t += dt;
        if (cell.renew.t > 0) {
          cell.renew.skin = cell.renew.skin || renewal(cell.group, cell.body.nextSibling);
          cell.renew.over = !cell.renew.skin.draw(cell.renew.t, spot, m, cell.edge.r);
          if (cell.renew.over) cell.renew.skin.end();
        }
      }
      if ([cell.x.v, cell.y.v, cell.weight.v / 60, (cell.says - cell.named) * 40, ...cell.edge.v].some((v) => Math.abs(v) > 0.6)) busy = true;
    });
    quiet = busy ? 0 : quiet + 1;
    return quiet < 8;
  }

  function frame(now) {
    const dt = last ? Math.min(0.034, (now - last) / 1000) : 1 / 60, steps = Math.max(1, Math.ceil(dt / STEP));
    last = now;
    for (let i = 0; i < steps; i++) step(dt / steps);
    picture = paint(dt, steps) ? requestAnimationFrame(frame) : 0;
  }
  if (still.matches) {                                       // the end of it, at once
    for (let i = 0; i < 900; i++) step(0.0083);
    settled();
    for (const cell of cells) cell.named = cell.says;
    paint(9, 1);
    paint(0, 1);
  } else {
    paint(0, 1);
    picture = requestAnimationFrame(frame);
  }
  return () => cancelAnimationFrame(picture);
}

// A page in a cell: its shape grows out of the nucleus from `from` seconds on. old: it was there from the start.
function pageIn(cell, title, from, old) {
  const group = el("g", { class: `cell-page ${old ? "old" : ""}` }, cell.pages), path = el("path", {}, group), skin = edge();
  let words = null;
  return (clock, dt, steps, { edge: outer }, now, spot) => {
    const [room] = foam.pageRooms(now, null, now.m.y + reach(outer.r, 0, 1), 1);
    round(room.c, room.walls, room.insets, 6, skin.R);
    if (!words) { words = fitted(title, skin.R); group.append(words.text); }
    const t = clock - from, s = old ? 1 : filling(t);
    group.style.display = s ? "" : "none";
    if (!s) return;
    const c = { x: mix(spot.x, room.c.x, s), y: mix(spot.y, room.c.y, s) }, size = Math.min(34, roomFor(skin.R, words.points) * 17);
    for (let i = 0; i < N; i++) skin.R[i] *= s;
    wobble(skin, dt / steps, steps, 0, "");
    path.setAttribute("d", outline(c, skin.r));
    put(words, c.x, c.y, Math.max(0.1, size * s));
    words.text.style.opacity = old ? 1 : smooth((s - 0.45) / 0.4).toFixed(2);
  };
}
const push = (cell, by) => { for (let i = 0; i < N; i++) cell.edge.v[i] += by; };
const once = (fn) => { let done = false; return () => { if (!done) { done = true; fn(); } }; };

// A cell with its page, among the others: large, and still from the start.
function whole({ w, h, add, lay, to, settled, ring, small, name, page }, look) {
  const cell = add(name, look);
  cell.dot.classList.add(look);
  for (const _ of ring) add("");
  to(lay([{ x: w / 2, y: h / 2 }, ...ring], [7, ...small])());
  settled();
  cell.page = { draw: pageIn(cell, page, 0, true) };
  cell.pages.firstChild.classList.remove("old");             // no newer one covers it
  return cell;
}

// kind -> {long: seconds until nothing more is told, at(t)}
const SCRIPTS = {
  born({ w, h, add, lay, to, settled, ring, small, name, from }) {
    const mother = add(from), child = add(name, "newborn");
    for (const _ of ring) add("");
    const one = lay([{ x: w / 2, y: h / 2 }, ...ring], [2.6, ...small])(), swell = lay(one, [6, ...small]), swollen = swell();
    const [mid, ...others] = swollen, two = lay([{ ...mid, x: mid.x - w * 0.12, weight: mid.weight * 0.4 }, { ...mid, x: mid.x + w * 0.12, weight: mid.weight * 0.6 }, ...others], [2.9, 4.4, ...small]);
    const both = (list) => [list[0], { ...list[0], x: list[0].x + 0.6 }, ...list.slice(1)], last = two();
    to(both(one));
    settled();
    mother.twin = child;
    child.twin = mother;
    const part = once(() => { push(mother, 55); push(child, 55); });
    return {
      long: 4.2,
      at(t) {
        const p = ramp(t, 1.3, 1.3), split = ramp(t, 0.7, 0.75), whole = both(swell(ramp(t, 0.25, 0.7)));
        to(p ? two(p).map((q, i) => (i < 2 ? { x: mix(whole[i].x, last[i].x, p), y: mix(whole[i].y, last[i].y, p), weight: mix(whole[i].weight, last[i].weight, p) } : q)) : whole);
        mother.bond = child.bond = 1 - ramp(t, 1.35, 1.1);
        if (t > 2.45) part();
        if (mother.c && child.c) {                           // one nucleus, then two, that go to the middle of their own
          const x = (mother.c.x + child.c.x) / 2, y = (mother.c.y + child.c.y) / 2, own = ramp(t, 1.4, 1);
          mother.middle = child.middle = { x, y };
          mother.spot = { x: mix(x - split * 18, mother.c.x, own), y: mix(y, mother.c.y, own) };
          child.spot = { x: mix(x + split * 18, child.c.x, own), y: mix(y, child.c.y, own) };
          child.dotR = mother.dotR = 5 + 2.4 * ramp(t, 0.35, 0.4) * (1 - own);
        }
        child.group.classList.toggle("fresh", t > 2.4);
        mother.says = Number(t > 2.75);
        child.says = Number(t > 2.6);
      },
    };
  },
  page({ w, h, add, lay, to, settled, ring, small, name, page }) {
    const cell = add(name);
    for (const _ of ring) add("");
    const before = lay([{ x: w / 2, y: h / 2 }, ...ring], [2, ...small])(), after = lay(before, [8.5, ...small]);
    to(before);
    settled();
    cell.page = { draw: pageIn(cell, page, 0.75, false) };
    const fill = once(() => push(cell, 50));
    return { long: 2.6, at(t) { to(after(ramp(t, 0.3, 0.75))); if (t > 0.75 + FILLS * 0.7) fill(); } };
  },
  updated({ w, h, add, lay, to, settled, ring, small, name, page }) {
    const cell = add(name);
    for (const _ of ring) add("");
    to(lay([{ x: w / 2, y: h / 2 }, ...ring], [8.5, ...small])());
    settled();
    const old = pageIn(cell, page, 0, true), next = pageIn(cell, page, 0.9, false), fill = once(() => push(cell, 80));
    cell.page = { draw: (...now) => { old(...now); next(...now); } };
    return { long: 2.8, at(t) { cell.dotR = 5 + 2.5 * ramp(t, 0.35, 0.4) * (1 - ramp(t, 1.1, 0.5)); if (t > 0.9 + FILLS * 0.7) fill(); } };
  },
  shell({ w, h, add, lay, to, settled, ring, small, cells }) {
    add("");
    for (const _ of ring) add("");
    to(lay([{ x: w / 2, y: h / 2 }, ...ring], [2.4, ...small])());
    settled();
    for (const cell of cells) cell.renew = { t: -0.5 - Math.hypot(cell.to.x - w / 2, cell.to.y - h / 2) / 190, over: false };
    return { long: 4, at() {} };
  },
  off(all) {
    whole(all, all.failed ? "failed" : "off");
    return { long: 0, at() {} };
  },
  on(all) {
    const look = all.failed ? "failed" : "off", cell = whole(all, look), fill = once(() => { for (const part of [cell.group, cell.dot]) part.classList.remove(look); push(cell, 70); });
    cell.renew = { t: 0, over: false };
    return { long: 2.4, at(t) { if (t > FILLS * 0.6) fill(); } };
  },
  deleted({ w, h, add, lay, to, settled, ring, small, gone, under, drop, name }) {
    const cell = add(name);
    for (const _ of ring) add("");
    const before = lay([{ x: w / 2, y: h / 2 }, ...ring], [4.4, ...small])(), after = lay(before.slice(1), small);
    to(before);
    settled();
    cell.says = cell.named = 1;
    const go = once(() => {
      if (cell.c) gone.push({ t: 0, at: { x: cell.x.x, y: cell.y.x, weight: cell.weight.x }, area: cell.c.area, rest: remains(under, name, { ...cell.c }, [...cell.edge.r], "leaving") });
      drop(cell);
    });
    return {
      long: 3.2,
      at(t) {
        cell.group.classList.toggle("leaving", t > 0.7);
        cell.label.text.classList.toggle("leaving", t > 0.7);
        if (t > 0.95) cell.says = 0;
        cell.dotR = 0;
        if (t < 1.25) return;
        go();
        to(after(ramp(t, 1.3, 1.1)));
      },
    };
  },
};
