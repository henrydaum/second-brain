// The drawing on the Network page: every computer is a cell, and two that are connected hold on to each other. Each
// reaches out an arm in its own color, and the arms meet. When one is away the arms let go. A plugin that a computer
// uses from another is a small cell of the other's, sitting in the arm that reaches for it. The largest cell is the
// computer that runs the most plugins, and the white one is the computer this page comes from.
//
//   const map = network(box, choose);     // choose(name): a computer was pressed
//   map.show(overview);                   // the plugin's overview, again whenever it changes: what is new grows

import { at, calm, chance, clamp, drawing, el, mix, near, spring, walk } from "/kit/v1/shapes.js";

const GAP = 5;                         // px between two arms that meet
const FLAT = 0.72;                     // a cell's height, of its width
const PULL = 11, DAMP = 0.68;
const pen = document.createElement("canvas").getContext("2d");
const FONT = '"Second Brain Display", "JetBrains Mono", monospace';
const wide = (text, size) => { pen.font = `${size}px ${FONT}`; return pen.measureText(text).width; };
const key = (a, b) => (a < b ? `${a}\n${b}` : `${b}\n${a}`);

// A name in one line, or two where that is squarer, none wider than `most` px at `size`.
function lines(name, size, most) {
  const words = name.split(" ");
  let list = [name];
  if (words.length > 1 && name.length > 9) {
    const ways = words.slice(1).map((_, i) => [words.slice(0, i + 1).join(" "), words.slice(i + 1).join(" ")]);
    list = ways.reduce((a, b) => (Math.max(...b.map((s) => s.length)) < Math.max(...a.map((s) => s.length)) ? b : a));
  }
  return list.map((line) => {
    if (wide(line, size) <= most) return line;
    while (line.length > 1 && wide(`${line}...`, size) > most) line = line.slice(0, -1);
    return `${line.trimEnd()}...`;
  });
}

// Where the cells lie: from many throws, each pushed and pulled until it settles, the one with the fewest arms that
// cross or run over a cell. The throws are always the same, so a network looks the same at every visit.
function lay(cells, links, W, H) {
  const n = cells.length, index = new Map(cells.map((c, i) => [c.id, i]));
  const pairs = links.map(([a, b]) => [index.get(a), index.get(b)]);
  const joined = new Set(pairs.map(([a, b]) => key(a, b)));
  const side = (c) => [Math.min(c.a * 0.86 + 6, W / 2), Math.min(c.a * FLAT * 0.86 + 6, H / 2)];     // a cell may be cut off a little
  let best = null;
  for (let go = 0; go < 60; go++) {
    const p = cells.map((c) => ({ x: W * (0.08 + 0.84 * chance(`${c.id}x${go}`)), y: H * (0.08 + 0.84 * chance(`${c.id}y${go}`)) }));
    for (let r = 0; r < 160; r++) {
      const heat = 0.5 * (1 - r / 200);
      for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) {
        const dx = p[j].x - p[i].x, dy = (p[j].y - p[i].y) / FLAT, d = Math.hypot(dx, dy) || 1, both = cells[i].a + cells[j].a;
        const want = both + (joined.has(key(i, j)) ? clamp(W * 0.13, 58, 130) : clamp(W * 0.2, 70, 220));
        if (d > want && !joined.has(key(i, j))) continue;
        const push = ((want - d) / d) * heat * 0.5;
        p[i].x -= dx * push; p[j].x += dx * push;
        p[i].y -= dy * push * FLAT; p[j].y += dy * push * FLAT;
      }
      const mx = p.reduce((s, q) => s + q.x, 0) / n, my = p.reduce((s, q) => s + q.y, 0) / n;
      p.forEach((q, i) => {
        const [sx, sy] = side(cells[i]);
        q.x = clamp(q.x + (W / 2 - mx) * 0.1, sx, W - sx);
        q.y = clamp(q.y + (H / 2 - my) * 0.1, sy, H - sy);
      });
    }
    let bad = 0;
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) {
      const d = Math.hypot(p[j].x - p[i].x, (p[j].y - p[i].y) / FLAT) - cells[i].a - cells[j].a;
      if (d < 34) bad += (34 - d) * 0.6;
    }
    for (const [i, j] of pairs) {
      const long = Math.hypot(p[j].x - p[i].x, p[j].y - p[i].y);
      bad += Math.max(0, long - W * 0.45) * 0.05 + (Math.abs(p[j].y - p[i].y) < 12 ? 3 : 0);      // a level row looks like buttons
      cells.forEach((c, k) => {
        if (k === i || k === j) return;
        const t = clamp(((p[k].x - p[i].x) * (p[j].x - p[i].x) + (p[k].y - p[i].y) * (p[j].y - p[i].y)) / (long * long || 1), 0, 1);
        const off = Math.hypot(p[k].x - mix(p[i].x, p[j].x, t), (p[k].y - mix(p[i].y, p[j].y, t)) / FLAT) - c.a;
        if (off < 16) bad += 40 + (16 - off);
      });
      for (const [k, l] of pairs) {
        if (k === i || k === j || l === i || l === j) continue;
        const turn = (a, b, c) => Math.sign((b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x));
        if (turn(p[i], p[j], p[k]) !== turn(p[i], p[j], p[l]) && turn(p[k], p[l], p[i]) !== turn(p[k], p[l], p[j])) bad += 25;
      }
    }
    if (!best || bad < best.bad - 0.01) best = { bad, p };
  }
  return best.p;
}

export function network(box, choose) {
  let data = null, shown = null, W = 0, H = 0;
  const cells = new Map(), arms = new Map();       // id -> {x, y, a: springs, to, look, words}; pair -> {ids, m: how far they reach}

  // What belongs where, from the data.
  function plan(first) {
    const me = data.name, all = [{ name: me, connected: true, known: true, plugins: data.plugins }, ...data.nodes];
    const most = Math.max(1, ...all.map((n) => n.plugins)), base = clamp(Math.sqrt((W * H) / (all.length * 21)), 34, 62), room = W * 0.22;
    const made = all.map((n) => {
      const a = Math.min(room, base * (0.82 + 0.42 * Math.sqrt((n.plugins || most * 0.2) / most)));
      const long = Math.max(...lines(n.name, 13, 1e4).map((l) => wide(l, 13)));
      return { id: n.name, a: clamp(long / 2 + 13, a, Math.max(a, room)), away: !n.connected, known: n.known, me: n.name === me };
    });
    const links = [...data.links, ...data.nodes.filter((n) => n.known && !n.connected).map((n) => [me, n.name])];
    const spots = lay(made, links, W, H);
    made.forEach((n, i) => {
      const size = clamp((2 * n.a - 24) / Math.max(1, ...lines(n.id, 1, 1e4).map((l) => wide(l, 1))), 12, 19);
      const c = cells.get(n.id) || { x: at(spots[i].x), y: at(spots[i].y), a: at(first ? n.a : 0) };
      cells.set(n.id, Object.assign(c, { id: n.id, to: { ...spots[i], a: n.a }, gone: false, size, words: lines(n.id, size, 2 * n.a - 20),
        look: n.me ? "me" : n.away ? "away" : "", known: n.known && !n.me }));
    });
    for (const [id, c] of cells) if (!all.some((n) => n.name === id)) { c.gone = true; c.to = { ...c.to, a: 0 }; }
    const held = new Set(data.links.map(([a, b]) => key(a, b)));
    for (const [a, b] of links) {
      const k = key(a, b), arm = arms.get(k) || { ids: a < b ? [a, b] : [b, a], m: at(first ? Number(held.has(k)) : 0) };
      arms.set(k, Object.assign(arm, { to: Number(held.has(k)), gone: false }));
    }
    for (const [k, arm] of arms) if (!links.some(([a, b]) => key(a, b) === k)) { arm.gone = true; arm.to = 0; }
    if (first) for (const c of cells.values()) for (const s of ["x", "y", "a"]) c[s] = at(c.to[s]);
  }

  // The way between two cells: a line that bends a little, and how far along it one is left and the other reached.
  function way(arm) {
    const [p, q] = arm.ids.map((id) => cells.get(id)), k = key(...arm.ids);
    const dx = q.x.x - p.x.x, dy = q.y.x - p.y.x, long = Math.hypot(dx, dy) || 1, bow = (chance(k) < 0.5 ? -1 : 1) * (0.07 + 0.07 * chance(`${k}b`)) * long;
    const line = walk([[p.x.x, p.y.x], [(p.x.x + q.x.x) / 2 - (dy / long) * bow, (p.y.x + q.y.x) / 2 + (dx / long) * bow], [q.x.x, q.y.x]], 7);
    const out = (c, s) => Math.hypot(s.x - c.x.x, (s.y - c.y.x) / FLAT) > c.a.x, end = line.at(-1).s;
    const from = (line.find((s) => out(p, s)) || line.at(-1)).s, to = ([...line].reverse().find((s) => out(q, s)) || line[0]).s;
    return { line, end, from: Math.min(from, to), to: Math.max(from, to) };
  }
  const on = (line, s) => {
    const i = Math.max(1, line.findIndex((p) => p.s >= s)), a = line[i - 1], b = line[i] || line.at(-1), t = clamp((s - a.s) / (b.s - a.s || 1), 0, 1);
    const long = Math.hypot(b.x - a.x, b.y - a.y) || 1;
    return { x: mix(a.x, b.x, t), y: mix(a.y, b.y, t), nx: (b.x - a.x) / long, ny: (b.y - a.y) / long };
  };

  function make({ svg, field, into, cell, skin }) {
    const looks = new Map(), beads = el("g", {}, svg), words = el("g", { class: "net-words" }, svg);
    const look = (id) => {
      if (!looks.has(id)) {
        const g = el("g", {}), body = el("path", { class: "net-body" }, g), text = el("text", {}, g);
        g.addEventListener("click", () => cells.get(id)?.known && choose(id));
        svg.insertBefore(g, beads);
        looks.set(id, { g, body, text });
      }
      return looks.get(id);
    };
    function paint() {
      const fields = new Map([...cells.values()].map((c) => [c.id, field()])), taken = [];      // taken: where words may not go
      for (const c of cells.values()) {
        const a = Math.max(0.1, c.a.x);
        if (a > 3) cell(fields.get(c.id), { id: c.id, x: c.x.x, y: c.y.x, a, b: a * FLAT });
        taken.push({ x: c.x.x, y: c.y.x, a, b: a * FLAT });
      }
      beads.replaceChildren();
      words.replaceChildren();
      const notes = [];
      for (const arm of arms.values()) {
        const { line, end, from, to } = way(arm), half = (from + to) / 2, room = (to - from) / 2;
        for (const s of line) if (s.s > from && s.s < to) taken.push({ x: s.x, y: s.y, a: 9, b: 9 });
        arm.ids.forEach((id, i) => {
          const c = cells.get(id), other = arm.ids[1 - i], grown = clamp(c.a.x / (c.to.a || c.a.x || 1), 0, 1);
          const along = (s) => (i ? end - s : s), start = i ? end - to : from, reach = start + room * (0.42 + 0.58 * arm.m.x) * grown;
          const uses = data.uses.filter((u) => u.by === id && u.node === other), r = clamp(room / 5, 5.5, 8.5);
          const step = 2 * r + 4, few = uses.slice(0, Math.max(1, Math.floor((room - 10) / step)));
          const spots = few.map((u, n) => ({ u, s: start + r + 6 + n * step }));
          const last = Math.max(reach, ...spots.map((b) => b.s + r)), mine = line.filter((s) => along(s.s) <= last + 6);
          const thick = (s) => {
            const root = Math.exp(-Math.max(0, s - start) / 11) * 8, tip = Math.exp(-(((s - last) / 13) ** 2)) * 4.5;
            return 4.6 + root + tip + spots.reduce((most, b) => Math.max(most, (r + 0.6) * Math.exp(-(((s - b.s) / (r * 1.5)) ** 2))), 0);
          };
          const cut = on(line, along(last)), way1 = i ? -1 : 1, widths = mine.map((s) => thick(along(s.s)) * grown);
          if (grown > 0.05 && mine.length > 1) {
            const xs = mine.map((s) => s.x), ys = mine.map((s) => s.y), wide1 = 26;
            into(fields.get(id), Math.min(...xs) - wide1, Math.min(...ys) - wide1, Math.max(...xs) + wide1, Math.max(...ys) + wide1, 10, (x, y) => {
              let d = 99;
              for (let n = 1; n < mine.length; n++) {
                const p = mine[n - 1], q = mine[n], t = clamp(((x - p.x) * (q.x - p.x) + (y - p.y) * (q.y - p.y)) / ((q.x - p.x) ** 2 + (q.y - p.y) ** 2 || 1), 0, 1);
                d = Math.min(d, Math.hypot(x - mix(p.x, q.x, t), y - mix(p.y, q.y, t)) - mix(widths[n - 1], widths[n], t));
              }
              const past = ((x - cut.x) * cut.nx + (y - cut.y) * cut.ny) * way1 + GAP / 2;
              return -near(-d, -past, 6);                  // the end is flat, where the other's meets it
            });
          }
          for (const { u, s } of spots) {
            const p = on(line, along(s)), state = u.runs && arm.to ? "" : "off";
            el("circle", { class: `net-bead ${cells.get(other).look} ${state}`, cx: p.x, cy: p.y, r: r * grown }, beads);
            el("circle", { class: `net-dot ${state}`, cx: p.x, cy: p.y, r: 2.2 * grown }, beads);
          }
          if (spots.length && grown > 0.9) {
            const p = on(line, along((spots[0].s + spots.at(-1).s) / 2)), more = uses.length > 3 ? uses.length - 2 : 0;
            notes.push({ p, r, list: more ? [...uses.slice(0, 2).map((u) => u.plugin), `and ${more} more`] : uses.map((u) => u.plugin) });
          }
        });
      }
      for (const c of cells.values()) {
        const { g, body, text } = look(c.id), a = c.a.x;
        g.setAttribute("class", `net-cell ${c.look}${c.known ? " known" : ""}`);
        body.setAttribute("d", skin(fields.get(c.id)));
        const list = c.look === "away" ? [...c.words, "away"] : c.words, grown = clamp(a / (c.to.a || 1), 0, 1), high = c.size * 1.08;
        text.replaceChildren();
        if (grown < 0.4) continue;
        list.forEach((line, i) => {
          const small = c.look === "away" && i === list.length - 1;
          el("tspan", { x: c.x.x, y: c.y.x + (i - (list.length - 1) / 2) * high + c.size * 0.34, "font-size": small ? Math.max(11, c.size * 0.7) : c.size }, text).textContent = line;
        });
      }
      for (const { p, r, list } of notes) {                 // the plugins' names, on the side of the arm where there is room
        const w = Math.max(...list.map((l) => wide(l, 13))), h = list.length * 15;
        const ways = [-1, 1].flatMap((side) => [0, 10, 22].map((far) => {
          const nx = -p.ny * side, ny = p.nx * side, off = r + 12 + far + Math.abs(nx) * (w / 2) + Math.abs(ny) * (h / 2);
          return { x: p.x + nx * off, y: p.y + ny * off, bad: far * 0.3 };
        }));
        for (const o of ways) {
          o.bad += 9 * Math.max(0, w / 2 + 6 - o.x, o.x + w / 2 + 6 - W, h / 2 + 4 - o.y, o.y + h / 2 + 4 - H);
          for (const t of taken) {
            const x = Math.max(0, Math.abs(o.x - t.x) - w / 2 - 2) / t.a, y = Math.max(0, Math.abs(o.y - t.y) - h / 2 - 2) / t.b;
            if (Math.hypot(x, y) < 1) o.bad += 10 * (1 - Math.hypot(x, y)) + 4;
          }
        }
        const o = ways.reduce((a, b) => (b.bad < a.bad ? b : a)), text = el("text", {}, words);
        taken.push({ x: o.x, y: o.y, a: w / 2, b: h / 2 });
        list.forEach((l, i) => { el("tspan", { x: o.x, y: o.y + (i - (list.length - 1) / 2) * 15 + 4.5 }, text).textContent = l; });
      }
    }
    return {
      paint,
      step(dt) {
        for (const c of cells.values()) for (const s of ["x", "y", "a"]) spring(c[s], c.to[s], PULL, DAMP, dt);
        for (const arm of arms.values()) spring(arm.m, arm.to, PULL, DAMP, dt);
      },
      busy() {
        if ([...cells.values()].some((c) => ["x", "y", "a"].some((s) => Math.abs(c[s].v) > 0.5 || Math.abs(c[s].x - c.to[s]) > 0.2))) return true;
        if ([...arms.values()].some((arm) => !calm(arm.m, arm.to))) return true;
        for (const [k, arm] of arms) if (arm.gone) arms.delete(k);
        for (const [id, c] of cells) if (c.gone) { cells.delete(id); looks.get(id)?.g.remove(); looks.delete(id); }
        return false;
      },
    };
  }

  function begin() {                     // at rest: another size is another drawing, not a movement
    if (!data || !W || !H) return;
    shown?.end();
    cells.clear();
    arms.clear();
    plan(true);
    shown = drawing(box, make);
  }
  const fonts = document.fonts.load(`18px ${FONT}`).catch(() => {});         // measured only once it is there
  const sizes = new ResizeObserver(() => {
    if (box.clientWidth === W && box.clientHeight === H) return;
    W = box.clientWidth;
    H = box.clientHeight;
    fonts.then(begin);
  });
  sizes.observe(box);
  return {
    show(next) {
      if (JSON.stringify(next) === JSON.stringify(data)) return;
      data = next;
      if (!shown) { if (W) fonts.then(() => shown || begin()); return; }
      plan(false);
      shown.wake();
    },
    end() { sizes.disconnect(); shown?.end(); },
  };
}
