// Two drawings of the shell's own: signing in (main.js), and a page that stopped or did not start (frames.js). Made of
// the kit's shapes, as the drawing over an approval is. If one fails, what it is over works without it.

import { at, bell, calm, chance, clamp, drawing, el, mix, near, oval, smooth, spring, still, walk } from "/kit/v1/shapes.js";
import { NAME, TITLE, fitted, fonts, put, writing } from "./skin.js";
import { DIR, nameLines } from "./foam.js";

const NOTHING = { typed() {}, taken: () => Promise.resolve(), refused() {}, heal: () => 0, end() {} };
function safely(draw) {
  try {
    return draw();
  } catch (error) {
    console.error("a drawing:", error);
    return NOTHING;
  }
}

// Signing in: a receptor. What the person types is a molecule, green as theirs, waiting over it. The right token folds
// into the shape of the slot and lands in it, and the cell closes over it and takes it in (endocytosis). A wrong one
// folds the other way round, knocks, and goes.
// {typed(anything), taken(): resolves once it is in, refused(), end()}
const TAKEN = 1150;                    // ms until it is in, and the sign-in goes
const WAITS = 20, AWAY = -40;          // where the molecule waits, and where it is out of sight, px from the top
export const receptor = (box) => safely(() => {
  const s = { t: 0, since: 0, answer: "", typed: false, landed: 0, side: 1, y: at(AWAY), fold: at() };
  const shown = drawing(box, ({ W, H, svg, path, field, cell, into, map, skin }) => {
    const around = path("draw-beside"), body = path("draw-cell"), lit = path("draw-lit"), mine = path("draw-you");
    const x0 = W / 2, me = { id: "receptor", x: x0, y: H + 6, a: Math.min(W * 0.33, 132), b: 112 }, slot = me.y - me.b + 17, inside = slot + 33;
    const others = field();
    for (const [id, x, y, a, b] of [["l", -me.a - 62, H - 12, 52, 60], ["r", me.a + 64, H - 2, 54, 66], ["m", -me.a - 40, -14, 50, 44], ["s", me.a + 24, -20, 62, 44], ["n", -me.a - 150, 34, 44, 40], ["t", me.a + 142, 30, 46, 44]]) cell(others, { id, x: x0 + x, y, a, b });
    around.setAttribute("d", skin(others));
    el("circle", { class: "draw-dot", r: 5, cx: x0 + me.a * 0.56, cy: H - 24 }, svg);
    // The molecule at (x0, Y): a ball, and how far two smaller ones have come out of it. side: 1 fits.
    const molecule = (x, y, Y, fold, side) => {
      const dx = (x - x0) * side, dy = y - Y, f = clamp(fold, 0, 1.15), r = Math.min(1, 0.4 + 0.6 * f), ball = Math.hypot(dx, dy) - 21;
      if (f < 0.02) return ball;
      return near(near(ball, Math.hypot(dx + 19 * f, dy - 22 * f) - 13.5 * r, 7), Math.hypot(dx - 23 * f, dy - 9 * f) - 9.5 * r, 6);
    };
    // The slot: the molecule's shape, and the way to it from above.
    const dome = field(), way = field();
    cell(dome, me);
    into(way, x0 - 60, 0, x0 + 60, slot + 60, 0, (x, y) => { let d = 99; for (let up = 0; up < 60; up += 3) d = Math.min(d, molecule(x, y + up, slot, 1, 1)); return d; });
    const waiting = map(dome, (d) => d);
    for (let o = 0; o < waiting.length; o++) waiting[o] = -near(-dome[o], way[o] - 5, 5);
    const goal = () => (s.answer === "right" ? (s.landed ? inside : slot) : s.answer === "wrong" ? slot - 15 : s.typed ? WAITS : AWAY);
    const now = () => (s.landed ? s.t - s.landed : 0);       // seconds since it landed
    return {
      step(dt) {
        s.t += dt;
        const since = s.t - s.since, going = s.answer && since > 0.1;
        if (s.answer === "wrong" && since > 0.6) { s.answer = ""; s.typed = false; }
        if (s.landed) spring(s.y, mix(slot, inside, smooth((now() - 0.06) / 0.4)), 26, 0.9, dt);
        else spring(s.y, s.answer && !going ? s.y.x : goal(), 17, s.answer === "right" ? 0.8 : 0.62, dt);
        if (s.answer === "wrong" && s.y.x > slot - 17 && s.y.v > 0) s.y.v *= -0.45;       // it knocks, and does not go in
        if (s.answer) spring(s.fold, 1, 21, 0.75, dt);
        else if (s.y.x < -25) s.fold = at();                 // a new one is a ball again
        if (s.answer === "right" && !s.landed && s.y.x > slot - 3) s.landed = s.t;
      },
      paint() {
        const t = now(), Y = s.y.x, f = field();
        into(f, x0 - 60, Y - 45, x0 + 60, Y + 50, 0, (x, y) => molecule(x, y, Y, s.fold.x, s.side));
        mine.setAttribute("d", Y > -38 ? skin(f) : "");
        let whole = waiting;
        if (t) {
          // The rim rises on both sides and meets over it: the way in narrows to nothing, from the top down.
          const rise = smooth(t / 0.38), shut = smooth((t - 0.1) / 0.36);
          whole = map(dome, (d, x, y) => {
            const arms = oval(x - x0, y - (slot + 16), 46 + 8 * rise, 20 + 26 * rise, 2.2), out = near(d, arms, 16);
            if (Math.abs(x - x0) > 62 || y > inside + 50) return out;
            const lane = Math.max(Math.abs(x - x0) - 34 * (1 - shut) + 6 * shut, y - Y);         // still open above it
            return -near(-out, near(molecule(x, y, Y, 1, 1), lane, 6) - 5, 5);
          });
        }
        body.setAttribute("d", skin(whole));
        const far = 240 * smooth((t - 0.42) / 0.5);          // taken in: the news of it goes through the cell
        lit.setAttribute("d", far > 1 ? skin(map(whole, (d, x, y) => Math.max(d + 0.5, Math.hypot(x - x0, y - inside) - far))) : "");
      },
      busy: () => (s.landed ? now() < 1.1 : Boolean(s.answer) || !calm(s.y, goal())),
    };
  });
  const answered = (answer) => { Object.assign(s, { answer, since: s.t, typed: true, side: answer === "right" ? 1 : -1 }); if (s.y.x < 0) s.y.x = 0; shown.wake(); };
  return {
    typed(any) { if (!s.answer && s.typed !== any) { s.typed = any; shown.wake(); } },
    taken() { answered("right"); return new Promise((resolve) => { setTimeout(resolve, still.matches ? 0 : TAKEN); }); },
    refused() { answered("wrong"); },
    end: shown.end,
  };
});

// A page that stopped: the fiber from its plugin to the page has come apart, as a cut one does, into two swollen ends
// with pieces left between them. It grows together again when the page is loaded again, and a signal goes through.
// broken: it was never whole (the page did not start). Returns {heal(): ms until it is whole, end()}.
const HEALED = 850;
const PIECES = [[-0.46, 5.4, 9, -5], [0.06, 6.4, 10, 4], [0.5, 4.2, 6, -4]];       // where in the gap, how thick, how long, how far off the line
export function fiber(box, plugin, page, broken) {
  let ended = false, shown = null;
  fonts().then(() => {}, () => {}).then(() => {
    if (!ended && box.clientWidth) shown = safely(() => drawFiber(box, plugin, page, broken));
  });
  return { heal: () => (shown ? shown.heal() : 0), end() { ended = true; if (shown) shown.end(); } };
}
function drawFiber(box, plugin, page, broken) {
  const s = { t: 0, cut: at(broken ? 1 : 0), to: 1, ran: -1, on: !broken };
  const shown = drawing(box, ({ W, H, svg, path, field, cell, limb, map, skin }) => {
    const small = W < 420, around = path("draw-beside"), body = path("draw-cell"), sheet = path("draw-page"), lit = path("draw-lit"), words = el("g", {}, svg);
    const others = field(), many = Math.round(W / 92);
    for (let i = 0; i <= many; i++) {
      for (const side of [0, 1]) cell(others, { id: `${side}${i}`, x: (W * (i + 0.45 * side + 0.35 * chance(`x${side}${i}`))) / many, y: side ? H + 12 : -12, a: 24 + 16 * chance(`a${side}${i}`), b: 20 + 14 * chance(`b${side}${i}`) });
    }
    around.setAttribute("d", skin(others));
    const name = writing(nameLines(plugin), NAME, "draw-word"), size = small ? 11 : 13;
    const wide = Math.max(...name.points.map(([x]) => x)) * (size / 20), most = W * 0.21;
    const from = { id: plugin, a: clamp(wide + 12, small ? 32 : 44, most), b: small ? 31 : 39, y: H / 2 + 4 }, to = { id: page, a: small ? 50 : 68, b: small ? 42 : 51, y: H / 2 - 4 };
    from.x = from.a + (small ? 10 : 20);
    to.x = W - to.a - (small ? 8 : 18);
    const title = fitted(page, DIR.map(([dx, dy]) => 1 / Math.hypot(dx / (to.a - 12), dy / (to.b - 12))));
    words.append(name.text, title.text);
    title.text.setAttribute("class", "draw-word page");
    put(name, from.x, from.y, Math.min(size, (size * (from.a - 6)) / wide));
    const room = Math.max(...title.points.map(([x, y]) => Math.hypot(x / (to.a - 12), y / (to.b - 12))));
    put(title, to.x, to.y, Math.min(small ? 18 : 24, 20 / room));
    const line = walk([[from.x, from.y], [mix(from.x, to.x, 0.3), H / 2 + 13], [mix(from.x, to.x, 0.62), H / 2 - 13], [to.x, to.y]], 4);
    const long = line.at(-1).s, first = from.a, last = long - to.a, middle = (first + last) / 2, gap = Math.min(40, (last - first) * 0.22);
    return {
      long,
      step(dt) {
        s.t += dt;
        spring(s.cut, s.to, s.to ? 15 : 17, s.to ? 0.6 : 0.95, dt);
        if (!s.to && s.ran < 0 && s.cut.x < 0.08) s.ran = 0;
        if (s.ran >= 0) s.ran += dt * long * 2.6;
        s.on = s.to ? s.cut.x < 0.5 : s.ran > last;
      },
      paint() {
        const f = field(), c = clamp(s.cut.x, 0, 1.15), bump = (x) => (s.ran >= 0 ? 5 * bell(x - s.ran, 17) : 0);
        cell(f, from);
        cell(f, to);
        limb(f, line.map((p, i) => {
          const off = p.s - middle, edge = Math.abs(off) - gap * (0.55 + 0.45 * c), a = line[Math.max(i - 1, 0)], b = line[Math.min(i + 1, line.length - 1)], d = Math.hypot(b.x - a.x, b.y - a.y) || 1;
          let r = edge > 0 ? 5 + 6.5 * bell(edge - 8, 9) - 1.2 * bell(edge - 24, 12) : -4 + 9 * bell(edge, 2.5), lean = 0;
          for (const [where, thick, wide1, side] of PIECES) {
            const w = bell(off - where * gap, wide1);
            r = Math.max(r, thick * (1.9 * w - 0.9));
            lean += side * w * w * c;
          }
          return { x: p.x - ((b.y - a.y) / d) * lean, y: p.y + ((b.x - a.x) / d) * lean, r: mix(5.2, r, c) + 3.5 * (bell(p.s - first, 12) + bell(p.s - last, 12)) + bump(p.s) };
        }), 12);
        body.setAttribute("d", skin(f));
        const here = s.ran >= 0 && s.ran < last + 12 ? line.reduce((a, b) => (Math.abs(b.s - s.ran) < Math.abs(a.s - s.ran) ? b : a)) : null;
        lit.setAttribute("d", here ? skin(map(f, (d, x, y) => Math.max(d + 2.4, Math.hypot(x - here.x, y - here.y) - 17))) : "");
        const inner = field();
        cell(inner, { ...to, a: to.a - 7, b: to.b - 7 });
        sheet.setAttribute("d", skin(inner));
        svg.classList.toggle("cut", !s.on);
      },
      busy: () => !calm(s.cut, s.to) || (!s.to && s.ran < long + 60),
    };
  });
  if (!broken) shown.wake();                                 // it comes apart now
  return {
    heal() {
      if (!s.to) return 0;
      Object.assign(s, { to: 0, ran: -1 });
      shown.wake();
      return still.matches ? 0 : HEALED;
    },
    end: shown.end,
  };
}
