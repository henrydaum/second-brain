// Where a chat's older part was summarized for the model: a strip in which everything said comes in at the top as many
// threads, and they join into a few thick ones, as the branches of nerve cells do. It is drawn as it happens only for
// the person who is there (play); after that it is still.

import { clamp, chance, drawing, mix, smooth } from "/kit/v1/shapes.js";

const JOINED = 1.35;                   // seconds until every thread has joined

// Draws it in box, again when its width changes. Returns a function that ends it.
export function threads(box, play) {
  let shown = null, width = 0;
  const sized = new ResizeObserver(() => {
    if (!box.clientWidth || box.clientWidth === width) return;
    if (shown) shown.end();
    try {
      shown = draw(box, play && !width);
    } catch (error) { console.error("a drawing:", error); }      // the line under it says it too
    width = box.clientWidth;
  });
  sized.observe(box);
  return () => { sized.disconnect(); if (shown) shown.end(); };
}

function draw(box, play) {
  let t = play ? -0.5 : 9;             // seconds since they began to join
  const shown = drawing(box, ({ W, H, path, field, limb, skin }) => {
    const body = path("threads-body"), many = Math.round(W / 15), few = Math.max(3, Math.round(W / 118));
    const trunks = [...Array(few)].map((_, k) => ((k + 0.5 + 0.75 * (chance(`trunk${k}`) - 0.5)) / few) * W);
    const list = [...Array(many)].map((_, i) => {
      const c = (what) => chance(`thread${i}${what}`), x = ((i + 0.5 + 0.6 * (c("x") - 0.5)) / many) * W;
      const to = trunks.reduce((a, b) => (Math.abs(b - x) < Math.abs(a - x) ? b : a)), far = Math.min(1, (Math.abs(to - x) * few * 2) / W);
      return { x, to, sway: (c("s") - 0.5) * 9, one: c("o") * 6, joins: 0.34 + 0.44 * far + 0.08 * (c("j") - 0.5), r: 2.2 + 0.7 * c("r"), late: 0.22 * c("t") };
    });
    return {
      step(dt) { t += dt; },
      paint() {
        const f = field();
        for (const { x, to, sway, one, joins, r, late } of list) {
          const p = clamp((t - late) / 0.95, 0, 1), go = 1 - (1 - p) ** 3 * Math.cos(p * 2);
          limb(f, [...Array(19)].map((_, i) => {
            const y = -8 + ((H + 16) * i) / 18, d = clamp(y / H, 0, 1), own = x + sway * Math.sin(d * 3.1 + one);
            return { x: mix(own, to + 5 * Math.sin(d * 3.4 + to), smooth(d / joins) ** 1.25 * go), y, r: r + 4.2 * go * smooth((d - joins * 0.8) / 0.4) };
          }), 5);
        }
        body.setAttribute("d", skin(f));
      },
      busy: () => t < JOINED,
    };
  });
  if (play) shown.wake();
  return shown;
}
