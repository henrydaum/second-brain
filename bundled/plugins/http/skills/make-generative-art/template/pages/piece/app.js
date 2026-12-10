// A generative piece. One seed decides everything, and the seed is in the page's address (?seed=42), so every
// picture has a link and comes back exactly. Replace PIECE (its name, size, background and draw) and keep the rest.

const PALETTES = [
  ["#264653", "#2a9d8f", "#e9c46a", "#f4a261", "#e76f51"],
  ["#0b132b", "#1c2541", "#3a506b", "#5bc0be", "#6fffe9"],
  ["#3d405b", "#81b29a", "#f2cc8f", "#e07a5f", "#f4f1de"],
  ["#2b2d42", "#8d99ae", "#edf2f4", "#ef233c", "#d90429"],
];

const PIECE = {
  name: "flow-field",            // saved pictures are art/<name>-<seed>.png
  width: 1000,                   // the drawing's own units: the same seed draws the same picture at any window size
  height: 1000,
  background: "#f4f1ea",

  // A generator: draw a little, yield, draw more. The page runs it a few milliseconds per frame, so it stays
  // responsive and the picture builds up. Take every random choice from R, never Math.random.
  *draw(ctx, w, h, R) {
    const palette = R.pick(PALETTES);
    const scale = R.range(0.0012, 0.004);            // the size of the swirls
    const turn = R.range(1, 4) * Math.PI;            // how far the noise turns a line
    ctx.lineWidth = R.range(0.6, 1.6);
    ctx.globalAlpha = 0.35;
    for (let i = 0; i < 4000; i++) {
      let x = R.range(0, w), y = R.range(0, h);
      ctx.strokeStyle = R.pick(palette);
      ctx.beginPath();
      ctx.moveTo(x, y);
      for (let s = 0; s < 150; s++) {
        const a = R.noise(x * scale, y * scale) * turn;
        x += Math.cos(a) * 2;
        y += Math.sin(a) * 2;
        if (x < 0 || x > w || y < 0 || y > h) break;
        ctx.lineTo(x, y);
      }
      ctx.stroke();
      if (i % 40 === 0) yield;
    }
  },
};

// --- seeded randomness ------------------------------------------------------------------------------------------

function mulberry32(a) {
  return function () {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// noise(x, y): smooth 2D gradient noise, about -1 to 1, changing over a distance of about 1.
function makeNoise(next) {
  const perm = [...Array(256).keys()];
  for (let i = 255; i > 0; i--) {
    const j = Math.floor(next() * (i + 1));
    [perm[i], perm[j]] = [perm[j], perm[i]];
  }
  const p = new Uint8Array(512).map((_, i) => perm[i & 255]);
  const fade = (t) => t * t * t * (t * (t * 6 - 15) + 10);
  const lerp = (t, a, b) => a + t * (b - a);
  const grad = (h, x, y) => ((h & 1) ? -x : x) + ((h & 2) ? -y : y);
  return function noise(x, y) {
    const X = Math.floor(x) & 255, Y = Math.floor(y) & 255;
    x -= Math.floor(x);
    y -= Math.floor(y);
    const u = fade(x), v = fade(y), a = p[X] + Y, b = p[X + 1] + Y;
    return lerp(v, lerp(u, grad(p[a], x, y), grad(p[b], x - 1, y)),
                   lerp(u, grad(p[a + 1], x, y - 1), grad(p[b + 1], x - 1, y - 1)));
  };
}

function makeRandom(seed) {
  const next = mulberry32(seed);
  return {
    random: next,                                           // 0 to 1
    range: (a, b) => a + (b - a) * next(),                  // a to b
    int: (a, b) => Math.floor(a + (b - a + 1) * next()),    // a to b, both included
    pick: (list) => list[Math.floor(next() * list.length)],
    chance: (p) => next() < p,
    gauss: () => Math.sqrt(-2 * Math.log(1 - next())) * Math.cos(2 * Math.PI * next()),
    noise: makeNoise(next),
  };
}

// --- the page ---------------------------------------------------------------------------------------------------

const canvas = document.getElementById("art");
const ctx = canvas.getContext("2d");
const stage = document.getElementById("stage");
const status = document.getElementById("status");
let seed = 1;
let run = 0;

function seedIn(search) {
  const s = new URLSearchParams(search).get("seed");
  return s !== null && /^\d{1,9}$/.test(s) ? Number(s) : null;
}

function render() {
  const mine = ++run;
  const box = stage.getBoundingClientRect();
  const fit = Math.max(0.05, Math.min((box.width - 32) / PIECE.width, (box.height - 32) / PIECE.height));
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(PIECE.width * fit * dpr);
  canvas.height = Math.round(PIECE.height * fit * dpr);
  canvas.style.width = `${Math.round(PIECE.width * fit)}px`;
  canvas.style.height = `${Math.round(PIECE.height * fit)}px`;
  ctx.setTransform(fit * dpr, 0, 0, fit * dpr, 0, 0);
  ctx.globalAlpha = 1;
  ctx.fillStyle = PIECE.background;
  ctx.fillRect(0, 0, PIECE.width, PIECE.height);
  document.getElementById("seed").textContent = `seed ${seed}`;
  const steps = PIECE.draw(ctx, PIECE.width, PIECE.height, makeRandom(seed));
  status.textContent = "drawing";
  const frame = () => {
    if (mine !== run) return;                  // a newer seed or size started: drop this one
    const until = performance.now() + 12;
    while (performance.now() < until) {
      if (steps.next().done) {
        status.textContent = "";
        return;
      }
    }
    requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);
}

function go(next) {
  seed = ((next % 1e9) + 1e9) % 1e9;
  sb.go(`?seed=${seed}`);
  render();
}

async function save() {
  const button = document.getElementById("save");
  button.disabled = true;
  try {
    const path = await sb.call("save", { name: `${PIECE.name}-${seed}`, png: canvas.toDataURL("image/png") });
    status.textContent = `saved ${path}`;
  } catch (e) {
    status.textContent = `not saved: ${e.message}`;
  } finally {
    button.disabled = false;
  }
}

const context = await sb.ready();
const given = seedIn(context.url.search);
seed = given ?? Math.floor(Math.random() * 1e6);
if (given === null) sb.go(`?seed=${seed}`, { replace: true });
sb.on("address", ({ search }) => {
  const s = seedIn(search);
  if (s !== null && s !== seed) {
    seed = s;
    render();
  }
});
document.getElementById("prev").onclick = () => go(seed - 1);
document.getElementById("next").onclick = () => go(seed + 1);
document.getElementById("random").onclick = () => go(Math.floor(Math.random() * 1e6));
document.getElementById("save").onclick = save;
document.addEventListener("keydown", (e) => {
  if (e.target.closest("input, textarea") || e.ctrlKey || e.metaKey || e.altKey) return;
  if (e.key === "ArrowLeft") go(seed - 1);
  else if (e.key === "ArrowRight") go(seed + 1);
  else if (e.key === "r") go(Math.floor(Math.random() * 1e6));
  else if (e.key === "s") save();
});
let resizing;
new ResizeObserver(() => {
  clearTimeout(resizing);
  resizing = setTimeout(render, 150);
}).observe(stage);
