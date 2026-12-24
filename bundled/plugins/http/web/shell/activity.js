// The line at the foot of Home: Second Brain's activity, as an oscilloscope draws it. A beam goes along the line and
// starts again at the left, and whatever happens gives it a push, so it swings and comes to rest. It says that something
// is happening and nothing more, so it has no numbers, names or scale. At rest there is a small push every two seconds:
// the http plugin looking whether the web app's files changed.
//
// How much happened comes from the http plugin (activity), only while the line can be seen: off the screen, under a page
// or in a tab behind another nothing is asked, sent or drawn. For a person who asked for less motion it stays flat.

import { STEP, at, spring, still } from "/kit/v1/shapes.js";
import * as streams from "./streams.js";

const SPEED = 110;                     // px a second
const SWING = 36, REST = 0.12;         // how fast it swings (radians a second), how soon it stops
const PUSH = 260;                      // what one thing does; more at once do more, but not as many times more
const GAP = 22;                        // px ahead of the beam that are clear
const AGAIN = 3000;                    // ms until it is asked for again, once their stream ended

// Draws it in box. Returns a function that ends it.
export function activity(box) {
  const canvas = document.createElement("canvas"), pen = canvas.getContext("2d");
  canvas.setAttribute("aria-hidden", "true");
  box.replaceChildren(canvas);
  let W = 0, H = 0, drawn = new Float32Array(0), beam = 0, picture = 0, last = 0, onScreen = false, seen = false, ended = false, member = "", opening = 0, timer = 0;
  const line = at();

  function size() {
    const w = Math.round(box.clientWidth), h = Math.round(box.clientHeight), dense = devicePixelRatio || 1;
    if (!w || (w === W && h === H)) return;
    [W, H, drawn, beam] = [w, h, new Float32Array(w), 0];
    canvas.width = w * dense;
    canvas.height = h * dense;
    pen.setTransform(dense, 0, 0, dense, 0, 0);
    paint();
  }
  function go(dt) {
    const n = Math.max(1, Math.ceil(dt / (STEP / 2)));
    for (let i = 0; i < n; i++) {
      spring(line, 0, SWING, REST, dt / n);
      const was = Math.floor(beam);
      beam = (beam + (SPEED * dt) / n) % W;
      const now = Math.floor(beam), most = H * 0.42;
      for (let x = was; x !== now; x = (x + 1) % W) drawn[(x + 1) % W] = most * Math.tanh(line.x / most);
    }
  }
  function paint() {
    const middle = H / 2, head = Math.floor(beam);
    pen.clearRect(0, 0, W, H);
    pen.strokeStyle = pen.fillStyle = getComputedStyle(box).color;
    pen.lineWidth = 1.75;
    pen.lineJoin = "round";
    pen.beginPath();
    for (const [from, to] of [[0, head], [head + GAP, W - 1]]) {
      for (let x = from; x <= to; x++) pen[x === from ? "moveTo" : "lineTo"](x, middle - drawn[x]);
    }
    pen.stroke();
    pen.beginPath();
    pen.arc(beam, middle - drawn[head], 3, 0, 7);
    pen.fill();
  }
  function frame(now) {
    go(Math.min(0.05, last ? (now - last) / 1000 : 1 / 60));
    last = now;
    paint();
    picture = seen ? requestAnimationFrame(frame) : 0;
  }

  async function listen() {
    const mine = ++opening;
    const over = () => { if (mine === opening) { member = ""; clearTimeout(timer); timer = setTimeout(() => seen && listen(), AGAIN); } };
    try {
      const got = await streams.open("http", "activity", {}, { items: (list) => list.forEach((n) => { line.v += PUSH * Math.sqrt(n) * (line.v < 0 ? -1 : 1); }), end: over });
      if (mine === opening && seen) member = got;
      else streams.close(got);                               // out of sight again while it opened
    } catch { over(); }
  }
  function look() {
    const now = onScreen && !document.hidden && !document.body.classList.contains("paged") && !still.matches && !ended;
    if (now === seen) return;
    seen = now;
    if (seen) {
      last = 0;
      if (!picture) picture = requestAnimationFrame(frame);
      listen();
    } else {
      opening++;
      clearTimeout(timer);
      if (member) streams.close(member);
      member = "";
    }
  }
  const sized = new ResizeObserver(size), watched = new IntersectionObserver((entries) => { onScreen = entries.at(-1).isIntersecting; look(); });
  const covered = new MutationObserver(look);                // Home stays laid out under a page (body.paged)
  sized.observe(box);
  watched.observe(box);
  covered.observe(document.body, { attributes: true, attributeFilter: ["class"] });
  document.addEventListener("visibilitychange", look);
  still.addEventListener("change", look);
  size();
  return () => {
    ended = true;
    look();
    cancelAnimationFrame(picture);
    sized.disconnect();
    watched.disconnect();
    covered.disconnect();
    document.removeEventListener("visibilitychange", look);
    still.removeEventListener("change", look);
  };
}
