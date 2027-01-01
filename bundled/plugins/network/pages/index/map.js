// The drawing on the Network page: every computer, and a straight line between two that are connected. A computer is drawn
// once, however many Second Brains (nodes) run on it: its screen shows one at a time, with arrows to the others, and its
// lines are those of all of them. A number on a line is how many plugins one uses from the other, and pressing it lists
// them. The bright screen is the node this page comes from. One that is away has a dark screen, and its line is dotted.
//
//   const map = network(box, choose);     // choose(name): a node was pressed
//   map.show(overview);                   // the plugin's overview, again whenever it changes

const S = "http://www.w3.org/2000/svg";
const FONT = '"Second Brain Display", "JetBrains Mono", monospace';
const NARROW = 480;                      // px: a drawing less wide than this is a phone's
const LIST = 250;                        // px: the list of plugins is this wide (style.css)
const ICON = 792;                        // a computer is drawn in a square of this size, then scaled
const START = { 2: 180, 4: -135, 6: 180 };       // degrees: where on the ring the first computer is, straight up if not said here

const el = (tag, attrs, parent, text) => {
  const made = document.createElementNS(S, tag);
  for (const k in attrs) made.setAttribute(k, attrs[k]);
  parent?.append(made);
  if (text != null) made.textContent = text;
  return made;
};
const pen = document.createElement("canvas").getContext("2d");
const wide = (text) => { pen.font = `100px ${FONT}`; return pen.measureText(text).width / 100; };      // at 1px

// A button in the drawing. id: what it is, so that it has the focus again when the drawing is made anew.
function press(made, id, label, run) {
  for (const [k, v] of Object.entries({ role: "button", tabindex: 0, "aria-label": label, "data-id": id })) made.setAttribute(k, v);
  made.addEventListener("click", (e) => { e.stopPropagation(); run(); });
  made.addEventListener("keydown", (e) => {
    if (e.key !== "Enter" && e.key !== " ") return;
    e.preventDefault();
    run();
  });
}

// A name on a screen `room` px wide: as large as fits, in two lines where one would be small.
function named(name, room) {
  const size = (lines) => Math.min(24, room / Math.max(...lines.map(wide)));
  if (size([name]) >= 15) return { lines: [name], size: size([name]) };
  const cuts = [...name].flatMap((c, i) => ("- ".includes(c) && i && i < name.length - 1 ? [[name.slice(0, i + 1).trim(), name.slice(i + 1)]] : []));
  const lines = cuts.reduce((a, b) => (size(b) > size(a) ? b : a), [name]);
  if (size(lines) >= 10) return { lines, size: size(lines) };
  let short = name;
  while (short.length > 1 && wide(`${short}...`) * 10 > room) short = short.slice(0, -1);
  return { lines: [`${short.trimEnd()}...`], size: 10 };
}

// Where n computers lie: on a ring as wide as there is room, and as high as it has to be to keep them apart. On a phone,
// five or more are in two columns under the first, whose lines go down between them.
function ring(n, W) {
  const narrow = W < NARROW, size = (narrow ? [176, 140, 112] : [210, 168, 140])[n < 3 ? 0 : n < 5 ? 1 : 2];
  if (narrow && n > 4) {
    const row = size + 50, side = Math.min(W / 2 - size / 2, size + 12);
    const spots = Array.from({ length: n }, (_, i) => ({ x: W / 2 + (i ? (i % 2 ? -side : side) : 0), y: size / 2 + 2 + Math.ceil(i / 2) * row }));
    return { size, H: spots.at(-1).y + size / 2 + 2, spots };
  }
  const first = narrow && n === 2 ? -90 : START[n] ?? -90;
  const spots = (H) => Array.from({ length: n }, (_, i) => {
    const turn = ((first + (i * 360) / n) * Math.PI) / 180;
    let x = Math.cos(turn), y = Math.sin(turn);
    if (n === 3 || n === 4) { x = Math.abs(x) < 0.01 ? 0 : Math.sign(x); y = y < 0 ? -1 : 1; }       // into the corners
    return { x: W / 2 + x * (W / 2 - size / 2 - 2), y: H / 2 + y * (H / 2 - size / 2 - 2) };
  });
  const apart = (at) => at.every((p, i) => at.every((q, j) => j <= i || Math.max(Math.abs(p.x - q.x), Math.abs(p.y - q.y)) >= size + (narrow ? 20 : 48)));
  let H = size + 8;
  if (n > 1 && (n > 2 || narrow)) for (H = 2 * size + 70; !apart(spots(H)) && H < 2400;) H += 20;
  if (n > 4) H += 60;
  return { size, H, spots: spots(H) };
}

export function network(box, choose) {
  let data = null, ready = false, W = 0;
  let open = "";                         // the line whose plugins are listed
  const turned = new Map();              // a computer with several nodes -> the one the person turned to

  // The computers, each with its nodes, this one's first: [{id, nodes: [{name, me, away, known}]}]. A node that has not
  // said which computer it is on has one to itself.
  function computers() {
    const found = new Map(), all = [{ name: data.name, computer: data.computer, connected: true, me: true }, ...data.nodes];
    for (const n of all) {
      const id = n.computer ? `on ${n.computer}` : `as ${n.name}`;
      if (!found.has(id)) found.set(id, []);
      found.get(id).push({ name: n.name, me: Boolean(n.me), away: !n.connected, known: Boolean(n.known) });
    }
    return [...found].map(([id, nodes]) => ({ id, nodes: nodes.sort((a, b) => a.away - b.away) }));
  }

  // One line for two computers, whichever of their nodes are connected: [{id, ends, on, uses}]. Nodes of one computer have none.
  function lines(all) {
    const of = (name) => all.findIndex((c) => c.nodes.some((n) => n.name === name)), found = new Map();
    const line = (a, b) => {
      const ends = [of(a), of(b)].sort((p, q) => p - q), id = ends.map((i) => all[i].id).join("\n");
      if (!found.has(id)) found.set(id, { id, ends, on: false, uses: [] });
      return ends[0] === ends[1] ? null : found.get(id);
    };
    for (const n of data.nodes) if (n.known && !n.connected) line(data.name, n.name);
    for (const [a, b] of data.links) { const l = line(a, b); if (l) l.on = true; }
    for (const u of data.uses) line(u.by, u.node)?.uses.push(u);
    return [...found.values()].filter((l) => l.ends[0] !== l.ends[1]);
  }

  function draw() {
    if (!data || !ready || !W) return;
    const all = computers(), wired = lines(all), { size, H, spots } = ring(all.length, W);
    const focus = box.contains(document.activeElement) ? document.activeElement.dataset.id : "";
    const svg = el("svg", { width: W, height: H }), under = el("g", {}, svg), over = el("g", {}, svg), numbers = el("g", {}, svg);
    const ends = [];                     // [element, the computers it is between]
    if (!wired.some((l) => l.id === open && l.uses.length)) open = "";

    const taken = [];                    // where numbers are
    let list = null;
    for (const l of wired) {
      const [p, q] = l.ends.map((i) => spots[i]), way = { x1: p.x, y1: p.y, x2: q.x, y2: q.y }, cut = l.on ? "" : " cut";
      const g = el("g", {}, under);
      ends.push([g, l.ends]);
      el("line", { class: `net-line${cut}`, ...way }, g);
      if (!l.uses.length) continue;
      const toggle = () => { open = open === l.id ? "" : l.id; draw(); };
      el("line", { class: "net-reach", ...way }, g).addEventListener("click", (e) => { e.stopPropagation(); toggle(); });
      // The number is in the middle, or beside it where another number or a computer is.
      const bad = (at) => spots.reduce((s, c) => s + Math.max(0, size / 2 + 24 - Math.max(Math.abs(at.x - c.x), Math.abs(at.y - c.y))), 0)
        + taken.reduce((s, c) => s + 2 * Math.max(0, 38 - Math.hypot(at.x - c.x, at.y - c.y)), 0);
      const at = [0.5, 0.44, 0.56, 0.38, 0.62, 0.32, 0.68].map((t) => ({ x: p.x + (q.x - p.x) * t, y: p.y + (q.y - p.y) * t }))
        .reduce((a, b) => (bad(b) < bad(a) ? b : a));
      taken.push(at);
      const number = el("g", { class: `net-number${cut}${open === l.id ? " open" : ""}`, "aria-expanded": open === l.id }, numbers);
      ends.push([number, l.ends]);
      el("circle", { class: "net-reach", cx: at.x, cy: at.y, r: 9 }, number);
      el("circle", { cx: at.x, cy: at.y, r: 15 }, number);
      el("text", { x: at.x, y: at.y + 4.5 }, number, l.uses.length);
      press(number, l.id, `${l.uses.length} shared plugin${l.uses.length === 1 ? "" : "s"}`, toggle);
      if (open === l.id) list = { at, uses: l.uses };
    }
    all.forEach((c, i) => computer(over, c, spots[i], size, (on) => ends.forEach(([g, of]) => g.classList.toggle("dim", on && !of.includes(i)))));
    box.replaceChildren(svg, ...(list ? [listed(list)] : []));
    if (focus) [...box.querySelectorAll("[data-id]")].find((e) => e.dataset.id === focus)?.focus({ preventScroll: true });
  }

  // look(on): the pointer is over it, or no longer: only its own lines stay bright.
  function computer(into, c, at, size, look) {
    const i = Math.max(0, c.nodes.findIndex((n) => n.name === turned.get(c.id))), n = c.nodes[i], several = c.nodes.length > 1;
    const k = size / ICON, left = at.x - size / 2, top = at.y - size / 2;
    const g = el("g", { class: `net-computer${n.me ? " me" : ""}${n.away ? " away" : ""}` }, into);
    g.addEventListener("mouseenter", () => look(true));
    g.addEventListener("mouseleave", () => look(false));
    const node = el("g", { class: n.known ? "net-node known" : "net-node" }, g), art = el("g", { transform: `translate(${left} ${top}) scale(${k})` }, node);
    el("path", { class: "net-case", d: "M60 12H732A48 48 0 0 1 780 60V552A36 36 0 0 1 744 588H48A36 36 0 0 1 12 552V60A48 48 0 0 1 60 12Z" }, art);
    el("path", { class: "net-case", d: "M48 588H744A36 36 0 0 1 780 624V732A48 48 0 0 1 732 780H60A48 48 0 0 1 12 732V624A36 36 0 0 1 48 588Z" }, art);
    el("rect", { class: "net-screen", x: 66, y: 66, width: 660, height: 468, rx: 24 }, art);
    el("path", { class: "net-thin", d: "M66 414V90A24 24 0 0 1 90 66H702A24 24 0 0 1 726 90V138M726 210V234M726 270V510A24 24 0 0 1 702 534H90A24 24 0 0 1 66 510V462" }, art);
    el("rect", { class: "net-thin", x: 102, y: 666, width: 384, height: 36, rx: 18 }, art);
    el("circle", { class: "net-light", cx: 660, cy: 684, r: 30 }, art);
    const { lines: words, size: high } = named(n.name, 660 * k - 22);
    const mid = top + 300 * k - (several ? size * 0.05 : 0) - (n.away ? 7 : 0);
    words.forEach((w, j) => el("text", { class: "net-name", x: at.x, y: mid + (j - (words.length - 1) / 2) * high * 1.08 + high * 0.34, "font-size": high }, node, w));
    if (n.away) el("text", { class: "net-small", x: at.x, y: mid + high * words.length * 0.55 + 12 }, node, "away");
    if (n.known) press(node, `open ${n.name}`, n.name, () => choose(n.name));
    if (!several) return;
    const y = top + 478 * k;
    el("text", { class: "net-small", x: at.x, y: y + 4 }, g, `${i + 1} of ${c.nodes.length}`);
    for (const way of [-1, 1]) {
      const x = at.x + way * 36, arrow = el("g", { class: "net-turn" }, g);
      el("rect", { x: x - 15, y: y - 18, width: 30, height: 32 }, arrow);
      el("path", { d: `M${x - way * 2} ${y - 5}L${x + way * 3} ${y}L${x - way * 2} ${y + 5}` }, arrow);
      press(arrow, `turn ${way} ${c.id}`, way < 0 ? "The one before" : "The next one", () => {
        turned.set(c.id, c.nodes[(i + way + c.nodes.length) % c.nodes.length].name);
        draw();
      });
    }
  }

  // The plugins used over a line, under its number.
  function listed({ at, uses }) {
    const made = document.createElement("div"), ways = new Map();
    made.className = "net-list";
    made.addEventListener("click", (e) => e.stopPropagation());
    for (const u of uses) {
      const words = `Run on ${u.node}, used by ${u.by}`;
      ways.set(words, [...(ways.get(words) || []), u.runs ? u.plugin : `${u.plugin} (not running)`]);
    }
    for (const [words, names] of ways) {
      const p = document.createElement("p"), ul = document.createElement("ul");
      p.textContent = words;
      for (const name of names.sort()) ul.append(Object.assign(document.createElement("li"), { textContent: name }));
      made.append(p, ul);
    }
    made.style.left = `${Math.max(0, Math.min(W - LIST, at.x - LIST / 2))}px`;
    made.style.top = `${at.y + 24}px`;
    return made;
  }

  const shut = () => { if (open) { open = ""; draw(); } };
  const key = (e) => { if (e.key === "Escape" && open) { e.preventDefault(); shut(); } };
  document.addEventListener("click", shut);
  document.addEventListener("keydown", key);
  const sizes = new ResizeObserver(() => {
    if (box.clientWidth === W) return;
    W = box.clientWidth;
    requestAnimationFrame(draw);         // not in here: a drawing changes the height of what is watched
  });
  sizes.observe(box);
  document.fonts.load(`18px ${FONT}`).catch(() => {}).then(() => { ready = true; draw(); });      // measured only once it is there
  return {
    show(next) {
      if (JSON.stringify(next) === JSON.stringify(data)) return;
      data = next;
      draw();
    },
    end() {
      sizes.disconnect();
      document.removeEventListener("click", shut);
      document.removeEventListener("keydown", key);
    },
  };
}
