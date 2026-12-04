// A conversation as the page draws it: its transcript read and followed live (useConversation), its messages
// (Messages) and the box the person writes in (Composer). The centre column and a task in the right panel both
// use these. The person's words are rounded bubbles; the agent's are plain text on the page; the rest (a task
// started, a report, a summary line) is one quiet line of mono text. While the agent works, one line at the foot of
// its answer says what it is doing (Activity): thinking, writing, working (with the tools it runs) or waiting.
//
// A file the agent shows, ![what it is](path) on a line of its own, is drawn there (Shown): the first in an answer as
// a preview, by the kit's file.js reading through the viewer plugin; any more as one line each, so an answer stays
// calm. The person's pictures show small in their message.

import { html, useState, useEffect, useRef, useLayoutEffect, useCallback, Icon, icons } from "/kit/v1/ui.js";
import { Markdown } from "/kit/v1/markdown.js";
import { FileView, useFile, useFileUrl } from "/kit/v1/file.js";

icons.mic = ["M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3Z", "M19 10v2a7 7 0 0 1-14 0v-2", "M12 19v3"];
icons.shield = ["M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 1-.67-.01C7.5 20.5 4 18 4 13V6a1 1 0 0 1 1-1c2 0 4.5-1.2 6.24-2.72a1.17 1.17 0 0 1 1.52 0C14.51 3.81 17 5 19 5a1 1 0 0 1 1 1z", "m9 12 2 2 4-4"];
icons.stop = ["M7 7h10v10H7z"];
icons["arrow-down"] = ["M12 5v14", "m19 12-7 7-7-7"];

const PAGE = 150;                        // nodes read from a chat's end at first, and more each time
const MOST = 500;                        // nodes one read gives at most; older ones come a page at a time
const PART = 2 * 1024 * 1024;            // bytes of an attachment sent in one call
const LINGER = 1200;                     // ms a tool stays named after it starts, so a quick one is seen too
const ELAPSED = 3;                       // seconds before the activity line says how long it has been

// --- small helpers --------------------------------------------------------------------------------------

// Read a page member that yields, item by item, until the returned function is called. onEnd(error) when it ends
// by itself (null for a clean end).
export function listen(name, args, onItem, onEnd) {
  const it = sb.stream(name, args);
  let open = true;
  (async () => {
    try {
      for (;;) {
        const r = await it.next();
        if (r.done || !open) break;
        onItem(r.value);
      }
      if (open && onEnd) onEnd(null);
    } catch (e) {
      if (open && onEnd) onEnd(e);
    }
  })();
  return () => { open = false; it.return(); };
}

const viewerAt = (path) => "/viewer/view?path=" + encodeURIComponent(path);
export const viewFile = (path) => sb.panel(viewerAt(path));
export const openFolder = (folder) => sb.panel("/explorer/browse?path=" + encodeURIComponent(folder));

const pad = (n) => String(n).padStart(2, "0");
const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

// 14:02 today; 3 Dec 14:02 another day; 3 Dec 2025 14:02 another year.
export function clock(ts) {
  const d = new Date(ts * 1000), now = new Date();
  const time = `${pad(d.getHours())}:${pad(d.getMinutes())}`;
  if (d.toDateString() === now.toDateString()) return time;
  return `${d.getDate()} ${MONTHS[d.getMonth()]}${d.getFullYear() === now.getFullYear() ? "" : " " + d.getFullYear()} ${time}`;
}

// now, 5m, 3h, 2d, 3 Dec: how long ago.
export function ago(ts) {
  const s = Date.now() / 1000 - ts;
  if (s < 60) return "now";
  if (s < 3600) return `${Math.floor(s / 60)}m`;
  if (s < 86400) return `${Math.floor(s / 3600)}h`;
  if (s < 7 * 86400) return `${Math.floor(s / 86400)}d`;
  const d = new Date(ts * 1000);
  return `${d.getDate()} ${MONTHS[d.getMonth()]}`;
}

// The full path of a file the chat knows that 'written' names (a path as the agent wrote it, or its end), or "".
function known(files, written) {
  const want = String(written || "").trim().replace(/\\/g, "/").replace(/^\.\//, "").toLowerCase();
  if (!want || want.length > 300 || /[\n\r\t]/.test(want)) return "";
  for (const f of files || []) {
    const p = f.path.replace(/\\/g, "/").toLowerCase();
    if (p === want || p.endsWith("/" + want)) return f.path;
  }
  return "";
}

// A link's target as a file's path when it names one (relative, C:\..., file:///...), else null: a web address,
// an anchor or a page's address ("/explorer"), unless that is a file the chat knows.
function linkedPath(href, files) {
  let path = String(href || "");
  try { path = decodeURI(path); } catch { /* left as written */ }
  if (/^file:\/\//i.test(path)) return path.replace(/^file:\/\/(localhost)?/i, "").replace(/^\/(?=[a-z]:)/i, "");
  if (/^[a-z]:[\\/]/i.test(path)) return path;
  if (/^[a-z][a-z0-9+.-]*:/i.test(path) || path.startsWith("#")) return null;
  if (path.startsWith("/")) return known(files, path) ? path : null;
  return path;
}

// The viewer plugin's reading members, through this plugin's (view_describe, view_text, view_file), for file.js.
const VIEWER = { call: (name, args) => sb.call(`view_${name}`, args), url: (path) => sb.url("view_file", { path }) };

// A line that is only a file shown: ![what it is](path), with <path> or a "title" allowed.
const SHOWN = /^ {0,3}!\[([^\]\n]*)\]\(\s*<?([^()<>\n]+?)>?(?:\s+"[^"\n]*")?\s*\)\s*$/;
const FENCE = /^ {0,3}(`{3,}|~{3,})/;

// An answer's text cut at the lines that are only a file shown: [{text}] and [{shown: {alt, src}}], in order. A line
// inside a fenced block of code is never one.
function pieces(text) {
  const out = [];
  let fence = "", run = [];
  const flush = () => {
    if (run.join("").trim()) out.push({ text: run.join("\n") });
    run = [];
  };
  for (const line of String(text).split("\n")) {
    const f = line.match(FENCE);
    const m = !fence && !f && line.match(SHOWN);
    if (m) { flush(); out.push({ shown: { alt: m[1].trim(), src: m[2].trim() } }); continue; }
    if (fence) { if (f && f[1][0] === fence[0] && f[1].length >= fence.length) fence = ""; } else if (f) fence = f[1];
    run.push(line);
  }
  flush();
  return out;
}

// --- reading a conversation -------------------------------------------------------------------------------

// A chat's transcript, read again whenever something lands in it, and what the model does now.
// {data, items, more, live, writing, recent, error, sent, setSent, loadEarlier, reload, count}: live is the words
// it is writing (shown until a read has them), writing whether words are coming now, recent the tool it last
// started ({label, at}), sent that the person's words went and no turn has picked them up yet.
export function useConversation(id, { onGone } = {}) {
  const [data, setData] = useState(null);
  const [older, setOlder] = useState({ items: [], before: "" });   // pages read past the newest MOST nodes
  const [count, setCount] = useState(PAGE);
  const [live, setLive] = useState("");
  const [writing, setWriting] = useState(false);
  const [recent, setRecent] = useState(null);
  const [error, setError] = useState(null);
  const [sent, setSent] = useState(false);
  const seq = useRef(0), heldFrom = useRef(0), words = useRef(""), held = useRef(""), soon = useRef(0);
  const countRef = useRef(PAGE);
  const gone = useRef(onGone);
  gone.current = onGone;

  const load = useCallback(() => {
    const mine = ++seq.current;
    return sb.call("transcript", { conversation: id, count: countRef.current }).then((d) => {
      if (mine !== seq.current) return;                          // a newer read is coming
      setData(d);
      setError(null);
      if (mine >= heldFrom.current && held.current) {
        held.current = "";
        setLive(words.current);
      }
      if (d.running) setSent(false);
    }, (e) => {
      if (mine !== seq.current) return;
      if (e.code === "not_found" && gone.current) gone.current();
      else setError(e);
    });
  }, [id]);

  useEffect(() => {
    setData(null); setOlder({ items: [], before: "" }); setLive(""); setError(null); setSent(false);
    setWriting(false); setRecent(null);
    words.current = ""; held.current = ""; countRef.current = PAGE; setCount(PAGE);
    load();
    let alive = true, stop = null;
    const later = () => { clearTimeout(soon.current); soon.current = setTimeout(load, 60); };
    const onItem = (item) => {
      if (item.type === "ready") load();
      else if (item.type === "changed") {
        if (item.kind === "deleted") { if (gone.current) gone.current(); return; }
        if (item.kind === "ModelSaid") {                         // the words landed: shown until the read that has them
          setWriting(false);
          held.current += words.current;
          words.current = "";
          heldFrom.current = seq.current + 1;
          setLive(held.current);
          load();
        } else later();
      } else if (item.type === "text") {
        words.current += item.delta;
        setWriting(true);
        setRecent(null);                                         // the tools it ran are done: it writes again
        setLive(held.current + words.current);
      } else if (item.type === "tool") {
        setWriting(false);
        setRecent({ label: item.label, at: Date.now() });
      } else if (item.type === "done") {                         // a turn ended: whatever was sent is answered,
        words.current = "";                                      // even if no read saw it running
        setWriting(false);
        setRecent(null);
        setSent(false);
        load();
      }
    };
    const open = () => {
      stop = listen("follow", { conversation: id }, onItem, () => {
        if (alive) setTimeout(() => { if (alive) { open(); load(); } }, 1000);
      });
    };
    open();
    return () => { alive = false; if (stop) stop(); clearTimeout(soon.current); };
  }, [id, load]);

  const loadEarlier = useCallback(async () => {
    if (countRef.current < MOST) {
      countRef.current = Math.min(MOST, countRef.current + PAGE);
      setCount(countRef.current);
      return load();
    }
    const before = older.before || (data && data.before);
    if (!before) return undefined;
    const page = await sb.call("transcript", { conversation: id, before, count: MOST });
    setOlder((o) => ({ items: [...page.items, ...o.items], before: page.more ? page.before : "" }));
    return undefined;
  }, [id, load, older, data]);

  const items = data ? [...older.items.filter((i) => !data.items.some((j) => j.id === i.id)), ...data.items] : [];
  const more = data ? (older.items.length ? Boolean(older.before) : data.more) : false;
  return { data, items, more, live, writing, recent, error, sent, setSent, loadEarlier, reload: load, count };
}

// The person's taste in how the page behaves (the plugin's settings): {after_sending: "top" or "follow", enter_sends},
// read once for every column, and again when the page is looked at after a while (a setting may have changed).
const PREFS = { after_sending: "top", enter_sends: true };
let prefsRead = null;
const prefsHeard = new Set();
function readPrefs() {
  prefsRead = sb.call("prefs").then((p) => { Object.assign(PREFS, p); for (const f of prefsHeard) f({ ...PREFS }); }, () => {});
  return prefsRead;
}
document.addEventListener("visibilitychange", () => { if (!document.hidden) readPrefs(); });
export function usePrefs() {
  const [prefs, set] = useState({ ...PREFS });
  useEffect(() => {
    prefsHeard.add(set);
    if (!prefsRead) readPrefs(); else set({ ...PREFS });
    return () => prefsHeard.delete(set);
  }, []);
  return prefs;
}

const still = () => matchMedia("(prefers-reduced-motion: reduce)").matches;

// How a column of messages scrolls. While the person is at its end it stays there as things land and grow. Scrolled
// up, it stays where they left it, and Latest offers the way back (saying so when something new came meanwhile).
// When they send something (sent()), it goes as they like it (after: the after_sending setting): "top" takes their
// message up near the top of the column and keeps still while the answer is written under it, room being made below
// so there is somewhere to go (scrolled to the end by hand, it follows again); "follow" keeps it at its end.
// scroller: the element that scrolls (its top padding is the gap left above a message taken up); key: the chat (a new
// one starts at its end); last: what changes when something lands at the end.
// {away, missed, onScroll, jump, sent}.
export function useEnd(scroller, key, last, after = "top") {
  const atEnd = useRef(true);             // the column follows its end
  const lastTop = useRef(0);
  const ours = useRef(null);              // the top a scroll of ours is gliding to: its scroll events aren't the person's
  const oursLate = useRef(0);
  const waiting = useRef(null);           // after sent(), "top": {after: the person's last message then}, until the new one shows
  const held = useRef(null);              // the person's message taken up near the top, the room under it made for it
  const room = useRef(0);
  const [away, setAway] = useState(false);
  const [missed, setMissed] = useState(false);

  const glide = (el, top) => {
    if (still()) { el.scrollTo({ top, behavior: "instant" }); return; }
    ours.current = Math.max(0, Math.min(top, el.scrollHeight - el.clientHeight));
    clearTimeout(oursLate.current);                                // cut short (the person scrolled): theirs again
    oursLate.current = setTimeout(() => { ours.current = null; }, 900);
    el.scrollTo({ top, behavior: "smooth" });
  };
  const toEnd = (el) => el.scrollTo({ top: el.scrollHeight, behavior: "instant" });
  const measure = (el) => {
    const end = el.scrollHeight - el.scrollTop - el.clientHeight < 80;
    setAway(!end);
    if (end) setMissed(false);
    return end;
  };
  const setRoom = (el, px) => {
    if (Math.abs(px - room.current) <= 1) return;
    room.current = px;
    el.style.setProperty("--room", `${px}px`);
  };
  // The room under the held message: enough to scroll it to the top whatever is under it; where that top is.
  const fit = (el) => {
    const msg = held.current;
    if (!msg || !msg.isConnected) { held.current = null; setRoom(el, 0); return null; }
    const gap = parseFloat(getComputedStyle(el).paddingTop) || 0;
    const top = msg.getBoundingClientRect().top - el.getBoundingClientRect().top + el.scrollTop - gap;
    setRoom(el, Math.max(0, Math.ceil(top + el.clientHeight - (el.scrollHeight - room.current))));
    return top;
  };
  // After sent(): when the person's new message shows, take it up.
  const settle = (el) => {
    if (!waiting.current) return false;
    const mine = [...el.querySelectorAll(".msg.user[data-id]")].pop();
    if (!mine || mine.dataset.id === waiting.current.after) return false;
    waiting.current = null;
    held.current = mine;
    atEnd.current = false;
    const top = fit(el);
    if (top !== null) glide(el, top);
    return true;
  };

  useEffect(() => {
    atEnd.current = true; waiting.current = null; held.current = null; ours.current = null;
    if (scroller.current) setRoom(scroller.current, 0);
    setAway(false); setMissed(false);
  }, [key]);
  useEffect(() => {                                              // what grows later (words, a picture loading)
    const el = scroller.current;
    if (!el || typeof ResizeObserver === "undefined") return undefined;
    const grew = new ResizeObserver(() => {
      if (held.current) fit(el);
      if (atEnd.current) toEnd(el);
      else measure(el);
    });
    for (const child of el.children) grew.observe(child);
    return () => grew.disconnect();
  }, [key, scroller.current && scroller.current.children.length]);
  useEffect(() => {                                              // something landed
    const el = scroller.current;
    if (!el || settle(el)) return;
    if (held.current) fit(el);
    if (atEnd.current) toEnd(el);
    else if (!measure(el)) setMissed(true);
  }, last);
  const onScroll = () => {
    const el = scroller.current;
    const moved = Math.abs(el.scrollTop - lastTop.current) > 1;    // the person scrolled, not the column grew
    lastTop.current = el.scrollTop;
    const end = measure(el);
    if (ours.current !== null) {                                   // ours, gliding: not the person's
      if (Math.abs(el.scrollTop - ours.current) < 2) ours.current = null;
      return;
    }
    if (moved) atEnd.current = end && !(held.current && room.current > 0);   // at the end by hand: it follows again
    else if (!held.current) atEnd.current = atEnd.current || end;
  };
  const jump = () => {
    const el = scroller.current;
    atEnd.current = true;
    held.current = null;
    setAway(false);
    setMissed(false);
    if (el) { setRoom(el, 0); glide(el, el.scrollHeight); }
  };
  const sent = () => {
    const el = scroller.current;
    if (after === "follow" || !el) { atEnd.current = true; held.current = null; if (el) setRoom(el, 0); return; }
    const mine = [...el.querySelectorAll(".msg.user[data-id]")].pop();
    waiting.current = { after: mine ? mine.dataset.id : "" };
    atEnd.current = false;
  };
  return { away, missed, onScroll, jump, sent };
}

// The way back to the end of a column scrolled up (useEnd): a round button with an arrow, and a dot on it once
// something new came below.
export function Latest({ end }) {
  if (!end.away) return null;
  const said = end.missed ? "Back to the latest: something new came" : "Back to the latest";
  return html`<button type="button" class=${`latest${end.missed ? " missed" : ""}`} onClick=${end.jump}
    title=${said} aria-label=${said}><${Icon} name="arrow-down" /></button>`;
}

// --- the messages ----------------------------------------------------------------------------------------

// A chat's items, drawn. tasks: the chat's tasks, for their state beside "Task 3 started" (and, once its turn is
// over, the tasks the chat waits on); onTask(id) opens one; onFiles(turnItem, how): how is "peek" (hovered),
// "leave" or "pin" (clicked); without it a turn's files open under it.
export function Messages({ conv, tasks = [], onTask, onFiles, scroller }) {
  const { data, items, more, live, sent } = conv;
  const box = useRef(null);
  const anchor = useRef(null);
  const files = data ? data.files : [];

  useLayoutEffect(() => {                                        // older items above: keep the reader's place
    const el = scroller && scroller.current;
    if (!el || !anchor.current) return;
    el.scrollTo({ top: anchor.current.top + (el.scrollHeight - anchor.current.height), behavior: "instant" });
    anchor.current = null;
  }, [items.length]);

  useEffect(() => {                                              // a file named in `code` opens in the viewer
    if (!box.current) return;
    for (const code of box.current.querySelectorAll(".agent code:not(pre code)")) {
      const path = known(files, code.textContent);
      code.classList.toggle("file-ref", Boolean(path));
      if (path) code.dataset.path = path;
    }
  });

  const click = (e) => {
    const ref = e.target.closest("code.file-ref");
    if (ref) { e.preventDefault(); viewFile(ref.dataset.path); return; }
    const a = e.target.closest("a[href]");
    if (a && a.getAttribute("href").startsWith("/viewer/view?")) { e.preventDefault(); sb.panel(a.getAttribute("href")); }
  };
  const resolve = (href) => {                                    // a file's path, or null for an address
    const path = linkedPath(href, files);
    return path === null ? null : known(files, path) || path;
  };
  const link = (href) => {
    const path = resolve(href);
    return path === null ? href : viewerAt(path);
  };
  const earlier = async () => {
    const el = scroller && scroller.current;
    if (el) anchor.current = { height: el.scrollHeight, top: el.scrollTop };
    await conv.loadEarlier();
  };

  const running = data && data.running;
  const lastTurn = [...items].reverse().find((i) => i.type === "turn");
  const runningTurn = lastTurn && lastTurn.running ? lastTurn : null;
  const busyTasks = tasks.filter((t) => t.state === "running" && t.asked_by !== "person").length;   // whose answers come here
  const alone = runningTurn ? null                               // the line under no answer of its own:
    : running || sent ? { calling: [] }                          // a turn about to begin (or begun, not yet read)
      : busyTasks ? { tasks: busyTasks } : null;                 // over, with tasks to come back
  const taskOf = (id) => tasks.find((t) => t.task === id);
  const brief = items.find((i) => i.type === "user" && i.from !== "person");   // a task's own brief, folded

  return html`<div class="messages" ref=${box} onClick=${click}>
    ${more ? html`<button type="button" class="earlier" onClick=${earlier}>[ earlier messages ]</button>` : null}
    ${items.map((item) => {
      switch (item.type) {
        case "user": return html`<${UserSaid} key=${item.id} item=${item} folded=${item === brief} />`;
        case "turn": return html`<${Turn} key=${item.id} item=${item} last=${item === lastTurn} conv=${conv}
          live=${item === runningTurn ? live : ""} link=${link} resolve=${resolve} onFiles=${onFiles} />`;
        case "task": {
          const t = taskOf(item.task);
          return html`<button type="button" key=${item.id} class="line task-line" onClick=${() => onTask && onTask(item.task)}>
            <span class="glyph">${"->"}</span> task ${item.number || (t && t.number) || ""} started: <b>${item.title}</b>
            ${t ? html`<span class="state">${stateWord(t)}</span>` : null}
          </button>`;
        }
        case "report": return html`<${Report} key=${item.id} item=${item} onTask=${onTask} link=${link} />`;
        case "task_end": return html`<div key=${item.id} class="line"><span class="glyph">x</span> the agent stopped task ${item.which}${item.reason ? `: ${item.reason}` : ""}</div>`;
        case "compacted": return html`<div key=${item.id} class="line compacted" title="What came before was summarized for the model. You still see all of it.">~~~ summarized for the model ~~~</div>`;
        default: return null;
      }
    })}
    ${alone ? html`<div class="msg agent"><${Activity} calling=${alone.calling || []} tasks=${alone.tasks} conv=${conv} /></div>` : null}
  </div>`;
}

// Markdown's marks taken out of a line of it: **42** and `x` and [text](link) read as 42, x and text.
export const plain = (text) => String(text || "").replace(/\[([^\]]*)\]\([^)]*\)/g, "$1").replace(/[*_`~]+/g, "");

// A task's state in a word or two: working, done, ready (its turn is over, nothing is wrong), stopped (by the person,
// or Second Brain stopped under it), out of steps, failed.
export function stateWord(t) {
  if (t.state === "running") return "working";
  if (t.state === "stopped") return "done";
  return { ready: "ready", "paused by you": "stopped", interrupted: "stopped" }[t.why] || t.why || "ready";
}

// 45s, 1m 23s: how long, as the activity line says it.
const lasted = (s) => (s < 60 ? `${s}s` : `${Math.floor(s / 60)}m ${s % 60}s`);

// What the agent is doing, at the foot of its answer until the turn is over: writing (words are coming), working
// (a tool runs: which, as calling or the one just started says), thinking (the rest: the model is working out what
// to do), or waiting (the turn is over, and tasks it started are still at work: their reports wake it). How long
// it has been doing that shows after a few seconds, but not for writing, which shows itself.
function Activity({ calling, tasks, conv }) {
  const [now, setNow] = useState(Date.now);
  const since = useRef({ key: "", at: 0 });
  useEffect(() => {
    const t = setInterval(() => setNow(Date.now()), 500);
    return () => clearInterval(t);
  }, []);
  const { writing, recent } = conv;
  let phase = "thinking", what = "";
  if (tasks) { phase = "waiting"; what = `on ${tasks} ${tasks === 1 ? "task" : "tasks"}`; }
  else if (calling.length) { phase = "working"; what = calling.length > 2 ? `${calling.slice(0, 2).join(", ")} +${calling.length - 2}` : calling.join(", "); }
  else if (writing) phase = "writing";
  else if (recent && now - recent.at < LINGER) { phase = "working"; what = recent.label; }
  const key = `${phase}:${what}`;
  if (since.current.key !== key) since.current = { key, at: Date.now() };
  const seconds = Math.max(0, Math.floor((now - since.current.at) / 1000));
  const said = phase === "waiting" ? `waiting ${what}` : what ? `${phase} · ${what}` : phase;
  return html`<div class=${`activity ${phase}`} role="status" aria-label=${said}>
    <span class="sb-spinner" aria-hidden="true"></span>
    <span class="doing" aria-hidden="true">${said}</span>
    ${phase !== "writing" && seconds >= ELAPSED ? html`<span class="lasted" aria-hidden="true">${lasted(seconds)}</span>` : null}
  </div>`;
}

function UserSaid({ item, folded }) {
  if (item.from !== "person") {
    return html`<details class="brief" open=${!folded && item.text.length < 400}>
      <summary title=${item.from === "schedule" ? "What the schedule gave it to do" : "What the agent gave it to do"}><span class="brief-who">Context</span>
        <span class="brief-gist">${item.text.split("\n").find((l) => l.trim()) || ""}</span></summary>
      <div class="brief-text">${item.text}</div>
    </details>`;
  }
  return html`<div class="msg user" data-id=${item.id}>
    ${item.attachments.length ? html`<div class="attached">${item.attachments.map((p) => html`<${Attachment} key=${p} path=${p} />`)}</div>` : null}
    ${item.text ? html`<div class="bubble">${item.text}</div>` : null}
  </div>`;
}

function Turn({ item, last, live, conv, link, resolve, onFiles }) {
  const n = item.files.length;
  const [listed, setListed] = useState(false);                   // its files, open under it (no onFiles)
  const files = onFiles
    ? { onMouseEnter: () => onFiles(item, "peek"), onMouseLeave: () => onFiles(item, "leave"),
        onFocus: () => onFiles(item, "peek"), onBlur: () => onFiles(item, "leave"), onClick: () => onFiles(item, "pin") }
    : { onClick: () => setListed(!listed), "aria-expanded": listed };
  const texts = [...item.parts, ...(live ? [{ id: "live", text: live }] : [])];
  let previewed = false;                                         // an answer previews its first file shown
  const blocks = texts.flatMap((t) => pieces(t.text).map((piece, i) => {
    const key = `${t.id}:${i}`;
    const path = piece.shown ? resolve(piece.shown.src) : null;
    if (!piece.shown || path === null) {                         // words, or a picture from the web: Markdown's
      const text = piece.shown ? `![${piece.shown.alt}](${piece.shown.src})` : piece.text;
      return html`<${Markdown} key=${key} class=${t.id === "live" ? "streaming" : undefined} text=${text} link=${link} />`;
    }
    const first = !previewed;
    previewed = true;
    return html`<${Shown} key=${key} path=${path} alt=${piece.shown.alt} preview=${first} />`;
  }));
  return html`<div class=${`msg agent${last ? " last" : ""}`}>
    ${blocks}
    ${item.running ? html`<${Activity} calling=${item.calling} conv=${conv} />` : null}
    ${item.end ? html`<p class="end">-- ${item.end.reason === "cancelled" ? "stopped" : item.end.label + (item.end.detail ? `: ${item.end.detail}` : "")}</p>` : null}
    ${item.running ? null : html`<div class="foot">
      <time title=${new Date(item.at * 1000).toLocaleString()}>${clock(item.at)}</time>
      ${n ? html`<button type="button" class="files-btn" title=${item.files.join("\n")} ...${files}>
        <${Icon} name="file" /> ${n} ${n === 1 ? "file" : "files"}</button>` : null}
    </div>`}
    ${listed && n ? html`<ul class="turn-files">${item.files.map((p) => html`<li key=${p}>
      <button type="button" class="file-name" onClick=${() => viewFile(p)} title=${p}>${p.replace(/^.*[\\/]/, "")}</button>
    </li>`)}</ul>` : null}
  </div>`;
}

// A file the agent showed: a preview of it under its name, with [ open ] for the viewer; or (preview false: not the
// answer's first) one line that opens it.
function Shown({ path, alt, preview }) {
  const name = path.replace(/^.*[\\/]/, "") || path;
  const label = alt && alt !== name ? html`${alt} <span class="muted">${name}</span>` : name;
  if (!preview) {
    return html`<button type="button" class="line shown-line" onClick=${() => viewFile(path)} title=${path}>
      <span class="glyph">[=]</span> ${label}</button>`;
  }
  return html`<figure class="shown">
    <figcaption class="shown-head">
      <span class="shown-name" title=${path}>${label}</span>
      <button type="button" class="text-btn" onClick=${() => viewFile(path)}>[ open ]</button>
    </figcaption>
    <${Preview} path=${path} />
  </figure>`;
}

function Preview({ path }) {
  const { file, error } = useFile(path, VIEWER);
  if (error) return html`<p class="shown-gone">-- ${error.code === "not_found" ? "there is no file here" : error.message}</p>`;
  if (!file) return html`<p class="shown-gone"><span class="sb-spinner" aria-hidden="true"></span></p>`;
  if (file.kind === "folder") {
    return html`<p class="shown-gone">a folder: <button type="button" class="text-btn" onClick=${() => openFolder(file.path)}>[ open in the explorer ]</button></p>`;
  }
  return html`<${FileView} file=${file} source=${VIEWER} short href=${viewerAt} class="shown-body" />`;
}

// A file the person attached: a picture shows small, anything else by its name.
function Attachment({ path }) {
  const { file } = useFile(path, VIEWER);
  const url = useFileUrl(file && file.kind === "image" ? file : null, VIEWER);
  const name = path.replace(/^.*[\\/]/, "");
  if (url) return html`<button type="button" class="thumb" onClick=${() => viewFile(path)} title=${path}><img src=${url} alt=${name} /></button>`;
  return html`<button type="button" class="chip" onClick=${() => viewFile(path)} title=${path}>${name}</button>`;
}

function Report({ item, onTask, link }) {
  const open = () => onTask && onTask(item.task);
  if (item.quiet) {
    return html`<div class="scheduled">
      <button type="button" class="scheduled-head" onClick=${open}>
        <span>scheduled: <b>${item.title}</b></span><span class="state">${item.failed ? "stopped" : clock(item.at)} [open]</span>
      </button>
      ${item.failed ? html`<p class="end">-- ${item.failed}</p>` : null}
      <${Markdown} text=${item.text} link=${link} />
    </div>`;
  }
  const what = item.failed ? `stopped (${item.failed})` : item.final ? "finished" : "sent back";
  return html`<button type="button" class="line task-line" onClick=${open} title=${item.text.slice(0, 600)}>
    <span class="glyph">${"<-"}</span> task ${item.number || ""} ${what}: <b>${item.title}</b>
  </button>`;
}

// --- the composer ------------------------------------------------------------------------------------------

// The rounded box the person writes in: text above; attach, voice, approval mode, model and send below.
// small: a task's (text, attach and send). running: Send is Stop while the box is empty. A file attached shows as a
// chip: its name opens it in the viewer (once it is up), x takes it off the message (the copy in uploads stays).
export function Composer({ conversation, running, small, onSent, autofocus }) {
  const prefs = usePrefs();
  const key = `draft:${conversation}`;
  const [text, setText] = useState(() => sb.keep(key) || "");
  const [files, setFiles] = useState([]);                        // [{name, path, busy, error}]
  const [problem, setProblem] = useState("");
  const area = useRef(null), picker = useRef(null);

  useEffect(() => { setText(sb.keep(key) || ""); setFiles([]); setProblem(""); }, [key]);
  useLayoutEffect(() => {                                        // grow with the text
    const el = area.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 240)}px`;
  }, [text]);
  useEffect(() => { if (autofocus && area.current && matchMedia("(pointer: fine)").matches) area.current.focus(); }, [conversation]);

  const change = (v) => { setText(v); sb.keep(key, v || undefined); };
  const ready = files.filter((f) => f.path);
  const empty = !text.trim() && !ready.length;
  const busy = files.some((f) => f.busy);

  const send = async () => {
    if (empty || busy) return;
    const said = text, paths = ready.map((f) => f.path);
    change("");
    setFiles([]);
    setProblem("");
    try {
      await sb.call("send", { conversation, text: said, attachments: paths });
      if (onSent) onSent();
    } catch (e) {
      change(said);
      setProblem(e.message);
    }
  };
  const stop = () => sb.call("halt", { conversation }).catch((e) => setProblem(e.message));
  const key_ = (e) => {
    const sends = prefs.enter_sends ? !e.shiftKey && !e.ctrlKey && !e.metaKey : e.ctrlKey || e.metaKey;
    if (e.key === "Enter" && sends && !e.isComposing && matchMedia("(pointer: fine)").matches) {
      e.preventDefault();
      send();
    }
  };
  const attach = async (list) => {
    for (const file of list) {
      const entry = { id: Math.random(), name: file.name, path: "", busy: true, error: "" };
      setFiles((f) => [...f, entry]);
      const done = (patch) => setFiles((f) => f.map((x) => (x.id === entry.id ? { ...x, ...patch } : x)));
      try {
        let token = "", at = 0, got = null;
        do {
          const part = file.slice(at, at + PART);
          const data = await base64(part);
          at += PART;
          got = await sb.call("attach", { name: file.name, data, token, last: at >= file.size });
          token = got.token || "";
        } while (at < file.size);
        done({ path: got.path, busy: false });
      } catch (e) {
        done({ busy: false, error: e.message });
      }
    }
  };
  const drop = (e) => { if (e.dataTransfer && e.dataTransfer.files.length) { e.preventDefault(); attach([...e.dataTransfer.files]); } };
  const paste = (e) => { const f = [...(e.clipboardData ? e.clipboardData.files : [])]; if (f.length) { e.preventDefault(); attach(f); } };

  const action = running && empty
    ? html`<button type="button" class="send stop" aria-label="Stop" title="Stop" onClick=${stop}><${Icon} name="stop" /></button>`
    : html`<button type="button" class="send" aria-label=${running ? "Send (it joins the answer being worked on)" : "Send"}
        title=${running ? "Send: the answer being worked on takes it in" : "Send"} disabled=${empty || busy} onClick=${send}><${Icon} name="arrow-up" /></button>`;

  return html`<div class=${`composer${small ? " small" : ""}`} onDragOver=${(e) => e.preventDefault()} onDrop=${drop}>
    ${files.length ? html`<div class="attached">${files.map((f) => html`<span key=${f.id} class=${`chip file-chip${f.error ? " bad" : ""}`}>
      <button type="button" class="chip-name" disabled=${!f.path} onClick=${() => viewFile(f.path)}
        title=${f.error ? `${f.name}: ${f.error}` : f.path ? `${f.name} (open it)` : `${f.name} (on its way)`}>
        ${f.busy ? html`<span class="sb-spinner" aria-hidden="true"></span>` : null}<span class="chip-text">${f.name}</span></button>
      <button type="button" class="chip-x" aria-label=${`Remove ${f.name}`} title="Take it off"
        onClick=${() => setFiles((all) => all.filter((x) => x.id !== f.id))}>x</button>
    </span>`)}</div>` : null}
    <textarea ref=${area} rows="1" value=${text} placeholder=${small ? "Message this task" : "Message Second Brain"}
      onInput=${(e) => change(e.currentTarget.value)} onKeyDown=${key_} onPaste=${paste}></textarea>
    ${problem ? html`<p class="problem" role="alert">${problem}</p>` : null}
    <div class="tools">
      <button type="button" class="tool" aria-label="Attach files" title="Attach files" onClick=${() => picker.current.click()}><${Icon} name="plus" /></button>
      <input ref=${picker} type="file" multiple hidden onChange=${(e) => { attach([...e.currentTarget.files]); e.currentTarget.value = ""; }} />
      ${small ? null : html`
        <button type="button" class="tool" aria-label="Voice note (not yet)" title="Voice notes: not yet" disabled><${Icon} name="mic" /></button>
        <${ModePicker} />`}
      <span class="gap"></span>
      ${small ? null : html`<${ModelPicker} conversation=${conversation} />`}
      ${action}
    </div>
  </div>`;
}

function base64(blob) {
  return new Promise((resolve, reject) => {
    const r = new FileReader();
    r.onload = () => resolve(String(r.result).replace(/^data:[^,]*,/, ""));
    r.onerror = () => reject(r.error);
    r.readAsDataURL(blob);
  });
}

// A button that opens a menu (square, mono; above it, or with class "below" under it), closed by a choice, Escape or
// a click elsewhere. trigger: the button's class.
export function Popover({ label, title, children, class: c, onOpen, trigger = "tool pick" }) {
  const [open, setOpen] = useState(false);
  const box = useRef(null);
  useEffect(() => {
    if (!open) return undefined;
    const away = (e) => { if (box.current && !box.current.contains(e.target)) setOpen(false); };
    const esc = (e) => { if (e.key === "Escape" && !e.defaultPrevented) { e.preventDefault(); setOpen(false); } };
    document.addEventListener("pointerdown", away);
    document.addEventListener("keydown", esc);
    return () => { document.removeEventListener("pointerdown", away); document.removeEventListener("keydown", esc); };
  }, [open]);
  return html`<div class=${`pop${c ? " " + c : ""}`} ref=${box}>
    <button type="button" class=${trigger} aria-expanded=${open} title=${title} onClick=${() => { if (!open && onOpen) onOpen(); setOpen(!open); }}>${label}</button>
    ${open ? html`<div class="pop-menu" role="menu">${children(() => setOpen(false))}</div>` : null}
  </div>`;
}

const capital = (s) => (s ? s[0].toUpperCase() + s.slice(1) : s);

function ModePicker() {
  const [modes, setModes] = useState([]);
  const load = () => sb.call("modes").then(setModes, () => {});
  useEffect(() => {
    load();
    const back = () => { if (!document.hidden) load(); };
    document.addEventListener("visibilitychange", back);
    return () => document.removeEventListener("visibilitychange", back);
  }, []);
  const current = modes.find((m) => m.current);
  const choose = (name) => sb.call("choose_mode", { name }).then(load, load);
  return html`<${Popover} class="modes" onOpen=${load} title="Approval mode: what may happen without asking you"
    label=${html`<${Icon} name="shield" /><span>${current ? capital(current.name) : "Mode"}</span><${Icon} name="chevron-down" class="chev" />`}>
    ${(close) => modes.map((m) => html`<button type="button" role="menuitemradio" aria-checked=${m.current}
      onClick=${() => { close(); choose(m.name); }}>
      <span class="pick-name">${m.current ? "* " : "  "}${capital(m.name)}${m.provider && m.provider !== "kernel" ? html` <span class="muted">(${m.provider})</span>` : null}</span>
      ${m.description ? html`<span class="pick-detail">${m.description}</span>` : null}
    </button>`)}
  <//>`;
}

function ModelPicker({ conversation }) {
  const [got, setGot] = useState(null);
  const load = () => sb.call("models", { conversation }).then(setGot, () => {});
  useEffect(() => { load(); }, [conversation]);
  const manage = async () => { await sb.panel("/llm/models"); load(); };
  if (!got) return null;
  if (!got.profiles.length) return html`<button type="button" class="tool pick" onClick=${manage}>Add a model</button>`;
  const fallback = got.profiles.find((p) => p.default) || got.profiles[0];
  const shown = got.chosen || (fallback ? fallback.name : "");
  const choose = (profile) => sb.call("choose_model", { conversation, profile }).then(load, load);
  return html`<${Popover} class="models" onOpen=${load} title="The model this chat uses"
    label=${html`<span>${shown}</span><${Icon} name="chevron-down" class="chev" />`}>
    ${(close) => [
      ...got.profiles.map((p) => {
        const on = got.chosen ? got.chosen === p.name : p.default;
        return html`<button type="button" role="menuitemradio" aria-checked=${on}
          onClick=${() => { close(); choose(p.default ? "" : p.name); }}>
          <span class="pick-name">${on ? "* " : "  "}${p.name}${p.default ? html` <span class="muted">(default)</span>` : null}</span>
          <span class="pick-detail">${p.model}</span>
        </button>`;
      }),
      html`<button type="button" class="pick-more" onClick=${() => { close(); manage(); }}>Manage models...</button>`,
    ]}
  <//>`;
}
