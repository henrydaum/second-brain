// A conversation as the page draws it: its transcript read and followed live (useConversation), its messages
// (Messages) and the box the person writes in (Composer). The centre column and a task in the right panel both
// use these. The person's words are rounded bubbles; the agent's are plain text on the page; the rest (a task
// started, a report, a summary line) is one quiet line of mono text. While the agent works, one line at the foot of
// its answer says what it is doing (Activity): thinking, writing, working (with the tools it runs) or waiting.
//
// A file the agent shows, ![what it is](path) on a line of its own, is drawn there as a preview (Shown), by the kit's
// file.js reading through the viewer plugin. The person's pictures show small in their message. A browser tab the
// agent shows, ![what it is doing](/browser?tab=work) (or a tool shows, agent.show: browse, the first time the agent
// or its script uses a tab in this chat), is drawn live and small (TabCard), and opens in a popup, where
// the person can use it. Shown again further down, the earlier one folds to a line (TabLine): the newest is live. Any other link to a page of Second Brain opens in a popup too, so the chat stays where it is.

import { html, useState, useEffect, useRef, useLayoutEffect, useCallback, useMemo, Icon, icons, sendFile } from "/kit/v1/ui.js";
import { Markdown } from "/kit/v1/markdown.js";
import { FileView, useFile, useFileUrl } from "/kit/v1/file.js";
import { threads } from "./threads.js";

icons.mic = ["M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3Z", "M19 10v2a7 7 0 0 1-14 0v-2", "M12 19v3"];
icons.shield = ["M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 1-.67-.01C7.5 20.5 4 18 4 13V6a1 1 0 0 1 1-1c2 0 4.5-1.2 6.24-2.72a1.17 1.17 0 0 1 1.52 0C14.51 3.81 17 5 19 5a1 1 0 0 1 1 1z", "m9 12 2 2 4-4"];
icons.stop = ["M7.5 6h9A1.5 1.5 0 0 1 18 7.5v9a1.5 1.5 0 0 1-1.5 1.5h-9A1.5 1.5 0 0 1 6 16.5v-9A1.5 1.5 0 0 1 7.5 6Z"];
icons["arrow-down"] = ["M12 5v14", "m19 12-7 7-7-7"];

const PAGE = 30;                         // items read from a chat's end at first, and more each time
const MOST = 90;                         // items the read of a chat's end grows to; older ones come a page at a time
const AHEAD = 3;                         // screens above the reader at which older items are read
const SETTLED = 150;                     // ms without scrolling before older items are put in above the reader
const LINGER = 1200;                     // ms a tool stays named after it starts, so a quick one is seen too
const ELAPSED = 3;                       // seconds before the activity line says how long it has been
const KEEP_AFTER = 700;                  // ms after the last key a draft is kept on the server
const RECORD_MOST = 300;                 // seconds the microphone records at most
const HOLD_MS = 300;                     // a press on the microphone longer than this is a hold: letting go sends it
const FOLDER_MOST = 2000;                // files an attached folder may hold; a bigger one goes in with the explorer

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

// What happened to a file, as one mark after it (Blocky: text, not icons); the word is its tooltip. The last thing
// that happened says it, except that an edit outranks a look (file_tracker's change).
export const CHANGES = { changed: ["E", "edited"], deleted: ["D", "deleted"], viewed: ["V", "viewed"] };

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

// The tab a shown line names, ![...](/browser?tab=work): its name ("" for the one the agent used last), or null when
// the line shows something else.
function tabOf(src) {
  const m = String(src).match(/^\/browser(?:\/index)?\/?(\?[^#]*)?$/);
  return m ? new URLSearchParams(m[1] || "").get("tab") || "" : null;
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

let summarizedNow = 0;                   // until when a summary line that comes is one made while the person is here

// A chat's transcript, read again whenever something lands in it, and what the model does now.
// {data, items, more, live, writing, recent, error, sent, say, compacting, loadEarlier, reload, count}: live is
// the words it is writing (shown until a read has them), writing whether words are coming now, recent the tool it
// last started ({label, at}), sent that the person's words went and no turn has picked them up yet, compacting that
// its older part is being summarized now. say(text, attachments): what the person sends is drawn at once, before the
// server has it ("sending"), and stays until a read holds it; it gives {sent(id), failed()} to say how sending went.
export function useConversation(id, { onGone } = {}) {
  const [data, setData] = useState(null);
  const [older, setOlder] = useState({ items: [], before: "" });   // pages read past the newest MOST nodes
  const [count, setCount] = useState(PAGE);
  const [live, setLive] = useState("");
  const [writing, setWriting] = useState(false);
  const [recent, setRecent] = useState(null);
  const [error, setError] = useState(null);
  const [sent, setSent] = useState(false);
  const [compacting, setCompacting] = useState(false);
  const [pending, setPending] = useState([]);                    // [{key, id, text, attachments}]: sent from here, not read back
  const keys = useRef(new Map());                                // a sent message's id -> the key its bubble was drawn with
  const said = useRef(0);
  const seq = useRef(0), heldFrom = useRef(0), words = useRef(""), held = useRef(""), soon = useRef(0);
  const countRef = useRef(PAGE);
  const paged = useRef(false);                                   // older items were asked for past the newest MOST
  const gone = useRef(onGone);
  gone.current = onGone;
  const shownId = useRef(id);
  shownId.current = id;
  const { show_tool_calls: tools } = usePrefs();
  const toolsWere = useRef(tools);

  // gate: awaited between the read and drawing it (loadEarlier's: until the person is not scrolling).
  const load = useCallback((gate) => {
    const mine = ++seq.current;
    return sb.call("transcript", { conversation: id, count: countRef.current }).then(async (d) => {
      if (typeof gate === "function") await gate();
      if (mine !== seq.current) return;                          // a newer read is coming
      setData((was) => (paged.current && was ? joined(was, d) : d));
      setError(null);
      setPending((p) => (p.some((x) => x.id && d.items.some((i) => i.id === x.id)) ? p.filter((x) => !x.id || !d.items.some((i) => i.id === x.id)) : p));
      if (mine >= heldFrom.current && held.current) {
        held.current = "";
        setLive(words.current);
      }
      if (d.running) setSent(false);
      setCompacting(Boolean(d.compacting));
    }, (e) => {
      if (mine !== seq.current) return;
      if (e.code === "not_found" && gone.current) gone.current();
      else setError(e);
    });
  }, [id]);

  useEffect(() => {
    setData(null); setOlder({ items: [], before: "" }); setLive(""); setError(null); setSent(false);
    setWriting(false); setRecent(null); setCompacting(false); setPending([]); keys.current.clear();
    summarizedNow = 0;
    words.current = ""; held.current = ""; countRef.current = PAGE; setCount(PAGE); paged.current = false;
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
      } else if (item.type === "compacting") {
        setCompacting(Boolean(item.on));
        summarizedNow = item.on ? Infinity : Date.now() + 4000;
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

  useEffect(() => {                                              // tool calls turned on or off: drawn again
    if (toolsWere.current === tools) return;
    toolsWere.current = tools;
    setOlder({ items: [], before: "" });
    countRef.current = PAGE; setCount(PAGE); paged.current = false;
    load();
  }, [tools]);

  // Read the items before those shown. gate: awaited before they are drawn (see Messages).
  const loadEarlier = useCallback(async (gate) => {
    if (countRef.current < MOST) {
      countRef.current = Math.min(MOST, countRef.current + PAGE);
      setCount(countRef.current);
      return load(gate);
    }
    const before = older.before || (data && data.before);
    if (!before) return undefined;
    paged.current = true;
    const page = await sb.call("transcript", { conversation: id, before, count: PAGE });
    if (gate) await gate();
    if (shownId.current !== id) return undefined;              // another chat is shown now
    setOlder((o) => ({ items: [...page.items, ...o.items], before: page.more ? page.before : "" }));
    return undefined;
  }, [id, load, older, data]);

  const say = (text, attachments) => {
    const key = `sending-${++said.current}`;
    setPending((p) => [...p, { key, id: "", text, attachments }]);
    setSent(true);
    return {
      sent: (id) => {
        keys.current.set(id, key);                               // read back, it is drawn in the same bubble: the
        setPending((p) => p.map((x) => (x.key === key ? { ...x, id } : x)));   // view taken up to it stays
      },
      failed: () => {
        setPending((p) => p.filter((x) => x.key !== key));
        setSent(false);
      },
    };
  };

  const read = data ? [...older.items.filter((i) => !data.items.some((j) => j.id === i.id)), ...data.items] : [];
  const items = [...read.map((i) => (keys.current.has(i.id) ? { ...i, key: keys.current.get(i.id) } : i)),
    ...pending.filter((p) => !read.some((i) => i.id === p.id)).map((p) => ({ type: "user", from: "person", key: p.key,
      id: p.id || p.key, text: p.text, attachments: p.attachments, sending: !p.id }))];
  const more = data ? (older.items.length ? Boolean(older.before) : data.more) : false;
  return { data, items, more, live, writing, recent, error, sent, say, compacting, loadEarlier, reload: load, count };
}

// A new read of a chat's end, with the items of the last one that it no longer reaches back to: the older pages end
// where those began, so without them there would be a gap between the two.
function joined(was, now) {
  const at = now.items.length ? was.items.findIndex((i) => i.id === now.items[0].id) : -1;
  return at > 0 ? { ...now, items: [...was.items.slice(0, at), ...now.items] } : now;
}

// The person's taste in how the page behaves (the plugin's settings): {after_sending: "top" or "follow", enter_sends},
// read once for every column, and again when the page is looked at after a while (a setting may have changed).
const PREFS = { after_sending: "top", enter_sends: true, show_tool_calls: false };
let prefsRead = null;
const prefsHeard = new Set();
function readPrefs() {
  prefsRead = sb.call("prefs").then((p) => { Object.assign(PREFS, p); for (const f of prefsHeard) f({ ...PREFS }); }, () => {});
  return prefsRead;
}
document.addEventListener("visibilitychange", () => { if (!document.hidden) readPrefs(); });
sb.on("changed", () => readPrefs());                     // a setting of this plugin's may have changed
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
// so there is somewhere to go (scrolled to the end by hand, it follows again); "follow" keeps it at its end;
// "start" is for a column that begins with their message (key says which): it stays at its top. A message
// taken up stays exactly there until the person scrolls (a touch, the wheel, a key): the room under it is only just
// enough, so anything under it that shrinks, or a column that grows (the box written in, a phone's keyboard), would
// otherwise cut the scroll back and drop the view to something earlier.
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
  const pinned = useRef(false);           // the held message is where it was put, and is kept there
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
    pinned.current = true;
    return true;
  };
  // The held message back where it was put, if something moved it and the person did not.
  const pin = (el) => {
    const top = fit(el);
    if (top !== null && pinned.current && ours.current === null && Math.abs(el.scrollTop - top) >= 1) {
      el.scrollTo({ top, behavior: "instant" });
    }
  };

  useEffect(() => {
    atEnd.current = after !== "start"; waiting.current = null; held.current = null; ours.current = null; pinned.current = false;
    if (scroller.current) setRoom(scroller.current, 0);
    if (scroller.current && after === "start") scroller.current.scrollTo({ top: 0, behavior: "instant" });
    setAway(false); setMissed(false);
  }, [key]);
  useEffect(() => {                                              // what grows later (words, a picture loading), and
    const el = scroller.current;                                 // the column itself (the box under it, a keyboard)
    if (!el || typeof ResizeObserver === "undefined") return undefined;
    const grew = new ResizeObserver(() => {
      if (held.current) pin(el);
      if (atEnd.current) toEnd(el);
      else requestAnimationFrame(() => measure(el));                 // it may redraw: not while sizes are being told
    });
    grew.observe(el);
    for (const child of el.children) grew.observe(child);
    return () => grew.disconnect();
  }, [key, scroller.current && scroller.current.children.length]);
  useEffect(() => {                                              // the person scrolls: a held message is theirs now
    const el = scroller.current;
    if (!el) return undefined;
    const theirs = (e) => { if (!(e.target.closest && e.target.closest(".composer"))) pinned.current = false; };   // not writing
    const on = ["wheel", "touchstart", "keydown", "pointerdown"];
    for (const name of on) el.addEventListener(name, theirs, { passive: true });
    return () => { for (const name of on) el.removeEventListener(name, theirs); };
  }, [scroller.current]);
  useEffect(() => {                                              // something landed
    const el = scroller.current;
    if (!el || settle(el)) return;
    if (held.current) pin(el);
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
    pinned.current = false;
    setAway(false);
    setMissed(false);
    if (el) { setRoom(el, 0); glide(el, el.scrollHeight); }
  };
  const sent = () => {
    if (after === "start") return;                               // what is sent comes first by itself
    const el = scroller.current;
    pinned.current = false;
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
// over, the tasks the chat waits on); onTask(id) opens one. A turn's files open under it.
export function Messages({ conv, tasks = [], onTask, scroller }) {
  const { data, items, more, live, sent } = conv;
  const box = useRef(null);
  const files = data ? data.files : [];

  // Older items come by themselves, read while the reader is still AHEAD screens below the top of what is drawn, and
  // put in above only once the column has stopped moving (or the reader is nearly there): a message on screen is held
  // where it was, so nothing on screen moves and only the scroll bar shows it.
  const anchor = useRef(null);                                   // {node, top, at}: the message held, just now
  const reading = useRef(false);
  const scrolled = useRef(0);                                    // when the column last moved
  const hold = (el) => {
    const top = el.getBoundingClientRect().top;
    const node = box.current && [...box.current.children].find((c) => c.getBoundingClientRect().bottom > top);
    anchor.current = node ? { node, top: node.getBoundingClientRect().top, at: performance.now() } : null;
  };
  const settled = () => new Promise((resolve) => {
    const look = () => {
      const el = scroller && scroller.current;
      if (!el || !el.isConnected) return resolve();
      if (Date.now() - scrolled.current < SETTLED && el.scrollTop > el.clientHeight / 2) return setTimeout(look, 50);
      hold(el);
      return resolve();
    };
    look();
  });
  useLayoutEffect(() => {                                        // older items went in above: the held one stays put
    const held = anchor.current, el = scroller && scroller.current;
    anchor.current = null;
    if (!held || !el || !held.node.isConnected || performance.now() - held.at > 250) return;
    const moved = held.node.getBoundingClientRect().top - held.top;
    if (Math.abs(moved) >= 1) el.scrollTo({ top: el.scrollTop + moved, behavior: "instant" });
  });
  const ahead = useRef(null);
  ahead.current = async () => {
    const el = scroller && scroller.current;
    if (!el || !more || reading.current || el.scrollTop > el.clientHeight * AHEAD) return;
    reading.current = true;
    try { await conv.loadEarlier(settled); } catch { /* the next scroll tries again */ }
    reading.current = false;
    setTimeout(() => ahead.current(), 0);                        // still short of AHEAD screens: read on
  };
  useEffect(() => {
    const el = scroller && scroller.current;
    if (!el) return undefined;
    const moved = () => { scrolled.current = Date.now(); ahead.current(); };
    el.addEventListener("scroll", moved, { passive: true });
    const first = setTimeout(() => ahead.current(), 0);          // once the column is at its end (useEnd)
    return () => { el.removeEventListener("scroll", moved); clearTimeout(first); };
  }, [scroller && scroller.current]);

  useEffect(() => {                                              // a file named in `code` opens in the viewer
    if (!box.current) return;
    for (const code of box.current.querySelectorAll(".agent code:not(pre code)")) {
      const path = known(files, code.textContent);
      code.classList.toggle("file-ref", Boolean(path));
      if (path) code.dataset.path = path;
    }
  }, [data, items.length]);                                      // not per streamed word: the live reply gets its marks once kept

  const click = (e) => {
    const ref = e.target.closest("code.file-ref");
    if (ref) { e.preventDefault(); viewFile(ref.dataset.path); return; }
    const a = e.target.closest("a[href]");                       // a page of Second Brain: in a popup
    const href = a ? a.getAttribute("href") : "";
    if (/^\/(?!\/)/.test(href) && e.button === 0 && !(e.metaKey || e.ctrlKey || e.shiftKey || e.altKey)) {
      e.preventDefault();
      sb.panel(href);
    }
  };
  const resolve = (href) => {                                    // a file's path, or null for an address
    const path = linkedPath(href, files);
    return path === null ? null : known(files, path) || path;
  };
  const link = (href) => {
    const path = resolve(href);
    return path === null ? href : viewerAt(path);
  };

  const running = data && data.running;
  const lastTurn = [...items].reverse().find((i) => i.type === "turn");
  const runningTurn = lastTurn && lastTurn.running ? lastTurn : null;
  const busyTasks = tasks.filter((t) => t.state === "running" && t.asked_by !== "person").length;   // whose answers come here
  const alone = runningTurn ? null                               // the line under no answer of its own:
    : running || sent ? { calling: [] }                          // a turn about to begin (or begun, not yet read)
      : busyTasks ? { tasks: busyTasks } : null;                 // over, with tasks to come back
  const taskOf = (id) => tasks.find((t) => t.task === id);
  const brief = items.find((i) => i.type === "user" && i.from !== "person" && !i.node);   // a task's own brief, folded
  const waits = new Map();                                       // another computer -> what its agent has not answered yet
  for (const i of items) {
    if (i.type === "told") waits.set(i.node.toLowerCase(), i);
    else if (i.node) waits.delete(i.node.toLowerCase());
  }
  const newestTab = useMemo(() => {                              // each tab's last card: the one drawn live
    const found = new Map();
    for (const item of items) {
      if (item.type !== "turn") continue;
      for (const t of [...item.parts, ...(item === runningTurn && live ? [{ id: "live", text: live }] : [])]) {
        if (t.tool || !String(t.text).includes("/browser")) continue;
        pieces(t.text).forEach((piece, i) => {
          const tab = piece.shown ? tabOf(piece.shown.src) : null;
          if (tab !== null) found.set(tab, `${t.id}:${i}`);
        });
      }
    }
    return found;
  }, [items, live, runningTurn]);

  return html`<div class="messages" ref=${box} onClick=${click}>
    ${items.map((item) => {
      switch (item.type) {
        case "user": return item.node
          ? html`<${Passed} key=${item.id} who=${item.node} text=${item.text} open=${item.text.length < 400} link=${link} />`
          : html`<${UserSaid} key=${item.key || item.id} item=${item} folded=${item === brief} />`;
        case "told": return html`<${Passed} key=${item.id} who=${`to ${item.node}`} text=${item.text} link=${link}
          state=${waits.get(item.node.toLowerCase()) === item ? "waiting" : ""} />`;
        case "turn": return html`<${Turn} key=${item.id} item=${item} last=${item === lastTurn} conv=${conv}
          live=${item === runningTurn ? live : ""} link=${link} resolve=${resolve} newestTab=${newestTab} />`;
        case "task": {
          const t = taskOf(item.task);
          return html`<button type="button" key=${item.id} class="line task-line" onClick=${() => onTask && onTask(item.task)}>
            <span class="glyph">${"->"}</span> task ${item.number || (t && t.number) || ""} started: <b>${item.title}</b>
            ${t ? html`<span class="state">${stateWord(t)}</span>` : null}
          </button>`;
        }
        case "report": return html`<${Report} key=${item.id} item=${item} onTask=${onTask} link=${link} />`;
        case "task_end": return html`<div key=${item.id} class="line"><span class="glyph">x</span> the agent stopped task ${item.which}${item.reason ? `: ${item.reason}` : ""}</div>`;
        case "compacted": return html`<${Summarized} key=${item.id} />`;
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
  const inline = usePrefs().show_tool_calls;                     // the tools are lines in the answer above
  let phase = "thinking", what = "";
  if (tasks) { phase = "waiting"; what = `on ${tasks} ${tasks === 1 ? "task" : "tasks"}`; }
  else if (calling.length) { phase = "working"; what = calling.length > 2 ? `${calling.slice(0, 2).join(", ")} +${calling.length - 2}` : calling.join(", "); }
  else if (writing) phase = "writing";
  else if (recent && now - recent.at < LINGER) { phase = "working"; what = recent.label; }
  if (inline && phase === "working") what = "";
  const key = `${phase}:${what}`;
  if (since.current.key !== key) since.current = { key, at: Date.now() };
  const seconds = Math.max(0, Math.floor((now - since.current.at) / 1000));
  const said = phase === "waiting" ? `waiting ${what}` : what ? `${phase} / ${what}` : phase;
  return html`<div class=${`activity ${phase}`} role="status" aria-label=${said}>
    <span class="sb-working" aria-hidden="true"></span>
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
  return html`<div class=${`msg user${item.sending ? " sending" : ""}`} data-id=${item.id}>
    ${item.attachments.length ? html`<div class="attached">${item.attachments.map((p) => html`<${Attachment} key=${p} path=${p} />`)}</div>` : null}
    ${item.text ? html`<div class="bubble">${item.text}</div>` : null}
  </div>`;
}

// What passed between the agent here and the one on another computer: its words, or ours to it, folded to their first line.
function Passed({ who, text, open, state, link }) {
  return html`<details class="brief" open=${open}>
    <summary><span class="brief-who">${who}</span>
      <span class="brief-gist">${plain(text.split("\n").find((l) => l.trim()))}</span>
      ${state ? html`<span class="state">${state}</span>` : null}</summary>
    <div class="brief-text"><${Markdown} text=${text} link=${link} /></div>
  </details>`;
}

// The words being written, drawn at a steady pace: a model sends them in bursts, and a burst drawn at once reads as
// a stutter. Each frame draws a share of what is behind, so it is caught up within about CATCH_UP ms and a big burst
// goes faster; anything that is not more of the same text (another answer, the read that has it) is drawn at once.
const CATCH_UP = 200;
function useSteady(text) {
  const drawn = useRef(text);                                    // always the start of text, or text itself
  const [, tick] = useState(0);
  if (!text.startsWith(drawn.current)) drawn.current = text;
  useEffect(() => {
    if (drawn.current.length >= text.length) return undefined;
    let frame = 0, last = performance.now();
    const step = (now) => {
      const behind = text.length - drawn.current.length;
      let end = drawn.current.length + Math.max(1, Math.round(behind * Math.min(1, (now - last) / CATCH_UP)));
      if (/[\uD800-\uDBFF]/.test(text.charAt(end - 1))) end++;   // never half of a character
      last = now;
      drawn.current = text.slice(0, end);
      tick((t) => t + 1);
      if (end < text.length) frame = requestAnimationFrame(step);
    };
    frame = requestAnimationFrame(step);
    return () => cancelAnimationFrame(frame);
  }, [text]);
  return drawn.current;
}

function Turn({ item, last, live: words, conv, link, resolve, newestTab }) {
  const n = item.files.length;
  const [listed, setListed] = useState(false);                   // its files, open under it
  const live = useSteady(words);
  const texts = [...item.parts, ...(live ? [{ id: "live", text: live }] : [])];
  const blocks = texts.flatMap((t) => (t.tool ? [html`<${ToolLine} key=${t.id} call=${t.tool} conv=${conv} />`] : pieces(t.text).map((piece, i) => {
    const key = `${t.id}:${i}`;
    const tab = piece.shown ? tabOf(piece.shown.src) : null;
    if (tab !== null) {
      return newestTab && newestTab.has(tab) && newestTab.get(tab) !== key
        ? html`<${TabLine} key=${key} name=${tab} alt=${piece.shown.alt} src=${piece.shown.src} />`
        : html`<${TabCard} key=${key} name=${tab} alt=${piece.shown.alt} src=${piece.shown.src} />`;
    }
    const path = piece.shown ? resolve(piece.shown.src) : null;
    if (!piece.shown || path === null) {                         // words, or a picture from the web: Markdown's
      const text = piece.shown ? `![${piece.shown.alt}](${piece.shown.src})` : piece.text;
      return html`<${Markdown} key=${key} class=${t.id === "live" ? "streaming" : undefined} text=${text} link=${link} />`;
    }
    return html`<${Shown} key=${key} path=${path} alt=${piece.shown.alt} />`;
  })));
  return html`<div class=${`msg agent${last ? " last" : ""}`}>
    ${blocks}
    ${item.running ? html`<${Activity} calling=${item.calling} conv=${conv} />` : null}
    ${item.end ? html`<p class="end">-- ${item.end.reason === "cancelled" ? "stopped" : item.end.label + (item.end.detail ? `: ${item.end.detail}` : "")}</p>` : null}
    ${item.running ? null : html`<div class="foot">
      <time title=${new Date(item.at * 1000).toLocaleString()}>${clock(item.at)}</time>
      ${n ? html`<button type="button" class="files-btn" title=${item.files.map((f) => f.path).join("\n")}
        onClick=${() => setListed(!listed)} aria-expanded=${listed}>
        <${Icon} name="file" /> ${n} ${n === 1 ? "file" : "files"}</button>` : null}
    </div>`}
    ${listed && n ? html`<ul class="turn-files">${item.files.map(({ path: p, change }) => html`<li key=${p}>
      <button type="button" class="file-name" disabled=${change === "deleted"} onClick=${() => viewFile(p)} title=${p}>${p.replace(/^.*[\\/]/, "")}</button>
      <abbr class=${`file-change ${change}`} title=${(CHANGES[change] || [])[1]}>${(CHANGES[change] || ["?"])[0]}</abbr>
    </li>`)}</ul>` : null}
  </div>`;
}

// A tool call, when the chat shows them (the setting show_tool_calls): one quiet line in its place in the answer, the
// tool's label and what it was given; a spinner while it runs, x if it failed. A tap opens what it was given and what
// came back, read then (the transcript carries neither: a tool's answer can be a whole file).
function ToolLine({ call, conv }) {
  const [open, setOpen] = useState(false);
  const [got, setGot] = useState(null);
  const running = !call.answered;
  useEffect(() => {
    if (!open) return;
    sb.call("tool_call", { conversation: conv.data.conversation, called: call.called, answered: call.answered })
      .then(setGot, (e) => setGot({ problem: e.message }));
  }, [open, call.answered]);
  const name = call.label || call.name;
  return html`<div class=${`tool-call${call.error ? " failed" : ""}`}>
    <button type="button" class="line tool-line" aria-expanded=${open} onClick=${() => setOpen(!open)}
      title=${open ? "Fold it away" : "What it was given, and what came back"}>
      <span class="glyph">${running ? html`<span class="sb-spinner" aria-label="running"></span>` : call.error ? "x" : ">"}</span>
      <span class="tool-name">${name}</span>${call.hint ? html`<span class="tool-hint">${call.hint}</span>` : null}
    </button>
    ${open ? html`<div class="tool-detail">
      ${!got ? html`<span class="sb-spinner" aria-label="Reading"></span>`
        : got.problem ? html`<p class="problem">${got.problem}</p>`
        : html`
          <p class="tool-head">${got.name}(...)</p><pre>${got.args}</pre>
          ${got.error !== null ? html`<p class="tool-head bad">failed</p><pre>${got.error}</pre>`
            : got.result !== null ? html`<p class="tool-head">answered</p><pre>${got.result}</pre>`
            : html`<p class="tool-head">still running</p>`}`}
    </div>` : null}
  </div>`;
}

// A file the agent showed: a preview of it under its name, with [ open ] for the viewer.
function Shown({ path, alt }) {
  const name = path.replace(/^.*[\\/]/, "") || path;
  const label = alt && alt !== name ? html`${alt} <span class="muted">${name}</span>` : name;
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

// The tabs open now, by name ({names: Set, any}), read once for the whole page while a card or a line is drawn
// (tab_names), so each learns that its tab closed as it happens, in sight or not. null until known.
let openTabs = null;
const openHeard = new Set();
let openStop = null;
function watchTabs() {
  if (openStop) return;
  openStop = listen("tab_names", {}, (v) => {
    openTabs = { names: new Set(v.names), any: v.any };
    for (const fn of openHeard) fn();
  }, () => {
    openStop = null;
    setTimeout(() => { if (openHeard.size) watchTabs(); }, 2000);   // the browser went: asked again
  });
}
// Whether the tab of that name is closed: false while not known. "" is the tab the agent used last: any tab.
function useClosed(name) {
  const read = () => openTabs !== null && (name ? !openTabs.names.has(name) : !openTabs.any);
  const [closed, setClosed] = useState(read);
  useEffect(() => {
    const fn = () => setClosed(read());
    openHeard.add(fn);
    watchTabs();
    fn();
    return () => {
      openHeard.delete(fn);
      if (!openHeard.size && openStop) { openStop(); openStop = null; }
    };
  }, [name]);
  return closed;
}

// A browser tab the agent showed: live and small while it is in sight, under what it is doing and where. A click
// opens the browser page in a popup, at full size, where the person can use the tab too. Once the tab is closed it
// says so in a line.
function TabCard({ name, alt, src }) {
  const box = useRef(null);
  const [tab, setTab] = useState(undefined);                      // {key, name, url}; null once it is closed
  const [at, setAt] = useState("");                               // where it is now
  const [url, setUrl] = useState("");                             // the newest picture, while in sight
  const [again, setAgain] = useState(0);                          // its connection is made again after a drop
  const [inSight, setInSight] = useState(false);
  const [seen, setSeen] = useState(true);
  const [covered, setCovered] = useState(false);                  // the popup has its own stream
  const [looks, setLooks] = useState(0);                          // another look at the tab, after the popup closes
  const closed = useClosed(name);
  useEffect(() => sb.on("seen", (e) => setSeen(Boolean(e.seen))), []);
  useEffect(() => {
    const io = new IntersectionObserver(([e]) => setInSight(e.isIntersecting));
    io.observe(box.current);
    return () => io.disconnect();
  }, []);
  useEffect(() => {
    let on = true;
    sb.call("tab_view", { tab: name }).then((t) => on && setTab(t || null), () => on && setTab(null));
    return () => { on = false; };
  }, [name, looks, closed]);                                       // closed, or open again under that name: look
  const key = tab && !closed ? tab.key : "";
  const live = Boolean(key) && inSight && seen && !covered;
  useEffect(() => {                                               // the picture and the address, only while seen
    if (!live) { setUrl(""); return undefined; }
    let on = true;
    let head = null;
    let shown = "";
    const s = sb.socket("tab_watch", { key }, "tab_watch_said");   // a view of its own, at the card's size
    function hello() {
      const r = box.current.getBoundingClientRect();
      s.send({ t: "hello", w: Math.round(r.width), h: Math.round(r.width * 10 / 16), dpr: window.devicePixelRatio || 1 });
    }
    s.on("message", (m) => {
      if (!on) return;
      if (m.t === "ready") return hello();
      if (m instanceof ArrayBuffer) {
        const next = URL.createObjectURL(new Blob([m], { type: "image/jpeg" }));
        if (shown) URL.revokeObjectURL(shown);
        shown = next;
        setUrl(next);
        if (head) s.send({ t: "drawn", n: head.n });
      } else if (m.t === "frame") head = m;
      else if (m.t === "tab") setAt(m.url);
      else if (m.t === "closed") setTab(null);
    });
    s.on("close", () => { if (on) setTimeout(() => on && setAgain((n) => n + 1), 2000); });   // dropped: once more
    return () => { on = false; s.close(); if (shown) URL.revokeObjectURL(shown); };
  }, [key, live, again]);
  const open = async () => {
    setCovered(true);
    try { await sb.panel(src); }
    finally { setCovered(false); setLooks((n) => n + 1); }
  };
  const where = at || (tab && tab.url) || "";
  return html`<figure class="shown tab-card" ref=${box}>
    <figcaption class="shown-head">
      <span class="shown-name" title=${where}>${alt || "the browser"}${where ? html` <span class="muted">${where}</span>` : null}</span>
      ${tab && !closed ? html`<button type="button" class="text-btn" onClick=${open}>[ open ]</button>` : null}
    </figcaption>
    ${tab === null || closed ? html`<p class="shown-gone">-- the tab ${name ? `"${name}" ` : ""}is closed</p>`
      : html`<button type="button" class="tab-live" onClick=${open} title="Open it, to watch at full size or use it yourself">
          ${url ? html`<img src=${url} alt=${alt || "the browser tab"} draggable="false" />` : null}
        </button>`}
  </figure>`;
}

// A tab shown again further down: here only a line, as the one there is live, or says the tab is closed.
function TabLine({ name, alt, src }) {
  const closed = useClosed(name);
  return html`<figure class="shown tab-card folded">
    <figcaption class="shown-head">
      <span class="shown-name">${alt || "the browser"} <span class="muted">${closed ? "closed" : "live further down"}</span></span>
      ${closed ? null : html`<button type="button" class="text-btn" onClick=${() => sb.panel(src)}>[ open ]</button>`}
    </figcaption>
  </figure>`;
}

// A file the person attached: a picture shows small, anything else by its name.
function Attachment({ path }) {
  const { file } = useFile(path, VIEWER);
  const url = useFileUrl(file && file.kind === "image" ? file : null, VIEWER);
  const name = path.replace(/^.*[\\/]/, "");
  if (url) return html`<button type="button" class="thumb" onClick=${() => viewFile(path)} title=${path}><img src=${url} alt=${name} /></button>`;
  return html`<button type="button" class="chip" onClick=${() => viewFile(path)} title=${path}>${name}</button>`;
}

// Where the chat's older part was summarized for the model: drawn (threads.js), as it happens for the person who is here.
function Summarized() {
  const box = useRef(null);
  useEffect(() => threads(box.current, Date.now() < summarizedNow), []);
  return html`<div class="summarized" title="What came before was summarized for the model. You still see all of it.">
    <div ref=${box} aria-hidden="true"></div>
    <p class="line">summarized for the model</p>
  </div>`;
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
  const what = item.failed ? `stopped (${item.failed})` : "sent back";
  return html`<button type="button" class="line task-line" onClick=${open} title=${item.text.slice(0, 600)}>
    <span class="glyph">${"<-"}</span> task ${item.number || ""} ${what}: <b>${item.title}</b>
  </button>`;
}

// --- the composer ------------------------------------------------------------------------------------------

// The rounded box the person writes in: text above; attach, the microphone, approval mode, model and send below.
// small: a task's (text, attach and send). onSend(text, attachments): told the moment the person sends, before the
// server has it, and given back how it went ({sent(id), failed()}: useConversation's say). Stop says "stopping" at
// once, until the turn has stopped. running: Send is Stop while the box is empty; waiting: words were sent and
// no turn has them yet (no compacting meanwhile either); compacting: the chat's older part is being summarized, so
// nothing is sent until it is done, and Send shows it turning. A file attached shows as a
// chip: its name opens it in the viewer (once it is up), x takes it off the message (the copy in uploads stays).
// A folder (picked, or dropped) is one chip: its files go one at a time into one folder in uploads, under the
// folders they were in, and the message carries the folder; its name opens it in the explorer.
// The + asks "File" or "Folder". Phones and tablets (no fine pointer) can't pick a folder, so there it picks files at once.
// What is written stays when the person leaves, on every device: kept on the server (the chat's keep_draft) soon after
// the last key, and on this device at once ({text, seen: the server's time of what it has, dirty: not on the server
// yet}). Opening the chat, or coming back to the app, takes the server's if it is newer, unless this box is mid-edit.
export function Composer({ conversation, running, waiting, compacting, small, onSend, autofocus }) {
  const prefs = usePrefs();
  const key = `draft:${conversation}`;
  const [text, setText] = useState(() => (sb.keep(key) || {}).text || "");
  const seen = useRef(0);                                        // the server's time of the draft shown
  const unkept = useRef(null);                                   // text not yet on the server, or null
  const timer = useRef(0);
  const drafts = useRef(null);                                   // {push: keep it now, soon: keep it after KEEP_AFTER}
  const [files, setFiles] = useState([]);                        // [{name, path, busy, error, folder, done, of}]
  const [problem, setProblem] = useState("");
  const [stopping, setStopping] = useState(false);
  const [hearing, setHearing] = useState("");                    // the microphone: "", "recording", or "writing" it down
  const area = useRef(null), picker = useRef(null), folderPicker = useRef(null), tools = useRef(null);
  useEffect(() => { if (!running) setStopping(false); }, [running]);

  useEffect(() => {
    const local = sb.keep(key) || {};
    setText(local.text || ""); setFiles([]); setProblem("");
    seen.current = local.seen || 0;
    unkept.current = local.dirty ? local.text || "" : null;
    const push = () => {                                         // what is written here, to the server
      clearTimeout(timer.current);
      const said = unkept.current;
      if (said === null) return Promise.resolve();
      unkept.current = null;
      return sb.call("keep_draft", { conversation, text: said }).then((r) => {
        seen.current = Math.max(seen.current, r.at);
        if (unkept.current === null) sb.keep(key, said ? { text: said, seen: seen.current } : undefined);
      }, () => { if (unkept.current === null) unkept.current = said; });   // kept here; sent with the next change
    };
    const pull = () => {                                         // the server's, if newer and this box is not mid-edit
      if (unkept.current !== null) return;
      sb.call("draft", { conversation }).then((d) => {
        if (unkept.current !== null || d.at <= seen.current) return;
        seen.current = d.at;
        setText(d.text);
        sb.keep(key, d.text ? { text: d.text, seen: d.at } : undefined);
      }, () => {});
    };
    drafts.current = { push, soon: () => { clearTimeout(timer.current); timer.current = setTimeout(push, KEEP_AFTER); } };
    push().then(pull);                                           // what was left unsent here first
    const back = () => (document.hidden ? push() : pull());
    document.addEventListener("visibilitychange", back);
    return () => { document.removeEventListener("visibilitychange", back); push(); };
  }, [key]);
  useLayoutEffect(() => {                                        // grow with the text
    const el = area.current;
    if (!el) return;
    const box = el.parentElement;                                // held at its size while the text is measured, so
    box.style.minHeight = `${box.offsetHeight}px`;               // the column above never grows for a moment (its
    el.style.height = "auto";                                    // scroll would be cut back, and stay cut: a jolt)
    el.style.height = `${Math.min(el.scrollHeight, 240)}px`;
    box.style.minHeight = "";
  }, [text]);
  useEffect(() => {                                              // the keys come here: when the chat opens, and when the
    if (!autofocus || !matchMedia("(pointer: fine)").matches) return undefined;   // shell shows the page again (it is
    const take = () => {                                         // only once this frame has the keys: asking before
      if (area.current && document.hasFocus() && (!document.activeElement || document.activeElement === document.body)) area.current.focus();
    };                                                           // is refused (and said so in the console)
    take();                                                      // kept loaded, and may have been loaded unseen, when
    addEventListener("focus", take);                             // the browser lets no page take the keys by itself)
    return () => removeEventListener("focus", take);
  }, [conversation]);

  const change = (v, now = false) => {
    setText(v);
    unkept.current = v;
    sb.keep(key, { text: v, seen: seen.current, dirty: true });
    if (now) drafts.current.push(); else drafts.current.soon();
  };
  const ready = files.filter((f) => f.path);
  const empty = !text.trim() && !ready.length;
  const busy = files.some((f) => f.busy);

  // A message to the chat; back() puts it where it can be sent again, if it could not be.
  const post = async (said, paths, back) => {
    const mine = onSend ? onSend(said, paths) : null;
    try {
      const { id } = await sb.call("send", { conversation, text: said, attachments: paths });
      if (mine) mine.sent(id);
    } catch (e) {
      if (mine) mine.failed();
      back();
      setProblem(e.message);
    }
  };
  const send = async () => {
    if (empty || busy || compacting) return;
    const said = text, paths = ready.map((f) => f.path);
    change("", true);
    setFiles([]);
    setProblem("");
    await post(said, paths, () => change(said));
  };
  const stop = () => {
    setStopping(true);
    sb.call("halt", { conversation }).then((stopped) => { if (!stopped) setStopping(false); },
      (e) => { setStopping(false); setProblem(e.message); });
  };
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
        const got = await sendFile(file, (part) => sb.call("attach", { name: file.name, ...part }));
        done({ path: got.path, busy: false });
      } catch (e) {
        done({ busy: false, error: e.message });
      }
    }
  };
  // items: [{file, under}], under the folder's own folders ("src/util"), each sent with the group's id.
  const attachFolder = async (name, items) => {
    if (!items.length) return;
    if (items.length > FOLDER_MOST) {
      setProblem(`${name} holds ${items.length} files; a folder of at most ${FOLDER_MOST} can be attached. `
        + "Put it in the workspace with the explorer, and tell the agent where it is.");
      return;
    }
    const entry = { id: Math.random(), name, path: "", busy: true, error: "", folder: true, done: 0, of: items.length };
    setFiles((f) => [...f, entry]);
    const done = (patch) => setFiles((f) => f.map((x) => (x.id === entry.id ? { ...x, ...patch } : x)));
    const group = `${Date.now().toString(36)}${Math.random().toString(36).slice(2)}`;
    let path = "", failed = 0, last = "";
    for (const [i, { file, under }] of items.entries()) {
      try {
        const got = await sendFile(file, (part) => sb.call("attach", { name: file.name, folder: name, under, group, ...part }));
        path = got.folder;
      } catch (e) {
        failed += 1;
        last = `${under ? `${under}/` : ""}${file.name}: ${e.message}`;
      }
      done({ done: i + 1 });
    }
    done({ busy: false, path, error: failed ? `${failed} of ${items.length} files could not be attached (${last})` : "" });
  };
  const pickedFolder = (list) => {                               // a picker's files carry "name/src/util/a.js"
    const items = [...list].map((file) => {
      const parts = (file.webkitRelativePath || file.name).split("/");
      return { top: parts[0], file, under: parts.slice(1, -1).join("/") };
    });
    if (items.length) attachFolder(items[0].top, items);
  };
  const drop = (e) => {
    if (!e.dataTransfer || !e.dataTransfer.files.length) return;
    e.preventDefault();
    const entries = [...e.dataTransfer.items].map((i) => i.webkitGetAsEntry && i.webkitGetAsEntry()).filter(Boolean);
    if (!entries.some((en) => en.isDirectory)) { attach([...e.dataTransfer.files]); return; }   // read now: the drop's items go after it
    const loose = entries.filter((en) => en.isFile);
    Promise.all(loose.map((en) => new Promise((ok, no) => en.file(ok, no)))).then(attach, (err) => setProblem(err.message));
    for (const dir of entries.filter((en) => en.isDirectory)) {
      walk(dir, "").then((all) => attachFolder(dir.name, all.map(({ file, under }) => ({ file, under: under.split("/").slice(1).join("/") }))),
        (err) => setProblem(`Could not read ${dir.name}: ${err.message}`));
    }
  };
  // The microphone: the shell records (a page may not), the recording goes to uploads as an attachment would, and
  // what was said is written down by the voice model. Tapped (a click, or Enter on the button), the bar's own Stop
  // ends it and what was said is added to the end of the message, to be read before it is sent. Held (the finger or
  // the mouse kept down past HOLD_MS, the same for both), the shell's bar covers the buttons and stands for the one
  // pressed: let go on the bar and it is sent at once as a message of its own, the draft and its attachments left as
  // they are; let go off it and it is dropped. The shell judges which, by where this page says the pointer is. Recording
  // starts at the press, before it is known which it is, so the first words are not lost. The recording is deleted
  // once written down; one that could not be stays in uploads.
  const press = useRef(null);                                    // the press on the microphone: {id, held, timer}
  const sending = useRef(false);                                 // it was let go held: what was said is sent
  const add = (said) => {
    const now = area.current ? area.current.value : text;
    change(!now || /\s$/.test(now) ? now + said : `${now} ${said}`);
  };
  const dictate = async (held) => {
    if (hearing) return;
    sending.current = false;
    setProblem("");
    setHearing("recording");
    let path = "";
    try {
      const file = await sb.record({ most: RECORD_MOST, over: tools.current, held });  // it covers the buttons while it listens
      if (!file) return;
      const sends = sending.current;
      setHearing("writing");
      path = (await sendFile(file, (part) => sb.call("attach", { name: file.name, ...part }))).path;
      const { text: said } = await sb.call("dictate", { path });
      if (!said) { if (sends) setProblem("Nothing was heard, so nothing was sent."); return; }
      if (sends) post(said, [], () => add(said));
      else { add(said); if (area.current) area.current.focus(); }
    } catch (e) {
      setProblem(path ? `${e.message} (the recording is kept: ${path})` : e.message);
    } finally {
      press.current = null;
      setHearing("");
    }
  };
  const steer = (state, e) => sb.recording(state, e && { x: e.clientX, y: e.clientY }).catch(() => {});   // one over has nothing to steer
  const pressed = (e) => {
    if (e.button !== 0 || hearing) return;
    e.preventDefault();                                          // no focus ring, no selection or menu on a long press
    e.currentTarget.setPointerCapture(e.pointerId);
    const p = { id: e.pointerId, held: false };
    p.timer = setTimeout(() => { p.held = true; steer("hold"); }, HOLD_MS);
    press.current = p;
    dictate(true);
    steer("at", e);
  };
  const dragged = (e) => {
    const p = press.current;
    if (p && p.id === e.pointerId && p.timer) steer("at", e);
  };
  const released = (e, cancelled) => {
    const p = press.current;
    if (!p || p.id !== e.pointerId || !p.timer) return;
    clearTimeout(p.timer);
    p.timer = 0;
    const state = cancelled ? "cancel" : p.held ? "release" : "tap";
    if (state === "release") sending.current = true;
    steer(state);
  };
  const paste = (e) => { const f = [...(e.clipboardData ? e.clipboardData.files : [])]; if (f.length) { e.preventDefault(); attach(f); } };

  const action = running && empty
    ? html`<button type="button" class="send stop" aria-label=${stopping ? "Stopping" : "Stop"} title=${stopping ? "Stopping" : "Stop"}
        disabled=${stopping} onClick=${stop}>${stopping ? html`<span class="sb-spinner" aria-hidden="true"></span>` : html`<${Icon} name="stop" />`}</button>`
    : compacting
      ? html`<button type="button" class="send" aria-label="Compacting: send once it is done" title="Compacting this chat: send once it is done"
          disabled><span class="sb-spinner" aria-hidden="true"></span></button>`
      : html`<button type="button" class="send" aria-label=${running ? "Send (it joins the answer being worked on)" : "Send"}
        title=${running ? "Send: the answer being worked on takes it in" : "Send"} disabled=${empty || busy} onClick=${send}><${Icon} name="arrow-up" /></button>`;

  return html`<div class=${`composer${small ? " small" : ""}`} onDragOver=${(e) => e.preventDefault()} onDrop=${drop}>
    ${files.length ? html`<div class="attached">${files.map((f) => html`<span key=${f.id} class=${`chip file-chip${f.error ? " bad" : ""}`}>
      <button type="button" class="chip-name" disabled=${!f.path} onClick=${() => (f.folder ? openFolder(f.path) : viewFile(f.path))}
        title=${f.error ? `${f.name}: ${f.error}` : f.path ? `${f.name} (open it)` : `${f.name} (on its way)`}>
        ${f.busy ? html`<span class="sb-spinner" aria-hidden="true"></span>` : f.folder ? html`<${Icon} name="folder" />` : null}<span class="chip-text">${f.folder
          ? `${f.name}/ ${f.busy ? `${f.done} of ${f.of}` : `${f.of} ${f.of === 1 ? "file" : "files"}`}` : f.name}</span></button>
      <button type="button" class="chip-x" aria-label=${`Remove ${f.name}`} title="Take it off"
        onClick=${() => setFiles((all) => all.filter((x) => x.id !== f.id))}>x</button>
    </span>`)}</div>` : null}
    <textarea ref=${area} rows="1" value=${text} placeholder=${small ? "Message this task" : "Message Second Brain"}
      onInput=${(e) => change(e.currentTarget.value)} onKeyDown=${key_} onPaste=${paste}></textarea>
    ${problem ? html`<p class="problem" role="alert">${problem}</p>` : null}
    <div class="tools" ref=${tools}>
      ${matchMedia("(pointer: fine)").matches
        ? html`<${Popover} class="attach" trigger="tool" title="Attach files or a folder" label=${html`<${Icon} name="plus" />`}>
            ${(close) => html`
              <button type="button" role="menuitem" onClick=${() => { close(); picker.current.click(); }}><${Icon} name="file" /><span>File</span></button>
              <button type="button" role="menuitem" onClick=${() => { close(); folderPicker.current.click(); }}><${Icon} name="folder" /><span>Folder</span></button>`}
          <//>
          <input ref=${folderPicker} type="file" webkitdirectory hidden onChange=${(e) => { pickedFolder(e.currentTarget.files); e.currentTarget.value = ""; }} />`
        : html`<button type="button" class="tool" aria-label="Attach files" title="Attach files" onClick=${() => picker.current.click()}><${Icon} name="plus" /></button>`}
      <input ref=${picker} type="file" multiple hidden onChange=${(e) => { attach([...e.currentTarget.files]); e.currentTarget.value = ""; }} />
      ${small ? null : html`
        <button type="button" class="tool mic" disabled=${hearing === "writing"}
          onPointerDown=${pressed} onPointerMove=${dragged} onPointerUp=${(e) => released(e, false)}
          onPointerCancel=${(e) => released(e, true)} onLostPointerCapture=${(e) => released(e, true)}
          onContextMenu=${(e) => e.preventDefault()} onClick=${(e) => { if (e.detail === 0) dictate(false); }}
          aria-label=${hearing === "writing" ? "Writing down what you said" : "Speak: tap to write it into the message, hold to send it"}
          title=${hearing === "writing" ? "Writing down what you said" : "Tap: speak into the message. Hold: speak, and it is sent when you let go (let go off the bar to cancel)"}>
          ${hearing === "writing" ? html`<span class="sb-spinner" aria-hidden="true"></span>` : html`<${Icon} name="mic" />`}</button>
        <${ModePicker} onProblem=${setProblem} />`}
      <span class="gap"></span>
      ${small ? null : html`<${ModelPicker} conversation=${conversation} running=${running || waiting} compacting=${compacting} onProblem=${setProblem} />`}
      ${action}
    </div>
  </div>`;
}

// A button that opens a menu (rounded, as the composer it belongs to; above it, or with class "below" under it), closed by a choice, Escape or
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

// Both pickers show the choice at once, and go back to what the server has if it was not taken (onProblem says why;
// a mode the person refused when asked says nothing).
function ModePicker({ onProblem }) {
  const [modes, setModes] = useState([]);
  const load = () => sb.call("modes").then(setModes, () => {});
  useEffect(() => {
    load();
    const back = () => { if (!document.hidden) load(); };
    document.addEventListener("visibilitychange", back);
    return () => document.removeEventListener("visibilitychange", back);
  }, []);
  const current = modes.find((m) => m.current);
  const choose = (name) => {
    setModes((all) => all.map((m) => ({ ...m, current: m.name === name })));
    sb.call("choose_mode", { name }).then(load, (e) => { load(); if (e.code !== "refused") onProblem(e.message); });
  };
  return html`<${Popover} class="modes" onOpen=${load} title="Approval mode: what may happen without asking you"
    label=${html`<${Icon} name="shield" /><span>${current ? capital(current.name) : "Mode"}</span><${Icon} name="chevron-down" class="chev" />`}>
    ${(close) => modes.map((m) => html`<button type="button" role="menuitemradio" aria-checked=${m.current}
      onClick=${() => { close(); choose(m.name); }}>
      <span class="pick-text"><span class="pick-name">${capital(m.name)}${m.provider && m.provider !== "kernel" ? html` <span class="muted">(${m.provider})</span>` : null}</span>
      ${m.description ? html`<span class="pick-detail">${m.description}</span>` : null}</span>
      ${m.current ? html`<${Icon} name="check" class="pick-on" />` : null}
    </button>`)}
  <//>`;
}

// 950, 1.2K, 42K, 4.5M: a token count, short (whole units from 10 up).
function short(n) {
  for (const [size, unit] of [[1e9, "B"], [1e6, "M"], [1e3, "K"]]) {
    if (n >= size) return `${(n / size).toFixed(n >= size * 10 ? 0 : 1).replace(/\.0$/, "")}${unit}`;
  }
  return String(n);
}

// The chat's model. Its menu: first how full this chat is for that model, and "compact", which summarizes its older
// part now (the agent also does it by itself, near the limit); then the profiles to choose from; last, the Models and
// Token usage pages, each a popup.
function ModelPicker({ conversation, running, compacting: summarizing, onProblem }) {
  const [got, setGot] = useState(null);
  const [tok, setTok] = useState(null);                    // {used, limit, compacted}
  const [compacting, setCompacting] = useState(false);
  const [said, setSaid] = useState("");                    // what the last compact answered, or its error
  const load = () => sb.call("models", { conversation }).then(setGot, () => {});
  const count = () => sb.call("tokens", { conversation }).then(setTok, () => setTok(null));
  useEffect(() => { load(); setTok(null); setSaid(""); }, [conversation]);
  const manage = async () => { await sb.panel("/models?kind=llm"); load(); count(); };
  if (!got) return null;
  if (!got.profiles.length) return html`<button type="button" class="tool pick" onClick=${manage}>Add a model</button>`;
  const fallback = got.profiles.find((p) => p.default) || got.profiles[0];
  const shown = got.chosen || (fallback ? fallback.name : "");
  const choose = (profile) => {
    setGot((g) => ({ ...g, chosen: profile }));
    sb.call("choose_model", { conversation, profile }).then(load, (e) => { load(); onProblem(e.message); }).then(count);
  };
  const compact = async () => {
    setCompacting(true);
    setSaid("");
    try {
      const done = await sb.call("compact", { conversation });
      if (!done.compacted) setSaid("too little to compact yet");
    } catch (e) {
      setSaid(e.message);
    }
    setCompacting(false);
    count();
  };
  const folding = compacting || summarizing;                 // this device's compact, or one seen on the chat
  const fill = !tok ? "..." : tok.compacted ? "compacted"
    : !tok.used ? "nothing sent yet"
    : tok.limit ? `${short(tok.used)} of ${short(tok.limit)}` : short(tok.used);
  return html`<${Popover} class="models" onOpen=${() => { load(); count(); setSaid(""); }} title="The model this chat uses"
    label=${html`<span>${shown}</span><${Icon} name="chevron-down" class="chev" />`}>
    ${(close) => [
      html`<div class="pick-usage">
        <span class="muted">This chat</span>
        <span class="pick-fill" title=${tok && tok.compacted ? "Its size shows after the next reply" : tok && tok.used ? `${tok.used.toLocaleString()} tokens in its latest model call${tok.limit
          ? `, ${Math.round((100 * tok.used) / tok.limit)}% of what the model reads` : ""}` : ""}>${folding
          ? html`<span class="sb-spinner" aria-hidden="true"></span> compacting...` : said || fill}</span>
        ${tok && tok.used && !folding && !said ? html`<button type="button" class="pick-act" disabled=${running}
          title=${running ? "Once the agent stops working, it can compact" : "Summarize the older part of this chat now, so the model reads less of it (undo takes it back)"}
          onClick=${compact}>compact</button>` : null}
      </div>`,
      ...got.profiles.map((p) => {
        const on = got.chosen ? got.chosen === p.name : p.default;
        return html`<button type="button" role="menuitemradio" aria-checked=${on}
          onClick=${() => { close(); choose(p.default ? "" : p.name); }}>
          <span class="pick-text"><span class="pick-name">${p.name}${p.default ? html` <span class="muted">(default)</span>` : null}</span>
          <span class="pick-detail">${p.model}</span></span>
          ${on ? html`<${Icon} name="check" class="pick-on" />` : null}
        </button>`;
      }),
      html`<div class="pick-foot">
        <button type="button" onClick=${() => { close(); manage(); }}>Manage models...</button>
        <button type="button" onClick=${() => { close(); sb.panel("/llm/usage"); }}>Token usage...</button>
      </div>`,
    ]}
  <//>`;
}

// A dropped file or folder (a FileSystemEntry) as [{file, under}], under being the folders it was in ("name/src").
async function walk(entry, under) {
  if (entry.isFile) return [{ file: await new Promise((ok, no) => entry.file(ok, no)), under }];
  const inside = under ? `${under}/${entry.name}` : entry.name;
  const reader = entry.createReader();
  const out = [];
  for (;;) {                                       // a folder is read a batch at a time, until a batch is empty
    const batch = await new Promise((ok, no) => reader.readEntries(ok, no));
    if (!batch.length) return out;
    for (const child of batch) out.push(...await walk(child, inside));
  }
}
