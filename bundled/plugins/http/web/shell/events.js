// The one event stream of this browser. Every event carries an id; a reconnect sends the last one seen and the
// server replays what was missed, or sends a snapshot (then listeners replace what they held).
//
// One stream for all the tabs. Over HTTP/1.1 (localhost) a browser allows about six connections to one host,
// counted across every tab, and a stream holds one for good: the seventh tab would hang. So one tab holds the stream
// (a Web Lock) and passes each event to the others (a BroadcastChannel). The tab the person is looking at takes it
// over; when the holder closes, a waiting tab takes it. A new tab starts from a snapshot of its own (GET
// /api/snapshot), holding back what the holder passes on meanwhile, so the tabs already open are not disturbed.
// Where there are no Web Locks (a plain http address that is not localhost), every tab has its own stream.
// An event can arrive twice (a takeover, a replay): one whose id is not newer than the last seen is dropped.
// Live events ("live": true: hello, a stream's items) have no id; they are never replayed, nor dropped. A tab that
// joins asks the holder for the connection's "hello", which pages' streams are opened on. One that comes from another
// run of Second Brain than the last is given to listeners with "restarted": true.

import { snapshot, token } from "./api.js";

const LOCK = "sb-events";
const BEAT = 10000;                   // ms between the holding tab's beats to the others
const QUIET = 25000;                  // ms without a word from the holder before a tab on screen takes over
const listeners = new Map();          // type -> Set of functions
const watchers = new Set();           // connection-state functions
const channel = typeof BroadcastChannel === "function" ? new BroadcastChannel(LOCK) : null;
const shared = Boolean(channel && navigator.locks);
let source = null;
let last = "";                        // the id of the last event seen: "<series>.<n>"
let current = "connecting";
let tries = 0;
let timer = 0;
let hiddenAt = 0;
let started = false;
let holding = false;                  // this tab holds the stream
let waiting = null;                   // the AbortController of this tab's request for it, while it waits in line
let heardAt = Date.now();             // when the holding tab was last heard from
let held = null;                      // what the holder passed on while this tab fetched its snapshot
let hello = null;                     // the "hello" of the connection events come on now

// fn(item, id): every event of that type, with its id.
export function on(type, fn) {
  if (!listeners.has(type)) listeners.set(type, new Set());
  listeners.get(type).add(fn);
}

// "online", "catching up" (reconnecting) or "offline", now.
export function state() {
  return current;
}

// "online", "catching up" (reconnecting), "offline"; called at once with the state now.
export function onState(fn) {
  watchers.add(fn);
  fn(current);
}

function setState(next) {
  if (holding && channel) channel.postMessage({ kind: "state", state: next });
  if (next === current) return;
  current = next;
  for (const fn of watchers) fn(current);
}

function split(id) {
  const at = id.lastIndexOf(".");
  return [id.slice(0, at), Number(id.slice(at + 1))];
}

// Hand an event to its listeners, unless it was handed already.
function deliver(item, id) {
  if (id && last && item.type !== "snapshot") {
    const [series, n] = split(id);
    const [lastSeries, lastN] = split(last);
    if (series === lastSeries && n <= lastN) return;
  }
  if (id) last = id;
  if (item.type === "hello") {
    item.restarted = Boolean(hello && hello.run !== item.run);
    hello = item;
  }
  for (const fn of listeners.get(item.type) || []) {
    try {
      fn(item, id);
    } catch (error) {
      console.error(error);
    }
  }
}

// Start (or start again: a token was just given).
export function connect() {
  if (!shared) return open();
  if (!started) {
    started = true;
    channel.onmessage = heard;
    setInterval(beat, BEAT);
    return begin();
  }
  if (holding) open();
  else take(document.visibilityState === "visible");
}

// A new tab: what is open now, then the stream, held here if this tab is on screen (it goes on from the snapshot's
// id, so the others are only passed what is new). Unreachable: the stream's own snapshot will do instead.
async function begin() {
  held = [];
  let fresh = false;
  try {
    const { id, ...item } = await snapshot();
    deliver(item, id);
  } catch {
    fresh = true;
  }
  const waited = held;
  held = null;
  for (const [item, id] of waited) deliver(item, id);
  take(fresh || document.visibilityState === "visible");
  channel.postMessage({ kind: "ask" });                 // the holder's "hello", unless this tab is the holder now
}

// Ask for the stream: at once, from whoever holds it ('now'), or in line behind it.
function take(now) {
  if (holding || (!now && waiting)) return;
  if (waiting) waiting.abort();                         // jumping the line: leave it
  const line = now ? null : new AbortController();
  waiting = line;
  let held = false;
  navigator.locks.request(LOCK, now ? { steal: true } : { signal: line.signal }, () => {
    held = true;
    if (waiting === line) waiting = null;
    holding = true;
    open();
    return new Promise(() => {});                       // held until this tab closes, or another takes it
  }).catch(() => {}).then(() => {
    if (line && waiting === line) waiting = null;
    if (!held) return;                                  // left the line before its turn
    holding = false;                                    // taken by another tab: its events come from there
    shut();
    heardAt = Date.now();
    take(false);
  });
}

function shut() {
  clearTimeout(timer);
  if (source) source.close();
  source = null;
}

function open() {
  shut();
  const query = new URLSearchParams();
  if (token()) query.set("token", token());
  if (last) query.set("after", last);
  setState(navigator.onLine === false ? "offline" : "catching up");
  const opened = new EventSource(`/api/events?${query}`);
  source = opened;
  opened.onopen = () => {
    tries = 0;
    setState("online");
  };
  opened.onmessage = (event) => {
    let item;
    try {
      item = JSON.parse(event.data);
    } catch {
      return;
    }
    const id = item.live ? "" : event.lastEventId;      // a live event keeps the last id, without being one
    if (holding && channel) channel.postMessage({ kind: "event", id, item });
    deliver(item, id);
  };
  opened.onerror = () => {
    if (opened !== source) return;
    if (opened.readyState === EventSource.CLOSED) {      // an HTTP error: the browser gives up, so we try again later
      setState("offline");
      timer = setTimeout(open, Math.min(30000, 1000 * 2 ** tries++));
    } else {                                             // the browser reconnects by itself, with Last-Event-ID
      setState(navigator.onLine === false ? "offline" : "catching up");
    }
  };
}

// From the tab holding the stream.
function heard({ data }) {
  if (data && data.kind === "ask") {
    if (holding && hello) channel.postMessage({ kind: "event", id: "", item: hello });
    return;
  }
  if (holding || !data) return;
  heardAt = Date.now();
  if (data.kind === "event" && held) held.push([data.item, data.id]);
  else if (data.kind === "event") deliver(data.item, data.id);
  else if (data.kind === "state" && data.state !== current) {
    current = data.state;
    for (const fn of watchers) fn(current);
  }
}

// The holder says it is there; a tab on screen that has not heard from it in a while takes over (a browser may
// freeze a tab in the background).
function beat() {
  if (holding) channel.postMessage({ kind: "beat" });
  else if (document.visibilityState === "visible" && Date.now() - heardAt > QUIET) take(true);
}

// iOS drops connections while the app is in the background, and may leave the stream looking open:
// coming back after a few seconds always reconnects (and is sent what was missed).
document.addEventListener("visibilitychange", () => {
  if (document.visibilityState === "hidden") {
    hiddenAt = Date.now();
  } else if (shared && started && !holding) {
    take(true);                                          // the tab on screen holds the stream
  } else if (source && (source.readyState !== EventSource.OPEN || Date.now() - hiddenAt > 5000)) {
    tries = 0;
    open();
  }
});
addEventListener("online", () => {
  if (source) {
    tries = 0;
    open();
  }
});
addEventListener("offline", () => {
  if (!shared || holding) setState("offline");
});
