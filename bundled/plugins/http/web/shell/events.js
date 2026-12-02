// The one event stream of this device. Every event carries an id; a reconnect sends the last one seen and the
// server replays what was missed, or sends a snapshot (then listeners replace what they held).

import { token } from "./api.js";

const listeners = new Map();          // type -> Set of functions
const watchers = new Set();           // connection-state functions
let source = null;
let last = "";                        // the id of the last event seen
let current = "connecting";
let tries = 0;
let timer = 0;
let hiddenAt = 0;

// fn(item, id): every event of that type, with its id (an event replayed after a reconnect has the same id).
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
  if (next === current) return;
  current = next;
  for (const fn of watchers) fn(current);
}

export function connect() {
  clearTimeout(timer);
  if (source) source.close();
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
    if (event.lastEventId) last = event.lastEventId;
    let item;
    try {
      item = JSON.parse(event.data);
    } catch {
      return;
    }
    for (const fn of listeners.get(item.type) || []) {
      try {
        fn(item, event.lastEventId);
      } catch (error) {
        console.error(error);
      }
    }
  };
  opened.onerror = () => {
    if (opened !== source) return;
    if (opened.readyState === EventSource.CLOSED) {      // an HTTP error: the browser gives up, so we try again later
      setState("offline");
      timer = setTimeout(connect, Math.min(30000, 1000 * 2 ** tries++));
    } else {                                             // the browser reconnects by itself, with Last-Event-ID
      setState(navigator.onLine === false ? "offline" : "catching up");
    }
  };
}

// iOS drops connections while the app is in the background, and may leave the stream looking open:
// coming back after a few seconds always reconnects (and is sent what was missed).
document.addEventListener("visibilitychange", () => {
  if (document.visibilityState === "hidden") {
    hiddenAt = Date.now();
  } else if (source && (source.readyState !== EventSource.OPEN || Date.now() - hiddenAt > 5000)) {
    tries = 0;
    connect();
  }
});
addEventListener("online", () => {
  if (source) {
    tries = 0;
    connect();
  }
});
addEventListener("offline", () => setState("offline"));
