// Every plugin's pages (GET /api/pages: [{plugin, page, path, title, hidden, favorite, running, state, error}]),
// read once for the whole shell: frames.js (the favorites, kept loaded; a page whose plugin stopped), Home's tiles
// and the command bar follow this one list. It is read at start, and again when the server says a page or a plugin
// changed ("pages"), after a reconnect (a snapshot: what was missed), and when Home is seen again (again()).
// Reads asked for while one is on its way make one more, after it.

import { call, pages as fetchPages } from "./api.js";
import * as events from "./events.js";

export const FAVORITES = 3;           // pages starred: the http plugin keeps no more
let list = null;
let reading = false;
let wanted = false;
let connected = false;
const watchers = new Set();

events.on("pages", again);
events.on("snapshot", () => {         // the first is the connection's start, read already; later ones a reconnect
  if (connected) again();
  connected = true;
});

// fn(list) now if it is read, and whenever it changes; returns a function that stops it.
export function follow(fn) {
  watchers.add(fn);
  if (list) fn(list);
  else if (!reading) again();
  return () => watchers.delete(fn);
}

export function again() {
  if (reading) {
    wanted = true;
    return;
  }
  reading = true;
  fetchPages().then(set, () => {}).finally(() => {
    reading = false;
    if (wanted) {
      wanted = false;
      again();
    }
  });
}

function set(next) {
  list = next;
  for (const fn of watchers) fn(list);
}

// Star a page ("/chat") or take its star away: shown everywhere at once, put back if the setting could not be
// written (then it throws why). The server tells every device ("pages"), whose lists follow.
export async function star(path) {
  const was = list;
  const starred = list.filter((p) => p.favorite).sort((a, b) => a.favorite - b.favorite).map((p) => p.path);
  const next = starred.includes(path) ? starred.filter((p) => p !== path) : [...starred, path].slice(0, FAVORITES);
  set(list.map((p) => ({ ...p, favorite: next.indexOf(p.path) + 1 })));
  try {
    await call("config", "write", { key: "http.favorites", value: next });
  } catch (error) {
    set(was);
    throw error;
  }
}
