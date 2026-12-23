// Second Brain itself, as this browser knows it: "" while it runs, "updating" while an update asked for here goes on,
// "quitting" and "restarting" from the moment it said it would, and "off" once it is gone. Home's map shows it
// (cells.js). A connection lost without a word (no network, a crash) is not one of these: the bar says that.

import { health } from "./api.js";
import * as events from "./events.js";

const ASK = 700;                       // ms between two looks at whether it is back from a restart
const PATIENCE = 90000;                // ms a restart may take before it counts as off
const DOUBT = 15000;                   // ms after which one that said it would stop, and is still there, did not

const watchers = new Set();
let now = "";
let lost = false;                      // the connection went, since it said so
let timer = 0, doubt = 0, asking = false;

export const state = () => now;

// fn(state, the one before) whenever it changes; returns a function that stops it.
export function follow(fn) {
  watchers.add(fn);
  return () => watchers.delete(fn);
}

function set(next) {
  if (next === now) return;
  const was = now;
  now = next;
  for (const fn of [...watchers]) fn(now, was);
}

// It said it is about to stop, or to start again.
export function stopping(restart) {
  if (now === "quitting" || now === "restarting" || now === "off") return;
  lost = false;
  clearTimeout(doubt);
  doubt = setTimeout(() => { if (!lost) set(""); }, DOUBT);
  set(restart ? "restarting" : "quitting");
}

export function updating(on) {
  if (on && !now) set("updating");
  else if (!on && now === "updating") set("");
}

// Until it is back from a restart, ask more often than the browser would by itself.
function look() {
  clearInterval(timer);
  const since = Date.now();
  timer = setInterval(async () => {
    if (now !== "restarting" || Date.now() - since > PATIENCE) {
      clearInterval(timer);
      if (now === "restarting") set("off");
      return;
    }
    if (asking || document.hidden) return;
    asking = true;
    await health().then(() => { if (events.state() !== "online") events.connect(); }, () => {});
    asking = false;
  }, ASK);
}

events.on("stopping", ({ restart }) => stopping(restart));
events.onState((connection) => {
  if (connection === "online" || lost || (now !== "quitting" && now !== "restarting")) return;
  lost = true;
  if (now === "quitting") set("off");
  else look();
});
events.on("hello", () => {             // it is there: a new one, if the old one's connection went
  if (now && now !== "updating" && lost) set("");
});
