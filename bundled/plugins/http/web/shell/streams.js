// Pages' streams (sb.stream): a method of the page's plugin that yields, read item by item. The http plugin reads
// it on a thread of its own and sends the items on this browser's event connection (live events: "stream",
// "stream_end"), only to the connections reading it; a shared one (a follow) is read once for every page that opens
// it. Each reading here is a "member", with the number of the next item it expects.
//
// After a reconnect (or another tab took the connection over), the new connection's "hello" arrives: every member
// is claimed for it, with the next item it expects, and the server sends again what went to the old one (it keeps
// each stream's last 1,000 items), and the end if it came meanwhile. Only a member whose stream is gone, or went
// further than that, ends with the code "interrupted": its page opens it again (and reads again what it shows).
// A tab that closes leaves its streams as it goes.

import { claimStreams, leaveStream, newId, openStream, CallError } from "./api.js";
import * as events from "./events.js";

const EARLY = 200;                    // a stream's last events kept a while, for an opening that has not answered yet
const members = new Map();            // member -> {id: the stream's, next: the n expected, sink: {items(list), end(error)}}
const early = new Map();              // stream id -> its events that came before the open answered
let connection = "";
let waiting = [];                     // opens waiting for a connection

export function start() {
  events.on("hello", (event) => {
    if (event.connection === connection) return;
    connection = event.connection;
    for (const go of waiting.splice(0)) go();
    claim();
  });
  events.on("stream", route);
  events.on("stream_end", route);
  addEventListener("pagehide", () => {
    for (const [member, m] of members) leaveStream(m.id, member, true).catch(() => {});
  });
  addEventListener("pageshow", (event) => {          // back from the browser's cache: what it read was left at pagehide
    if (event.persisted) for (const member of [...members.keys()]) stop(member, "the page was put away");
  });
}

function nextHello() {
  return new Promise((resolve, reject) => {
    waiting.push(resolve);
    setTimeout(() => reject(new CallError("Second Brain could not be reached", "unreachable", 0)), 20000);
  });
}

// Open 'method' of 'plugin' as a stream for a page: resolves to its member, once it reads; the sink gets its
// items, then end(error or null). Rejects as a call does (not found, refused, busy).
export async function open(plugin, method, args, sink) {
  for (let tried = false; ; tried = true) {
    if (!connection) await nextHello();
    const member = newId();
    const sent = connection;
    let opened;
    try {
      opened = await openStream(plugin, method, args, sent, member);
    } catch (error) {
      if (error.code !== "not_connected" || tried) throw error;
      if (connection === sent) await nextHello();      // that connection just died: open on the next one
      continue;
    }
    const m = { id: opened.id, next: opened.n, sink };
    members.set(member, m);
    for (const event of early.get(opened.id) || []) if (members.has(member)) take(member, m, event);
    if (connection !== sent && members.has(member)) claim([member]);   // the connection changed while it opened
    return member;
  }
}

// The page stopped reading (its loop ended early, or the page went away).
export function close(member) {
  const m = members.get(member);
  if (!m) return;
  members.delete(member);
  leaveStream(m.id, member).catch(() => {});
}

function route(event) {
  for (const [member, m] of [...members]) if (m.id === event.id) take(member, m, event);
  let kept = early.get(event.id);                      // for an opening of this tab's that has not answered yet
  if (!kept) {
    early.set(event.id, kept = []);
    setTimeout(() => early.delete(event.id), 10000);
  }
  kept.push(event);
  if (kept.length > EARLY) kept.shift();
}

function take(member, m, event) {
  if (event.type === "stream_end") {
    members.delete(member);
    return m.sink.end(event.error ? { message: event.error, code: event.code || "error" } : null);
  }
  if (event.n > m.next) return stop(member, "some of its items were lost on the way");
  const items = event.items.slice(m.next - event.n);   // without those it had already
  if (!items.length) return;
  m.next += items.length;
  m.sink.items(items);
}

function stop(member, why) {
  const m = members.get(member);
  if (!m) return;
  close(member);
  m.sink.end({ message: `the stream was interrupted: ${why}; open it again`, code: "interrupted" });
}

// A new connection: every stream read here (or only these members) comes on it from now on, from what it missed.
async function claim(only) {
  const asked = {};
  for (const [member, m] of members) if (!only || only.includes(member)) asked[member] = { id: m.id, next: m.next };
  if (!Object.keys(asked).length) return;
  const sent = connection;
  let found = null;
  try {
    found = (await claimStreams(sent, asked)).streams;
  } catch {
    found = null;
  }
  if (connection !== sent) return claim(only);         // it changed again meanwhile: claim them on the newest
  for (const member of Object.keys(asked)) {
    if (!found) stop(member, "Second Brain could not be reached");
    else if (!found[member]) stop(member, "it went on past what Second Brain keeps, or was closed, while the connection changed");
  }
}
