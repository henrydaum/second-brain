// Pages' streams (sb.stream): a method of the page's plugin that yields, read item by item. The http plugin reads
// it on a thread of its own and sends the items on this browser's event connection (live events: "stream",
// "stream_end"), only to the connections reading it; a shared one (a follow) is read once for every page that opens
// it. Each reading here is a "member", with the number of the next item it expects.
//
// After a reconnect (or another tab took the connection over), the new connection's "hello" arrives: every member
// is claimed for it. Items sent to the old one are lost, so a member whose stream went past what it saw, or whose
// stream is gone, ends with the code "interrupted": its page opens it again (and reads again what it shows).

import { claimStreams, leaveStream, newId, openStream, CallError } from "./api.js";
import * as events from "./events.js";

const EARLY = 200;                    // items kept for a stream whose opening has not answered yet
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
}

// Open 'method' of 'plugin' as a stream for a page: resolves to its member, once it reads; the sink gets its
// items, then end(error or null). Rejects as a call does (not found, refused, busy).
export async function open(plugin, method, args, sink) {
  if (!connection) {
    await new Promise((resolve, reject) => {
      waiting.push(resolve);
      setTimeout(() => reject(new CallError("Second Brain could not be reached", "unreachable", 0)), 20000);
    });
  }
  const member = newId();
  const { id, n } = await openStream(plugin, method, args, connection, member);
  const m = { id, next: n, sink };
  members.set(member, m);
  for (const event of early.get(id) || []) if (members.has(member)) take(member, m, event);
  return member;
}

// The page stopped reading (its loop ended early, or the page went away).
export function close(member) {
  const m = members.get(member);
  if (!m) return;
  members.delete(member);
  leaveStream(m.id, member).catch(() => {});
}

function route(event) {
  let mine = false;
  for (const [member, m] of [...members]) {
    if (m.id === event.id) {
      mine = true;
      take(member, m, event);
    }
  }
  if (!mine) {                                         // perhaps an opening of ours that has not answered yet
    const kept = early.get(event.id) || [];
    if (!kept.length) setTimeout(() => early.delete(event.id), 10000);
    if (kept.length < EARLY) kept.push(event);
    early.set(event.id, kept);
  }
}

function take(member, m, event) {
  if (event.type === "stream_end") {
    members.delete(member);
    return m.sink.end(event.error ? { message: event.error, code: event.code || "error" } : null);
  }
  if (event.n < m.next) return;                        // had it already
  if (event.n > m.next) return stop(member, "some of its items were lost on the way");
  m.next = event.n + event.items.length;
  m.sink.items(event.items);
}

function stop(member, why) {
  const m = members.get(member);
  if (!m) return;
  close(member);
  m.sink.end({ message: `the stream was interrupted: ${why}; open it again`, code: "interrupted" });
}

// A new connection: every stream read here comes on it from now on.
async function claim() {
  if (!members.size) return;
  const asked = Object.fromEntries([...members].map(([member, m]) => [member, m.id]));
  let found;
  try {
    found = (await claimStreams(connection, asked)).streams;
  } catch {
    for (const member of Object.keys(asked)) stop(member, "Second Brain could not be reached");
    return;
  }
  for (const [member, n] of Object.entries(found)) {
    const m = members.get(member);
    if (!m) continue;
    if (n === null) stop(member, "it ended or was closed while the connection was down");
    else if (n > m.next) stop(member, "items were sent while the connection was down");
  }
}
