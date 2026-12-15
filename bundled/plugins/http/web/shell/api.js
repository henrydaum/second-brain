// Calls to the http plugin's API, with the token if this device has one.
// The token is kept on the device only (an iOS home-screen app has storage of its own, apart from Safari's).
// Every POST carries an id made here (Idempotency-Key). A call whose answer was lost on the way (the phone changed
// networks) is sent again with the same id, a few times, and the server does it only once.

const KEY = "sb.token";
const RETRIES = [500, 1500, 4000];    // ms to wait before each new try, when Second Brain could not be reached
let unauthorized = () => {};

// What the shell's files were when this tab loaded: the server writes it into the shell's HTML (and says what they
// are now in every "hello"; main.js compares).
export const web = (document.querySelector('meta[name="sb-web"]') || {}).content || "";

export class CallError extends Error {
  constructor(message, code, status) {
    super(message);
    this.code = code;
    this.status = status;
  }
}

export function token() {
  return localStorage.getItem(KEY) || "";
}

export function setToken(value) {
  if (value) localStorage.setItem(KEY, value);
  else localStorage.removeItem(KEY);
}

// A link may carry ?token=...: keep it, and take it out of the address bar.
export function takeTokenFromUrl() {
  const url = new URL(location.href);
  const given = url.searchParams.get("token");
  if (given === null) return;
  setToken(given);
  url.searchParams.delete("token");
  history.replaceState(history.state, "", url.pathname + url.search + url.hash);
}

export function whenUnauthorized(fn) {
  unauthorized = fn;
}

// An id for one call: random, and made without crypto.randomUUID, which a phone on a plain http address lacks.
export function newId() {
  return Array.from(crypto.getRandomValues(new Uint8Array(16)), (b) => b.toString(16).padStart(2, "0")).join("");
}

async function request(path, body, keepalive = false) {
  const headers = {};
  if (token()) headers.Authorization = `Bearer ${token()}`;
  if (body !== undefined) {
    headers["Content-Type"] = "application/json";
    headers["Idempotency-Key"] = newId();
  }
  let reply;
  for (let i = 0; ; i++) {
    try {
      reply = await fetch(path, {
        method: body === undefined ? "GET" : "POST",
        headers,
        body: body === undefined ? undefined : JSON.stringify(body),
        cache: "no-store",
        keepalive,
      });
      break;
    } catch {
      if (i >= RETRIES.length) throw new CallError("Second Brain could not be reached", "unreachable", 0);
      await new Promise((resolve) => setTimeout(resolve, RETRIES[i]));
    }
  }
  let data = null;
  try {
    data = await reply.json();
  } catch {
    data = null;
  }
  if (!reply.ok) {
    const error = new CallError((data && data.error) || `Second Brain answered ${reply.status}`,
      (data && data.code) || "error", reply.status);
    if (reply.status === 401) unauthorized(error);
    throw error;
  }
  return data;
}

// One of the kernel's calls the http plugin offers: call("plugins", "list").
export async function call(capability, method, args = {}) {
  return (await request(`/api/${capability}/${method}`, args)).value;
}

export const health = () => request("/api/health");
export const snapshot = () => request("/api/snapshot");
export const answer = (id, body) => request(`/api/dialogs/${encodeURIComponent(id)}`, body);
export const pages = () => request("/api/pages");
// A page, ready to open in one request: {key (to its files), base (its folder's address), stamp, title, html (its
// index.html), modules (its own module scripts, found from index.html by their imports: fetched at once)}.
export const openPage = (plugin, page) => request("/api/frames", { plugin, page });
export const pageStamp = (plugin, page) => request(`/api/pages/${encodeURIComponent(plugin)}/${encodeURIComponent(page)}`);

// A page's stream (sb.stream): open it on this browser's event connection, leave it, or claim them all on a new one.
export const openStream = (plugin, method, args, connection, member) =>
  request("/api/streams", { plugin, method, args, connection, member });
export const leaveStream = (id, member, closing = false) =>                  // closing: sent even as the tab closes
  request(`/api/streams/${encodeURIComponent(id)}/leave`, { member }, closing);
export const claimStreams = (connection, members) => request("/api/streams/claim", { connection, members });

// A page's socket (sb.socket), first step: its methods checked, and a ticket to open the WebSocket with. {ticket}
export const openSocket = (plugin, method, args, receiver) => request("/api/sockets", { plugin, method, args, receiver });

// An error in a page's script, for the log (where the agent that wrote the page can read it).
export const pageError = (plugin, page, message) =>
  request(`/api/pages/${encodeURIComponent(plugin)}/${encodeURIComponent(page)}/error`, { message });

// A page's sb.url: an address for the bytes a method of its own plugin (kind="page") returns. {url}
export const pageUrl = (plugin, page, method, args) => request("/api/urls", { plugin, page, method, args });

// A page's sb.call: a method of its own plugin marked kind="page".
export async function pageCall(plugin, method, args) {
  return (await request("/api/call", { plugin, method, args })).value;
}
