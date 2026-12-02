// Calls to the http plugin's API, with the token if this device has one.
// The token is kept on the device only (an iOS home-screen app has storage of its own, apart from Safari's).

const KEY = "sb.token";
let unauthorized = () => {};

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

async function request(path, body) {
  const headers = {};
  if (token()) headers.Authorization = `Bearer ${token()}`;
  if (body !== undefined) headers["Content-Type"] = "application/json";
  let reply;
  try {
    reply = await fetch(path, {
      method: body === undefined ? "GET" : "POST",
      headers,
      body: body === undefined ? undefined : JSON.stringify(body),
      cache: "no-store",
    });
  } catch {
    throw new CallError("Second Brain could not be reached", "unreachable", 0);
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
export const answer = (id, body) => request(`/api/dialogs/${encodeURIComponent(id)}`, body);
export const ask = (question) => request("/api/ask", question);
export const pages = () => request("/api/pages");
export const frameKey = (plugin, page) => request("/api/frames", { plugin, page });
export const pageStamp = (plugin, page) => request(`/api/pages/${encodeURIComponent(plugin)}/${encodeURIComponent(page)}`);

// A page's sb.call: a method of its own plugin marked kind="page".
export async function pageCall(plugin, method, args) {
  return (await request("/api/call", { plugin, method, args })).value;
}
