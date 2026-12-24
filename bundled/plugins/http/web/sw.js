// The service worker: the shell draws at once from this device, even with Second Brain unreachable.
// The shell's files and the kit's are answered from the device's copy, never asked of the server on the way. The
// server says what its files are now (a stamp, in every "hello"); when that is not what this tab was drawn from
// (main.js), the tab asks for a refresh: every file is fetched into a new copy named by the stamp, which replaces the
// old one whole, and the tabs are told, to offer a reload. /api and pages' own files are never touched, and
// neither is a page's frame (an opaque origin this worker does not serve; the browser keeps frame.html, whose address
// carries the stamp).
// Push notifications are push-sw.js's (with push.js, the only code that knows how a browser takes a push).
importScripts("/shell/push-sw.js");
const FIRST = "sb-shell-36";          // the copy made when this worker is installed; a refresh makes "sb-web-<stamp>"
const SHELL = [
  "/", "/manifest.webmanifest", "/favicon.ico", "/icon.png", "/kit/v1/fonts/jetbrains-mono-400.woff2",
  "/kit/v1/fonts/jetbrains-mono-600.woff2", "/kit/v1/fonts/second-brain-display.woff2", "/kit/v1/mark.svg", "/kit/v1/empty.svg", "/shell/shell.css", "/shell/main.js", "/shell/bar.js", "/shell/dom.js", "/shell/api.js", "/shell/events.js", "/shell/router.js", "/shell/keep.js",
  "/shell/dialogs.js", "/shell/signal.js", "/shell/drawings.js", "/shell/activity.js", "/shell/picker.js", "/shell/recorder.js", "/shell/notices.js", "/shell/home.js", "/shell/cells.js", "/shell/foam.js", "/shell/wires.js", "/shell/skin.js", "/shell/scenes.js", "/shell/cards.js", "/shell/power.js", "/shell/scheme.js", "/shell/scheme-first.js", "/shell/commands.js",
  "/kit/v1/dom.js", "/kit/v1/shapes.js", "/kit/v1/form.js", "/kit/v1/form.css", "/kit/v1/base.css", "/kit/v1/tokens.css",
  "/kit/v1/ui.css", "/kit/v1/ui.js", "/kit/v1/icons.js", "/kit/v1/preact.js", "/kit/v1/code.js", "/kit/v1/markdown.js",
  "/shell/frames.js", "/shell/pages.js", "/shell/sb.js", "/shell/streams.js", "/shell/push.js",
];

self.addEventListener("install", (event) => {
  event.waitUntil(caches.open(FIRST).then((cache) => cache.addAll(SHELL)).then(() => self.skipWaiting()));
});

self.addEventListener("activate", (event) => {
  event.waitUntil(caches.keys()
    .then((names) => Promise.all(names.filter((name) => name !== FIRST).map((name) => caches.delete(name))))
    .then(() => self.clients.claim()));
});

self.addEventListener("fetch", (event) => {
  const request = event.request;
  const url = new URL(request.url);
  if (request.method !== "GET" || url.origin !== location.origin || url.pathname.startsWith("/api/")
      || url.pathname.startsWith("/pages/")) return;
  if (request.mode === "navigate") {                    // every address is the shell, which routes it
    if (request.destination !== "document") return;     // a page's frame loads from the network
    event.respondWith(fromDevice(new Request("/")));
  } else {
    event.respondWith(fromDevice(request));
  }
});

// The device's copy, or the server's (kept, for next time) for a file it does not hold yet.
function fromDevice(request) {
  return caches.match(request).then((hit) => hit || fetch(request).then((reply) => {
    if (!reply.ok) return reply;
    const copy = reply.clone();
    return caches.keys().then((names) => caches.open(names[names.length - 1] || FIRST))
      .then((cache) => cache.put(request, copy)).then(() => reply, () => reply);
  }));
}

function tell(to) {
  for (const tab of to) tab.postMessage({ type: "sb/shell-updated" });
}

// A tab heard that the shell's files are now 'web' (every open tab asks, so one refresh serves them all): every file
// this device holds is fetched again into a new copy. Only a whole copy replaces the old one: a shell half old and
// half new would not run. A tab asking after it was made is told at once.
let refreshing = null;
self.addEventListener("message", (event) => {
  const web = event.data && event.data.type === "sb/refresh" && String(event.data.web || "");
  if (!web || !/^[0-9a-f]+$/.test(web)) return;
  const name = `sb-web-${web}`;
  refreshing = refreshing || caches.has(name).then((had) => (had ? tell([event.source]) : refresh(name)))
    .catch(() => {}).finally(() => { refreshing = null; });
  event.waitUntil(refreshing);
});

async function refresh(name) {
  const before = await caches.keys();
  const paths = new Set(SHELL);
  for (const old of before) for (const r of await (await caches.open(old)).keys()) paths.add(new URL(r.url).pathname);
  const cache = await caches.open(name);
  try {
    await Promise.all([...paths].map((path) => fetch(path, { cache: "no-cache" }).then((reply) => {
      if (reply.ok) return cache.put(path, reply);
      if (SHELL.includes(path)) throw new Error(`${path}: ${reply.status}`);   // one no longer there is left out
      return null;
    })));
  } catch {
    await caches.delete(name);           // unreachable, or a file failed: the old copy stays, and the next asks again
    return;
  }
  await Promise.all(before.filter((old) => old !== name).map((old) => caches.delete(old)));
  tell(await self.clients.matchAll({ type: "window" }));
}
