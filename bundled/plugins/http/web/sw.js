// The service worker: the shell draws at once from this device, even with Second Brain unreachable.
// The shell's files are served from the cache and refreshed behind it (the next load has the new copy);
// so are the kit's, until v1 is settled (then they never change, and the cache alone answers them: KIT_SETTLED);
// /api and pages' own files are never touched,
// and neither is a page's frame (an opaque origin this worker does not serve).
// Push notifications are push-sw.js's (with push.js, the only code that knows how a browser takes a push).
importScripts("/shell/push-sw.js");
const VERSION = "sb-shell-24";
const KIT_SETTLED = false;
const SHELL = [
  "/", "/manifest.webmanifest", "/favicon.ico", "/icon.png", "/kit/v1/fonts/jetbrains-mono-400.woff2",
  "/kit/v1/fonts/jetbrains-mono-600.woff2", "/shell/shell.css", "/shell/main.js", "/shell/bar.js", "/shell/dom.js", "/shell/api.js", "/shell/events.js", "/shell/router.js", "/shell/keep.js",
  "/shell/dialogs.js", "/shell/picker.js", "/shell/notices.js", "/shell/home.js", "/shell/scheme.js", "/shell/scheme-first.js", "/shell/commands.js",
  "/kit/v1/dom.js", "/kit/v1/form.js", "/kit/v1/form.css", "/kit/v1/base.css", "/kit/v1/tokens.css",
  "/kit/v1/ui.css", "/kit/v1/ui.js", "/kit/v1/icons.js", "/kit/v1/preact.js", "/kit/v1/code.js", "/kit/v1/markdown.js",
  "/shell/frames.js", "/shell/frame.html", "/shell/sb.js", "/shell/streams.js", "/shell/push.js",
];

self.addEventListener("install", (event) => {
  event.waitUntil(caches.open(VERSION).then((cache) => cache.addAll(SHELL)).then(() => self.skipWaiting()));
});

self.addEventListener("activate", (event) => {
  event.waitUntil(caches.keys()
    .then((names) => Promise.all(names.filter((name) => name !== VERSION).map((name) => caches.delete(name))))
    .then(() => self.clients.claim()));
});

self.addEventListener("fetch", (event) => {
  const request = event.request;
  const url = new URL(request.url);
  if (request.method !== "GET" || url.origin !== location.origin || url.pathname.startsWith("/api/")
      || url.pathname.startsWith("/pages/")) return;
  if (request.mode === "navigate") {                    // every address is the shell, which routes it
    if (request.destination !== "document") return;     // a page's frame loads from the network
    event.respondWith(fresh(new Request("/"), event));
  } else if (KIT_SETTLED && url.pathname.startsWith("/kit/")) {
    event.respondWith(caches.match(request).then((hit) => hit || fetchAndKeep(request)));
  } else {
    event.respondWith(fresh(request, event));
  }
});

// Stale while revalidate: the cached copy now, the network's into the cache for next time. When the network's copy
// differs from the one shown, the open tabs are told ("sb/shell-updated"), and offer a reload: otherwise an edit to
// the shell would show only at the second load after it.
function fresh(request, event) {
  return caches.match(request).then((hit) => {
    const update = fetchAndKeep(request).then((reply) => {
      const was = hit && hit.headers.get("ETag");
      if (was && reply.ok && reply.headers.get("ETag") && reply.headers.get("ETag") !== was) tell();
      return reply;
    });
    if (!hit) return update;
    event.waitUntil(update.catch(() => {}));
    return hit;
  });
}

function tell() {
  self.clients.matchAll({ type: "window" }).then((tabs) => tabs.forEach((tab) => tab.postMessage({ type: "sb/shell-updated" })));
}

// The server said the shell's files changed ("web_changed"; every open tab asks, so one refresh serves them all):
// fetch them all into the cache now, and tell the tabs if any differs, so a reload is drawn from the new ones.
let refreshing = null;
self.addEventListener("message", (event) => {
  if (!event.data || event.data.type !== "sb/refresh") return;
  refreshing = refreshing || Promise.all(SHELL.map((path) => caches.match(path).then((hit) => fetchAndKeep(new Request(path))
    .then((reply) => Boolean(hit && reply.ok && reply.headers.get("ETag") !== hit.headers.get("ETag"))))
    .catch(() => false)))
    .then((changed) => changed.includes(true) && tell())
    .finally(() => { refreshing = null; });
  event.waitUntil(refreshing);
});

// Into the cache before it is handed back: a reload right after a refresh must find the new copy.
function fetchAndKeep(request) {
  return fetch(request).then((reply) => {
    if (!reply.ok) return reply;
    const copy = reply.clone();
    return caches.open(VERSION).then((cache) => cache.put(request, copy)).then(() => reply, () => reply);
  });
}
