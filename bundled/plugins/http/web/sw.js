// The service worker: the shell draws at once from this device, even with Second Brain unreachable.
// The shell's files are served from the cache and refreshed behind it (the next load has the new copy);
// the kit's versioned files never change, so the cache answers them; /api is never touched.
const VERSION = "sb-shell-1";
const SHELL = [
  "/", "/manifest.webmanifest", "/icon.svg", "/shell/shell.css",
  "/shell/main.js", "/shell/dom.js", "/shell/api.js", "/shell/events.js", "/shell/router.js", "/shell/keep.js",
  "/shell/dialogs.js", "/shell/form.js", "/shell/picker.js", "/shell/notices.js", "/shell/home.js",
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
  if (request.method !== "GET" || url.origin !== location.origin || url.pathname.startsWith("/api/")) return;
  if (request.mode === "navigate") {                    // every page is the shell, which routes it
    event.respondWith(fresh(new Request("/"), event));
  } else if (url.pathname.startsWith("/kit/")) {
    event.respondWith(caches.match(request).then((hit) => hit || fetchAndKeep(request)));
  } else {
    event.respondWith(fresh(request, event));
  }
});

// Stale while revalidate: the cached copy now, the network's into the cache for next time.
function fresh(request, event) {
  return caches.match(request).then((hit) => {
    const update = fetchAndKeep(request);
    if (!hit) return update;
    event.waitUntil(update.catch(() => {}));
    return hit;
  });
}

function fetchAndKeep(request) {
  return fetch(request).then((reply) => {
    if (reply.ok) {
      const copy = reply.clone();
      caches.open(VERSION).then((cache) => cache.put(request, copy));
    }
    return reply;
  });
}
