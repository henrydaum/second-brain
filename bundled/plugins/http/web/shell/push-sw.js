// The service worker's side of push notifications, imported by /sw.js. With push.js (the page's side) and the push
// plugin's message() (what is sent), the only code that knows how a browser takes a push: look here first when an iOS
// or Chrome update breaks notifications.
//
// A message is Declarative Web Push's JSON: {web_push: 8030, notification: {title, body, navigate, ...}}. Safari 18.4
// and later can show it with no worker at all, and falls back to that when the worker shows nothing in time; a
// notification the worker shows replaces it (WebKit, "Meet Declarative Web Push", 2025). So the worker always shows
// it, the same way on every browser, and a tap comes here (notificationclick): the app opens at navigate, in the
// window already open if there is one. Every push must show something: a browser revokes a subscription that is
// sent pushes it never shows.

self.addEventListener("push", (event) => {
  let data = {};
  try {
    data = event.data ? event.data.json() : {};
  } catch {
    data = { notification: { title: event.data.text() } };
  }
  const note = data.notification || {};
  event.waitUntil(self.registration.showNotification(note.title || "Second Brain", {
    body: note.body || "",
    icon: "/icon.png",
    tag: note.tag || undefined,
    lang: note.lang || undefined,
    data: { navigate: note.navigate || "/" },
  }));
});

self.addEventListener("notificationclick", (event) => {
  event.notification.close();
  const target = new URL((event.notification.data && event.notification.data.navigate) || "/", self.location.origin);
  const where = target.origin === self.location.origin ? target.href : self.location.origin + "/";
  event.waitUntil(self.clients.matchAll({ type: "window", includeUncontrolled: true }).then((tabs) => {
    const tab = tabs.find((t) => new URL(t.url).origin === self.location.origin);
    if (!tab) return self.clients.openWindow(where);
    return tab.focus().then(() => tab.navigate(where)).catch(() => self.clients.openWindow(where));
  }));
});
