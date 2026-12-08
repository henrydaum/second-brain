// The shell: it loads once per tab, owns the event stream, the dialogs and the notices, and draws the page an
// address names. docs/WEB_PLAN.md, "The shell".

import * as api from "./api.js";
import * as commands from "./commands.js";
import { crumbs } from "./bar.js";
import * as dialogs from "./dialogs.js";
import * as events from "./events.js";
import * as frames from "./frames.js";
import * as notices from "./notices.js";
import * as push from "./push.js";
import * as router from "./router.js";
import * as streams from "./streams.js";
import { h } from "./dom.js";
import { home, notFound, refresh } from "./home.js";

const app = document.getElementById("app");
const badge = document.getElementById("connection");
let started = false;
let asking = null;                    // the token form, while it is up

api.takeTokenFromUrl();
if ("serviceWorker" in navigator) {
  navigator.serviceWorker.register("/sw.js").catch((error) => console.warn("no service worker:", error));
  push.check();                       // a device that said yes to notifications keeps its subscription (push.js)
  // This tab was drawn from the device's copy of the shell, and the server has a newer one (now kept for next time).
  navigator.serviceWorker.addEventListener("message", (event) => {
    if (event.data && event.data.type === "sb/shell-updated") offerReload();
  });
  // A new service worker took over (sw.js itself changed): it starts from the server's copy of everything.
  let had = Boolean(navigator.serviceWorker.controller);
  navigator.serviceWorker.addEventListener("controllerchange", () => {
    if (had) offerReload();
    had = true;
  });
}

// In Notifications, with a Reload button, and no toast: the count on "Notifications" says it came.
function offerReload() {
  notices.note("Second Brain's web app was updated.", { reload: true });
}

// The server says what the shell's files are (in every "hello") and when they change ("web_changed"): this tab has
// them fetched into the device's copy at once, and offers a reload when one differs (above). Without a service
// worker a reload fetches them anyway.
let web = "";
function webIs(stamp) {
  if (!stamp || stamp === web) return;
  const first = !web;
  web = stamp;
  if (first) return;                  // what the server had when this tab connected: the load itself checked that
  const worker = navigator.serviceWorker && navigator.serviceWorker.controller;
  if (worker) {
    worker.postMessage({ type: "sb/refresh" });
    navigator.serviceWorker.getRegistration().then((r) => r && r.update()).catch(() => {});
  } else {
    offerReload();
  }
}
events.on("hello", (hello) => webIs(hello.web));
events.on("web_changed", (event) => webIs(event.web));

// "/" is Home; "/<plugin>/<page>" is that plugin's page, in a frame, and "/<plugin>" its page named index; anything
// else is not found.
function render(path) {
  const page = pageAt(path);
  if (page) return frames.show(app, ...page, location.search);
  frames.close();
  if (path === "/") {
    crumbs([{ label: "Home" }]);
    home(app);
  } else {
    crumbs([{ label: "Home", href: "/" }, { label: "Not found" }]);
    notFound(app, path);
  }
}

// [plugin, page] for an address that names a page, else null.
function pageAt(path) {
  if (frames.SHORT[path]) return frames.SHORT[path];
  const parts = path.split("/").filter(Boolean).map((p) => {
    try {
      return decodeURIComponent(p);
    } catch {
      return p;
    }
  });
  if (parts.length === 2) return parts;
  if (parts.length === 1) return [parts[0], "index"];   // a plugin's page named index
  return null;
}

// A link the pointer is on its way to: its page's files are read now (frames.js), so the click finds them read.
function ahead(path) {
  const page = pageAt(new URL(path, location.href).pathname);
  if (page) frames.readAhead(...page);
}

function begin() {
  asking = null;
  if (!started) {
    started = true;
    events.connect();
    router.start(render, ahead);
  } else {
    events.connect();
    render(location.pathname);
  }
}

// Through the proxy every API call needs the token; a home-screen app has to be given it once.
function askToken(message) {
  if (asking) {
    asking.problem.textContent = message;
    return;
  }
  const input = h("input", { type: "password", autocomplete: "current-password", "aria-label": "Token" });
  const problem = h("p", { class: "sb-problem", role: "alert" }, message);
  asking = { problem };
  app.replaceChildren(h("form", {
    class: "token", onsubmit: async (event) => {
      event.preventDefault();
      api.setToken(input.value.trim());
      try {
        await api.health();
        begin();
      } catch (error) {
        problem.textContent = error.status === 401 ? "That token was not accepted." : error.message;
      }
    },
  },
  h("h1", {}, "Second Brain"),
  h("p", {}, "Enter the token (the setting http.secret_token) to use Second Brain on this device."),
  input,
  h("button", { type: "submit" }, "Continue"),
  problem));
  input.focus();
}

api.whenUnauthorized(() => askToken(api.token() ? "That token was not accepted." : ""));
events.onState((state) => {
  badge.textContent = state;
  badge.dataset.state = state;
});
dialogs.start();
commands.start();
notices.start();
frames.start();
streams.start();
events.on("pages", refresh);
events.on("snapshot", refresh);          // after a reconnect, whatever was missed
addEventListener("focus", refresh);       // back from another window: an edit made there is not heard

api.health().then(begin, (error) => {
  if (error.status !== 401) begin();      // unreachable: draw anyway, from the cache, and keep trying
});
