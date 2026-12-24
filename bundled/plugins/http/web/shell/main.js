// The shell: it loads once per tab, owns the event stream, the dialogs and the notices, and draws the page an
// address names. docs/HTTP.md, §2 "The files".

import * as api from "./api.js";
import * as commands from "./commands.js";
import { crumbs } from "./bar.js";
import * as dialogs from "./dialogs.js";
import * as events from "./events.js";
import * as frames from "./frames.js";
import { receptor } from "./drawings.js";
import * as notices from "./notices.js";
import * as power from "./power.js";
import * as push from "./push.js";
import * as router from "./router.js";
import * as streams from "./streams.js";
import { h } from "./dom.js";
import { home, refresh } from "./home.js";

const app = document.getElementById("app");
const badge = document.getElementById("connection");
let started = false;
let asking = null;                    // the token form, while it is up

api.takeTokenFromUrl();
if ("serviceWorker" in navigator) {
  navigator.serviceWorker.register("/sw.js").catch((error) => console.warn("no service worker:", error));
  push.check();                       // a device that said yes to notifications keeps its subscription (push.js)
  // This tab was drawn from the device's copy of the shell, and the server has a newer one (now kept on the device).
  navigator.serviceWorker.addEventListener("message", (event) => {
    if (event.data && event.data.type === "sb/shell-updated") newShell();
  });
  // A new service worker took over (sw.js itself changed), and what the old one was asked may be lost: ask again.
  navigator.serviceWorker.addEventListener("controllerchange", () => {
    const stamp = asked;
    asked = "";
    if (stamp && !newer) webIs(stamp, quietly);
  });
}

// The server says what the shell's files are now (in every "hello") and when they change ("web_changed"); this tab
// was drawn from what they were when it loaded (api.web, from the device's copy if the service worker has one).
// When they differ the worker fetches them all into a new copy, and says so (above). Without a service worker a reload
// fetches them anyway.
// The new shell is loaded without a word where nothing is changed under the person: after a restart (arrived), in a tab
// only just opened, and on Home in a tab out of sight. Else it is offered, in Notifications and a card (cards.js), and
// the next place the person goes to loads it (render). One load per stamp goes unasked, so a copy that will not come
// right never loads over and over.
const OPENING = 10000;                // ms after it opened that a tab counts as only just opened
const LOADED = "sb.web.loaded";       // the stamp this tab last loaded itself again for (sessionStorage)
let asked = "";                       // the stamp the worker was asked to fetch
let quietly = false;                  // that one may be loaded without a word
let newer = false;                    // it is on the device, and this tab is still the old one

// Returns whether the tab is about to load itself again.
function webIs(stamp, arrived = false) {
  if (!stamp || !api.web || stamp === api.web) return false;
  if (sessionStorage.getItem(LOADED) === stamp) arrived = false;
  if (stamp === asked) {
    quietly = quietly || arrived;
    if (newer && quietly) newShell();
    return quietly;
  }
  asked = stamp;
  quietly = arrived;
  newer = false;
  const worker = navigator.serviceWorker && navigator.serviceWorker.controller;
  if (worker) {
    worker.postMessage({ type: "sb/refresh", web: stamp });
    navigator.serviceWorker.getRegistration().then((r) => r && r.update()).catch(() => {});
  } else {
    newShell();
  }
  return quietly;
}

function newShell() {
  if (quietly || (document.hidden && location.pathname === "/" && !frames.open() && sessionStorage.getItem(LOADED) !== asked)) return loadShell();
  newer = true;
  notices.note("Second Brain's web app was updated.", { reload: {} });
}

function loadShell() {
  sessionStorage.setItem(LOADED, asked);
  location.reload();
}

events.on("hello", (hello) => {
  if (!webIs(hello.web, hello.restarted || performance.now() < OPENING) && hello.restarted) frames.restarted();
});
events.on("web_changed", (event) => webIs(event.web));

// "/" is Home; "/<plugin>/<page>" is that plugin's page, in a frame, and "/<plugin>" its page named index; anything
// else is not found.
function render(path) {
  if (newer) return loadShell();       // going somewhere: there, with the new shell
  const page = pageAt(path);
  if (page) return frames.show(...page, location.search);
  frames.close();
  if (path === "/") {
    crumbs([{ label: "Home" }]);
    home(app);
  } else {
    frames.notFound(`nothing is at ${path}`);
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
    app.replaceChildren();              // the token form goes
    render(location.pathname);
  }
}

// Through the proxy every API call needs the token; a home-screen app has to be given it once.
function askToken(message) {
  if (asking) {
    asking.problem.textContent = message;
    return;
  }
  const field = h("div", { class: "draw" });
  const input = h("input", { type: "password", autocomplete: "current-password", "aria-label": "Token", oninput: () => drawn.typed(Boolean(input.value)) });
  const problem = h("p", { class: "sb-problem", role: "alert" }, message);
  const button = h("button", { type: "submit" }, "Continue");
  asking = { problem };
  frames.close();
  crumbs([{ label: "Home" }]);
  app.replaceChildren(h("form", {
    class: "token", onsubmit: async (event) => {
      event.preventDefault();
      button.disabled = true;
      problem.textContent = "";
      api.setToken(input.value.trim());
      try {
        await api.health();
      } catch (error) {
        if (error.status === 401) drawn.refused();
        problem.textContent = error.status === 401 ? "That token was not accepted." : error.message;
        button.disabled = false;
        return;
      }
      await drawn.taken();                 // once on a device: the cell takes the token in
      drawn.end();
      begin();
    },
  },
  field,
  h("h1", {}, "Second Brain"),
  h("p", {}, "Enter the token (the setting http.secret_token) to use Second Brain on this device."),
  input,
  button,
  problem));
  const drawn = receptor(field);
  input.focus();
}

api.whenUnauthorized(() => askToken(api.token() ? "That token was not accepted." : ""));
function connection() {
  const state = power.state() === "off" ? "off" : events.state();
  badge.textContent = state;
  badge.dataset.state = state;
}
events.onState(connection);
power.follow(connection);
dialogs.start();
commands.start();
notices.start();
frames.start();
streams.start();
events.on("pages", refresh);
events.on("snapshot", refresh);          // after a reconnect, whatever was missed
addEventListener("focus", () => refresh({ back: true }));   // back from another window: an edit made there is not heard

begin();                                 // at once: a 401 from any call brings up the token form instead
