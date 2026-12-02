// The shell: it loads once per tab, owns the event stream, the dialogs and the notices, and draws the page an
// address names. docs/WEB_PLAN.md, "The shell".

import * as api from "./api.js";
import * as dialogs from "./dialogs.js";
import * as events from "./events.js";
import * as frames from "./frames.js";
import * as notices from "./notices.js";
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
  // This tab was drawn from the device's copy of the shell, and the server has a newer one (now kept for next time).
  let offered = null;
  navigator.serviceWorker.addEventListener("message", (event) => {
    if (event.data && event.data.type === "sb/shell-updated" && !(offered && offered.isConnected)) {
      offered = notices.toast("Second Brain's web app was updated.", "info", [{ label: "Reload", run: () => location.reload() }]);
    }
  });
}

// "/" is Home; "/<plugin>/<page>" is that plugin's page, in a frame; anything else is not found.
function render(path) {
  if (frames.SHORT[path]) return frames.show(app, ...frames.SHORT[path], location.search);
  const parts = path.split("/").filter(Boolean).map((p) => {
    try {
      return decodeURIComponent(p);
    } catch {
      return p;
    }
  });
  if (parts.length === 2) return frames.show(app, parts[0], parts[1], location.search);
  frames.close();
  if (path === "/") home(app);
  else notFound(app, path);
}

function begin() {
  asking = null;
  if (!started) {
    started = true;
    events.connect();
    router.start(render);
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
  const problem = h("p", { class: "problem", role: "alert" }, message);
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
notices.start();
frames.start();
streams.start();
events.on("pages", refresh);
events.on("snapshot", refresh);          // after a reconnect, whatever was missed
addEventListener("focus", refresh);       // back from another window: an edit made there is not heard

api.health().then(begin, (error) => {
  if (error.status !== 401) begin();      // unreachable: draw anyway, from the cache, and keep trying
});
