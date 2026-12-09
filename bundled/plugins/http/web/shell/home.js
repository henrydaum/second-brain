// Home: Second Brain's control panel, drawn with the kit (/kit/v1/ui.js) as a page is. The command bar first (always
// here: a phone has no Ctrl+K), then every page, by plugin; light or dark, this device's notifications (with the push
// plugin), the approval mode (the kernel's three
// and any a plugin offers), and restarting or quitting Second Brain; and the plugins, each turned on or off here. (The sample
// questions, to try the dialogs with, are on the diagnostic page.) Read again when the server says a plugin or a page changed (the event "pages": refresh).

import { html, render, useState, useEffect, Header, Section, List, Row, Button, Pill, Tabs, Select, Menu, Callout, Spinner }
  from "/kit/v1/ui.js";
import { call, pages } from "./api.js";
import * as events from "./events.js";
import { h } from "./dom.js";
import { toast } from "./notices.js";
import { HomeBar } from "./commands.js";
import * as push from "./push.js";
import * as scheme from "./scheme.js";

const FAVORITES = 3;                  // pages starred: the http plugin keeps no more
const SCHEMES = [{ id: "system", label: "System" }, { id: "light", label: "Light" }, { id: "dark", label: "Dark" }];

let root = null;                      // Home's element, while Home is drawn
let reread = null;                    // reads the plugins and pages again, while Home is on screen
let rereadMode = null;                // reads the approval modes again, while Home is on screen

events.on("mode", () => rereadMode && rereadMode());     // changed here, on another device or at the terminal

// Home stays drawn under the pages (frames.js hides it): back on it, it is as it was left, scrolled where it was,
// and read again.
export function home(app) {
  if (root && root.parentNode === app) return refresh();
  if (root) render(null, root);       // the last Home's effects end
  root = h("div", { class: "home" });
  app.replaceChildren(root);
  render(html`<${Home} />`, root);
}

// A plugin or a page came, went or changed: read them again, if Home is on screen.
export function refresh() {
  if (!root || !root.isConnected || document.body.classList.contains("paged")) return;    // under a page: when back
  if (reread) reread();
  if (rereadMode) rereadMode();
}

function Home() {
  const [state, setState] = useState({ plugins: null, pages: null, error: null });
  useEffect(() => {
    let live = true;
    const read = () => Promise.all([call("plugins", "list"), pages()]).then(
      ([plugins, found]) => live && setState({ plugins, pages: found, error: null }),
      (error) => live && setState((s) => ({ ...s, error })));
    reread = read;
    read();
    return () => { live = false; if (reread === read) reread = null; };
  }, []);
  const { plugins, pages: found, error } = state;
  const running = plugins ? plugins.filter((p) => p.state === "active").length : 0;
  // Star a page or take its star away: drawn at once, put back if the setting could not be written. The server then
  // tells every device ("pages"), whose Home and kept pages follow.
  const star = async (path) => {
    const was = found;
    const list = found.filter((p) => p.favorite).sort((a, b) => a.favorite - b.favorite).map((p) => p.path);
    const next = list.includes(path) ? list.filter((p) => p !== path) : [...list, path].slice(0, FAVORITES);
    setState((s) => ({ ...s, pages: s.pages.map((p) => ({ ...p, favorite: next.indexOf(p.path) + 1 })) }));
    try {
      await call("config", "write", { key: "http.favorites", value: next });
    } catch (failure) {
      setState((s) => ({ ...s, pages: was }));
      toast(failure.message);
    }
  };
  const favorites = found ? found.filter((p) => p.favorite).sort((a, b) => a.favorite - b.favorite) : [];
  return html`
    <${Header} title="Second Brain" subtitle=${plugins ? `${running} of ${plugins.length} plugins running` : "Reading what is running"} />
    <${HomeBar} />
    ${error ? html`<${Callout} tone="bad" title="Could not read the plugins">${error.message}<//>` : null}
    ${favorites.length ? html`<${Section} title="Favorites"><${PageGrid} pages=${favorites} star=${star} full=${true} /><//>` : null}
    <${Section} title="Pages">${found ? html`<${PageGrid} pages=${found.filter((p) => !p.favorite)} star=${star}
      full=${favorites.length >= FAVORITES} />` : html`<${Spinner} />`}<//>
    <${Section} title="Controls"><${Controls} /><//>
    <${Section} title="Plugins">${plugins ? html`<${Plugins} plugins=${plugins} reread=${() => reread && reread()} />` : html`<${Spinner} />`}<//>`;
}

// Pages, as tiles: its title, and its plugin under it, and a star that makes it a favorite (kept loaded, and first
// here) or takes that back. A stopped plugin's page is shown, dimmed, not linked; a hidden one (a page only other
// pages or a sign-in lead to) is left out, unless it was starred. full: the favorites are all taken.
function PageGrid({ pages: all, star, full }) {
  const list = all.filter((p) => !p.hidden || p.favorite);
  if (!list.length) return html`<p class="sb-muted">No plugin has a page yet.</p>`;
  return html`<div class="home-pages">
    ${list.map((p) => html`<div class="home-tile" key=${p.path}>
      ${p.running
        ? html`<a class="home-page sb-card" href=${p.path}><span>${p.title}</span><span class="home-page-plugin">${p.plugin}</span></a>`
        : html`<div class="home-page sb-card off" title="Its plugin is not running"><span>${p.title}</span><span class="home-page-plugin">${p.plugin}, stopped</span></div>`}
      <button type="button" class="sb-ghost home-star" aria-pressed=${p.favorite ? "true" : "false"}
        disabled=${!p.favorite && full} onClick=${() => star(p.path)}
        aria-label=${p.favorite ? `Take ${p.title} out of the favorites` : `Make ${p.title} a favorite`}
        title=${p.favorite ? "Take it out of the favorites" : full ? `Up to ${FAVORITES} favorites` : "Favorite: first here, and kept loaded"}>${p.favorite ? "★" : "☆"}</button>
    </div>`)}
  </div>`;
}

function Controls() {
  const [choice, setChoice] = useState(scheme.choice());
  useEffect(() => scheme.onChange(() => setChoice(scheme.choice())), []);
  return html`<${List} class="home-controls">
    <${Row} title="Appearance" detail="Light or dark, on this device. Every page follows it."
      actions=${html`<${Tabs} tabs=${SCHEMES} value=${choice} onChange=${scheme.choose} aria-label="Appearance" />`} />
    <${DeviceNotifications} />
    <${ApprovalMode} />
    <${Power} />
  <//>`;
}

// Updating, restarting and quitting, behind one button, as a computer's power menu is. Update is the console's /update:
// the code made exactly what GitHub has, whatever else was in its folder thrown away, asked about each time (and
// saying what it threw away). Changed plugins reload by themselves; a changed kernel needs a restart.
// What a choice answers shows in the row until the next one.
function Power() {
  const [busy, setBusy] = useState(false);
  const [said, setSaid] = useState("");
  const run = async (what) => {
    setBusy(true);
    setSaid("");
    try {
      const out = what === "restart" || what === "shutdown" ? await call("app", what)     // the kernel asks first
        : await call("commands", "run", { name: "console.update", args: what === "update-restart" ? "restart" : "" });
      setSaid(String(out || ""));
    } catch (error) {
      if (error.code !== "refused") setSaid(error.message);             // the person said no: nothing to say
    }
    setBusy(false);
  };
  const items = [
    { label: "Update", icon: "download", onClick: () => run("update") },
    { label: "Update and restart", icon: "download", onClick: () => run("update-restart") },
    { label: "Restart", icon: "refresh", onClick: () => run("restart") },
    { label: "Quit", icon: "power", danger: true, onClick: () => run("shutdown") },
  ];
  return html`<${Row} title="Power"
    detail=${said ? html`<span class="home-said">${said}</span>` : "Update Second Brain's code, restart it, or quit."}
    actions=${busy ? html`<${Spinner} label="Working" />` : html`<${Menu} label="Power" icon="power" items=${items} />`} />`;
}

// This device's notifications, with the app closed (push.js): on or off, with a test. No row without the push plugin,
// or in a browser without push.
// Turn on subscribes straight from the tap (iOS asks only then): nothing is awaited before it.
function DeviceNotifications() {
  const [s, setS] = useState(null);
  const [busy, setBusy] = useState(false);
  const [said, setSaid] = useState("");
  const read = () => push.state().then(setS, () => setS({ available: false, why: "browser" }));
  useEffect(() => { read(); }, []);
  const words = s && push.describe(s);
  if (!words) return null;
  const act = async (run) => {
    setBusy(true);
    try {
      setSaid(await run());
    } catch (error) {
      setSaid(`Could not: ${error.message || error}`);
    }
    setBusy(false);
    read();
  };
  const buttons = !s.available || s.permission === "denied" ? null
    : s.subscribed ? html`<${Button} variant="secondary" size="sm" disabled=${busy} onClick=${() => act(() => push.test(s.endpoint).then(push.said))}>Test<//>
        <${Button} variant="secondary" size="sm" disabled=${busy} onClick=${() => act(() => push.turnOff().then(() => "Turned off."))}>Turn off<//>`
    : html`<${Button} size="sm" disabled=${busy} onClick=${() => act(() => push.turnOn().then(push.said))}>Turn on<//>`;
  return html`<${Row} title="Notifications"
    detail=${html`${words}${said ? html` <span class="home-said">${said}</span>` : ""}`}
    actions=${buttons} />`;
}

// The approval mode: what happens when a plugin or the agent does something that needs approval. Tightening is
// free; loosening (to yolo, to a plugin's mode, out of lockdown) asks the person first, and a no leaves it as it was.
function ApprovalMode() {
  const [modes, setModes] = useState(null);
  const [busy, setBusy] = useState(false);
  useEffect(() => {
    let live = true;
    const read = () => call("approvals", "modes").then((found) => live && setModes(found), () => {});
    rereadMode = read;
    read();
    return () => { live = false; if (rereadMode === read) rereadMode = null; };
  }, []);
  const current = modes && (modes.find((m) => m.current) || modes[0]);
  const choose = async (name) => {
    if (!current || name === current.name) return;
    setBusy(true);
    try {
      await call("approvals", "set_mode", { name });
    } catch (error) {
      if (error.code !== "refused") toast(error.message);      // the person said no: nothing to say
    }
    setBusy(false);
    if (rereadMode) rereadMode();
  };
  return html`<${Row} title="Approval mode" detail=${html`${current ? firstLine(current.description) : "Reading the modes"}
      <a class="home-more" href="/http/permissions">Edit permissions</a>`}
    actions=${modes ? html`<${Select} options=${modes.map((m) => ({ value: m.name, label: modeLabel(m) }))}
      value=${current.name} disabled=${busy} aria-label="Approval mode"
      onChange=${(event) => choose(event.currentTarget.value)} />` : html`<${Spinner} />`} />`;
}

// A mode's name for people: capitalised (YOLO in capitals), and a plugin's with its plugin when that is another name.
export function modeLabel(mode) {
  const name = mode.name === "yolo" ? "YOLO" : mode.name.charAt(0).toUpperCase() + mode.name.slice(1);
  return mode.provider === "kernel" || mode.provider === mode.name ? name : `${name} (${mode.provider})`;
}

const firstLine = (text) => String(text || "").trim().split(/\r?\n/)[0];

function Plugins({ plugins, reread }) {
  return html`<${List}>
    ${plugins.map((p) => html`<${Row} key=${p.name} title=${p.name}
      detail=${p.error ? html`<span class="sb-problem">${p.error}</span>` : p.description}
      meta=${html`<${Pill} tone=${p.state === "failed" ? "bad" : null}>${p.enabled === false ? "off" : p.state}<//>`}
      actions=${html`<${Toggle} plugin=${p} reread=${reread} />`} />`)}
  <//>`;
}

// Turn a plugin off (it stays off through restarts and edits) or on again. Turning another plugin off asks the
// person first, through the kernel; turning this one (http) off takes the site away, so the shell asks too.
function Toggle({ plugin: p, reread }) {
  const on = p.enabled !== false;
  const [busy, setBusy] = useState(false);
  const flip = async () => {
    if (on && p.name === "http" && !confirm("This turns off the web front end, this page included. Turn it on again from the terminal: /plugins enable http")) return;
    setBusy(true);
    try {
      await call("plugins", on ? "disable" : "enable", { name: p.name });
    } catch (error) {
      toast(error.message);
    }
    setBusy(false);
    reread();
  };
  return html`<${Button} variant=${on ? "ghost" : "secondary"} size="sm" busy=${busy} onClick=${flip}>${on ? "Disable" : "Enable"}<//>`;
}

export function notFound(app, path) {
  if (root) render(null, root);
  root = null;
  app.replaceChildren(
    h("h1", {}, "No page here"),
    h("p", {}, "Nothing offers ", h("code", {}, path), ". A plugin's page is at /<plugin>/<page>; Home lists them."),
    h("p", {}, h("a", { href: "/" }, "Home")));
}
