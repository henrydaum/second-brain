// The command bar: run a command, open a page or pick light or dark, by typing. It is always on Home, and Ctrl+K
// (Cmd+K on a Mac) brings it over any page, a page's frame included (sb.js passes the keys on). A page that wants
// those keys for itself takes them first (preventDefault), and the bar stays shut.
//
// A command is a member of the kind "command": the ones the terminal runs, from whichever plugin offers them
// (/help lists them). "/" lists them as you type; the rest of the best match shows as ghost text, and Tab (or the
// right arrow) takes it; once a command's name is whole, its usage shows the same way. Enter runs it on the server,
// as the person's own work, and its answer is shown under the bar. What it asks is asked as every question is, in
// the shell's dialogs. Without the "/", the same box finds pages, plugins (looked into on Home's map), settings (opened
// at the setting), appearances and approval modes (and commands by name; a line that finds nothing and starts with a
// command's name runs it, as "config http" does on the terminal). The arrow keys go through what is listed, or, when
// nothing is, through the commands run before on this device.

import { html, render, useState, useEffect, useRef, Spinner } from "/kit/v1/ui.js";
import { call, pageCall } from "./api.js";
import * as pages from "./pages.js";
import { go } from "./router.js";
import * as scheme from "./scheme.js";
import { h } from "./dom.js";
import { toast } from "./notices.js";
import { modeLabel } from "./home.js";
import { lookInto } from "./cells.js";

const HISTORY = "sb.commands";                   // the command lines run on this device, newest last
const MOST = 50;
const SHOWN = 8;                                 // at most this many listed, but for a bare "/": every command
const mac = /Mac|iPhone|iPad/.test(navigator.platform);
export const SHORTCUT = mac ? "⌘K" : "Ctrl K";

let inline = null;                               // Home's bar, while it is on screen: focus() it
let layer = null;                                // the bar over a page, while it is open
let before = null;                               // what had the focus before it opened

// The keys that bring the bar: Ctrl+K, or Cmd+K on a Mac.
export function isShortcut(event) {
  return event.key && event.key.toLowerCase() === "k" && (mac ? event.metaKey : event.ctrlKey)
    && !event.altKey && !event.shiftKey;
}

export function start() {
  addEventListener("keydown", (event) => {
    if (event.defaultPrevented || !isShortcut(event)) return;
    event.preventDefault();
    toggle();
  });
}

// The shortcut, pressed here or in a page: Home's bar takes the focus; elsewhere the bar opens over the page, or shuts.
export function toggle() {
  if (!document.getElementById("dialog-layer").hidden || document.querySelector(".picker")) return;   // a question first
  if (inline && inline.onScreen()) return inline.focus();
  if (layer) return close();
  before = document.activeElement;
  layer = h("div", { class: "cmd-layer", onkeydown: around, onmousedown: (event) => { if (event.target === layer) close(); } });
  document.body.append(layer);
  render(html`<div class="cmd-panel" role="dialog" aria-modal="true" aria-label="Command bar"><${Bar} over /></div>`, layer);
}

// Tab goes round inside the bar over a page, never into what is under it.
function around(event) {
  if (event.key !== "Tab" || event.defaultPrevented) return;
  const all = [...layer.querySelectorAll("input, button")];
  event.preventDefault();
  all[(all.indexOf(document.activeElement) + (event.shiftKey ? -1 : 1) + all.length) % all.length].focus();
}

function close() {
  if (!layer) return;
  render(null, layer);
  layer.remove();
  layer = null;
  if (before && before.isConnected && before.focus) before.focus({ preventScroll: true });
  before = null;
}

// The bar on Home.
export function HomeBar() {
  return html`<${Bar} />`;
}

// --- what can be typed -----------------------------------------------------------------------------------

// The commands, one per name: a bundled plugin's before another's, then by full name.
async function readCommands() {
  let found;
  try {
    found = await call("kinds", "list", { kind: "command" });
  } catch (error) {
    if (error.code === "not_found") return [];   // no plugin running defines commands
    throw error;
  }
  const by = new Map();
  found.sort((a, b) => (a.tree !== "bundled") - (b.tree !== "bundled") || a.name.localeCompare(b.name));
  for (const m of found) if (!by.has(m.method)) by.set(m.method, m);
  return [...by.values()].sort((a, b) => a.method.localeCompare(b.method));
}

const firstLine = (doc) => String(doc || "").split(/(?<=\.)\s|\n/)[0].trim();

// What plain words find: pages, plugins, the appearances, the approval modes, the commands by name, and every plugin's
// settings (by its plugin, name, title and description; last, so a page comes before a setting it names). Each
// {id, label, detail, words, run}.
function things({ commands, pages: found, plugins, modes, settings }) {
  const looks = ["Light", "Dark", "System"].map((label) => ({
    id: `look:${label}`, label: `${label} appearance`, detail: "Home > Controls", words: `${label} appearance theme scheme`,
    run: () => scheme.choose(label.toLowerCase()),
  }));
  return [
    { id: "page:/", label: "Home", detail: "page", words: "home", run: () => go("/") },
    ...found.filter((p) => !p.hidden).map((p) => ({
      id: `page:${p.path}`, label: p.title, detail: p.running ? `${p.plugin}, page` : `${p.plugin}, stopped`,
      words: `${p.title} ${p.plugin} ${p.page}`, run: () => go(p.path),
    })),
    ...plugins.map((p) => ({
      id: `plugin:${p.name}`, label: p.name, detail: p.state === "failed" ? "plugin, failed" : p.running ? "plugin" : "plugin, off",
      words: `${p.name} plugin`, run: () => { go("/"); lookInto(p.name); },
    })),
    ...looks,
    ...modes.map((m) => ({
      id: `mode:${m.name}`, label: `${modeLabel(m)} approval mode`, detail: m.current ? "the mode now" : "Home > Controls",
      words: `${m.name} approval mode permissions`, run: () => chooseMode(m.name),
    })),
    ...commands.map(commandThing),
    ...settings.flatMap((p) => p.settings.map((s) => {
      const key = `${p.plugin}.${s.name}`, title = s.schema.title || s.name;
      return { id: `setting:${key}`, label: title, detail: `Settings > ${p.plugin}`,
        words: `${key} ${title} ${s.schema.description || ""} setting`, run: () => go(`/settings?key=${encodeURIComponent(key)}`) };
    })),
  ];
}

// Loosening the mode asks the person first; a no leaves it as it was, and needs no word.
function chooseMode(name) {
  call("approvals", "set_mode", { name }).catch((error) => error.code !== "refused" && toast(error.message));
}

const commandThing = (c) => ({ id: `command:${c.name}`, label: `/${c.method}`, detail: firstLine(c.doc), words: c.method, command: c });

// The text, parsed: {slash, word, args, spaced}. "/plugins enable x" is word "plugins", args "enable x".
function parse(text) {
  if (!text.startsWith("/")) return { slash: false };
  const space = text.indexOf(" ");
  return { slash: true, word: (space < 0 ? text.slice(1) : text.slice(1, space)).toLowerCase(),
    args: space < 0 ? "" : text.slice(space + 1), spaced: space >= 0 };
}

// What is listed for the text: commands for "/" (none once its arguments are being typed); else every thing whose
// words hold all the words typed, those whose label starts with them first.
function listFor(text, data) {
  const p = parse(text);
  if (p.slash) {
    if (p.spaced) return [];
    const starts = data.commands.filter((c) => c.method.startsWith(p.word));
    const within = data.commands.filter((c) => !c.method.startsWith(p.word) && c.method.includes(p.word));
    return [...starts, ...within].slice(0, p.word ? SHOWN : undefined).map(commandThing);
  }
  const typed = text.trim().toLowerCase();
  if (!typed) return [];
  const words = typed.split(/\s+/);
  return things(data)
    .filter((t) => words.every((w) => t.words.toLowerCase().includes(w) || t.label.toLowerCase().includes(w)))
    .sort((a, b) => !a.label.toLowerCase().startsWith(typed) - !b.label.toLowerCase().startsWith(typed))
    .slice(0, SHOWN);
}

// The ghost text after what is typed: {rest, takes}. rest completes the best match (Tab takes it); once a command's
// name is whole, its usage is shown, which Tab does not take.
function ghostFor(text, list, picked, data) {
  const p = parse(text);
  if (p.slash && p.spaced) {
    const c = data.commands.find((c) => c.method === p.word);
    const usage = c && c.meta && c.meta.usage;
    return usage && !p.args ? { rest: usage, takes: false } : null;
  }
  const best = list[picked];
  if (!best || !text) return null;
  const label = best.command ? `/${best.command.method}` : best.label;
  if (!label.toLowerCase().startsWith(text.toLowerCase()) || label.length === text.length) return null;
  return { rest: label.slice(text.length) + (best.command ? " " : ""), takes: true };
}

function remembered() {
  try {
    const kept = JSON.parse(localStorage.getItem(HISTORY) || "[]");
    return Array.isArray(kept) ? kept.filter((line) => typeof line === "string") : [];
  } catch {
    return [];
  }
}

function remember(line) {
  const kept = remembered().filter((l) => l !== line);
  kept.push(line);
  localStorage.setItem(HISTORY, JSON.stringify(kept.slice(-MOST)));
}

// --- the bar -------------------------------------------------------------------------------------------

function Bar({ over }) {
  const id = over ? "cmd-over" : "cmd-home";
  const input = useRef(null);
  const [text, setText] = useState("");
  const [picked, setPicked] = useState(0);
  const [focused, setFocused] = useState(Boolean(over));
  const [data, setData] = useState({ commands: [], pages: [], plugins: [], modes: [], settings: [] });
  const [result, setResult] = useState(null);          // {line, busy, output, error}: the last command run
  const back = useRef(-1);                             // where the arrows are in the history; -1: not in it

  // Each is listed as soon as it is read: the settings take a second or two, and nothing waits for them.
  const read = () => {
    const into = (name, reading) => reading.then((found) => setData((d) => ({ ...d, [name]: found })), () => {});
    into("commands", readCommands());
    into("plugins", call("plugins", "list"));
    into("modes", call("approvals", "modes"));
    into("settings", pageCall("http", "all_settings", {}));
  };
  useEffect(() => pages.follow((found) => setData((d) => ({ ...d, pages: found }))), []);
  useEffect(() => {
    read();
    if (over) {
      input.current.focus();
      return undefined;
    }
    // Home stays drawn under a page (home.js): its bar is there, and out of sight.
    const mine = { focus: () => input.current && input.current.focus(),
      onScreen: () => Boolean(input.current && input.current.isConnected) && !document.body.classList.contains("paged") };
    inline = mine;
    return () => { if (inline === mine) inline = null; };
  }, []);

  const list = focused && back.current < 0 ? listFor(text, data) : [];
  const shown = Math.min(picked, Math.max(list.length - 1, 0));
  useEffect(() => {                                    // the one the arrow keys came to, in a list longer than its room
    if (shown >= 0) document.getElementById(`${id}-${shown}`)?.scrollIntoView({ block: "nearest" });
  }, [shown]);
  const ghost = focused && back.current < 0 ? ghostFor(text, list, shown, data) : null;
  const type = (value) => {
    back.current = -1;
    setText(value);
    setPicked(value === "/" ? -1 : 0);                 // nothing is picked by "/" alone, so Enter runs nothing
  };

  const run = async (c, args) => {
    const line = `/${c.method}${args ? ` ${args}` : ""}`;
    remember(line);
    type("");
    setResult({ line, busy: true });
    try {
      const output = await call("commands", "run", { name: c.name, args });
      setResult({ line, output: output == null ? "" : String(output) });
    } catch (error) {
      setResult({ line, error: error.message });
    }
    read();                                            // a command may have turned a plugin on or off
  };
  const act = (thing) => {
    if (thing.command) return run(thing.command, "");
    type("");
    thing.run();
    if (over) close();
  };
  const enter = () => {
    const p = parse(text);
    if (p.slash) {
      if (list.length && shown < 0) return;
      const exact = data.commands.find((c) => c.method === p.word);
      if (list.length && (shown > 0 || !exact)) return act(list[shown]);
      if (exact) return run(exact, p.args.trim());
      if (p.word) setResult({ line: text, error: `There is no command /${p.word}. Type / to see them.` });
      return;
    }
    if (list.length) return act(list[shown]);
    const [word, ...rest] = text.trim().split(/\s+/);       // as on the terminal, the "/" may be left out
    const named = data.commands.find((c) => c.method === word.toLowerCase());
    if (named) run(named, rest.join(" "));
  };
  const recall = (step) => {
    const kept = remembered();
    if (!kept.length) return;
    const at = back.current < 0 ? (step < 0 ? kept.length - 1 : -1) : back.current + step;
    if (at < 0 || at >= kept.length) {
      back.current = -1;
      setText("");
      return;
    }
    back.current = at;
    setText(kept[at]);
  };
  const keys = (event) => {
    const end = event.currentTarget.selectionStart === text.length;
    if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      const step = event.key === "ArrowDown" ? 1 : -1;
      event.preventDefault();
      if (list.length) setPicked((Math.max(shown, step > 0 ? -1 : 0) + step + list.length) % list.length);
      else if (back.current >= 0 || !text) recall(step);
    } else if ((event.key === "Tab" || (event.key === "ArrowRight" && end)) && ghost && ghost.takes) {
      event.preventDefault();
      type(text + ghost.rest);
    } else if (event.key === "Enter") {
      event.preventDefault();
      enter();
    } else if (event.key === "Escape") {
      event.preventDefault();
      if (over) close();
      else if (text) type("");
      else if (result) setResult(null);
      else input.current.blur();
    }
  };

  return html`<div class=${`cmd ${over ? "cmd-over" : "cmd-home"}`}>
    <div class="cmd-box">
    <div class="cmd-field">
      <input ref=${input} value=${text} role="combobox" aria-label="Command bar" aria-autocomplete="list"
        aria-expanded=${String(list.length > 0)} aria-controls=${`${id}-list`}
        aria-activedescendant=${list.length && shown >= 0 ? `${id}-${shown}` : undefined}
        placeholder="Type a page or a plugin, or / for a command" autocomplete="off" autocapitalize="off" spellcheck="false"
        enterkeyhint="go" onInput=${(event) => type(event.currentTarget.value)} onKeyDown=${keys}
        onFocus=${() => { setFocused(true); read(); }} onBlur=${() => setFocused(false)} />
      ${ghost ? html`<div class="cmd-ghost" aria-hidden="true"><span>${text}</span>${ghost.rest}</div>` : null}
      ${over || text ? null : html`<kbd class="cmd-key" aria-hidden="true">${SHORTCUT}</kbd>`}
    </div>
    ${list.length ? html`<ul class="cmd-list" id=${`${id}-list`} role="listbox">
      ${list.map((t, i) => html`<li key=${t.id} id=${`${id}-${i}`} role="option" aria-selected=${String(i === shown)}
          class=${i === shown ? "picked" : ""} onMouseDown=${(event) => { event.preventDefault(); act(t); }}
          onMouseMove=${() => i !== shown && setPicked(i)}>
        <span class="cmd-label">${t.label}</span>
        ${t.command && t.command.meta && t.command.meta.usage ? html`<span class="cmd-usage">${t.command.meta.usage}</span>` : null}
        <span class="cmd-detail">${t.detail}</span>
      </li>`)}
    </ul>` : null}
    </div>
    ${result ? html`<div class="cmd-result" aria-live="polite">
      ${result.busy ? null : html`<button type="button" class="sb-ghost cmd-x" aria-label="Close the answer" title="Close"
        onClick=${() => { setResult(null); input.current.focus(); }}>×</button>`}
      <div class="cmd-line">${result.line}${result.busy ? html` <${Spinner} label="Running" />` : null}</div>
      ${result.error ? html`<p class="sb-problem">${result.error}</p>`
        : result.output ? html`<pre class="cmd-output">${result.output}</pre>` : null}
    </div>` : null}
  </div>`;
}
