// The settings page: every plugin's settings, each drawn from its schema with the kit's fields (the same ones the
// shell's dialogs use), read and stored through the http plugin's page methods all_settings and change_setting.
// An unsaved edit is kept with sb.keep, so a reload keeps it; a secret is never kept, nor ever sent here.
// A setting changed elsewhere (another tab or device, the console, a plugin) is drawn again when the shell says so
// (sb.on("changed")); an edit not yet saved stays, as a draft.
// /settings?key=plugin.setting opens at that setting: in view, marked, named in the bar (a notice links there).
// The index (at the left, or at the top on a phone) goes to a plugin's settings; the search shows only the settings
// whose plugin, name, title or description has every word typed.

import { h } from "/kit/v1/dom.js";
import { field, labelled } from "/kit/v1/form.js";

const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
const box = document.getElementById("plugins");
const index = document.getElementById("index");
const search = document.getElementById("search");
const none = document.getElementById("none");
const sections = new Map();           // plugin -> its section, as last drawn

search.addEventListener("input", filter);
search.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && search.value) {
    event.preventDefault();                 // used: in a popup, Escape clears the search and leaves the popup open
    search.value = "";
    filter();
  }
});

// The index marks the plugin whose settings are at the top of the page now.
// Several come in at once at the first drawing: the highest of them is the one at the top.
const seen = new IntersectionObserver((entries) => {
  const top = entries.filter((e) => e.isIntersecting).sort((a, b) => a.boundingClientRect.top - b.boundingClientRect.top)[0];
  if (!top) return;
  for (const b of index.children) {
    if (b.dataset.plugin === top.target.dataset.plugin) b.setAttribute("aria-current", "true");
    else b.removeAttribute("aria-current");
  }
}, { rootMargin: "0px 0px -70% 0px" });

const rows = new Map();               // "plugin.setting" -> {row, s}: each drawn setting, as last drawn
let drawn = "";                       // which plugins and settings are drawn: when it changes, all is drawn again

async function load() {
  let plugins;
  try {
    plugins = await sb.call("all_settings");
  } catch (error) {
    if (!drawn) box.replaceChildren(h("p", { class: "sb-problem" }, error.message));
    return;
  }
  const now = JSON.stringify(plugins.map((p) => [p.plugin, p.running, p.settings.map((s) => s.name)]));
  if (now !== drawn) {
    drawn = now;
    rows.clear();
    sections.clear();
    box.replaceChildren(...(plugins.length ? plugins.map(plugin) : [h("p", { class: "sb-muted" }, "No plugin has settings.")]));
    index.replaceChildren(...plugins.map((p) => h("button", {
      type: "button", "data-plugin": p.plugin, onclick: () => sections.get(p.plugin)?.scrollIntoView({ block: "start" }),
    }, p.plugin)));
    for (const section of sections.values()) seen.observe(section);
    filter();
    return;
  }
  for (const p of plugins) {
    for (const s of p.settings) {
      const known = rows.get(`${p.plugin}.${s.name}`);
      if (known && !(same(known.s.value, s.value) && known.s.set === s.set)) draw(known.row, p.plugin, s);
    }
  }
}

const { url } = await sb.ready();
await load();
aim(url.search);
sb.on("changed", load);
sb.on("address", ({ search }) => aim(search));

// The setting ?key= names: scrolled to and marked, its field focused where there is a keyboard to type with.
function aim(address) {
  const key = new URLSearchParams(address).get("key") || "";
  for (const el of box.querySelectorAll(".setting.aimed")) el.classList.remove("aimed");
  const known = rows.get(key);
  sb.crumbs(known ? [key] : []);
  if (!known) return;
  if (known.row.hidden) {                         // the search hides it: show everything
    search.value = "";
    filter();
  }
  known.row.classList.add("aimed");
  known.row.scrollIntoView({ block: "center" });
  const input = known.row.querySelector("input, select, textarea");
  if (input && matchMedia("(pointer: fine)").matches) input.focus({ preventScroll: true });
}

// Show only what matches the search: a setting whose plugin, name, title or description has every word typed.
function filter() {
  const words = search.value.toLowerCase().split(/\s+/).filter(Boolean);
  let shown = 0;
  for (const [key, { row, s }] of rows) {
    const text = `${key} ${s.schema.title || ""} ${s.schema.description || ""}`.toLowerCase();
    row.hidden = !words.every((w) => text.includes(w));
    if (!row.hidden) shown++;
  }
  for (const [name, section] of sections) {
    section.hidden = ![...section.querySelectorAll(".setting")].some((row) => !row.hidden);
    const entry = index.querySelector(`[data-plugin="${CSS.escape(name)}"]`);
    if (entry) entry.hidden = section.hidden;
  }
  none.hidden = shown > 0 || rows.size === 0;
}
function plugin(p) {
  const section = h("section", { class: "plugin sb-section", "data-plugin": p.plugin },
    h("div", { class: "sb-section-head" }, h("h2", { class: "sb-eyebrow" }, p.plugin),
      p.running ? null : h("span", { class: "sb-pill sb-caution" }, "not running")),
    p.description ? h("p", { class: "sb-muted" }, p.description) : null,
    h("div", { class: "settings" }, p.settings.map((s) => setting(p.plugin, s))));
  sections.set(p.plugin, section);
  return section;
}

// One setting: its field, Save once it is changed, and Reset while it is not the default.
function setting(owner, s) {
  const row = h("div", { class: "setting" });
  draw(row, owner, s);
  return row;
}

function draw(row, owner, s) {
  const secret = s.schema.writeOnly === true;
  const key = `${owner}.${s.name}`;
  rows.set(key, { row, s });
  const draft = secret ? undefined : sb.keep(key);
  const shown = draft !== undefined ? draft : s.value;
  const changed = () => {
    const now = f.get();
    const edited = secret ? Boolean(now) : !same(now, s.value);
    save.disabled = !edited;
    saved.textContent = "";
    if (!secret) sb.keep(key, edited ? now : undefined);
  };
  const f = field(s.schema, secret ? "" : shown, changed);
  if (secret && f.el.matches("input")) f.el.placeholder = s.set ? "Set. Type a new one to replace it" : "Not set";
  const problem = h("p", { class: "sb-problem", role: "alert" });
  const saved = h("span", { class: "saved", role: "status" });
  const store = async (value, button) => {
    button.disabled = true;
    problem.textContent = "";
    try {
      const now = await sb.call("change_setting", { plugin: owner, name: s.name, value });
      if (!secret) sb.keep(key, undefined);
      draw(row, owner, now);
      row.querySelector(".saved").textContent = "Saved.";
    } catch (error) {
      problem.textContent = error.message;           // the kernel's words: what is wrong, or that it was refused
      button.disabled = false;
    }
  };
  const save = h("button", { type: "button", class: "sb-btn sb-sm", disabled: true, onclick: () => store(f.get() ?? null, save) }, "Save");
  const reset = s.set && "default" in s.schema
    ? h("button", { type: "button", class: "sb-btn sb-sm sb-ghost", onclick: () => store(s.schema.default, reset) }, secret ? "Clear" : "Reset to default")
    : null;
  row.replaceChildren(
    labelled(s.schema.title || s.name, s.schema.description, false, f),
    h("div", { class: "setting-actions" }, save, reset, saved),
    problem);
  if (draft !== undefined && !same(draft, s.value)) save.disabled = false;
}
