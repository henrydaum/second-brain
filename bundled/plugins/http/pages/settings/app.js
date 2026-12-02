// The settings page: every plugin's settings, each drawn from its schema with the kit's fields (the same ones the
// shell's dialogs use), read and stored through the http plugin's page methods all_settings and change_setting.
// An unsaved edit is kept with sb.keep, so a reload keeps it; a secret is never kept, nor ever sent here.

import { h } from "/kit/v1/dom.js";
import { field, labelled } from "/kit/v1/form.js";

const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
const box = document.getElementById("plugins");

await sb.ready();
try {
  const plugins = await sb.call("all_settings");
  box.replaceChildren(...(plugins.length ? plugins.map(plugin) : [h("p", { class: "sb-muted" }, "No plugin has settings.")]));
} catch (error) {
  box.replaceChildren(h("p", { class: "sb-problem" }, error.message));
}

function plugin(p) {
  return h("section", { class: "plugin" },
    h("div", { class: "plugin-head" }, h("h2", {}, p.plugin), p.running ? null : h("span", { class: "pill" }, "not running")),
    p.description ? h("p", { class: "sb-muted" }, p.description) : null,
    h("div", { class: "settings" }, p.settings.map((s) => setting(p.plugin, s))));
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
  const save = h("button", { type: "button", disabled: true, onclick: () => store(f.get() ?? null, save) }, "Save");
  const reset = s.set && "default" in s.schema
    ? h("button", { type: "button", class: "sb-secondary", onclick: () => store(s.schema.default, reset) }, secret ? "Clear" : "Reset to default")
    : null;
  row.replaceChildren(
    labelled(s.schema.title || s.name, s.schema.description, false, f),
    h("div", { class: "setting-actions" }, save, reset, saved),
    problem);
  if (draft !== undefined && !same(draft, s.value)) save.disabled = false;
}
