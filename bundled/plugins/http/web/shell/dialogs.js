// The kernel's dialogs, drawn only here, on top of everything: approvals and questions. They arrive on the event
// stream; answering on any device closes them on all ("dialog_closed"). What is typed into a question is kept
// as a draft on this device, so a reload (iOS reloads home-screen apps when it likes) loses nothing. Secrets are
// never kept.

import * as api from "./api.js";
import * as events from "./events.js";
import * as keep from "./keep.js";
import { h } from "./dom.js";
import { field, hasSecret, usePicker } from "/kit/v1/form.js";
import { pick } from "./picker.js";

const layer = document.getElementById("dialog-layer");
const open = new Map();               // id -> dialog, in the order they came
let shown = null;                     // the dialog on screen
let before = null;                    // what had the focus before the first dialog came: it has it back after the last

const draftKey = (dialog) => `dialog:${dialog.id}:${dialog.title}`;   // the kernel's ids start again at each restart

export function start() {
  usePicker(pick);                    // the shell browses with its own picker
  events.on("snapshot", (event) => {
    open.clear();
    for (const dialog of event.dialogs) open.set(dialog.id, dialog);
    const live = new Set([...open.values()].map(draftKey));
    for (const key of keep.keys("dialog:")) if (!live.has(key)) keep.drop(key);
    draw();
  });
  events.on("dialog", (event) => {
    open.set(event.dialog.id, event.dialog);
    draw();
  });
  events.on("dialog_closed", (event) => close(event.id));
}

function close(id) {
  const dialog = open.get(id);
  if (dialog) keep.drop(draftKey(dialog));
  open.delete(id);
  draw();
}

function draw() {
  if (shown && open.get(shown.id) && open.get(shown.id).title === shown.title) return;   // still open: leave it be
  shown = open.values().next().value || null;
  if (!shown) {
    layer.hidden = true;
    layer.replaceChildren();
    if (before && before.isConnected && before.focus) before.focus({ preventScroll: true });
    before = null;
    return;
  }
  if (layer.hidden) before = document.activeElement;
  const box = build(shown);
  layer.replaceChildren(box);
  layer.hidden = false;
  const first = box.querySelector("input, select, textarea, .actions button");
  if (first) first.focus({ preventScroll: true });
}

// A question's text with its web addresses made links, opening in a new tab (a sign-in's page, to open rather than
// copy). Not an approval's: a site it asks about is not one to visit. Text stays text (h puts it in as text).
const ADDRESS = /https?:\/\/[^\s<>"']+[^\s<>"'.,;:!?)\]]/g;
function addresses(text) {
  const out = [];
  let at = 0;
  for (const m of text.matchAll(ADDRESS)) {
    out.push(text.slice(at, m.index), h("a", { href: m[0], target: "_blank", rel: "noopener noreferrer" }, m[0]));
    at = m.index + m[0].length;
  }
  out.push(text.slice(at));
  return out;
}

function build(dialog) {
  const schema = dialog.schema || { type: "string" };
  const problem = h("p", { class: "sb-problem", role: "alert" });
  let busy = false;
  const send = async (body) => {
    if (busy) return;
    busy = true;
    box.classList.add("busy");
    problem.textContent = "";
    try {
      await api.answer(dialog.id, body);
      close(dialog.id);
    } catch (error) {
      if (error.status === 404) {
        close(dialog.id);                              // answered already, elsewhere: nothing left to ask
      } else {
        problem.textContent = error.message;           // the kernel's own words: what is wrong with the answer
      }
    } finally {
      busy = false;
      box.classList.remove("busy");
    }
  };

  let content;
  if (dialog.kind === "approval") {
    content = h("div", { class: "actions" }, (schema.oneOf || []).map((option, i) =>
      h("button", { type: "button", class: i ? "sb-secondary" : "", onclick: () => send({ answer: option.const }) },
        option.title || String(option.const))));
  } else if (schema.type === "boolean" && !schema.enum && !schema.oneOf) {
    content = h("div", { class: "actions" },
      h("button", { type: "button", onclick: () => send({ answer: true }) }, "Yes"),
      h("button", { type: "button", class: "sb-secondary", onclick: () => send({ answer: false }) }, "No"));
  } else {
    const secret = hasSecret(schema);              // no draft is kept of a question with a secret in it
    const draft = secret ? undefined : keep.get(draftKey(dialog));
    let f = null;
    f = field(schema, draft !== undefined ? draft : schema.default, () => {
      if (!secret && f) keep.set(draftKey(dialog), f.get());
    });
    content = h("form", { class: "answer", novalidate: true, onsubmit: (event) => { event.preventDefault(); send({ answer: f.get() ?? null }); } },
      schema.description ? h("p", { class: "sb-hint" }, schema.description) : null,
      f.el,
      h("div", { class: "actions" }, h("button", { type: "submit" }, "Send")));
  }

  const box = h("div", { class: "dialog", role: "dialog", "aria-modal": "true", "aria-labelledby": `title-${dialog.id}` },
    h("button", { type: "button", class: "sb-ghost x", "aria-label": "Close", title: "Close", onclick: () => send({ dismiss: true }) }, "×"),
    h("h2", { id: `title-${dialog.id}` }, dialog.title),
    dialog.body ? h("p", { class: "body" }, dialog.kind === "approval" ? dialog.body : addresses(dialog.body)) : null,
    content,
    problem);
  return box;
}
