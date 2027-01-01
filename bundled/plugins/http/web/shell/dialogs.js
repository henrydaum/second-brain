// The kernel's dialogs, drawn only here, on top of everything: approvals and questions. They arrive on the event
// stream; answering on any device closes them on all ("dialog_closed"). What is typed into a question is kept
// as a draft on this device, so a reload (iOS reloads home-screen apps when it likes) loses nothing. Secrets are
// never kept. Over an approval is a drawing of the call and the plugins it came through (signal.js). Its answer is sent, and
// seen in the drawing at once, however long Second Brain takes to take it: then the dialog goes. It is back, with what
// went wrong, if the answer did not get there.

import * as api from "./api.js";
import * as events from "./events.js";
import * as keep from "./keep.js";
import { h } from "./dom.js";
import { field, hasSecret, name, usePicker } from "/kit/v1/form.js";
import { pick } from "./picker.js";
import { signal } from "./signal.js";

const layer = document.getElementById("dialog-layer");
const open = new Map();               // id -> dialog, in the order they came
const sending = new Set();            // the draftKey of approvals answered here, until Second Brain has the answer
let shown = null;                     // the dialog on screen
let ending = null;                    // the approval just answered, while its drawing ends
let drawing = null;                   // the drawing on screen
let before = null;                    // what had the focus before the first dialog came: it has it back after the last

const LONGEST = 1200;                  // ms an answered approval stays at most

const draftKey = (dialog) => `dialog:${dialog.id}:${dialog.title}`;   // the kernel's ids start again at each restart

export function start() {
  usePicker(pick);                    // the shell browses with its own picker
  events.on("snapshot", (event) => {
    open.clear();
    for (const dialog of event.dialogs) if (!sending.has(draftKey(dialog))) open.set(dialog.id, dialog);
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

// An approval was answered here: its drawing ends, and only then the next dialog comes. The page is the person's again
// meanwhile.
async function finish(dialog, body) {
  const key = draftKey(dialog);
  ending = dialog;                    // the word that it is closed may come before the drawing is over
  sending.add(key);
  const sent = api.answer(dialog.id, body).then(() => "", (error) => (error.status === 404 ? "" : error.message));     // 404: answered already, elsewhere
  layer.classList.add("answered");
  giveBack();
  await Promise.race([drawing.answer(body.dismiss ? "no" : body.answer), new Promise((resolve) => setTimeout(resolve, LONGEST))]);     // in a tab out of sight nothing is drawn
  ending = null;
  layer.classList.remove("answered");
  close(dialog.id);
  const wrong = await sent;
  sending.delete(key);
  if (!wrong) return;
  open.set(dialog.id, { ...dialog, wrong });
  draw();
}

function giveBack() {
  if (before && before.isConnected && before.focus && (layer.contains(document.activeElement) || document.activeElement === document.body)) before.focus({ preventScroll: true });
}

function draw() {
  if (ending) return;
  if (shown && open.get(shown.id) && open.get(shown.id).title === shown.title) return;   // still open: leave it be
  shown = open.values().next().value || null;
  if (drawing) drawing.end();
  drawing = null;
  if (!shown) {
    giveBack();
    layer.hidden = true;
    layer.replaceChildren();
    before = null;
    return;
  }
  if (layer.hidden) before = document.activeElement;
  const box = build(shown);
  layer.replaceChildren(box);
  layer.hidden = false;
  if (shown.kind === "approval") drawing = signal(box.querySelector(".sig"), shown.detail);
  // The focus goes to what is to be typed in, else to the dialog itself, never to a button: it comes when it likes, and
  // the Enter or Space of somebody typing must not answer it. Tab leads to the first answer.
  (box.querySelector("input, select, textarea") || box).focus({ preventScroll: true });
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

// An approval's text, with how the call came here ("(started by you, through chat and agent)") in a quieter line.
function came(text) {
  const m = /\n\((started by [^\n]*)\)(?=\n|$)/.exec(text);
  if (!m) return [text];
  return [text.slice(0, m.index), h("span", { class: "whence" }, `${m[1][0].toUpperCase()}${m[1].slice(1)}.`), text.slice(m.index + m[0].length).trim()];
}

function build(dialog) {
  const schema = dialog.schema || { type: "string" };
  const problem = h("p", { class: "sb-problem", role: "alert" }, dialog.wrong || "");
  let busy = false;
  const send = async (body) => {
    if (busy) return;
    busy = true;
    if (dialog.kind === "approval") return finish(dialog, body);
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
  if (schema.oneOf && schema.oneOf.length <= 6 && schema.default === undefined) {     // a few answers with names: an approval's, or a question's
    content = h("div", { class: "actions" }, schema.oneOf.map((option, i) =>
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
    name(f, "aria-labelledby", `title-${dialog.id}`);
    content = h("form", { class: "answer", novalidate: true, onsubmit: (event) => { event.preventDefault(); send({ answer: f.get() ?? null }); } },
      schema.description ? h("p", { class: "sb-hint" }, schema.description) : null,
      f.el,
      h("div", { class: "actions" }, h("button", { type: "submit" }, "Send")));
  }

  const box = h("div", { class: "dialog", role: "dialog", tabindex: "-1", "aria-modal": "true", "aria-labelledby": `title-${dialog.id}` },
    dialog.kind === "approval" ? h("div", { class: "sig" }) : null,
    h("h2", { id: `title-${dialog.id}`, class: "sb-title" }, dialog.title),
    dialog.body ? h("p", { class: "body" }, dialog.kind === "approval" ? came(dialog.body) : addresses(dialog.body)) : null,
    content,
    problem,
    h("button", { type: "button", class: "sb-ghost x", "aria-label": "Close", title: "Close", onclick: () => send({ dismiss: true }) }, "×"));
  return box;
}
