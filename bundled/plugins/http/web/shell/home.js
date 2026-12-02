// Home, for now: the plugins, each with its pages, and a few questions to try the dialogs with. Step 3 adds enable
// and disable. It is read again when the server says a plugin or a page changed (the event "pages").

import { ask, call, pages } from "./api.js";
import { h } from "./dom.js";
import { toast } from "./notices.js";

const TRIES = [
  { label: "A text question", question: { title: "What should this test be called?", body: "Type a little, then reload the page: it is still there.", schema: { type: "string" } } },
  { label: "A number", question: { title: "How many?", schema: { type: "integer", minimum: 1, maximum: 10, description: "From 1 to 10." } } },
  { label: "Yes or no", question: { title: "Is this working?", schema: { type: "boolean" } } },
  {
    label: "A form", question: {
      title: "Describe a test", body: "Every kind of field a question can have.", schema: {
        type: "object", required: ["name"], properties: {
          name: { type: "string", title: "Name" },
          size: { type: "string", title: "Size", enum: ["small", "medium", "large"] },
          urgent: { type: "boolean", title: "Urgent" },
          count: { type: "number", title: "Count" },
          tags: { type: "array", title: "Tags", items: { type: "string" } },
        },
      },
    },
  },
  { label: "A folder", question: { title: "Which folder?", schema: { type: "string", format: "folder" } } },
  { label: "A file", question: { title: "Which file?", schema: { type: "string", format: "file" } } },
  { label: "A secret", question: { title: "A pretend API key", body: "Hidden as it is typed, and never kept as a draft.", schema: { type: "string", writeOnly: true } } },
  { label: "An approval", question: { title: "Let the test go ahead", approve: true } },
];

let list = null;                      // Home's list of plugins, while Home is on screen

export function home(app) {
  list = h("ul", { class: "list" }, h("li", { class: "muted" }, "Loading..."));
  app.replaceChildren(
    h("h1", {}, "Second Brain"),
    h("section", {}, h("h2", {}, "Plugins"), list),
    h("section", {},
      h("h2", {}, "Try a question"),
      h("p", { class: "muted" }, "Each one asks through the kernel, so it shows on every device that has this open."),
      h("div", { class: "tries" }, TRIES.map((t) => h("button", {
        type: "button", class: "secondary", onclick: async () => {
          try {
            await ask(t.question);
          } catch (error) {
            toast(error.message, "error");
          }
        },
      }, t.label)))));
  refresh();
}

// Read the plugins and their pages again, if Home is on screen: a plugin or a page came, went or changed.
export async function refresh() {
  const shown = list;
  if (!shown || !shown.isConnected) return;
  let plugins, found;
  try {
    [plugins, found] = await Promise.all([call("plugins", "list"), pages()]);
  } catch (error) {
    if (shown.isConnected) shown.replaceChildren(h("li", { class: "problem" }, error.message));
    return;
  }
  if (!shown.isConnected) return;
  shown.replaceChildren(...plugins.map((p) => {
    const own = found.filter((page) => page.plugin === p.name);
    return h("li", { class: "plugin" },
      h("div", { class: "plugin-head" }, h("strong", {}, p.name), h("span", { class: `pill ${p.state}` }, p.enabled === false ? "off" : p.state),
        toggle(p)),
      p.description ? h("span", { class: "muted" }, p.description) : null,
      p.error ? h("span", { class: "problem" }, p.error) : null,
      own.length ? h("ul", { class: "pages" }, own.map((page) => h("li", {},
        page.running ? h("a", { href: page.path }, page.title) : h("span", { class: "muted" }, page.title),
        h("span", { class: "muted" }, ` ${page.path}`)))) : null);
  }));
}

// Turn a plugin off (it stays off through restarts and edits) or on again. Turning another plugin off asks the
// person first, through the kernel; turning this one (http) off takes the site away, so the shell asks too.
function toggle(p) {
  const on = p.enabled !== false;
  const button = h("button", {
    type: "button", class: "secondary small", onclick: async () => {
      if (on && p.name === "http" && !confirm("This turns off the web front end, this page included. Turn it on again from the terminal: /plugins enable http")) return;
      button.disabled = true;
      try {
        await call("plugins", on ? "disable" : "enable", { name: p.name });
      } catch (error) {
        toast(error.message, "error");
      }
      button.disabled = false;
      refresh();
    },
  }, on ? "Disable" : "Enable");
  return button;
}

export function notFound(app, path) {
  app.replaceChildren(
    h("h1", {}, "No page here"),
    h("p", {}, "Nothing offers ", h("code", {}, path), ". A plugin's page is at /<plugin>/<page>; Home lists them."),
    h("p", {}, h("a", { href: "/" }, "Home")));
}
