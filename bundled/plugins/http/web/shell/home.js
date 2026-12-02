// Home, for now: the plugins there are, and a few questions to try the dialogs with. Step 3 makes this the
// index of every plugin's pages, with enable and disable.

import { ask, call } from "./api.js";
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

export function home(app) {
  const plugins = h("ul", { class: "list" }, h("li", { class: "muted" }, "Loading..."));
  app.replaceChildren(
    h("h1", {}, "Second Brain"),
    h("section", {}, h("h2", {}, "Plugins"), plugins),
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
  call("plugins", "list").then((rows) => {
    plugins.replaceChildren(...rows.map((p) => h("li", { class: "plugin" },
      h("div", { class: "plugin-head" }, h("strong", {}, p.name), h("span", { class: `pill ${p.state}` }, p.enabled === false ? "off" : p.state)),
      p.description ? h("span", { class: "muted" }, p.description) : null,
      p.error ? h("span", { class: "problem" }, p.error) : null)));
  }).catch((error) => {
    plugins.replaceChildren(h("li", { class: "problem" }, error.message));
  });
}

export function notFound(app, path) {
  app.replaceChildren(
    h("h1", {}, "No page here"),
    h("p", {}, "Nothing offers ", h("code", {}, path), " yet. Plugins' pages come in a later step."),
    h("p", {}, h("a", { href: "/" }, "Home")));
}
