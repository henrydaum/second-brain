// The path picker: browse this computer's folders (fs.list, which is free) and choose a file or a folder.
// pick("folder" | "file", start) -> the chosen absolute path, or null if the person cancelled.

import { call } from "./api.js";
import { h } from "./dom.js";

export function pick(kind, start) {
  return new Promise((resolve) => {
    let here = "";
    const where = h("input", { type: "text", spellcheck: "false", "aria-label": "Folder" });
    const entries = h("ul", { class: "entries" });
    const problem = h("p", { class: "sb-problem", role: "alert" });
    const finish = (value) => {
      sheet.remove();
      resolve(value);
    };
    const open = async (path) => {
      problem.textContent = "";
      try {
        const listing = await call("fs", "list", { path, details: true, limit: 2000 });
        here = listing.root;
        where.value = here;
        const shown = listing.entries
          .filter((e) => e.is_dir || kind === "file")
          .sort((a, b) => (b.is_dir - a.is_dir) || a.name.localeCompare(b.name));
        entries.replaceChildren(...shown.map((e) => h("li", {},
          h("button", { type: "button", class: "sb-ghost entry", onclick: () => (e.is_dir ? open(e.path) : finish(e.path)) },
            e.is_dir ? `${e.name}/` : e.name))));
        if (!shown.length) entries.replaceChildren(h("li", { class: "sb-muted" }, kind === "file" ? "Nothing here" : "No folders here"));
        if (listing.truncated) entries.append(h("li", { class: "sb-muted" }, "Only the first 2,000 are shown"));
      } catch (error) {
        problem.textContent = error.message;
      }
    };
    const sheet = h("div", { class: "picker", role: "dialog", "aria-modal": "true", "aria-label": `Choose a ${kind}` },
      h("h2", { class: "sb-title" }, `Choose a ${kind}`),
      h("form", { class: "where", onsubmit: (e) => { e.preventDefault(); open(where.value); } },
        h("button", { type: "button", class: "sb-secondary", onclick: () => open(parent(here)) }, "Up"),
        where,
        h("button", { type: "submit", class: "sb-secondary" }, "Go")),
      problem,
      entries,
      h("div", { class: "actions" },
        h("button", { type: "button", class: "sb-secondary", onclick: () => finish(null) }, "Cancel"),
        kind === "folder" ? h("button", { type: "button", onclick: () => finish(here) }, "Choose this folder") : null));
    document.body.append(sheet);
    (async () => {
      let first = start;
      if (!first) {
        try {
          first = await call("paths", "get", { name: "workspace" });
        } catch {
          first = "/";
        }
      } else if (kind === "file") {
        first = parent(start);
      }
      await open(first);
      where.focus();
    })();
  });
}

// The folder a path is in: "C:\Users\x" -> "C:\Users", "C:\Users" -> "C:\", "/home" -> "/".
export function parent(path) {
  const trimmed = path.replace(/[\\/]+$/, "");
  const cut = Math.max(trimmed.lastIndexOf("/"), trimmed.lastIndexOf("\\"));
  if (cut < 0) return path;
  const up = trimmed.slice(0, cut);
  if (/^[A-Za-z]:$/.test(up)) return `${up}\\`;
  return up || "/";
}
