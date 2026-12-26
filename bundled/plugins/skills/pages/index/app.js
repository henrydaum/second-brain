// The Skills page, at /skills: every skill the agent has, by name, each with where it comes from (the workspace, or the
// plugin that ships it) and its one line; one opens at ?s=<name> to read in full, with the other files in its folder
// (scripts, templates), each opening in the viewer over the page. A workspace skill that has a plugin's name says so: it
// is the one used.

import { html, mount, Page, Section, List, Row, Pill, Callout, Empty, Spinner, Button, useCall, useAddress, useCrumbs }
  from "/kit/v1/ui.js";
import { Markdown } from "/kit/v1/markdown.js";
import { mark, unfinished } from "./mark.js";

function App() {
  const [params, go] = useAddress();
  const chosen = params.get("s") || "";
  const skills = useCall("listed");
  useCrumbs(chosen ? [chosen] : []);
  if (chosen) return html`<${Skill} name=${chosen} back=${() => go("")} />`;
  const list = skills.data || [];
  return html`<${Page} title="Skills" mark=${list.length ? mark : null}
      subtitle="Procedures the agent follows when a task fits one. Its own are in the workspace's skills folder; plugins ship the rest.">
    ${skills.error ? html`<${Callout} tone="bad">${skills.error.message}<//>` : null}
    ${!skills.data ? html`<${Spinner} />`
      : !list.length ? html`<${Empty} mark=${unfinished} title="No skills yet">The agent writes one when it works something out that will come up again.<//>`
      : html`<${Section} title=${`${list.length} skill${list.length === 1 ? "" : "s"}`}>
          <${List}>${list.map((s) => html`<${Row} key=${s.name} title=${s.name} detail=${s.description}
            meta=${html`${s.files ? html`<${Pill}>${count(s.files, "file")}<//> ` : null}<${Pill}>${s.plugin || "workspace"}<//>${s.shadows ? html` <${Pill} tone="notice">instead of ${s.shadows}'s<//>` : null}`}
            onClick=${() => go(`?s=${encodeURIComponent(s.name)}`)} />`)}<//>
        <//>`}
  <//>`;
}

function Skill({ name, back }) {
  const got = useCall("read", { name });
  return html`<${Page} title=${name} actions=${html`<${Button} variant="secondary" size="sm" onClick=${back}>All skills<//>`}>
    ${got.error ? html`<${Callout} tone="bad">${got.error.message}<//>`
      : !got.data ? html`<${Spinner} />`
      : html`
        ${got.data.files.length ? html`<${Section} title=${`Beside it: ${count(got.data.files.length, "file")}`}>
          <${List}>${got.data.files.map((f) => html`<${Row} key=${f.path} title=${f.path} meta=${size(f.size)}
            onClick=${() => sb.panel("/viewer/view?path=" + encodeURIComponent(f.full))} />`)}<//>
        <//>` : null}
        <${Markdown} text=${got.data.text.replace(/^(---\s*\n[^]*?\n---|description:.*)\s*\n/i, "")} />`}
  <//>`;
}

const count = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;

function size(bytes) {
  if (bytes == null) return "";
  if (bytes < 1024) return `${bytes} B`;
  return bytes < 1024 * 1024 ? `${Math.round(bytes / 1024)} KB` : `${(bytes / 1024 / 1024).toFixed(1)} MB`;
}

mount(App);
