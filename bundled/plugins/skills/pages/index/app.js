// The Skills page, at /skills: every skill the agent has, by name, each with where it comes from (the workspace, or the
// plugin that ships it) and its one line; one opens at ?s=<name> to read in full. A workspace skill that has a plugin's
// name says so: it is the one used.

import { html, mount, Page, Section, List, Row, Pill, Callout, Empty, Spinner, Button, useCall, useAddress, useCrumbs }
  from "/kit/v1/ui.js";
import { Markdown } from "/kit/v1/markdown.js";

function App() {
  const [params, go] = useAddress();
  const chosen = params.get("s") || "";
  const skills = useCall("listed");
  useCrumbs(chosen ? [chosen] : []);
  if (chosen) return html`<${Skill} name=${chosen} back=${() => go("")} />`;
  const list = skills.data || [];
  return html`<${Page} title="Skills"
      subtitle="Procedures the agent follows when a task fits one. Its own are in the workspace's skills folder; plugins ship the rest.">
    ${skills.error ? html`<${Callout} tone="bad">${skills.error.message}<//>` : null}
    ${!skills.data ? html`<${Spinner} />`
      : !list.length ? html`<${Empty} title="No skills yet">The agent writes one when it works something out that will come up again.<//>`
      : html`<${Section} title=${`${list.length} skill${list.length === 1 ? "" : "s"}`}>
          <${List}>${list.map((s) => html`<${Row} key=${s.name} title=${s.name} detail=${s.description}
            meta=${html`<${Pill}>${s.plugin || "workspace"}<//>${s.shadows ? html` <${Pill} tone="notice">instead of ${s.shadows}'s<//>` : null}`}
            onClick=${() => go(`?s=${encodeURIComponent(s.name)}`)} />`)}<//>
        <//>`}
  <//>`;
}

function Skill({ name, back }) {
  const got = useCall("read", { name });
  return html`<${Page} title=${name} actions=${html`<${Button} variant="secondary" size="sm" onClick=${back}>All skills<//>`}>
    ${got.error ? html`<${Callout} tone="bad">${got.error.message}<//>`
      : !got.data ? html`<${Spinner} />`
      : html`<${Markdown} text=${got.data.text.replace(/^description:.*\n+/i, "")} />`}
  <//>`;
}

mount(App);
