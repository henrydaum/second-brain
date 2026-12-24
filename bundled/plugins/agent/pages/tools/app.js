// The Tools page, at /agent/tools: every tool the agent is offered now, as its model sees them, by the plugin each
// comes from. One opens at ?t=<name>: its whole description, which is what the model reads, and its parameters.
// A stopped plugin's tools are not offered, so they are not here.

import { html, mount, Page, Section, List, Row, Pill, Callout, Empty, Spinner, Button, useCall, useAddress, useCrumbs }
  from "/kit/v1/ui.js";
import { mark } from "./mark.js";

const firstLine = (text) => String(text || "").trim().split(/\r?\n/)[0];

function App() {
  const [params, go] = useAddress();
  const chosen = params.get("t") || "";
  const tools = useCall("offered");
  useCrumbs(chosen ? [chosen] : []);
  const list = tools.data || [];
  if (chosen && tools.data) {
    const tool = list.find((t) => t.name === chosen);
    return html`<${Tool} tool=${tool} name=${chosen} back=${() => go("")} />`;
  }
  const plugins = [...new Set(list.map((t) => t.plugin))];
  return html`<${Page} title="Tools" subtitle="What the agent can do now: each tool, as its model reads it, by the plugin it comes from." mark=${mark}>
    ${tools.error ? html`<${Callout} tone="bad">${tools.error.message}<//>` : null}
    ${!tools.data ? html`<${Spinner} />`
      : !list.length ? html`<${Empty} title="No tools">No running plugin offers the agent a tool.<//>`
      : plugins.map((p) => {
        const mine = list.filter((t) => t.plugin === p);
        return html`<${Section} key=${p} title=${`${p} (${mine.length})`}>
          <${List}>${mine.map((t) => html`<${Row} key=${t.name} title=${t.name} detail=${t.label || firstLine(t.description)}
            onClick=${() => go(`?t=${encodeURIComponent(t.name)}`)} />`)}<//>
        <//>`;
      })}
  <//>`;
}

function Tool({ tool, name, back }) {
  const all = html`<${Button} variant="secondary" size="sm" onClick=${back}>All tools<//>`;
  if (!tool) return html`<${Page} title=${name} actions=${all}><${Callout} tone="caution">The agent is not offered this tool now.<//><//>`;
  const props = (tool.parameters && tool.parameters.properties) || {};
  const needed = new Set((tool.parameters && tool.parameters.required) || []);
  const names = Object.keys(props);
  return html`<${Page} title=${tool.name} subtitle=${tool.label ? `${tool.label}, from ${tool.plugin}` : `from ${tool.plugin}`} actions=${all}>
    <${Section} title="What the model reads"><pre class="tool-doc">${tool.description || "(no description)"}</pre><//>
    <${Section} title="Parameters">
      ${names.length ? html`<${List}>${names.map((n) => html`<${Row} key=${n} title=${n}
          detail=${props[n].description || ""}
          meta=${html`<${Pill}>${kind(props[n])}<//>${needed.has(n) ? html` <${Pill} tone="notice">required<//>` : null}`} />`)}<//>`
        : html`<p class="sb-muted">None.</p>`}
    <//>
  <//>`;
}

// A parameter's type in a word: "string", "list of string", "one of a, b", "any".
function kind(p) {
  if (Array.isArray(p.enum)) return `one of ${p.enum.join(", ")}`;
  if (p.type === "array") return `list of ${(p.items && p.items.type) || "any"}`;
  if (Array.isArray(p.type)) return p.type.join(" or ");
  if (p.anyOf) return p.anyOf.map((a) => a.type || "any").join(" or ");
  return p.type || "any";
}

mount(App);
