// The kit's gallery: every part of /kit/v1 on one page, in either of its looks (Blocky, the default, and Round), with tokens on sliders.
// It is also the kit's test: a look that breaks a component means the component is wrong. Built only with the kit.

import {
  html, mount, useState, useEffect, Page, Section, Stack, Cluster, Card, List, Row, Button, IconButton, Field, Select,
  Switch, Tabs, Menu, Collapsible, Pill, Callout, Empty, Mark, Spinner, Icon, useCall, useKept, useAddress,
} from "/kit/v1/ui.js";
import { Code } from "/kit/v1/code.js";
import { Markdown } from "/kit/v1/markdown.js";

const LOOKS = [{ id: "blocky", label: "Blocky" }, { id: "round", label: "Round" }];
const COLOURS = ["bg", "card", "surface", "fg", "muted", "line", "accent", "accent-fg", "bad", "caution", "notice", "live", "you"];
const KNOBS = [
  { token: "--sb-round", label: "Corners", min: 0, max: 2, step: 0.1, unit: "", initial: 1 },
  { token: "--sb-text", label: "Text size", min: 12, max: 18, step: 0.5, unit: "px", initial: 14 },
  { token: "--sb-space", label: "Card padding", min: 8, max: 28, step: 1, unit: "px", initial: 16 },
];

function App() {
  const [params, go] = useAddress();
  const look = params.get("look") === "round" ? "round" : "blocky";
  const [knobs, setKnobs] = useKept("knobs", {});
  const [shown, setShown] = useState({});         // each knob's token as the look sets it, for a slider not moved
  useEffect(() => {
    document.documentElement.dataset.look = look;
    const style = getComputedStyle(document.documentElement);
    setShown(Object.fromEntries(KNOBS.map((k) => [k.token, parseFloat(style.getPropertyValue(k.token)) * (k.unit === "px" && style.getPropertyValue(k.token).includes("rem") ? 16 : 1)])));
  }, [look]);
  useEffect(() => {
    for (const k of KNOBS) {
      if (knobs[k.token] === undefined) document.documentElement.style.removeProperty(k.token);
      else document.documentElement.style.setProperty(k.token, knobs[k.token] + k.unit);
    }
  }, [knobs]);

  return html`<${Page} title="Kit"
      subtitle="Every part of /kit/v1, in the look picked below. A page's own CSS changes any of it."
      actions=${html`<${Menu} items=${[{ label: "Reset the sliders", icon: "refresh", onClick: () => setKnobs({}) }]} />`}>
    <${Section} title="Look">
      <${Tabs} tabs=${LOOKS} value=${look} onChange=${(id) => go(id === "blocky" ? "" : { look: id }, { replace: true })} />
      <div class="knobs">
        ${KNOBS.map((k) => html`<${Field} label=${k.label}>
          <input type="range" min=${k.min} max=${k.max} step=${k.step} value=${knobs[k.token] ?? shown[k.token] ?? k.initial}
            onInput=${(e) => setKnobs({ ...knobs, [k.token]: Number(e.currentTarget.value) })} />
          <output>${k.token}: ${knobs[k.token] ?? shown[k.token] ?? k.initial}${k.unit}</output>
        <//>`)}
      </div>
    <//>
    <${Type} />
    <${Colours} />
    <${Buttons} />
    <${Fields} />
    <${Lists} />
    <${Status} />
    <${Writing} />
    <${Live} />
  <//>`;
}

function Type() {
  return html`<${Section} title="Type">
    <h1>A page's title</h1>
    <h2 class="sb-title">Another title, with the class sb-title</h2>
    <h2>A heading</h2>
    <h3>A smaller heading</h3>
    <p>Body text reads at <code>--sb-text</code>, with <a href="/settings">a link</a>, <strong>strong</strong> and <em>emphasis</em>. Keys look like <kbd>Ctrl</kbd> <kbd>K</kbd>. <small>Small text is muted.</small></p>
    <blockquote>A quotation, set off by a line.</blockquote>
    <pre><code>def hello(name):\n    return f"hello, {name}"</code></pre>
    <table>
      <thead><tr><th>Plugin</th><th>State</th><th>Pages</th></tr></thead>
      <tbody><tr><td>http</td><td>active</td><td>3</td></tr><tr><td>agent</td><td>stopped</td><td>1</td></tr></tbody>
    </table>
  <//>`;
}

function Colours() {
  return html`<${Section} title="Colour">
    <div class="grid">
      ${COLOURS.map((c) => html`<div class="swatch"><i style=${{ background: `var(--sb-${c})` }}></i>--sb-${c}</div>`)}
    </div>
  <//>`;
}

const KNOT = ["M69.9 82.0C70.8 77.1 71.6 72.2 71.4 67.2C71.2 61.9 69.9 56.4 67.8 51.2C65.7 45.9 62.9 41.0 59.4 36.5C56.0 32.2 52.0 28.3 47.5 25.3C43.2 22.4 38.6 20.2 33.9 19.0C29.6 17.9 25.1 17.6 21.0 18.4C17.3 19.1 13.8 20.7 11.1 23.1C8.5 25.4 6.7 28.5 6.0 31.8C5.2 35.3 5.6 39.1 6.8 42.7C8.2 46.7 10.6 50.4 13.7 53.6C17.1 57.1 21.3 60.0 25.9 62.3C30.7 64.7 36.1 66.3 41.5 67.1C47.1 67.9 52.9 67.9 58.5 67.1C63.9 66.3 69.3 64.7 74.1 62.3C78.7 60.0 82.9 57.1 86.3 53.6C89.4 50.4 91.8 46.7 93.2 42.7C94.4 39.1 94.8 35.3 94.0 31.8C93.3 28.5 91.5 25.4 88.9 23.1C86.2 20.7 82.7 19.1 79.0 18.4C74.9 17.6 70.4 17.9 66.1 19.0C61.4 20.2 56.8 22.4 52.5 25.3C48.0 28.3 44.0 32.2 40.6 36.5C37.1 41.0 34.3 45.9 32.2 51.2C30.1 56.4 28.8 61.9 28.6 67.2C28.4 72.2 29.2 77.1 30.1 82.0"];

function Buttons() {
  const [busy, setBusy] = useState(false);
  return html`<${Section} title="Buttons">
    <${Stack}>
      <${Cluster}>
        <${Button}>Primary<//>
        <${Button} variant="secondary">Secondary<//>
        <${Button} variant="ghost">Ghost<//>
        <${Button} variant="danger" icon="trash">Delete<//>
      <//>
      <${Cluster}>
        <${Button} icon="plus">With an icon<//>
        <${Button} size="sm" variant="secondary">Small<//>
        <${Button} busy=${busy} onClick=${() => { setBusy(true); setTimeout(() => setBusy(false), 1500); }}>${busy ? "Working" : "Busy for 1.5 s"}<//>
        <${Button} disabled>Disabled<//>
        <${IconButton} icon="copy" label="Copy" />
        <${IconButton} icon="search" label="Search" variant="secondary" />
        <${Menu} items=${[{ label: "Rename", icon: "file" }, { label: "Open elsewhere", icon: "external" }, { label: "Delete", icon: "trash", danger: true }]} />
      <//>
      <${Cluster}><button>A bare button</button><button class="sb-secondary">class="sb-secondary"</button></${Cluster}>
    <//>
  <//>`;
}

function Fields() {
  const [name, setName] = useKept("name", "");
  const [on, setOn] = useState(true);
  return html`<${Section} title="Fields">
    <${Stack} gap="1rem">
      <div class="fields">
        <${Field} label="Name" hint="Kept on this device as you type (useKept): reload and it is still here.">
          <input value=${name} onInput=${(e) => setName(e.currentTarget.value)} placeholder="Ada" />
        <//>
        <${Field} label="Size"><${Select} options=${["Small", "Medium", "Large"]} /><//>
        <${Field} label="Port" error=${name === "error" ? "Not a port." : ""} hint='Type "error" in Name to see an error.'>
          <input type="number" value="8765" />
        <//>
        <${Field} label="Notes"><textarea rows="3" placeholder="A textarea is in the mono font."></textarea><//>
      </div>
      <div class="checks">
        <label><input type="checkbox" checked /> A checkbox</label>
        <label><input type="radio" name="r" checked /> One</label>
        <label><input type="radio" name="r" /> Other</label>
        <${Switch} checked=${on} onChange=${setOn} label=${on ? "Switched on" : "Switched off"} />
      </div>
    <//>
  <//>`;
}

function Lists() {
  const [tab, setTab] = useState("rows");
  const [picked, setPicked] = useState(1);
  return html`<${Section} title="Lists and cards" actions=${html`<${Tabs} tabs=${[{ id: "rows", label: "Rows" }, { id: "cards", label: "Cards" }]} value=${tab} onChange=${setTab} />`}>
    ${tab === "rows" ? html`<${List}>
      ${["Trip planning", "Reading list", "Tax questions"].map((t, i) => html`<${Row} key=${t} title=${t}
        detail=${i === 0 ? "Day 2: the morning" : null} meta=${["2m", "1h", "Nov 30"][i]} selected=${picked === i}
        onClick=${() => setPicked(i)} actions=${html`<${IconButton} icon="more" label="More" />`} />`)}
      <${Row} title="A row that is a link" href="/settings" meta="Settings" />
    <//>` : html`<div class="grid">
      <${Card} title="A card" actions=${html`<${Pill}>new<//>`}><p>A surface raised off the page, for a group of things.</p><${Button} size="sm" variant="secondary">Open<//><//>
      <${Card} title="Another"><p class="sb-muted">Cards sit in a grid the page lays out; the kit draws only the card.</p><//>
    </div>`}
    <div style="margin-top: 1rem">
      <${Collapsible} title="Folded away"><p>Content under a title that opens and closes.</p><//>
    </div>
  <//>`;
}

function Status() {
  return html`<${Section} title="Status">
    <${Stack}>
      <${Cluster}><${Pill}>quiet<//><${Pill} tone="notice">notice<//><${Pill} tone="caution">caution<//><${Pill} tone="bad">bad<//><//>
      <${Cluster} gap="1.25rem"><${Spinner} /><span style="font-size: 1.5rem"><${Spinner} /></span><span class="sb-working" title="sb-working: an agent at work"></span><//>
      <${Callout} title="Something to know">A note in the page, not a toast.<//>
      <${Callout} tone="caution" title="Careful">This one warns.<//>
      <${Callout} tone="bad" title="That failed">The kernel's words for what went wrong go here.<//>
      <${Cluster}><${Mark} lines=${KNOT} /><span class="sb-muted">A page's mark, beside its title: <code>mark</code> on Page. On Empty, the same not finished yet.</span><//>
      <${Empty} drawing title="Nothing here yet" action=${html`<${Button} icon="plus" variant="secondary">Add one<//>`}>An empty list says what would be in it.<//>
    <//>
  <//>`;
}

// Code and Markdown: modules of their own (code.js, markdown.js), loaded only by the pages that import them.
const SAMPLE_CODE = `from kernel import Plugin, capability

class Notes(Plugin):
    """Notes, kept in a file."""
    name = "notes"

    @capability("notes", kind="page")
    def recent(self, sdk, limit: int = 20) -> list:
        return sdk.fs.read("notes.md").splitlines()[-limit:]   # the newest last
`;
const SAMPLE_MARKDOWN = `Markdown is **drawn**, never run: <b>this</b> stays text. A list:

1. a step with \`code\`
2. a [link to Settings](/settings), and a [task list](#):
   - [x] done
   - [ ] to do

> A quote.

| Look | Corners |
|:-----|--------:|
| Blocky | 0 |
| Round | 1 |

\`\`\`js
sb.panel("/viewer/view?path=notes.md");
\`\`\``;

function Writing() {
  const [wrap, setWrap] = useState(false);
  return html`<${Section} title="Code and Markdown" actions=${html`<${Switch} checked=${wrap} onChange=${setWrap} label="Wrap" />`}>
    <${Stack} gap="1rem">
      <${Code} text=${SAMPLE_CODE} lang="python" wrap=${wrap} />
      <${Card}><${Markdown} text=${SAMPLE_MARKDOWN} /><//>
    <//>
  <//>`;
}

// The hooks, on real data: this plugin's own page method all_settings, read again when a setting changes anywhere.
function Live() {
  const plugins = useCall("all_settings");
  return html`<${Section} title="Live data (useCall)" actions=${html`<${IconButton} icon="refresh" label="Read again" onClick=${plugins.reload} />`}>
    ${plugins.error ? html`<${Callout} tone="bad" title="Could not read">${plugins.error.message}<//>`
      : plugins.data === undefined ? html`<${Spinner} />`
      : html`<${List}>${plugins.data.map((p) => html`<${Row} key=${p.plugin} title=${p.plugin}
          detail=${p.settings.map((s) => s.name).join(", ")} meta=${`${p.settings.length} settings`}
          href=${`/settings?key=${p.plugin}.${p.settings[0] ? p.settings[0].name : ""}`} />`)}<//>`}
  <//>`;
}

mount(App);
