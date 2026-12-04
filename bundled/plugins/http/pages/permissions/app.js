// The permissions page: every standing answer the person gave (an "Always allow" or "Always deny" in a question), by
// what it is about, each taken back with a button (take_back; the kernel asks first). Taken back, it is asked again.
import { html, mount, Page, Section, List, Row, Button, Callout, Empty, Spinner, useCall, useAction } from "/kit/v1/ui.js";

const capital = (text) => text.charAt(0).toUpperCase() + text.slice(1);

function App() {
  const held = useCall("permissions");
  const [takeBack, taking] = useAction("take_back");
  const back = (p) => takeBack({ key: p.key, entry: p.entry }).catch(() => {}).then(held.reload);
  const title = "Permissions";
  const subtitle = "What you answered \u201cAlways\u201d to. Take one back and it is asked again.";
  if (held.error) return html`<${Page} title=${title}><${Callout} tone="bad">${held.error.message}<//><//>`;
  if (!held.data) return html`<${Page} title=${title}><${Spinner} /><//>`;
  if (!held.data.length) {
    return html`<${Page} title=${title} subtitle=${subtitle}>
      <${Empty} title="Nothing is always allowed or denied">When a question offers \u201cAlways\u201d, your answer shows here.<//><//>`;
  }
  const part = (allow) => held.data.filter((p) => p.allow === allow);
  const rows = (list) => html`<${List}>${list.map((p) => html`<${Row} key=${p.key + " " + p.entry}
      title=${p.entry === "*" ? capital(p.label) : p.entry} detail=${p.entry === "*" ? "Anything" : capital(p.label)}
      actions=${html`<${Button} variant="secondary" size="sm" disabled=${taking.busy} onClick=${() => back(p)}>Take back<//>`} />`)}<//>`;
  return html`<${Page} title=${title} subtitle=${subtitle}>
    ${part(true).length ? html`<${Section} title="Always allowed">${rows(part(true))}<//>` : null}
    ${part(false).length ? html`<${Section} title="Always denied">${rows(part(false))}<//>` : null}
  <//>`;
}

mount(App);
