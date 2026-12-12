// The permissions page: every standing answer the person gave (an "Always allow" or "Always deny" in a question), by
// what it is about, each taken back with a button (take_back; the kernel asks first). Taken back, it is asked again.
// Above them, what to allow ahead of time: what plugins and scripts declare in pre_approve and is not allowed yet, and
// an entry typed in by hand (pre_approve; the kernel asks first, and only the person may answer).
import { html, mount, useState, Page, Section, List, Row, Button, Field, Select, Callout, Empty, Spinner, useCall, useAction } from "/kit/v1/ui.js";

const capital = (text) => text.charAt(0).toUpperCase() + text.slice(1);

function Asked({ asked, allow, busy }) {
  if (!asked.length) return null;
  return html`<${Section} title="Asked for ahead of time">
    <${List}>${asked.map((a) => html`<${Row} key=${a.what + " " + a.who} title=${a.who}
      detail=${a.lines.map((l) => `${capital(l.label)}: ${l.entries.join(", ")}`).join(". ")}
      meta=${a.what}
      actions=${html`<${Button} variant="secondary" size="sm" disabled=${busy}
        onClick=${() => allow(a.calls, `the ${a.what} ${a.who}`)}>Allow<//>`} />`)}<//>
  <//>`;
}

function Add({ addable, allow, busy }) {
  const [key, setKey] = useState("");
  const [entry, setEntry] = useState("");
  if (!addable.length) return null;
  const chosen = addable.find((a) => a.key === key) || addable[0];
  const add = () => allow({ [chosen.key]: [entry.trim()] }, "").then((done) => done && setEntry(""));
  return html`<${Section} title="Add">
    <div class="add">
      <${Field} label="What"><${Select} value=${chosen.key} onChange=${(e) => setKey(e.currentTarget.value)}
        options=${addable.map((a) => ({ value: a.key, label: capital(a.label) }))} /><//>
      <${Field} label="Which" hint=${chosen.hint}>
        <input value=${entry} onInput=${(e) => setEntry(e.currentTarget.value)}
          onKeyDown=${(e) => e.key === "Enter" && entry.trim() && add()} /><//>
      <${Button} variant="secondary" disabled=${busy || !entry.trim()} onClick=${add}>Add<//>
    </div>
  <//>`;
}

function App() {
  const held = useCall("permissions");
  const ahead = useCall("pre_approvals");
  const [takeBack, taking] = useAction("take_back");
  const [preApprove, approving] = useAction("pre_approve");
  const reload = () => { held.reload(); ahead.reload(); };
  const back = (p) => takeBack({ key: p.key, entry: p.entry }).catch(() => {}).then(reload);
  const allow = (calls, asked_for) => preApprove({ calls, asked_for }).then(() => true, () => false)
    .then((done) => { reload(); return done; });
  const busy = taking.busy || approving.busy;
  const title = "Permissions";
  const subtitle = "What you answered “Always” to. Take one back and it is asked again.";
  const error = held.error || ahead.error;
  if (error) return html`<${Page} title=${title}><${Callout} tone="bad">${error.message}<//><//>`;
  if (!held.data || !ahead.data) return html`<${Page} title=${title}><${Spinner} /><//>`;
  const part = (allowed) => held.data.filter((p) => p.allow === allowed);
  const rows = (list) => html`<${List}>${list.map((p) => html`<${Row} key=${p.key + " " + p.entry}
      title=${p.entry === "*" ? capital(p.label) : p.entry} detail=${p.entry === "*" ? "Anything" : capital(p.label)}
      actions=${html`<${Button} variant="secondary" size="sm" disabled=${busy} onClick=${() => back(p)}>Take back<//>`} />`)}<//>`;
  return html`<${Page} title=${title} subtitle=${subtitle}>
    <${Asked} asked=${ahead.data.asked} allow=${allow} busy=${busy} />
    <${Add} addable=${ahead.data.addable} allow=${allow} busy=${busy} />
    ${part(true).length ? html`<${Section} title="Always allowed">${rows(part(true))}<//>` : null}
    ${part(false).length ? html`<${Section} title="Always denied">${rows(part(false))}<//>` : null}
    ${held.data.length ? null : html`<${Empty} title="Nothing is always allowed or denied">When a question offers “Always”, your answer shows here.<//>`}
  <//>`;
}

mount(App);
