// The Backups page, at /backups: the workspace's backups by day, newest first, and Back up now (the only way to take
// one when the plugin's setting "automatic" is off). One opens at ?b=<id>:
// the files it changed, each with Restore (a deleted one is brought back from the backup before), and Restore
// everything. A restore backs the workspace up first, so the newest backup ("Before a restore") undoes it.

import { html, mount, useState, Page, Section, List, Row, Button, Cluster, Callout, Empty, Spinner, Pill,
  useCall, useAction, useAddress, useCrumbs } from "/kit/v1/ui.js";
import { mark, unfinished } from "./mark.js";

const when = (at) => new Date(at * 1000).toLocaleString(undefined, { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" });
const time = (at) => new Date(at * 1000).toLocaleTimeString(undefined, { hour: "numeric", minute: "2-digit" });

function day(at) {
  const d = new Date(at * 1000), today = new Date();
  const yesterday = new Date(today.getFullYear(), today.getMonth(), today.getDate() - 1);
  if (d.toDateString() === today.toDateString()) return "Today";
  if (d.toDateString() === yesterday.toDateString()) return "Yesterday";
  return d.toLocaleDateString(undefined, { weekday: "long", month: "long", day: "numeric", year: d.getFullYear() === today.getFullYear() ? undefined : "numeric" });
}

function summary(b) {
  if (b.first) return `${b.files} ${b.files === 1 ? "file" : "files"}`;
  const parts = [b.changed && `${b.changed} changed`, b.added && `${b.added} new`, b.removed && `${b.removed} deleted`];
  return parts.filter(Boolean).join(", ") || "nothing changed";
}

function App() {
  const [params, go] = useAddress();
  const chosen = params.get("b") || "";
  const list = useCall("backups");
  const backup = chosen && list.data ? list.data.backups.find((b) => b.id === chosen) : null;
  useCrumbs(backup ? [when(backup.at)] : []);
  if (backup) return html`<${Backup} backup=${backup} back=${() => go("")} reload=${list.reload} />`;
  const title = "Backups";
  if (list.error) return html`<${Page} title=${title}><${Callout} tone="bad">${list.error.message}<//><//>`;
  if (!list.data) return html`<${Page} title=${title}><${Spinner} /><//>`;
  const days = [];
  for (const b of list.data.backups) {
    const d = day(b.at);
    if (!days.length || days[days.length - 1].day !== d) days.push({ day: d, backups: [] });
    days[days.length - 1].backups.push(b);
  }
  const auto = list.data.automatic;
  const subtitle = `Copies of the files in ${list.data.folder}, ${auto ? "taken after every turn that changed them"
    : "taken when you press Back up now (automatic backups are off in Settings)"}. Open one to put files back.`;
  return html`<${Page} title=${title} subtitle=${subtitle} mark=${days.length ? mark : null}>
    <${Now} reload=${list.reload} />
    ${chosen ? html`<${Callout} tone="caution">That backup is gone: only a week of them is kept whole, then one a day.<//>` : null}
    ${!days.length ? html`<${Empty} mark=${unfinished} title="No backups yet">${auto ? "One is taken after the next turn that changes a file." : "Back up now takes the first."}<//>` : null}
    ${days.map((d) => html`<${Section} key=${d.day} title=${d.day}>
      <${List}>${d.backups.map((b) => html`<${Row} key=${b.id} title=${b.name || b.label}
        detail=${`${b.name ? `${b.label} - ` : ""}${summary(b)}`} meta=${time(b.at)}
        onClick=${() => go(`?b=${b.id}`)} />`)}<//>
    <//>`)}
  <//>`;
}

function Now({ reload }) {
  const [name, setName] = useState("");
  const [take, taking] = useAction("back_up");
  const [said, setSaid] = useState("");
  const run = () => take({ name }).then((b) => {
    setSaid(b ? "Backed up." : "Nothing changed since the last backup.");
    setName("");
    reload();
  }, (e) => setSaid(e.message));
  return html`<${Section} title="Back up now">
    <${Cluster}>
      <input value=${name} placeholder="A name, to keep it for good (optional)" aria-label="Name" maxlength="120"
        onInput=${(e) => setName(e.currentTarget.value)} onKeyDown=${(e) => e.key === "Enter" && run()} />
      <${Button} busy=${taking.busy} onClick=${run}>Back up now<//>
      ${said ? html`<span class="sb-muted">${said}</span>` : null}
    <//>
  <//>`;
}

function Backup({ backup, back, reload }) {
  const changes = useCall("changes", { backup: backup.id });
  const [restore, restoring] = useAction("restore");
  const [sure, setSure] = useState(false);
  const [said, setSaid] = useState("");
  const put = (args) => restore(args).then((out) => {
    setSaid(out.restored.length || out.removed.length ? "Done. The backup at the top of the list, \"Before a restore\", undoes it." : "The files were like that already.");
    setSure(false);
    reload();
  }, (e) => setSaid(e.message));
  const all = html`<${Button} variant="secondary" size="sm" onClick=${back}>All backups<//>`;
  const c = changes.data;
  const file = (path, status, from) => html`<${Row} key=${status + path} title=${path.split("/").pop()}
    detail=${path.includes("/") ? path.slice(0, path.lastIndexOf("/")) : null}
    meta=${html`<${Pill} tone=${status === "deleted" ? "caution" : null}>${status}<//>`}
    actions=${html`<${Button} variant="secondary" size="sm" disabled=${restoring.busy}
      onClick=${() => put({ backup: from, path })}>${status === "deleted" ? "Bring back" : "Restore"}<//>`} />`;
  return html`<${Page} title=${backup.name || backup.label} subtitle=${`${when(backup.at)} - ${backup.files} ${backup.files === 1 ? "file" : "files"}`} actions=${all}>
    ${said ? html`<${Callout}>${said}<//>` : null}
    ${backup.partial ? html`<${Callout} tone="caution">The workspace had more files than one backup looks at; some may not be in it.<//>` : null}
    <${Section} title=${backup.first ? "Its files" : "What changed since the backup before"}>
      ${changes.error ? html`<${Callout} tone="bad">${changes.error.message}<//>`
        : !c ? html`<${Spinner} />`
        : !(c.changed.length + c.added.length + c.removed.length) ? html`<p class="sb-muted">Nothing: it was taken by hand, or before a restore.</p>`
        : html`<${List}>
            ${c.changed.map((p) => file(p, "changed", backup.id))}
            ${c.added.map((p) => file(p, "new", backup.id))}
            ${c.removed.map((p) => file(p, "deleted", c.previous))}
          <//>`}
    <//>
    <${Section} title="Restore everything">
      <p>Puts every file back as this backup has it, and deletes files it does not have. The workspace is backed up
        first, so this can be undone; the agent's main chat is told.</p>
      ${sure ? html`<${Cluster}>
          <${Button} variant="danger" busy=${restoring.busy} onClick=${() => put({ backup: backup.id })}>Yes, restore everything<//>
          <${Button} variant="secondary" disabled=${restoring.busy} onClick=${() => setSure(false)}>Cancel<//>
        <//>`
        : html`<${Button} variant="danger" onClick=${() => setSure(true)}>Restore everything<//>`}
    <//>
  <//>`;
}

mount(App);
