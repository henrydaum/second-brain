// The file explorer: one folder, at ?path= (the agent's workspace with none). A folder opens here; a file opens in
// the viewer plugin's page, over the list. It reads the folder again when Second Brain changes something in it (the
// plugin's follow stream) and when the tab comes back into view.

import {
  html, mount, useState, useEffect, Page, List, Row, Button, IconButton, Select, Switch, Callout, Empty, Spinner,
  Icon, Cluster, useAddress, useKept, useCrumbs,
} from "/kit/v1/ui.js";

const VIEWER = "/viewer/view?path=";
const SORTS = [{ value: "name", label: "By name" }, { value: "newest", label: "Newest first" }, { value: "largest", label: "Largest first" }];
const viewer = (path) => VIEWER + encodeURIComponent(path);

function App() {
  const [params, go] = useAddress();
  const path = params.get("path") || "";
  const [got, setGot] = useState(null);             // {path, data} or {path, error}: the last folder read
  const [again, setAgain] = useState(0);            // counts "read it again"
  const read = () => setAgain((n) => n + 1);

  useEffect(() => {
    let live = true;
    sb.call("folder", { path }).then((data) => live && setGot({ path, data }), (error) => live && setGot({ path, error }));
    return () => { live = false; };
  }, [path, again]);

  const here = got && got.path === path && got.data;
  useFollow(here && !here.file ? here.path : "", read);
  useCrumbs(here ? levels(here.path).slice(-8).map((l, i, all) => (i === all.length - 1 ? l.label : { label: l.label, search: `?path=${encodeURIComponent(l.path)}` })) : []);
  const open = (to) => go(to ? { path: to } : "");

  if (!got) return html`<${Page} title="File explorer"><${Spinner} /><//>`;
  if (got.error) {
    const gone = got.error.code === "not_found";
    const up = parentOf(path);
    return html`<${Page} title=${baseName(path) || "File explorer"}>
      <${Callout} tone="bad" title=${gone ? "There is no folder here" : "Could not read it"}>${gone ? path : got.error.message}<//>
      <${Cluster} style="margin-top: 1rem">
        ${up ? html`<${Button} variant="secondary" icon="arrow-up" onClick=${() => open(up)}>Up a folder<//>` : null}
        <${Button} variant="secondary" icon="folder" onClick=${() => open("")}>The workspace<//>
      <//>
    <//>`;
  }
  if (!here) return html`<${Page} title=${baseName(path) || "File explorer"}><${Spinner} /><//>`;   // the next folder, on its way
  if (here.file) {
    return html`<${Page} title=${here.name}>
      <${Callout} title="This is a file">It opens in the viewer.<//>
      <${Cluster} style="margin-top: 1rem">
        <${Button} icon="file" onClick=${() => sb.panel(viewer(here.path))}>Open it<//>
        <${Button} variant="secondary" icon="folder" onClick=${() => open(here.parent)}>Its folder<//>
      <//>
    <//>`;
  }
  return html`<${Folder} here=${here} open=${open} read=${read} />`;
}

function Folder({ here, open, read }) {
  const [filter, setFilter] = useState("");
  const [sort, setSort] = useKept("sort", "name");
  const [hidden, setHidden] = useKept("hidden", false);
  const [found, setFound] = useState(null);          // a search of every folder below: {name, data} or {name, error}
  useEffect(() => { setFilter(""); setFound(null); }, [here.path]);

  const text = filter.trim().toLowerCase();
  const shown = sorted(here.entries.filter((e) => (hidden || !e.name.startsWith("."))
    && (!text || e.name.toLowerCase().includes(text))), sort);
  const folders = here.entries.filter((e) => e.folder).length;
  const files = here.entries.length - folders;

  const pick = (e) => (e.folder ? open(e.path) : sb.panel(viewer(e.path)));
  const findBelow = async () => {
    if (!text) return;
    setFound({ name: filter.trim() });
    try {
      setFound({ name: filter.trim(), data: await sb.call("find", { path: here.path, name: filter.trim() }) });
    } catch (error) {
      setFound({ name: filter.trim(), error });
    }
  };
  const onKey = (event) => {
    if (event.key === "Enter") {
      event.preventDefault();
      if (shown.length === 1) pick(shown[0]);
      else findBelow();
    } else if (event.key === "Escape" && filter) {
      event.preventDefault();                        // the first Escape clears the filter, not the popup
      setFilter("");
      setFound(null);
    }
  };
  const goTo = async () => {
    const chosen = await sb.pick("folder", here.path);
    if (chosen) open(chosen);
  };

  const actions = html`<${Cluster} gap="0.25rem">
    ${here.parent ? html`<${IconButton} icon="arrow-up" label="Up a folder" onClick=${() => open(here.parent)} />` : null}
    <${IconButton} icon="refresh" label="Read again" onClick=${read} />
    <${IconButton} icon="search" label="Go to a folder" onClick=${goTo} />
  <//>`;

  return html`<${Page} title=${here.name} subtitle=${html`<span class="where">${here.path}</span>`} actions=${actions}>
    <div class="tools">
      <input type="search" class="filter" placeholder="Filter by name" value=${filter}
        onInput=${(e) => { setFilter(e.currentTarget.value); setFound(null); }} onKeyDown=${onKey} aria-label="Filter by name" />
      <${Select} options=${SORTS} value=${sort} onChange=${(e) => setSort(e.currentTarget.value)} aria-label="Sort" />
      <${Switch} checked=${hidden} onChange=${setHidden} label="Hidden" />
    </div>
    <p class="count sb-muted">${count(folders, "folder")}, ${count(files, "file")}${here.more ? `: the first ${here.entries.length} are listed` : ""}${text ? `; ${shown.length} match` : ""}</p>
    ${here.entries.length === 0 ? html`<${Empty} title="This folder is empty" />`
      : shown.length === 0 ? html`<${Empty} title="Nothing here matches" action=${html`<${Button} variant="secondary" icon="search" onClick=${findBelow}>Look in every folder below<//>`} />`
      : html`<${Entries} entries=${shown} pick=${pick} />`}
    ${text && shown.length > 0 && !found ? html`<p><${Button} variant="ghost" size="sm" icon="search" onClick=${findBelow}>Look in every folder below for "${filter.trim()}"<//></p>` : null}
    ${found ? html`<${Found} found=${found} pick=${pick} />` : null}
  <//>`;
}

function Entries({ entries, pick, below }) {
  return html`<${List} class="entries">
    ${entries.map((e) => html`<${Row} key=${e.path}
      title=${html`<${Icon} name=${e.folder ? "folder" : "file"} class=${e.folder ? "kind folder" : "kind"} />${e.name}`}
      detail=${below ? e.where || "." : null}
      meta=${html`<span class="size">${e.folder ? "" : size(e.size)}</span><span class="when">${when(e.modified)}</span>`}
      onClick=${() => pick(e)}
      actions=${e.folder ? null : html`<${IconButton} icon="external" label="Open as a page" onClick=${() => sb.open(viewer(e.path))} />`} />`)}
  <//>`;
}

function Found({ found, pick }) {
  const title = `Every folder below, for "${found.name}"`;
  if (found.error) return html`<section class="found"><h2 class="sb-eyebrow">${title}</h2><${Callout} tone="bad" title="Could not look">${found.error.message}<//></section>`;
  if (!found.data) return html`<section class="found"><h2 class="sb-eyebrow">${title}</h2><${Spinner} /></section>`;
  const { entries, more } = found.data;
  return html`<section class="found">
    <h2 class="sb-eyebrow">${title}</h2>
    ${entries.length ? html`<${Entries} entries=${entries} pick=${pick} below=${true} />` : html`<${Empty} title="Nothing below matches" />`}
    ${more ? html`<p class="sb-muted">The first ${entries.length} are listed; there may be more.</p>` : null}
  </section>`;
}

// Call changed() when Second Brain changes something in the folder, and when this tab comes back into view.
function useFollow(path, changed) {
  useEffect(() => {
    if (!path) return undefined;
    const items = sb.stream("follow", { path });
    (async () => {
      try { for await (const _ of items) changed(); } catch { /* the page reads again on its own */ }
    })();
    const seen = () => { if (document.visibilityState === "visible") changed(); };
    document.addEventListener("visibilitychange", seen);
    return () => { items.return(); document.removeEventListener("visibilitychange", seen); };
  }, [path]);
}

// --- paths and words -----------------------------------------------------------------------------------------

// Each folder from the top of the drive down to this one: [{label, path}].
function levels(path) {
  const slash = path.includes("\\") ? "\\" : "/";
  const out = [];
  let at = "";
  path.split(/[\\/]/).forEach((part, i) => {
    if (i === 0) {
      at = part + slash;
      out.push({ label: part || "/", path: at });
    } else if (part) {
      at = at.endsWith(slash) ? at + part : at + slash + part;
      out.push({ label: part, path: at });
    }
  });
  return out;
}

function parentOf(path) {
  const all = levels(path);
  return all.length > 1 ? all[all.length - 2].path : "";
}

const baseName = (p) => p.split(/[\\/]/).filter(Boolean).pop() || p;
const count = (n, what) => `${n.toLocaleString()} ${what}${n === 1 ? "" : "s"}`;

function sorted(entries, how) {
  const byName = (a, b) => a.name.localeCompare(b.name, undefined, { numeric: true, sensitivity: "base" });
  const by = how === "newest" ? (a, b) => (b.modified || 0) - (a.modified || 0)
    : how === "largest" ? (a, b) => (b.size || 0) - (a.size || 0) || byName(a, b)
    : byName;
  return [...entries].sort((a, b) => (a.folder === b.folder ? by(a, b) : a.folder ? -1 : 1));
}

function size(n) {
  if (n == null) return "";
  if (n < 1024) return `${n} B`;
  const units = ["KB", "MB", "GB", "TB"];
  let v = n / 1024, u = 0;
  while (v >= 1024 && u < units.length - 1) { v /= 1024; u++; }
  return `${v < 10 ? v.toFixed(1) : Math.round(v)} ${units[u]}`;
}

function when(seconds) {
  if (!seconds) return "";
  const d = new Date(seconds * 1000);
  const now = new Date();
  if (now.toDateString() === d.toDateString()) return d.toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
  return d.toLocaleDateString([], { year: d.getFullYear() === now.getFullYear() ? undefined : "numeric", month: "short", day: "numeric" });
}

mount(App);
