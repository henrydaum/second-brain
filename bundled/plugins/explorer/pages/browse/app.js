// The file explorer: one folder, at ?path= (the agent's workspace with none). A folder opens here; a file opens in
// the viewer plugin's page, over the list. It reads the folder again when Second Brain changes something in it (the
// plugin's follow stream) and when the tab comes back into view.
//
// It changes them too: a new folder, rename, move and copy (to a folder the shell's picker gives), delete (asked
// here first), and upload (files or a whole folder, from the Upload menu or dropped on the page), a part at a time
// with its progress shown. A folder keeps its shape: each file says where in it it was (under).

import {
  html, mount, useState, useEffect, useRef, Page, List, Button, IconButton, Select, Switch, Callout, Empty, Spinner,
  Icon, Menu, Cluster, useAddress, useKept, useCrumbs,
} from "/kit/v1/ui.js";

const VIEWER = "/viewer/view?path=";
const SORTS = [{ value: "name", label: "By name" }, { value: "newest", label: "Newest first" }, { value: "largest", label: "Largest first" }];
const PART = 2 * 1024 * 1024;                      // bytes of an upload per call (the plugin's PART)
const viewer = (path) => VIEWER + encodeURIComponent(path);
const cls = (...names) => names.filter(Boolean).join(" ");

function App() {
  const [params, go] = useAddress();
  const path = params.get("path") || "";
  const [got, setGot] = useState(null);             // {path, data} or {path, error}: the last folder read
  const [again, setAgain] = useState(0);            // counts "read it again"
  const read = () => setAgain((n) => n + 1);
  const [places, setPlaces] = useState([]);        // the workspace, the code and the drives: found once, as the page opens
  useEffect(() => { sb.call("drives").then(setPlaces, () => setPlaces([])); }, []);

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
  return html`<${Folder} here=${here} open=${open} read=${read} places=${places} />`;
}

function Folder({ here, open, read, places }) {
  const [filter, setFilter] = useState("");
  const [sort, setSort] = useKept("sort", "name");
  const [hidden, setHidden] = useKept("hidden", false);
  const [found, setFound] = useState(null);          // a search of every folder below: {name, data} or {name, error}
  const [chosen, setChosen] = useState(() => new Set());   // paths ticked, for an act on several
  const [naming, setNaming] = useState(null);        // "new" (a folder), or the path being renamed
  const [doomed, setDoomed] = useState(null);        // paths to delete, once the person says so
  const [status, setStatus] = useState(null);        // what the last act did: {busy} or {tone, title, lines}
  const [uploads, setUploads] = useState([]);        // [{key, file, under, share, error, exists, path}]
  const [dropping, setDropping] = useState(false);
  const picker = useRef(null);
  const folderPicker = useRef(null);
  useEffect(() => { setFilter(""); setFound(null); setChosen(new Set()); setNaming(null); setDoomed(null); setStatus(null); setUploads([]); }, [here.path]);

  const text = filter.trim().toLowerCase();
  const shown = sorted(here.entries.filter((e) => (hidden || !e.name.startsWith("."))
    && (!text || e.name.toLowerCase().includes(text))), sort);
  const folders = here.entries.filter((e) => e.folder).length;
  const files = here.entries.length - folders;

  // --- acts ---------------------------------------------------------------------------------------------------

  // Run one act ("move 3 items"), say how it went, and read the folder again.
  const act = async (busy, failed, work, said) => {
    setStatus({ busy });
    try {
      setStatus(said(await work()));
    } catch (error) {
      setStatus({ tone: "bad", title: `Could not ${failed}`, lines: [error.message] });
    }
    setFound(null);
    read();
  };
  const batch = (verb) => (r) => ({
    tone: r.skipped.length ? "caution" : null,
    title: r.skipped.length ? `${verb} ${r.done.length} of ${r.done.length + r.skipped.length}` : `${verb} ${count(r.done.length, "item")}`,
    lines: r.skipped.map((s) => `${s.name}: ${s.why}`).concat(r.stopped ? ["You said no, so the rest were left alone."] : []),
  });
  const moveTo = async (paths, copy) => {
    const folder = await sb.pick("folder", here.path);
    if (!folder) return;
    setChosen(new Set());
    act(`${copy ? "Copying" : "Moving"} ${count(paths.length, "item")}...`, `${copy ? "copy" : "move"} ${count(paths.length, "item")}`,
      () => sb.call("move", { paths, folder, copy }), batch(copy ? "Copied" : "Moved"));
  };
  const remove = (paths) => {
    setDoomed(null);
    setChosen(new Set());
    act(`Deleting ${count(paths.length, "item")}...`, `delete ${count(paths.length, "item")}`, () => sb.call("delete", { paths }), batch("Deleted"));
  };
  const name = async (value) => {
    const was = naming;
    setNaming(null);
    if (!value.trim() || (was !== "new" && value.trim() === baseName(was))) return;
    if (was === "new") act("Making the folder...", "make the folder", () => sb.call("make_folder", { folder: here.path, name: value }),
      (r) => ({ title: `Made ${baseName(r.path)}`, lines: [] }));
    else act("Renaming...", "rename it", () => sb.call("rename", { path: was, name: value }),
      (r) => ({ title: `Renamed to ${baseName(r.path)}`, lines: [] }));
  };

  // Upload files a part at a time, one after another; one whose name is here already waits for "Replace".
  const send = async (item, replace = false) => {
    const update = (change) => setUploads((all) => all.map((u) => (u.key === item.key ? { ...u, ...change } : u)));
    update({ share: 0, error: null, exists: false });
    let token = "";
    let at = 0;
    try {
      do {
        const part = item.file.slice(at, at + PART);
        const data = await base64(part);
        at += part.size;
        const answer = await sb.call("upload", { folder: here.path, name: item.file.name, under: item.under, data, token,
          last: at >= item.file.size, replace });
        token = answer.token || token;
        update({ share: item.file.size ? at / item.file.size : 1, path: answer.path || null });
      } while (at < item.file.size);
    } catch (error) {
      update(error.code === "exists" ? { exists: true, share: null } : { error: error.message, share: null });
    }
    read();
  };
  // list: Files (from a picker: a folder's carry webkitRelativePath) or [{file, under}] (dropped). A folder plugin's
  // or script's entry (plugin.py, main.py) goes last, so it is loaded once, with its helpers already there.
  const upload = async (list) => {
    const entry = (u) => u.under && (u.file.name === "plugin.py" || u.file.name === "main.py");
    const items = [...list].map((f) => (f instanceof File ? { file: f, under: folderOf(f.webkitRelativePath || "") } : f))
      .sort((a, b) => entry(a) - entry(b))
      .map((u, i) => ({ ...u, key: `${Date.now()}-${i}`, share: null }));
    if (!items.length) return;
    setUploads((all) => all.filter((u) => u.share !== 1).concat(items));
    for (const item of items) await send(item);
  };
  // Files dropped anywhere on the page upload here (and never open in its place, as a browser does by itself).
  const uploadNow = useRef(upload);
  uploadNow.current = upload;
  useEffect(() => {
    const files = (e) => e.dataTransfer && [...e.dataTransfer.types].includes("Files");
    const over = (e) => { if (files(e)) { e.preventDefault(); setDropping(true); } };
    const leave = (e) => { if (!e.relatedTarget) setDropping(false); };
    const drop = (e) => {
      if (!files(e)) return;
      e.preventDefault();
      setDropping(false);
      const entries = [...e.dataTransfer.items].map((i) => i.webkitGetAsEntry && i.webkitGetAsEntry()).filter(Boolean);
      if (!entries.length) { uploadNow.current(e.dataTransfer.files); return; }    // read now: the drop's items go after it
      Promise.all(entries.map((en) => walk(en, ""))).then((all) => uploadNow.current(all.flat()),
        (error) => setStatus({ tone: "bad", title: "Could not read what was dropped", lines: [error.message] }));
    };
    addEventListener("dragover", over);
    addEventListener("dragleave", leave);
    addEventListener("drop", drop);
    return () => { removeEventListener("dragover", over); removeEventListener("dragleave", leave); removeEventListener("drop", drop); };
  }, []);

  // --- the list -----------------------------------------------------------------------------------------------

  const pick = (e) => (e.folder ? open(e.path) : sb.panel(viewer(e.path)));
  const tick = (path) => setChosen((now) => {
    const next = new Set(now);
    if (next.has(path)) next.delete(path); else next.add(path);
    return next;
  });
  const every = shown.length > 0 && shown.every((e) => chosen.has(e.path));
  const menu = (e) => [
    e.folder ? null : { label: "Open as a page", icon: "external", onClick: () => sb.open(viewer(e.path)) },
    { label: "Rename", icon: "pencil", onClick: () => setNaming(e.path) },
    { label: "Move to...", icon: "folder-input", onClick: () => moveTo([e.path], false) },
    { label: "Copy to...", icon: "copy", onClick: () => moveTo([e.path], true) },
    { label: "Delete", icon: "trash", danger: true, onClick: () => setDoomed([e.path]) },
  ].filter(Boolean);
  const rows = { chosen, tick, pick, menu, naming, name };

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

  const actions = html`<${Cluster} gap="0.25rem">
    ${here.parent ? html`<${IconButton} icon="arrow-up" label="Up a folder" onClick=${() => open(here.parent)} />` : null}
    <${IconButton} icon="refresh" label="Read again" onClick=${read} />
    ${places.length ? html`<${Menu} label="Drives" icon="hard-drive" items=${places.map((p, i) => ({
      label: p.name, icon: p.folder ? "folder" : "hard-drive", onClick: () => open(i ? p.path : "") }))} />` : null}
    <${IconButton} icon="folder-plus" label="New folder" onClick=${() => setNaming("new")} />
    <${Menu} label="Upload" icon="upload" items=${[
      { label: "Files", icon: "file", onClick: () => picker.current.click() },
      { label: "A folder", icon: "folder", onClick: () => folderPicker.current.click() }]} />
    <input type="file" multiple hidden ref=${picker} onChange=${(e) => { upload(e.currentTarget.files); e.currentTarget.value = ""; }} />
    <input type="file" webkitdirectory hidden ref=${folderPicker} onChange=${(e) => { upload(e.currentTarget.files); e.currentTarget.value = ""; }} />
  <//>`;

  return html`<${Page} title=${here.name} subtitle=${html`<span class="where">${here.path}</span>`} actions=${actions}>
    ${dropping ? html`<div class="drop-here"><${Icon} name="upload" /> Drop to upload into ${here.name}</div>` : null}
    <div class="tools">
      <input type="search" class="filter" placeholder="Filter by name" value=${filter}
        onInput=${(e) => { setFilter(e.currentTarget.value); setFound(null); }} onKeyDown=${onKey} aria-label="Filter by name" />
      <${Select} options=${SORTS} value=${sort} onChange=${(e) => setSort(e.currentTarget.value)} aria-label="Sort" />
      <${Switch} checked=${hidden} onChange=${setHidden} label="Hidden" />
    </div>
    <${Status} status=${status} close=${() => setStatus(null)} />
    <${Uploads} uploads=${uploads} send=${send} close=${() => setUploads([])} />
    <p class="count sb-muted">
      ${shown.length ? html`<label class="all"><input type="checkbox" checked=${every}
        onChange=${() => setChosen(every ? new Set() : new Set(shown.map((e) => e.path)))} /> All</label>` : null}
      ${count(folders, "folder")}, ${count(files, "file")}${here.more ? `: the first ${here.entries.length} are listed` : ""}${text ? `; ${shown.length} match` : ""}
    </p>
    ${naming === "new" ? html`<${List} class="entries"><li class="sb-row entry naming">
        <span class="pick"></span><${Icon} name="folder" class="kind folder" />
        <${NameField} value="" done=${name} label="The new folder's name" />
      </li><//>` : null}
    ${here.entries.length === 0 && naming !== "new" ? html`<${Empty} title="This folder is empty"
        action=${html`<${Cluster} gap="0.5rem">
          <${Button} variant="secondary" icon="upload" onClick=${() => picker.current.click()}>Upload files<//>
          <${Button} variant="secondary" icon="folder" onClick=${() => folderPicker.current.click()}>Upload a folder<//><//>`}>
        Drop files or a folder here, or upload them.<//>`
      : shown.length === 0 && naming !== "new" ? html`<${Empty} title="Nothing here matches" action=${html`<${Button} variant="secondary" icon="search" onClick=${findBelow}>Look in every folder below<//>`} />`
      : shown.length ? html`<${Entries} entries=${shown} ...${rows} />` : null}
    ${text && shown.length > 0 && !found ? html`<p><${Button} variant="ghost" size="sm" icon="search" onClick=${findBelow}>Look in every folder below for "${filter.trim()}"<//></p>` : null}
    ${found ? html`<${Found} found=${found} rows=${rows} />` : null}
    ${doomed ? html`<div class="bar-below danger" role="alertdialog" aria-label="Delete">
        <span>Delete ${doomed.length === 1 ? baseName(doomed[0]) : count(doomed.length, "item")}${doomed.some(isFolder(here)) ? ", with everything in" : ""}? It can't be brought back.</span>
        <${Cluster} gap="0.5rem"><${Button} variant="danger" icon="trash" onClick=${() => remove(doomed)}>Delete<//>
          <${Button} variant="secondary" onClick=${() => setDoomed(null)}>Keep<//><//>
      </div>`
      : chosen.size ? html`<div class="bar-below">
        <span>${count(chosen.size, "item")} chosen</span>
        <${Cluster} gap="0.5rem">
          <${Button} size="sm" variant="secondary" icon="folder-input" onClick=${() => moveTo([...chosen], false)}>Move to...<//>
          <${Button} size="sm" variant="secondary" icon="copy" onClick=${() => moveTo([...chosen], true)}>Copy to...<//>
          <${Button} size="sm" variant="danger" icon="trash" onClick=${() => setDoomed([...chosen])}>Delete<//>
          <${IconButton} icon="x" label="Choose none" onClick=${() => setChosen(new Set())} />
        <//>
      </div>` : null}
  <//>`;
}

// Is this path one of the folder's folders (for "with everything in")?
const isFolder = (here) => (path) => here.entries.some((e) => e.path === path && e.folder);

function Entries({ entries, chosen, tick, pick, menu, naming, name, below }) {
  return html`<${List} class="entries">
    ${entries.map((e) => html`<li key=${e.path} class=${cls("sb-row entry", chosen.has(e.path) && "sb-selected")}>
      <input type="checkbox" class="pick" checked=${chosen.has(e.path)} onChange=${() => tick(e.path)} aria-label=${`Choose ${e.name}`} />
      ${naming === e.path
        ? html`<${Icon} name=${e.folder ? "folder" : "file"} class=${e.folder ? "kind folder" : "kind"} />
            <${NameField} value=${e.name} done=${name} label=${`A new name for ${e.name}`} />`
        : html`<button type="button" class="sb-row-main" onClick=${() => pick(e)}>
            <span class="sb-row-text">
              <span class="sb-row-title"><${Icon} name=${e.folder ? "folder" : "file"} class=${e.folder ? "kind folder" : "kind"} />${e.name}</span>
              ${below ? html`<span class="sb-row-detail">${e.where || "."}</span>` : null}
            </span>
            <span class="sb-row-meta"><span class="size">${e.folder ? "" : size(e.size)}</span><span class="when">${when(e.modified)}</span></span>
          </button>`}
      <span class="sb-actions"><${Menu} label=${`More for ${e.name}`} items=${menu(e)} /></span>
    </li>`)}
  <//>`;
}

// A name being typed: Enter keeps it, Escape or leaving the field drops it. The name is chosen, not its extension.
function NameField({ value, done, label }) {
  const field = useRef(null);
  useEffect(() => {
    const f = field.current;
    f.focus();
    const dot = value.lastIndexOf(".");
    f.setSelectionRange(0, dot > 0 ? dot : value.length);
  }, []);
  const keys = (e) => {
    if (e.key === "Enter") { e.preventDefault(); done(e.currentTarget.value); }
    else if (e.key === "Escape") { e.preventDefault(); done(""); }
  };
  return html`<input class="name-field" ref=${field} value=${value} aria-label=${label} onKeyDown=${keys} onBlur=${() => done("")} />`;
}

function Status({ status, close }) {
  if (!status) return null;
  if (status.busy) return html`<p class="status sb-muted"><${Spinner} /> ${status.busy}</p>`;
  return html`<div class="status">
    <${Callout} tone=${status.tone} title=${status.title}>${status.lines.map((l) => html`<div>${l}</div>`)}<//>
    <${IconButton} icon="x" label="Dismiss" onClick=${close} />
  </div>`;
}

function Uploads({ uploads, send, close }) {
  if (!uploads.length) return null;
  const busy = uploads.some((u) => u.share !== null && u.share < 1);
  const there = uploads.filter((u) => u.exists);
  const replaceAll = async () => { for (const u of there) await send(u, true); };
  return html`<div class="uploads">
    <div class="uploads-head"><h2 class="sb-eyebrow">Uploads</h2>
      ${busy ? null : html`<${Cluster} gap="0.5rem">
        ${there.length > 1 ? html`<${Button} size="sm" variant="secondary" onClick=${replaceAll}>Replace all ${there.length}<//>` : null}
        <${IconButton} icon="x" label="Dismiss" onClick=${close} /><//>`}</div>
    ${uploads.map((u) => html`<div class="upload" key=${u.key}>
      <span class="upload-name">${u.under ? `${u.under}/` : ""}${u.file.name}</span>
      ${u.exists ? html`<span class="upload-said">is here already
          <${Button} size="sm" variant="secondary" onClick=${() => send(u, true)}>Replace it<//></span>`
        : u.error ? html`<span class="upload-said sb-problem">${u.error}</span>`
        : u.share === 1 ? html`<span class="upload-said">${size(u.file.size)}, done</span>`
        : html`<progress max="1" value=${u.share || 0}></progress>`}
    </div>`)}
  </div>`;
}

function Found({ found, rows }) {
  const title = `Every folder below, for "${found.name}"`;
  if (found.error) return html`<section class="found"><h2 class="sb-eyebrow">${title}</h2><${Callout} tone="bad" title="Could not look">${found.error.message}<//></section>`;
  if (!found.data) return html`<section class="found"><h2 class="sb-eyebrow">${title}</h2><${Spinner} /></section>`;
  const { entries, more } = found.data;
  return html`<section class="found">
    <h2 class="sb-eyebrow">${title}</h2>
    ${entries.length ? html`<${Entries} entries=${entries} ...${rows} below=${true} />` : html`<${Empty} title="Nothing below matches" />`}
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

// A dropped file or folder, as [{file, under}]: every file in a folder, with the folders it is in from the one
// dropped down ("plaid/pages").
async function walk(entry, under) {
  if (entry.isFile) return [{ file: await new Promise((ok, no) => entry.file(ok, no)), under }];
  const inside = under ? `${under}/${entry.name}` : entry.name;
  const reader = entry.createReader();
  const out = [];
  for (;;) {                                       // a folder is read a batch at a time, until a batch is empty
    const batch = await new Promise((ok, no) => reader.readEntries(ok, no));
    if (!batch.length) return out;
    for (const child of batch) out.push(...await walk(child, inside));
  }
}

// The folders in a picked file's path within the folder picked ("plaid/pages/index/app.js" to "plaid/pages/index").
const folderOf = (relative) => relative.split("/").slice(0, -1).join("/");

// A part of a file as base64, for the plugin.
function base64(blob) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result).slice(String(reader.result).indexOf(",") + 1));
    reader.onerror = () => reject(reader.error);
    reader.readAsDataURL(blob);
  });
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
