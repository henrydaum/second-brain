// The file viewer: one file, at ?path=, shown as what it is. The kit draws it (/kit/v1/file.js, with this plugin's
// describe, text, file and chunk members); this page adds its name and folder, View or Source, wrapping and reading again.
// It reads the file again when Second Brain changes it (the plugin's follow stream) and when the tab comes back into
// view (an editor outside Second Brain).

import {
  html, mount, useState, useEffect, Page, Cluster, Button, IconButton, Tabs, Callout, Empty, Spinner, Icon,
  useAddress, useKept, useCrumbs,
} from "/kit/v1/ui.js";
import { FileView, useFile, useFileUrl, ownSource, drawable, fileSize, fileWhen } from "/kit/v1/file.js";

function App() {
  const [params, go] = useAddress();
  const path = params.get("path") || "";
  const [again, setAgain] = useState(0);            // counts "read it again"
  const [popup, setPopup] = useState(false);        // over another page (the explorer's list): no picker of its own
  useEffect(() => { sb.ready().then((context) => setPopup(context.displayMode === "popup")); }, []);
  const read = () => setAgain((n) => n + 1);

  const { file, error } = useFile(path, ownSource, again);
  useFollow(file && file.kind !== "folder" ? file.path : "", read);
  useCrumbs(file ? [file.name] : []);

  const pick = async () => {
    const chosen = await sb.pick("file", file ? file.folder : undefined);
    if (chosen) go({ path: chosen });
  };

  if (!path) {
    return html`<${Page} title="File viewer">
      <${Empty} title="No file chosen" action=${html`<${Cluster}><${Button} icon="file" onClick=${pick}>Choose a file<//>
          <a class="sb-btn sb-secondary" href="/explorer/browse"><${Icon} name="folder" />Browse the workspace</a><//>`}>
        A page opens a file here at /viewer/view?path=...
      <//>
    <//>`;
  }
  if (error) {
    const gone = error.code === "not_found";
    return html`<${Page} title=${baseName(path)} actions=${html`<${IconButton} icon="refresh" label="Read again" onClick=${read} />`}>
      <${Callout} tone="bad" title=${gone ? "There is no file here" : "Could not read it"}>${gone ? path : error.message}<//>
    <//>`;
  }
  if (!file) return html`<${Page} title=${baseName(path)}><${Spinner} /><//>`;
  return html`<${Viewer} file=${file} pick=${pick} read=${read} popup=${popup} />`;
}

// One file, by kind, drawn by the kit (file.js); this page adds its name, folder and controls.
function Viewer({ file, pick, read, popup }) {
  const [view, setView] = useKept("view", "drawn");         // drawn or source, for Markdown and SVG
  const [wrap, setWrap] = useKept("wrap", false);
  const url = useFileUrl(file);
  const canDraw = drawable(file);
  const asText = file.kind === "text" || (canDraw && view === "source");
  const wide = file.kind !== "markdown" || view === "source";

  const actions = html`
    ${canDraw ? html`<${Tabs} tabs=${[{ id: "drawn", label: "View" }, { id: "source", label: "Source" }]} value=${view} onChange=${setView} />` : null}
    ${asText ? html`<${IconButton} icon="wrap" label=${wrap ? "Don't wrap lines" : "Wrap lines"} aria-pressed=${wrap} onClick=${() => setWrap(!wrap)} />` : null}
    <${IconButton} icon="refresh" label="Read again" onClick=${read} />
    ${url ? html`<a class="sb-btn sb-ghost sb-icon-btn" href=${url} download=${file.name} title="Download" aria-label="Download"><${Icon} name="download" /></a>` : null}
    ${popup
      ? html`<${IconButton} icon="external" label="Show in viewer" onClick=${() => sb.open(`/viewer/view?path=${encodeURIComponent(file.path)}`)} />`
      : html`<${IconButton} icon="folder" label="Open another file" onClick=${pick} />`}`;

  const body = file.kind === "folder"
    ? html`<${Callout} title="This is a folder">The viewer shows one file at a time;
        <a href=${explorer(file.path)}>open the folder in the explorer</a>.<//>`
    : html`<${FileView} file=${file} url=${url} view=${view} wrap=${wrap} href=${(p) => `?path=${encodeURIComponent(p)}`} />`;

  return html`<${Page} title=${file.name} subtitle=${html`<a class="where" href=${explorer(file.folder)} title="Open the folder in the explorer">${file.folder}</a> ${fileSize(file.size)}, ${fileWhen(file.modified)}`}
      wide=${wide} actions=${html`<${Cluster} gap="0.25rem">${actions}<//>`}>
    ${body}
  <//>`;
}

// --- reading -----------------------------------------------------------------------------------------------

// Call changed() when Second Brain changes the file, and when this tab comes back into view.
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

// --- words ---------------------------------------------------------------------------------------------------

// The explorer plugin's page for a folder, by its address (docs/AGENT_GUIDE.md).
const explorer = (folder) => `/explorer/browse?path=${encodeURIComponent(folder)}`;

const baseName = (p) => p.split(/[\\/]/).filter(Boolean).pop() || p;

mount(App);
