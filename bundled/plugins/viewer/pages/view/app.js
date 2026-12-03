// The file viewer: one file, at ?path=, shown as what it is. It reads the file again when Second Brain changes it
// (the plugin's follow stream) and when the tab comes back into view (an editor outside Second Brain).

import {
  html, mount, useState, useEffect, Page, Cluster, Button, IconButton, Tabs, Callout, Empty, Spinner, Icon,
  useAddress, useKept, useCrumbs,
} from "/kit/v1/ui.js";
import { Code, languageOf } from "/kit/v1/code.js";
import { Markdown } from "/kit/v1/markdown.js";

function App() {
  const [params, go] = useAddress();
  const path = params.get("path") || "";
  const [info, setInfo] = useState(null);           // {data} or {error}, for this path
  const [again, setAgain] = useState(0);            // counts "read it again"
  const [popup, setPopup] = useState(false);        // over another page (the explorer's list): no picker of its own
  useEffect(() => { sb.ready().then((context) => setPopup(context.displayMode === "popup")); }, []);
  const read = () => setAgain((n) => n + 1);

  useEffect(() => {
    if (!path) return setInfo(null);
    let live = true;
    sb.call("describe", { path }).then((data) => live && setInfo({ data }), (error) => live && setInfo({ error }));
    return () => { live = false; };
  }, [path, again]);

  const file = info && info.data;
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
  if (!info) return html`<${Page} title=${baseName(path)}><${Spinner} /><//>`;
  if (info.error) {
    const gone = info.error.code === "not_found";
    return html`<${Page} title=${baseName(path)} actions=${html`<${IconButton} icon="refresh" label="Read again" onClick=${read} />`}>
      <${Callout} tone="bad" title=${gone ? "There is no file here" : "Could not read it"}>${gone ? path : info.error.message}<//>
    <//>`;
  }
  return html`<${Viewer} file=${file} pick=${pick} read=${read} popup=${popup} />`;
}

// One file, by kind. Text is read here; everything else the browser reads, at an sb.url address.
function Viewer({ file, pick, read, popup }) {
  const [view, setView] = useKept("view", "drawn");         // drawn or source, for Markdown and SVG
  const [wrap, setWrap] = useKept("wrap", false);
  const url = useUrl(file);
  const svg = file.kind === "image" && /\.svg$/i.test(file.name);
  const drawable = file.kind === "markdown" || svg;
  const asText = file.kind === "text" || (drawable && view === "source");
  const wide = file.kind !== "markdown" || view === "source";

  const actions = html`
    ${drawable ? html`<${Tabs} tabs=${[{ id: "drawn", label: "View" }, { id: "source", label: "Source" }]} value=${view} onChange=${setView} />` : null}
    ${asText ? html`<${IconButton} icon="wrap" label=${wrap ? "Don't wrap lines" : "Wrap lines"} aria-pressed=${wrap} onClick=${() => setWrap(!wrap)} />` : null}
    <${IconButton} icon="refresh" label="Read again" onClick=${read} />
    ${url ? html`<a class="sb-btn sb-ghost sb-icon-btn" href=${url} download=${file.name} title="Download" aria-label="Download"><${Icon} name="download" /></a>` : null}
    ${popup
      ? html`<${IconButton} icon="external" label="Show in viewer" onClick=${() => sb.open(`/viewer/view?path=${encodeURIComponent(file.path)}`)} />`
      : html`<${IconButton} icon="folder" label="Open another file" onClick=${pick} />`}`;

  let body;
  if (asText) body = html`<${TextFile} file=${file} wrap=${wrap} />`;
  else if (file.kind === "markdown") body = html`<${MarkdownFile} file=${file} />`;
  else if (file.kind === "image") body = html`<${ImageFile} file=${file} url=${url} />`;
  else if (file.kind === "audio") body = url && html`<audio controls preload="metadata" src=${url}></audio>`;
  else if (file.kind === "video") body = url && html`<video controls preload="metadata" src=${url}></video>`;
  else if (file.kind === "folder") body = html`<${Callout} title="This is a folder">The viewer shows one file at a time;
      <a href=${explorer(file.path)}>open the folder in the explorer</a>.<//>`;
  else body = html`<${Empty} title="No view for this kind of file" action=${url ? html`<a class="sb-btn sb-primary" href=${url} download=${file.name}><${Icon} name="download" />Download it</a>` : null}>
      ${file.type || "Unknown type"}, ${size(file.size)}.
    <//>`;

  return html`<${Page} title=${file.name} subtitle=${html`<a class="where" href=${explorer(file.folder)} title="Open the folder in the explorer">${file.folder}</a> ${size(file.size)}, ${when(file.modified)}`}
      wide=${wide} actions=${html`<${Cluster} gap="0.25rem">${actions}<//>`}>
    ${body}
  <//>`;
}

function TextFile({ file, wrap }) {
  const got = useText(file);
  if (got.error) return html`<${Callout} tone="bad" title="Could not read it">${got.error.message}<//>`;
  if (!got.data) return html`<${Spinner} />`;
  return html`
    ${got.data.cut ? html`<${Callout} tone="caution" title="Only the start">The first ${size(got.data.text.length)} of ${size(got.data.size)} is shown.<//>` : null}
    <${Code} text=${got.data.text} lang=${languageOf(file.name)} wrap=${wrap} class="file-text" />`;
}

function MarkdownFile({ file }) {
  const got = useText(file);
  if (got.error) return html`<${Callout} tone="bad" title="Could not read it">${got.error.message}<//>`;
  if (!got.data) return html`<${Spinner} />`;
  return html`<${Markdown} text=${got.data.text} link=${(href) => linkFrom(file.folder, href)}
    image=${(src) => imageFrom(file.folder, src)} />`;
}

function ImageFile({ file, url }) {
  const [natural, setNatural] = useState(null);
  const [whole, setWhole] = useState(false);             // shown at its own size, rather than fitted
  if (!url) return html`<${Spinner} />`;
  return html`<figure class=${whole ? "picture whole" : "picture"}>
    <img src=${url} alt=${file.name} onClick=${() => setWhole(!whole)}
      onLoad=${(e) => setNatural([e.currentTarget.naturalWidth, e.currentTarget.naturalHeight])} />
    ${natural ? html`<figcaption>${natural[0]} x ${natural[1]}${whole ? "" : ", fitted: click for its own size"}</figcaption>` : null}
  </figure>`;
}

// --- reading -----------------------------------------------------------------------------------------------

// The file's text, read again when the file changes.
function useText(file) {
  const [got, set] = useState({});
  useEffect(() => {
    let live = true;
    sb.call("text", { path: file.path }).then((data) => live && set({ data }), (error) => live && set({ error }));
    return () => { live = false; };
  }, [file.path, file.modified, file.size]);
  return got;
}

// An address for the file's bytes, new when it changes (so the browser doesn't show what it kept).
function useUrl(file) {
  const [url, set] = useState(null);
  useEffect(() => {
    if (file.kind === "folder") return set(null);
    let live = true;
    sb.url("file", { path: file.path }).then((u) => live && set(`${u}?v=${file.modified}`), () => live && set(null));
    return () => { live = false; };
  }, [file.path, file.modified, file.size, file.kind]);
  return url;
}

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

// --- Markdown's links and pictures ---------------------------------------------------------------------------

// A link in a Markdown file: another file opens here; an address, a #part, or a page of Second Brain is kept.
function linkFrom(folder, href) {
  if (href.startsWith("#") || (/^[a-z][a-z\d+.-]*:/i.test(href) && !/^[a-z]:[\\/]/i.test(href)) || href.startsWith("//")) return href;
  const [file] = href.split("#");
  return file ? `?path=${encodeURIComponent(joinPath(folder, unescapePath(file)))}` : href;
}

// A picture in a Markdown file: one beside it, by an sb.url address; one from the internet can't load in a page.
function imageFrom(folder, src) {
  if (/^data:image\//i.test(src)) return src;
  if (/^[a-z][a-z\d+.-]*:/i.test(src) && !/^[a-z]:[\\/]/i.test(src) || src.startsWith("//")) return null;
  return sb.url("file", { path: joinPath(folder, unescapePath(src)) });
}

const unescapePath = (p) => { try { return decodeURI(p); } catch { return p; } };

// 'rel' from the folder 'dir' (which ends in a slash), with . and .. worked out, in dir's own slashes.
function joinPath(dir, rel) {
  if (/^(?:[a-z]:)?[\\/]/i.test(rel)) return rel;
  const slash = dir.includes("\\") && !dir.includes("/") ? "\\" : "/";
  const out = [];
  (dir + rel).split(/[\\/]/).forEach((part, i) => {
    if (part === "..") { if (out.length > 1) out.pop(); } else if (part !== "." && (part || i === 0)) out.push(part);
  });
  return out.join(slash);
}

// --- words ---------------------------------------------------------------------------------------------------

// The explorer plugin's page for a folder, by its address (docs/AGENT_GUIDE.md).
const explorer = (folder) => `/explorer/browse?path=${encodeURIComponent(folder)}`;

const baseName = (p) => p.split(/[\\/]/).filter(Boolean).pop() || p;

function size(n) {
  if (n < 1024) return `${n} byte${n === 1 ? "" : "s"}`;
  const units = ["KB", "MB", "GB", "TB"];
  let v = n / 1024, u = 0;
  while (v >= 1024 && u < units.length - 1) { v /= 1024; u++; }
  return `${v < 10 ? v.toFixed(1) : Math.round(v)} ${units[u]}`;
}

function when(seconds) {
  const d = new Date(seconds * 1000);
  const today = new Date().toDateString() === d.toDateString();
  return today ? `today at ${d.toLocaleTimeString([], { hour: "numeric", minute: "2-digit" })}`
    : d.toLocaleString([], { year: "numeric", month: "short", day: "numeric", hour: "numeric", minute: "2-digit" });
}

mount(App);
