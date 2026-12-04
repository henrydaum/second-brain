// A file, drawn as what it is: text and code (coloured), Markdown (drawn, or as its source), pictures, sound and
// video, and for anything else its name, type and size. It is the drawing half of a file viewer, shared so that every
// page shows a file the same way: the viewer's own page, and a preview of one in a chat. Imported only by the pages
// that show files.
//
//   import { useFile, FileView } from "/kit/v1/file.js";
//   const { file, error } = useFile(path);
//   html`<${FileView} file=${file} href=${(p) => "?path=" + encodeURIComponent(p)} />`
//
// The reading half is page members (the viewer plugin's): describe(path) says what the file is ({path, name, folder,
// size, modified, kind, type, encoding}; kind is text, markdown, image, audio, video, binary or folder), text(path,
// limit) gives a text file's text ({text, size, cut}), and file(path, offset, length) its bytes, for an address. A page
// reaches them through a source, {call(name, args), url(path)}: by default its own plugin's members of those names; a
// page of another plugin passes one that goes through its own plugin to the viewer's. A folder is not drawn here.

import { html, useState, useEffect, Callout, Empty, Spinner } from "./ui.js";
import { Code, languageOf } from "./code.js";
import { Markdown } from "./markdown.js";

const SHORT_LINES = 12;                  // lines of a text file a short view shows
const SHORT_TEXT = 16 * 1024;            // bytes of it read for that

// The page's own plugin's describe, text and file members.
export const ownSource = { call: (name, args) => sb.call(name, args), url: (path) => sb.url("file", { path }) };

// What the file at 'path' is ({file} or {error}; {} while it is read), read again when 'again' changes.
export function useFile(path, source = ownSource, again = 0) {
  const [got, set] = useState({});
  useEffect(() => {
    if (!path) return set({});
    let live = true;
    source.call("describe", { path }).then((file) => live && set({ file }), (error) => live && set({ error }));
    return () => { live = false; };
  }, [path, again]);
  return got;
}

// An address for the file's bytes, new when the file changes (so the browser doesn't show what it kept); null for a
// folder, and while it is made.
export function useFileUrl(file, source = ownSource) {
  const [url, set] = useState(null);
  useEffect(() => {
    if (!file || file.kind === "folder") return set(null);
    let live = true;
    Promise.resolve(source.url(file.path)).then((u) => live && set(`${u}?v=${file.modified}`), () => live && set(null));
    return () => { live = false; };
  }, [file && file.path, file && file.modified, file && file.size, file && file.kind]);
  return url;
}

// Whether the file is drawn from a source of its own (Markdown, SVG): it has a view and a source.
export const drawable = (file) => file.kind === "markdown" || (file.kind === "image" && /\.svg$/i.test(file.name));

// The file, drawn. view: "drawn" or "source", for a drawable one. wrap: long lines of text wrap. short: a preview's
// size (the start of a text, a picture or a player kept small, one line for the rest), for a page that shows the
// whole file elsewhere. href(path): where a link in a Markdown file to another file goes (as written, by default).
// url: the file's address, when the page made it already (useFileUrl).
export function FileView({ file, source = ownSource, view = "drawn", wrap = false, short = false, href, url, class: c }) {
  const made = useFileUrl(url === undefined ? file : null, source);
  const address = url === undefined ? made : url;
  const asText = file.kind === "text" || (drawable(file) && view === "source");
  let body;
  if (asText) body = html`<${TextFile} file=${file} source=${source} wrap=${wrap} short=${short} />`;
  else if (file.kind === "markdown") body = html`<${MarkdownFile} file=${file} source=${source} href=${href} />`;
  else if (file.kind === "image") body = html`<${Picture} file=${file} url=${address} short=${short} />`;
  else if (file.kind === "audio") body = address && html`<audio controls preload="metadata" src=${address}></audio>`;
  else if (file.kind === "video") body = address && html`<video controls preload="metadata" src=${address}></video>`;
  else if (short) body = html`<p class="sb-file-about">${file.type || "A file"}, ${fileSize(file.size)}</p>`;
  else {
    body = html`<${Empty} title="No view for this kind of file" action=${address ? html`<a class="sb-btn sb-primary" href=${address} download=${file.name}>Download it</a>` : null}>
      ${file.type || "Unknown type"}, ${fileSize(file.size)}.
    <//>`;
  }
  return html`<div class=${`sb-file sb-file-${file.kind}${short ? " sb-short" : ""}${c ? " " + c : ""}`}>${body}</div>`;
}

function TextFile({ file, source, wrap, short }) {
  const got = useText(file, source, short ? SHORT_TEXT : 0);
  if (got.error) return html`<${Callout} tone="bad" title="Could not read it">${got.error.message}<//>`;
  if (!got.data) return html`<${Spinner} />`;
  const { text, size, cut } = got.data;
  if (short) {
    const lines = text.split("\n");
    const more = lines.length > SHORT_LINES || cut;
    return html`<${Code} text=${lines.slice(0, SHORT_LINES).join("\n")} lang=${languageOf(file.name)} wrap=${wrap} />
      ${more ? html`<p class="sb-file-more">${cut ? `... ${fileSize(size)} in all` : `... ${lines.length - SHORT_LINES} more lines`}</p>` : null}`;
  }
  return html`
    ${cut ? html`<${Callout} tone="caution" title="Only the start">The first ${fileSize(text.length)} of ${fileSize(size)} is shown.<//>` : null}
    <${Code} text=${text} lang=${languageOf(file.name)} wrap=${wrap} />`;
}

function MarkdownFile({ file, source, href }) {
  const got = useText(file, source, 0);
  if (got.error) return html`<${Callout} tone="bad" title="Could not read it">${got.error.message}<//>`;
  if (!got.data) return html`<${Spinner} />`;
  return html`<${Markdown} text=${got.data.text} link=${(link) => linkFrom(file.folder, link, href)}
    image=${(src) => imageFrom(file.folder, src, source)} />`;
}

// A picture: fitted, and at its own size when clicked (not in a preview, whose page opens the file instead); a
// checkerboard shows where it is see-through.
function Picture({ file, url, short }) {
  const [natural, setNatural] = useState(null);
  const [whole, setWhole] = useState(false);
  if (!url) return html`<${Spinner} />`;
  return html`<figure class=${`sb-picture${whole ? " sb-whole" : ""}`}>
    <img src=${url} alt=${file.name} onClick=${short ? undefined : () => setWhole(!whole)}
      onLoad=${(e) => setNatural([e.currentTarget.naturalWidth, e.currentTarget.naturalHeight])} />
    ${natural && !short ? html`<figcaption>${natural[0]} x ${natural[1]}${whole ? "" : ", fitted: click for its own size"}</figcaption>` : null}
  </figure>`;
}

// The file's text ({data} or {error}), read again when the file changes; limit: bytes at most (0 for the source's).
function useText(file, source, limit) {
  const [got, set] = useState({});
  useEffect(() => {
    let live = true;
    source.call("text", limit ? { path: file.path, limit } : { path: file.path })
      .then((data) => live && set({ data }), (error) => live && set({ error }));
    return () => { live = false; };
  }, [file.path, file.modified, file.size, limit]);
  return got;
}

// --- a Markdown file's links and pictures ----------------------------------------------------------------------

// A link in a Markdown file: another file goes where href says (as written without it); an address, a #part, or a
// page of Second Brain is kept.
function linkFrom(folder, link, href) {
  if (link.startsWith("#") || (/^[a-z][a-z\d+.-]*:/i.test(link) && !/^[a-z]:[\\/]/i.test(link)) || link.startsWith("//") || !href) return link;
  const [file] = link.split("#");
  return file ? href(joinPath(folder, unescapePath(file))) : link;
}

// A picture in a Markdown file: one beside it, at an address of the source's; one from the internet can't load.
function imageFrom(folder, src, source) {
  if (/^data:image\//i.test(src)) return src;
  if ((/^[a-z][a-z\d+.-]*:/i.test(src) && !/^[a-z]:[\\/]/i.test(src)) || src.startsWith("//")) return null;
  return source.url(joinPath(folder, unescapePath(src)));
}

const unescapePath = (p) => { try { return decodeURI(p); } catch { return p; } };

// 'rel' from the folder 'dir' (which ends in a slash), with . and .. worked out, in dir's own slashes.
export function joinPath(dir, rel) {
  if (/^(?:[a-z]:)?[\\/]/i.test(rel)) return rel;
  const slash = dir.includes("\\") && !dir.includes("/") ? "\\" : "/";
  const out = [];
  (dir + rel).split(/[\\/]/).forEach((part, i) => {
    if (part === "..") { if (out.length > 1) out.pop(); } else if (part !== "." && (part || i === 0)) out.push(part);
  });
  return out.join(slash);
}

// --- words -----------------------------------------------------------------------------------------------------

// 512 bytes, 1.5 KB, 12 MB.
export function fileSize(n) {
  if (n < 1024) return `${n} byte${n === 1 ? "" : "s"}`;
  const units = ["KB", "MB", "GB", "TB"];
  let v = n / 1024, u = 0;
  while (v >= 1024 && u < units.length - 1) { v /= 1024; u++; }
  return `${v < 10 ? v.toFixed(1) : Math.round(v)} ${units[u]}`;
}

// today at 2:05 PM; Dec 3, 2026, 2:05 PM.
export function fileWhen(seconds) {
  const d = new Date(seconds * 1000);
  const today = new Date().toDateString() === d.toDateString();
  return today ? `today at ${d.toLocaleTimeString([], { hour: "numeric", minute: "2-digit" })}`
    : d.toLocaleString([], { year: "numeric", month: "short", day: "numeric", hour: "numeric", minute: "2-digit" });
}
