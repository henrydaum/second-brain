// A file, drawn as what it is: text and code (coloured), Markdown (drawn, or as its source), CSV and TSV (a table, or
// as their source), PDFs (their pages, by pdf.js: ./pdf/, loaded only for one), pictures, sound and video, and for
// anything else its name, type and size. It is the drawing half of a file viewer, shared so that every
// page shows a file the same way: the viewer's own page, and a preview of one in a chat. Imported only by the pages
// that show files.
//
//   import { useFile, FileView } from "/kit/v1/file.js";
//   const { file, error } = useFile(path);
//   html`<${FileView} file=${file} href=${(p) => "?path=" + encodeURIComponent(p)} />`
//
// The reading half is page members (the viewer plugin's): describe(path) says what the file is ({path, name, folder,
// size, modified, kind, type, encoding}, and a table's delimiter; kind is text, markdown, table, pdf, image, audio,
// video, binary or folder), text(path, limit) gives a text file's text ({text, size, cut}), file(path, offset, length)
// its bytes, for an address, and chunk(path, offset, length) its bytes in base64, for a PDF (a page has no network). A page
// reaches them through a source, {call(name, args), url(path)}: by default its own plugin's members of those names; a
// page of another plugin passes one that goes through its own plugin to the viewer's. A folder is not drawn here.

import { html, useState, useEffect, useRef, Callout, Empty, Spinner } from "./ui.js";
import { Code, languageOf } from "./code.js";
import { Markdown } from "./markdown.js";

const SHORT_LINES = 12;                  // lines of a text file a short view shows
const SHORT_TEXT = 16 * 1024;            // bytes of it read for that
const TABLE_ROWS = 1000;                 // rows of a table drawn at most (its source shows the rest)
const SHORT_ROWS = 8;                    // rows a short view of one draws
const PDF_MOST = 64 * 1024 * 1024;       // bytes of a PDF read to draw it; a bigger one is offered as a download
const PIECE = 4 * 1024 * 1024;           // bytes of it asked for at once (the most chunk() hands out)
const PDF_PAGES = 300;                   // pages of a PDF drawn at most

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
export const drawable = (file) => file.kind === "markdown" || file.kind === "table" || (file.kind === "image" && /\.svg$/i.test(file.name));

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
  else if (file.kind === "table") body = html`<${TableFile} file=${file} source=${source} short=${short} />`;
  else if (file.kind === "pdf") body = html`<${PdfFile} file=${file} source=${source} short=${short} url=${address} />`;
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

// A CSV or TSV file as a table: its first row the heads, a column of numbers set to the right. A big one shows its
// first TABLE_ROWS rows (its source, the rest).
function TableFile({ file, source, short }) {
  const got = useText(file, source, short ? SHORT_TEXT : 0);
  if (got.error) return html`<${Callout} tone="bad" title="Could not read it">${got.error.message}<//>`;
  if (!got.data) return html`<${Spinner} />`;
  const { text, size, cut } = got.data;
  const most = short ? SHORT_ROWS : TABLE_ROWS;
  const { rows, more } = parseTable(text, file.delimiter || ",", most + 1);
  if (!rows.length) return html`<p class="sb-file-about">An empty table.</p>`;
  const [head, ...body] = rows;
  const width = Math.max(...rows.map((r) => r.length));
  const cells = (r) => Array.from({ length: width }, (_, i) => r[i] ?? "");
  const numbers = cells(head).map((_, i) => body.some((r) => (r[i] ?? "") !== "")
    && body.every((r) => (r[i] ?? "") === "" || NUMBER.test(r[i].trim())));
  const said = more || cut ? `The first ${body.length} rows${cut ? ` of a ${fileSize(size)} file` : ""}.`
    : `${body.length} row${body.length === 1 ? "" : "s"}, ${width} column${width === 1 ? "" : "s"}.`;
  return html`<div class="sb-table-scroll"><table class="sb-table-file">
      <thead><tr>${cells(head).map((c, i) => html`<th class=${numbers[i] ? "sb-num" : ""} title=${c}>${c}</th>`)}</tr></thead>
      <tbody>${body.map((r) => html`<tr>${cells(r).map((c, i) => html`<td class=${numbers[i] ? "sb-num" : ""} title=${c.length > 40 ? c : null}>${c}</td>`)}</tr>`)}</tbody>
    </table></div>
    <p class="sb-file-more">${said}</p>`;
}

const NUMBER = /^[-+]?(\d{1,3}(,\d{3})+|\d*)(\.\d+)?([eE][-+]?\d+)?%?$/;

// A CSV or TSV text as rows of cells, 'most' rows at most ({rows, more}): a quoted cell may hold the delimiter, a line
// break, and "" for a quote.
export function parseTable(text, delimiter = ",", most = Infinity) {
  const rows = [];
  let row = [], cell = "", quoted = false;
  for (let i = text.charCodeAt(0) === 0xfeff ? 1 : 0; i < text.length; i++) {
    const ch = text[i];
    if (quoted) {
      if (ch !== '"') cell += ch;
      else if (text[i + 1] === '"') { cell += '"'; i++; }
      else quoted = false;
    } else if (ch === '"' && cell === "") quoted = true;
    else if (ch === delimiter) { row.push(cell); cell = ""; }
    else if (ch === "\n" || ch === "\r") {
      if (ch === "\r" && text[i + 1] === "\n") i++;
      row.push(cell); rows.push(row); row = []; cell = "";
      if (rows.length >= most) return { rows, more: i + 1 < text.length };
    } else cell += ch;
  }
  if (cell !== "" || row.length) { row.push(cell); rows.push(row); }
  return { rows, more: false };
}

// A PDF: its pages, each drawn to the width there is when it first comes near the screen (a short view, the first
// page). pdf.js reads and draws it on this page's own thread, since a page's frame can start no worker of its own; it
// is handed the bytes, since a page has no network. A PDF that is too big, locked or broken offers a download.
function PdfFile({ file, source, short, url }) {
  const [got, set] = useState({});
  useEffect(() => {
    if (file.size > PDF_MOST) return set({ big: true });
    let live = true, doc = null;
    set({});
    Promise.all([pdfEngine(), pdfBytes(file, source)])
      .then(([pdf, data]) => pdf.getDocument({ data, useWasm: false, disableWorkerRendering: true, useSystemFonts: true }).promise)
      .then((d) => { doc = d; if (live) set({ doc: d }); else d.destroy(); }, (error) => live && set({ error }));
    return () => { live = false; if (doc) doc.destroy(); };
  }, [file.path, file.modified, file.size]);
  const download = url ? html`<a class="sb-btn sb-primary" href=${url} download=${file.name}>Download it</a>` : null;
  if (got.big) return short ? html`<p class="sb-file-about">A PDF, ${fileSize(file.size)}</p>`
    : html`<${Empty} title="Too big to draw here" action=${download}>A PDF of ${fileSize(file.size)}: open it on its own.<//>`;
  if (got.error) {
    const locked = got.error.name === "PasswordException";
    return short ? html`<p class="sb-file-about">A PDF${locked ? ", locked" : ""}, ${fileSize(file.size)}</p>`
      : html`<${Callout} tone=${locked ? "caution" : "bad"} title=${locked ? "It is locked with a password" : "Could not draw it"}>
          ${locked ? "Open it on its own to type the password." : got.error.message} ${download}<//>`;
  }
  if (!got.doc) return html`<${Spinner} />`;
  const pages = short ? 1 : Math.min(got.doc.numPages, PDF_PAGES);
  return html`<div class="sb-pdf">
    ${Array.from({ length: pages }, (_, i) => html`<${PdfPage} key=${i} doc=${got.doc} n=${i + 1} />`)}
    ${got.doc.numPages > pages ? html`<p class="sb-file-more">${short ? `${got.doc.numPages} pages`
      : `The first ${pages} of ${got.doc.numPages} pages.`}</p>` : null}
  </div>`;
}

// One page of a PDF: its shape at once, drawn when it comes near the screen, sharp on the screen it is on.
function PdfPage({ doc, n }) {
  const box = useRef(null);
  const [shape, setShape] = useState(null);
  useEffect(() => {
    let live = true, task = null;
    const page = doc.getPage(n);
    page.then((p) => { if (live) { const v = p.getViewport({ scale: 1 }); setShape(`${v.width} / ${v.height}`); } }, () => {});
    const near = new IntersectionObserver(async (seen) => {
      if (!seen.some((e) => e.isIntersecting)) return;
      near.disconnect();
      try {
        const p = await page;
        const base = p.getViewport({ scale: 1 });
        const scale = ((box.current && box.current.clientWidth) || base.width) / base.width * (window.devicePixelRatio || 1);
        const viewport = p.getViewport({ scale: Math.min(scale, 4) });
        const canvas = document.createElement("canvas");
        canvas.width = Math.floor(viewport.width);
        canvas.height = Math.floor(viewport.height);
        task = p.render({ canvasContext: canvas.getContext("2d"), viewport });
        await task.promise;
        if (live && box.current) box.current.replaceChildren(canvas);
      } catch (error) {
        if (live && box.current && error.name !== "RenderingCancelledException") box.current.textContent = `Page ${n} could not be drawn.`;
      }
    }, { rootMargin: "600px" });
    near.observe(box.current);
    return () => { live = false; near.disconnect(); if (task) task.cancel(); };
  }, [doc, n]);
  return html`<div class="sb-pdf-page" ref=${box} style=${shape ? `aspect-ratio: ${shape}` : ""} aria-label=${`Page ${n}`}></div>`;
}

// pdf.js, loaded once, the first time a PDF is drawn: its worker's half first, on this thread (pdf.js uses the one
// it finds on globalThis.pdfjsWorker rather than starting a worker).
let engine = null;
function pdfEngine() {
  engine = engine || (async () => {
    globalThis.pdfjsWorker = await import("./pdf/pdf.worker.min.js");
    return import("./pdf/pdf.min.js");
  })();
  engine.catch(() => { engine = null; });
  return engine;
}

// The whole of a file's bytes, read a piece at a time through the source's chunk().
async function pdfBytes(file, source) {
  const out = new Uint8Array(file.size);
  let at = 0;
  while (at < file.size) {
    const { data } = await source.call("chunk", { path: file.path, offset: at, length: PIECE });
    if (!data) break;
    const bytes = Uint8Array.fromBase64 ? Uint8Array.fromBase64(data) : Uint8Array.from(atob(data), (c) => c.charCodeAt(0));
    out.set(bytes.subarray(0, file.size - at), at);
    at += bytes.length;
  }
  return at < file.size ? out.slice(0, at) : out;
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
