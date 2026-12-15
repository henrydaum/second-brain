// Markdown, drawn: the Markdown component turns text into elements, never into HTML, so text a model or a file wrote
// can't run or restyle anything. Imported only by the pages that show Markdown (a file viewer, a chat).
//
//   import { html } from "/kit/v1/ui.js";
//   import { Markdown } from "/kit/v1/markdown.js";
//   html`<${Markdown} text=${readme} />`
//
// What it draws: headings (with ids, for #links), paragraphs, emphasis, strong, ~~strike~~, `code`, fenced and
// indented code (coloured by code.js), quotes, lists (nested, numbered, and [ ] tasks), tables, rules, links
// (inline, <autolinks>, bare addresses, [text][ref]) and images. HTML in the text is shown as text, except <br>;
// comments are dropped. Footnotes and other extensions are left as they are written.
//
// Links and images go through the page:
//   link(href)  -> the address to use, or null to show the text alone. By default, as written.
//   image(src)  -> an address, a promise of one, or null to show a link instead. By default only data: addresses,
//                  since a page loads nothing from outside Second Brain (a file viewer passes sb.url for files).

import { html, useMemo, useState, useEffect } from "./preact.js";
import { Code, languageNamed } from "./code.js";

const FENCE = /^( {0,3})(`{3,}|~{3,})[ \t]*([^`\s]*)[^`]*$/;
const ATX = /^ {0,3}(#{1,6})(?:[ \t]+(.*?))?(?:[ \t]+#+)?[ \t]*$/;
const RULE = /^ {0,3}([-*_])(?:[ \t]*\1){2,}[ \t]*$/;
const QUOTE = /^ {0,3}>/;
const ITEM = /^( {0,3})([-*+]|\d{1,9}[.)])([ \t]+|$)(.*)$/;
const DELIMITER = /^ {0,3}\|?[ \t]*:?-+:?[ \t]*(?:\|[ \t]*:?-+:?[ \t]*)*\|?[ \t]*$/;
const DEFINITION = /^ {0,3}\[([^\]]+)\]:[ \t]*<?([^\s>]+)>?(?:[ \t]+["'(](.*)["')])?[ \t]*$/;
const SETEXT = /^ {0,3}(=+|-+)[ \t]*$/;

const indentOf = (line) => line.search(/\S|$/);
const dedent = (line, n) => line.slice(Math.min(n, indentOf(line)));

// Does this line start a block that ends a paragraph?
function interrupts(line) {
  return FENCE.test(line) || ATX.test(line) || RULE.test(line) || QUOTE.test(line)
    || /^ {0,3}(?:[-*+]|1[.)])[ \t]+\S/.test(line);
}

// The text as blocks: [{t: "h" | "p" | "code" | "rule" | "quote" | "list" | "table", ...}], and its [ref]: definitions.
export function parse(text) {
  const refs = {};
  const lines = String(text).replace(/\r\n?/g, "\n").split("\n").map((l) => l.replace(/^\t+/, (t) => "    ".repeat(t.length)));
  return { blocks: blocks(lines, refs), refs };
}

function blocks(lines, refs) {
  const out = [];
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    let m;
    if (!line.trim()) { i++; continue; }
    if ((m = line.match(FENCE))) {
      const [, indent, fence, info] = m;
      const close = new RegExp(`^ {0,3}${fence[0] === "`" ? "`" : "~"}{${fence.length},}[ \\t]*$`);
      const body = [];
      for (i++; i < lines.length && !close.test(lines[i]); i++) body.push(dedent(lines[i], indent.length));
      i++;
      out.push({ t: "code", lang: info, text: body.join("\n") });
      continue;
    }
    if ((m = line.match(ATX))) { out.push({ t: "h", level: m[1].length, text: m[2] || "" }); i++; continue; }
    if (RULE.test(line)) { out.push({ t: "rule" }); i++; continue; }
    if (QUOTE.test(line)) {
      const inner = [];
      for (; i < lines.length && lines[i].trim() && (QUOTE.test(lines[i]) || !interrupts(lines[i])); i++) {
        inner.push(lines[i].replace(/^ {0,3}> ?/, ""));
      }
      out.push({ t: "quote", children: blocks(inner, refs) });
      continue;
    }
    if ((m = line.match(ITEM))) { i = list(lines, i, out, refs); continue; }
    if (indentOf(line) >= 4) {
      const body = [];
      for (; i < lines.length && (!lines[i].trim() || indentOf(lines[i]) >= 4); i++) body.push(lines[i].slice(4));
      while (body.length && !body[body.length - 1].trim()) body.pop();
      out.push({ t: "code", lang: "", text: body.join("\n") });
      continue;
    }
    if (line.includes("|") && i + 1 < lines.length && DELIMITER.test(lines[i + 1]) && lines[i + 1].includes("-")) {
      const head = cells(line);
      const align = cells(lines[i + 1]).map((c) => (c.endsWith(":") ? (c.startsWith(":") ? "center" : "right") : c.startsWith(":") ? "left" : null));
      const rows = [];
      for (i += 2; i < lines.length && lines[i].trim() && lines[i].includes("|") && !interrupts(lines[i]); i++) rows.push(cells(lines[i]));
      out.push({ t: "table", head, align, rows });
      continue;
    }
    if ((m = line.match(DEFINITION))) {
      const key = m[1].trim().toLowerCase();
      if (!(key in refs)) refs[key] = { href: m[2], title: m[3] || "" };
      i++;
      continue;
    }
    const para = [line.replace(/^ +/, "")];
    let heading = 0;
    for (i++; i < lines.length && lines[i].trim(); i++) {
      if ((m = lines[i].match(SETEXT))) { heading = m[1][0] === "=" ? 1 : 2; i++; break; }
      if (interrupts(lines[i])) break;
      para.push(lines[i].replace(/^ +/, ""));
    }
    const body = para.join("\n").replace(/[ \t]+$/, "");
    out.push(heading ? { t: "h", level: heading, text: body } : { t: "p", text: body });
  }
  return out;
}

// One list, from lines[i]: its items, each parsed as blocks of its own. Returns where the list ends.
function list(lines, i, out, refs) {
  const first = lines[i].match(ITEM);
  const ordered = /\d/.test(first[2]);
  const mark = first[2].slice(-1);
  const items = [];
  let loose = false;
  let gap = false;                                  // a blank line before the item now being read
  while (i < lines.length) {
    const m = lines[i].match(ITEM);
    if (!m || RULE.test(lines[i]) || /\d/.test(m[2]) !== ordered || m[2].slice(-1) !== mark) break;
    if (gap) loose = true;
    const wide = m[3].length > 4 || !m[4];
    const width = m[1].length + m[2].length + (wide ? 1 : m[3].length);
    const body = [wide && m[4] ? " ".repeat(m[3].length - 1) + m[4] : m[4]];
    let blank = false;
    for (i++; i < lines.length; i++) {
      const l = lines[i];
      if (!l.trim()) { body.push(""); blank = true; continue; }
      if (indentOf(l) >= width) {
        if (blank) loose = true;                   // two blocks of one item, a blank line apart
        body.push(dedent(l, width));
        blank = false;
        continue;
      }
      if (blank || ITEM.test(l) || interrupts(l)) break;
      body.push(l.trim());                         // a lazy line: more of the paragraph above
    }
    gap = false;
    while (body.length && !body[body.length - 1].trim()) { body.pop(); gap = true; }
    let task = null;
    const t = body[0] && body[0].match(/^\[([ xX])\][ \t]+/);
    if (t) { task = t[1] !== " "; body[0] = body[0].slice(t[0].length); }
    items.push({ task, children: blocks(body, refs) });
  }
  out.push({ t: "list", ordered, start: ordered ? parseInt(first[2], 10) : 1, loose, items });
  return i;
}

function cells(line) {
  let s = line.trim();
  if (s.startsWith("|")) s = s.slice(1);
  if (s.endsWith("|") && !s.endsWith("\\|")) s = s.slice(0, -1);
  return s.split(/(?<!\\)\|/).map((c) => c.trim().replace(/\\\|/g, "|"));
}

// --- inline -----------------------------------------------------------------------------------------------

const LINK_TAIL = String.raw`\(\s*<?([^)\s>]*)>?(?:\s+["'(]([^"')]*)["')])?\s*\)`;
const INLINE = [
  ["escape", /\\([!-/:-@[-`{-~])/g],
  ["code", /(`+)([\s\S]*?[^`])\1(?!`)/g],
  ["comment", /<!--[\s\S]*?-->/g],
  ["break", /<br\s*\/?>|(?: {2,}|\\)\n/gi],
  ["image", new RegExp(String.raw`!\[([^\]]*)\]` + LINK_TAIL, "g")],
  ["link", new RegExp(String.raw`\[((?:\[[^\]]*\]|[^\]])*)\]` + LINK_TAIL, "g")],
  ["refimage", /!\[([^\]]*)\]\[([^\]]*)\]/g],
  ["reflink", /\[((?:\[[^\]]*\]|[^\]])*)\]\[([^\]]*)\]/g],
  ["autolink", /<((?:https?|mailto):[^>\s]+)>/g],
  ["url", /(?<![\w/@])(?:https?:\/\/|www\.)[^\s<]*[^\s<.,:;!?'")\]*_~]/g],
  ["strong", /\*\*(?=\S)([\s\S]*?\S)\*\*|(?<!\w)__(?=\S)([\s\S]*?\S)__(?!\w)/g],
  ["em", /\*(?=[^\s*])([\s\S]*?[^\s*])\*(?!\*)|(?<!\w)_(?=[^\s_])([\s\S]*?[^\s_])_(?!\w)/g],
  ["strike", /~~(?=\S)([\s\S]*?\S)~~/g],
];

// Text with inline marks, as children: strings and elements.
function inline(text, ctx, inLink = false) {
  const out = [];
  let at = 0;
  while (at < text.length) {
    let best = null;
    for (const [type, re] of INLINE) {
      if (inLink && (type === "link" || type === "reflink" || type === "autolink" || type === "url")) continue;
      re.lastIndex = at;
      const m = re.exec(text);
      if (m && (!best || m.index < best.m.index)) best = { type, m };
    }
    if (!best) break;
    const { type, m } = best;
    if (m.index > at) out.push(text.slice(at, m.index));
    out.push(mark(type, m, ctx, inLink));
    at = m.index + m[0].length;
  }
  if (at < text.length) out.push(text.slice(at));
  return out;
}

function mark(type, m, ctx, inLink) {
  switch (type) {
    case "escape": return m[1];
    case "code": return html`<code>${m[2].replace(/\n/g, " ").replace(/^ (.+) $/, "$1")}</code>`;
    case "comment": return null;
    case "break": return html`<br />`;
    case "image": return html`<${Image} alt=${m[1]} src=${m[2]} title=${m[3]} ctx=${ctx} />`;
    case "link": return anchor(m[2], m[3], inline(m[1], ctx, true), ctx);
    case "refimage": {
      const ref = ctx.refs[(m[2] || m[1]).trim().toLowerCase()];
      return ref ? html`<${Image} alt=${m[1]} src=${ref.href} title=${ref.title} ctx=${ctx} />` : m[0];
    }
    case "reflink": {
      const ref = ctx.refs[(m[2] || m[1]).trim().toLowerCase()];
      return ref ? anchor(ref.href, ref.title, inline(m[1], ctx, true), ctx) : m[0];
    }
    case "autolink": return anchor(m[1], "", m[1].replace(/^mailto:/, ""), ctx);
    case "url": return anchor(m[0].startsWith("www.") ? `https://${m[0]}` : m[0], "", m[0], ctx);
    case "strong": return html`<strong>${inline(m[1] ?? m[2], ctx, inLink)}</strong>`;
    case "em": return html`<em>${inline(m[1] ?? m[2], ctx, inLink)}</em>`;
    case "strike": return html`<del>${inline(m[1], ctx, inLink)}</del>`;
    default: return m[0];
  }
}

// A link goes only to a web address, an email, or a place in Second Brain: a javascript: (or data:, vbscript:) link in
// a model's answer or a cloned README would run in the page when clicked, so it is shown as plain text.
const SCHEME = /^([a-z][a-z\d+.-]+):/i;
const SAFE_SCHEMES = ["http", "https", "mailto"];

function anchor(href, title, children, ctx) {
  const to = ctx.link(href);
  const scheme = typeof to === "string" && SCHEME.exec(to.trim());
  if (!to || (scheme && !SAFE_SCHEMES.includes(scheme[1].toLowerCase()))) return html`<span>${children}</span>`;
  return html`<a href=${to} title=${title || undefined}>${children}</a>`;
}

// An image the page resolves (maybe later): an address, a promise of one, or null for a link to it instead.
function Image({ alt, src, title, ctx }) {
  const [url, setUrl] = useState(undefined);
  useEffect(() => {
    let live = true;
    Promise.resolve(ctx.image(src)).then((u) => live && setUrl(u || null), () => live && setUrl(null));
    return () => { live = false; };
  }, [src]);
  if (url === undefined) return html`<span class="sb-md-image-wait">${alt}</span>`;
  if (url === null) return anchor(src, title, `[${alt || "image"}]`, ctx);
  return html`<img src=${url} alt=${alt} title=${title || undefined} loading="lazy" />`;
}

// --- blocks -----------------------------------------------------------------------------------------------

function slug(text, ctx) {
  const base = text.toLowerCase().replace(/<[^>]*>|[`*_~[\]()]/g, "").replace(/[^\p{L}\p{N}\s-]/gu, "").trim().replace(/\s+/g, "-") || "part";
  const n = ctx.slugs.get(base) || 0;
  ctx.slugs.set(base, n + 1);
  return n ? `${base}-${n}` : base;
}

function block(b, ctx, tight = false) {
  switch (b.t) {
    case "h": {
      const Tag = `h${b.level}`;
      return html`<${Tag} id=${slug(b.text, ctx)}>${inline(b.text, ctx)}<//>`;
    }
    case "p": {
      const children = inline(b.text, ctx);
      if (children.every((c) => c === null)) return null;
      return tight ? children : html`<p>${children}</p>`;
    }
    case "code": return html`<${Code} text=${b.text} lang=${languageNamed(b.lang)} numbers=${false} />`;
    case "rule": return html`<hr />`;
    case "quote": return html`<blockquote>${b.children.map((c) => block(c, ctx))}</blockquote>`;
    case "list": {
      const items = b.items.map((item) => html`<li class=${item.task === null ? undefined : "sb-task"}>
        ${item.task === null ? null : html`<input type="checkbox" checked=${item.task} disabled />`}
        ${item.children.map((c) => block(c, ctx, !b.loose))}</li>`);
      return b.ordered ? html`<ol start=${b.start === 1 ? undefined : b.start}>${items}</ol>` : html`<ul>${items}</ul>`;
    }
    case "table": {
      const width = b.head.length;
      const align = (j) => (b.align[j] ? { textAlign: b.align[j] } : undefined);
      return html`<div class="sb-md-table"><table>
        <thead><tr>${b.head.map((c, j) => html`<th style=${align(j)}>${inline(c, ctx)}</th>`)}</tr></thead>
        <tbody>${b.rows.map((r) => html`<tr>${Array.from({ length: width }, (_, j) => html`<td style=${align(j)}>${inline(r[j] || "", ctx)}</td>`)}</tr>`)}</tbody>
      </table></div>`;
    }
    default: return null;
  }
}

const keep = (href) => href;
const onlyData = (src) => (/^data:image\//i.test(src) ? src : null);

export function Markdown({ text = "", link = keep, image = onlyData, class: c, ...rest }) {
  const doc = useMemo(() => parse(text), [text]);
  const ctx = { link, image, refs: doc.refs, slugs: new Map() };
  return html`<div class=${["sb-markdown", c].filter(Boolean).join(" ")} ...${rest}>${doc.blocks.map((b) => block(b, ctx))}</div>`;
}
