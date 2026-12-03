// Code, coloured: a small highlighter for the languages people keep in a folder, and the Code component that draws
// it with line numbers. Imported only by the pages that show code (a file viewer, a chat), so other pages never load it.
//
//   import { html, mount } from "/kit/v1/ui.js";
//   import { Code, languageOf } from "/kit/v1/code.js";
//   html`<${Code} text=${source} lang=${languageOf("main.py")} />`
//
// It colours by pattern, not by parsing: comments, strings, numbers, keywords, names that are called, types (a capital
// first letter) and a few marks of each language. That is wrong now and then (a regular expression in JavaScript, a
// string inside a string) and fast enough for a few hundred kilobytes. Past LIMIT characters it draws plain text.
// The colours are tokens (--sb-code-*, tokens.css), so a page can change them.

import { html } from "./preact.js";

export const LIMIT = 400_000;            // characters coloured at most; past it, plain text
const PLAIN_LINES = 20_000;              // lines numbered at most; past it, one block of text

// The parts of a language, in the order they are tried at each place in the text: [class, pattern]. The class is
// drawn as sb-tok-<class>. A pattern has no capturing groups of its own.
const QUOTED = (q) => `${q}(?:\\\\.|[^${q}\\\\\\n])*${q}`;
const words = (list) => `\\b(?:${list.split(" ").join("|")})\\b`;
const anyCase = (list) => words(`${list} ${list.toUpperCase()} ${list.split(" ").map((w) => w[0].toUpperCase() + w.slice(1)).join(" ")}`);
const C_COMMENTS = [["comment", "//.*"], ["comment", "/\\*[\\s\\S]*?\\*/"]];
const NUMBER = ["number", "\\b(?:0[xX][\\da-fA-F_]+|0[bB][01_]+|\\d[\\d_]*(?:\\.\\d[\\d_]*)?(?:[eE][+-]?\\d+)?)[a-zA-Z]*\\b"];
const CALLED = ["function", "[A-Za-z_$][\\w$]*(?=\\s*\\()"];
const TYPE = ["type", "\\b[A-Z][A-Za-z0-9_]*\\b"];

const JS_WORDS = "as async await break case catch class const continue debugger default delete do else export extends "
  + "finally for from function get if import in instanceof let new of return set static super switch this throw try "
  + "typeof var void while with yield type interface enum implements private protected public readonly declare "
  + "namespace abstract keyof";
const C_WORDS = "auto break case char const continue default do double else enum extern float for goto if inline int "
  + "long register return short signed sizeof static struct switch typedef union unsigned void volatile while class "
  + "public private protected virtual override new delete this try catch throw finally namespace using template "
  + "typename operator friend import package interface extends implements abstract final super synchronized throws "
  + "boolean byte instanceof var val fun fn let mut impl trait pub use mod match where loop move ref self crate dyn "
  + "func go defer chan select range map type struct internal sealed object companion when is in out async await "
  + "yield lazy readonly static_cast const_cast reinterpret_cast dynamic_cast nullptr constexpr noexcept unsafe "
  + "extension protocol guard where defer";
const SHELL_WORDS = "if then else elif fi for do done while until case esac function in return local export readonly "
  + "declare set unset shift exit source alias echo cd test";
const PS_WORDS = "begin break catch class continue data define do dynamicparam else elseif end exit filter finally for "
  + "foreach from function if in param process return switch throw trap try until using var while";
const SQL_WORDS = "select from where and or not insert into values update set delete create table index view drop "
  + "alter add column primary key foreign references join left right inner outer full cross on as group by order "
  + "having limit offset distinct union all exists in is null like between case when then else end begin commit "
  + "rollback transaction default unique check constraint if returning with recursive integer text real blob "
  + "varchar int boolean asc desc pragma trigger replace";

const LANGUAGES = {
  python: [
    ["comment", "#.*"],
    ["string", "[rRbBuUfF]{0,2}(?:\"\"\"[\\s\\S]*?\"\"\"|'''[\\s\\S]*?''')"],
    ["string", `[rRbBuUfF]{0,2}(?:${QUOTED('"')}|${QUOTED("'")})`],
    ["meta", "@[\\w.]+"],
    ["keyword", words("and as assert async await break class continue def del elif else except finally for from global "
      + "if import in is lambda nonlocal not or pass raise return try while with yield match case")],
    ["literal", words("True False None self cls")],
    NUMBER, CALLED, TYPE,
  ],
  javascript: [
    ...C_COMMENTS,
    ["string", "`(?:\\\\[\\s\\S]|[^\\\\`])*`"],
    ["string", `${QUOTED('"')}|${QUOTED("'")}`],
    ["keyword", words(JS_WORDS)],
    ["literal", words("true false null undefined NaN Infinity")],
    NUMBER, CALLED, TYPE,
  ],
  c: [
    ...C_COMMENTS,
    ["meta", "^[ \\t]*#[ \\t]*\\w+"],
    ["meta", "@\\w+"],
    ["string", `${QUOTED('"')}|${QUOTED("'")}`],
    ["keyword", words(C_WORDS)],
    ["literal", words("true false null NULL nil None TRUE FALSE")],
    NUMBER, CALLED, TYPE,
  ],
  shell: [
    ["comment", "(?:^|(?<=\\s))#.*"],
    ["string", `${QUOTED('"')}|'[^']*'`],
    ["meta", "\\$\\{[^}\\n]*\\}|\\$[\\w@#?$!*-]"],
    ["keyword", words(SHELL_WORDS)],
    NUMBER, CALLED,
  ],
  powershell: [
    ["comment", "<#[\\s\\S]*?#>"],
    ["comment", "#.*"],
    ["string", `${QUOTED('"')}|'[^']*'`],
    ["meta", "\\$[\\w:]+|\\$\\{[^}\\n]*\\}"],
    ["keyword", anyCase(PS_WORDS)],
    ["literal", "-(?:eq|ne|gt|ge|lt|le|like|notlike|match|notmatch|and|or|not|contains|in|is)\\b"],
    ["function", "\\b[A-Za-z]+-[A-Za-z]+\\b"],
    NUMBER,
  ],
  css: [
    ["comment", "/\\*[\\s\\S]*?\\*/"],
    ["string", `${QUOTED('"')}|${QUOTED("'")}`],
    ["meta", "@[\\w-]+"],
    ["number", "#[\\da-fA-F]{3,8}\\b"],
    ["keyword", "!important\\b"],
    ["property", "--?[A-Za-z][\\w-]*(?=\\s*:(?!:))"],
    ["number", "-?\\b\\d*\\.?\\d+(?:%|[a-zA-Z]+)?"],
    ["function", "[\\w-]+(?=\\()"],
  ],
  html: [
    ["comment", "<!--[\\s\\S]*?-->"],
    ["meta", "<![A-Za-z][^>]*>"],
    ["keyword", "</?[A-Za-z][\\w:.-]*|/?>"],
    ["property", "\\b[A-Za-z_:][\\w:.-]*(?==)"],
    ["string", `${QUOTED('"')}|${QUOTED("'")}`],
    ["literal", "&#?\\w+;"],
  ],
  json: [
    ["property", `${QUOTED('"')}(?=\\s*:)`],
    ["string", QUOTED('"')],
    ["literal", words("true false null")],
    ["number", "-?\\b\\d+(?:\\.\\d+)?(?:[eE][+-]?\\d+)?\\b"],
    ["comment", "//.*"],
  ],
  yaml: [
    ["comment", "(?:^|(?<=\\s))#.*"],
    ["meta", "^(?:---|\\.\\.\\.)\\s*$|[&*][\\w-]+|![\\w!/-]*"],
    ["property", "[\\w.\"' -]+(?=:(?:\\s|$))"],
    ["string", `${QUOTED('"')}|'[^'\\n]*'`],
    ["literal", words("true false null yes no on off True False Null")],
    ["number", "-?\\b\\d+(?:\\.\\d+)?\\b"],
  ],
  ini: [
    ["comment", "^[ \\t]*[#;].*"],
    ["keyword", "^[ \\t]*\\[[^\\]\\n]*\\]"],
    ["property", "^[ \\t]*[\\w.\"-]+(?=[ \\t]*[=:])"],
    ["string", `${QUOTED('"')}|${QUOTED("'")}`],
    ["literal", words("true false")],
    ["number", "-?\\b\\d[\\d_]*(?:\\.\\d+)?\\b"],
    ["comment", "(?<=\\s)#.*"],
  ],
  sql: [
    ["comment", "--.*"],
    ["comment", "/\\*[\\s\\S]*?\\*/"],
    ["string", "'(?:''|[^'])*'"],
    ["property", "\"(?:\"\"|[^\"])*\""],
    ["keyword", anyCase(SQL_WORDS)],
    NUMBER, CALLED,
  ],
  markdown: [
    ["meta", "^ {0,3}(?:```|~~~).*"],
    ["keyword", "^ {0,3}#{1,6}(?:[ \\t].*|$)"],
    ["string", "`[^`\\n]+`"],
    ["property", "!?\\[[^\\]\\n]*\\]\\([^)\\n]*\\)"],
    ["literal", "^[ \\t]*(?:[-*+]|\\d+[.)])(?=[ \\t])"],
    ["comment", "^ {0,3}>.*"],
  ],
  diff: [
    ["meta", "^(?:diff|index|\\+\\+\\+|---) .*|^@@.*"],
    ["added", "^\\+.*"],
    ["removed", "^-.*"],
  ],
  text: [],
};

// The language of a file, by its name: "python", "javascript"... or "text". The names a page passes to Code.
const BY_EXTENSION = {
  python: "py pyw pyi",
  javascript: "js mjs cjs jsx ts tsx mts cts",
  c: "c h cc cpp cxx hpp hh hxx cs java kt kts scala go rs swift dart m mm php groovy gradle zig v",
  shell: "sh bash zsh fish ksh command bat cmd",
  powershell: "ps1 psm1 psd1",
  css: "css scss sass less",
  html: "html htm xhtml xml svg vue svelte xsl xslt plist csproj props targets resx",
  json: "json jsonc json5 jsonl ndjson ipynb webmanifest geojson",
  yaml: "yaml yml",
  ini: "toml ini cfg conf env properties editorconfig gitconfig",
  sql: "sql",
  markdown: "md markdown mdx",
  diff: "diff patch",
};
const BY_NAME = {
  dockerfile: "shell", makefile: "shell", ".bashrc": "shell", ".zshrc": "shell", ".profile": "shell",
  ".gitignore": "ini", ".gitattributes": "ini", ".npmrc": "ini", ".env": "ini", "requirements.txt": "ini",
};
const EXTENSIONS = Object.fromEntries(Object.entries(BY_EXTENSION).flatMap(([lang, list]) => list.split(" ").map((e) => [e, lang])));

export function languageOf(name) {
  const base = String(name || "").split(/[\\/]/).pop().toLowerCase();
  if (BY_NAME[base]) return BY_NAME[base];
  const dot = base.lastIndexOf(".");
  return (dot > 0 || base.startsWith(".")) && EXTENSIONS[base.slice(dot + 1)] || "text";
}

// The languages Code knows, for a picker.
export const languages = Object.keys(LANGUAGES);

// The language a word names, as a Markdown fence's ```py does: a language, a nickname, or an extension.
const NICKNAMES = {
  sh: "shell", bash: "shell", zsh: "shell", console: "shell", shellsession: "shell", ps: "powershell",
  pwsh: "powershell", py: "python", python3: "python", js: "javascript", ts: "javascript", typescript: "javascript",
  node: "javascript", rust: "c", golang: "c", cpp: "c", "c++": "c", csharp: "c", "c#": "c", kotlin: "c",
  objc: "c", xml: "html", svg: "html", yml: "yaml", toml: "ini", dotenv: "ini", md: "markdown", patch: "diff",
};
export function languageNamed(word) {
  const w = String(word || "").toLowerCase();
  return LANGUAGES[w] ? w : NICKNAMES[w] || (w ? languageOf(`x.${w}`) : "text");
}

const compiled = {};
function scanner(lang) {
  if (!compiled[lang]) {
    const rules = LANGUAGES[lang] || [];
    compiled[lang] = rules.length
      ? { classes: rules.map((r) => r[0]), re: new RegExp(rules.map((r) => `(${r[1]})`).join("|"), "gm") }
      : null;
  }
  return compiled[lang];
}

// The text cut into lines of tokens: [[[class, text], ...], ...]; class "" is plain. A token across lines (a block
// comment) is cut at each line's end, so every line can be drawn on its own.
export function highlight(text, lang) {
  const lines = [[]];
  const put = (cls, s) => {
    const parts = s.split("\n");
    parts.forEach((part, i) => {
      if (i) lines.push([]);
      if (part) lines[lines.length - 1].push([cls, part]);
    });
  };
  const scan = text.length <= LIMIT && scanner(lang);
  if (!scan) {
    put("", text);
    return lines;
  }
  const re = scan.re;
  re.lastIndex = 0;
  let at = 0;
  for (let m = re.exec(text); m; m = re.exec(text)) {
    if (!m[0]) { re.lastIndex++; continue; }
    if (m.index > at) put("", text.slice(at, m.index));
    put(scan.classes[m.slice(1).findIndex((g) => g !== undefined)], m[0]);
    at = m.index + m[0].length;
  }
  if (at < text.length) put("", text.slice(at));
  return lines;
}

// Code: text in a <pre>, coloured, with line numbers (numbers=false for none) from 'start'. wrap: long lines wrap
// rather than scroll. Numbers are drawn by CSS, so copying the text copies none of them.
export function Code({ text = "", lang = "text", numbers = true, wrap = false, start = 1, class: c, style, ...rest }) {
  const body = String(text).replace(/\r\n?/g, "\n").replace(/\n$/, "");
  const lines = highlight(body, lang);
  const classes = ["sb-code", numbers && lines.length <= PLAIN_LINES && "sb-numbered", wrap && "sb-wrap", c].filter(Boolean).join(" ");
  const digits = String(start + lines.length - 1).length;
  const look = { "--sb-gutter": `${digits + 1}ch`, "counter-reset": `sb-line ${start - 1}`, ...(style || {}) };
  if (lines.length > PLAIN_LINES) return html`<pre class=${classes} style=${look} ...${rest}><code>${body}</code></pre>`;
  const numbered = classes.includes("sb-numbered");
  const draw = (line) => line.map(([cls, s]) => (cls ? html`<span class=${`sb-tok-${cls}`}>${s}</span>` : s));
  return html`<pre class=${classes} style=${look} data-lang=${lang} ...${rest}><code>${numbered
    ? lines.map((line) => html`<span class="sb-line">${draw(line)}</span>`)
    : lines.map((line, i) => [draw(line), i < lines.length - 1 ? "\n" : ""])}</code></pre>`;
}
