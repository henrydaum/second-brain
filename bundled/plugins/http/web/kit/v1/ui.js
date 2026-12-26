// The kit's components, in Preact + HTM: small functions that draw with the tokens (tokens.css) and the classes of
// ui.css, so every page that uses them looks alike, and a page that sets its own tokens restyles them all.
//
//   import { html, mount, Page, Button, useCall } from "/kit/v1/ui.js";
//   function App() {
//     const notes = useCall("list_notes");             // read, and read again when the plugin is used
//     return html`<${Page} title="Notes">${notes.data?.map((n) => html`<p>${n.text}</p>`)}<//>`;
//   }
//   mount(App);
//
// Every component takes `class` and `style`, and passes other attributes on to its element, so a page can restyle
// one of them or hand it an id. Children go where the component puts content. docs/HTTP.md, "The kit".

import { html, render, useState, useEffect, useRef, useCallback, useId } from "./preact.js";
import { icons } from "./icons.js";

export { html, render, useState, useEffect, useRef, useCallback };
export { h, Fragment, createContext, useContext, useMemo, useReducer, useLayoutEffect, useId } from "./preact.js";
export { icons };

let context = null;                   // what sb.ready() said, once mount has waited for it

// Wait for the shell, then draw the page's component into <body> (or 'into'). Use it rather than render: hooks that
// read the address or kept values need sb.ready() first.
export async function mount(App, into = document.body) {
  context = await sb.ready();
  render(html`<${App} />`, into);
}

// "a b" from "a", a page's class and a condition: the class names that are set.
const cls = (...names) => names.filter(Boolean).join(" ");
const PART = 2 * 1024 * 1024;            // bytes of a file sendFile sends in one call (the plugins' own PART)

// --- layout --------------------------------------------------------------------------------------------

// The recommended page: a reading column with a header. wide: the whole width. mark: the page's own mark, beside its
// title (see Mark).
export function Page({ title, subtitle, actions, mark, wide, class: c, children, ...rest }) {
  return html`<main class=${cls("sb-page", wide && "sb-wide", c)} ...${rest}>
    ${title ? html`<${Header} title=${title} subtitle=${subtitle} actions=${actions} mark=${mark} />` : null}
    ${children}
  </main>`;
}

export function Header({ title, subtitle, actions, mark, class: c, ...rest }) {
  return html`<header class=${cls("sb-header", c)} ...${rest}>
    <div class="sb-header-text"><h1>${title}</h1>${subtitle ? html`<p class="sb-subtitle">${subtitle}</p>` : null}</div>
    ${mark ? html`<${Mark} lines=${mark} />` : null}
    ${actions ? html`<div class="sb-actions">${actions}</div>` : null}
  </header>`;
}

// A page's mark: a sign of what the page is for, in even lines (green in the dark, teal in the light). lines: path data
// (a list of "M..."), drawn 100 x 100 with a line 7 wide. The skill draw-with-cells says how to draw one.
export function Mark({ lines, class: c, ...rest }) {
  return html`<svg class=${cls("sb-mark", c)} viewBox="0 0 100 100" aria-hidden="true" ...${rest}>${lines.map((d) => html`<path d=${d} />`)}</svg>`;
}

// A titled part of a page; its title is a small label (an eyebrow), so the content leads.
export function Section({ title, actions, class: c, children, ...rest }) {
  return html`<section class=${cls("sb-section", c)} ...${rest}>
    ${title || actions ? html`<div class="sb-section-head"><h2 class="sb-eyebrow">${title}</h2>${actions}</div>` : null}
    ${children}
  </section>`;
}

// Children one under another (Stack) or side by side, wrapping (Cluster), 'gap' apart (a CSS length).
export function Stack({ gap, class: c, style, children, ...rest }) {
  return html`<div class=${cls("sb-stack", c)} style=${gapped(gap, style)} ...${rest}>${children}</div>`;
}

export function Cluster({ gap, class: c, style, children, ...rest }) {
  return html`<div class=${cls("sb-cluster", c)} style=${gapped(gap, style)} ...${rest}>${children}</div>`;
}

// A style with the gap in it, given as an object or as a string ("margin-top: 1rem").
function gapped(gap, style) {
  if (typeof style === "string") return gap ? `gap: ${gap}; ${style}` : style;
  return gap ? { gap, ...style } : style;
}

export function Card({ title, actions, class: c, children, ...rest }) {
  return html`<div class=${cls("sb-card", c)} ...${rest}>
    ${title || actions ? html`<div class="sb-card-head"><h3>${title}</h3>${actions}</div>` : null}
    ${children}
  </div>`;
}

// A list of rows: html`<${List}>${items.map((i) => html`<${Row} key=${i.id} title=${i.name} />`)}<//>`.
export function List({ class: c, children, ...rest }) {
  return html`<ul class=${cls("sb-list", c)} ...${rest}>${children}</ul>`;
}

// One row: a title, a line under it (detail), a little to its right (meta: a time, a count), and actions. With href
// or onClick the row is a link or a button.
export function Row({ title, detail, meta, actions, href, onClick, selected, class: c, children, ...rest }) {
  const body = html`
    <span class="sb-row-text"><span class="sb-row-title">${title}</span>${detail ? html`<span class="sb-row-detail">${detail}</span>` : null}${children}</span>
    ${meta != null ? html`<span class="sb-row-meta">${meta}</span>` : null}`;
  return html`<li class=${cls("sb-row", selected && "sb-selected", c)} ...${rest}>
    ${href ? html`<a class="sb-row-main" href=${href}>${body}</a>`
      : onClick ? html`<button type="button" class="sb-row-main" onClick=${onClick}>${body}</button>`
      : html`<div class="sb-row-main">${body}</div>`}
    ${actions ? html`<span class="sb-actions">${actions}</span>` : null}
  </li>`;
}

// --- controls ------------------------------------------------------------------------------------------

// variant: "primary" (the default: one per screen, the thing to do), "secondary", "ghost" (quiet), "danger".
// busy: disabled, with a spinner. icon: an icon's name, before the label.
export function Button({ variant = "primary", size, icon, busy, disabled, class: c, children, ...rest }) {
  return html`<button type="button" class=${cls("sb-btn", `sb-${variant}`, size === "sm" && "sb-sm", c)}
    disabled=${disabled || busy} aria-busy=${busy ? "true" : null} ...${rest}>
    ${busy ? html`<${Spinner} />` : icon ? html`<${Icon} name=${icon} />` : null}${children}
  </button>`;
}

// A button that is only an icon; 'label' is what it says to a screen reader, and its tooltip.
export function IconButton({ icon, label, variant = "ghost", class: c, ...rest }) {
  return html`<button type="button" class=${cls("sb-btn", `sb-${variant}`, "sb-icon-btn", c)} aria-label=${label} title=${label} ...${rest}>
    <${Icon} name=${icon} />
  </button>`;
}

// A labelled field around an input: html`<${Field} label="Name" hint="As it shows."><input value=${v} /><//>`.
export function Field({ label, hint, error, class: c, children, ...rest }) {
  const id = useId();
  const box = useRef(null);
  // The hint is outside the label, or it would be read as part of the field's name: it describes the field instead.
  useEffect(() => {
    const input = box.current.querySelector("input, select, textarea");
    if (input && hint) input.setAttribute("aria-describedby", id);
    else if (input) input.removeAttribute("aria-describedby");
  });
  return html`<div class=${cls("sb-field", c)} ref=${box} ...${rest}>
    <label class="sb-field"><span class="sb-label">${label}</span>${children}</label>
    ${hint ? html`<span class="sb-hint" id=${id}>${hint}</span>` : null}
    ${error ? html`<span class="sb-problem" role="alert">${error}</span>` : null}
  </div>`;
}

// options: ["a", "b"] or [{value, label}].
export function Select({ options = [], class: c, ...rest }) {
  return html`<select class=${c} ...${rest}>
    ${options.map((o) => (typeof o === "object" ? html`<option value=${o.value}>${o.label ?? o.value}</option>` : html`<option>${o}</option>`))}
  </select>`;
}

// On or off: onChange(checked).
export function Switch({ checked, onChange, label, disabled, class: c, ...rest }) {
  return html`<label class=${cls("sb-switch", c)} ...${rest}>
    <input type="checkbox" role="switch" checked=${checked} disabled=${disabled} onChange=${(e) => onChange && onChange(e.currentTarget.checked)} />
    <span class="sb-switch-track" aria-hidden="true"></span>${label ? html`<span>${label}</span>` : null}
  </label>`;
}

// The arrow keys among the buttons of 'group' (Menu, Tabs): the one 'step' from the one with the focus has it now.
function arrow(event, group, step) {
  const all = [...group.querySelectorAll("button")];
  const to = all[(all.indexOf(document.activeElement) + step + all.length) % all.length];
  event.preventDefault();                   // used: the page does not scroll
  if (to) to.focus();
  return to;
}

// tabs: [{id, label}] or ["a", "b"]; value: the id shown; onChange(id). The left and right arrows go through them.
export function Tabs({ tabs = [], value, onChange, class: c, ...rest }) {
  return html`<div class=${cls("sb-tabs", c)} role="tablist" onKeyDown=${(e) => {
      const step = { ArrowLeft: -1, ArrowRight: 1 }[e.key];
      if (step) arrow(e, e.currentTarget, step).click();
    }} ...${rest}>
    ${tabs.map((t) => {
      const id = typeof t === "object" ? t.id : t;
      return html`<button type="button" role="tab" aria-selected=${id === value ? "true" : "false"} onClick=${() => onChange && onChange(id)}>
        ${typeof t === "object" ? t.label : t}
      </button>`;
    })}
  </div>`;
}

// A menu behind a button: items [{label, onClick, icon, danger}]. Closes on a choice, Escape or a tap elsewhere; the
// up and down arrows go through them.
export function Menu({ label = "More", icon = "more", items = [], class: c, ...rest }) {
  const box = useRef(null);
  useEffect(() => {
    const away = (e) => { if (box.current && box.current.open && !box.current.contains(e.target)) box.current.open = false; };
    const key = (e) => {
      if (e.key !== "Escape" || !box.current || !box.current.open || e.defaultPrevented) return;
      e.preventDefault();                   // used: a popup the menu is in stays open
      box.current.open = false;
      box.current.querySelector("summary").focus();
    };
    // It opens leftwards from its button; a button near the left edge (a phone's, under its row's words) opens it
    // rightwards, so it stays on screen.
    const place = () => {
      const menu = box.current && box.current.querySelector(".sb-menu-items");
      if (!menu || !box.current.open) return;
      menu.classList.remove("sb-menu-right");
      if (menu.getBoundingClientRect().left < 0) menu.classList.add("sb-menu-right");
    };
    const details = box.current;
    details.addEventListener("toggle", place);
    document.addEventListener("click", away);
    document.addEventListener("keydown", key);
    return () => {
      details.removeEventListener("toggle", place);
      document.removeEventListener("click", away);
      document.removeEventListener("keydown", key);
    };
  }, []);
  const keys = (e) => {
    const step = { ArrowUp: -1, ArrowDown: 1 }[e.key];
    if (!step || !items.length) return;
    box.current.open = true;
    const on = box.current.querySelector(".sb-menu-items").contains(document.activeElement);
    arrow(e, box.current, on || step > 0 ? step : 0);
  };
  return html`<details class=${cls("sb-menu", c)} ref=${box} onKeyDown=${keys} ...${rest}>
    <summary class="sb-btn sb-ghost sb-icon-btn" aria-label=${label} title=${label}><${Icon} name=${icon} /></summary>
    <div class="sb-menu-items" role="menu">
      ${items.map((it) => html`<button type="button" role="menuitem" class=${cls(it.danger && "sb-danger-text")}
        onClick=${() => {
          box.current.querySelector("summary").focus();       // or the focus is lost with the closed menu
          box.current.open = false;
          it.onClick && it.onClick();
        }}>
        ${it.icon ? html`<${Icon} name=${it.icon} />` : null}${it.label}
      </button>`)}
    </div>
  </details>`;
}

// Content that folds away under its title.
export function Collapsible({ title, open, class: c, children, ...rest }) {
  return html`<details class=${cls("sb-collapsible", c)} open=${open} ...${rest}>
    <summary><${Icon} name="chevron-right" class="sb-chevron" />${title}</summary>
    <div class="sb-collapsible-body">${children}</div>
  </details>`;
}

// --- status --------------------------------------------------------------------------------------------

// tone: "bad", "caution", "notice", or none (quiet). The three hues are the whole palette, and each means something.
export function Pill({ tone, class: c, children, ...rest }) {
  return html`<span class=${cls("sb-pill", tone && `sb-${tone}`, c)} ...${rest}>${children}</span>`;
}

// A message in the page: what went wrong (tone "bad"), a warning, or a note.
export function Callout({ tone, title, class: c, children, ...rest }) {
  return html`<div class=${cls("sb-callout", tone && `sb-${tone}`, c)} role=${tone === "bad" ? "alert" : null} ...${rest}>
    <${Icon} name=${tone === "bad" || tone === "caution" ? "alert" : "info"} />
    <div>${title ? html`<strong>${title}</strong>` : null}${children}</div>
  </div>`;
}

// Nothing here yet: what would be, and maybe what to do about it. drawing: with the kit's drawing of an empty place, for a
// page that has nothing to show yet (not for a search that found nothing). mark: the page's own mark there instead, not
// finished yet.
export function Empty({ title, action, drawing, mark, class: c, children, ...rest }) {
  return html`<div class=${cls("sb-empty", c)} ...${rest}>
    ${mark ? html`<${Mark} lines=${mark} />` : drawing ? html`<div class="sb-nothing" aria-hidden="true"></div>` : null}${title ? html`<p class="sb-empty-title">${title}</p>` : null}${children}${action ? html`<div>${action}</div>` : null}
  </div>`;
}

export function Spinner({ label = "Loading", class: c, ...rest }) {
  return html`<span class=${cls("sb-spinner", c)} role="status" aria-label=${label} ...${rest}></span>`;
}

export function Icon({ name, size, class: c, ...rest }) {
  const parts = icons[name] || [];
  return html`<svg class=${cls("sb-icon", c)} viewBox="0 0 24 24" width=${size} height=${size} aria-hidden="true" fill="none"
    stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" ...${rest}>
    ${parts.map((p) => (Array.isArray(p) ? html`<circle cx=${p[1]} cy=${p[2]} r=${p[3]} />` : html`<path d=${p} />`))}
  </svg>`;
}

// --- hooks: the page's plugin, its address and what it keeps ---------------------------------------------

// Call one of the page's plugin's methods and keep its answer: {data, error, loading, reload}. Read again when the
// arguments change, and when the shell says what the page shows may have changed (another device, the agent).
export function useCall(name, args = {}) {
  const [state, set] = useState({ data: undefined, error: null, loading: true });
  const key = JSON.stringify(args);
  const run = useCallback(() => {
    let live = true;
    set((s) => ({ ...s, loading: true }));
    sb.call(name, JSON.parse(key)).then(
      (data) => live && set({ data, error: null, loading: false }),
      (error) => live && set((s) => ({ data: s.data, error, loading: false })));
    return () => { live = false; };
  }, [name, key]);
  useEffect(() => {
    let stop = run();
    const off = sb.on("changed", () => { stop(); stop = run(); });
    return () => { stop(); off(); };
  }, [run]);
  return { ...state, reload: run };
}

// Call changed() for each item a stream of the page's plugin yields (a "follow" member that yields when what the
// page shows changes, say), and when the tab comes back into view. Read again when the arguments change.
export function useFollow(name, args, changed) {
  const key = JSON.stringify(args);
  const latest = useRef(changed);
  latest.current = changed;
  useEffect(() => {
    if (!args) return undefined;
    const items = sb.stream(name, JSON.parse(key));
    (async () => {
      try { for await (const _ of items) latest.current(); } catch { /* the page reads again on its own */ }
    })();
    const seen = () => { if (document.visibilityState === "visible") latest.current(); };
    document.addEventListener("visibilitychange", seen);
    return () => { items.return(); document.removeEventListener("visibilitychange", seen); };
  }, [name, key]);
}

// Send a file to the page's plugin a part at a time. send({data, token, last}) makes one call (data: the part in
// base64; token: what the call before answered, "" at first) and returns its answer; onPart(share, answer) after
// each, share from 0 to 1. The last answer.
export async function sendFile(file, send, onPart = () => {}) {
  let token = "", at = 0, answer = null;
  do {
    const part = file.slice(at, at + PART);
    const data = await base64(part);
    at += part.size;
    answer = await send({ data, token, last: at >= file.size });
    token = (answer && answer.token) || token;
    onPart(file.size ? at / file.size : 1, answer);
  } while (at < file.size);
  return answer;
}

function base64(blob) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result).slice(String(reader.result).indexOf(",") + 1));
    reader.onerror = () => reject(reader.error);
    reader.readAsDataURL(blob);
  });
}

// A call that changes something: [run, {busy, error}]. run(args) returns what the method returned, or throws.
export function useAction(name) {
  const [state, set] = useState({ busy: false, error: null });
  const run = useCallback(async (args = {}) => {
    set({ busy: true, error: null });
    try {
      const out = await sb.call(name, args);
      set({ busy: false, error: null });
      return out;
    } catch (error) {
      set({ busy: false, error });
      throw error;
    }
  }, [name]);
  return [run, state];
}

// Like useState, kept on this device (sb.keep), so a reload or a tab killed by the phone loses nothing: a draft.
export function useKept(key, initial) {
  const [value, set] = useState(() => {
    const kept = sb.keep(key);
    return kept === undefined ? initial : kept;
  });
  const keep = useCallback((next) => set((now) => {
    const v = typeof next === "function" ? next(now) : next;
    sb.keep(key, v === initial ? undefined : v);
    return v;
  }), [key]);
  return [value, keep];
}

// The page's own address (its query string), as a URLSearchParams, and go(params | "?a=1", {replace}) to change it.
// Back and forward change it too. Read with mount() so the address the page opened at is known.
export function useAddress() {
  const [search, set] = useState(() => (context ? context.url.search : ""));
  useEffect(() => sb.on("address", (e) => set(e.search)), []);
  const go = useCallback((next, options) => {
    const s = typeof next === "string" ? next : `?${new URLSearchParams(next)}`;
    const to = s === "?" ? "" : s;
    set(to);
    sb.go(to, options);
  }, []);
  return [new URLSearchParams(search), go];
}

// The page's own breadcrumbs in the bar, after its title: useCrumbs([note.title]).
export function useCrumbs(list) {
  const key = JSON.stringify(list || []);
  useEffect(() => { sb.crumbs(JSON.parse(key)); }, [key]);
}
