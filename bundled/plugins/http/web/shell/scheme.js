// Light or dark: the person's choice on Home ("system", "light" or "dark"), kept on this device. The shell sets it
// as <html data-scheme> on its own document and every page's (tokens.css turns that into color-scheme, and every
// colour is light-dark()), so a change shows at once, with no reload. "system" sets nothing: the system's scheme.

const KEY = "sb.scheme";
const CHOICES = ["system", "light", "dark"];
const dark = matchMedia("(prefers-color-scheme: dark)");
const listeners = new Set();

export function choice() {
  const kept = localStorage.getItem(KEY);
  return CHOICES.includes(kept) ? kept : "system";
}

// The scheme in use now: "light" or "dark".
export function resolved() {
  const c = choice();
  return c === "system" ? (dark.matches ? "dark" : "light") : c;
}

export function choose(c) {
  if (!CHOICES.includes(c)) return;
  if (c === "system") localStorage.removeItem(KEY);
  else localStorage.setItem(KEY, c);
  apply();
}

// fn() when the scheme in use changes: a choice here, in another tab, or the system's while "system" is chosen.
export function onChange(fn) {
  listeners.add(fn);
  return () => listeners.delete(fn);
}

function apply() {
  const c = choice();
  if (c === "system") delete document.documentElement.dataset.scheme;
  else document.documentElement.dataset.scheme = c;
  for (const meta of document.querySelectorAll('meta[name="theme-color"]')) {
    if (!meta.dataset.media) meta.dataset.media = meta.media;
    meta.media = c === "system" ? meta.dataset.media : "";
    meta.content = (c === "system" ? meta.dataset.media.includes("dark") : c === "dark") ? "#000000" : "#ffffff";
  }
  for (const fn of listeners) fn();
}

dark.addEventListener("change", () => { if (choice() === "system") apply(); });
addEventListener("storage", (event) => { if (event.key === KEY) apply(); });
apply();
