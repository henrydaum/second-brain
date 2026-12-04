// The router: an address is a path the shell draws; links inside the app never reload it. The address drawn last is
// kept on this device, and the shell opened afresh at Home (the app launched again, a new tab) goes back to it: Home
// is where one lands only by going there.

import * as keep from "./keep.js";

let draw = () => {};
let drawn = "";                       // the path and query drawn last: a change of the #fragment alone draws nothing

export function start(render) {
  draw = (path) => {
    drawn = location.pathname + location.search;
    keep.set("place", location.pathname + location.search + location.hash);
    render(path);
  };
  addEventListener("popstate", () => {
    if (location.pathname + location.search !== drawn) draw(location.pathname);
  });
  document.addEventListener("click", follow);
  const was = inside(keep.get("place", "/"));
  if (location.pathname === "/" && !location.search && was && was !== "/") history.replaceState(null, "", was);
  draw(location.pathname);
}

// An address the shell will go to: never under /api (a reload would send that GET), and never with a token (the next
// load would take it as this device's: a page could sign it out). null: not one.
function inside(path) {
  const url = new URL(path, location.href);
  if (url.origin !== location.origin || url.pathname === "/api" || url.pathname.startsWith("/api/")) return null;
  if (url.searchParams.has("token")) url.searchParams.delete("token");
  return url.pathname + url.search + url.hash;
}

export function go(path) {
  path = inside(path);
  if (path === null) return;
  const now = location.pathname + location.search + location.hash;
  if (path !== now) history.pushState(null, "", path);
  draw(location.pathname);
}

// The address changes and nothing is drawn: the page on screen changed its own (sb.go).
export function mark(path, replace) {
  path = inside(path);
  if (path === null || path === location.pathname + location.search + location.hash) return;
  if (replace) history.replaceState(null, "", path);
  else history.pushState(null, "", path);
  drawn = location.pathname + location.search;
  keep.set("place", path);
}

function follow(event) {
  if (event.defaultPrevented || event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
  const link = event.target.closest && event.target.closest("a[href]");
  if (!link || link.target || link.hasAttribute("download")) return;
  const url = new URL(link.href, location.href);
  if (url.origin !== location.origin || inside(url.href) === null) return;
  event.preventDefault();
  go(url.pathname + url.search + url.hash);
}
