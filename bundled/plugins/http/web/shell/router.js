// The router: an address is a path the shell draws; links inside the app never reload it.

let draw = () => {};

export function start(render) {
  draw = render;
  addEventListener("popstate", () => draw(location.pathname));
  document.addEventListener("click", follow);
  draw(location.pathname);
}

export function go(path) {
  const now = location.pathname + location.search + location.hash;
  if (path !== now) history.pushState(null, "", path);
  draw(location.pathname);
}

function follow(event) {
  if (event.defaultPrevented || event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
  const link = event.target.closest && event.target.closest("a[href]");
  if (!link || link.target || link.hasAttribute("download")) return;
  const url = new URL(link.href, location.href);
  if (url.origin !== location.origin || url.pathname.startsWith("/api/")) return;
  event.preventDefault();
  go(url.pathname + url.search + url.hash);
}
