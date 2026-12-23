// The router: an address is a path the shell draws; links inside the app never reload it. The address drawn last is
// kept on this device, and the shell opened afresh at Home (the app launched again, a new tab) goes back to it: Home
// is where one lands only by going there.

import * as keep from "./keep.js";

const RESTING = 65;                   // ms the pointer rests on a link before its page is read ahead

let draw = () => {};
let readAhead = () => {};
let drawn = "";                       // the path and query drawn last: a change of the #fragment alone draws nothing
let pressed = false;                  // a mouse press already followed its link: its click is not followed again
let resting = 0;                      // the timer of the link the pointer rests on
let restingOn = null;

// render(path) draws an address; ahead(path), if given, may read it ahead (the pointer is on its way to it).
export function start(render, ahead) {
  if (ahead) readAhead = ahead;
  draw = (path) => {
    drawn = location.pathname + location.search;
    for (const link of document.querySelectorAll("[data-opening]")) link.removeAttribute("data-opening");
    keep.set("place", location.pathname + location.search + location.hash);
    render(path);
  };
  addEventListener("popstate", () => {
    if (location.pathname + location.search !== drawn) draw(location.pathname);
  });
  document.addEventListener("click", follow);
  document.addEventListener("pointerdown", press);
  document.addEventListener("pointerup", () => setTimeout(() => { pressed = false; }));   // after its click, if any
  document.addEventListener("keydown", () => { pressed = false; });
  document.addEventListener("pointerover", rest);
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

// The link a press or a click is on, if the shell follows it: {link, path}, else null.
function followed(event) {
  if (event.defaultPrevented || event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return null;
  return link(event.target);
}

function link(target) {
  const a = target && target.closest && target.closest("a[href]");
  if (!a || a.getAttribute("target") || a.hasAttribute("download")) return null;
  const url = new URL(a.getAttribute("href"), location.href);      // not a.href or a.target: on an SVG link (Home's map), objects
  if (url.origin !== location.origin || inside(url.href) === null) return null;
  return { link: a, path: url.pathname + url.search + url.hash };
}

function follow(event) {
  const to = followed(event);
  if (!to) return;
  event.preventDefault();
  if (pressed) {                       // the mouse went there already, on its press
    pressed = false;
    return;
  }
  open(to);
}

// A mouse follows a link as it is pressed, not when it is let go: a click comes 80-120 ms later. A finger may be
// starting a scroll, so its press only reads the page ahead, and its click follows the link.
function press(event) {
  pressed = false;
  const to = followed(event);
  if (!to) return;
  if (event.pointerType !== "mouse") return readAhead(to.path);
  pressed = true;
  open(to);
}

// The link stays marked (data-opening) until it is drawn over: the place it was pressed shows what is coming. The
// next address drawn takes the mark off (Home stays drawn under the pages, and is seen again as it was left).
function open(to) {
  go(to.path);
  to.link.setAttribute("data-opening", "");
}

// The pointer resting on a link a moment: its page is read ahead, so the click finds it read.
function rest(event) {
  if (event.pointerType === "touch") return;
  const to = link(event.target);
  if ((to && to.link) === restingOn) return;
  restingOn = to && to.link;
  clearTimeout(resting);
  if (to) resting = setTimeout(() => readAhead(to.path), RESTING);
}
