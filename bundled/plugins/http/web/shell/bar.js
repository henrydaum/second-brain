// The breadcrumbs at the left of the bar: Home > the page > the page's own (sb.crumbs). The last is where the
// person is; the others with an address are links. On a narrow screen they scroll sideways, the last in view, and
// only then is a "|" drawn between them and the right end of the bar (the class "crowded").

import { h } from "./dom.js";

const nav = document.getElementById("crumbs");
const bar = nav.closest(".bar");
let pinned = true;                                // the trail shows its end (where the person is), until they scroll it
nav.addEventListener("scroll", () => { pinned = nav.scrollLeft + nav.clientWidth >= nav.scrollWidth - 2; });
const fit = () => {
  const crowded = nav.scrollWidth > nav.clientWidth + 1;
  bar.classList.toggle("crowded", crowded);
  if (crowded && pinned) nav.scrollLeft = nav.scrollWidth;
};
const sizes = new ResizeObserver(fit);           // the window, a toast taking room, the font arriving

// [{label, href?}], from Home to here.
export function crumbs(list) {
  const last = list.length - 1;
  nav.replaceChildren(h("ol", {}, list.map((c, i) => h("li", {},
    i === last ? h("span", { "aria-current": "page" }, c.label)
      : c.href ? h("a", { href: c.href }, c.label) : h("span", {}, c.label)))));
  sizes.disconnect();
  sizes.observe(nav);
  sizes.observe(nav.firstChild);
  pinned = true;
  fit();
}
