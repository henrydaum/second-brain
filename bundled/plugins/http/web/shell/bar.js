// The breadcrumbs at the left of the bar: Home > the page > the page's own (sb.crumbs). The last is where the
// person is; the others with an address are links. On a narrow screen they scroll sideways, and each new trail
// starts at Home; only then is a "|" drawn between them and the right end of the bar (the class "crowded").

import { h } from "./dom.js";

const nav = document.getElementById("crumbs");
const bar = nav.closest(".bar");
const fit = () => bar.classList.toggle("crowded", nav.scrollWidth > nav.clientWidth + 1);
const sizes = new ResizeObserver(fit);           // the window, a toast taking room, the font arriving

// [{label, href?}], from Home to here.
export function crumbs(list) {
  const last = list.length - 1;
  nav.replaceChildren(h("ol", {}, list.map((c, i) => h("li", {},
    i === last ? h("span", { "aria-current": "page" }, c.label)
      : c.href ? h("a", { href: c.href }, c.label) : h("span", {}, c.label)))));
  nav.scrollLeft = 0;
  sizes.disconnect();
  sizes.observe(nav);
  sizes.observe(nav.firstChild);
  fit();
}
