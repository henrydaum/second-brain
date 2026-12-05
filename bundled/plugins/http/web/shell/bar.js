// The breadcrumbs at the left of the bar: Home > the page > the page's own (sb.crumbs). The last is where the
// person is; the others with an address are links. On a narrow screen they are cut short ("Back…"), those between
// Home and here first (shell.css), and only then is a "|" drawn between them and the right end of the bar (the
// class "crowded").

import { h } from "./dom.js";

const nav = document.getElementById("crumbs");
const bar = nav.closest(".bar");
const fit = () => {
  bar.classList.toggle("crowded", [...nav.querySelectorAll(".crumb-text")].some((t) => t.scrollWidth > t.clientWidth + 1));
};
const sizes = new ResizeObserver(fit);           // the window, a toast taking room, the font arriving

// [{label, href?}], from Home to here.
export function crumbs(list) {
  const last = list.length - 1;
  nav.replaceChildren(h("ol", {}, list.map((c, i) => {
    const text = h("span", { class: "crumb-text" }, c.label);
    return h("li", { title: c.label }, i === last ? h("span", { "aria-current": "page" }, text)
      : c.href ? h("a", { href: c.href }, text) : h("span", {}, text));
  })));
  sizes.disconnect();
  sizes.observe(nav);
  sizes.observe(nav.firstChild);
  fit();
}
