// The kit's h(), for the shell and for pages: import { h } from "/kit/v1/dom.js".
// h("button", {class: "x", onclick}, "text", child...): an element. Children that are not nodes go in as text,
// never as HTML, so what a plugin or a model wrote can never become markup.
// React's spellings work too, since models write them out of habit: className for class, onClick for onclick.

export function h(tag, props = {}, ...children) {
  const el = document.createElement(tag);
  for (const [key, value] of Object.entries(props || {})) {
    if (value === undefined || value === null || value === false) continue;
    if (key.startsWith("on") && typeof value === "function") el.addEventListener(key.slice(2).toLowerCase(), value);
    else if (key === "class" || key === "className") el.className = value;
    else if (key === "value") el.value = value;
    else el.setAttribute(key, value === true ? "" : String(value));
  }
  for (const child of children.flat(Infinity)) {
    if (child === undefined || child === null || child === false) continue;
    el.append(child instanceof Node ? child : String(child));
  }
  return el;
}
