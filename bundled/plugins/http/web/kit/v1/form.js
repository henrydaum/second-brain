// Fields drawn from a schema: the small part of JSON Schema the kernel uses for settings and questions
// (kernel/values.py). The shell draws its dialogs with this, and a page may draw its own forms with it:
//
//   import { field, labelled } from "/kit/v1/form.js";      (and <link rel="stylesheet" href="/kit/v1/base.css">,
//                                                             which a page is given anyway)
//   const f = field(schema, value, changed);   // {el, get, focus}: 'changed' is called on every edit, 'get' gives
//                                              // the value as it stands (undefined: nothing given)
//   form.append(labelled("Port", "The port to listen on", false, f));   // the label, the hint, the field
//
// It only draws: the kernel checks a value when it is stored or answered, and says what is wrong.
// A path ("format": "file" or "folder") is browsed by the shell's picker: in a page through sb.pick, which the
// shell answers; the shell itself sets its own with usePicker.

import { h } from "./dom.js";

let pick = (kind, start) => (globalThis.sb && globalThis.sb.pick ? globalThis.sb.pick(kind, start) : Promise.resolve(null));

// How a path field browses: fn(kind, start) -> the chosen path, or null.
export function usePicker(fn) {
  pick = fn;
}

export function choices(schema) {
  if (Array.isArray(schema.oneOf)) return schema.oneOf.map((o) => ({ value: o.const, label: o.title || String(o.const) }));
  if (Array.isArray(schema.enum)) return schema.enum.map((v) => ({ value: v, label: String(v) }));
  return [];
}

// Whether any part of a question is a secret (writeOnly): all of it, or a field or the items within.
export function hasSecret(schema) {
  const parts = [schema.items, schema.additionalProperties, ...Object.values(schema.properties || {})];
  return schema.writeOnly === true || parts.some((p) => p && typeof p === "object" && hasSecret(p));
}

export function field(schema, value, changed = () => {}) {
  if (choices(schema).length) return choice(schema, value, changed);
  switch (schema.type) {
    case "string": return text(schema, value, changed);
    case "integer":
    case "number": return number(schema, value, changed);
    case "boolean": return yesNo(value, changed);
    case "object": return Object.keys(schema.properties || {}).length ? object(schema, value, changed) : json(value, changed);
    case "array": return schema.items ? list(schema, value, changed) : json(value, changed);
    default: return json(value, changed);
  }
}

let ids = 0;

// Give a field its name, for a screen reader: name(f, "aria-labelledby", an element's id), say. In a path field its input has it.
export function name(f, attribute, value) {
  (f.el.matches(".sb-path") ? f.el.firstChild : f.el).setAttribute(attribute, value);
}

// A labelled row: the label, a hint from the description, then the field. An element.
export function labelled(label, description, required, f) {
  const id = `sb-field-${++ids}`;
  name(f, "aria-labelledby", id);
  if (description) name(f, "aria-describedby", `${id}-hint`);
  return h("div", { class: "sb-field" },
    h("span", { class: "sb-label", id }, label, required ? h("span", { class: "sb-required", title: "required" }, " *") : null),
    description ? h("span", { class: "sb-hint", id: `${id}-hint` }, description) : null,
    f.el);
}

function text(schema, value, changed) {
  const secret = schema.writeOnly === true;
  const input = h("input", {
    type: secret ? "password" : "text", value: typeof value === "string" ? value : "", oninput: changed,
    autocomplete: secret ? "off" : undefined, spellcheck: schema.format ? "false" : undefined,
    placeholder: schema.format ? `The full path of a ${schema.format}` : undefined,
  });
  const f = { el: input, get: () => input.value, focus: () => input.focus() };
  if (schema.format !== "file" && schema.format !== "folder") return f;
  const browse = h("button", {
    type: "button", class: "sb-secondary", onclick: async () => {
      const chosen = await pick(schema.format, input.value);
      if (chosen !== null) {
        input.value = chosen;
        changed();
      }
    },
  }, "Browse");
  return { ...f, el: h("div", { class: "sb-path" }, input, browse) };
}

function number(schema, value, changed) {
  const whole = schema.type === "integer";
  const input = h("input", {
    type: "number", inputmode: whole ? "numeric" : "decimal", step: whole ? "1" : "any",
    min: schema.minimum, max: schema.maximum, value: typeof value === "number" ? String(value) : "", oninput: changed,
  });
  return {
    el: input,
    get: () => (input.value.trim() === "" ? undefined : Number(input.value)),
    focus: () => input.focus(),
  };
}

function yesNo(value, changed) {
  let now = typeof value === "boolean" ? value : undefined;
  const make = (label, v) => h("button", {
    type: "button", class: "sb-secondary sb-toggle", "aria-pressed": String(now === v), onclick: () => {
      now = v;
      yes.setAttribute("aria-pressed", String(now === true));
      no.setAttribute("aria-pressed", String(now === false));
      changed();
    },
  }, label);
  const yes = make("Yes", true);
  const no = make("No", false);
  return { el: h("div", { class: "sb-toggles", role: "group" }, yes, no), get: () => now, focus: () => yes.focus() };
}

function choice(schema, value, changed) {
  const options = choices(schema);
  const at = options.findIndex((o) => JSON.stringify(o.value) === JSON.stringify(value));
  const select = h("select", { onchange: changed },
    at < 0 ? h("option", { value: "", disabled: true, selected: true }, "Choose...") : null,
    options.map((o, i) => h("option", { value: String(i), selected: i === at }, o.label)));
  return {
    el: select,
    get: () => (select.value === "" ? undefined : options[Number(select.value)].value),
    focus: () => select.focus(),
  };
}

function object(schema, value, changed) {
  const given = value && typeof value === "object" && !Array.isArray(value) ? value : {};
  const required = new Set(schema.required || []);
  const fields = Object.entries(schema.properties).map(([name, sub]) =>
    [name, field(sub, name in given ? given[name] : sub.default, changed), sub]);
  return {
    el: h("div", { class: "sb-fields", role: "group" }, fields.map(([name, f, sub]) => labelled(sub.title || name, sub.description, required.has(name), f))),
    get: () => {
      const out = {};
      for (const [name, f] of fields) {
        const v = f.get();
        if (v !== undefined && !(v === "" && !required.has(name))) out[name] = v;    // an empty optional field: not given
      }
      return out;
    },
    focus: () => fields.length && fields[0][1].focus(),
  };
}

function list(schema, value, changed) {
  const rows = [];
  const box = h("div", { class: "sb-rows" });
  const add = (v) => {
    const f = field(schema.items, v, changed);
    name(f, "aria-label", "Item");
    const entry = { f };
    entry.row = h("div", { class: "sb-item" }, f.el, h("button", {
      type: "button", class: "sb-ghost", "aria-label": "Remove", onclick: () => {
        rows.splice(rows.indexOf(entry), 1);
        entry.row.remove();
        changed();
      },
    }, "Remove"));
    rows.push(entry);
    box.append(entry.row);
    return f;
  };
  (Array.isArray(value) ? value : []).forEach((v) => add(v));
  const more = h("button", { type: "button", class: "sb-secondary", onclick: () => { add(schema.items.default).focus(); changed(); } }, "Add");
  return {
    el: h("div", { class: "sb-array", role: "group" }, box, more),
    get: () => rows.map((r) => r.f.get()).filter((v) => v !== undefined),
    focus: () => (rows.length ? rows[0].f.focus() : more.focus()),
  };
}

// Anything the form cannot draw: JSON, typed in.
function json(value, changed) {
  const area = h("textarea", { rows: 4, spellcheck: "false", oninput: changed, value: value === undefined ? "" : JSON.stringify(value, null, 2) });
  return {
    el: area,
    get: () => {
      if (area.value.trim() === "") return undefined;
      try {
        return JSON.parse(area.value);
      } catch {
        return area.value;               // the kernel says what is wrong with it
      }
    },
    focus: () => area.focus(),
  };
}
