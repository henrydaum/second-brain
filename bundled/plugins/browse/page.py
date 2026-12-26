"""The scripts browse runs in a page (through sdk.browser.evaluate): what an element is, and finding what to
read or act on by a CSS selector or among the page's headings, lists and tables.

CONTEXT(ref) describes the element a ref names, the one at a point for [x, y], or the focused one for
"": its role, its text, whether one types into it, and the form it belongs to with that form's fields,
which is what pressing it would send. A field that holds a password or a card number, or a secret the
person typed through enter_secret, shows "(secret)", never its value.
"""

CONTEXT = r"""
(ref) => {
  const el = Array.isArray(ref) ? document.elementFromPoint(ref[0], ref[1])
    : ref ? document.querySelector(`[data-sb-ref="${ref}"]`) : document.activeElement;
  if (!el) return {error: 'gone'};
  const tag = el.tagName.toLowerCase(), type = (el.getAttribute('type') || '').toLowerCase();
  const clean = s => String(s || '').replace(/\s+/g, ' ').trim().slice(0, 100);
  const roles = {a: el.hasAttribute('href') ? 'link' : '', button: 'button', select: 'combobox', textarea: 'textbox',
                 summary: 'button', option: 'option'};
  const inputs = {checkbox: 'checkbox', radio: 'radio', submit: 'button', button: 'button', reset: 'button',
                  image: 'button', range: 'slider', number: 'spinbutton', search: 'searchbox', file: 'button'};
  const role = el.getAttribute('role') || (tag === 'input' ? inputs[type] || 'textbox' : roles[tag] || '');
  const secret = f => f.type === 'password' || f.hasAttribute('data-sb-secret') || /cc-|card|cvc|cvv|iban/i.test(
    `${f.autocomplete || ''} ${f.name || ''} ${f.id || ''}`);
  const label = f => clean(f.labels?.[0]?.innerText || f.getAttribute('aria-label') || f.placeholder || f.name || f.type);
  const text = clean(el.getAttribute('aria-label') || (tag === 'input' ? (['submit', 'button', 'reset'].includes(type)
    ? el.value : label(el)) : el.innerText || el.title || el.alt));
  const form = el.form || el.closest('form');
  const fields = form ? [...form.elements].filter(f => !['hidden', 'submit', 'button', 'reset', 'image'].includes(f.type)
    && f.tagName !== 'BUTTON' && f.tagName !== 'FIELDSET').slice(0, 20).map(f => ({field: label(f),
    value: secret(f) ? '(secret)' : f.type === 'checkbox' || f.type === 'radio' ? (f.checked ? 'chosen' : 'not chosen')
    : clean(f.value).slice(0, 60)})) : [];
  let heading = '', node = el;
  while (node && !heading) {                      // the nearest heading before it: what part of the page it is in
    let s = node;
    while ((s = s.previousElementSibling) && !heading) {
      const h = /^H[1-3]$/.test(s.tagName) ? s : s.querySelector?.('h1, h2, h3');
      if (h) heading = clean(h.innerText);
    }
    node = node.parentElement;
  }
  const out = {role, tag, text, heading, editable: el.isContentEditable || tag === 'textarea' ||
               (tag === 'input' && role === 'textbox' || role === 'searchbox'), sensitive: secret(el)};
  if (el.getAttribute('href')) out.goes_to = clean(el.href);
  if (el.hasAttribute('download')) out.download = true;  // the link saves a file rather than opening a page
  if (form) out.form = {sends_to: clean(form.action), method: (form.getAttribute('method') || 'get').toLowerCase(), fields,
                        person_typed: !!form.querySelector('[data-sb-secret]')};
  return out;
}
"""

# Where an element is, scrolled into view: the centre of it, {x, y}, for a drag to start or end on.
CENTER = r"""
(ref) => {
  const el = document.querySelector(`[data-sb-ref="${ref}"]`);
  if (!el) return {error: 'gone'};
  el.scrollIntoView({block: 'center', inline: 'center', behavior: 'instant'});
  const r = el.getBoundingClientRect();
  return r.width < 1 || r.height < 1 ? {error: 'hidden'} : {x: r.left + r.width / 2, y: r.top + r.height / 2};
}
"""

# The ref (the browser's data-sb-ref) of the element a CSS selector names: {ref}, {ref: ""} when it is not
# one the snapshot lists (not something to click or type into), {error} when nothing matches or the selector
# is not one.
CSS_REF = r"""
(selector) => {
  let el;
  try { el = document.querySelector(selector); } catch (e) { return {error: 'not a CSS selector'}; }
  if (!el) return {error: 'nothing on the page matches it'};
  return {ref: el.getAttribute('data-sb-ref') || ''};
}
"""

# The text of the element a CSS selector names, as a person reads it; null when nothing matches.
CSS_TEXT = r"""
(selector) => {
  let el;
  try { el = document.querySelector(selector); } catch (e) { return null; }
  return el ? el.innerText : null;
}
"""

# What there is to read on a page besides its controls, for read() in words: headings (each standing for its
# section, up to the next heading as high), lists, tables, quotes and code, in view or not, up to `max`.
# Each is marked data-sb-block ("b3") and comes with the start of its text.
BLOCKS = r"""
(max) => {
  const clean = s => String(s || '').replace(/\s+/g, ' ').trim();
  const out = [];
  for (const el of document.querySelectorAll('h1, h2, h3, h4, h5, h6, ul, ol, dl, table, blockquote, pre')) {
    if (out.length >= max) break;
    if (el.closest('nav, header, footer') || (el.matches('ul, ol') && el.parentElement?.closest('ul, ol'))) continue;
    const text = clean(el.innerText);
    if (!text) continue;
    let id = el.getAttribute('data-sb-block');
    if (!id) { id = 'b' + (window.__sbBlock = (window.__sbBlock || 0) + 1); el.setAttribute('data-sb-block', id); }
    const what = /^H\d$/.test(el.tagName) ? `the section under the heading "${text.slice(0, 80)}"`
      : {UL: 'a list', OL: 'a numbered list', DL: 'a list of terms', TABLE: 'a table', BLOCKQUOTE: 'a quote', PRE: 'code'}[el.tagName]
        + `: ${text.slice(0, 100)}`;
    out.push({ref: id, what});
  }
  return out;
}
"""

# The text of a block BLOCKS marked: a heading's is the heading and what follows it up to the next heading
# as high or higher. A heading may sit in a wrapper of its own beside a short link (Wikipedia's [edit]): what follows
# the wrapper is its section. null when it is gone.
BLOCK_TEXT = r"""
(id) => {
  const el = document.querySelector(`[data-sb-block="${id}"]`);
  if (!el) return null;
  if (!/^H\d$/.test(el.tagName)) return el.innerText;
  let head = el;
  while (head.parentElement && head.parentElement !== document.body
    && head.parentElement.innerText.trim().length <= el.innerText.trim().length + 20) head = head.parentElement;
  const level = +el.tagName[1], parts = [head.innerText];
  for (let s = head.nextElementSibling; s; s = s.nextElementSibling) {
    if (/^H\d$/.test(s.tagName) && +s.tagName[1] <= level) break;
    if (s.querySelector && [...s.querySelectorAll('h1, h2, h3, h4, h5, h6')].some(h => +h.tagName[1] <= level)) break;
    parts.push(s.innerText);
  }
  return parts.join('\n');
}
"""
