"""The script browse runs in a page (through sdk.browser.evaluate) to say what an element is.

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
