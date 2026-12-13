"""The scripts the browser plugin runs in a page. Each is a function of one argument, called as
(script)(argument) with Runtime.evaluate. Elements are found by the data-sb-ref attribute the
snapshot gives them ("e12"), which stays on an element for as long as the page keeps it."""

# Lists what a person could click or type into: role, name, value, and whether it is in view.
# Up to `max` elements, those in view first; a field for a password, a card or a one-time code is
# marked sensitive and its value is never read.
SNAPSHOT = r"""
(max) => {
  const sel = 'a[href],button,input,select,textarea,summary,[role=button],[role=link],[role=checkbox],' +
    '[role=radio],[role=tab],[role=menuitem],[role=option],[role=switch],[role=combobox],[role=textbox],' +
    '[role=searchbox],[contenteditable=""],[contenteditable=true],[onclick]';
  window.__sbNext = window.__sbNext || 1;
  const vw = innerWidth, vh = innerHeight;
  const clean = s => (s || '').replace(/\s+/g, ' ').trim();
  const cut = (s, n) => s.length > n ? s.slice(0, n - 3) + '...' : s;
  const sensitive = el => {
    const t = (el.type || '').toLowerCase(), ac = (el.getAttribute('autocomplete') || '').toLowerCase();
    const n = ((el.name || '') + ' ' + (el.id || '')).toLowerCase();
    return t === 'password' || el.hasAttribute('data-sb-secret')     // a field browse had the person type a secret into
      || /cc-|one-time-code|password/.test(ac) || /card.?num|cvv|cvc|security.?code|\bssn\b|\botp\b/.test(n);
  };
  const role = el => {
    const r = el.getAttribute('role'); if (r) return r;
    const tag = el.tagName.toLowerCase();
    if (tag === 'a') return 'link';
    if (tag === 'button' || tag === 'summary') return 'button';
    if (tag === 'select') return 'select';
    if (tag === 'textarea') return 'textbox';
    if (tag === 'input') {
      const t = (el.type || 'text').toLowerCase();
      if (['submit', 'button', 'reset', 'image'].includes(t)) return 'button';
      if (t === 'checkbox' || t === 'radio') return t;
      if (t === 'search') return 'searchbox';
      return 'textbox';
    }
    return el.isContentEditable ? 'textbox' : 'clickable';
  };
  const name = el => {
    let t = el.getAttribute('aria-label') || '';
    const by = el.getAttribute('aria-labelledby');
    if (!t && by) t = by.split(/\s+/).map(id => (document.getElementById(id) || {}).innerText || '').join(' ');
    if (!t && el.labels && el.labels.length) t = [...el.labels].map(l => l.innerText).join(' ');
    if (!t && el.tagName === 'INPUT' && ['submit', 'button', 'reset'].includes(el.type)) t = el.value;
    if (!t) t = el.getAttribute('placeholder') || '';
    if (!t && !['INPUT', 'SELECT', 'TEXTAREA'].includes(el.tagName)) t = el.innerText;
    if (!t) t = el.getAttribute('alt') || el.getAttribute('title') || ((el.querySelector && el.querySelector('img[alt]')) || {}).alt || '';
    if (!t) t = el.getAttribute('name') || '';
    return cut(clean(t), 80);
  };
  const items = [];
  for (const el of document.querySelectorAll(sel)) {
    if (el.type === 'hidden') continue;
    const r = el.getBoundingClientRect();
    if (r.width < 1 || r.height < 1) continue;
    const st = getComputedStyle(el);
    if (st.visibility === 'hidden' || st.display === 'none') continue;
    let ref = el.getAttribute('data-sb-ref');
    if (!ref) { ref = 'e' + window.__sbNext++; el.setAttribute('data-sb-ref', ref); }
    const it = {ref, role: role(el), name: name(el), inView: r.bottom > 0 && r.top < vh && r.right > 0 && r.left < vw};
    if (sensitive(el)) it.sensitive = true;
    if (el.disabled) it.disabled = true;
    if (it.role === 'checkbox' || it.role === 'radio') it.checked = !!el.checked;
    else if (it.role === 'select' && el.options) {
      it.value = cut(clean((el.options[el.selectedIndex] || {}).text), 60);
      it.options = [...el.options].slice(0, 15).map(o => cut(clean(o.text), 40));
      if (el.options.length > 15) it.options.push('...');
    } else if (['textbox', 'searchbox', 'combobox'].includes(it.role)) {
      const v = el.isContentEditable ? el.innerText : el.value;
      if (v) it.value = it.sensitive ? '(secret)' : cut(clean(v), 60);
    }
    if (it.role === 'link') {
      try { const u = new URL(el.href, location.href); it.to = u.host === location.host ? u.pathname + u.search : u.host + u.pathname; }
      catch (e) {}
      if (it.to) it.to = cut(it.to, 60);
    }
    items.push(it);
  }
  const shown = items.filter(i => i.inView).concat(items.filter(i => !i.inView)).slice(0, max);
  const body = document.body ? document.body.innerText : '';
  return {title: document.title, url: location.href, items: shown, more: items.length - shown.length,
          text: body.slice(0, 1500), textLength: body.length,
          scroll: {y: Math.round(scrollY), height: document.documentElement.scrollHeight, view: vh}};
}
"""

# Where to click an element: it is scrolled into view, and its centre is checked for something
# covering it (a pop-up, a cookie banner), which a real click would hit instead.
POINT = r"""
(ref) => {
  const el = document.querySelector(`[data-sb-ref="${ref}"]`);
  if (!el) return {error: 'gone'};
  el.scrollIntoView({block: 'center', inline: 'center', behavior: 'instant'});
  const r = el.getBoundingClientRect();
  if (r.width < 1 || r.height < 1) return {error: 'hidden'};
  const x = r.left + r.width / 2, y = r.top + r.height / 2;
  const top = document.elementFromPoint(x, y);
  const ok = !!top && (top === el || el.contains(top) || top.contains(el) || (top.control === el));
  const what = top && !ok ? (top.tagName.toLowerCase() + (top.id ? '#' + top.id : '') + ' "' +
    (top.innerText || '').replace(/\s+/g, ' ').trim().slice(0, 60) + '"') : '';
  return {x, y, ok, cover: what};
}
"""

# Focus a field and select what is in it, so typed text replaces it.
FOCUS = r"""
(ref) => {
  const el = document.querySelector(`[data-sb-ref="${ref}"]`);
  if (!el) return {error: 'gone'};
  el.scrollIntoView({block: 'center', behavior: 'instant'});
  el.focus();
  if (el.isContentEditable) getSelection().selectAllChildren(el);
  else if (typeof el.select === 'function' && el.tagName !== 'SELECT') el.select();
  const t = (el.type || '').toLowerCase();
  const typable = el.isContentEditable || el.tagName === 'TEXTAREA' ||
    (el.tagName === 'INPUT' && !['checkbox', 'radio', 'submit', 'button', 'reset', 'image', 'file'].includes(t));
  return {focused: document.activeElement === el || el.contains(document.activeElement), typable,
          picker: el.tagName === 'INPUT' &&
            ['date', 'time', 'datetime-local', 'month', 'week', 'color'].includes(t) ? t : ''};
}
"""

# A field that takes its value from a picker rather than from keys (a date, a time, a color): typing into it
# sets nothing in Chrome, so its value is set, with the events a person's choice would fire. The browser
# drops a value in the wrong form, which is reported with the form it wants.
SET_VALUE = r"""
([ref, value]) => {
  const el = document.querySelector(`[data-sb-ref="${ref}"]`);
  if (!el) return {error: 'gone'};
  const set = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set;
  set.call(el, value);                     // past a framework's own setter (React), as a person's input is
  el.dispatchEvent(new Event('input', {bubbles: true}));
  el.dispatchEvent(new Event('change', {bubbles: true}));
  return {value: el.value};
}
"""

# Choose an option of a <select> by its text or value.
SELECT = r"""
([ref, want]) => {
  const el = document.querySelector(`[data-sb-ref="${ref}"]`);
  if (!el) return {error: 'gone'};
  if (el.tagName !== 'SELECT') return {error: 'not a list to choose from'};
  const w = want.trim().toLowerCase(), opts = [...el.options];
  const opt = opts.find(o => o.value.toLowerCase() === w || o.text.trim().toLowerCase() === w) ||
              opts.find(o => o.text.toLowerCase().includes(w));
  if (!opt) return {error: 'no such option', options: opts.slice(0, 30).map(o => o.text.trim())};
  el.value = opt.value;
  el.dispatchEvent(new Event('input', {bubbles: true}));
  el.dispatchEvent(new Event('change', {bubbles: true}));
  return {chosen: opt.text.trim()};
}
"""

# Focus an element, so that a key pressed goes to it.
FOCUS_ONLY = r"""
(ref) => {
  const el = document.querySelector(`[data-sb-ref="${ref}"]`);
  if (!el) return {error: 'gone'};
  el.focus();
  return {};
}
"""

# The text of the page (ref "body") or of one element, as a person would read it; null if it is gone.
FILE_INPUT = r"""
(ref) => {
  const el = document.querySelector(`[data-sb-ref="${ref}"]`);
  if (!el) return null;
  if (el.matches('input[type=file]')) return el;
  const near = el.querySelector('input[type=file]') || el.closest('form, label')?.querySelector('input[type=file]');
  if (near) return near;
  const all = document.querySelectorAll('input[type=file]');
  return all.length === 1 ? all[0] : null;
}
"""

TEXT = r"""
(ref) => {
  const el = ref === 'body' ? document.body : document.querySelector(`[data-sb-ref="${ref}"]`);
  return el ? el.innerText : null;
}
"""
