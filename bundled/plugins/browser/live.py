"""The person's side of a tab: what they do on the browser page turned into the DevTools input events the browser
takes, and what the page is told back about the tab (STATE). Pure: plugin.py sends what these build.

What the page sends (pages/index/app.js), in batches (watch_said's {t: "input", events}), in order:
    {t: "move", x, y, b}                 the pointer moved; x and y are fractions of the picture, b the buttons held
    {t: "down" | "up", x, y, button, n, b, m}   a button pressed or let go; n counts the clicks (2 for a double)
    {t: "wheel", x, y, dx, dy}           scrolled, in CSS pixels
    {t: "key", up, key, code, kc, text, loc, rep, m, p}   a key; m the modifiers (1 Alt, 2 Ctrl, 4 Meta, 8 Shift), p
                                         when it was held with the person's own shortcut key (Ctrl, or Cmd on a Mac)
    {t: "text", text}                    text typed by a phone's keyboard or an input method, or pasted
    {t: "go", to}                        back (-1), forward (1), or reload (0)
    {t: "open", text}                    what the person typed in the address line (address())
"""

import re
import urllib.parse

BUTTONS = ("left", "middle", "right")

# The browser on a Mac does a key's editing (delete a character, select all) through the system, which DevTools'
# key events never reach, so the command goes with the key (as Playwright does). The rest of the platforms need none.
MAC_COMMANDS = {
    "Backspace": "deleteBackward", "Delete": "deleteForward", "Enter": "insertNewline", "Tab": "insertTab",
    "Alt+Backspace": "deleteWordBackward", "Meta+Backspace": "deleteToBeginningOfLine",
    "ArrowLeft": "moveLeft", "ArrowRight": "moveRight", "ArrowUp": "moveUp", "ArrowDown": "moveDown",
    "Shift+ArrowLeft": "moveLeftAndModifySelection", "Shift+ArrowRight": "moveRightAndModifySelection",
    "Shift+ArrowUp": "moveUpAndModifySelection", "Shift+ArrowDown": "moveDownAndModifySelection",
    "Alt+ArrowLeft": "moveWordLeft", "Alt+ArrowRight": "moveWordRight",
    "Meta+ArrowLeft": "moveToBeginningOfLine", "Meta+ArrowRight": "moveToEndOfLine",
    "Meta+ArrowUp": "moveToBeginningOfDocument", "Meta+ArrowDown": "moveToEndOfDocument",
    "Home": "scrollToBeginningOfDocument", "End": "scrollToEndOfDocument",
    "Meta+KeyA": "selectAll", "Meta+KeyC": "copy", "Meta+KeyX": "cut", "Meta+KeyV": "paste",
    "Meta+KeyZ": "undo", "Shift+Meta+KeyZ": "redo",
}

# After the person acts, or when the page asks (look): what the pointer is over (for the cursor), whether a field has the focus (a phone keeps its keyboard
# up only then), and what is selected (for the person's own Ctrl+C). A password field's selection is never read. With
# fields, where the text fields in view are, as fractions of the view ([left, top, right, bottom]): a phone raises its
# keyboard only in the tap itself, before any answer could come, so it looks there. With menu, a right click since the
# last look: whether the site showed a menu of its own (prevented), and the link it was on (the page's own menu shows
# when the site's did not). Its listener is set by the first look on a page, so a right click before any is unheard.
STATE = """(([x, y, want]) => {
  if (!window.__sbMenu) {
    Object.defineProperty(window, '__sbMenu', {value: {n: 0}});
    addEventListener('contextmenu', (e) => {
      const m = window.__sbMenu, a = e.target.closest && e.target.closest('a[href]');
      Object.assign(m, {n: m.n + 1, prevented: e.defaultPrevented, link: a ? a.href : ''});
    });
  }
  const m = window.__sbMenu, menu = m.n ? {prevented: m.prevented, link: m.link} : null;
  m.n = 0;
  let cursor = 'default';
  const at = x == null ? null : document.elementFromPoint(x, y);
  if (at) {
    const own = getComputedStyle(at).cursor;
    if (own && own !== 'auto') cursor = own;
    else if (at.closest('a[href],button,summary,label,select')) cursor = 'pointer';
    else if (at.closest('textarea,[contenteditable=""],[contenteditable="true"]')
             || (at.closest('input') && !/^(button|submit|reset|checkbox|radio|file|image|range|color)$/i
                 .test(at.closest('input').type))) cursor = 'text';
  }
  const a = document.activeElement;
  const field = !!a && (a.tagName === 'TEXTAREA' || (a.tagName === 'INPUT'
    && !/^(button|submit|reset|checkbox|radio|file|image|range|color)$/i.test(a.type)));
  let selection = '';
  if (field && a.type !== 'password') {
    try { selection = a.value.substring(a.selectionStart, a.selectionEnd); } catch (e) {}
  } else if (!field) selection = String(getSelection() || '');
  const fields = [];
  if (want) {
    const w = innerWidth, h = innerHeight;
    for (const el of document.querySelectorAll('input,textarea,[contenteditable=""],[contenteditable="true"]')) {
      if (el.disabled || el.readOnly || (el.tagName === 'INPUT'
          && /^(hidden|button|submit|reset|checkbox|radio|file|image|range|color)$/i.test(el.type))) continue;
      const r = el.getBoundingClientRect();
      if (r.width < 1 || r.height < 1 || r.bottom < 0 || r.right < 0 || r.top > h || r.left > w) continue;
      fields.push([r.left / w, r.top / h, r.right / w, r.bottom / h]);
      if (fields.length >= 300) break;
    }
  }
  return {cursor: /^[a-z-]+$/.test(cursor) ? cursor : 'default', selection: selection.slice(0, 100000),
          editable: !!a && (field || a.isContentEditable || a.tagName === 'IFRAME'), ...(want ? {fields} : {}),
          ...(menu ? {menu} : {})};
})"""


def address(text) -> str | None:
    """What the person typed in the address line, as a browser reads it: an address (https:// added, or http:// for
    this computer's own), or words to search for (no dot, or a space). None for anything but http and https: a
    file: address would read the disk past the kernel's rules."""
    text = str(text or "").strip()[:4000]
    if not text:
        return None
    if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", text):
        return text if urllib.parse.urlsplit(text).scheme.lower() in ("http", "https") else None
    if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:(?!\d)\S*$", text):
        return None                        # javascript:, mailto:, about: and their kind (a port is a digit)
    host = re.split(r"[/?#]", text, maxsplit=1)[0]
    if re.search(r"\s", text) or not ("." in host or re.match(r"^localhost(:\d+)?$", host, re.I)):
        return "https://duckduckgo.com/?q=" + urllib.parse.quote_plus(text)
    own = re.match(r"^(localhost|127\.\d+\.\d+\.\d+|\[::1\])(:\d+)?$", host, re.I)
    return ("http://" if own else "https://") + text


def mouse(ev: dict, size: tuple) -> dict:
    """A pointer event as Input.dispatchMouseEvent takes it, at the point in the page's own CSS pixels."""
    w, h = size
    x, y = _fraction(ev.get("x")) * w, _fraction(ev.get("y")) * h
    kind = ev.get("t")
    out = {"x": x, "y": y, "modifiers": _int(ev.get("m")), "buttons": _int(ev.get("b"))}
    if kind == "move":                     # the button held goes too, or a drag selects nothing (as Puppeteer sends it)
        held = out["buttons"]
        out.update(type="mouseMoved", button="left" if held & 1 else "right" if held & 2 else "middle" if held & 4 else "none")
    elif kind == "wheel":
        out.update(type="mouseWheel", button="none", deltaX=_number(ev.get("dx")), deltaY=_number(ev.get("dy")))
    else:
        button = ev.get("button") if ev.get("button") in BUTTONS else "left"
        out.update(type="mousePressed" if kind == "down" else "mouseReleased", button=button,
                   clickCount=max(1, min(3, _int(ev.get("n")) or 1)))
    return out


def key(ev: dict, mac: bool) -> dict:
    """A key as Input.dispatchKeyEvent takes it. The person's own shortcut key becomes this computer's: Cmd+C on
    their Mac is Ctrl+C to a browser on Windows, and the other way round."""
    mods = _int(ev.get("m")) & 15
    if ev.get("p"):
        mods = (mods & ~6) | (4 if mac else 2)
    name, code = str(ev.get("key") or "")[:40], str(ev.get("code") or "")[:40]
    vk = _int(ev.get("kc"))
    out = {"key": name, "code": code, "windowsVirtualKeyCode": vk, "nativeVirtualKeyCode": vk, "modifiers": mods,
           "autoRepeat": bool(ev.get("rep")), "location": _int(ev.get("loc")), "isKeypad": _int(ev.get("loc")) == 3}
    text = str(ev.get("text") or "")[:8]
    if ev.get("up"):
        out["type"] = "keyUp"
    elif text:                                # the page sends text only for a key that types (AltGr's too)
        out.update(type="keyDown", text=text, unmodifiedText=text)
    else:
        out["type"] = "rawKeyDown"
    if mac and out["type"] != "keyUp":
        held = "".join(f"{n}+" for bit, n in ((8, "Shift"), (2, "Control"), (1, "Alt"), (4, "Meta")) if mods & bit)
        command = MAC_COMMANDS.get(held + (code if code.startswith("Key") else name))
        if command:
            out["commands"] = [command]
    return out


def _fraction(v) -> float:
    return min(1.0, max(0.0, _number(v)))


def _number(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def _int(v) -> int:
    try:
        return int(v)
    except (TypeError, ValueError):
        return 0
