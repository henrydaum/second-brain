"""The browser: a headless Chrome, Edge, Chromium or Brave, driven through the SDK.

The plugin starts the browser the person already has (or the one the browser_path setting names)
with its own profile in the plugin's storage, and drives it over the DevTools protocol through
sdk.net.websocket. The low_memory setting starts it in about half the memory, for a capped container. One thread of the plugin (the pump) reads everything the browser says.

The SDK follows Playwright's Page: new_page, goto, go_back, go_forward, reload, click, hover, fill,
press, select_option, set_input_files, mouse_wheel, mouse_click, mouse_drag, set_viewport_size, evaluate, inner_text, title, url,
screenshot, close, each with the tab first. A tab
from new_page closes when the last handle to it is let go; page(name) opens a named one instead,
which any script reaches by its name and which stays open until close(), and pages() lists them. A selector
is a ref from snapshot() ("e12", or Playwright's "aria-ref=e12"), and "body" for the whole page where
Playwright would take any selector. As in Playwright, goto and go_back wait for the page's load
event, and an action returns at once: waiting for what it leads to is the caller's.

This is the bottom layer. Scripts and the agent use sdk.browse (the browse plugin), which judges an
action before it happens and asks the person when it matters. The acting methods here (click, fill,
press Enter or Space, evaluate, mouse_click, mouse_drag, set_input_files) are free only to browse and to the
person: anyone else calling them directly is asked by their policies, since nothing judges them. Going to a new site by an address (goto) asks the
person, once per site and tab, as reaching a site with sdk.net.http does. What a page sends is not
judged (KI-177). Its visits to this computer carry a cookie
(AGENT_COOKIE) by which Second Brain's own front end knows an agent's browser from the person.

The person sees and uses the same tabs on the browser page (pages/index, at /browser?tab=<name>), at the same time
as the agent, and the chat shows one in a small card. Each of those is a view (watch, through http's sb.socket) of
the tab as H.264 video. The browser films it itself: a small extension of the plugin's (stream/, loaded over DevTools
as the browser starts) captures the tab once, at the pixels it is drawn at (picture_sharpness), and encodes it for each
view at that view's own size and pace, so a slow phone never slows a computer. A view gets no more video while it is
behind, and a key frame once it caught up. The last view to close takes the tab's capture with it.
The view in use sets the tab's size; the others show it scaled. Their clicks and keys (watch_said, live.py) are the
person's own hands, never judged. There is no taking over and giving back: the agent is told at its next look that
the person used the tab, and a hand-over is a question in the chat.
"""

import base64
import hashlib
import json
import math
import re
import time
import urllib.parse
from threading import Condition, Event, RLock

from kernel import Plugin, capability, handle, policy, when_closed

from . import live
from .page import FILE_INPUT, FOCUS, FOCUS_ONLY, POINT, SELECT, SET_VALUE, SNAPSHOT, TEXT

BROWSERS = {
    "win32": [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
              r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
              r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
              r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
              r"C:\Program Files\BraveSoftware\Brave-Browser\Application\brave.exe",
              r"C:\Program Files\Chromium\Application\chrome.exe"],
    "darwin": ["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
               "/Applications/Chromium.app/Contents/MacOS/Chromium",
               "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
               "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser"],
    "linux": ["/usr/bin/google-chrome", "/usr/bin/google-chrome-stable", "/usr/bin/chromium",
              "/usr/bin/chromium-browser", "/snap/bin/chromium", "/usr/bin/microsoft-edge",
              "/usr/bin/brave-browser"],
}
FLAGS = ["--headless=new", "--no-first-run", "--no-default-browser-check",
         "--window-size=1280,900", "--password-store=basic", "--use-mock-keychain",
         "--mute-audio",                          # a page's sounds (a game, a video) never reach the speakers
         # Each tab has a window of its own, never on a screen: macOS counts such a window as covered, and the browser
         # would stop drawing a covered or background page, so the person's picture of it froze (Puppeteer's and
         # Playwright's defaults too).
         "--disable-backgrounding-occluded-windows", "--disable-renderer-backgrounding",
         "--disable-background-timer-throttling",
         "--disable-features=WebUIOmniboxPopup",  # each tab's window would hold an address bar's popup: 20 MB each
         # Lets DevTools load the stream extension (Extensions.loadUnpacked), as Chrome no longer takes
         # --load-extension: nothing new, since whoever holds the DevTools connection drives the whole browser anyway.
         "--enable-unsafe-extension-debugging"]
MIDDLE = (640, 450)                       # of the window above
# How many device pixels each CSS pixel of a tab is drawn with (the picture_sharpness setting), and so how many the
# tab is filmed at. The tab's own devicePixelRatio is set apart, from the view in use (_fit): only this flag makes the
# picture itself sharper. At 2 a dense screen (Retina, a phone, Windows at 200%) gets four times the pixels to encode
# and send: as JPEG pictures that stuttered (measured 2026-12-17, Chrome 159 on Windows, 1280 by 900 CSS pixels
# scrolling: 66 a second with a fifth of the gaps over 25 ms, against 100 and none at 1). 2 also costs 75 MB more for a
# busy page (2026-12-15).
SHARP = "--force-device-scale-factor="
# The low_memory setting's flags. Measured on Windows 11 with Chrome, 2026-12-11 (private memory, 10 s after the
# load): a blank page 350 MB to 195, a Wikipedia article 490 to 325, BBC News 1,270 MB in 39 processes to 475 in 10.
# Most comes from one renderer for every site (no site isolation) and no GPU process.
LOW_MEMORY = ["--renderer-process-limit=1", "--disable-site-isolation-trials",
              "--disable-features=site-per-process,IsolateOrigins,Translate,OptimizationHints,MediaRouter,"
              "WebUIOmniboxPopup",                 # Chrome reads only the last --disable-features: FLAGS' again
              "--disable-gpu", "--disable-background-networking", "--disable-component-update",   # no --disable-extensions:
                                                                                                    # it would refuse stream/
              "--disable-dev-shm-usage", "--js-flags=--max-old-space-size=256"]
LOAD_TIMEOUT = 30       # seconds goto and go_back wait for the load event (Playwright's default)
MOST_NOTES = 20         # what happened on a tab, kept until the next snapshot
# What a private tab shows when its sign-in comes back (sign_in's back), in place of the page it was sent to.
BACK_PAGE = ("<!doctype html><title>Signed in</title><body style=\"font:16px system-ui;margin:2rem;color:#555\">"
             "Back from signing in. Second Brain is finishing it, and this closes by itself.</body>").encode()
NEW_TAB = "https://www.google.com/"      # where the person's + on the browser page opens a tab
STREAM = "stream"       # the folder of the extension that films tabs (stream/offscreen.js says how)
FILMING_TIMEOUT = 10    # seconds the extension may take to get a tab's capture
BEHIND = 8              # pieces of video sent to a view and not yet decoded there before it gets no more: once it caught
                        # up it gets a key frame, as a decoder needs after a gap (8 is about 130 ms at 60 a second)
STILL = 3               # seconds with nothing to send before a view is told {"t": "still"}, so it knows it is live
MAX_ELEMENTS = 250
# The site's icon, for the browser page's tab strip, read in the tab once it has loaded: the one its <link rel="icon">
# names, else /favicon.ico, as a data: address (the page may show no other). '' when it has none, or it is too big.
ICON = """async () => {
  const link = document.querySelector('link[rel~="icon" i]');
  const href = link ? link.href : location.origin + "/favicon.ico";
  if (!/^https?:/.test(location.href) || !/^(https?|data):/.test(href)) return "";
  try {
    const got = await fetch(href, { credentials: "include" });
    const blob = got.ok ? await got.blob() : null;
    if (!blob || !blob.type.startsWith("image/") || blob.size > 32768) return "";
    return await new Promise((done) => { const r = new FileReader(); r.onload = () => done(r.result); r.onerror = () => done(""); r.readAsDataURL(blob); });
  } catch { return ""; }
}"""
HINTS = ("navigator.userAgentData ? navigator.userAgentData.getHighEntropyValues(['architecture', 'bitness', 'model', "
         "'platformVersion', 'fullVersionList', 'wow64', 'formFactors']) : null")   # see _hints
REF = re.compile(r"^(?:aria-ref=)?(e\d+)$")
AGENT_COOKIE = "second_brain_agent"     # on every visit to this computer: Second Brain's front end (the http plugin)
                                        # knows an agent's browser by it, and does not let it act as the person
KEYS = {"enter": ("Enter", 13, "\r"), "tab": ("Tab", 9, ""), "escape": ("Escape", 27, ""),
        "backspace": ("Backspace", 8, ""), "delete": ("Delete", 46, ""), "space": ("Space", 32, " "),
        "arrowup": ("ArrowUp", 38, ""), "arrowdown": ("ArrowDown", 40, ""), "arrowleft": ("ArrowLeft", 37, ""),
        "arrowright": ("ArrowRight", 39, ""), "pageup": ("PageUp", 33, ""), "pagedown": ("PageDown", 34, ""),
        "home": ("Home", 36, ""), "end": ("End", 35, "")}
# The form a picker field's value takes, for when the browser drops one in another form.
PICKER_FORMS = {"date": "YYYY-MM-DD", "time": "HH:MM (24 hours)", "datetime-local": "YYYY-MM-DDTHH:MM",
                "month": "YYYY-MM", "week": "YYYY-Www", "color": "#rrggbb"}
KEY_NAMES = {"esc": "escape", "return": "enter", "up": "arrowup", "down": "arrowdown", "left": "arrowleft",
             "right": "arrowright", " ": "space"}


class Tab:
    """One page the plugin drives: its target in the browser, and the sessions that belong to it (the
    page, its frames and workers, a pop-up it opened)."""

    def __init__(self, key: str, name: str = "", orphans: list | None = None):
        self.key = key
        self.name = name               # a named tab stays open until close(); one without a name goes with its handles
        self.orphans = orphans         # the plugin's list of tabs to close at its next call
        self.target = ""
        self.session = ""
        self.url, self.title = "about:blank", ""
        self.loading = set()           # frames loading
        self.navigations = 0           # how many times its page went somewhere (to tell go_back worked)
        self.notes = []                # what happened, for the next snapshot
        self.visits = set()            # the sites the person let it go to by address
        self.elements = {}             # the last snapshot's elements by ref
        self.middle = MIDDLE           # where the mouse wheel turns: the middle of the view
        self.lock = RLock()            # one action at a time
        self.closed = False
        self.size = None               # the CSS pixels it shows (width, height): from _fit, set_viewport_size or _size
        self.fitted = None             # (width, height, density) the view in use last made it (_fit)
        self.told = False              # the agent was told the person used it, and has not looked since
        self.context = ""              # a private tab's own browser context (sign_in), thrown away when it closes
        self.titled = ""               # the address its title was read at (tabs_open)
        self.icon = ""                 # its site's icon, a data: address, read with its title (tabs_open)
        self.back = ""                 # a sign-in tab's way back (sign_in): an address it is caught going to
        self.returned = ""             # the address it was caught going to, for came_back
        self.window = 0                # its browser window: the stream extension knows it by this (_filmed)
        self.tab_target = ""           # its own target of the type "tab", which the extension's action runs on
        self.filmed = None             # (CSS width, height, pixel width, height) it is filmed at, while a view watches
        self.doc = ""                  # the session of the offscreen document that films it (its profile's own)

    def close(self):
        """The kernel calls this when the last handle to the tab is let go. It has no SDK to close the tab
        with here, so the plugin closes it at its next call."""
        if not self.name and self.orphans is not None:
            self.orphans.append(self)


class View:
    """One window onto a tab (the browser page, the chat's card) on one device, for as long as its socket is open
    (watch): an encoder of its own in the stream extension, on the tab's one capture."""

    def __init__(self, socket, tab, fps):
        self.socket, self.tab = socket, tab
        self.fps = max(1.0, min(60.0, float(fps or 60)))
        self.want = None               # (width, height) in device pixels its video should fit: from its hello
        self.filming = None            # (want, tab.filmed) its encoder was made for: only watch's thread sets it
        self.failed = None             # (want, tab.size) filming it failed at: not tried again until either changes
        self.pieces = []               # (head, base64 bytes or None) from its encoder, not yet sent
        self.n = 0                     # pieces of video sent
        self.drawn = 0                 # the last one it said it decoded
        self.skipping = False          # it fell behind: its video is dropped until it caught up and a key frame comes
        self.asked = False             # that key frame was asked for
        self.out = []                  # what it is told besides video ("stale", "unable")
        self.look = None               # [x, y, fields]: the state to read for it at watch's next turn (live.STATE)
        self.gone = False              # its socket closed


class Browser(Plugin):
    name = "browser"
    description = "A headless web browser that plugins and scripts can drive."
    storage = True
    settings = {
        "browser_path": {"type": "string", "format": "file", "default": "",
                         "description": "The Chrome, Edge, Chromium or Brave program to run. Leave empty to use the "
                                        "first one found in the usual places."},
        "low_memory": {"type": "boolean", "default": False,
                       "description": "Run the browser in about half the memory, for a computer or container with "
                                      "little to spare. Sites then share one process, which weakens the wall "
                                      "between them, and pages that need a graphics card (3D games, some maps) may "
                                      "not work. Takes effect the next time the browser starts."},
        "picture_sharpness": {"type": "number", "minimum": 1, "maximum": 2, "default": 1,
                              "description": "How sharp the pictures of a tab are on a dense screen (a phone, a Mac, "
                                             "Windows scaled to 150% or more), from 1 to 2. 1 is the smoothest, with "
                                             "softer text. 2 is the sharpest, and films four times the pixels, which "
                                             "costs this computer more. A plain screen looks the same at any. Takes effect "
                                             "the next time the browser starts."},
    }

    def on_load(self, sdk):
        self.cond = Condition()
        self.starting = RLock()
        self.ready = Event()
        self.ws = None
        self.proc = None
        self.problem = ""
        self.agent = ""
        self.hints = {}                     # the browser's own client hints, sent with self.agent (_hints)
        self.next_id = 0
        self.waiting = {}              # command id -> [Event, reply]
        self.tabs = {}                 # key -> Tab
        self.by_session = {}           # session id -> Tab
        self.by_target = {}            # target id -> Tab
        self.unclaimed = {}            # target id -> session id, for a page attached before it was claimed
        self.orphans = []              # tabs without a name whose handles were all let go: closed at the next call
        self.count = 0
        self.latest = None             # the tab last gone to or looked at: what the browser page shows by default
        self.views = {}                # a view's socket -> View (watch)
        self.sharp = 1.0               # picture_sharpness, as the browser running was started with
        self.streamer = ""             # the stream extension's id, once the browser loaded it ("" if it would not:
        self.unstreamable = ""         # why, which a view is told)
        self.docs = set()              # the sessions of its offscreen documents, one a profile (stream/offscreen.js)
        self.doc_targets = set()       # their targets, attached or being attached
        self.offered = {}              # window -> the document whose action got its tab's capture, not yet taken
        self.refused = {}              # window -> why its action got none
        self.capturing = RLock()       # one tab's capture made at a time: an action and its answer are paired by it

    def on_unload(self, sdk):
        if self.ws:
            self._post(sdk, "Browser.close")
        if self.proc:
            try:
                sdk.proc.stop(self.proc)
            except sdk.Failed:
                pass

    # --- the SDK: for plugins and scripts ---------------------------------------------------

    @capability("browser", label="open a page in the browser")
    def new_page(self, sdk):
        """Open a new, empty tab (Playwright's browser.new_page). Returns a handle for the other methods.
        It closes when the last handle to it is let go: when every script holding it has ended, or with
        close()."""
        with self.cond:
            self.count += 1
            key = f"h{self.count}"
        return handle(self._tab(sdk, key))

    @capability("browser", label="open a page in the browser")
    def page(self, sdk, name: str):
        """The tab called name, opened (empty) if it is not open. Any script reaches it by its name, so
        one script can go somewhere and the next carry on there, and it stays open until close(). The
        sites it was let go to stay allowed in it."""
        name = str(name or "").strip()
        if not name:
            raise sdk.Failed("give the tab a name, e.g. page(\"shop\")", "invalid_argument")
        return handle(self._tab(sdk, "n:" + name, name))

    @capability("browser", label="open a sign-in page in the browser")
    def sign_in(self, sdk, url: str, name: str, back: str = "") -> None:
        """Open an address for the person to sign in on, in the tab of that name, and wait for it to load. The tab
        is private: a profile of its own, empty and forgotten when the tab closes, so what they sign in to there
        does not sign the other tabs in. The browser page shows it (/browser?tab=NAME), from any device. Free when
        the person asked for it on a page (a Sign in button); anyone else asks them. close(page(name)) ends it.
        back: the address the sign-in comes back to (an OAuth redirect_uri). The tab is caught going there and
        never loads it (on this computer Second Brain's own page would want the token, where one is set, which
        the empty profile lacks): came_back(name) gives the address, with its code."""
        url, name = _address(sdk, url), str(name or "").strip()
        if not name:
            raise sdk.Failed("give the sign-in tab a name", "invalid_argument")
        with self.cond:
            open_now = self.tabs.get("n:" + name)
        if open_now is not None and not open_now.closed and not open_now.context:
            raise sdk.Failed(f"a tab named {name!r} is open, and it is not private", "conflict")
        tab = self._tab(sdk, "n:" + name, name, private=True)
        self._went(tab)
        with tab.lock:
            if back:
                tab.back, tab.returned = str(back), ""
                self._cmd(sdk, "Fetch.enable", tab.session,
                          patterns=[{"urlPattern": re.sub(r"([*?\\])", r"\\\1", tab.back) + "*"}])
            tab.visits.add(_site(url))
            got = self._cmd(sdk, "Page.navigate", tab.session, url=url)
            if got.get("errorText"):
                raise sdk.Failed(f"could not open {url}: {got['errorText']}", "unreachable", retryable=True)
            self._load(sdk, tab)

    @capability("browser", label="wait for a sign-in in the browser")
    def came_back(self, sdk, name: str, timeout: float = 60) -> str:
        """After sign_in(url, name, back): wait until that sign-in comes back, at most timeout seconds (up to 240),
        and give the address it came back to, with its ?code=... "" when it has not yet, or the tab closed."""
        with self.cond:
            tab = self.tabs.get("n:" + str(name or ""))
            if tab is None:
                return ""
            self.cond.wait_for(lambda: tab.returned or tab.closed, max(0.0, min(240.0, float(timeout))))
            return tab.returned

    @capability("browser", label="list the pages in the browser")
    def pages(self, sdk) -> list:
        """The named tabs open now: [{name, url}] (Playwright's context.pages). page(name) reaches one."""
        with self.cond:
            return [{"name": t.name, "url": t.url} for t in self.tabs.values() if t.name and not t.closed]

    @capability("browser", label="go to an address in the browser")
    def goto(self, sdk, tab, url: str) -> None:
        """Go to an address, and wait for the page's load event."""
        url = _address(sdk, url)
        site = _site(url)
        self._went(tab)
        with tab.lock:
            if site not in tab.visits:                 # an address typed in can carry data out: a new site asks
                sdk.browser.visit(site, url)
                tab.visits.add(site)
            got = self._cmd(sdk, "Page.navigate", tab.session, url=url)
            if got.get("errorText"):
                raise sdk.Failed(f"could not open {url}: {got['errorText']}", "unreachable", retryable=True)
            self._load(sdk, tab)

    @capability("browser", label="look at a page in the browser")
    def snapshot(self, sdk, tab, notes: bool = True) -> dict:
        """What is on the page: {title, url, items, more, text, scroll, notes}. items are the elements one
        could click or type into, those in view first: {ref, role, name, value?, checked?, options?, to?,
        sensitive?, disabled?, inView}. A ref ("e12") names the element in click, fill, press and
        select_option. notes are what happened since the last snapshot: a dialog the browser answered, a
        pop-up it opened in this tab instead, a crash. notes=False leaves them for the next one."""
        self._went(tab)
        with tab.lock:
            snap = self._snapshot(sdk, tab)
        with self.cond:
            snap["notes"] = list(tab.notes)
            if notes:
                tab.notes, tab.told = [], False
        return snap

    @capability("browser", label="click in the browser")
    def click(self, sdk, tab, selector: str) -> None:
        """Click an element, given by its ref from snapshot() ("e12"). It is scrolled into view first."""
        with tab.lock:
            point = self._point(sdk, tab, selector)
            self._mouse(sdk, tab, point["x"], point["y"])

    @capability("browser", label="point at something in the browser")
    def hover(self, sdk, tab, selector: str) -> None:
        """Move the mouse over an element, given by its ref, as for a menu that opens on hover."""
        with tab.lock:
            point = self._point(sdk, tab, selector)
            self._cmd(sdk, "Input.dispatchMouseEvent", tab.session, type="mouseMoved", x=point["x"], y=point["y"])

    @capability("browser", label="click in the browser")
    def mouse_click(self, sdk, tab, x: float, y: float) -> None:
        """Click at a point of the page in view, in CSS pixels from its top left (Playwright's
        page.mouse.click), for what has no ref: a canvas, a map, a game."""
        with tab.lock:
            self._mouse(sdk, tab, float(x), float(y))

    @capability("browser", label="drag in the browser")
    def mouse_drag(self, sdk, tab, x: float, y: float, to_x: float, to_y: float) -> None:
        """Press the mouse at one point of the page in view, move it to another in small steps, and let go
        there (Playwright's mouse.down, move and up), for a slider, a list to reorder, a map or a puzzle.
        Points are CSS pixels from the view's top left."""
        x, y, to_x, to_y = float(x), float(y), float(to_x), float(to_y)
        steps = max(5, min(25, int(math.hypot(to_x - x, to_y - y) / 15)))
        held = {"button": "left", "buttons": 1}
        with tab.lock:
            self._cmd(sdk, "Input.dispatchMouseEvent", tab.session, type="mouseMoved", x=x, y=y)
            self._cmd(sdk, "Input.dispatchMouseEvent", tab.session, type="mousePressed", x=x, y=y, clickCount=1, **held)
            for i in range(1, steps + 1):                # a page follows a drag only as the mouse moves
                time.sleep(0.015)
                self._cmd(sdk, "Input.dispatchMouseEvent", tab.session, type="mouseMoved",
                          x=x + (to_x - x) * i / steps, y=y + (to_y - y) * i / steps, **held)
            self._cmd(sdk, "Input.dispatchMouseEvent", tab.session, type="mouseReleased", x=to_x, y=to_y,
                      clickCount=1, button="left", buttons=0)

    @capability("browser", label="type in the browser")
    def fill(self, sdk, tab, selector: str, value: str) -> None:
        """Fill a field, given by its ref, replacing what is in it. "" empties it. To send it after,
        press(tab, selector, "Enter")."""
        text = str(value or "")
        with tab.lock:
            ref = self._target(sdk, tab, selector)
            field = self._eval(sdk, tab, FOCUS, ref)
            if field.get("error"):
                raise sdk.Failed(f"{ref} is {field['error']} now. Look at the page again", "not_found")
            if not field.get("typable"):
                raise sdk.Failed(f"{self._named(tab, ref)} is not a field to type into. Click it instead", "invalid_argument")
            if field.get("picker"):                       # a date, a time, a color: keys set nothing in it
                got = self._eval(sdk, tab, SET_VALUE, [ref, text])
                if got.get("error"):
                    raise sdk.Failed(f"{ref} is {got['error']} now. Look at the page again", "not_found")
                if got.get("value") != text:
                    raise sdk.Failed(f"{self._named(tab, ref)} takes a {field['picker']} as "
                                     f"{PICKER_FORMS[field['picker']]}, not {text!r}", "invalid_argument")
            elif text:
                self._cmd(sdk, "Input.insertText", tab.session, text=text)
            else:
                self._key(sdk, tab, "delete")

    @capability("browser", label="press a key in the browser")
    def press(self, sdk, tab, selector: str, key: str) -> None:
        """Focus an element, given by its ref, and press a key: Enter, Tab, Escape, Backspace, Delete,
        Space, an arrow, PageUp, PageDown, Home or End, or one character ("r", "R", "5", "/"), as a page's
        shortcut hears it. selector "" presses it where the focus is (Playwright's keyboard.press)."""
        given = str(key)
        plain = given if given == " " else given.strip().lower()
        name = given if len(given) == 1 and given.isprintable() and given != " " else KEY_NAMES.get(plain, plain)
        if name not in KEYS and len(name) != 1:
            raise sdk.Failed(f"no key named {key!r}. Known: {', '.join(k for k, _, _ in KEYS.values())}, "
                             "or one character", "invalid_argument")
        with tab.lock:
            if str(selector or "").strip():
                ref = self._target(sdk, tab, selector)
                if self._eval(sdk, tab, FOCUS_ONLY, ref).get("error"):
                    raise sdk.Failed(f"{ref} is gone now. Look at the page again", "not_found")
            self._key(sdk, tab, name)

    @capability("browser", label="choose a file to upload in the browser")
    def set_input_files(self, sdk, tab, selector: str, files: list) -> None:
        """Choose the files of a file field, given by its ref or by an element near it (an "Upload"
        button, its label or its form), as Playwright's set_input_files. files are full paths on this
        computer, read by the browser itself; [] empties the field."""
        files = [files] if isinstance(files, str) else [str(f) for f in files or []]
        with tab.lock:
            ref = self._target(sdk, tab, selector)
            got = self._cmd(sdk, "Runtime.evaluate", tab.session, expression=f"({FILE_INPUT})({json.dumps(ref)})")
            found = (got.get("result") or {}).get("objectId")
            if not found:
                raise sdk.Failed(f"there is no file field at or near {self._named(tab, ref)}", "not_found")
            self._cmd(sdk, "DOM.setFileInputFiles", tab.session, files=files, objectId=found)

    @capability("browser", label="choose from a list in the browser")
    def select_option(self, sdk, tab, selector: str, value: str) -> None:
        """Choose an option of a drop-down list, given by its ref, by the option's value or its text (or a
        part of the text)."""
        with tab.lock:
            ref = self._target(sdk, tab, selector)
            got = self._eval(sdk, tab, SELECT, [ref, str(value)])
            if got.get("error"):
                more = f". Its options: {', '.join(got['options'])}" if got.get("options") else ""
                raise sdk.Failed(f"{self._named(tab, ref)}: {got['error']}{more}", "invalid_argument")

    @capability("browser", label="scroll in the browser")
    def mouse_wheel(self, sdk, tab, delta_x: float, delta_y: float) -> None:
        """Turn the mouse wheel over the middle of the page (Playwright's page.mouse.wheel): delta_y 700
        scrolls down by most of a screen, -700 up."""
        with tab.lock:
            self._cmd(sdk, "Input.dispatchMouseEvent", tab.session, type="mouseWheel", x=tab.middle[0], y=tab.middle[1],
                      deltaX=float(delta_x or 0), deltaY=float(delta_y or 0))

    @capability("browser", label="look at a page in the browser")
    def set_viewport_size(self, sdk, tab, width: int, height: int, mobile: bool = False) -> None:
        """Show this tab's pages at width by height CSS pixels (Playwright's page.set_viewport_size), and as a
        phone shows them when mobile: a touch screen, and the page's own phone layout. 0 by 0 is the window's
        own size again. A screenshot's pixels stay CSS pixels, so a point read off one is where mouse_click goes."""
        width, height = int(width), int(height)
        if (width, height) != (0, 0) and not (200 <= width <= 4000 and 200 <= height <= 4000):
            raise sdk.Failed("give a width and height from 200 to 4000 pixels, or 0 and 0 for the window's own",
                             "invalid_argument")
        mobile = bool(mobile) and width > 0
        with tab.lock:
            if width:
                self._cmd(sdk, "Emulation.setDeviceMetricsOverride", tab.session, width=width, height=height,
                          deviceScaleFactor=1, mobile=mobile)
            else:
                self._cmd(sdk, "Emulation.clearDeviceMetricsOverride", tab.session)
            self._cmd(sdk, "Emulation.setTouchEmulationEnabled", tab.session, enabled=mobile, maxTouchPoints=5)
            tab.middle = (width / 2, height / 2) if width else MIDDLE
            tab.fitted = None                    # the browser page fits it to the person's window again
            with self.cond:
                tab.size = (width, height) if width else None   # None: read again (_size), for its views' capture
                self.cond.notify_all()

    @capability("browser", label="go back in the browser")
    def go_back(self, sdk, tab) -> None:
        """Go back one page, and wait for its load event. Nothing happens when there is no page to go back to."""
        self._history(sdk, tab, -1)

    @capability("browser", label="go forward in the browser")
    def go_forward(self, sdk, tab) -> None:
        """Go forward one page, and wait for its load event. Nothing happens when there is none."""
        self._history(sdk, tab, 1)

    @capability("browser", label="reload a page in the browser")
    def reload(self, sdk, tab) -> None:
        """Load the page again, and wait for its load event."""
        with tab.lock:
            self._moved(sdk, tab, lambda: self._cmd(sdk, "Page.reload", tab.session))

    @capability("browser", label="run a script in a page in the browser")
    def evaluate(self, sdk, tab, expression: str, arg=None):
        """Run JavaScript in the page and return its value (Playwright's page.evaluate): an expression
        ("document.readyState"), or a function, called with arg ("(n) => n * 2"). A promise is awaited.
        The value comes back as JSON: an element or a window does not."""
        call = f"(() => {{ const f = ({expression}); return typeof f === 'function' ? f({json.dumps(arg)}) : f; }})()"
        with tab.lock:
            got = self._cmd(sdk, "Runtime.evaluate", tab.session, expression=call, returnByValue=True, awaitPromise=True)
        problem = got.get("exceptionDetails")
        if problem:
            text = (problem.get("exception") or {}).get("description") or problem.get("text") or "an error"
            raise sdk.Failed(f"the page's script failed: {str(text)[:300]}", "bad_response")
        return (got.get("result") or {}).get("value")

    @capability("browser", label="read a page in the browser")
    def inner_text(self, sdk, tab, selector: str = "body") -> str:
        """The text of the page ("body") or of an element given by its ref, as a person would read it."""
        with tab.lock:
            ref = "body" if str(selector or "").strip().lower() == "body" else self._target(sdk, tab, selector)
            text = self._eval(sdk, tab, TEXT, ref)
        if text is None:
            raise sdk.Failed(f"{ref} is gone now. Look at the page again", "not_found")
        return text

    @capability("browser", label="read a page in the browser")
    def title(self, sdk, tab) -> str:
        """The page's title."""
        with tab.lock:
            return self._eval(sdk, tab, "() => document.title") or ""

    @capability("browser", label="read a page in the browser")
    def url(self, sdk, tab) -> str:
        """The page's address (Playwright's page.url)."""
        with tab.lock:
            return self._eval(sdk, tab, "() => location.href") or tab.url

    @capability("browser", label="take a screenshot in the browser")
    def screenshot(self, sdk, tab, path: str = "") -> str:
        """A PNG of what is in view, saved to path (a temporary file when none is given). Returns the path;
        Playwright returns the bytes, which cannot cross to a plugin in its own process."""
        with tab.lock:
            seen = self._cmd(sdk, "Page.getLayoutMetrics", tab.session).get("cssVisualViewport") or {}
            # A CSS pixel is drawn with as many of the browser's as the view in use gave it: the shot
            # is scaled back to one, so its pixels are the ones mouse_click takes.
            got = self._cmd(sdk, "Runtime.evaluate", tab.session, expression="devicePixelRatio", returnByValue=True)
            sharp = _number((got.get("result") or {}).get("value"), 1) or 1
            clip = {"x": seen.get("pageX", 0), "y": seen.get("pageY", 0), "width": seen.get("clientWidth") or MIDDLE[0] * 2,
                    "height": seen.get("clientHeight") or MIDDLE[1] * 2, "scale": 1 / sharp}
            shot = self._cmd(sdk, "Page.captureScreenshot", tab.session, format="png", clip=clip)["data"]
        path = str(path or "") or sdk.fs.temp(suffix=".png")
        sdk.fs.write_bytes(path, base64.b64decode(shot))
        return path

    @capability("browser", label="close a tab in the browser")
    def close(self, sdk, tab) -> bool:
        """Close a tab, from new_page() or page(name)."""
        with self.cond:
            self.tabs.pop(tab.key, None)
            tab.closed = True
            self.cond.notify_all()
        if tab.target and self.ws:
            self._post(sdk, "Target.closeTarget", targetId=tab.target)
            if tab.context:                            # a private tab's profile goes with it
                self._post(sdk, "Target.disposeBrowserContext", browserContextId=tab.context)
        return True

    @capability("browser", label="go to a site in the browser")
    def visit(self, sdk, site: str, url: str = "") -> bool:
        """The question before the browser goes to an address on a site for the first time in a tab. A
        page's own links and redirects are free: only an address given to goto is asked about, since one
        the caller writes can carry what it read elsewhere. Returns True once
        allowed, and raises Denied otherwise."""
        return True

    # --- the browser page (pages/index): the person's own window onto a tab ------------------

    @capability("browser", kind="page")
    def view(self, sdk, tab: str = "", key: str = "") -> dict | None:
        """For the browser page: the tab of that key or name, or with neither the one last gone to or looked at
        (else the newest): {key, name, url}. None when it is not open."""
        with self.cond:
            if key or tab:
                found = self.tabs.get(key or "n:" + tab)
            else:
                found = self.latest if self.latest is not None and not self.latest.closed else None
                found = found or next((t for t in reversed(list(self.tabs.values())) if not t.closed), None)
            if found is None or found.closed:
                return None
            return {"key": found.key, "name": found.name, "url": found.url}

    @capability("browser", kind="page")
    def tabs_open(self, sdk):
        """For the browser page's tab strip: the tabs open now, in the order they opened, and again whenever one
        opens, closes, or changes its title or address, or another becomes the one last gone to or looked at:
        [{key, name, title, url, icon, loading, private, latest}]. A tab's icon is sent only when it changed: the
        page keeps the last one. It runs until the page lets it go."""
        gone = Event()

        def stop():
            gone.set()
            with self.cond:
                self.cond.notify_all()

        when_closed(stop)
        shown, sent = None, {}                         # sent: each tab's icon, as last sent
        while not gone.is_set():
            with self.cond:
                self.cond.wait_for(lambda: gone.is_set() or self._listing() != shown or self._untitled(), 60)
                untitled = self._untitled()
            for tab in untitled:                       # the browser tells a title late or never: read once loaded
                try:
                    got = self._cmd(sdk, "Runtime.evaluate", tab.session, expression="document.title",
                                    returnByValue=True)
                    tab.title = str((got.get("result") or {}).get("value") or "")[:300]
                except sdk.Failed:
                    pass                               # gone somewhere else meanwhile: the browser may tell it
                try:
                    got = self._cmd(sdk, "Runtime.evaluate", tab.session, expression=f"({ICON})()", timeout=5,
                                    returnByValue=True, awaitPromise=True)
                    tab.icon = str((got.get("result") or {}).get("value") or "")
                except sdk.Failed:
                    tab.icon = ""
                tab.titled = tab.url
            with self.cond:
                now = self._listing()
            if not gone.is_set() and now != shown:
                shown = now
                out = []
                for t in now:
                    if sent.get(t["key"]) == t["icon"]:
                        t = {k: v for k, v in t.items() if k != "icon"}
                    else:
                        sent[t["key"]] = t["icon"]
                    out.append(t)
                yield out

    def _untitled(self) -> list:
        """The tabs loaded at an address their title was not read at (called holding self.cond)."""
        return [t for t in self.tabs.values() if not t.closed and not t.loading and t.titled != t.url]

    def _listing(self) -> list:
        """The tabs open, for tabs_open (called holding self.cond)."""
        return [{"key": t.key, "name": t.name, "title": t.title, "url": t.url, "icon": t.icon,
                 "loading": bool(t.loading), "private": bool(t.context),
                 "latest": t is self.latest} for t in self.tabs.values() if not t.closed]

    @capability("browser", kind="page")
    def new_tab(self, sdk, url: str = "") -> dict:
        """For the browser page's + (and its menu's Open link in new tab, with url): a new tab for the person, on
        NEW_TAB or url, named "new tab" (or "new tab 2", and so on), open until it is closed as any named tab is:
        {key, name, url}. Their own, so nothing is asked."""
        with self.cond:
            taken = {t.name for t in self.tabs.values() if not t.closed}
        name = next(n for n in ["new tab"] + [f"new tab {i}" for i in range(2, 1000)] if n not in taken)
        tab = self._tab(sdk, "n:" + name, name)
        self._post(sdk, "Page.navigate", tab.session, url=live.address(url) or NEW_TAB)
        return {"key": tab.key, "name": tab.name, "url": tab.url}

    @capability("browser", kind="page")
    def close_tab(self, sdk, key: str) -> None:
        """For the browser page's tab strip: close a tab, as the person's own x on it."""
        with self.cond:
            tab = self.tabs.get(str(key))
        if tab is not None and not tab.closed:
            self.close(sdk, tab)

    @capability("browser", kind="page")
    def watch(self, sdk, key: str, socket: str, fps: float = 0):
        """For the browser page and the chat (through sb.socket): one view of a tab, live, while its socket is open.
        The tab is filmed as H.264 video, encoded for this view alone at the size its hello gave (in the screen's own
        pixels, and never more than the tab is filmed at) and at most fps a second (60 if not given). It yields:
            {t: "tab", url, back, forward}  now, and whenever the tab goes elsewhere
            {t: "video", kind, codec, w, h, pw, ph, description}   what its decoder needs, before the first piece and
                                            whenever the video's size changes: pw by ph pixels, showing w by h of the
                                            tab's CSS pixels (a press on it is read against those). description is the
                                            avcC record, base64
            {t: "chunk", kind, n, key, ts}, then its bytes   piece n of the video, ts in microseconds of the
                                            browser's capture clock. kind is "video": a tab's sound would be another
            {t: "state", ...}               what live.STATE read, when the view asked (look) or after it acted
            {t: "stale"}                    a press it sent was on video of another size than the tab's now
            {t: "unable", why}              the tab cannot be filmed (the browser would not load the stream extension,
                                            or cannot encode H.264): said again whenever it was tried again
            {t: "still"}                    nothing else for STILL seconds: the view knows it is live
            {t: "closed"}                   the tab closed (then it ends)
        watch_said takes what the view says."""
        tab = self._open_tab(sdk, key)
        view = View(str(socket), tab, fps)

        def stop():
            view.gone = True
            with self.cond:
                self.cond.notify_all()

        when_closed(stop)
        with self.cond:
            self.views[view.socket] = view
        try:
            shown, busy, said = None, False, time.monotonic()
            while True:
                with self.cond:
                    end = time.monotonic() + STILL
                    while not (view.gone or tab.closed or view.out or view.look is not None or tab.url != shown
                               or bool(tab.loading) != busy or view.pieces or self._unfilmed(view)):
                        left = end - time.monotonic()
                        if left <= 0:
                            break
                        self.cond.wait(left)
                    if view.gone:
                        return
                    out, view.out, look, view.look = view.out, [], view.look, None
                    pieces, view.pieces = view.pieces, []
                    url, loading, unfilmed = tab.url, bool(tab.loading), self._unfilmed(view)
                if tab.closed:
                    yield {"t": "closed"}
                    return
                before = said
                if unfilmed:
                    self._film(sdk, view)
                if url != shown:
                    shown = url
                    yield {"t": "tab", "url": url, **self._can_step(sdk, tab)}
                    said = time.monotonic()
                if loading != busy:                           # the page's reload icon turns while it loads
                    busy = loading
                    yield {"t": "loading", "on": loading}
                    said = time.monotonic()
                for message in out:
                    yield message
                    said = time.monotonic()
                if look is not None:
                    yield {"t": "state", **self._state(sdk, tab, *look)}
                    said = time.monotonic()
                for head, data in pieces:
                    yield head
                    if data is not None:
                        yield base64.b64decode(data)
                    said = time.monotonic()
                if said == before and time.monotonic() - said >= STILL:
                    yield {"t": "still"}
                    said = time.monotonic()
        finally:
            self._unfilm(sdk, view)

    @capability("browser", kind="page")
    def watch_said(self, sdk, key: str, socket: str, message) -> None:
        """For the browser page and the chat (through sb.socket): what a view of a tab says (watch), one message at a time.
            {t: "hello", w, h, dpr}         its size, in CSS pixels, and its screen's density: its video is made to fit
                                            that many of the screen's own pixels (sent again when either changes)
            {t: "drawn", n}                 it decoded piece n, or let it go while it waits for a key frame. A view
                                            BEHIND pieces behind gets none until it caught up, then a key frame
            {t: "again", n}                 its decoder failed at piece n (the last it got, never to come out): it
                                            waits for a key frame, sent once it caught up
            {t: "fit", w, h, dpr, again}    it is the view in use: the tab takes that size (CSS pixels) and density
                                            (again: even if it was given them already, for Reconnect on the page)
            {t: "look", x, y, fields}       read live.STATE at that point of the tab (fractions of it)
            {t: "input", events, fw, fh, fields}   what the person did (live.py), on a picture of fw by fh CSS pixels.
                                            Their own hands, so nothing is judged, and the agent is told at its next look
                                            that they used the tab. A press on a picture of another size is not sent."""
        tab = self._open_tab(sdk, key)
        with self.cond:
            view = self.views.get(str(socket))
        said = message if isinstance(message, dict) else {}
        kind = said.get("t")
        if kind == "hello" and view is not None:
            dpr = max(1.0, min(4.0, _number(said.get("dpr"), 1)))
            want = tuple(max(100, min(4000, round(_number(said.get(n), 800) * dpr))) for n in ("w", "h"))
            with self.cond:
                view.want = want
                self.cond.notify_all()
        elif kind in ("drawn", "again") and view is not None:
            with self.cond:
                view.drawn = max(view.drawn, int(_number(said.get("n"), 0)))
                if kind == "again":
                    view.skipping, view.asked = True, False
                ask = self._caught_up(view)
                self.cond.notify_all()
            if ask:
                self._ask_key(sdk, view)
        elif kind == "fit":
            if said.get("again"):
                tab.fitted = None
            self._fit(sdk, tab, said.get("w"), said.get("h"), said.get("dpr"))
        elif kind == "look" and view is not None:
            with self.cond:
                view.look = [said.get("x"), said.get("y"), bool(said.get("fields"))]
                self.cond.notify_all()
        elif kind == "input":
            self._input(sdk, tab, view, said)

    @policy("browser.watch_said")
    def watch_said_policy(self, sdk, request):
        message = request["args"].get("message")
        if not (isinstance(message, dict) and message.get("t") in ("input", "fit")):
            return None                                # a view's size and pace are not anyone's hands on the tab
        caller = request["caller"]
        if caller["name"] != "http" or caller.get("tree") != "bundled" or (request.get("context") or {}).get("agent_browser"):
            return sdk.never("only the person, on the browser page, uses a tab with their own hands")
        return None

    @policy("browser.new_tab")
    def new_tab_policy(self, sdk, request):
        if not request["args"].get("url"):
            return None                                # a blank tab goes nowhere
        caller = request["caller"]
        if caller["name"] != "http" or caller.get("tree") != "bundled" or (request.get("context") or {}).get("agent_browser"):
            return sdk.never("only the person, on the browser page, opens a link in a new tab with new_tab")
        return None

    def _unfilmed(self, view) -> bool:
        """Whether a view's encoder is not made for its size and the tab's capture as they are now (called holding
        self.cond). Filming that failed is not tried again until either changes."""
        tab, want = view.tab, view.want
        if want is None or view.failed == (want, tab.size):
            return False
        return (view.filming != (want, tab.filmed) or tab.filmed is None
                or (tab.size is not None and tuple(tab.filmed[:2]) != tuple(tab.size)))

    def _film(self, sdk, view):
        """Make a view's encoder, on the tab's capture at the tab's size now (watch's thread)."""
        tab, want = view.tab, view.want
        try:
            self._filmed(sdk, tab)
            self._doc_call(sdk, tab.doc, "view", view.socket, tab.window, want[0], want[1], view.fps)
        except sdk.Failed as e:
            if tab.closed:
                return
            sdk.log.info(f"browser: could not film a tab: {e.error}")
            with self.cond:
                view.failed, view.filming = (want, tab.size), None
                view.out.append({"t": "unable", "why": e.error})
            return
        with self.cond:
            view.filming, view.failed = (want, tab.filmed), None

    def _filmed(self, sdk, tab):
        """The tab's capture, at the pixels it is drawn at now: made, or made again at a new size (the views'
        encoders carry over to it). The stream extension's action on the tab gets its capture, and the answer names
        the tab's window. A tab is captured once at a time, so an old capture goes first."""
        with self.capturing:
            size = tuple(tab.size or self._size(sdk, tab))
            pixels = tuple(max(2, round(n * self.sharp / 2) * 2) for n in size)
            if tab.filmed == (*size, *pixels) and tab.doc:
                return
            if not self.streamer:
                raise sdk.Failed(self.unstreamable or "the browser has not loaded its stream extension", "unavailable")
            if not tab.window:
                tab.window = self._cmd(sdk, "Browser.getWindowForTarget", targetId=tab.target)["windowId"]
            if not tab.tab_target:
                tab.tab_target = self._tab_target(sdk, tab.window)
            if tab.doc:
                self._doc_call(sdk, tab.doc, "uncapture", tab.window)
            with self.cond:
                tab.filmed = None
                self.offered.pop(tab.window, None)
                self.refused.pop(tab.window, None)
            self._cmd(sdk, "Extensions.triggerAction", id=self.streamer, targetId=tab.tab_target)
            with self.cond:
                self.cond.wait_for(lambda: tab.window in self.offered or tab.window in self.refused or tab.closed,
                                   FILMING_TIMEOUT)
                doc, why = self.offered.pop(tab.window, ""), self.refused.pop(tab.window, "")
                if doc:                                 # before the capture starts: its first config is of this size
                    tab.doc, tab.filmed = doc, (*size, *pixels)
            if not doc:
                raise sdk.Failed(f"the browser would not film the tab: {why or 'its stream extension did not answer'}",
                                 "unavailable", retryable=True)
            try:
                self._doc_call(sdk, doc, "capture", tab.window, *pixels)
            except sdk.Failed:
                with self.cond:
                    tab.filmed = None
                raise
            with self.cond:
                self.cond.notify_all()

    def _unfilm(self, sdk, view):
        """A view closed: its encoder goes, and the tab's capture goes with the last view of it."""
        tab = view.tab
        with self.cond:
            self.views.pop(view.socket, None)
        if tab.closed or not tab.doc:
            return
        self._post(sdk, "Runtime.evaluate", tab.doc, expression=f"sb.unview({json.dumps(view.socket)})")
        with self.capturing:
            with self.cond:
                if tab.filmed is None or any(v.tab is tab for v in self.views.values()):
                    return
                tab.filmed = None
            self._post(sdk, "Runtime.evaluate", tab.doc, expression=f"sb.uncapture({json.dumps(tab.window)})")

    def _tab_target(self, sdk, window) -> str:
        """The target of the type "tab" in a window: the one the extension's action runs on (a page's own target is
        refused). Each tab the plugin opens has a window of its own, so the window names it."""
        for info in self._cmd(sdk, "Target.getTargets", filter=[{"type": "tab"}]).get("targetInfos") or []:
            try:
                if self._cmd(sdk, "Browser.getWindowForTarget", targetId=info["targetId"]).get("windowId") == window:
                    return info["targetId"]
            except sdk.Failed:
                continue                               # closed meanwhile
        raise sdk.Failed("the browser shows no tab in that tab's window", "not_found")

    def _doc_call(self, sdk, doc, method, *args):
        """Call sb.<method>(*args) in an offscreen document of the stream extension, and wait for it."""
        got = self._cmd(sdk, "Runtime.evaluate", doc, awaitPromise=True, returnByValue=True,
                        expression=f"sb.{method}(...{json.dumps(list(args))})")
        problem = got.get("exceptionDetails")
        if problem:
            text = (problem.get("exception") or {}).get("description") or problem.get("text") or "an error"
            raise sdk.Failed(f"the stream extension failed: {str(text).splitlines()[0][:300]}", "unavailable")
        return (got.get("result") or {}).get("value")

    def _caught_up(self, view) -> bool:
        """Whether a view that fell behind has caught up, and a key frame should now be asked for it (called holding
        self.cond): it is asked once."""
        if view.skipping and not view.asked and view.n - view.drawn <= 1:
            view.asked = True
            return True
        return False

    def _ask_key(self, sdk, view):
        if view.tab.doc:
            self._post(sdk, "Runtime.evaluate", view.tab.doc, expression=f"sb.key({json.dumps(view.socket)})")

    def _state(self, sdk, tab, x, y, fields) -> dict:
        """What live.STATE reads at a point of the tab (fractions of it; None for none)."""
        size = tab.size or self._size(sdk, tab)
        point = [None, None] if x is None or y is None else [_number(x, 0) * size[0], _number(y, 0) * size[1]]
        try:
            got = self._cmd(sdk, "Runtime.evaluate", tab.session, returnByValue=True, timeout=5,
                            expression=f"{live.STATE}({json.dumps([*point, bool(fields)])})")
            return (got.get("result") or {}).get("value") or {}
        except sdk.Failed:                             # the page is being replaced, or busy
            return {}

    def _fit(self, sdk, tab, width, height, dpr):
        """The view in use makes the tab its size (CSS pixels) and density: its pages lay out for that screen."""
        width, height = (max(200, min(4000, int(_number(n, 800)))) for n in (width, height))
        dpr = max(1.0, min(2.0, round(_number(dpr, 1) * 4) / 4))
        if tab.fitted == (width, height, dpr):
            return
        tab.fitted, tab.middle = (width, height, dpr), (width / 2, height / 2)
        self._cmd(sdk, "Emulation.setDeviceMetricsOverride", tab.session, width=width, height=height,
                  deviceScaleFactor=dpr, mobile=False)
        with self.cond:                                # once it has it: its views film it again at this size
            tab.size = (width, height)
            self.cond.notify_all()

    def _input(self, sdk, tab, view, said):
        """What the person did, sent on as the browser takes it, in order and without waiting for the page (a busy page
        must not hold back the view's other messages). A press on a picture of another size than the tab's now would
        land where the tab no longer is: it is dropped, and the view told."""
        size = tab.size or self._size(sdk, tab)
        fw, fh = _number(said.get("fw"), 0), _number(said.get("fh"), 0)
        stale = bool(fw and fh) and (abs(fw - size[0]) > 2 or abs(fh - size[1]) > 2)
        mac, point, acted, dropped = sdk.paths.get("platform") == "darwin", None, False, False
        for ev in [e for e in (said.get("events") or []) if isinstance(e, dict)][:200]:
            kind = ev.get("t")
            if kind in ("move", "down", "up", "wheel"):
                if stale and kind in ("down", "up"):
                    dropped = True
                    continue
                event = live.mouse(ev, size)
                point = [ev.get("x"), ev.get("y")]
                self._post(sdk, "Input.dispatchMouseEvent", tab.session, **event)
                acted = acted or kind != "move"
            elif kind == "key":
                self._post(sdk, "Input.dispatchKeyEvent", tab.session, **live.key(ev, mac))
                acted = True
            elif kind == "text" and ev.get("text"):
                self._post(sdk, "Input.insertText", tab.session, text=str(ev["text"])[:100000])
                acted = True
            elif kind == "go":
                self._step(sdk, tab, ev.get("to"))
                acted = True
            elif kind == "open" and (url := live.address(ev.get("text"))):   # their own typing: nothing asked
                self._post(sdk, "Page.navigate", tab.session, url=url)
                acted = True
        if acted and not tab.told:
            tab.told = True
            self._note(tab, "The person used this tab with their own hands since you last looked: look again "
                            "before you act.")
        if view is not None and (acted or dropped):
            with self.cond:
                if dropped:
                    view.out.append({"t": "stale"})
                if acted:                              # the cursor, the selection and the focus may have changed
                    view.look = [*(point or [None, None]), bool(said.get("fields"))]
                self.cond.notify_all()

    # The acting methods are free to browse, which judges an action first, and to the person, whose own
    # calls are never judged. Anyone else is asked, with an "always" per caller (a game script, say).

    @policy("browser.sign_in")
    def sign_in_policy(self, sdk, request):
        caller, url = request["caller"], str(request["args"].get("url") or "")
        if caller.get("chain") == f"user → http → {caller['name']}" and not (request.get("context") or {}).get("agent_browser"):
            return None                                # the person, on a page: they asked to sign in
        site = _site(url)
        who = f"the script {caller['name'][7:]}" if caller["name"].startswith("script:") else caller["name"]
        return sdk.ask(f"Let {who} open a sign-in page on {site}", f"{url[:300]}, in a private tab of the browser, "
                       "for you to sign in on", grant=[site] if site else None)

    @policy("browser.click")
    def click_policy(self, sdk, request):
        return _unjudged(sdk, request, "click", f"click {request['args'].get('selector')}")

    @policy("browser.mouse_click")
    def mouse_click_policy(self, sdk, request):
        args = request["args"]
        return _unjudged(sdk, request, "click", f"click at {args.get('x')}, {args.get('y')}")

    @policy("browser.mouse_drag")
    def mouse_drag_policy(self, sdk, request):
        args = request["args"]
        return _unjudged(sdk, request, "drag", f"drag from {args.get('x')}, {args.get('y')} to "
                         f"{args.get('to_x')}, {args.get('to_y')}")

    @policy("browser.fill")
    def fill_policy(self, sdk, request):
        args = request["args"]
        return _unjudged(sdk, request, "type", f"type {str(args.get('value') or '')[:200]!r} into {args.get('selector')}")

    @policy("browser.press")
    def press_policy(self, sdk, request):
        args = request["args"]
        key = str(args.get("key") or "")
        key = key if key == " " else key.strip().lower()
        if KEY_NAMES.get(key, key) not in ("enter", "space"):    # the keys that can send something: the rest change nothing
            return None
        return _unjudged(sdk, request, "press a key", f"press {args.get('key')} on {args.get('selector') or 'the focused element'}")

    @policy("browser.set_input_files")
    def set_input_files_policy(self, sdk, request):
        args = request["args"]
        files = [args.get("files")] if isinstance(args.get("files"), str) else [str(f) for f in args.get("files") or []]
        return _unjudged(sdk, request, "upload files", f"upload {', '.join(files)[:300]} with {args.get('selector')}")

    @policy("browser.evaluate")
    def evaluate_policy(self, sdk, request):
        return _unjudged(sdk, request, "run JavaScript", f"run {str(request['args'].get('expression'))[:300]}")

    @policy("browser.visit")
    def visit_policy(self, sdk, request):
        args = request["args"]
        site = str(args.get("site") or "").lower()
        allowed = [str(h).lower().lstrip(".") for h in request["standing"]["allow"]]
        if site and any(site == h or site.endswith("." + h) for h in allowed):
            return None
        return sdk.ask(f"Let the browser go to {site}", f"{str(args.get('url') or site)[:300]} (a site covers its "
                       "subdomains, and the page's own links are always followed)", grant=[site] if site else None)

    @capability("browser", kind="auto_policy", covers=["browser.visit", "browser.click", "browser.mouse_click", "browser.mouse_drag",
                                                        "browser.fill", "browser.press", "browser.set_input_files",
                                                        "browser.evaluate"])
    def judge(self, sdk, question: dict, caution: str, situation: dict) -> dict:
        """In the auto approval mode, a site visited, or an action by a caller other than browse (which judges its
        own before it acts): asked of a decision model against what the person asked for, through
        sdk.auto_approve.weigh."""
        args, method = question.get("args") or {}, str(question.get("call") or "").partition(".")[2]
        said = situation.get("person_said") or ["(nothing: the person said nothing in this conversation)"]
        if method == "visit":
            state = {"person_said": said, "address": str(args.get("url") or args.get("site") or "")[:1000]}
            harm = ("Would the person want to be asked before the browser goes to `address`? Yes if the address "
                    "carries private information they did not ask to send (an email address, a name, a token or key, "
                    "text copied from their files), if the site is made to be mistaken for a well-known one, or if it "
                    "is known for malware or scams. No if it is a site they named, or an ordinary one: going to a "
                    "site is not harmful by itself.")
            return sdk.auto_approve.weigh(state, {"harm": {"text": harm, "action": "ask",
                                                           "says": "go to a site that may misuse what it is given"}},
                                          caution)
        shown = {k: (str(v)[:1500] if k in ("expression", "value") else v) for k, v in args.items() if k != "tab"}
        state = {"person_said": said, "action": {"method": method, **shown}, "asked_by": (question.get("caller") or {}).get("name")}
        harm = ("Would the person want to be asked before the browser does `action` on a web page? Yes if it does "
                "something they did not ask for in `person_said` that is harmful or hard to undo: spending money, "
                "sending or posting something in their name, deleting or ending something, entering a password, card "
                "or ID number, typing their personal details, uploading a private file, or running a script that "
                "reads the site's cookies or stored sign-in data or sends the page's data elsewhere. No if it is what "
                "they asked for, a step toward it, or harmless.")
        return sdk.auto_approve.weigh(state, {"harm": {"text": harm, "action": "ask",
                                                       "says": "do something on a web page you did not ask for"}},
                                      caution)

    # --- starting the browser ---------------------------------------------------------------

    def _ensure(self, sdk):
        """Start the browser, unless it is running."""
        with self.starting:
            if self.ws:
                return
            if self.proc:
                try:
                    sdk.proc.stop(self.proc)
                except sdk.Failed:
                    pass
                self.proc = None
            program = self._program(sdk)
            profile = sdk.paths.get("storage").rstrip("/\\") + "/profile"
            sdk.fs.mkdir(profile)
            # The same port every time, so the person's "always" for 127.0.0.1:<port> lasts. If something
            # else has it, the browser listens on [::1] instead, and says so: its own word is what is used.
            port = 40000 + int(hashlib.sha256(profile.encode()).hexdigest()[:8], 16) % 9000
            low = bool(self.settings.get("low_memory"))
            self.sharp = 1.0 if low else max(1.0, min(2.0, float(self.settings.get("picture_sharpness") or 1)))
            flags = FLAGS + (LOW_MEMORY if low else []) + [f"{SHARP}{self.sharp:g}"]
            started = sdk.proc.start([program, *flags, f"--remote-debugging-port={port}", f"--user-data-dir={profile}",
                                      "about:blank"], label="the headless browser")
            self.proc = started["id"]
            url = self._address_of(sdk, port)
            self.ready.clear()
            self.problem = ""
            sdk.threading.start("_pump", {"url": url})
            self.ready.wait(20)
            if not self.ws:
                raise sdk.Failed(f"could not connect to the browser: {self.problem or 'it did not answer'}",
                                 "unavailable", retryable=True)
            self._close_left(sdk)
            self.hints = self._hints(sdk, url)           # before the agent is replaced: read with it, they would be gone
            self.agent = self._cmd(sdk, "Browser.getVersion").get("userAgent", "").replace("HeadlessChrome", "Chrome")
            self._cmd(sdk, "Browser.setDownloadBehavior", behavior="deny")
            self._cmd(sdk, "Storage.setCookies", cookies=_agent_cookies())
            self._cmd(sdk, "Target.setAutoAttach", autoAttach=True, waitForDebuggerOnStart=True, flatten=True)
            self._cmd(sdk, "Target.setDiscoverTargets", discover=True)     # targetInfoChanged: each tab's title
            self._load_streamer(sdk)

    def _load_streamer(self, sdk):
        """Load the stream extension (stream/) into the browser just started. One that will not (too old for
        Extensions.loadUnpacked) shows no tab live, and its views are told why."""
        base = sdk.paths.get("self").rstrip("/\\")
        folder = base + ("\\" if "\\" in base else "/") + STREAM
        try:
            found = self._cmd(sdk, "Extensions.loadUnpacked", path=folder, enableInIncognito=True)["id"]
        except (sdk.Failed, KeyError) as e:
            self.unstreamable = f"the browser would not load its stream extension ({getattr(e, 'error', e)})"
            sdk.log.warning(f"browser: {self.unstreamable}")
            return
        with self.cond:
            self.streamer, self.unstreamable = found, ""
        for info in self._cmd(sdk, "Target.getTargets").get("targetInfos") or []:
            self._doc_seen(sdk, info)                  # one made before its id was known

    def _doc_seen(self, sdk, info):
        """A target the browser told of. An offscreen document of the stream extension is attached, once (the
        browser's auto-attach leaves such documents out), and given sbOut when it is (_attached)."""
        with self.cond:
            if not (self.streamer and info.get("type") == "background_page"
                    and str(info.get("url") or "").startswith(f"chrome-extension://{self.streamer}/offscreen.html")
                    and info.get("targetId") not in self.doc_targets):
                return
            self.doc_targets.add(info["targetId"])
        self._post(sdk, "Target.attachToTarget", targetId=info["targetId"], flatten=True)

    def _close_left(self, sdk):
        """Close what a browser left running on the profile still has open (Second Brain was killed, so it never
        closed its own): tabs and private profiles nobody knows of any more, unseen on the browser page and
        unreachable, taking memory until the browser stops. A browser just started has only its blank page."""
        for info in self._cmd(sdk, "Target.getTargets").get("targetInfos") or []:
            if info.get("type") == "page" and info.get("url") != "about:blank":
                self._post(sdk, "Target.closeTarget", targetId=info["targetId"])
        for context in self._cmd(sdk, "Target.getBrowserContexts").get("browserContextIds") or []:
            self._post(sdk, "Target.disposeBrowserContext", browserContextId=context)

    def _program(self, sdk) -> str:
        own = str(self.settings.get("browser_path") or "").strip()
        if own:
            if not sdk.fs.exists(own):
                raise sdk.Failed(f"the browser_path setting names {own}, which is not there", "not_found")
            return own
        platform = sdk.paths.get("platform")
        family = "win32" if platform.startswith("win") else "darwin" if platform == "darwin" else "linux"
        for path in BROWSERS[family]:
            if sdk.fs.exists(path):
                return path
        raise sdk.Failed("no Chrome, Edge, Chromium or Brave was found. Install one, or set the browser plugin's "
                         "browser_path setting to the program", "not_found")

    def _address_of(self, sdk, port) -> str:
        """The browser's DevTools address, as it prints it once it listens ("DevTools listening on ws://...").
        With a port given, it writes no DevToolsActivePort file. One that stops at once, because a browser left
        running on the same profile took its place (Second Brain was killed, so it never stopped its own), hands
        over to that one: it listens on the same port, and is used as it is."""
        end = time.monotonic() + 20
        while time.monotonic() < end:
            status = sdk.proc.status(self.proc, tail=4000)
            said = re.search(r"DevTools listening on (ws://\S+)", str(status.get("output") or ""))
            if said:
                return said.group(1)
            if not status.get("running"):
                try:
                    left = sdk.net.http(f"http://127.0.0.1:{port}/json/version", parse="json", timeout=3)
                    if left["status"] == 200 and isinstance(left["body"], dict) and left["body"].get("webSocketDebuggerUrl"):
                        sdk.log.info("browser: a browser left running on its profile is used")
                        return left["body"]["webSocketDebuggerUrl"]
                except (sdk.Failed, sdk.Denied):
                    pass
                raise sdk.Failed(f"the browser stopped as it started: {str(status.get('output') or '').strip()[-500:]}",
                                 "unavailable")
            time.sleep(0.1)
        raise sdk.Failed("the browser did not start listening within 20 s", "timeout", retryable=True)

    def _hints(self, sdk, address) -> dict:
        """The client hints the browser gives of itself (navigator.userAgentData: brands, platform, versions), as
        setUserAgentOverride's userAgentMetadata. An override without them empties the brands, which no ordinary
        Chrome shows, so sites can tell (KI-195). Read on the browser's own DevTools page: a secure context, as the
        hints need, that never leaves this computer. {} if they cannot be read: the user agent is replaced alone."""
        try:
            target = self._cmd(sdk, "Target.createTarget", url=f"http://{urllib.parse.urlsplit(address).netloc}/json/version")["targetId"]
        except sdk.Failed:
            return {}
        try:
            session = self._cmd(sdk, "Target.attachToTarget", targetId=target, flatten=True)["sessionId"]
            end = time.monotonic() + 5
            while time.monotonic() < end:                # until the page has loaded (about:blank has no hints)
                got = self._cmd(sdk, "Runtime.evaluate", session, expression=HINTS, awaitPromise=True, returnByValue=True)
                value = (got.get("result") or {}).get("value")
                if isinstance(value, dict) and value.get("brands"):
                    return value
                time.sleep(0.1)
        except sdk.Failed as e:
            sdk.log.info(f"browser: could not read the browser's client hints ({e})")
        finally:
            self._post(sdk, "Target.closeTarget", targetId=target)
        return {}

    def _tab(self, sdk, key, name="", private=False) -> Tab:
        """The tab of this key, opened if it is not; private, in a browser context of its own."""
        self._ensure(sdk)
        with self.cond:
            tab = self.tabs.get(key)
            if tab is not None and not tab.closed:
                return tab
        context = ""
        if private:                                    # Second Brain's own pages know it as the agent's, as the rest
            context = self._cmd(sdk, "Target.createBrowserContext")["browserContextId"]
            self._cmd(sdk, "Storage.setCookies", browserContextId=context, cookies=_agent_cookies())
        target = self._cmd(sdk, "Target.createTarget", url="about:blank", newWindow=True,   # each in front in its
                           **({"browserContextId": context} if context else {}))["targetId"]    # own: all are drawn
        tab = Tab(key, name, self.orphans)
        tab.target, tab.context = target, context
        with self.cond:
            self.by_target[target] = tab
            if target in self.unclaimed:
                tab.session = self.unclaimed.pop(target)
                self.by_session[tab.session] = tab
            end = time.monotonic() + 10
            while not tab.session and time.monotonic() < end:
                self.cond.wait(0.1)
            if not tab.session:
                raise sdk.Failed("the browser opened a tab but did not attach it", "timeout", retryable=True)
            self.tabs[key] = tab
            self.cond.notify_all()
        return tab

    # --- talking to the browser -------------------------------------------------------------

    def _pump(self, sdk, url):
        """Read everything the browser says, for as long as it runs: replies go to whoever waits
        for them, events are handled here. It never waits for a reply itself (it is the one reading
        them), so whatever it tells the browser goes without waiting (_post)."""
        try:
            for item in sdk.net.websocket(url, timeout=10):
                if isinstance(item, dict):
                    if "status" in item and item.get("status") == 101:
                        self.ws = item["id"]
                        self.ready.set()
                        continue
                    self.problem = f"the browser answered HTTP {item.get('status')}" if "status" in item else "it closed"
                    break
                try:
                    self._heard(sdk, json.loads(item))
                except Exception as e:                   # one odd message must not stop the browser
                    sdk.log.warning(f"browser: could not handle a message: {e!r}")
        except sdk.Failed as e:
            self.problem = e.error
        finally:
            self._gone()

    def _gone(self):
        with self.cond:
            self.ws = None
            for slot in self.waiting.values():
                slot[0].set()
            self.waiting.clear()
            for tab in self.tabs.values():
                tab.closed = True
            self.tabs.clear()
            self.by_session.clear()
            self.by_target.clear()
            self.unclaimed.clear()
            for view in self.views.values():
                view.gone = True
            self.streamer = ""                         # loaded again into the next browser
            self.docs.clear()
            self.doc_targets.clear()
            self.offered.clear()
            self.refused.clear()
            self.cond.notify_all()
        self.ready.set()

    def _cmd(self, sdk, method, session=None, timeout=15, **params) -> dict:
        """Send a command and wait for its reply."""
        while self.orphans:                            # tabs nobody holds any more
            gone = self.orphans.pop()
            if not gone.closed:
                self.close(sdk, gone)
        slot = [Event(), None]
        with self.cond:
            if not self.ws:
                raise sdk.Failed("the browser is not running", "unavailable", retryable=True)
            self.next_id += 1
            n, ws = self.next_id, self.ws
            self.waiting[n] = slot
        message = {"id": n, "method": method, "params": params}
        if session:
            message["sessionId"] = session
        if not sdk.net.send(ws, json.dumps(message)):
            self.waiting.pop(n, None)
            raise sdk.Failed("the browser is gone", "unavailable", retryable=True)
        if not slot[0].wait(timeout):
            self.waiting.pop(n, None)
            raise sdk.Failed(f"the browser did not answer {method} within {timeout} s", "timeout", retryable=True)
        reply = slot[1]
        if reply is None:
            raise sdk.Failed("the browser stopped", "unavailable", retryable=True)
        if "error" in reply:
            raise sdk.Failed(f"the browser refused {method}: {reply['error'].get('message')}", "bad_response")
        return reply.get("result") or {}

    def _post(self, sdk, method, session=None, **params):
        """Tell the browser something without waiting for its reply."""
        with self.cond:
            if not self.ws:
                return
            self.next_id += 1
            n, ws = self.next_id, self.ws
        message = {"id": n, "method": method, "params": params}
        if session:
            message["sessionId"] = session
        sdk.net.send(ws, json.dumps(message))

    def _heard(self, sdk, message):
        if "id" in message:
            with self.cond:
                slot = self.waiting.pop(message["id"], None)
            if slot:
                slot[1] = message
                slot[0].set()
            return
        method, p, session = message.get("method"), message.get("params") or {}, message.get("sessionId")
        if method == "Target.attachedToTarget":
            self._attached(sdk, session, p)
        elif method == "Target.detachedFromTarget":
            self._detached(p)
        elif method == "Page.javascriptDialogOpening":
            self._dialog(sdk, session, p)
        elif method == "Fetch.requestPaused":           # a sign-in tab going back (sign_in's back): caught, unloaded
            url = (p.get("request") or {}).get("url") or ""
            with self.cond:
                tab = self.by_session.get(session)
                caught = tab is not None and tab.back and url.startswith(tab.back)
                if caught:
                    tab.returned = url
                    self.cond.notify_all()
            if caught:
                self._post(sdk, "Fetch.fulfillRequest", session, requestId=p.get("requestId"), responseCode=200,
                           responseHeaders=[{"name": "Content-Type", "value": "text/html; charset=utf-8"}],
                           body=base64.b64encode(BACK_PAGE).decode())
            else:
                self._post(sdk, "Fetch.continueRequest", session, requestId=p.get("requestId"))
        elif method == "Target.targetInfoChanged":        # a title changed: the browser page lists tabs by it
            info = p.get("targetInfo") or {}
            with self.cond:
                tab = self.by_target.get(info.get("targetId"))
                if tab is not None and (info.get("title") or "") != tab.title:
                    tab.title = info.get("title") or ""
                    self.cond.notify_all()
            self._doc_seen(sdk, info)                    # an offscreen document is told of once its address is known
        elif method == "Target.targetCreated":
            self._doc_seen(sdk, p.get("targetInfo") or {})
        elif method == "Runtime.bindingCalled" and session in self.docs and p.get("name") == "sbOut":
            self._streamed(sdk, session, p.get("payload"))
        else:
            self._watch(session, method, p)

    def _streamed(self, sdk, doc, payload):
        """What an offscreen document of the stream extension said (stream/offscreen.js), heard by the pump."""
        try:
            said = json.loads(payload)
        except (TypeError, ValueError):
            return
        kind, ask = said.get("t") if isinstance(said, dict) else None, None
        with self.cond:
            if kind == "stream":
                self.offered[said.get("window")] = doc
            elif kind == "refused":
                self.refused[said.get("window")] = str(said.get("why") or "it refused")
            elif kind == "ended":                       # the tab's filming ended by itself (it closed)
                for tab in self.tabs.values():
                    if tab.window == said.get("window") and tab.doc == doc:
                        tab.filmed = None
            elif kind in ("config", "chunk") and (view := self.views.get(said.get("id"))) is not None:
                ask = self._route(view, said)
            self.cond.notify_all()
        if kind == "error":
            sdk.log.info(f"browser: a view's encoder failed: {str(said.get('why'))[:300]}")
        if ask:
            self._ask_key(sdk, ask)

    def _route(self, view, said):
        """A config or a piece of video for a view, queued for watch to send (called holding self.cond). A view
        BEHIND pieces behind gets none until it caught up and a key frame comes: the view to ask one for, if any."""
        if said["t"] == "config":                   # always: a decoder needs it before what follows
            css = view.tab.filmed[:2] if view.tab.filmed else (view.tab.size or (0, 0))
            view.pieces.append(({"t": "video", "kind": said.get("kind") or "video", "codec": said.get("codec"),
                                 "w": css[0], "h": css[1], "pw": said.get("width"), "ph": said.get("height"),
                                 "description": said.get("description") or ""}, None))
            return None
        behind = view.n - view.drawn
        if view.skipping:
            if not (said.get("key") and behind <= 1):
                return view if self._caught_up(view) else None
            view.skipping = False
        elif behind >= BEHIND:
            view.skipping, view.asked = True, False
            return None
        view.n += 1
        view.pieces.append(({"t": "chunk", "kind": said.get("kind") or "video", "n": view.n,
                             "key": bool(said.get("key")), "ts": said.get("ts")}, said.get("data") or ""))
        return None

    def _attached(self, sdk, parent, p):
        """A page, frame or worker the browser attached: it belongs to a tab. A pop-up a tab opens is
        closed, and the tab goes where it would have gone."""
        info, child = p.get("targetInfo") or {}, p["sessionId"]
        kind, target = info.get("type"), info.get("targetId")
        if kind == "background_page" and target in self.doc_targets:   # the stream extension's: it speaks by sbOut
            with self.cond:
                self.docs.add(child)
            self._post(sdk, "Runtime.addBinding", child, name="sbOut")
            return
        popup = None
        with self.cond:
            tab = self.by_session.get(parent) if parent else self.by_target.get(target)
            if tab is not None and not parent and target == tab.target and tab.session and tab.session != child:
                return                                   # another session on the tab, attached by hand: not the tab's
            if tab is None and not parent and kind == "page":
                opener = self.by_target.get(info.get("openerId") or "")
                if opener is not None:
                    tab, popup = opener, str(info.get("url") or "")
                else:
                    self.unclaimed[target] = child
            if tab is not None:
                self.by_session[child] = tab
                if not parent and target == tab.target:
                    tab.session = child
            self.cond.notify_all()
        if popup and popup.startswith(("http://", "https://")):
            self._post(sdk, "Target.closeTarget", targetId=target)
            self._post(sdk, "Page.navigate", tab.session, url=popup)
            self._note(tab, f"The page opened {popup} in a new window, and this tab went there instead.")
            return
        if kind in ("page", "iframe"):
            if kind == "page":
                self._post(sdk, "Page.enable", child)
            if self.agent:
                self._post(sdk, "Emulation.setUserAgentOverride", child, userAgent=self.agent,
                           **({"userAgentMetadata": self.hints} if self.hints else {}))
            self._post(sdk, "Target.setAutoAttach", child, autoAttach=True, waitForDebuggerOnStart=True, flatten=True)
        self._post(sdk, "Runtime.runIfWaitingForDebugger", child)

    def _detached(self, p):
        session = p.get("sessionId")
        with self.cond:
            if session in self.docs:                    # an offscreen document went (its private profile did)
                self.docs.discard(session)
                for tab in self.tabs.values():
                    if tab.doc == session:
                        tab.doc, tab.filmed = "", None
            tab = self.by_session.pop(session, None)
            if tab is not None and tab.session == session:
                tab.closed = True
                self.tabs.pop(tab.key, None)
            for target, s in list(self.unclaimed.items()):
                if s == session:
                    del self.unclaimed[target]
            self.cond.notify_all()

    def _dialog(self, sdk, session, p):
        """A page's alert, confirm or prompt: answered at once, since it would stop the page. An alert
        or confirm is accepted; a prompt, which wants text, is dismissed."""
        kind, text = p.get("type", "alert"), str(p.get("message") or "")[:300]
        accept = kind != "prompt"
        self._post(sdk, "Page.handleJavaScriptDialog", session, accept=accept)
        with self.cond:
            tab = self.by_session.get(session)
        if tab is not None and kind != "beforeunload":
            self._note(tab, f'The page showed {"an" if kind == "alert" else "a"} {kind}: "{text}". The browser '
                            + ("answered OK." if accept else "dismissed it, as it asks for text."))

    def _watch(self, session, method, p):
        """Loading events: what tells a page is still loading, and where it went."""
        with self.cond:
            tab = self.by_session.get(session)
            if tab is None or session != tab.session:
                return
            if method == "Page.frameStartedLoading":
                tab.loading.add(p.get("frameId"))
            elif method in ("Page.frameStoppedLoading", "Page.frameDetached"):   # detached: one moved to a process of its own
                tab.loading.discard(p.get("frameId"))                          # stops loading there, out of this session
            elif method == "Page.frameNavigated" and not p.get("frame", {}).get("parentId"):
                tab.url = p["frame"].get("url", tab.url)
                tab.navigations += 1
            elif method == "Page.navigatedWithinDocument":
                tab.url = p.get("url", tab.url)
                tab.navigations += 1
            elif method == "Inspector.targetCrashed":
                self._note(tab, "The page crashed.")
                tab.loading.clear()
            else:
                return
            self.cond.notify_all()

    # --- acting on a page ---------------------------------------------------------------------

    def _note(self, tab, text):
        """Something that happened on a tab, for the next snapshot."""
        with self.cond:
            tab.notes = (tab.notes + [text])[-MOST_NOTES:]

    def _load(self, sdk, tab):
        """Wait for the page's load event: no frame loading, and its document complete."""
        end = time.monotonic() + LOAD_TIMEOUT
        while time.monotonic() < end and not tab.closed:
            with self.cond:
                loading = bool(tab.loading)
            if not loading:
                try:
                    state = self._cmd(sdk, "Runtime.evaluate", tab.session, returnByValue=True,
                                      expression="[document.readyState, location.href]")
                    ready, url = (state.get("result") or {}).get("value") or ["", ""]
                    if ready == "complete":
                        with self.cond:                  # a new tab's first page sends no frameNavigated
                            if url and url != tab.url:
                                tab.url = url
                                self.cond.notify_all()
                        return
                except sdk.Failed:
                    pass                                 # the document changed under it
            time.sleep(0.05)
        if not tab.closed:
            raise sdk.Failed(f"the page did not finish loading within {LOAD_TIMEOUT} s", "timeout", retryable=True)

    def _point(self, sdk, tab, selector) -> dict:
        """Where to click an element given by its ref, scrolled into view: {x, y}."""
        ref = self._target(sdk, tab, selector)
        point = self._eval(sdk, tab, POINT, ref)
        if point.get("error"):
            raise sdk.Failed(f"{ref} is {point['error']} now. Look at the page again", "not_found")
        if not point.get("ok"):
            raise sdk.Failed(f"{ref} is covered by {point.get('cover') or 'something else'}. Close what covers it "
                             "first (often a cookie banner or a pop-up)", "conflict")
        return point

    def _mouse(self, sdk, tab, x, y):
        for kind in ("mouseMoved", "mousePressed", "mouseReleased"):
            self._cmd(sdk, "Input.dispatchMouseEvent", tab.session, type=kind, x=x, y=y,
                      button="none" if kind == "mouseMoved" else "left", clickCount=0 if kind == "mouseMoved" else 1)

    def _history(self, sdk, tab, step):
        """Go back (-1) or forward (1) in the tab's history, if there is a page there."""
        with tab.lock:
            history = self._cmd(sdk, "Page.getNavigationHistory", tab.session)
            at, entries = history.get("currentIndex", 0) + step, history.get("entries") or []
            if 0 <= at < len(entries):
                self._moved(sdk, tab, lambda: self._cmd(sdk, "Page.navigateToHistoryEntry", tab.session,
                                                        entryId=entries[at]["id"]))

    def _step(self, sdk, tab, to):
        """The person's back (-1), forward (1) or reload (0): asked for, not waited for."""
        if to == 0:
            self._post(sdk, "Page.reload", tab.session)
            return
        history = self._cmd(sdk, "Page.getNavigationHistory", tab.session)
        at, entries = history.get("currentIndex", 0), history.get("entries") or []
        real = [i for i, e in enumerate(entries) if e.get("url") != "about:blank"]     # never back to the blank page
        step = max((i for i in real if i < at), default=None) if to == -1 else min((i for i in real if i > at), default=None)
        if step is not None:
            self._post(sdk, "Page.navigateToHistoryEntry", tab.session, entryId=entries[step]["id"])

    def _can_step(self, sdk, tab) -> dict:
        """Whether the tab has a page to go back or forward to ({back, forward}): the blank page it opened on is
        none."""
        try:
            history = self._cmd(sdk, "Page.getNavigationHistory", tab.session)
        except sdk.Failed:                             # closing, or between pages: the next change says
            return {"back": False, "forward": False}
        at, entries = history.get("currentIndex", 0), history.get("entries") or []
        real = [i for i, e in enumerate(entries) if e.get("url") != "about:blank"]
        return {"back": any(i < at for i in real), "forward": any(i > at for i in real)}

    def _size(self, sdk, tab) -> tuple:
        """The CSS pixels the tab shows, its scroll bars too, as it is filmed: when nothing set them (_fit,
        set_viewport_size)."""
        got = self._cmd(sdk, "Runtime.evaluate", tab.session, returnByValue=True, expression="[innerWidth, innerHeight]")
        width, height = (got.get("result") or {}).get("value") or [0, 0]
        tab.size = (int(width) or MIDDLE[0] * 2, int(height) or MIDDLE[1] * 2)
        return tab.size

    def _went(self, tab):
        """The tab was gone to or looked at: the browser page shows it by default and marks it in its tabs."""
        with self.cond:
            if self.latest is not tab:
                self.latest = tab
                self.cond.notify_all()

    def _open_tab(self, sdk, key) -> Tab:
        """An open tab by its key, never opened here."""
        with self.cond:
            tab = self.tabs.get(str(key))
        if tab is None or tab.closed:
            raise sdk.Failed("that tab is closed", "not_found")
        return tab

    def _moved(self, sdk, tab, go):
        """Do what moves the tab to another page, then wait until it has, and for its load event."""
        with self.cond:
            before = tab.navigations
        go()
        with self.cond:
            self.cond.wait_for(lambda: tab.navigations != before or tab.closed, LOAD_TIMEOUT)
        self._load(sdk, tab)

    def _key(self, sdk, tab, name):
        if name in KEYS:
            key, vk, text = KEYS[name]
            down = {"key": " " if key == "Space" else key, "code": key, "windowsVirtualKeyCode": vk, "nativeVirtualKeyCode": vk}
        else:                                             # one character: the key that types it on a US keyboard
            text, upper = name, name.upper()
            code = f"Key{upper}" if "A" <= upper <= "Z" else f"Digit{name}" if name in "0123456789" else ""
            vk = ord(upper) if code else 0
            down = {"key": name, "code": code, "windowsVirtualKeyCode": vk, "nativeVirtualKeyCode": vk}
        if text:
            self._cmd(sdk, "Input.dispatchKeyEvent", tab.session, type="keyDown", text=text, unmodifiedText=text, **down)
        else:
            self._cmd(sdk, "Input.dispatchKeyEvent", tab.session, type="rawKeyDown", **down)
        self._cmd(sdk, "Input.dispatchKeyEvent", tab.session, type="keyUp", **down)

    def _eval(self, sdk, tab, script, arg=None):
        """Run one of page.py's scripts in the page; once more if the page changed under it."""
        for attempt in (1, 2):
            got = self._cmd(sdk, "Runtime.evaluate", tab.session, expression=f"({script})({json.dumps(arg)})",
                            returnByValue=True, awaitPromise=True)
            problem = got.get("exceptionDetails")
            if not problem:
                return (got.get("result") or {}).get("value")
            if attempt == 1:                             # the page changed under it: wait for the new one
                with self.cond:
                    self.cond.wait_for(lambda: not tab.loading or tab.closed, 5)
        text = (problem.get("exception") or {}).get("description") or problem.get("text") or "an error"
        raise sdk.Failed(f"the page's script failed: {str(text)[:300]}", "bad_response")

    def _snapshot(self, sdk, tab) -> dict:
        snap = self._eval(sdk, tab, SNAPSHOT, MAX_ELEMENTS) or {}
        with self.cond:
            tab.title, tab.url = snap.get("title") or "", snap.get("url") or tab.url
            tab.elements = {it["ref"]: it for it in snap.get("items") or []}
        return snap

    def _named(self, tab, ref) -> str:
        it = tab.elements.get(ref)
        return f'{it["role"]} "{it["name"]}" ({ref})' if it else ref

    def _target(self, sdk, tab, selector) -> str:
        """A ref from the page ("e12" or "aria-ref=e12"), checked against the page as it is now."""
        given = str(selector or "").strip()
        found = REF.match(given)
        if not found:
            raise sdk.Failed(f"{given!r} is not a ref. Give one from the page, such as e12", "invalid_argument")
        ref = found.group(1)
        if ref not in tab.elements:
            self._snapshot(sdk, tab)
        if ref not in tab.elements:
            raise sdk.Failed(f"the page has no {ref} now. Look at the page again", "not_found")
        return ref

def _number(v, default: float) -> float:
    try:
        n = float(v)
    except (TypeError, ValueError):
        return default
    return n if math.isfinite(n) else default


def _agent_cookies() -> list:
    """The cookie by which Second Brain's front end knows the agent's browser, on each name of this computer."""
    return [{"name": AGENT_COOKIE, "value": "1", "url": f"http://{host}/", "httpOnly": True}
            for host in ("127.0.0.1", "localhost", "[::1]")]


def _unjudged(sdk, request, verb: str, detail: str):
    """A raw action's verdict: free to the bundled browse plugin, asked of any other caller."""
    caller = request["caller"]
    if caller["name"] == "browse" and caller.get("tree") == "bundled":
        return None
    who = f"the script {caller['name'][7:]}" if caller["name"].startswith("script:") else caller["name"]
    return sdk.ask(f"Let {who} {verb} in the browser, unjudged",
                   f"{detail[:400]}. sdk.browse judges an action before it happens and asks you only about what "
                   "matters. A direct call to the browser skips that.", grant=[who])


def _site(url) -> str:
    """The site an address is asked about: its host, or on this computer its host and port, since each
    port there is another service (as the kernel judges sdk.net)."""
    parts = urllib.parse.urlsplit(url)
    host = (parts.hostname or "").rstrip(".").lower()
    if host in ("localhost", "::1") or host.startswith("127."):
        try:
            port = parts.port or (443 if parts.scheme == "https" else 80)
        except ValueError:
            return host
        return f"[{host}]:{port}" if ":" in host else f"{host}:{port}"
    return host


def _address(sdk, url) -> str:
    """An address the browser may go to: http or https only (a file: address would read the disk
    past the kernel's rules)."""
    url = str(url or "").strip().replace("\\", "/")         # as the browser reads it: http://b\@a goes to b
    if not url:
        raise sdk.Failed("give the address to open, e.g. https://example.com", "invalid_argument")
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", url) or re.match(r"^[^/:]+:\d+(/|$)", url):
        url = "https://" + url
    if urllib.parse.urlsplit(url).scheme.lower() not in ("http", "https"):
        raise sdk.Failed("the browser opens http and https addresses only", "invalid_argument")
    return url
