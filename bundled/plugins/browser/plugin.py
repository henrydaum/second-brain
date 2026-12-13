"""The browser: a headless Chrome, Edge, Chromium or Brave, driven through the SDK.

The plugin starts the browser the person already has (or the one the browser_path setting names)
with its own profile in the plugin's storage, and drives it over the DevTools protocol through
sdk.net.websocket. The low_memory setting starts it in about half the memory, for a capped container. One thread of the plugin (the pump) reads everything the browser says.

The SDK follows Playwright's Page: new_page, goto, go_back, go_forward, reload, click, hover, fill,
press, select_option, set_input_files, mouse_wheel, mouse_click, set_viewport_size, evaluate, inner_text, title, url,
screenshot, close, each with the tab first. A tab
from new_page closes when the last handle to it is let go; page(name) opens a named one instead,
which any script reaches by its name and which stays open until close(), and pages() lists them. A selector
is a ref from snapshot() ("e12", or Playwright's "aria-ref=e12"), and "body" for the whole page where
Playwright would take any selector. As in Playwright, goto and go_back wait for the page's load
event, and an action returns at once: waiting for what it leads to is the caller's.

This is the bottom layer. Scripts and the agent use sdk.browse (the browse plugin), which judges an
action before it happens and asks the person when it matters. The acting methods here (click, fill,
press Enter or Space, evaluate, mouse_click, set_input_files) are free only to browse and to the
person: anyone else calling them directly is asked by their policies, since nothing judges them. Going to a new site by an address (goto) asks the
person, once per site and tab, as reaching a site with sdk.net.http does. What a page sends is not
judged (docs/BROWSER_PLAN.md says what was tried). Its visits to this computer carry a cookie
(AGENT_COOKIE) by which Second Brain's own front end knows an agent's browser from the person.
"""

import base64
import hashlib
import json
import re
import time
import urllib.parse
from threading import Condition, Event, RLock

from kernel import Plugin, capability, handle, policy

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
         "--mute-audio"]                          # a page's sounds (a game, a video) never reach the speakers
MIDDLE = (640, 450)                       # of the window above
# The low_memory setting's flags. Measured on Windows 11 with Chrome, 2026-12-11 (private memory, 10 s after the
# load): a blank page 350 MB to 195, a Wikipedia article 490 to 325, BBC News 1,270 MB in 39 processes to 475 in 10.
# Most comes from one renderer for every site (no site isolation) and no GPU process.
LOW_MEMORY = ["--renderer-process-limit=1", "--disable-site-isolation-trials",
              "--disable-features=site-per-process,IsolateOrigins,Translate,OptimizationHints,MediaRouter",
              "--disable-gpu", "--disable-extensions", "--disable-background-networking", "--disable-component-update",
              "--disable-dev-shm-usage", "--js-flags=--max-old-space-size=256"]
LOAD_TIMEOUT = 30       # seconds goto and go_back wait for the load event (Playwright's default)
MOST_NOTES = 20         # what happened on a tab, kept until the next snapshot
MAX_ELEMENTS = 250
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

    def close(self):
        """The kernel calls this when the last handle to the tab is let go. It has no SDK to close the tab
        with here, so the plugin closes it at its next call."""
        if not self.name and self.orphans is not None:
            self.orphans.append(self)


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
    }

    def on_load(self, sdk):
        self.cond = Condition()
        self.starting = RLock()
        self.ready = Event()
        self.ws = None
        self.proc = None
        self.problem = ""
        self.agent = ""
        self.next_id = 0
        self.waiting = {}              # command id -> [Event, reply]
        self.tabs = {}                 # key -> Tab
        self.by_session = {}           # session id -> Tab
        self.by_target = {}            # target id -> Tab
        self.unclaimed = {}            # target id -> session id, for a page attached before it was claimed
        self.orphans = []              # tabs without a name whose handles were all let go: closed at the next call
        self.count = 0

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
        with tab.lock:
            snap = self._snapshot(sdk, tab)
        with self.cond:
            snap["notes"] = list(tab.notes)
            if notes:
                tab.notes = []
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
            shot = self._cmd(sdk, "Page.captureScreenshot", tab.session, format="png")["data"]
        path = str(path or "") or sdk.fs.temp(suffix=".png")
        sdk.fs.write_bytes(path, base64.b64decode(shot))
        return path

    @capability("browser", label="close a tab in the browser")
    def close(self, sdk, tab) -> bool:
        """Close a tab, from new_page() or page(name)."""
        with self.cond:
            self.tabs.pop(tab.key, None)
            tab.closed = True
        if tab.target and self.ws:
            self._post(sdk, "Target.closeTarget", targetId=tab.target)
        return True

    @capability("browser", label="go to a site in the browser")
    def visit(self, sdk, site: str, url: str = "") -> bool:
        """The question before the browser goes to an address on a site for the first time in a tab. A
        page's own links and redirects are free: only an address given to goto is asked about, since one
        the caller writes can carry what it read elsewhere. Returns True once
        allowed, and raises Denied otherwise."""
        return True

    # The acting methods are free to browse, which judges an action first, and to the person, whose own
    # calls are never judged. Anyone else is asked, with an "always" per caller (a game script, say).

    @policy("browser.click")
    def click_policy(self, sdk, request):
        return _unjudged(sdk, request, "click", f"click {request['args'].get('selector')}")

    @policy("browser.mouse_click")
    def mouse_click_policy(self, sdk, request):
        args = request["args"]
        return _unjudged(sdk, request, "click", f"click at {args.get('x')}, {args.get('y')}")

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

    @capability("browser", kind="auto_policy", covers=["browser.visit", "browser.click", "browser.mouse_click",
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
            flags = FLAGS + (LOW_MEMORY if self.settings.get("low_memory") else [])
            started = sdk.proc.start([program, *flags, f"--remote-debugging-port={port}", f"--user-data-dir={profile}",
                                      "about:blank"], label="the headless browser")
            self.proc = started["id"]
            url = self._address_of(sdk)
            self.ready.clear()
            self.problem = ""
            sdk.threading.start("_pump", {"url": url})
            self.ready.wait(20)
            if not self.ws:
                raise sdk.Failed(f"could not connect to the browser: {self.problem or 'it did not answer'}",
                                 "unavailable", retryable=True)
            self.agent = self._cmd(sdk, "Browser.getVersion").get("userAgent", "").replace("HeadlessChrome", "Chrome")
            self._cmd(sdk, "Browser.setDownloadBehavior", behavior="deny")
            self._cmd(sdk, "Storage.setCookies", cookies=[{"name": AGENT_COOKIE, "value": "1", "url": f"http://{host}/",
                                                           "httpOnly": True} for host in ("127.0.0.1", "localhost", "[::1]")])
            self._cmd(sdk, "Target.setAutoAttach", autoAttach=True, waitForDebuggerOnStart=True, flatten=True)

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

    def _address_of(self, sdk) -> str:
        """The browser's DevTools address, as it prints it once it listens ("DevTools listening on ws://...").
        With a port given, it writes no DevToolsActivePort file."""
        end = time.monotonic() + 20
        while time.monotonic() < end:
            status = sdk.proc.status(self.proc, tail=4000)
            said = re.search(r"DevTools listening on (ws://\S+)", str(status.get("output") or ""))
            if said:
                return said.group(1)
            if not status.get("running"):
                raise sdk.Failed(f"the browser stopped as it started: {str(status.get('output') or '').strip()[-500:]}",
                                 "unavailable")
            time.sleep(0.1)
        raise sdk.Failed("the browser did not start listening within 20 s", "timeout", retryable=True)

    def _tab(self, sdk, key, name="") -> Tab:
        """The tab of this key, opened if it is not."""
        self._ensure(sdk)
        with self.cond:
            tab = self.tabs.get(key)
            if tab is not None and not tab.closed:
                return tab
        target = self._cmd(sdk, "Target.createTarget", url="about:blank")["targetId"]
        tab = Tab(key, name, self.orphans)
        tab.target = target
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
        else:
            self._watch(session, method, p)

    def _attached(self, sdk, parent, p):
        """A page, frame or worker the browser attached: it belongs to a tab. A pop-up a tab opens is
        closed, and the tab goes where it would have gone."""
        info, child = p.get("targetInfo") or {}, p["sessionId"]
        kind, target = info.get("type"), info.get("targetId")
        popup = None
        with self.cond:
            tab = self.by_session.get(parent) if parent else self.by_target.get(target)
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
                self._post(sdk, "Emulation.setUserAgentOverride", child, userAgent=self.agent)
            self._post(sdk, "Target.setAutoAttach", child, autoAttach=True, waitForDebuggerOnStart=True, flatten=True)
        self._post(sdk, "Runtime.runIfWaitingForDebugger", child)

    def _detached(self, p):
        session = p.get("sessionId")
        with self.cond:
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
                    state = self._cmd(sdk, "Runtime.evaluate", tab.session, expression="document.readyState",
                                      returnByValue=True)
                    if (state.get("result") or {}).get("value") == "complete":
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
