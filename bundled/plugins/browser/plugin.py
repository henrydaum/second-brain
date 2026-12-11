"""The browser: a headless Chrome, Edge, Chromium or Brave, driven through the SDK.

The plugin starts the browser the person already has (or the one the browser_path setting names)
with its own profile in the plugin's storage, and drives it over the DevTools protocol through
sdk.net.websocket. One thread of the plugin (the pump) reads everything the browser says.

The SDK follows Playwright's Page: new_page, goto, go_back, click, fill, press, select_option,
mouse_wheel, inner_text, title, url, screenshot, close, each with the tab first. A selector is a
ref from snapshot() ("e12", or Playwright's "aria-ref=e12"), and "body" for the whole page where
Playwright would take any selector.

There are no agent tools yet: plugins and scripts drive it through the SDK. Going to a new site by
an address (goto) asks the person, once per site and tab, as reaching a site with sdk.net.http
does. What a page sends is not judged: docs/BROWSER_PLAN.md says what was tried, and what was
learned.
"""

import base64
import hashlib
import json
import re
import time
import urllib.parse
from threading import Condition, Event, RLock

from kernel import Plugin, capability, handle, policy

from .page import FOCUS, FOCUS_ONLY, POINT, SELECT, SNAPSHOT, TEXT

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
         "--window-size=1280,900", "--password-store=basic", "--use-mock-keychain"]
QUIET = 0.5             # seconds without a request that make a page settled
LONG_REQUEST = 3        # a request open longer (a long poll, a stream) no longer keeps a page busy
MAX_ELEMENTS = 250
REF = re.compile(r"^(?:aria-ref=)?(e\d+)$")
KEYS = {"enter": ("Enter", 13, "\r"), "tab": ("Tab", 9, ""), "escape": ("Escape", 27, ""),
        "backspace": ("Backspace", 8, ""), "delete": ("Delete", 46, ""), "space": ("Space", 32, " "),
        "arrowup": ("ArrowUp", 38, ""), "arrowdown": ("ArrowDown", 40, ""), "arrowleft": ("ArrowLeft", 37, ""),
        "arrowright": ("ArrowRight", 39, ""), "pageup": ("PageUp", 33, ""), "pagedown": ("PageDown", 34, ""),
        "home": ("Home", 36, ""), "end": ("End", 35, "")}
KEY_NAMES = {"esc": "escape", "return": "enter", "up": "arrowup", "down": "arrowdown", "left": "arrowleft",
             "right": "arrowright", " ": "space"}


class Tab:
    """One page the plugin drives: its target in the browser, and the sessions that belong to it (the
    page, its frames and workers, a pop-up it opened)."""

    def __init__(self, key: str):
        self.key = key
        self.target = ""
        self.session = ""
        self.url, self.title = "about:blank", ""
        self.loading = set()           # frames loading
        self.inflight = {}             # request id -> when it began
        self.activity = 0.0            # when a request or load last began or ended
        self.notes = []                # what happened, for the next report
        self.visits = set()            # the sites the person let it go to by address
        self.elements = {}             # the last snapshot's elements by ref
        self.lock = RLock()            # one action at a time
        self.closed = False


class Browser(Plugin):
    name = "browser"
    description = "A headless web browser that plugins and scripts can drive."
    storage = True
    settings = {
        "browser_path": {"type": "string", "format": "file", "default": "",
                         "description": "The Chrome, Edge, Chromium or Brave program to run. Leave empty to use the "
                                        "first one found in the usual places."},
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
        Close it when done."""
        with self.cond:
            self.count += 1
            key = f"h{self.count}"
        return handle(self._tab(sdk, key))

    @capability("browser", label="go to an address in the browser")
    def goto(self, sdk, tab, url: str) -> dict:
        """Go to an address. Returns {url, title, notes, page}: where it ended, what the browser noticed on
        the way (a dialog answered, a pop-up), and the page as snapshot() gives it. Every action returns that."""
        url = _address(sdk, url)
        site = _site(url)
        with tab.lock:
            if site not in tab.visits:                 # an address typed in can carry data out: a new site asks
                sdk.browser.visit(site, url)
                tab.visits.add(site)
            got = self._cmd(sdk, "Page.navigate", tab.session, url=url)
            if got.get("errorText"):
                raise sdk.Failed(f"could not open {url}: {got['errorText']}", "unreachable", retryable=True)
            self._settle(tab, 20)
            return self._result(sdk, tab)

    @capability("browser", label="look at a page in the browser")
    def snapshot(self, sdk, tab) -> dict:
        """What is on the page: {title, url, items, more, text, scroll}. items are the elements one could
        click or type into, those in view first: {ref, role, name, value?, checked?, options?, to?,
        sensitive?, disabled?, inView}. A ref ("e12") names the element in click, type and select."""
        with tab.lock:
            return self._snapshot(sdk, tab)

    @capability("browser", label="click in the browser")
    def click(self, sdk, tab, selector: str) -> dict:
        """Click an element, given by its ref from snapshot() ("e12"). It is scrolled into view first."""
        with tab.lock:
            ref = self._target(sdk, tab, selector)
            point = self._eval(sdk, tab, POINT, ref)
            if point.get("error"):
                raise sdk.Failed(f"{ref} is {point['error']} now. Look at the page again", "not_found")
            if not point.get("ok"):
                raise sdk.Failed(f"{ref} is covered by {point.get('cover') or 'something else'}. Close what covers it "
                                 "first (often a cookie banner or a pop-up)", "conflict")
            for kind in ("mouseMoved", "mousePressed", "mouseReleased"):
                self._cmd(sdk, "Input.dispatchMouseEvent", tab.session, type=kind, x=point["x"], y=point["y"],
                          button="none" if kind == "mouseMoved" else "left", clickCount=0 if kind == "mouseMoved" else 1)
            self._settle(tab, 10)
            return self._result(sdk, tab)

    @capability("browser", label="type in the browser")
    def fill(self, sdk, tab, selector: str, value: str) -> dict:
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
            if text:
                self._cmd(sdk, "Input.insertText", tab.session, text=text)
            else:
                self._key(sdk, tab, "delete")
            self._settle(tab, 10)
            return self._result(sdk, tab)

    @capability("browser", label="press a key in the browser")
    def press(self, sdk, tab, selector: str, key: str) -> dict:
        """Focus an element, given by its ref, and press a key: Enter, Tab, Escape, Backspace, Delete,
        Space, an arrow, PageUp, PageDown, Home or End. selector "" presses it where the focus is
        (Playwright's keyboard.press)."""
        name = KEY_NAMES.get(str(key).strip().lower(), str(key).strip().lower())
        if name not in KEYS:
            raise sdk.Failed(f"no key named {key!r}. Known: {', '.join(k for k, _, _ in KEYS.values())}", "invalid_argument")
        with tab.lock:
            if str(selector or "").strip():
                ref = self._target(sdk, tab, selector)
                if self._eval(sdk, tab, FOCUS_ONLY, ref).get("error"):
                    raise sdk.Failed(f"{ref} is gone now. Look at the page again", "not_found")
            self._key(sdk, tab, name)
            self._settle(tab, 10)
            return self._result(sdk, tab)

    @capability("browser", label="choose from a list in the browser")
    def select_option(self, sdk, tab, selector: str, value: str) -> dict:
        """Choose an option of a drop-down list, given by its ref, by the option's value or its text (or a
        part of the text)."""
        with tab.lock:
            ref = self._target(sdk, tab, selector)
            got = self._eval(sdk, tab, SELECT, [ref, str(value)])
            if got.get("error"):
                more = f". Its options: {', '.join(got['options'])}" if got.get("options") else ""
                raise sdk.Failed(f"{self._named(tab, ref)}: {got['error']}{more}", "invalid_argument")
            self._settle(tab, 10)
            return self._result(sdk, tab)

    @capability("browser", label="scroll in the browser")
    def mouse_wheel(self, sdk, tab, delta_x: float, delta_y: float) -> dict:
        """Turn the mouse wheel over the middle of the page (Playwright's page.mouse.wheel): delta_y 700
        scrolls down by most of a screen, -700 up."""
        with tab.lock:
            self._cmd(sdk, "Input.dispatchMouseEvent", tab.session, type="mouseWheel", x=640, y=450,
                      deltaX=float(delta_x or 0), deltaY=float(delta_y or 0))
            self._settle(tab, 5)
            return self._result(sdk, tab)

    @capability("browser", label="go back in the browser")
    def go_back(self, sdk, tab) -> dict:
        """Go back one page."""
        with tab.lock:
            self._eval(sdk, tab, "() => history.back()")
            self._settle(tab, 20)
            return self._result(sdk, tab)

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
        """Close a tab opened with new_page()."""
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

    @policy("browser.visit")
    def visit_policy(self, sdk, request):
        args = request["args"]
        site = str(args.get("site") or "").lower()
        allowed = [str(h).lower().lstrip(".") for h in request["standing"]["allow"]]
        if site and any(site == h or site.endswith("." + h) for h in allowed):
            return None
        return sdk.ask(f"Let the browser go to {site}", f"{str(args.get('url') or site)[:300]} (a site covers its "
                       "subdomains, and the page's own links are always followed)", grant=[site] if site else None)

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
            started = sdk.proc.start([program, *FLAGS, f"--remote-debugging-port={port}", f"--user-data-dir={profile}",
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

    def _tab(self, sdk, key) -> Tab:
        """The tab of this key, opened if it is not."""
        self._ensure(sdk)
        with self.cond:
            tab = self.tabs.get(key)
            if tab is not None and not tab.closed:
                return tab
        target = self._cmd(sdk, "Target.createTarget", url="about:blank")["targetId"]
        tab = Tab(key)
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
            self._post(sdk, "Network.enable", child)
            if self.agent:
                self._post(sdk, "Network.setUserAgentOverride", child, userAgent=self.agent)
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
            self._note(tab, f'The page showed a {kind}: "{text}". The browser '
                            + ("answered OK." if accept else "dismissed it, as it asks for text."))

    def _watch(self, session, method, p):
        """Loading and network events: what tells a page is still busy."""
        with self.cond:
            tab = self.by_session.get(session)
            if tab is None:
                return
            now = time.monotonic()
            if method == "Network.requestWillBeSent":
                tab.inflight[p.get("requestId")] = now
                if len(tab.inflight) > 500:
                    tab.inflight = {k: t for k, t in tab.inflight.items() if now - t < 60}
            elif method in ("Network.loadingFinished", "Network.loadingFailed"):
                tab.inflight.pop(p.get("requestId"), None)
            elif method == "Page.frameStartedLoading" and session == tab.session:
                tab.loading.add(p.get("frameId"))
            elif method == "Page.frameStoppedLoading" and session == tab.session:
                tab.loading.discard(p.get("frameId"))
            elif method == "Page.frameNavigated" and session == tab.session and not p.get("frame", {}).get("parentId"):
                tab.url = p["frame"].get("url", tab.url)
            elif method == "Inspector.targetCrashed" and session == tab.session:
                tab.notes.append("The page crashed.")
                tab.loading.clear()
            else:
                return
            tab.activity = now
            self.cond.notify_all()

    # --- acting on a page ---------------------------------------------------------------------

    def _note(self, tab, text):
        """Something that happened on a tab, for the next action's result."""
        with self.cond:
            tab.notes.append(text)

    def _settle(self, tab, budget):
        """Wait until the page is quiet (nothing loading, no request begun for QUIET seconds), for at
        most budget seconds."""
        end = time.monotonic() + budget
        with self.cond:
            tab.activity = max(tab.activity, time.monotonic())
            while True:
                now = time.monotonic()
                busy = tab.loading or any(now - t < LONG_REQUEST for t in tab.inflight.values())
                if tab.closed or now >= end or (not busy and now - tab.activity >= QUIET):
                    return
                self.cond.wait(0.1)

    def _key(self, sdk, tab, name):
        key, vk, text = KEYS[name]
        down = {"key": " " if key == "Space" else key, "code": key, "windowsVirtualKeyCode": vk, "nativeVirtualKeyCode": vk}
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
            if attempt == 1:
                self._settle(tab, 5)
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

    def _result(self, sdk, tab) -> dict:
        snap = self._snapshot(sdk, tab)
        with self.cond:
            notes, tab.notes = tab.notes, []
        return {"url": snap.get("url"), "title": snap.get("title"), "notes": notes, "page": snap}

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
