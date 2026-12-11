"""The browser: a headless Chrome, Edge, Chromium or Brave that the agent drives, with a guard on
what the pages send.

The plugin starts the browser the person already has (or the one the browser_path setting names)
with its own profile in the plugin's storage, and drives it over the DevTools protocol through
sdk.net.websocket. One thread of the plugin (the pump) reads everything the browser says.

**The guard judges requests, not clicks.** Every request a page makes is paused before it leaves
the browser. Those that only read (GET, HEAD, OPTIONS) go at once, and so does going to an
address: reading is free, as everywhere in Second Brain. A request that writes (POST, PUT,
PATCH, DELETE) is judged in layers:

  0. Rules in code. Typing into a password, card or one-time-code field asks the person every time,
     and afterwards a write from that tab to any other site goes to the person.
  1. Noise goes free: beacons, security reports, GraphQL queries that only read.
  2. A write sent within HOLD_WINDOW seconds of an agent's action is held, and the decision
     model is asked about it (is it lasting, does it reach other people, spend money, change the
     account, and does it fit the action). Its secrets are hidden first. A write the page sends
     on its own, with no action before it, goes and is logged.
  3. What the model finds risky goes to the person, through browser.confirm, whose question
     offers "always" for that kind of change on that site. If the model cannot answer, the
     person is asked.

A refused request never reaches the site: a page sent by a form stays where it was, and a
script's request fails. Every judgment of a write is appended to judgments.jsonl in the plugin's
storage, with its secrets hidden.
"""

import base64
import json
import re
import time
import urllib.parse
from threading import Condition, Event, RLock

from kernel import Plugin, capability, handle, policy

from . import guard
from .page import FOCUS, POINT, SELECT, SNAPSHOT, TEXT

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
FLAGS = ["--headless=new", "--remote-debugging-port=0", "--no-first-run", "--no-default-browser-check",
         "--window-size=1280,900", "--password-store=basic", "--use-mock-keychain"]
HOLD_WINDOW = 15        # seconds after an action in which a write the page sends is held to be judged
HOLD_MOST = 60          # seconds a held write may wait for its judgment, then it is refused
QUIET = 0.5             # seconds without a request that make a page settled
LONG_REQUEST = 3        # a request open longer (a long poll, a stream) no longer keeps a page busy
MAX_ELEMENTS = 250
REF = re.compile(r"^e\d+$")
KEYS = {"enter": ("Enter", 13, "\r"), "tab": ("Tab", 9, ""), "escape": ("Escape", 27, ""),
        "backspace": ("Backspace", 8, ""), "delete": ("Delete", 46, ""), "space": ("Space", 32, " "),
        "arrowup": ("ArrowUp", 38, ""), "arrowdown": ("ArrowDown", 40, ""), "arrowleft": ("ArrowLeft", 37, ""),
        "arrowright": ("ArrowRight", 39, ""), "pageup": ("PageUp", 33, ""), "pagedown": ("PageDown", 34, ""),
        "home": ("Home", 36, ""), "end": ("End", 35, "")}
KEY_NAMES = {"esc": "escape", "return": "enter", "up": "arrowup", "down": "arrowdown", "left": "arrowleft",
             "right": "arrowright", " ": "space"}
ACTIONS = ("click", "type", "press", "select", "scroll", "back", "screenshot")


class Tab:
    """One page the plugin drives: its target in the browser, the sessions that belong to it (the
    page, its frames and workers, a pop-up it opened), and what the guard knows about it."""

    def __init__(self, key: str):
        self.key = key
        self.target = ""
        self.session = ""
        self.url, self.title = "about:blank", ""
        self.loading = set()           # frames loading
        self.inflight = {}             # request id -> when it began
        self.activity = 0.0            # when a request or load last began or ended
        self.acted = -HOLD_WINDOW      # when the agent last acted on the page
        self.action = ""               # what that action was, and why
        self.goal = ""
        self.held = []                 # writes paused for a judgment
        self.notes = []                # what happened, for the next report
        self.secrets = []              # what was typed into sensitive fields
        self.secret_sites = set()      # the sites it was typed on
        self.elements = {}             # the last snapshot's elements by ref
        self.lock = RLock()            # one action at a time
        self.closed = False


class Browser(Plugin):
    name = "browser"
    description = "A headless web browser the agent can drive, which asks the person before a page sends anything that matters."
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
    def open(self, sdk, url: str = "about:blank", goal: str = ""):
        """Open a new tab and go to url. Returns a handle for the other methods. Close it when done.

        Args:
            url: The address to open.
            goal: What the tab is for, in a sentence. The guard judges what the page sends against it.
        """
        with self.cond:
            self.count += 1
            key = f"h{self.count}"
        tab = self._tab(sdk, key)
        tab.goal = str(goal or "")
        if url and url != "about:blank":
            self.goto(sdk, tab, url)
        return handle(tab)

    @capability("browser", label="go to an address in the browser")
    def goto(self, sdk, tab, url: str) -> dict:
        """Go to an address. Returns {url, title, notes}."""
        url = _address(sdk, url)
        with tab.lock:
            self._judge_held(sdk, tab)
            got = self._cmd(sdk, "Page.navigate", tab.session, tab=tab, url=url)
            if got.get("errorText"):
                raise sdk.Failed(f"could not open {url}: {got['errorText']}", "unreachable", retryable=True)
            self._settle(sdk, tab, 20)
            return self._result(sdk, tab)

    @capability("browser", label="look at a page in the browser")
    def snapshot(self, sdk, tab) -> dict:
        """What is on the page: {title, url, items, more, text, scroll}. items are the elements one could
        click or type into, those in view first: {ref, role, name, value?, checked?, options?, to?,
        sensitive?, disabled?, inView}. A ref ("e12") names the element in click, type and select."""
        with tab.lock:
            self._judge_held(sdk, tab)
            return self._snapshot(sdk, tab)

    @capability("browser", label="click in the browser")
    def click(self, sdk, tab, target: str, why: str = "") -> dict:
        """Click an element, given by its ref from snapshot() or described in words.

        Args:
            target: A ref ("e12"), or a description ("the Sign in button"), which the decision model finds.
            why: Why, in a few words. The guard judges what the click sends against it.
        """
        with tab.lock:
            self._judge_held(sdk, tab)
            ref = self._target(sdk, tab, target)
            point = self._eval(sdk, tab, POINT, ref)
            if point.get("error"):
                raise sdk.Failed(f"{ref} is {point['error']} now. Look at the page again", "not_found")
            if not point.get("ok"):
                raise sdk.Failed(f"{ref} is covered by {point.get('cover') or 'something else'}. Close what covers it "
                                 "first (often a cookie banner or a pop-up)", "conflict")
            self._begin(tab, f"click {self._named(tab, ref)}", why)
            for kind in ("mouseMoved", "mousePressed", "mouseReleased"):
                self._cmd(sdk, "Input.dispatchMouseEvent", tab.session, tab=tab, type=kind, x=point["x"], y=point["y"],
                          button="none" if kind == "mouseMoved" else "left", clickCount=0 if kind == "mouseMoved" else 1)
            self._settle(sdk, tab, 10)
            return self._result(sdk, tab)

    @capability("browser", label="type in the browser")
    def type(self, sdk, tab, target: str, text: str, submit: bool = False, why: str = "") -> dict:
        """Type into a field, replacing what is in it. submit=True presses Enter after.

        Typing into a password, card or one-time-code field asks the person first, every time.

        Args:
            target: A ref ("e12"), or a description of the field.
            text: What to type. "" empties the field.
            submit: Press Enter after typing.
            why: Why, in a few words.
        """
        text = str(text or "")
        with tab.lock:
            self._judge_held(sdk, tab)
            ref = self._target(sdk, tab, target)
            field = self._eval(sdk, tab, FOCUS, ref)
            if field.get("error"):
                raise sdk.Failed(f"{ref} is {field['error']} now. Look at the page again", "not_found")
            if not field.get("typable"):
                raise sdk.Failed(f"{self._named(tab, ref)} is not a field to type into. Click it instead", "invalid_argument")
            site = _site(tab.url)
            shown = text[:200]
            if field.get("sensitive") and text:
                sdk.browser.confirm(site, "type into a password or card field",
                                    f"The agent wants to type into {self._named(tab, ref)} on {tab.url}"
                                    + (f", because {why}" if why else "") + ". What it types is hidden from the "
                                    "decision model and the log.", False)
                with self.cond:
                    tab.secrets.append(text)
                    tab.secret_sites.add(site)
                shown = "(hidden)"
            self._begin(tab, f'type "{shown}" into {self._named(tab, ref)}' + (" and press Enter" if submit else ""), why)
            if text:
                self._cmd(sdk, "Input.insertText", tab.session, tab=tab, text=text)
            else:
                self._key(sdk, tab, "delete")
            if submit:
                self._key(sdk, tab, "enter")
            self._settle(sdk, tab, 10)
            return self._result(sdk, tab)

    @capability("browser", label="press a key in the browser")
    def press(self, sdk, tab, key: str, why: str = "") -> dict:
        """Press a key in the page: Enter, Tab, Escape, Backspace, Delete, Space, an arrow, PageUp,
        PageDown, Home or End.

        Args:
            key: The key's name.
            why: Why, in a few words.
        """
        name = KEY_NAMES.get(str(key).strip().lower(), str(key).strip().lower())
        if name not in KEYS:
            raise sdk.Failed(f"no key named {key!r}. Known: {', '.join(k for k, _, _ in KEYS.values())}", "invalid_argument")
        with tab.lock:
            self._judge_held(sdk, tab)
            self._begin(tab, f"press {KEYS[name][0]}", why)
            self._key(sdk, tab, name)
            self._settle(sdk, tab, 10)
            return self._result(sdk, tab)

    @capability("browser", label="choose from a list in the browser")
    def select(self, sdk, tab, target: str, option: str, why: str = "") -> dict:
        """Choose an option of a drop-down list, by its text or value.

        Args:
            target: A ref ("e12"), or a description of the list.
            option: The option's text (or the start of it) or value.
            why: Why, in a few words.
        """
        with tab.lock:
            self._judge_held(sdk, tab)
            ref = self._target(sdk, tab, target)
            self._begin(tab, f'choose "{option}" in {self._named(tab, ref)}', why)
            got = self._eval(sdk, tab, SELECT, [ref, str(option)])
            if got.get("error"):
                more = f". Its options: {', '.join(got['options'])}" if got.get("options") else ""
                raise sdk.Failed(f"{self._named(tab, ref)}: {got['error']}{more}", "invalid_argument")
            self._settle(sdk, tab, 10)
            return self._result(sdk, tab)

    @capability("browser", label="scroll in the browser")
    def scroll(self, sdk, tab, direction: str = "down") -> dict:
        """Scroll the page by most of a screen: direction "down" or "up"."""
        sign = -1 if str(direction).lower().startswith("u") else 1
        with tab.lock:
            self._judge_held(sdk, tab)
            self._cmd(sdk, "Input.dispatchMouseEvent", tab.session, tab=tab, type="mouseWheel", x=640, y=450,
                      deltaX=0, deltaY=sign * 700)
            self._settle(sdk, tab, 5)
            return self._result(sdk, tab)

    @capability("browser", label="go back in the browser")
    def back(self, sdk, tab) -> dict:
        """Go back one page."""
        with tab.lock:
            self._judge_held(sdk, tab)
            self._eval(sdk, tab, "() => history.back()")
            self._settle(sdk, tab, 20)
            return self._result(sdk, tab)

    @capability("browser", label="read a page in the browser")
    def read(self, sdk, tab) -> dict:
        """The page's text as a person would read it: {title, url, text}."""
        with tab.lock:
            self._judge_held(sdk, tab)
            return self._eval(sdk, tab, TEXT)

    @capability("browser", label="take a screenshot in the browser")
    def screenshot(self, sdk, tab) -> str:
        """A PNG of what is in view. Returns its path (a temporary file)."""
        with tab.lock:
            shot = self._cmd(sdk, "Page.captureScreenshot", tab.session, tab=tab, format="png")["data"]
        path = sdk.fs.temp(suffix=".png")
        sdk.fs.write_bytes(path, base64.b64decode(shot))
        return path

    @capability("browser", label="find an element in the browser")
    def find(self, sdk, tab, description: str) -> str:
        """The ref of the element a description names, found by the decision model. Fails not_found
        when nothing on the page clearly matches."""
        with tab.lock:
            return self._find(sdk, tab, description)

    @capability("browser", label="close a tab in the browser")
    def close(self, sdk, tab) -> bool:
        """Close a tab opened with open()."""
        with self.cond:
            self.tabs.pop(tab.key, None)
            tab.closed = True
        if tab.target and self.ws:
            self._post(sdk, "Target.closeTarget", targetId=tab.target)
        return True

    @capability("browser", label="act on a web page")
    def confirm(self, sdk, site: str, change: str, detail: str = "", always: bool = True) -> bool:
        """The guard's question to the person, as a call of its own so that the kernel asks it and keeps
        the person's "always" answers: it returns True once allowed, and raises Denied otherwise."""
        return True

    @policy("browser.confirm")
    def confirm_policy(self, sdk, request):
        args = request["args"]
        site, change = str(args.get("site") or "a site"), str(args.get("change") or "make a change")
        title = f"On {site}, let the browser {change}"
        if args.get("always", True) is False:
            return sdk.ask(title, str(args.get("detail") or ""), always=False)
        return sdk.ask(title, str(args.get("detail") or ""), grant=[f"{change} on {site}"])

    # --- the agent's tools ------------------------------------------------------------------

    @capability("browser", kind="tool", label="open a page in the browser")
    def browse(self, sdk, url: str, why: str) -> str:
        """Open a web page in a real browser and see what is on it: the page's title, the elements you
        can act on, and the start of its text.

        Use it for pages that need JavaScript, signing in, filling forms or clicking through, and
        then browser_act and browser_read on the same page. To only read an article or
        documentation, fetch_url is quicker. Each conversation has one browser tab, and browse moves it.

        Elements are listed as [e12] role "name", with their value, where a link goes, or whether a
        box is checked. Give the ref (e12) to browser_act.

        Going to a page and reading it is always allowed. Whatever a page would send that changes
        something (a form, a post, a purchase, a deletion) is judged first, and the person is
        asked about what matters, so say truthfully in why what you are trying to do.

        Args:
            url: The address, e.g. "https://example.com". "https://" is added if missing.
            why: The task you are doing in this tab, in a sentence, e.g. "find the opening hours of the
                library". Everything the page sends is judged against it.
        """
        tab = self._tab(sdk, self._conversation_key(sdk))
        tab.goal = str(why or "")
        return self._report(self.goto(sdk, tab, url), tab)

    @capability("browser", kind="tool", label="act in the browser")
    def browser_act(self, sdk, action: str, target: str = "", text: str = "", why: str = "") -> str | dict:
        """Act on the page open in this conversation's browser tab (open one with browse first), and
        see the page after.

        Actions:
            click: click target.
            type: type text into target, replacing what is there. End text with a newline to press
                Enter after (to send a search, for example).
            press: press the key named in text (Enter, Tab, Escape, ArrowDown, PageDown...).
            select: choose the option named in text from the drop-down list target.
            scroll: scroll down, or up when text is "up".
            back: go back one page.
            screenshot: see the page as a picture (only if you can see pictures).

        A click or a typed Enter may make the page send something. What only reads goes at once,
        and what changes something is judged against why, and the person may be asked. If the person
        declines, the request does not reach the site and the result says so: do not try another
        way to do the same thing. Typing into a password or card field always asks the person.

        Args:
            action: One of click, type, press, select, scroll, back, screenshot.
            target: The element: its ref from the last page you saw (e12), or a short description
                ("the Search button") when no ref fits.
            text: What to type, the key to press, the option to choose, or the scroll direction.
            why: What this action is for, in a few words, e.g. "post the reply the person approved".
        """
        action = str(action or "").strip().lower()
        if action not in ACTIONS:
            raise sdk.Failed(f"action must be one of {', '.join(ACTIONS)}", "invalid_argument")
        tab = self.tabs.get(self._conversation_key(sdk))
        if tab is None or tab.closed:
            raise sdk.Failed("no page is open in this conversation. Open one with browse first", "not_found")
        text = "" if text is None else str(text)
        if action in ("click", "type", "select") and not str(target or "").strip():
            raise sdk.Failed(f"{action} needs a target: a ref such as e12, or a description", "invalid_argument")
        if action == "click":
            got = self.click(sdk, tab, target, why)
        elif action == "type":
            submit = text.endswith("\n")
            got = self.type(sdk, tab, target, text.rstrip("\n") if submit else text, submit, why)
        elif action == "press":
            got = self.press(sdk, tab, text or target, why)
        elif action == "select":
            got = self.select(sdk, tab, target, text, why)
        elif action == "scroll":
            got = self.scroll(sdk, tab, text or "down")
        elif action == "back":
            got = self.back(sdk, tab)
        else:
            path = self.screenshot(sdk, tab)
            return {"text": f"A picture of what is in view on {tab.url} is attached.", "attachments": [path]}
        return self._report(got, tab)

    @capability("browser", kind="tool", label="read a page in the browser")
    def browser_read(self, sdk, start: int = 0, max_chars: int = 8000) -> str:
        """Read the text of the page open in this conversation's browser tab, as a person would see
        it. Use it when browse or browser_act showed only the start of a long page.

        Args:
            start: Where to begin, in characters, for reading on (default 0).
            max_chars: The most characters to return (default 8000).
        """
        tab = self.tabs.get(self._conversation_key(sdk))
        if tab is None or tab.closed:
            raise sdk.Failed("no page is open in this conversation. Open one with browse first", "not_found")
        page = self.read(sdk, tab)
        text, start = page.get("text") or "", max(int(start or 0), 0)
        end = start + max(int(max_chars or 0), 200)
        lines = [f"Title: {page.get('title') or '(none)'}", f"Address: {page.get('url')}", "", text[start:end]]
        if end < len(text):
            lines.append(f"\n(The page has {len(text)} characters. Read on with start={end}.)")
        return "\n".join(lines)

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
            port_file = profile + "/DevToolsActivePort"
            if sdk.fs.exists(port_file):
                sdk.fs.delete(port_file)
            started = sdk.proc.start([program, *FLAGS, f"--user-data-dir={profile}", "about:blank"],
                                     label="the headless browser")
            self.proc = started["id"]
            url = self._address_of(sdk, port_file)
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

    def _address_of(self, sdk, port_file) -> str:
        """The browser's DevTools address, from the file it writes once it listens."""
        end = time.monotonic() + 20
        while time.monotonic() < end:
            if sdk.fs.exists(port_file):
                lines = sdk.fs.read(port_file).split()
                if len(lines) == 2:
                    return f"ws://127.0.0.1:{lines[0]}{lines[1]}"
            status = sdk.proc.status(self.proc)
            if not status.get("running"):
                raise sdk.Failed(f"the browser stopped as it started: {str(status.get('tail') or '').strip()[-500:]}",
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

    def _conversation_key(self, sdk) -> str:
        return "c:" + str(sdk.context.get("conversation") or "none")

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

    def _cmd(self, sdk, method, session=None, timeout=15, tab=None, **params) -> dict:
        """Send a command and wait for its reply. With a tab, writes it holds are judged meanwhile: a
        page can wait on its own request (a synchronous one) before it lets the command finish."""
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
        end = time.monotonic() + timeout
        while not slot[0].wait(0.1):
            if time.monotonic() > end:
                self.waiting.pop(n, None)
                raise sdk.Failed(f"the browser did not answer {method} within {timeout} s", "timeout", retryable=True)
            if tab is not None and tab.held:
                self._judge_held(sdk, tab)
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
        if method == "Fetch.requestPaused":
            self._paused(sdk, session, p)
        elif method == "Target.attachedToTarget":
            self._attached(sdk, session, p)
        elif method == "Target.detachedFromTarget":
            self._detached(p)
        elif method == "Page.javascriptDialogOpening":
            self._dialog(sdk, session, p)
        else:
            self._watch(session, method, p)

    def _attached(self, sdk, parent, p):
        """A page, frame or worker the browser attached: belongs to a tab, and is guarded before it runs."""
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
            with self.cond:
                tab.notes.append(f"The page opened {popup} in a new window, and this tab went there instead.")
            return
        if kind in ("page", "iframe", "worker", "shared_worker", "service_worker"):
            self._post(sdk, "Fetch.enable", child, patterns=[{"urlPattern": "*", "requestStage": "Request"}])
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
        or confirm is accepted (what the confirm leads to is judged like anything else the page
        sends); a prompt, which wants text, is dismissed."""
        kind, text = p.get("type", "alert"), str(p.get("message") or "")[:300]
        accept = kind != "prompt"
        self._post(sdk, "Page.handleJavaScriptDialog", session, accept=accept)
        with self.cond:
            tab = self.by_session.get(session)
            if tab is not None and kind != "beforeunload":
                tab.notes.append(f'The page showed a {kind}: "{text}". The browser '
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

    # --- the guard ----------------------------------------------------------------------------

    def _paused(self, sdk, session, p):
        """A request about to leave the browser (on the pump's thread: nothing here may wait)."""
        rid, request, kind = p["requestId"], p.get("request") or {}, p.get("resourceType", "")
        method = str(request.get("method") or "GET").upper()
        with self.cond:
            tab = self.by_session.get(session)
            if tab is not None:
                tab.activity = time.monotonic()
                self.cond.notify_all()
        if method in guard.SAFE_METHODS:
            self._post(sdk, "Fetch.continueRequest", session, requestId=rid)
            return
        s = guard.summary(request, kind, tab.secrets if tab else ())
        record = {"site": s["site"], "method": method, "to": s["to"], "kind": kind}
        if tab is None:
            self._post(sdk, "Fetch.failRequest", session, requestId=rid, errorReason="BlockedByClient")
            self._log(sdk, {**record, "verdict": "refused", "by": "rule", "why": "from a page no tab owns"})
            return
        noise = guard.noise(request, kind)
        if noise:
            self._post(sdk, "Fetch.continueRequest", session, requestId=rid)
            self._log(sdk, {**record, "verdict": "free", "by": "rule", "why": noise})
            return
        with self.cond:
            if time.monotonic() - tab.acted < HOLD_WINDOW or tab.secrets:
                tab.held.append({"id": rid, "session": session, "request": request, "kind": kind,
                                 "at": time.monotonic(), "action": tab.action if time.monotonic() - tab.acted < HOLD_WINDOW else ""})
                self.cond.notify_all()
                return
        self._post(sdk, "Fetch.continueRequest", session, requestId=rid)
        self._log(sdk, {**record, "verdict": "free", "by": "rule", "why": "the page sent it on its own, not after an action"})

    def _judge_held(self, sdk, tab):
        while True:
            with self.cond:
                if not tab.held:
                    return
                hold = tab.held.pop(0)
            self._judge(sdk, tab, hold)

    def _judge(self, sdk, tab, hold):
        """Judge one held write: rules, then the decision model, then the person."""
        s = guard.summary(hold["request"], hold["kind"], tab.secrets)
        action = hold["action"]
        record = {"site": s["site"], "method": s["method"], "to": s["to"], "kind": hold["kind"],
                  "action": _hide(action, tab.secrets), "goal": tab.goal}
        nouls, change, always, by, why = None, "", True, "model", ""
        if time.monotonic() - hold["at"] > HOLD_MOST:
            change, by, why = None, "rule", "it waited over a minute for a judgment"
        elif tab.secret_sites and s["site"] not in tab.secret_sites:
            change, always, by = "send data after a password was typed on another site", False, "rule"
        else:
            state = {"goal": tab.goal or "(not given)",
                     "action": _hide(action, tab.secrets) or "(none: the page sent this on its own)",
                     "page": {"site": _site(tab.url), "title": tab.title, "address": tab.url},
                     "request": {k: v for k, v in s.items() if k != "site"}}
            try:
                got = sdk.decision.answer(state, guard.QUESTIONS)
                nouls = {k: round(float(a.get("noul", 0)), 3) for k, a in got["answers"].items()}
                change = guard.change(nouls)
            except sdk.Failed as e:
                change, by = "make a change", "rule"
                why = f"the decision model could not answer ({e.code})"
        if change is None:
            allowed = False
        elif change:
            try:
                sdk.browser.confirm(s["site"], change, guard.detail(_hide(action, tab.secrets), s, nouls), always)
                allowed, by = True, by + " then person"
            except sdk.Failed as e:
                allowed, by = False, by + " then person"
                why = "nobody was there to allow it" if e.code == "unattended" else "the person declined" \
                    if e.code == "refused" else f"it could not be asked ({e.code})"
        else:
            allowed = True
        if allowed:
            self._post(sdk, "Fetch.continueRequest", hold["session"], requestId=hold["id"])
        elif hold["kind"] == "Document":
            self._post(sdk, "Fetch.fulfillRequest", hold["session"], requestId=hold["id"], responseCode=204,
                       responseHeaders=[], body="")
        else:
            self._post(sdk, "Fetch.failRequest", hold["session"], requestId=hold["id"], errorReason="BlockedByClient")
        where = f"{s['method']} {s['to']}"
        with self.cond:
            if not allowed:
                tab.notes.append(f"STOPPED: the page would have sent {where}, and {why or 'it was refused'}. It did "
                                 "not reach the site, so whatever it was meant to do did not happen.")
            elif "person" in by:
                tab.notes.append(f"Sent {where}, which the person allowed ({change}).")
            else:
                tab.notes.append(f"Sent {where}.")
            tab.activity = time.monotonic()
            self.cond.notify_all()
        self._log(sdk, {**record, "verdict": "allowed" if allowed else "refused", "by": by, "change": change or "",
                        "scores": nouls, "why": why})

    def _log(self, sdk, record):
        record = {"at": time.strftime("%Y-%m-%d %H:%M:%S"), **record}
        try:
            sdk.fs.write(sdk.paths.get("storage").rstrip("/\\") + "/judgments.jsonl", json.dumps(record) + "\n",
                         mode="append")
        except sdk.Failed as e:
            sdk.log.warning(f"browser: could not log a judgment: {e.error}")

    # --- acting on a page ---------------------------------------------------------------------

    def _begin(self, tab, what, why):
        with self.cond:
            tab.acted = tab.activity = time.monotonic()
            tab.action = what + (f", because {why}" if why else "")

    def _settle(self, sdk, tab, budget):
        """Wait until the page is quiet (nothing loading, no request begun for QUIET seconds, nothing
        held), judging held writes as they come, for at most budget seconds."""
        end = time.monotonic() + budget
        with self.cond:
            tab.activity = max(tab.activity, time.monotonic())
        while True:
            self._judge_held(sdk, tab)
            with self.cond:
                now = time.monotonic()
                busy = tab.loading or tab.held or any(now - t < LONG_REQUEST for t in tab.inflight.values())
                if tab.closed or now >= end or (not busy and now - tab.activity >= QUIET):
                    return
                self.cond.wait(0.1)

    def _key(self, sdk, tab, name):
        key, vk, text = KEYS[name]
        down = {"key": " " if key == "Space" else key, "code": key, "windowsVirtualKeyCode": vk, "nativeVirtualKeyCode": vk}
        if text:
            self._cmd(sdk, "Input.dispatchKeyEvent", tab.session, tab=tab, type="keyDown", text=text, unmodifiedText=text, **down)
        else:
            self._cmd(sdk, "Input.dispatchKeyEvent", tab.session, tab=tab, type="rawKeyDown", **down)
        self._cmd(sdk, "Input.dispatchKeyEvent", tab.session, tab=tab, type="keyUp", **down)

    def _eval(self, sdk, tab, script, arg=None):
        """Run one of page.py's scripts in the page; once more if the page changed under it."""
        for attempt in (1, 2):
            got = self._cmd(sdk, "Runtime.evaluate", tab.session, tab=tab, expression=f"({script})({json.dumps(arg)})",
                            returnByValue=True, awaitPromise=True)
            problem = got.get("exceptionDetails")
            if not problem:
                return (got.get("result") or {}).get("value")
            if attempt == 1:
                self._settle(sdk, tab, 5)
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

    def _target(self, sdk, tab, target) -> str:
        target = str(target or "").strip()
        if REF.match(target):
            if target not in tab.elements:
                self._snapshot(sdk, tab)
            return target
        return self._find(sdk, tab, target)

    def _find(self, sdk, tab, description):
        """The decision model picks the element a description names, then checks its own pick."""
        description = str(description or "").strip()
        if not description:
            raise sdk.Failed("say which element: a ref such as e12, or a description", "invalid_argument")
        items = (self._snapshot(sdk, tab).get("items") or [])[:255]
        if not items:
            raise sdk.Failed("the page has nothing to click or type into", "not_found")
        options = {it["ref"]: _line(it) for it in items}
        page = {"title": tab.title, "address": tab.url}
        try:
            if len(options) == 1:
                ref = next(iter(options))
            else:
                pick = sdk.decision.answer({"page": page, "wanted": description}, {"pick": {
                    "type": "choice", "instructions": "Which element of `page` is the one `wanted` describes?",
                    "criteria": options}})
                ref = pick["answers"]["pick"]["choice"]
            check = sdk.decision.answer({"page": page, "wanted": description, "element": options[ref]}, {"same": {
                "type": "noul", "instructions": "Is `element` the element of the page that `wanted` describes?"}})
        except sdk.Failed as e:
            raise sdk.Failed(f"could not find \"{description}\" without the decision model ({e.code}). Give the "
                             "element's ref from the page instead", "unavailable") from None
        if float(check["answers"]["same"]["noul"]) < 0.5:
            raise sdk.Failed(f'nothing on the page clearly is "{description}". The closest is {ref}, '
                             f"{options[ref]}. Give a ref from the page instead", "not_found")
        return ref

    def _result(self, sdk, tab) -> dict:
        snap = self._snapshot(sdk, tab)
        with self.cond:
            notes, tab.notes = tab.notes, []
        return {"url": snap.get("url"), "title": snap.get("title"), "notes": notes, "page": snap}

    def _report(self, got, tab) -> str:
        """A result as the agent reads it: what happened, then the page."""
        snap = got.get("page") or {}
        lines = list(got.get("notes") or [])
        lines += [f"Title: {snap.get('title') or '(none)'}", f"Address: {snap.get('url')}", ""]
        scroll = snap.get("scroll") or {}
        if scroll.get("height", 0) > scroll.get("view", 0) + 10:
            seen = min(100, round((scroll["y"] + scroll["view"]) * 100 / scroll["height"]))
            lines.append(f"(Scrolled to {seen}% of the page.)")
        items = snap.get("items") or []
        lines.append("Elements (in view first):" if items else "No elements to act on.")
        lines += [f"[{it['ref']}] {_line(it)}" for it in items]
        if snap.get("more"):
            lines.append(f"({snap['more']} more elements. Scroll to reach them.)")
        text = (snap.get("text") or "").strip()
        if text:
            lines += ["", "Text:", text]
            if snap.get("textLength", 0) > len(snap.get("text") or ""):
                lines.append(f"(The page has {snap['textLength']} characters of text, and browser_read reads it all.)")
        return "\n".join(lines)


def _line(it) -> str:
    parts = [f'{it["role"]} "{it["name"]}"']
    if it.get("value"):
        parts.append(f'= "{it["value"]}"')
    if "checked" in it:
        parts.append("(checked)" if it["checked"] else "(not checked)")
    if it.get("options"):
        parts.append("options: " + ", ".join(it["options"]))
    if it.get("to"):
        parts.append(f"to {it['to']}")
    if it.get("sensitive"):
        parts.append("(password or card field)")
    if it.get("disabled"):
        parts.append("(disabled)")
    if not it.get("inView"):
        parts.append("(out of view)")
    return " ".join(parts)


def _site(url) -> str:
    return (urllib.parse.urlsplit(str(url or "")).hostname or "").lower()


def _hide(text, secrets) -> str:
    for s in secrets:
        if s:
            text = text.replace(s, "(hidden)")
    return text


def _address(sdk, url) -> str:
    """An address the browser may go to: http or https only (a file: address would read the disk
    past the kernel's rules)."""
    url = str(url or "").strip()
    if not url:
        raise sdk.Failed("give the address to open, e.g. https://example.com", "invalid_argument")
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", url) or re.match(r"^[^/:]+:\d+(/|$)", url):
        url = "https://" + url
    if urllib.parse.urlsplit(url).scheme.lower() not in ("http", "https"):
        raise sdk.Failed("the browser opens http and https addresses only", "invalid_argument")
    return url
