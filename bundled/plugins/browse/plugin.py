"""Browse: the browser's actions as a person would describe them, judged before they happen.

The browser plugin (sdk.browser) drives a page: click this ref, type that text. This plugin is the
layer above it and the door scripts and the agent use. sdk.browse.click(tab, "the Add to cart button")
finds the element with the decision model, judges what clicking it would do, asks the person first
when it matters, and only then clicks. The browser's own acting methods ask the person when anything
but this plugin calls them, so going a layer down does not get round the judging.

What is judged, and how, is in risk.py: rules first, then the decision model's questions. The person
is asked through browse.confirm, a call of this plugin's own, so the kernel asks the question and keeps
"always" answers, one kind of action on one site at a time. A secret is never typed by the caller:
enter_secret asks the person for it, and everything this plugin returns has the secrets the person
typed hidden, in the forms a page turns them into too.

The layers: sdk.browser (the page), sdk.browse (judged actions), scripts that call it, and scripts
that import those (from scripts.shop import buy).
"""

import json
import re
import time
import urllib.parse
from threading import Lock

from kernel import Plugin, capability, policy

from . import risk
from .page import CONTEXT

REF = re.compile(r"^(?:aria-ref=)?(e\d+)$")
MOST_JUDGED = 500       # judgments kept, so the same action on the same page is judged once


class Browse(Plugin):
    name = "browse"
    description = "The browser's actions as a person would describe them, judged before they happen."
    requires = ["browser", "decision"]

    def on_load(self, sdk):
        self.lock = Lock()
        self.judged = {}        # (address, action) -> the kinds found, for a repeat on the same page
        self.secrets = []       # what the person typed into the browser, hidden in everything returned

    # --- tabs ------------------------------------------------------------------------------

    @capability("browse", label="open a page in the browser")
    def new_page(self, sdk):
        """A new, empty tab. It closes when every script holding it has ended, or with close()."""
        return sdk.browser.new_page()

    @capability("browse", label="open a page in the browser")
    def page(self, sdk, name: str):
        """The tab called name, opened if it is not: any script reaches it by name, and it stays open
        until close()."""
        return sdk.browser.page(name)

    @capability("browse", label="list the pages in the browser")
    def pages(self, sdk) -> list:
        """The named tabs open now: [{name, url}]."""
        return self._clean(sdk, sdk.browser.pages())

    @capability("browse", label="close a tab in the browser")
    def close(self, sdk, tab) -> bool:
        """Close a tab."""
        return sdk.browser.close(tab)

    # --- reading: free ---------------------------------------------------------------------

    @capability("browse", label="look at a page in the browser")
    def snapshot(self, sdk, tab) -> dict:
        """What is on the page: {title, url, items, more, text, scroll, notes}. items are what one can
        click or type into, in view first: {ref, role, name, value?, checked?, options?, to?, sensitive?,
        disabled?, inView}. notes say what happened since the last look (a dialog answered, a crash)."""
        return self._clean(sdk, sdk.browser.snapshot(tab))

    @capability("browse", label="read a page in the browser")
    def read(self, sdk, tab, target: str = "body") -> str:
        """The text of the page, or of one element (a ref, or what it is in words), as a person reads it."""
        ref = "body" if str(target or "").strip().lower() in ("", "body") else self._ref(sdk, tab, target)
        return self._clean(sdk, sdk.browser.inner_text(tab, ref))

    @capability("browse", label="read a page in the browser")
    def url(self, sdk, tab) -> str:
        """The page's address."""
        return self._clean(sdk, sdk.browser.url(tab))

    @capability("browse", label="read a page in the browser")
    def title(self, sdk, tab) -> str:
        """The page's title."""
        return self._clean(sdk, sdk.browser.title(tab))

    @capability("browse", label="take a screenshot in the browser")
    def screenshot(self, sdk, tab, path: str = "") -> str:
        """A PNG of what is in view, saved to path (a temporary file when none is given). Returns the path."""
        return sdk.browser.screenshot(tab, path)

    @capability("browse", label="look at a page in the browser")
    def find(self, sdk, tab, description: str) -> str:
        """The ref of the element description names ("the Add to cart button for the blue mug"), picked
        by the decision model from what the page lists. Fails with not_found when nothing on it fits."""
        description = str(description or "").strip()
        if not description:
            raise sdk.Failed("say what to find, e.g. \"the Sign in button\"", "invalid_argument")
        snap = sdk.browser.snapshot(tab, notes=False)
        options = {}
        for it in snap["items"][:254]:
            words = f'{it["role"]} "{it["name"]}"' + (f' holding "{it["value"]}"' if it.get("value") else "")
            options[it["ref"]] = words + ("" if it.get("inView") else " (out of view)")
        if not options:
            raise sdk.Failed("the page has nothing to click or type into. Wait for it, or scroll", "not_found")
        options["none"] = "nothing on the page is what `wanted` describes"
        state = {"page": {"address": snap["url"], "title": snap["title"]}, "wanted": description}
        picked = sdk.decision.choice(state, "Which element on the page is the one `wanted` describes?", options)
        if picked["choice"] == "none":
            raise sdk.Failed(f"nothing on the page is {description}. Look at it with snapshot", "not_found")
        return picked["choice"]

    @capability("browse", label="wait in the browser")
    def wait_for(self, sdk, tab, text: str = "", gone: str = "", url: str = "", timeout: float = 10.0) -> bool:
        """Wait until text is on the page, gone is no longer on it, and the address holds url (give any of
        them), as Playwright MCP's browser_wait_for. With none given, just wait timeout seconds. Fails with
        timeout after timeout seconds (at most 120)."""
        end = time.monotonic() + min(max(float(timeout), 0.0), 120.0)
        if not (text or gone or url):
            time.sleep(max(end - time.monotonic(), 0))
            return True
        while True:
            page = sdk.browser.inner_text(tab) if text or gone else ""
            if (not text or text in page) and (not gone or gone not in page) and (not url or url in sdk.browser.url(tab)):
                return True
            if time.monotonic() >= end:
                wanted = " and ".join(w for w in (text and f"{text!r} to appear", gone and f"{gone!r} to go",
                                                  url and f"the address to hold {url!r}") if w)
                raise sdk.Failed(f"waited {timeout} s for {wanted}", "timeout", retryable=True)
            time.sleep(0.1)

    # --- moving about: free (a new site by its address asks, in the browser) ------------------

    @capability("browse", label="go to an address in the browser")
    def navigate(self, sdk, tab, url: str) -> None:
        """Go to an address and wait for the page to load. The person is asked once per site and tab."""
        sdk.browser.goto(tab, url)

    @capability("browse", label="go back in the browser")
    def back(self, sdk, tab) -> None:
        """Go back one page, and wait for it to load."""
        sdk.browser.go_back(tab)

    @capability("browse", label="go forward in the browser")
    def forward(self, sdk, tab) -> None:
        """Go forward one page, and wait for it to load."""
        sdk.browser.go_forward(tab)

    @capability("browse", label="reload a page in the browser")
    def reload(self, sdk, tab) -> None:
        """Load the page again, and wait for it."""
        sdk.browser.reload(tab)

    @capability("browse", label="scroll in the browser")
    def scroll(self, sdk, tab, down: float = 700, right: float = 0) -> None:
        """Scroll: down 700 is most of a screen, -700 back up."""
        sdk.browser.mouse_wheel(tab, right, down)

    @capability("browse", label="point at something in the browser")
    def hover(self, sdk, tab, target: str) -> None:
        """Move the mouse over an element (a ref, or what it is in words), as for a menu that opens on hover."""
        sdk.browser.hover(tab, self._ref(sdk, tab, target))

    @capability("browse", label="choose from a list in the browser")
    def select(self, sdk, tab, target: str, value: str) -> None:
        """Choose an option of a drop-down list (a ref, or what it is in words), by its value or its text."""
        sdk.browser.select_option(tab, self._ref(sdk, tab, target), value)

    # --- acting: judged first --------------------------------------------------------------

    @capability("browse", label="click in the browser")
    def click(self, sdk, tab, target: str) -> None:
        """Click an element: a ref from snapshot ("e12"), or what it is in words ("the Place order
        button"). What clicking it would do is judged first, and the person is asked when it would enter
        a secret or change who can get in, spend money, act in their name, delete or end something, or
        move data across or bring in software (risk.py). It returns at once: wait for what the click
        leads to with wait_for."""
        ref = self._ref(sdk, tab, target)
        el = self._element(sdk, tab, ref)
        self._judge(sdk, tab, risk.click(el), el)
        sdk.browser.click(tab, ref)

    @capability("browse", label="click in the browser")
    def click_at(self, sdk, tab, x: float, y: float) -> None:
        """Click at a point of the page in view, in CSS pixels from its top left, for what has no ref: a
        canvas, a map, a game. Judged as a click on the element at that point."""
        el = self._element(sdk, tab, [float(x), float(y)])
        self._judge(sdk, tab, risk.click(el), el)
        sdk.browser.mouse_click(tab, x, y)

    @capability("browse", label="type in the browser")
    def type(self, sdk, tab, target: str, text: str, submit: bool = False) -> None:
        """Type text into a field (a ref, or what it is in words), replacing what is in it, and press Enter
        after when submit. A secret or data from elsewhere asks the person first, and so does what Enter
        sends. A password or card field is refused: use enter_secret, so the person types it."""
        text = str(text or "")
        ref = self._ref(sdk, tab, target)
        el = self._element(sdk, tab, ref)
        if el.get("sensitive"):
            raise sdk.Failed(f"{risk.named(el)} takes a password or a card number. Use enter_secret, so the person "
                             "types it and you never see it", "invalid_argument")
        self._judge(sdk, tab, risk.typing(el, text, submit), el)
        sdk.browser.fill(tab, ref, text)
        if submit:
            sdk.browser.press(tab, ref, "Enter")

    @capability("browse", label="press a key in the browser")
    def press(self, sdk, tab, key: str, target: str = "") -> None:
        """Press a key (Enter, Tab, Escape, Backspace, Delete, Space, an arrow, PageUp, PageDown, Home,
        End) on an element (a ref, or what it is in words), or where the focus is when target is "".
        Enter, which sends a form or a message, is judged as a click is; the other keys are free."""
        ref = self._ref(sdk, tab, target) if str(target or "").strip() else ""
        if str(key).strip().lower() in ("enter", "return", "space", " "):     # the keys that can send something
            el = self._element(sdk, tab, ref)
            self._judge(sdk, tab, risk.press(el, key), el)
        sdk.browser.press(tab, ref, key)

    @capability("browse", label="type a secret in the browser")
    def enter_secret(self, sdk, tab, target: str, what: str = "password") -> bool:
        """Have the person type a secret (what: "password", "card number", "one-time code") into a field
        (a ref, or what it is in words). They are asked for it, told the site and the field it goes into;
        neither the caller nor the agent ever sees it, and it is hidden in everything this plugin returns.
        Fails with cancelled when they give nothing."""
        ref = self._ref(sdk, tab, target)
        el = self._element(sdk, tab, ref)
        if not el.get("editable") and not el.get("sensitive"):
            raise sdk.Failed(f"{risk.named(el)} is not a field to type into", "invalid_argument")
        address = sdk.browser.url(tab)
        what = " ".join(str(what or "password").split())[:60]
        value = sdk.dialog.ask(f"Your {what} for {_site(address)}",
                               f"It is typed into {risk.named(el)} on {address[:200]}, and nowhere else. "
                               "The agent never sees it.", schema={"type": "string", "writeOnly": True})
        if not value:
            raise sdk.Failed(f"the person gave no {what}", "cancelled")
        with self.lock:
            self.secrets.append(str(value))
        sdk.browser.fill(tab, ref, str(value))
        sdk.browser.evaluate(tab, "(r) => document.querySelector(`[data-sb-ref=\"${r}\"]`)?.setAttribute('data-sb-secret', '')",
                             ref)                      # the snapshot shows the field as secret from now on
        return True

    @capability("browse", label="upload a file in the browser")
    def upload(self, sdk, tab, target: str, path: str) -> None:
        """Choose a file to upload in a file field, or the button or label that opens one (a ref, or what it
        is in words). The file is read through the SDK, so the usual rules about reading files hold, and
        sending it is judged as a click is."""
        sdk.fs.read_bytes(path, length=1)                      # may this caller read it at all: the kernel says
        found = sdk.fs.stat(path)
        if not found["is_file"]:
            raise sdk.Failed(f"{path} is not a file", "invalid_argument")
        ref = self._ref(sdk, tab, target)
        el = self._element(sdk, tab, ref)
        self._judge(sdk, tab, risk.upload(el, found["name"]), el)
        sdk.browser.set_input_files(tab, ref, [found["path"]])

    @capability("browse", label="run a script in a page in the browser")
    def evaluate(self, sdk, tab, expression: str, arg=None):
        """Run JavaScript in the page and return its value, as Playwright's page.evaluate: an expression,
        or a function called with arg. What it would do is judged first, as a click is."""
        self._judge(sdk, tab, risk.evaluate(str(expression), arg), None)
        return self._clean(sdk, sdk.browser.evaluate(tab, expression, arg))

    # --- the question to the person ------------------------------------------------------

    @capability("browse", label="act on a web page")
    def confirm(self, sdk, site: str, kinds: list, action: str = "") -> bool:
        """The question before an action that matters, as a call of its own so that the kernel asks it and
        keeps the person's "always" answers (one kind on one site). kinds are risk.KINDS' names. Returns
        True once allowed, and raises Denied otherwise. A script may call it to ask before something it
        judged itself."""
        return True

    @policy("browse.confirm")
    def confirm_policy(self, sdk, request):
        args = request["args"]
        site = str(args.get("site") or "a site")
        kinds = [k for k in args.get("kinds") or [] if k in risk.KINDS or k == "unjudged"] or ["unjudged"]
        grants = [f"{risk.phrase([k])} on {site}" for k in kinds]
        if all(g in request["standing"]["allow"] for g in grants):
            return None
        return sdk.ask(f"On {site}, let the browser {risk.phrase(kinds)}", str(args.get("action") or "")[:600],
                       grant=grants)

    # --- helpers -------------------------------------------------------------------------

    def _ref(self, sdk, tab, target) -> str:
        """A ref as given, or the one find() picks for words."""
        given = str(target or "").strip()
        found = REF.match(given)
        return found.group(1) if found else self.find(sdk, tab, given)

    def _element(self, sdk, tab, ref) -> dict:
        """What the element is (page.py's CONTEXT): the one at a point for [x, y], the focused one for ""."""
        el = sdk.browser.evaluate(tab, CONTEXT, ref)
        if not isinstance(el, dict) or el.get("error"):
            raise sdk.Failed(f"{ref or 'the focused element'} is gone now. Look at the page again", "not_found")
        return el

    def _judge(self, sdk, tab, act, element) -> None:
        """Ask the person first when the action is one they should decide on (risk.py says which)."""
        if act is None:
            return
        address, title = sdk.browser.url(tab), sdk.browser.title(tab)
        key = (address, act["action"])
        with self.lock:
            kinds = self.judged.get(key)
        if kinds is None:
            page = self._clean(sdk, {"address": address, "title": title})
            kinds = risk.judge(sdk, page, self._clean(sdk, act), self._clean(sdk, element))
            if "unjudged" not in kinds:
                with self.lock:
                    if len(self.judged) >= MOST_JUDGED:
                        self.judged.pop(next(iter(self.judged)))
                    self.judged[key] = kinds
        if kinds:
            sdk.browse.confirm(_site(address), kinds, self._clean(sdk, f"{act['action']}, on {address[:300]}"))

    def _clean(self, sdk, value):
        """value with every secret the person typed hidden: the kernel's way (sdk.config.hide), and the
        forms a page turns one into (in an address, escaped in JSON)."""
        value = sdk.config.hide(value)
        with self.lock:
            secrets = list(self.secrets)
        forms = {f for s in secrets for f in (s, urllib.parse.quote(s, safe=""), urllib.parse.quote_plus(s),
                                              json.dumps(s)[1:-1]) if len(f) >= 4}
        if not forms:
            return value

        def walk(v):
            if isinstance(v, str):
                for f in sorted(forms, key=len, reverse=True):
                    v = v.replace(f, "(secret)")
                return v
            if isinstance(v, dict):
                return {k: walk(x) for k, x in v.items()}
            if isinstance(v, list):
                return [walk(x) for x in v]
            return v
        return walk(value)


def _site(url) -> str:
    """The site an address is asked about, as the browser says it: its host, or on this computer its
    host and port."""
    parts = urllib.parse.urlsplit(str(url))
    host = (parts.hostname or "").rstrip(".").lower()
    if host in ("localhost", "::1") or host.startswith("127."):
        try:
            port = parts.port or (443 if parts.scheme == "https" else 80)
        except ValueError:
            return host
        return f"[{host}]:{port}" if ":" in host else f"{host}:{port}"
    return host or "this page"
