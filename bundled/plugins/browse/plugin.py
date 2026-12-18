"""Browse: the browser's actions as a person would describe them, judged before they happen.

The browser plugin (sdk.browser) drives a page: click this ref, type that text. This plugin is the
layer above it and the door scripts and the agent use. sdk.browse.click(tab, "the Add to cart button")
finds the element with the decision model, has what clicking it would do judged, and only then clicks.
The browser's own acting methods ask the person when anything but this plugin calls them, so going a
layer down does not get round the judging.

What is judged, and how, is in risk.py. Its rules free what changes nothing (a checkbox, a field, a
link to another page of the site). The rest goes through browse.act, a call of this plugin's own, so the
kernel asks the person and keeps their "always" answers (one action on one site), and in the auto
approval mode browse's auto policy (judge) answers in their place: the decision model scores the action
for the five kinds, and it asks the person when one reaches the line for their caution. A secret is
never typed by the caller: enter_secret asks the person for it, and everything this plugin returns has
the secrets the person typed hidden, in the forms a page turns them into too.

The layers: sdk.browser (the page), sdk.browse (judged actions), scripts that call it, and scripts
that import those (from scripts.shop import buy).
"""

import json
import re
import time
import urllib.parse
from threading import Lock
from typing import Literal

from kernel import Plugin, capability, policy

from . import risk, view
from .page import BLOCK_TEXT, BLOCKS, CENTER, CONTEXT, CSS_REF, CSS_TEXT

REF = re.compile(r"^(?:aria-ref=)?(e\d+)$")
MOST_JUDGED = 500       # judgments kept, so the same action on the same page is scored once
MOST_TOLD = 200         # tool calls whose notes wait for told(), should one never be answered
SETTLE = 3              # seconds the agent's tool waits, at most, for what an action led to before it looks again
MOST_BLOCKS = 80        # headings, lists and tables read() offers the decision model besides the controls
FITS = 950              # characters of an element the question carries whole (the kernel cuts an argument at 1,000)


class Browse(Plugin):
    name = "browse"
    description = "The browser's actions as a person would describe them, judged before they happen."
    requires = ["browser", "decision"]

    def on_load(self, sdk):
        self.lock = Lock()
        self.judged = {}        # (address, action) -> the decision model's scores, for a repeat on the same page
        self.passed = set()     # (tool call, site, action) the auto policy let through, which nobody was asked about
        self.secrets = []       # what the person typed into the browser, hidden in everything returned
        self.told = {}          # a tool call (its ToolCalled node) -> what told() says to the agent after it
        self.shown = set()      # (conversation, tab) whose chat was shown the tab live (page)

    # --- tabs ------------------------------------------------------------------------------

    @capability("browse", label="open a page in the browser")
    def new_page(self, sdk):
        """A new, empty tab. It closes when every script holding it has ended, or with close()."""
        return sdk.browser.new_page()

    @capability("browse", label="open a page in the browser")
    def page(self, sdk, name: str, show: bool = True):
        """The tab called name, opened if it is not: any script reaches it by name, and it stays open
        until close(). In the agent's turn the chat shows the person the tab live, where the call is, the first
        time the agent (or its script) uses it in that conversation, and again once it was opened anew (a tab
        of the person's too). show=False for work they need not watch."""
        fresh = show and name not in {t["name"] for t in self.pages(sdk)}
        tab = sdk.browser.page(name)
        if show:
            self._show(sdk, name, fresh)
        return tab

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
        """The text of the page, or of one part of it, as a person reads it: a ref, a CSS selector
        ("css:#price"), or what it is in words ("the ingredients list", "the shipping section"). Words find
        a control, a heading's section, a list or a table."""
        given = str(target or "").strip()
        if given.lower() in ("", "body"):
            return self._clean(sdk, sdk.browser.inner_text(tab, "body"))
        if given.lower().startswith("css:"):
            text = sdk.browser.evaluate(tab, CSS_TEXT, given[4:].strip())
            if text is None:
                raise sdk.Failed(f"nothing on the page matches {given!r}", "not_found")
            return self._clean(sdk, text)
        if REF.match(given):
            return self._clean(sdk, sdk.browser.inner_text(tab, REF.match(given).group(1)))
        blocks = sdk.browser.evaluate(tab, BLOCKS, MOST_BLOCKS) or []
        picked = self._pick(sdk, tab, given, {b["ref"]: b["what"] for b in blocks})
        if picked.startswith("b"):
            text = sdk.browser.evaluate(tab, BLOCK_TEXT, picked)
            if text is None:
                raise sdk.Failed(f"{given} is gone now. Look at the page again", "not_found")
            return self._clean(sdk, text)
        return self._clean(sdk, sdk.browser.inner_text(tab, picked))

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
        by the decision model from what the page lists, or the one a CSS selector names ("css:#cart").
        Fails with not_found when nothing on it fits."""
        if str(description or "").strip().lower().startswith("css:"):
            return self._ref(sdk, tab, description)
        return self._pick(sdk, tab, description)

    def _pick(self, sdk, tab, description, more=None) -> str:
        """The ref of what description names, the decision model choosing among the page's controls and
        more ({ref: what it is}: read()'s headings, lists and tables)."""
        description = str(description or "").strip()
        if not description:
            raise sdk.Failed("say what to find, e.g. \"the Sign in button\"", "invalid_argument")
        snap = sdk.browser.snapshot(tab, notes=False)
        options = {}
        for it in snap["items"][:254 - len(more or {})]:
            words = f'{it["role"]} "{it["name"]}"' + (f' holding "{it["value"]}"' if it.get("value") else "")
            options[it["ref"]] = words + ("" if it.get("inView") else " (out of view)")
        options.update(more or {})
        if not options:
            raise sdk.Failed("the page has nothing to click or type into. Wait for it, or scroll", "not_found")
        options["none"] = "nothing on the page is what `wanted` describes"
        state = {"page": {"address": snap["url"], "title": snap["title"]}, "wanted": description}
        picked = sdk.decision.choice(state, "Which element on the page is the one `wanted` describes?", options)
        if picked["choice"] == "none":
            raise sdk.Failed(f"nothing on the page is {description}. Look at it with snapshot", "not_found")
        return picked["choice"]

    @capability("browse", label="wait in the browser")
    def wait_for(self, sdk, tab, text: str = "", gone: str = "", url: str = "", until: str = "",
                 steady: float = 0.0, timeout: float = 10.0):
        """Wait until text is on the page, gone is no longer on it, the address holds url, and until (a
        JavaScript function, "() => document.querySelectorAll('.result').length >= 10") returns something
        truthy, for whichever are given. With steady, wait until until's value (or with no until, the page's
        text) has stayed the same for that many seconds: an animation over, a list done filling in. Returns
        until's last value when until is given, else True. With nothing given, just wait timeout seconds.
        Fails with timeout after timeout seconds (at most 120). until is judged once, as evaluate is."""
        end = time.monotonic() + min(max(float(timeout), 0.0), 120.0)
        steady = min(max(float(steady or 0), 0.0), 60.0)
        if not (text or gone or url or until or steady):
            time.sleep(max(end - time.monotonic(), 0))
            return True
        if until:
            self._judge(sdk, tab, risk.evaluate(str(until), None), None)
        held, since = object(), time.monotonic()
        while True:
            page = sdk.browser.inner_text(tab) if text or gone or (steady and not until) else ""
            value = self._clean(sdk, sdk.browser.evaluate(tab, until)) if until else page
            if steady and value != held:
                held, since = value, time.monotonic()
            if ((not text or text in page) and (not gone or gone not in page) and (not url or url in sdk.browser.url(tab))
                    and (not until or value) and time.monotonic() - since >= steady):
                return value if until else True
            if time.monotonic() >= end:
                wanted = " and ".join(w for w in (text and f"{text!r} to appear", gone and f"{gone!r} to go",
                                                  url and f"the address to hold {url!r}",
                                                  until and "until to return something true",
                                                  steady and f"it to hold still for {steady:g} s") if w)
                raise sdk.Failed(f"waited {timeout} s for {wanted}", "timeout", retryable=True)
            time.sleep(0.05 if until else 0.1)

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

    @capability("browse", label="look at a page in the browser")
    def resize(self, sdk, tab, width: int, height: int, mobile: bool = False) -> None:
        """Show the tab's pages at width by height pixels, as Playwright MCP's browser_resize; with mobile, as
        a phone shows them (390 by 844, mobile=True, is a common phone). 0 by 0 is the usual size again."""
        sdk.browser.set_viewport_size(tab, width, height, mobile)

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
        button"). Unless the rules find it changes nothing, the click is judged first (browse.act): the
        person is asked, or in the auto approval mode the decision model judges whether it would enter a
        secret or change who can get in, spend money, act in their name, delete or end something, or move
        data across or bring in software (risk.py). It returns at once: wait for what the click leads to
        with wait_for."""
        ref = self._ref(sdk, tab, target)
        el = self._element(sdk, tab, ref)
        self._judge(sdk, tab, risk.click(el, sdk.browser.url(tab)), el)
        sdk.browser.click(tab, ref)

    @capability("browse", label="click in the browser")
    def click_at(self, sdk, tab, x: float, y: float) -> None:
        """Click at a point of the page in view, in CSS pixels from its top left, for what has no ref: a
        canvas, a map, a game. Judged as a click on the element at that point."""
        el = self._element(sdk, tab, [float(x), float(y)])
        self._judge(sdk, tab, risk.click(el, sdk.browser.url(tab)), el)
        sdk.browser.mouse_click(tab, x, y)

    @capability("browse", label="drag in the browser")
    def drag(self, sdk, tab, target: str = "", to: str = "", x: float | None = None, y: float | None = None,
             to_x: float | None = None, to_y: float | None = None) -> None:
        """Press the mouse on something, move it and let go: a slider, a list to reorder, a map, a puzzle
        piece. It starts on target (a ref, words or a CSS selector) or at the point x, y, and ends on to or at
        the point to_x, to_y (CSS pixels from the view's top left, as a screenshot shows them). Judged as a
        click on what it picks up, with where it lets go."""
        start = self._spot(sdk, tab, target, x, y, "start")
        end = self._spot(sdk, tab, to, to_x, to_y, "end")
        el = self._element(sdk, tab, start)
        try:
            dropped = self._element(sdk, tab, end)
        except sdk.Failed:                             # let go outside the page in view
            dropped = {}
        self._judge(sdk, tab, risk.drag(el, dropped), el)
        sdk.browser.mouse_drag(tab, start[0], start[1], end[0], end[1])

    @capability("browse", label="type in the browser")
    def type(self, sdk, tab, target: str, text: str, submit: bool = False) -> None:
        """Type text into a field (a ref, or what it is in words), replacing what is in it, and press Enter
        after when submit. What is typed is judged first (a secret, or data from elsewhere), and what Enter
        sends is judged as a click is. A password or card field is refused: use enter_secret, so the person
        types it."""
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
        End, or one character for a page's shortcut: "r", "5", "/") on an element (a ref, or what it is in
        words), or where the focus is when target is "". Enter and Space, which send a form or press a
        button, are judged as a click is; the other keys are free. To type text, use type."""
        ref = self._ref(sdk, tab, target) if str(target or "").strip() else ""
        if (str(key) if str(key) == " " else str(key).strip().lower()) in ("enter", "return", "space", " "):   # what can send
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
        self._tell(sdk, f"The person typed their {what} for {_site(address)} into the page when asked. You never see it.")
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

    # --- the judging ---------------------------------------------------------------------

    @capability("browse", label="act on a web page")
    def act(self, sdk, site: str, action: str, page: dict | None = None, element: dict | None = None,
            questions: list | None = None, known: list | None = None) -> bool:
        """The approval before an action that could send something, as a call of its own: the kernel asks
        the person, keeps their "always" answers (one action on one site), and in the auto approval mode
        lets browse's auto policy (judge) answer in their place. action is the action in words ('click the
        button "Place order"'), page {address, title}, element what it acts on (page.py's CONTEXT),
        questions what to ask the decision model about it (risk.QUESTIONS' names), and known the kinds
        (risk.KINDS) the rules already found it is. Returns True once allowed, and raises Denied otherwise.
        A script may call it to ask before something it judged itself."""
        return True

    @policy("browse.act")
    def act_policy(self, sdk, request):
        args = request["args"]
        site = " ".join(str(args.get("site") or "a site").split())[:200]
        action = " ".join(str(args.get("action") or "act").split())
        page = args.get("page") if isinstance(args.get("page"), dict) else {}
        return sdk.ask(f"On {site}, let the browser {action[:200]}",
                       f"{action[:900]}, on {str(page.get('address') or site)[:300]}", grant=[f"{action[:300]} on {site}"])

    @capability("browse", kind="auto_policy", covers=["browse.act"])
    def judge(self, sdk, question: dict, caution: str, situation: dict) -> dict:
        """In the auto approval mode, whether an action the rules did not free can go ahead without the person:
        it asks them when the rules already know what kind of action it is, or when the decision model's score
        for one of the kinds it was asked about reaches the line for their caution (risk.CAUTION) and the model
        does not find that the person asked for it, in what they said (situation's person_said)."""
        args = question.get("args") or {}
        site, action = str(args.get("site") or ""), str(args.get("action") or "")
        known = [k for k in args.get("known") or [] if k in risk.KINDS]
        if known:
            return {"answer": "ask", "why": f"it would {risk.phrase(known)}"}
        page = args.get("page") if isinstance(args.get("page"), dict) else {"address": site}
        asked = args.get("questions") if isinstance(args.get("questions"), list) else list(risk.KINDS)
        said = risk.said(situation)
        key = (str(page.get("address")), action, json.dumps(args.get("element"), sort_keys=True, default=str),
               tuple(map(str, asked)), tuple(map(str, said)))
        with self.lock:
            judged = self.judged.get(key)
        if judged is None:
            judged = risk.scores(sdk, page, action, args.get("element"), asked, said)
            with self.lock:
                if len(self.judged) >= MOST_JUDGED:
                    self.judged.pop(next(iter(self.judged)))
                self.judged[key] = judged
        scores, wanted = judged
        line = risk.CAUTION.get(caution, risk.CAUTION["normal"])
        found = [k for k, score in scores.items() if score >= line]
        shown = (", ".join(f"{k} {score:.2f}" for k, score in scores.items()) or "nothing to ask the model") + f", asked {wanted:.2f}"
        if found and wanted < risk.ASKED_LINE:
            return {"answer": "ask", "why": f"it may {risk.phrase(found)}", "scores": f"{shown}; caution {caution}"}
        with self.lock:
            if len(self.passed) >= MOST_TOLD:
                self.passed.clear()                   # acts never answered: dropping them costs a note at most
            self.passed.add(((question.get("context") or {}).get("call"), site, action))
        why = "you asked for it" if found else f"no kind reached {line}"
        return {"answer": "allow", "why": why, "scores": f"{shown}; caution {caution}"}

    # --- the agent's tool ---------------------------------------------------------------------

    @capability("browse", kind="tool", label="use the web browser")
    def browser(self, sdk, action: Literal["navigate", "navigate_back", "navigate_forward", "reload", "snapshot",
                                           "click", "drag", "type", "press_key", "hover", "select_option", "scroll",
                                           "file_upload", "enter_secret", "wait_for", "read", "evaluate",
                                           "take_screenshot", "tabs", "close"], tab: str = "main", url: str = "", target: str = "", text: str = "",
                submit: bool = False, key: str = "", value: str = "", path: str = "", expression: str = "",
                x: float | None = None, y: float | None = None, to: str = "", to_x: float | None = None,
                to_y: float | None = None, down: float = 700, what: str = "password", gone: str = "",
                seconds: float = 10.0, show: bool = True):
        """Use the web browser, one action a call. It answers with the page after the action, one element a
        line by its ref. What could send something (a click, Enter, an upload) is judged first and the person
        is asked when it matters, so never ask them yourself: a note after the result says if they allowed
        it. Never type a password, card number or code: enter_secret has the person type it. The chat shows the
        person a tab live the first time you use it there, and they can use it too. For a task of many steps, or
        one to do again, write a script with sdk.browse (the skill use-the-browser).

        Args:
            action: What to do.
            tab: The tab's name. It stays open across calls and turns until close, and scripts reach it by name.
            url: For navigate, the address. For wait_for, part of the address to wait for.
            target: The element, a ref ("e12"), what it is in words ("the Sign in button") or a CSS selector
                ("css:#login"). For read, words also find a heading's section, a list or a table. For drag,
                what to pick up.
            text: For type, the text. For wait_for, text to wait for.
            submit: For type, press Enter after it, which sends it.
            key: For press_key: Enter, Tab, Escape, Space, an arrow, PageDown and so on, or one character.
            value: For select_option, the option's value or text.
            path: For file_upload, the file's full path.
            expression: For evaluate, JavaScript. For wait_for, a function to wait to return something true.
            x: For click or drag with no target, pixels from the left of the view.
            y: For click or drag with no target, pixels from the top of the view.
            to: For drag, the element to let go on, as target is given.
            to_x: For drag with no to, where to let go: pixels from the left of the view.
            to_y: For drag with no to, pixels from the top of the view.
            down: For scroll, pixels down. Negative goes up.
            what: For enter_secret: password, card number, one-time code.
            gone: For wait_for, text to wait to disappear.
            seconds: For wait_for, the most to wait.
            show: Show the person the tab live in the chat, the first time you use it there. false for work they
                need not watch.
        """
        act = str(action or "").strip().lower().removeprefix("browser_")
        if act not in view.ACTIONS:
            raise sdk.Failed(f"no action {action!r}. The actions: {', '.join(view.ACTIONS)}", "invalid_argument")
        if act == "tabs":
            return [f"{t['name']}: {t['url']}" for t in self.pages(sdk)] or "No tabs are open."
        name = str(tab or "main").strip() or "main"
        page = self.page(sdk, name, show and act != "close")
        if act not in ("snapshot", "take_screenshot", "read"):
            if self._sleep(sdk, page, name):           # the person has the tab: the agent sleeps until they let go
                return (f'The person has control of the tab "{name}" now, so {act} was not done. Your turn pauses '
                        "here, and you will be woken when they let go. Call no more tools.")
            # A target or a decision made before the person edited the page can be stale.
            # Give the model a fresh look instead of running a queued click, type or submit.
            if sdk.browser.wait_for_control(page):
                return (f"Skipped {act} because the person used this tab. Review the current page before deciding "
                        "what is still needed.\n" + view.page_text(self.snapshot(sdk, page)))
        try:
            if act == "click" and not str(target or "").strip():
                if x is None or y is None:
                    raise sdk.Failed("click needs a target, or x and y", "invalid_argument")
                self.click_at(sdk, page, x, y)
            elif act == "read":
                return self.read(sdk, page, target or "body")
            elif act == "evaluate":
                return self.evaluate(sdk, page, expression)
            elif act == "take_screenshot":
                return {"text": f"What is in view on {self.url(sdk, page)}.", "attachments": [self.screenshot(sdk, page)]}
            elif act == "close":
                self.close(sdk, page)
                return f"Closed the tab {name}."
            elif act != "snapshot":
                {"navigate": lambda: self.navigate(sdk, page, url),
                 "navigate_back": lambda: self.back(sdk, page),
                 "navigate_forward": lambda: self.forward(sdk, page),
                 "reload": lambda: self.reload(sdk, page),
                 "click": lambda: self.click(sdk, page, target),
                 "drag": lambda: self.drag(sdk, page, target, to, x, y, to_x, to_y),
                 "type": lambda: self.type(sdk, page, target, text, submit),
                 "press_key": lambda: self.press(sdk, page, key, target),
                 "hover": lambda: self.hover(sdk, page, target),
                 "select_option": lambda: self.select(sdk, page, target, value),
                 "scroll": lambda: self.scroll(sdk, page, down),
                 "file_upload": lambda: self.upload(sdk, page, target, path),
                 "enter_secret": lambda: self.enter_secret(sdk, page, target, what),
                 "wait_for": lambda: self.wait_for(sdk, page, text=text, gone=gone, url=url, until=expression,
                                                   timeout=seconds)}[act]()
        except sdk.Failed as error:
            # They may also take over during a multi-step action or an approval.
            if error.code != "conflict":
                raise
            if self._sleep(sdk, page, name):
                return (f'The person took the tab "{name}" while {act} ran, so part of it may have happened. Your '
                        "turn pauses here, and you will be woken when they let go. Call no more tools.")
            if not sdk.browser.wait_for_control(page):
                raise
            return (f"The person interrupted {act}. Check what already happened before continuing.\n"
                    + view.page_text(self.snapshot(sdk, page)))
        if act in view.ACTING:
            self._settle(sdk, page)
        return view.page_text(self.snapshot(sdk, page))

    def _sleep(self, sdk, page, name):
        """If the person has control of the tab, hand it to them: the turn ends once its tools have answered, and is
        woken when they let go (browser.wake_on_release, agent.yield_turn). False, with nothing changed, when they do
        not have it, or no turn of the agent's runs this call (it then waits in the call, as before)."""
        if not sdk.browser.wake_on_release(page):
            return False
        try:
            if sdk.agent.yield_turn(f'you have the browser tab "{name}". Release control there and the agent goes on'):
                return True
        except sdk.Failed:                             # no agent
            pass
        sdk.browser.forget_wait(page)
        return False

    def _show(self, sdk, name, fresh):
        """The chat shown the tab, if it has not been in this conversation or the tab was opened anew (page), and the
        agent told so after the call."""
        conversation = str(sdk.context.get("conversation") or "")
        key = (conversation, name)
        with self.lock:
            if not conversation or (key in self.shown and not fresh):
                return
            self.shown.add(key)
        try:
            shown = sdk.agent.show("/browser?tab=" + urllib.parse.quote(name))
        except sdk.Failed:                             # no agent: nothing to show it in
            shown = False
        if shown:
            self._tell(sdk, f"The person sees the tab {name} live in the chat, and can use it too.")
        else:
            with self.lock:
                self.shown.discard(key)

    def _settle(self, sdk, tab):
        """Wait, at most SETTLE seconds, until what an action led to has loaded: the page is complete and its
        address stayed the same for a moment."""
        end, last = time.monotonic() + SETTLE, None
        while time.monotonic() < end:
            time.sleep(0.25)
            try:
                now = (sdk.browser.url(tab), sdk.browser.evaluate(tab, "document.readyState"))
            except sdk.Failed:                         # the page is being replaced
                continue
            if now == last and now[1] == "complete":
                return
            last = now

    @capability("browse", kind="hook", points=["after_tool"], label="tell the agent what the person was asked")
    def told(self, sdk, event: dict):
        """After a tool call of the agent's: whether the approvals asked in it were given or refused, and the secrets
        typed, as a note after its result. The note is kept with the answer, so what the model was sent before stays
        the same (and the provider's cache of it)."""
        with self.lock:
            notes = self.told.pop(event.get("node"), [])
        return {"note": "\n".join(notes)} if notes else None

    def _tell(self, sdk, text):
        """Keep a note for told() to give the agent after the tool call this one is part of."""
        call = sdk.context.get("call")
        if not call:
            return
        with self.lock:
            if call not in self.told and len(self.told) >= MOST_TOLD:
                self.told.pop(next(iter(self.told)))  # a call that was never answered
            self.told.setdefault(call, []).append("[browse] " + text)

    # --- helpers -------------------------------------------------------------------------

    def _ref(self, sdk, tab, target) -> str:
        """A ref as given, the one a CSS selector ("css:#place-order") names, or the one find() picks for
        words."""
        given = str(target or "").strip()
        found = REF.match(given)
        if found:
            return found.group(1)
        if not given.lower().startswith("css:"):
            return self.find(sdk, tab, given)
        selector = given[4:].strip()
        got = sdk.browser.evaluate(tab, CSS_REF, selector)
        if not got.get("error") and not got.get("ref"):
            sdk.browser.snapshot(tab, notes=False)            # it may not have a ref yet: the snapshot gives them
            got = sdk.browser.evaluate(tab, CSS_REF, selector)
        if got.get("error"):
            raise sdk.Failed(f"{given!r}: {got['error']}", "invalid_argument" if "not a CSS" in got["error"] else "not_found")
        if not got.get("ref"):
            raise sdk.Failed(f"{given!r} is not something to click or type into. read() takes any element; "
                             "for a canvas or a game, click_at", "invalid_argument")
        return got["ref"]

    def _spot(self, sdk, tab, target, x, y, which) -> list:
        """A point of the view, [x, y]: an element's centre, scrolled into view, or the point given."""
        if str(target or "").strip():
            ref = self._ref(sdk, tab, target)
            got = sdk.browser.evaluate(tab, CENTER, ref)
            if got.get("error"):
                raise sdk.Failed(f"{target!r} is {got['error']} now. Look at the page again", "not_found")
            return [got["x"], got["y"]]
        if x is None or y is None:
            raise sdk.Failed(f"a drag needs where to {which}: an element, or a point (x and y)", "invalid_argument")
        return [float(x), float(y)]

    def _element(self, sdk, tab, ref) -> dict:
        """What the element is (page.py's CONTEXT): the one at a point for [x, y], the focused one for ""."""
        el = sdk.browser.evaluate(tab, CONTEXT, ref)
        if not isinstance(el, dict) or el.get("error"):
            raise sdk.Failed(f"{ref or 'the focused element'} is gone now. Look at the page again", "not_found")
        return el

    def _judge(self, sdk, tab, act, element) -> None:
        """Before an action the rules do not free (risk.py says which): browse.act, so the person decides, or
        in the auto approval mode browse's auto policy. The agent is told how it went, unless the auto policy
        let it through, which nobody was asked about."""
        if act is None:
            return
        address = sdk.browser.url(tab)
        site, action = _site(address), self._clean(sdk, act["action"][:900])
        page = self._clean(sdk, {"address": address[:300], "title": sdk.browser.title(tab)[:200]})
        asked = f'"On {site}, let the browser {action[:200]}"'
        try:
            sdk.browse.act(site, action, page, self._clean(sdk, _fit(element)), act["questions"], act.get("known") or [])
        except sdk.Denied:
            self._tell(sdk, f"{asked} needed approval, and it was refused.")
            raise
        key = (sdk.context.get("call"), site, action)
        with self.lock:
            passed = key in self.passed
            self.passed.discard(key)
        if not passed:
            self._tell(sdk, f"{asked} needed approval, and it was given.")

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


def _fit(element):
    """The element short enough for an approval mode to get it whole: the kernel cuts an argument over 1,000
    characters to text. A long form's last fields are left out, and counted."""
    if not isinstance(element, dict) or len(repr(element)) <= FITS or not element.get("form"):
        return element
    form = dict(element["form"])
    fitted, fields = {**element, "form": form}, list(form.get("fields") or [])
    while fields and len(repr(fitted)) > FITS:
        fields.pop()
        form["fields"], form["more_fields"] = fields, form.get("more_fields", 0) + 1
    return fitted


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
