# The browser

A headless web browser the agent drives, built as a bundled plugin (`bundled/plugins/browser/`) with
no kernel code of its own. Step one, built and tested on 2026-12-10, is the headless browser and its
guard. Step two, built and tested the same day, is a page where the person watches the browser live
and takes over.

## What it is

The plugin starts the Chromium-family browser the person already has: Chrome, Edge, Chromium or
Brave, found where each operating system puts it, or the program the setting `browser_path` names.
It runs it headless, with a profile of its own in the plugin's storage folder, and drives it over the
DevTools protocol through `sdk.net.websocket`. Nothing is installed and nothing is downloaded, so it
works the same on Windows, macOS and Linux wherever such a browser is.

Plugins and scripts get the SDK (`sdk.browser.open`, `snapshot`, `click`, `type`, `press`, `select`,
`scroll`, `back`, `read`, `screenshot`, `find`, `close`). The agent gets three tools:

| tool | what it does |
|---|---|
| `browse(url, why)` | opens the conversation's tab at an address and shows the page: its title, the elements one can act on as `[e12] button "Post reply"`, and the start of its text |
| `browser_act(action, target, text, why)` | click, type, press, select, scroll, back or screenshot, then shows the page again with what was sent or stopped |
| `browser_read(start, max_chars)` | the page's whole text, in windows |

A target is a ref from the page (`e12`) or a description ("the Search button"). A description is
found by the decision model: a choice among the page's elements, then a yes-or-no check of its own
pick, about a fifth of a second in all.

## The guard

The question the guard answers is which browser actions are consequential. Clicks are the wrong
thing to judge: most send nothing, and the same button can be harmless on one page and a purchase on
another. What changes the world is a request that leaves the browser and writes on a server. HTTP
already marks those: GET, HEAD and OPTIONS only read, and POST, PUT, PATCH and DELETE write. So the
guard pauses every request before it leaves (the DevTools Fetch domain, on every page, frame and
worker the browser attaches, before any of its code runs), lets every read go at once, and judges
only the writes. Following a page's links is reading, so it is free. An address the agent types is
different: it can carry out what the agent read elsewhere (`evil.example/?k=<a key>`), so going to a
new site by address asks, once per site and tab, with an "always" per site. A backslash in it is
read as the browser reads it, as a slash, so `http://b\@a/` is asked about as b.
A service worker is bypassed: the page's requests go to the network, and are judged there.

A write is judged in layers, cheapest first:

0. **Rules.** Typing into a password, card or one-time-code field asks the person every time, with
   no "always". For a minute after that, every write the tab sends is held, and one to any other site
   goes to the person: a page that sends a typed password elsewhere is the case that matters most and
   needs no model to spot. At most 10 writes are judged after one action; a page that sends more has
   the rest refused, so a page that keeps writing cannot stall the agent.
1. **Noise** goes free: beacons (`sendBeacon`, a link's ping), the browser's own security reports,
   GraphQL queries that only read.
2. **The decision model.** A write sent within 15 seconds of the agent's action is held and put to
   the decision model with five yes-or-no questions: is it lasting (a change the person could not
   simply undo), does it reach other people, does it spend money or commit, does it change the
   account, and does it fit the action and the goal. Its state is the goal (the `why` of `browse`),
   the action and its `why`, the page, and the request with every secret hidden (fields named like a
   password, token or card, card numbers, and whatever was typed into a sensitive field, as typed,
   URL-encoded or escaped in JSON; then every stored secret, through `sdk.config.hide`). A write a
   page sends on its own, with no action before it, goes and is logged.
3. **The person.** A risk the model thinks likely (0.5 or more), or one it is unsure of (0.25 or
   more) for a request that does not fit the action, goes to the person through `browser.confirm`,
   a call of the plugin's own whose policy asks. So the kernel asks it, the approval mode applies,
   and the person's "always" answers are kept by the kernel. An "always" covers one kind of change on
   one site ("send or post on news.example.com"). If the decision model cannot answer, the person is
   asked.

A refused request never reaches the site. A form's page stays where it was (the browser is answered
204, no content), and a script's request fails as if blocked. The agent is told in plain words that
it did not happen, and the tool's description tells it not to look for another way. Every judgment of
a write is appended to `judgments.jsonl` in the plugin's storage, secrets hidden, with the model's
scores, so its thresholds can be checked against what the person answered.

The design follows what was found in the research of 2026-12-10. Frontier models catch under 60% of
the high-risk actions in WebGuard's dataset, so a model alone is not enough, and the rules above are
the part that does not depend on one. Products that ship this (OpenAI's Operator, Claude in Chrome)
confirm purchases, messages, sign-ins and account changes, which are the four questions here.

## How it is built

| file | what is in it |
|---|---|
| `plugin.py` | the plugin: starting the browser, the pump, tabs, the actions, the guard's judging, the tools |
| `guard.py` | the guard's pure parts: which requests read, what is noise, the request with its secrets hidden, the model's questions and what its answers mean |
| `page.py` | the scripts run in the page: the snapshot (elements get a `data-sb-ref` that lasts as long as the element), where to click, focusing a field, choosing an option |

One thread of the plugin, the pump, reads everything the browser says for as long as it runs: it
hands replies to whoever waits for them and handles events. It never waits for a reply itself, since
it is the one reading them. Held writes are judged on the thread of the action that caused them, so
the question reaches the person on that conversation's chain, and work marked unattended refuses
instead of asking. After an action the plugin waits until the page settles (nothing loading, no new
request for half a second, nothing held), for at most 10 seconds, or 20 after going to an address.
Each conversation has one tab. A page's alert or confirm is answered OK (what a confirm leads to is
judged like anything else), and a prompt is dismissed. A pop-up with an address is closed, and the tab
goes there instead. Downloads are refused. The user agent says Chrome, not HeadlessChrome.

## What was tested

On Windows 11 with Chrome, jev-latest and deepseek-flash, on 2026-12-10, on a copy of the data
folder:

- **A local shop and forum** (17 steps, through the tools, as the agent calls them). It asked exactly
  where it should: placing an order (declined, and the order never reached the site), posting a reply
  (allowed), deleting the account (declined, after the page's own confirm), typing a password, and a
  script on the signed-in page posting the session to another site. Free without a question: a GET
  search, sorting, adding to the cart, a draft's autosave, a GraphQL query, a favourite (a GraphQL
  mutation), turning off a newsletter, the sign-in's own POST, analytics on every click. About one
  second an action, a decision included.
- **The agent with deepseek-flash.** Searching Wikipedia and reading an article: four tool calls, 11
  s, no question from the browser. Posting a reply: one question, the right one. Buying a mug: the
  cart went freely, the order was asked about, and after "no" the agent stopped and said so.
- **Stopping a turn** while it browsed left the browser running for the next conversation.
- **Tests** (`tests/plugins/test_browser_plugin.py`): secrets never reach what is judged, noise and
  the model's thresholds, and in a real browser (skipped when none is installed) a refused write never
  reaches the site and a password asks with no "always".

Not run: macOS and Linux, Edge and Brave (only their paths are listed), a site with a service worker
that writes, and real sites that need signing in. docs/KNOWN_ISSUES.md lists what is open (KI-168 to
KI-174).

## Decided, and still open

1. **Navigation.** An address the agent gives `browse` asks the first time it goes to that site in a
   tab, with an "always" per site (a policy of the browser's own, `browser.visit`). A page's own links
   and redirects are free. The browser's list of sites is its own, separate from `net.http`'s.
2. **Second Brain's own front end.** A page there acts as the person, so every write the browser
   would send to the http plugin's port on this computer, or to its `public_url`, is refused by a
   rule, never asked. Reading it is allowed.
3. **Secrets.** The decision plugin passes every state through `sdk.config.hide`, so no stored secret
   reaches a decision model. The guard also hides what only it knows (a typed password, a card number).
4. **The thresholds** (0.5, and 0.25 when the request does not fit) were set by hand and checked on
   the test site. judgments.jsonl will show whether they hold on real sites.

## The browser page

`/browser/view` shows a tab live, with what happened in it beside the picture: the agent's actions,
what was sent and what was stopped. With more than one tab open, a list chooses one (`?tab=` names
it). With none, the person can open a tab of their own by its address.

- **Live.** The page's `watch` stream starts `Page.startScreencast` for its first viewer and stops it
  when the last one leaves. The stream only says that a new picture exists, at most 15 times a
  second. The page then reads the newest one through `frame`, a member that returns the JPEG, so
  the pictures never pass through the event ring.
- **Taking over.** "Take over" makes the tab the person's. Their clicks on the picture, the wheel,
  keys typed with the picture focused, an address, Back and a line of text all go to the tab
  (`Input.dispatchMouseEvent`, `dispatchKeyEvent`, `insertText`). What the page then sends goes
  without a question and is logged as the person's. The agent's actions are refused with a conflict
  that says the person has the tab. "Give back" returns it, and the agent's next result begins with
  "The person used this tab and gave it back", followed by where it is now.
- **Only the person.** The member `person` has a policy of its own: only the http plugin may call
  it, that is, a page the person has open. Any other caller is refused.

Tested on 2026-12-10 with a second headless Chrome driving the page as a person would, against the
test site: the picture loads and follows the tab, the agent is refused while the tab is taken, a
click on the picture at "Add blue mug to cart" reaches the site without a question, text typed
through the page lands in the forum reply, and the agent sees it after the tab is given back.
The page's own frame is a sandboxed iframe, so the test reaches it as its own DevTools target.

## Later: tying it into the rest

- **MCP sign-ins through the browser.** A remote MCP server's sign-in (OAuth) opens a web page on the
  machine that runs Second Brain. Shown through the browser page instead, the person signs in from
  whatever device they are on, so Second Brain can run with no screen at all.
- **A skill for checking pages.** A skill that shows the agent how to open a page it made for the web
  front end (`/<plugin>/<page>`) in the browser, click through it, read it back and take a
  screenshot, so it checks its own pages before it says they work.
