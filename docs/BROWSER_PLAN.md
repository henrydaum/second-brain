# The browser

A headless web browser the agent drives, built as a bundled plugin (`bundled/plugins/browser/`) with
no kernel code of its own. Step one, built and tested on 2026-12-10, is the headless browser and its
guard. Step two is a page where the person watches the browser live and takes over.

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
only the writes. Going to an address is reading, so it is free, as reading is everywhere in Second
Brain.

A write is judged in layers, cheapest first:

0. **Rules.** Typing into a password, card or one-time-code field asks the person every time, with
   no "always". After that, a write from the tab to any other site goes to the person too: a page
   that sends a typed password elsewhere is the case that matters most and needs no model to spot.
1. **Noise** goes free: beacons (`sendBeacon`, a link's ping), the browser's own security reports,
   GraphQL queries that only read.
2. **The decision model.** A write sent within 15 seconds of the agent's action is held and put to
   the decision model with five yes-or-no questions: is it lasting (a change the person could not
   simply undo), does it reach other people, does it spend money or commit, does it change the
   account, and does it fit the action and the goal. Its state is the goal (the `why` of `browse`),
   the action and its `why`, the page, and the request with every secret hidden (fields named like a
   password, token or card, card numbers, and whatever was typed into a sensitive field). A write a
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
that writes, and real sites that need signing in. docs/KNOWN_ISSUES.md lists what is open (KI-166 to
KI-171).

## Open questions for the owner

1. **The launch question (KI-166).** Every start of the browser asks, with no "always", because it is
   a program given by its path. A kernel change of about 5 lines would let an exact path be always
   allowed.
2. **Allowing 127.0.0.1 (KI-167).** The connection to the browser is a site question for 127.0.0.1,
   and an "always" there covers every local service for every plugin.
3. **Navigation is free.** That matches "reading is free", but `net.http` asks per site while the
   browser goes anywhere without a question. A page can also leak through a GET (an address with data
   in it). Judging GETs was left out because it would ask about every link.
4. **The thresholds** (0.5, and 0.25 when the request does not fit) were set by hand and checked on
   the test site. judgments.jsonl will show whether they hold on real sites.

## Next: the browser page

A page at `/browser/view` where the person sees the agent's tab live and can take it over. The
DevTools protocol has what it needs: `Page.startScreencast` sends JPEG frames (about 90 a
second from headless Edge through `net.websocket`, measured 2026-12-10), and `Input.dispatchMouseEvent` and
`dispatchKeyEvent` let the person's clicks and keys into the same tab. Taking over pauses the agent.
The guard stays on for the agent and steps aside for the person's own input.

## Later: tying it into the rest

- **MCP sign-ins through the browser.** A remote MCP server's sign-in (OAuth) opens a web page on the
  machine that runs Second Brain. Shown through the browser page instead, the person signs in from
  whatever device they are on, so Second Brain can run with no screen at all.
- **A skill for checking pages.** A skill that shows the agent how to open a page it made for the web
  front end (`/<plugin>/<page>`) in the browser, click through it, read it back and take a
  screenshot, so it checks its own pages before it says they work.
