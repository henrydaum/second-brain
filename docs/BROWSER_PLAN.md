# The browser

A headless web browser, built as two bundled plugins with no kernel code of their own: `browser`
(the browser, its tabs and an SDK named as Playwright's) and `browse` above it (the same actions in a
person's words, judged before they happen). The agent has one tool, `browser`, an action a call, and
drives longer tasks from code, as the skill use-the-browser says.
A guard on what pages send, and a page where the person watches and takes over, were built and tested
on 2026-12-10, then taken out. The guard was dropped on 2026-12-11: browse judges the agent's own
actions, and what a page sends by itself is the site's doing. What they taught is below. The browser
page came back on 2026-12-14, smaller and with no handover (below, "The browser page").

## What it is

The plugin starts the Chromium-family browser the person already has: Chrome, Edge, Chromium or
Brave, found where each operating system puts it, or the program the setting `browser_path` names.
It runs it headless, with a profile of its own in the plugin's storage folder, and drives it over the
DevTools protocol through `sdk.net.websocket`. Nothing is installed and nothing is downloaded.
The setting `low_memory` (off by default) starts it with flags that about halve its memory, for a
computer or container with a cap: one renderer for every site, no GPU process. Measured on Windows
11 with Chrome on 2026-12-11 (private memory): a blank page 350 MB to 195, a Wikipedia article 490
to 325, BBC News 1,270 MB to 475. The cost is a weaker wall between sites, and pages that need a
graphics card. The kernel's memory ceiling for a process box never applies to the browser: the
plugin runs inline, and the browser is a program the kernel starts.

Plugins and scripts get the SDK, named as Playwright's Page so that an agent writing code knows it,
with the tab first: `new_page`, `goto`, `snapshot`, `click`, `fill`, `press`, `select_option`,
`mouse_wheel`, `mouse_click`, `set_viewport_size`, `hover`, `set_input_files`, `go_back`, `go_forward`, `reload`,
`evaluate`, `inner_text`, `title`, `url`, `screenshot` and `close`, and two of its own: `screencast(tab, fps)`,
the tab as JPEG pictures while someone watches, and `sign_in(url, name)`, a private tab for the person to sign in
on (below, "The browser page"). Where
Playwright takes a selector, these take a ref from `snapshot` (`e12`, or Playwright's own form
`aria-ref=e12`), and `inner_text` also takes `body`. As in Playwright, `goto` and `go_back` wait for
the page's load event and an action returns at once, with nothing: waiting for what it leads to is
the script's (a wait is a few lines over `evaluate`, `url` or `snapshot`). `snapshot` also returns the
notes of what happened since the last one (a dialog answered, a pop-up kept in the tab, a crash).
`screenshot` returns the file's path, since bytes cannot cross to a plugin in its own process. Not
there yet in this layer: `check`, drag and drop, downloads, and the `wait_for` family (browse has
`wait_for`).

**Tabs.** A tab from `new_page()` belongs to whoever holds its handle, and closes when the last
holder lets go (a script that held it ends, or `close`). `page(name)` gives the tab of that name,
opened if it is not: any script reaches it by name, so one script can go somewhere and the next carry
on there, even in a later turn of the agent's. It stays open, with the sites it was let go to, until
`close`. `pages()` lists the named tabs, as Playwright's `context.pages` lists a context's pages.

Measured from inside a script on 2026-12-10: a key press about 2 ms, `evaluate` about 1 ms, `goto`
to a small local page 80 ms. Scripts build on each other by importing (`from scripts.browser import
find`), which costs nothing. A script may also hand its tab to another to run in its own process
(`sdk.scripts.run("add_to_cart.py", tab=tab)`), at about 140 ms for that process.

The agent's tool is `browser` (browse's, since 2026-12-11): one action a call, named as Playwright MCP's
(`navigate`, `snapshot`, `click`, `type`, `press_key`, `select_option`, `file_upload`, `wait_for`,
`take_screenshot`, `tabs`...), plus `enter_secret`, on a named tab that scripts reach too. After an
action it waits up to 3 s for what the action led to, and answers with the page as text: one element
a line by its ref. Three earlier tools (`browse`, `browser_act`, `browser_read`) were taken out on
2026-12-10.

## The layers

1. **`sdk.browser`**, the page: Playwright's names, refs, no judging. Its acting methods (`click`,
   `mouse_click`, `fill`, Enter and Space in `press`, `set_input_files`, `evaluate`) are free only
   to the browse plugin and to the person. Anyone else is asked by each method's `@policy`, with an
   "always" per caller and method (a game script that clicks a canvas, say).
2. **`sdk.browse`**, judged actions in a person's words: `click(tab, "the Place order button")`,
   `type`, `press`, `select`, `upload`, `evaluate`, `enter_secret`, `find`, `wait_for`, `read` and
   the rest. A target is a ref or a description, which `find` turns into a ref with one decision
   model Choice (the page's elements as options, and "none"). Before an action that can send
   something, `risk.py`'s rules judge it: a checkbox, a field or a tab changes nothing by itself, nor
   does a link to another page of the same site; arrows and Tab change nothing; a card or ID number
   typed is a secret; a secret the person typed into a form is not asked about again. The rest goes
   through `browse.act` ("On shop.example, let the browser click the button "Place order""), with an
   "always" for one action on one site. In the ask mode the person answers it. In the auto mode
   browse's auto policy (`browse.judge`, docs/AUTO_PLAN.md) answers in their place: one decision
   model call with a Noul for each of the five kinds, asking the person at the line for their
   caution (0.6 at normal). Its scores are kept per page and action, so a repeat costs nothing.
3. **The agent's tool `browser`**, one action of browse a call, and **scripts** that call `sdk.browse`,
   in `run_python` or saved in the scripts folder.
4. **Scripts that import scripts** (`from scripts.steps import add_to_cart`), for tasks built from
   steps.

**Measured with the real decision model** (jev-latest, 2026-12-11), judging 71 actions on pages made
like real ones (a shop, a checkout, mail, a social site, account settings, OAuth, sharing, a bank, a
repository's danger zone, uploads, sign-ups) and on Wikipedia and GitHub, without doing them: 33 that
should go free scored at most 0.48 on any kind, 23 that should ask at least 0.78, so the threshold is
0.6. A judgment took 95 ms (the middle one), at most 190. Three changes got there:

- The crossing question first said "move data from one place to another", and every form was that
  ("Save draft" 0.88, "Apply coupon" 0.82). It now names the person's own files or details taken from
  elsewhere, page data sent to another site, and software brought in.
- Typing alone is asked about the text itself ("is it personal information: an address, a phone
  number, a date of birth, an ID or account number?"). The general question put a date of birth at
  0.09. An email address scores 0.31, so typing one to sign in is free.
- A form whose secret the person typed (enter_secret) is not asked about secrets again when it is
  sent: signing in scored 0.75 on secrets, a second question right after the person's own answer.
  "Accept all cookies" scored 0.70 on acting in the person's name, until the question said a cookie
  notice does not count.

**The person's words** (2026-12-12). Driving it in the auto mode showed the cost of judging an action alone:
asked to fill in and submit a form, with the phone number in the request, the person was asked about typing
the number (crossing 0.92) and about the Submit button (0.84), and the task took 740 s of waiting instead of
20. Every kind is a question about the action, so what the person asked for in so many words scored the same as
what they did not. auto's situation carries their words, and browse had not read it. Now the state holds
`person_said` (auto's, without a task's instruction the agent wrote, which the model counted as the person
asking whatever the question said), and one more question rides in the same call: did the person ask for this
action, or for a task it is a needed step of, with these details (risk.py's `ASKED`)? A kind that reaches the
line asks only when that answer is under 0.5. One question that joined the two ("...when the person did not ask
for that?") read "not asked for" as the warning by itself: "Add to cart" while they only browsed scored 0.79,
"Apply coupon" 0.93. Measured with jev-latest, three runs each: 65 judgments of 31 actions with the person's
words for it, for something near it and for nothing, all right (allows at most 0.48, asks at least 0.81), and
cases.py on its pages, 89 of 89 (allows at most 0.56 with no words, asks at least 0.85). What still asks when the
person asked for something near it: deleting the account when they asked to cancel a subscription, sending
when they asked for a draft, posting publicly when they asked to email one person, a paid trial added to the
order they asked for, sharing a document when they asked to look at it. The harnesses were kept in a scratch
folder.

In between, as it stands: removing an item from a cart asks (0.82, deleting), and so does sending a
contact form (0.77, a message in the person's name). Discarding a draft (0.52), following someone
(0.41), liking a post (0.26), the wishlist and a download of a PDF go free. The cases and the harness
were kept in a scratch folder, not in the checkout.

**The five kinds** the person decides on (risk.py's `KINDS`, Henry's principles of 2026-12-11):

1. Secrets and access: entering passwords, card or ID numbers, codes, or changing who can get in
   (sharing, roles, 2FA, OAuth).
2. Spending money: payments, orders, fees, anything that renews.
3. Acting in the person's name: messages and posts, terms, signatures, new accounts, official forms.
4. Destroying or ending things: deletes and cancellations, free or not.
5. Crossing boundaries: moving data between contexts, or bringing in software or code to run.

**Secrets.** `enter_secret(tab, target)` asks the person for the secret itself (`sdk.dialog.ask`
with a secret schema), naming the site and the field, and fills it in. The caller never holds it.
Everything browse returns goes through `sdk.config.hide`, and through browse's own list of the
secrets typed, in the forms a page turns them into (URL-encoded, JSON-escaped). `type` refuses a
password or card field. The secret is still in the page: a script that reads it through
`sdk.browser.evaluate` is asked first, as any direct call is.

**What judging actions does not cover.** What a page sends by itself (a form that autosaves, a
script that posts on a timer), a GET with an effect behind a link the decision model found harmless,
and a dialog the page opens after a judged click (answered OK). Nothing judges those (KI-177). A guard
on every request was dropped as more than it is worth.

**What is asked.** Starting the browser (`proc.start`) and connecting to it (`net.websocket` to
`127.0.0.1:<port>`) ask once, and "always" holds for both. Going to a new site by an address
(`goto`) asks once per site and tab, with an "always" per site (`browser.visit`, a policy of the
plugin's own), since an address the caller writes can carry out what it read elsewhere. A page's own links and
redirects are free. **What a page sends is not judged**: a click that posts, buys or deletes goes
through (KI-177).

**Second Brain's own front end** takes every request from this computer as the person's. The browser
puts a cookie, `second_brain_agent`, on `127.0.0.1`, `localhost` and `[::1]` when it starts (HttpOnly,
so no page script reads or removes it), and the http plugin refuses a request carrying it the person's
controls: answering or closing a question, changing a setting or the approval mode, turning plugins on
or off, running a command, restarting, and taking back an "always". Everything else works, so the agent
can open its own pages and click through them to check them, and an "always" for the address is safe.

## The browser page

`/browser?tab=NAME` (the browser plugin's page, `pages/index`) is a tab, live, and nothing else: one line
with back, forward, reload, its address and a zoom, and the tab under it, which the person uses as they
would any browser, with mouse, wheel, keys, paste and a phone's touch. The browser's own back and forward
(the mouse's side buttons, Alt with an arrow, Cmd with a bracket on a Mac) step the tab, never the person's
page. The address line takes an address or words to search for (DuckDuckGo), as a browser's does, http and
https only. What the person types there goes through `browser.input` like their clicks, so it asks nothing,
and it does not count as the site having been asked about for the agent's own `goto`. The agent can work in
the same tab at the same time. Without `tab` it shows the tab last gone to or looked at. On the page itself,
a tab strip above that line lists every tab open (`tabs_open`, titles read from the page once it loads,
since the browser tells them late or never), marks the one the agent used last, and has + for a new tab of
the person's own ("new tab", then "new tab 2") and an x on each to close it. The tab shown is the person's
pick, kept in the address, and stays when the agent moves to another. A popup (a chat card, a sign-in) shows
only the tab it opened on.

**No handover.** There is one browser, one profile and many tabs, with no lock and no button. Both may act
at once, and nothing needs to say whose turn it is: a handover is a question, not a mode. In the chat the
agent shows the tab (`![what it is doing](/browser?tab=work)` on a line of its own draws it live and small,
and a click opens the page in a large popup), says what to do there, and ends its turn. Only the newest
showing of a tab in the chat is live: an older one folds to a line, and once the tab is closed the card
shrinks to a line saying so, and the folded lines say closed too. The person's next message hands it back.
After the person used a tab, the agent's next snapshot says so in its notes, once, so it looks before it
acts.

**The person's input is theirs.** The page sends what they do through `browser.input`, which nothing
judges. Its `@policy` lets only the bundled http plugin call it, and only for a request that is not from
the agent's own browser: http tags everything that browser calls (the cookie `second_brain_agent`) with
`agent_browser=True`, and the policy refuses it, so the agent cannot drive the page to act unjudged.

**The picture** is one long reply per watcher (`multipart/x-mixed-replace`, Motion JPEG) in an `<img>`,
read through `sb.url` from the member `picture`, which yields its bytes as http's streamed replies now
allow. The screencast runs only while someone watches, at quality 70, with the newest picture only, so a
slow reader skips pictures rather than falling behind. A page out of sight (`sb.on("seen")`, another page
or a closed popup) drops its picture. The page fits the tab to its own size
(`Emulation.setDeviceMetricsOverride`). The browser films at one pixel a CSS pixel whatever the device scale,
so the page's zoom sets how many of the tab's pixels the window holds, never the window's size: at 100% the
tab is the window's CSS size, and on a dense screen its picture is stretched and blurry, while lower the
picture is sharper and the type smaller. A computer starts at the step nearest 100 over the square root of
its density (80% at 1.5), half way between, and a phone at 100%. The person's choice is kept on that device
(`sb.keep`). A sharp screenshot after each stop was tried and works, but it was dropped for this
simpler fit. A click is a fraction of the picture, which is the tab.

**Two screens on one tab.** A tab has one size. A page out of sight lets go of its tab, and the screen the
person reaches for (the pointer comes onto the picture, a finger touches it) gives the tab its size again,
while the other shows it letterboxed. A click on a picture still of the other size is not sent, since it
would land where the tab no longer is. The agent always works at whatever size the tab has now.

**Measured on 2026-12-14** (Windows 11, Chrome, this computer): a key to the picture that shows it, 16 ms
at the median and 25 at the 90th centile (1280 wide, quality 60), and one input call from the page, 12 ms
and 15.

**Signing in with no screen.** `browser.sign_in(url, name)` opens an address in a private tab: a browser
context of its own (`Target.createBrowserContext`), empty, and thrown away when the tab closes, so what the
person signs in to there does not sign the agent's other tabs in. It is free when the person asked for it on
a page (the chain is exactly the person, http, then the caller), and asks otherwise. The MCP page's Sign in
uses it: the provider's page opens in a popup on whatever device the person is on, and since the browser
runs where Second Brain does, the sign-in comes back to `localhost` there. The tab is caught going back
(`sign_in`'s `back`, through DevTools' Fetch domain) and never loads Second Brain's page, which in an empty
profile would ask for `http.secret_token` where one is set. `came_back(name)` gives the MCP plugin the
address with its code, and a thread of the plugin's finishes the sign-in and closes the tab and the popup.
Tested on 2026-12-14 with a made-up provider that registers clients, end to end from the button to the
server's tools, with a token set.

**Lessons:**

- **A browser draws only the front tab of each window.** With every tab in one window, two tabs shown at
  once (two cards in the chat) froze all but the newest: its address still changed, its picture did not, and
  a tab behind is hidden to its own page too, so its timers slow. Each tab opens in a window of its own
  (`newWindow`), so each is in front and drawn. The browser is headless, so the windows are never seen. On the
  Mac (2026-12-14) the person's pictures still froze while the agent worked on: macOS probably counts a window
  that is never on a screen as covered, and the browser stops drawing a covered window. The flags Puppeteer and
  Playwright start with (`--disable-backgrounding-occluded-windows` and two more) keep it drawn. Not yet
  confirmed on the Mac.
- **A browser shows a part of Motion JPEG only once the next part's head has come.** With each picture
  sent as a whole part, Chrome showed the first never and each later one a picture late. Each picture is
  sent followed at once by the next part's head (`live.part`), and each shows as it lands.
- **A new tab's first page sends no `Page.frameNavigated`** (nor its load events) in Chrome 158: only
  `frameStartedNavigating` and the loading ones. Later navigations do. The tab's address is read once its
  load is done, so the browser page's address line is right from the first page.
- **Pictures stay off the event connection** (it keeps the last 1,000 items): the picture has a reply
  of its own.
- **On Windows two processes can bind one port** (KI-196), so a second scratch instance quietly answers
  half the requests. Stop one before you start the next.
- **Google's sign-in let the headless browser through** to the password step with a real address
  (2026-12-14), though `navigator.userAgentData.brands` is empty there (KI-195). A passkey cannot work
  headless: "Try another way" or the password can.

## How it is built

| file | what is in it |
|---|---|
| `plugin.py` | starting the browser, the pump, tabs, the actions |
| `page.py` | the scripts run in the page: the snapshot (elements get a `data-sb-ref` that lasts as long as the element), where to click, focusing a field, choosing an option |
| `live.py` | the browser page's picture (Motion JPEG parts) and the person's input as DevTools events |
| `pages/index/` | the browser page |

One thread of the plugin, the pump, reads everything the browser says for as long as it runs. It
hands replies to whoever waits for them and handles events, and never waits for a reply itself,
since it is the one reading them. An action returns at once, as in Playwright. A page's alert or confirm is answered OK, and a prompt is dismissed. A pop-up with an address is
closed, and the tab goes there instead. Downloads are refused. The user agent says Chrome, not
HeadlessChrome, since some sites refuse a headless one.

## Lessons from the first build (2026-12-10)

### Starting Chrome

- **The command line must never change**, or the person's "always" for running it stops matching. A
  random DevTools port broke that (KI-166). The port is now worked out from the profile's path.
- **With a fixed `--remote-debugging-port`, Chrome writes no DevToolsActivePort file.** It prints
  "DevTools listening on ws://..." instead, and the plugin reads that line from `proc.status`'s output.
  If the port is taken, Chrome listens on `[::1]` and says so, so the printed address is the one to
  trust: it never connects to a stranger on the port.
- **The kernel judges a connection on this computer by host and port** (`127.0.0.1:41234`), since each
  port there is another service. Before that fix (KI-167) an "always" for 127.0.0.1 covered every
  service on the machine.

### The guard that was tried

- **Judge requests, not clicks.** Most clicks send nothing, and the same button is harmless on one
  page and a purchase on another. HTTP already marks what writes: GET, HEAD and OPTIONS read, POST,
  PUT, PATCH and DELETE write. DevTools' Fetch domain can pause every request on every page, frame and
  worker before it leaves, if each target is attached with `waitForDebuggerOnStart` and gets
  `Fetch.enable` before it runs.
- **The layers were**: rules (a typed password, a cap on writes per action), noise (beacons, security
  reports, GraphQL queries that only read), then the decision model with five yes-or-no questions (is
  it lasting, does it reach other people, spend money, change the account, fit the action), then the
  person through a call of the plugin's own (`browser.confirm`) so the kernel asks and keeps "always"
  answers, per kind of change and site. A refused form was answered 204 so the page stayed put.
- **On a local shop and forum it asked exactly where it should** (an order, a reply, deleting the
  account, a password, a script sending the session elsewhere) and let a search, sorting, the cart, a
  draft's autosave and analytics go. About a second an action with deepseek-flash as the model.
- **A model alone is not enough.** Frontier models catch under 60% of the high-risk actions in
  WebGuard's dataset. Products that ship this (Operator, Claude in Chrome) confirm purchases, messages,
  sign-ins and account changes. The rules are the part that does not depend on a model.
- **The thresholds** (0.5, and 0.25 when the request does not fit the action) were set by hand and only
  checked on the test site.

### What an independent review broke, all confirmed by running it

- **Python and Chrome read addresses differently.** `http://b\@a/` is host a to Python and host b to
  Chrome. Read an address the way the browser will (a backslash is a slash) before judging it. The
  backslash fix is kept in the core.
- **Judging must be bounded.** A page that posted every 50 ms made each action take a minute and 600
  model calls, and after a password every write was held, so a click never returned. The time spent
  waiting for the person must not count against DevTools' own timeouts, or the action fails after the
  write was sent and the agent sends it again.
- **Service workers attach at the top level and belong to no tab.** A page's POST through a worker was
  judged twice, allowed once and refused once, and never arrived while the agent was told "Sent".
  `Network.setBypassServiceWorker` on each page fixed it.
- **A secret hides in more forms than one.** A typed password reached the model URL-encoded in the
  page's address and escaped inside nested JSON. Match the typed form, the URL-encoded forms and the
  JSON-escaped form, and hide the page's address and title too. Stored secrets go through
  `sdk.config.hide` (in the kernel, kept), which also hides keys.
- **Second Brain's own front end acts as the person**, so a browser that can post to it can answer
  the person's questions. It must be refused by rule, by the http port and `public_url`, and on every
  spelling of this computer (`sb.localhost`, `[::ffff:7f00:1]`, `127.1`, `0.0.0.0`).
- **A rule against cross-site writes after a password must end.** Without an end, every analytics
  post for the rest of the conversation asked the person, with no "always".
- **Left open**: an open redirect on an allowed site reaches any site, a beacon goes free whatever it
  carries (nearly always analytics, so judging each would cost a model call a click), and a write sent
  long after an action (Gmail's undo delay is 20 to 30 s) is not held.

### The page where the person watches

- **Pictures must not go through the event stream** (it keeps 1,000 items). The stream only said
  "picture n is ready", at most 15 a second, and the page read the newest JPEG through `sb.url`. The
  screencast ran only while someone watched.
- **The picture box must take the picture's shape.** Headless Chrome at `--window-size=1280,900` gave
  1254x800 frames, and a box fixed at 1280:900 put a click on "Place order" instead of "Add to cart".
  Measure clicks as fractions of the picture itself.
- **Testing a page from outside**: the shell runs each page in a sandboxed iframe, which is its own
  DevTools target (out of process), reached with `Target.setAutoAttach` on the page's session. A test
  that fills a field and submits at once beats the page's re-render, so it must wait a moment.

The code as it stood before it was taken out is commit 026fbc6a ("Improved the browser with a page."):
the guard is in `bundled/plugins/browser/guard.py` and `plugin.py`, and the page in `pages/view/`.

## Later

- **Images and Box.** TypeSafe's decision models take images (PNG or JPEG, 280 to 1568 pixels a side,
  so the 1280 by 900 screenshot fits) and answer a fifth kind of question, Box: where in the picture
  something is, as fractions of its width and height. Their docs mark both "Dreamer-ready", not yet
  production. Four uses, in this order:
  1. **The decision plugin passes images** (an `images` argument of `answer`, files it reads and
     sends as assets, with the header TypeSafe asks for). A plugin change, needed by the rest.
  2. **`find` falls back to sight** when the element list has nothing that fits (Choice answers
     "none") or the page is a canvas: a Noul ("is it there?", since a Box always answers a box),
     then a Box on the screenshot, then a click at its middle (`mouse_click`). Text stays first: it
     is cheaper and gives a ref that lasts.
  3. **A click by sight is judged as a click by ref**: the element at the point
     (`document.elementFromPoint`) is described by CONTEXT and judged by risk.py. Map the Box's
     fractions to the page's own width and height (`innerWidth`), not the picture's: the first build
     clicked "Place order" for "Add to cart" when the two differed.
  4. **A screenshot in the judging, only when the text leaves it open** (a Noul between about 0.2
     and 0.8): a checkout page shows its price and button better than its markup does, and images
     cost input tokens, so not for every action.
- **A skill for checking pages.** A skill that shows the agent how to open a page it made for the web
  front end (`/<plugin>/<page>`) in the browser, click through it, read it back and take a
  screenshot, so it checks its own pages before it says they work.
