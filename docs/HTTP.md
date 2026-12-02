# The HTTP front end

The `http` plugin (`bundled/plugins/http/`) is Second Brain's web front end. It serves a **shell** to every browser and phone that connects. The shell shows the kernel's dialogs on every device at once and draws plugins' **pages**: plain HTML folders that any plugin, or the agent, can write. Each page runs in a sandbox and talks only to its own plugin.

It requires nothing and knows no other plugin by name. Everything a page does reaches the kernel through ordinary SDK calls, so the kernel's policy applies to the web exactly as it does to the terminal. No kernel code is specific to it.

This is the map of the plugin as built. The other documents:

- `docs/WEB_PLAN.md`: the plan, the decisions taken, and what each step built and left out. Read it for *why*.
- The module docstring of `bundled/plugins/http/plugin.py`: every route, in full.
- `docs/AGENT_GUIDE.md`: the short version the running agent reads.
- `tests/plugins/test_http_plugin.py`: the promises, pinned (§12).

Contents:

1. Vocabulary
2. The files
3. Writing a page
4. `sb.js`, the page's one way out
5. How a page is boxed
6. Who may call
7. The event stream
8. Keeping devices and tabs in step
9. Pages' streams
10. Dialogs, notices and the bridge
11. Limits
12. Checking it
13. Not done yet

## 1. Vocabulary

| word | meaning |
|---|---|
| **shell** | the web app itself (`web/index.html` and `web/shell/`). It loads once per tab and owns the event stream, the dialogs, the notices, the router and every page's frame. It is the only code in the browser that holds the token. |
| **page** | a folder `pages/<page>/` in a plugin's folder, holding an `index.html` and anything beside it. It opens at `/<plugin>/<page>`. |
| **page member** | a method of the plugin marked `@capability(..., kind="page")`. It is the only thing a page can call. The `page` kind is defined by `http`, and without `http` it is an ordinary method. |
| **frame**, **box** | the sandboxed iframe a page runs in. In `frames.js` a *box* is the shell's record of one live frame: a page or a popup. |
| **popup**, **panel** | another page drawn over the current one with `sb.panel(...)`. It is a frame beside the page's, never inside it. |
| **kit** | shared files pages may import (`/kit/v1/`): `dom.js`, `form.js`, `base.css` and `form.css`. Versioned so pages written months ago keep working. |
| **device** | one browser or phone, which may have several tabs. |
| **holder** | the one tab in a browser that holds the event stream and passes events to the others. |
| **connection** | one open event stream, named by its `hello` event. Pages' streams are tied to a connection. |
| **event**, **live event** | an event has an id and is kept for replay. A live event (`hello`, `stream`, `stream_end`) has none, is not kept, and is never replayed. |
| **frame key** | a random key good for one page's files, for an hour after its last use. It is how a frame without the token loads its files. |
| **used** | a plugin did something that may change what its pages show. Its open pages are told to read again. |
| **member** (of a stream) | one page's reading of one `sb.stream`. A shared stream has several. |

## 2. The files

All are under `bundled/plugins/http/`.

| file | what it does |
|---|---|
| `plugin.py` | the server: routing; Host, Origin and token checks; static files; frame keys; `/api/call`; pages' streams; the event stream and its replay ring; dialogs; observers that send "used"; the bridge; its own page members. |
| `web/index.html` | the shell document: the bar (the breadcrumbs, the connection, the toast slot, Notifications), `#app`, the notices list and the dialog layer. No inline script. |
| `web/sw.js` | the service worker. The shell and kit are served from the device and refreshed behind it, and a tab is told when they changed: at its next load, or at once when the server sends `web_changed` (the shell asks the worker to fetch every file, and one reload then draws the new ones). It never touches `/api` or `/pages`. Bump `VERSION` when the list of files changes. |
| `web/manifest.webmanifest`, `web/favicon.ico`, `web/icon.png` | what makes it installable on a home screen. The logo (the repo root's `icon.ico`; `icon.png` is its 256 px image) is the one icon for every page. |
| `web/shell/main.js` | the start: token, service worker, routes (`/` is Home; `/<plugin>/<page>` is a page; anything else is not found). |
| `web/shell/api.js` | every call to `/api`, with the token. Every POST carries an `Idempotency-Key` and is retried on a network failure. |
| `web/shell/events.js` | the browser's one event stream: the Web Lock, the BroadcastChannel, snapshots, deduplication, takeover. |
| `web/shell/router.js` | History API routing. Links inside the app never reload it. `mark()` changes the address without drawing (`sb.go`). |
| `web/shell/frames.js` | pages and popups: frame keys, `prepare()` (puts `sb.js` and a `<base>` into the page's HTML), what a frame may ask (`handle()`), "changed" notices, covers, the "was updated" offer. |
| `web/shell/frame.html` | the document every frame starts as. It takes one message from the shell, the page's HTML, and becomes that page. |
| `web/shell/sb.js` | runs inside every page. It is the page's API (§4). |
| `web/shell/streams.js` | pages' streams on this browser: open, route items, claim them after a reconnect (and are sent what they missed), leave them when the tab closes, "interrupted". |
| `web/shell/dialogs.js` | the kernel's dialogs, drawn from their schema, with drafts kept on the device. |
| `web/shell/keep.js` | `localStorage` with writes collapsed to one per 500 ms, flushed when the page hides. |
| `web/shell/bar.js` | the bar's breadcrumbs. |
| `web/shell/notices.js` | the right end of the bar: Notifications and the list it opens, and toasts, which take its place for a moment. |
| `web/shell/home.js` | Home: plugins and their pages, and buttons that ask sample questions. |
| `web/shell/picker.js` | the path picker (`fs.list`), for dialogs and `sb.pick`. |
| `web/shell/dom.js` | the shell's re-export of the kit's `h()`. |
| `web/shell/shell.css` | the shell's styles. |
| `web/kit/v1/fonts/` | JetBrains Mono, 400 and 600, Latin (SIL Open Font License, `OFL.txt`): the bar's font, and first in a page's `--sb-font-mono`. |
| `web/kit/v1/` | `dom.js` (`h`, which puts text in as text), `form.js` (fields drawn from a schema), `base.css`, `form.css`. |
| `pages/settings/` | `/settings`: every plugin's settings, through the members `all_settings` and `change_setting`. |
| `pages/diagnostic/` | `/http/diagnostic`: checks each link (script, `sb.ready`, a call, a stream, a tap, `keep` across a reload, a popup, no network) and shows how the device stands. Open it first when a page misbehaves on a phone. |

## 3. Writing a page

A page is two things in a folder plugin:

```
my_plugin/
  plugin.py                 the members its pages call
  pages/
    notes/
      index.html            required; its <title> names it on Home
      app.js                anything else beside it: scripts, styles, images
```

```python
from kernel import Plugin, capability

class Notes(Plugin):
    name = "notes"

    @capability("notes", kind="page")
    def recent(self, sdk, limit: int = 20) -> list:
        """The latest notes, for the notes page."""
        ...
```

```html
<!DOCTYPE html>
<html><head><title>Notes</title></head>
<body><main><h1>Notes</h1><ul id="list"></ul></main>
<script type="module" src="app.js"></script></body></html>
```

```js
import { h } from "/kit/v1/dom.js";

const list = document.getElementById("list");
async function load() {
  const notes = await sb.call("recent", { limit: 20 });
  list.replaceChildren(...notes.map((n) => h("li", {}, n.title)));
}
await sb.ready();
load();
sb.on("changed", load);            // another tab, device, or the agent used this plugin: read again
```

**The rules:**

- **Put data in as text.** Use `textContent`, or `h()`, which does that. Never use `innerHTML` for anything a plugin or a model wrote.
- **A member that only reads must write nothing.** A write tells every open page of the plugin to read again. If that page's own read writes, it loops (throttled to once a second, but still a loop).
- **A member that yields is a stream** (§9), read with `sb.stream`, and `sb.call` refuses it. Mark it `shared=True` only when it is news from now on, the same for every reader (a follow). Never mark a stream that does work ("generate") as shared: a second page would join the first run instead of starting its own.
- **A page that shows one of several things** (a conversation, a folder) puts which one in its address with `sb.go("?c=5")`, follows back and forward with `sb.on("address")`, and names it in the bar with `sb.crumbs(["Trip planning"])`.
- **Keep secrets out of page data.** A page can leak what its own plugin hands it (§5).
- **Page calls are the person's own work.** The kernel roots them at "user", so what needs approval asks through the dialogs, and the call answers once the person has answered.

Home lists a new page at once. A person viewing a page whose files change is offered a reload; it never reloads under them. An error a page's script throws is shown once as a toast and written to the log, where the agent that wrote the page can read it.

## 4. `sb.js`, the page's one way out

The shell puts `sb.js` first in every page, so `window.sb` exists before the page's scripts run. Messages to the shell are JSON-RPC 2.0, using MCP Apps' method names where they mean the same (`ui/initialize`, `tools/call`, `ui/open-link`).

| call | what it does |
|---|---|
| `await sb.ready()` | the context: `{url: {path, search}, displayMode: "page" \| "popup", theme, platform, locale, timeZone, shell: {secure, installed, serviceWorker, connection, userAgent}, kept}`. |
| `await sb.call(name, args)` | a page member of this page's own plugin, and the value it returns. A failure rejects with an `Error` carrying `.code` and `.status`. It may wait while the person answers a question. |
| `for await (const item of sb.stream(name, args))` | a member that yields, item by item. Leaving the loop (`break`, `return`, a throw) stops it, and the generator's `finally` runs. It ends with an `Error` as a call fails. Code `"interrupted"` means the device was away while the stream went on past what the server keeps (its last 1,000 items), or ended without it: open it again. |
| `sb.on(type, fn)` | `"changed"`: `fn({reason})` when what the page shows may have changed. The reason is `"used"`, or `"resync"` after the shell lost touch. `"address"`: `fn({search})` when back, forward or a link changes this page's address. It returns a function that stops listening. |
| `sb.go(search, {replace})` | this page's own address: the query string after its path (`"?c=5"`; `""` for none). It adds a history entry, or replaces the current one, without reloading. A page that listens for `"address"` is told about back and forward. A page that doesn't is reloaded at the new address. In a popup it is only remembered. An address cannot carry a token. |
| `sb.crumbs([label \| {label, search}])` | this page's own levels in the bar, after its title: Home > page > these. The last is where the person is. One with a `search` (`"?c=5"`) is a link to this page at that address, as `sb.go` would go. `sb.crumbs([])` for none; at most 8. They are forgotten when the page is loaded again. |
| `sb.open(url)` | `"/plugin/page"` goes there in the shell. An `http(s)` address opens in a new tab after the person confirms (one such question at a time). Nothing under `/api`, and a token in the address is dropped. Links (`<a href="/plugin/page">`) do the same. |
| `await sb.panel("/plugin/page")` | that page as a popup over this one. It may be any plugin's page, and it calls its own plugin. It resolves when the popup closes, with `{ready}`: ms to its `sb.ready`, or `null` if its frame was kept from before. |
| `sb.close()` | in a popup: close it. |
| `await sb.pick("file" \| "folder", start)` | the shell's path picker; a path, or `null`. One at a time. |
| `sb.keep(key, value)` / `sb.keep(key)` | a small value kept for this page on this device (a draft, a choice), back after a reload. `sb.keep(key, undefined)` forgets it. Read it after `sb.ready()`. At most 256 K characters per page, keys and values; past that a value is not kept, and the log says so once. |

**`sb.*` only grows.** Pages the agent wrote are not rewritten when the shell changes, so a change to `sb.js` adds and never breaks.

## 5. How a page is boxed

The shell trusts no page. A page may be written by the agent or come from an installed plugin.

**How a page loads.**
1. The shell asks for a frame key (`POST /api/frames {plugin, page}`). It is refused with 409 if the plugin isn't running.
2. It reads `index.html` through the key, and `prepare()` puts `<base href="/pages/<key>/<plugin>/<page>/">`, `<script src="/shell/sb.js">`, the theme's variables and `/kit/v1/base.css` at the top of the page's `<head>`.
3. It makes an iframe with `sandbox="allow-scripts allow-forms"` and `src="/shell/frame.html"`, which is served with the frame CSP. The frame posts `sb/frame`. The shell answers once with the HTML, and `frame.html` writes it in and becomes the page. It takes no second message.

**What holds the line:**
- **An opaque origin.** The sandbox has no `allow-same-origin`, so the frame shares no storage, cookies or DOM with the shell, and cannot read the token.
- **No network.** The frame CSP (`FRAME_CSP` in `plugin.py`) has `connect-src 'none'`, `form-action 'none'`, no frames and no objects. Besides inline scripts and styles, a frame loads only from the server itself, which serves the page's own folder by key, `/shell/sb.js` and the kit. A frame's requests carry `Origin: null`, which is let through only for `/pages/` and `/kit/`; `/api` refuses it.
- **The shell names the plugin.** A page never says which plugin it calls. `frames.js` sends `b.plugin`, the plugin whose page that frame is. So `sb.call` reaches only the page's own plugin's `page` members: `_member` looks the method up in `kinds.list("page")` for that plugin and nothing else.
- **Messages are matched to their frame.** The shell answers only messages whose `event.source` is one of its frames' windows, and handles each as that box.
- **Keys are per page.** A key is good for the one plugin and page it was given for, and nothing outside that page's folder. Every frame of a page shares its one key, so opening many popups never pushes another page's key out. Path segments must match `SEGMENT` (no `..`, nothing hidden). Only known file types are served, up to 2 MiB.
- **Secrets are typed only into the shell.** Dialogs are the shell's own, drawn over everything, and the kit has no secret field for pages.
- **The API answers scripts only.** Under `/api`, a request the browser says an image, a script, a style or a frame made (`Sec-Fetch-Dest`) is refused, unless the person typed the address (`Sec-Fetch-Site: none`). The bridge acts only on POST. So `<img src="/api/app/restart">`, in a page or on any website, does nothing, and a frame that navigates itself to `/api/...` gets a 403.
- **Nobody else frames the shell** (`frame-ancestors 'self'`), so a site can't lay it under its own page to steal a click on Allow.
- **WebRTC is taken away.** No CSP directive controls it, so `sb.js` deletes `RTCPeerConnection` and its relatives before the page's scripts run.
- **What a page can ask of the shell is bounded:** 64 calls waiting, 8 streams, one picker or "open this link?" at a time, 5 errors logged (each one line), 256 K characters kept, an address of 2,000 characters without a token and never under `/api`. Text the page chose never reaches the shell's toasts, except its first error's message.

**Accepted, not stopped.**
- A sandboxed frame can still navigate itself to an outside address, carrying data in the URL; the shell's `frame-src 'self'` stops it in Chromium, but nothing guarantees it everywhere. Deleting WebRTC stops a careless page, not a determined one. So an untrusted page can leak what its own plugin gave it, without the approval a `net` call would need. Keep secrets out of page data.
- A page can draw something that looks like an approval.

## 6. Who may call

All of this is in `_request` and `_check`.

- **Host.** It must be this computer (`127.0.0.1`, `localhost`, `[::1]`), or the host of `http.public_url`. That stops a site that points its own name at this machine.
- **Origin.** A browser request from another origin is refused, unless the origin is local or listed in `http.allowed_origins` (the public URL's origin is added). So a site you visit can't drive Second Brain.
- **Token.** Every `/api` request through the proxy (any Host that is not this computer's) must carry `http.secret_token`, as `Authorization: Bearer <token>` or, for EventSource, `?token=`, compared in constant time. With no token set, proxied `/api` requests are refused. A local request needs it only if one is set. The shell's files, the kit and `/pages` need no token: they hold no secrets, and a home-screen app must load before it can ask for one. Page files need their key instead.
- **On a phone:** run `tailscale serve` in front, and set `http.public_url` and `http.secret_token`. Never publish the port to the open internet. Service workers and installing to the home screen need HTTPS, which `tailscale serve` gives.
- **A proxy must pass the browser's Host on.** `tailscale serve` does. One that rewrites it to `127.0.0.1` (nginx's default `proxy_set_header Host $proxy_host`) makes every request look local, and with no token set the whole tailnet gets everything. With nginx, set `proxy_set_header Host $host`.
- **The token on the device** lives in the shell's `localStorage`. A link may carry `?token=`; the shell keeps it and removes it from the address. Addresses the shell goes to itself never carry one, so a page cannot replace it. An iOS home-screen app has storage of its own, apart from Safari's, so it asks once.

## 7. The event stream

`GET /api/events` is one server-sent event stream per browser (§8). Events are numbered `<series>.<n>`. The series is random and changes each time the plugin loads.

- **The first frames.** Every connection starts with `: connected` and a live `hello {connection}`.
  - A client that gives its last id (`Last-Event-ID`, which EventSource sends on its own reconnects, or `?after=`) is sent what it missed, if the ring of the last 2,000 events still holds it.
  - Otherwise it is sent a `snapshot`, and listeners replace what they held.
- **No gap between replay and live.** `_open` registers the subscriber and builds the replay under the same lock (`_streams`) that `_emit` holds to number, keep and send an event. Pushes made before the handler returns are held by the kernel and sent after the first frames.
- **Keep-alives.** A `:` line every 15 s (`_beat`). A push that fails is how a closed tab is noticed.
- **Sending.** Every frame for a connection is queued under the lock, in order, and sent outside it (`_queue`, `_drain`). One thread sends to a connection at a time; another that finds it busy leaves its frames to that one. The kernel waits up to 30 s on a client that stops reading (a phone asleep). That holds up only the thread sending to it, never the other devices, new connections or the dialogs.

| type | carries | kept |
|---|---|---|
| `snapshot` | `dialogs`: what is open now | first frame only |
| `dialog` | `dialog {id, kind, title, body, schema, detail}` | yes |
| `dialog_closed` | `id`: answered or closed, on any device | yes |
| `notice` | something for the person (the `show` member) | yes |
| `pages` | a plugin or page came, went or changed state: read `GET /api/pages` again | yes |
| `page_changed` | `plugin`, `page`: a file of that page changed (`""` is any of the plugin's) | yes |
| `used` | `plugin`: its open pages read again | yes |
| `web_changed` | `web`: the shell's own files changed (a stamp of them); the shell has its service worker fetch them, then offers a reload | yes |
| `hello` | `connection`: this stream's name; `web`: the shell's files as they are now | live |
| `stream` | `id`, `n`, `items`: a page stream's next items, only to the connections reading it | live |
| `stream_end` | `id`, and `error` and `code` if it failed | live |

## 8. Keeping devices and tabs in step

The server owns all state. Devices hold copies and are told when to read again.

**One stream per browser.** On `localhost` the browser speaks HTTP/1.1 and allows about six connections per host across all tabs. An event stream holds one for good, so with a stream per tab the seventh tab hangs. So:
- one tab holds the stream (a Web Lock, `sb-events`) and passes events to the others over a BroadcastChannel;
- the tab the person is looking at takes it over (`steal`), and a waiting tab takes it when the holder closes;
- a visible tab that hears nothing from the holder for 25 s takes over;
- a new tab starts from `GET /api/snapshot`, holding back what the holder passes on meanwhile, then asks the holder for the current `hello`;
- events are deduplicated by id (series and n);
- where there are no Web Locks (a plain `http://` address that isn't localhost), every tab has its own stream.

**"Used" tells pages to read again.** `_heard` observes `fs.write`, `fs.write_bytes`, `fs.delete`, `fs.move`, `fs.mkdir`, `proc.run`, `config.write` and `kinds.call`. A plugin with a `pages/` folder is used when:
- it writes a file or a setting;
- a command it runs changed files (`proc.run`'s `changed`);
- another plugin writes one of its settings;
- one of its members of a kind other than `page` is called.

A page's own calls are not a use, or every read would echo back as a change; what they write is heard as the write. Uses are collected for 0.2 s, so a burst of writes is one event per plugin. The shell turns `used` into `sb.on("changed")` for that plugin's open pages, at most once a second per page. After a snapshot every page is told, with reason `"resync"`.

Not heard (KI-104): data a plugin keeps in another plugin's store (a database), and a command that changes files its command line didn't name. Observing every call (`"*"`) would hear them, but costs about 4 times on every plugin call until KI-103 is fixed in the kernel.

**Call ids.** Every POST from the shell carries an `Idempotency-Key`. On a network failure it is sent again with the same key after 0.5, 1.5 and 4 s. The server (`_once`) does a key once per path:
- a repeat waits for the first, up to 330 s (a call may run 300), and gets its answer;
- the same key with another body is refused;
- keys are kept 10 minutes, at most 1,000;
- they live in memory, so a repeat that arrives just after the plugin reloads runs again (accepted, KI-104).

**Pages in step with their plugin.**
- A page whose plugin stops is covered with a note and comes back by itself when the plugin runs again.
- A page that never starts (no `sb.ready` in 10 s) is covered with Reload.
- A page whose files change is offered a reload. Changes are heard through `page_changed`; an edit made outside Second Brain (an editor) is caught by comparing the page's stamp (`GET /api/pages/<plugin>/<page>`) when the tab or frame gets focus.

**The shell's own files.** The service worker serves the device's copy at once and fetches the server's behind it. When they differ it tells the tabs, which offer "Second Brain's web app was updated" with Reload.

**Drafts.** `sb.keep` and the dialogs' drafts are kept on the device only, in `localStorage`, at most 256 K characters per page. Secrets are never kept.

## 9. Pages' streams

A page member that yields becomes a kernel `Stream`. The http plugin reads it and sends its items over the browser's one event connection. There is no extra connection per stream.

**Opening** (`POST /api/streams {plugin, method, args, connection, member}`):
- The connection must be one of the open event streams (409 `not_connected` otherwise).
- The method must yield (400 otherwise).
- A shared member whose `[name, args]` matches a stream being read joins that stream, from its current item number. One that is closing (its last reader left) or still starting is not joined: a new reading starts.
- Otherwise the plugin calls `sdk.kinds.call` and starts `_pump` on one of its own threads. At most 16 streams are open at once (503 `busy`).
- It answers `{id, n}`.

**Reading.** `_pump` iterates the stream and sends each item as a live `stream` event, numbered, only to its members' connections, and keeps the last 1,000 items (`FLOW_RING`). When the stream ends, fails or is closed, `finally` closes it and sends `stream_end`. The ended flow is kept 30 s more, with its items and its end, so a reader whose connection died without the server knowing (a phone dropping a backgrounded tab) can still claim them; then it is dropped, and it never counts against the 16.

**Leaving.** `POST /api/streams/<id>/leave {member}`. When no members remain, the stream is closed, which stops the generator at its next `yield` (or through `when_closed`), and its `finally` runs.

**Reconnects.** In the shell (`streams.js`), each reading is a member that expects item `next`. A connection changes often: a reconnect, and every time another tab takes the stream over (a new tab, switching tabs, coming back to one).
- After a new `hello`, the shell claims every member on the new connection, with its `next` (`POST /api/streams/claim`). The server switches it over and, in the same breath under the lock, queues what was sent from `next` on, then the end if the stream ended meanwhile. So nothing is lost and nothing comes out of order.
- A member whose stream is gone, or went past what is kept, ends with `"interrupted"`.
- A stream still opening when the connection changes is claimed as soon as its open answers.
- An open refused with `not_connected` (the connection just died) waits for the next `hello` and tries once more.
- An item with `n < next` is a repeat and is skipped.

**Devices that go.** A tab that closes leaves its streams as it goes (`pagehide`, with a `keepalive` fetch that outlives the tab). A member whose connection is gone is marked lost. If it isn't claimed within 30 s, `_sweep` drops it, and a stream with no members left is closed.

**In the shell,** a frame may read 8 streams at once. Closing or replacing the frame closes its streams.

## 10. Dialogs, notices and the bridge

**Dialogs.**
- `ask` is a member of the kernel's `dialog` kind. It puts the question on every stream and waits for `POST /api/dialogs/<id>` (`{answer}`, or `{dismiss: true}` for the X).
- The answer is checked with `sdk.dialog.check`; one that doesn't fit is a 400 shown under the field, and the dialog stays open.
- An answer closes the dialog on every device (`dialog_closed`), and so does the kernel's cancel.
- With no browser connected, `ask` raises `unavailable` and the kernel asks another front end.
- The kernel asks one question at a time.
- `POST /api/ask` puts a sample question, so the dialogs can be tried with no other plugin.

**The bar.** The one thing the shell draws on every page: a thin row of its own at the top (2 rem, 2.25 on a touch screen, plus the notch), so nothing a page draws goes under it. Plain black on white, white on black in the dark, in JetBrains Mono.
- **At the left, the breadcrumbs:** Home > the page's title > its own (`sb.crumbs`). Only places one can go are crumbs, so a plugin is not one. On a narrow screen they scroll sideways with the last in view, and "Home >" stays pinned at the left.
- **At the right, "Notifications"**, with the unread count (a "|" before it only while the breadcrumbs scroll), opens the list of notices under the bar (the width of the screen on a phone). A tap elsewhere or Escape closes it.
- **A toast takes the place of "Notifications" for a moment**, with a flash: 5 s (an error 8 s), or until it is answered when it asks something ("This page was updated. Reload ×"). The breadcrumbs keep at least "Home >". The shell's toasts: a page or the web app was updated, a page's first error, a failed shell call, and each notice as it comes (a tap opens the list).
- **The connection** shows before "Notifications" only when it is not online ("offline ·").
- Dialogs and popups are drawn over the bar.

**Notices.** The `show` member (kind `frontend`) sends a `notice` event. The shell shows it as a toast and keeps the last 50 in the Notifications list on the device. A notice's text may link with markdown, `[label](address)`: `"Setting updated: [agent.api_key](/settings?key=agent.api_key)"` shows the label, linked. Only a page here (`/plugin/page?...`, never under `/api`) or an `http(s)` site, which opens in a new tab, becomes a link; any other is left as written. A toast shows the labels only, and a tap on it opens the list, where the links are. `url` still links the whole text of a notice without links of its own.

**Settings opens at one setting** with `/settings?key=<plugin>.<setting>`: scrolled to, marked, its field focused where there is a mouse, and named in the bar (Home > Settings > agent.api_key).

**The bridge** (`POST /api/<capability>/<method>`, always a POST: a GET answers 405) makes one SDK call per request, for the kernel's own calls the shell needs:
- `config` read and write;
- `approvals` mode, modes and `set_mode`;
- `plugins` list, describe, enable and disable;
- `kinds` defined and list;
- `info` list and describe;
- `fs.list` (the picker);
- `paths.get`;
- `app` restart and shutdown.

`_offered` writes each one out, so the kernel's grants see them. Anything else is 404. Pages can't reach the bridge: they have no network, and `/api` refuses `Origin: null`.

**Errors** answer `{"error", "code"}` with a status:

| status | when |
|---|---|
| 400 | bad arguments |
| 401 | the token is missing or wrong |
| 403 | the kernel refused, or the origin or host is refused |
| 404 | not there, or not offered |
| 409 | busy, not running, or not connected |
| 503 | unavailable, or too many |

## 11. Limits

| limit | value | where |
|---|---|---|
| events kept for replay | 2,000 | `RING`, plugin.py |
| keep-alive, and how soon a closed tab is noticed | 15 s | `BEAT`, plugin.py |
| a look at the shell's own files (`web/`), so an edit is offered as a reload | every 2 s | `WEB_CHECK`, plugin.py |
| a served file | 2 MiB | `MAX_FILE`, plugin.py |
| a frame key's life since last used; keys kept | 1 h; 64 | `KEY_LIFE`, `MAX_KEYS`, plugin.py |
| "used" collected for | 0.2 s | `USED_GAP`, plugin.py |
| call ids kept; for; a repeat waits | 1,000; 10 min; 330 s | `ONCE`, `ONCE_LIFE`, `ONCE_WAIT`, plugin.py |
| pages' streams open at once | 16 | `MAX_FLOWS`, plugin.py |
| a lost device's grace before its streams close | 30 s | `LOST_GRACE`, plugin.py |
| a stream's items kept, to send again after a connection changes | 1,000 | `FLOW_RING`, plugin.py |
| a request body | 4 MiB (413 above) | `MAX_BODY`, kernel/syscalls/listen.py |
| open requests and streams per listener | 64 (503 above) | `MAX_OPEN`, kernel/syscalls/listen.py |
| a plugin's threads | 32 | the kernel (pages' streams use 16 of http's) |
| calls one frame may have waiting | 64 | `MAX_PENDING`, frames.js |
| streams one frame may read | 8 | `MAX_STREAMS`, frames.js |
| popups kept alive after closing | 3 | `KEEP_PANELS`, frames.js |
| "changed" told to one page | once a second | `CHANGE_GAP`, frames.js |
| time for a page to start | 10 s | `START_WAIT`, frames.js |
| a page's address (`sb.go`) | 2,000 characters | `MAX_ADDRESS`, frames.js |
| what one page keeps on the device (`sb.keep`) | 256 K characters | `MAX_KEEP`, frames.js |
| the holder's beat; quiet before a takeover | 10 s; 25 s | `BEAT`, `QUIET`, events.js |
| a stream's last events kept in a tab, for an open not yet answered | 200, for 10 s | `EARLY`, streams.js |
| retries after a network failure | 0.5, 1.5, 4 s | `RETRIES`, api.js |
| a page's errors logged | the first 5 | sb.js, and `MAX_ERRORS`, frames.js |
| notices kept | 50 | `MAX`, notices.js |
| a page's own crumbs (`sb.crumbs`) | 8, of 100 characters | `MAX_CRUMBS`, frames.js |

## 12. Checking it

**The tests** (`tests/plugins/test_http_plugin.py`) run a real dispatcher and lifecycle with http and a small plugin, `pagey`, on a free port. Each test pins a promise:
- a page from another site, or an image naming the API, is refused; nobody else frames the shell; a proxied API call needs the token;
- the bridge offers only the kernel calls it lists, and only on POST;
- a question reaches every device, closes on all, and a reconnect catches up;
- the shell is served for any address, and nothing outside it;
- a page is read with its key and reaches only its own plugin's page members;
- the settings page shows every setting and never a secret;
- a write tells every device, a read never echoes, and a call sent again is done once;
- devices that drop and reconnect at random all end with the server's open questions (the convergence test);
- a stream comes item by item, a reader whose connection changed is sent what it missed, and a shared one is read once until its last reader leaves.

Run them with:

    .venv\Scripts\python -m pytest -q -p no:cacheprovider tests/plugins/test_http_plugin.py

**A scratch server.**
1. Make a data folder outside the checkout with `settings.json`:

        {"http.port": 8766, "kernel.standing": {"net.listen": {"allow": ["http:8766"]}}}

   The standing answer is needed because no console is there to approve listening.
2. Put a test plugin with pages in `<data>/workspace/plugins/<name>/`.
3. Run `SECOND_BRAIN_DATA=<data> python main.py --no-repl` and open `http://localhost:8766`.

**In a browser.** The shell's behaviour across tabs (the shared stream, takeovers, streams, `sb.go`) was checked by driving headless Edge over the DevTools protocol from Node: open tabs, evaluate inside a page's frame, read the results. When you do this, use a profile folder of your own and stop only that Edge, never every `msedge` process.

**On the phone.** Open `/http/diagnostic` through `tailscale serve`. Every row should pass, and the device rows should show https, installed and the service worker.

## 13. Not done yet

See `docs/WEB_PLAN.md`, "Steps" and "Plugin gaps found in review", for the full list. The main ones:
- **The look:** theme tokens, the theme choice, the rest of the kit.
- **Page calls that wait** should answer 202 at once, with the result on the stream. A call held open by an approval keeps one of the browser's six connections on `localhost`.
- **Binary data:** `sb.url` for bytes a plugin makes, and uploads over 4 MiB sent in pieces.
- **What a frame may use on the device:** clipboard, downloads, microphone and camera (declared permissions).
- **Which page each device is showing,** for notices and push.
- **Pairing,** and a token per device.
- **The rest of the sync work:** `sb.keep` on the server, the read cache, and queued offline writes.
- **Kept-alive page frames** (only popups are kept today), and drawers and sheets.
- **Push notifications**, a separate optional plugin (step 7).
- **KI-103 and KI-104**, the gaps in "used".
