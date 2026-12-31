# The HTTP front end

The `http` plugin (`bundled/plugins/http/`) is Second Brain's web front end. It serves a **shell** to every browser and phone that connects. The shell shows the kernel's dialogs on every device at once and draws plugins' **pages**: plain HTML folders that any plugin, or the agent, can write. Each page runs in a sandbox and talks only to its own plugin.

It requires nothing and knows no other plugin by name, but for `/chat`, the favorite a new setup starts with. Everything a page does reaches the kernel through ordinary SDK calls, so the kernel's policy applies to the web exactly as it does to the terminal. No kernel code is specific to it.

This is the map of the plugin as built. The other documents:

- The module docstring of `bundled/plugins/http/plugin.py`: every route, in full.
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
| **page** | a folder `pages/<page>/` in a plugin's folder, holding an `index.html` and anything beside it. It opens at `/<plugin>/<page>`; a page named `index` opens at `/<plugin>` too (the chat plugin's page is `/chat`). A plugin named `shell`, `kit`, `pages` or `api` would lose its address to http's own files on a reload. |
| **page member** | a method of the plugin marked `@capability(..., kind="page")`. It is the only thing a page can call. The `page` kind is defined by `http`, and without `http` it is an ordinary method. |
| **frame**, **box** | the sandboxed iframe a page runs in. In `frames.js` a *box* is the shell's record of one live frame: a page or a popup. |
| **popup**, **panel** | another page drawn over the current one with `sb.panel(...)`. It is a frame beside the page's, never inside it. |
| **kit** | shared files pages may use (`/kit/v1/`): the tokens and base sheet every page is given, Preact + HTM, the components (`ui.js`), `dom.js` and `form.js`. Versioned so pages written months ago keep working (§3, "The kit"). |
| **device** | one browser or phone, which may have several tabs. |
| **holder** | the one tab in a browser that holds the event stream and passes events to the others. |
| **connection** | one open event stream, named by its `hello` event. Pages' streams are tied to a connection. |
| **event**, **live event** | an event has an id and is kept for replay. A live event (`hello`, `stream`, `stream_end`) has none, is not kept, and is never replayed. |
| **frame key** | a key good for one page's files, and always the same for that page on this computer, so a page left open over a restart still loads them. It is how a frame without the token loads its files. |
| **used** | a plugin did something that may change what its pages show. Its open pages are told to read again. |
| **member** (of a stream) | one page's reading of one `sb.stream`. A shared stream has several. |

## 2. The files

All are under `bundled/plugins/http/`.

| file | what it does |
|---|---|
| `plugin.py` | the server: routing; Host, Origin and token checks; static files; frame keys; `/api/call`; pages' streams; the event stream and its replay ring; dialogs; observers that send "used"; the bridge; its own page members. |
| `web/index.html` | the shell document: the bar (the breadcrumbs, the connection, the toast slot, Notifications), `#app` (the shell's own views: Home, "not found"), `#pages` (every page's frame), the notices list and the dialog layer. No inline script. The server writes the shell's stamp into it as it serves it (`<meta name="sb-web">`). |
| `web/sw.js` | the service worker. The shell and kit are answered from the device, never asked of the server on the way. When the server's stamp (in every `hello`, and in `web_changed`) is not the one the tab was drawn from, the tab asks the worker to refresh: it fetches every file into a new copy named by the stamp, which replaces the old one whole, and tells the tabs, which load themselves again or offer to (§8). It never touches `/api`, `/pages` or a page's frame. Bump `FIRST` when the list of files changes. |
| `web/manifest.webmanifest`, `web/favicon.ico`, `web/icon.png` | what makes it installable on a home screen. The logo (the repo root's `icon.ico`; `icon.png` is its 256 px image) is the one icon for every page. |
| `web/shell/main.js` | the start: token, service worker, routes (`/` is Home; `/<plugin>/<page>` is a page, `/<plugin>` its page named `index`; anything else is "No page here", `notFound` in `frames.js`, with the drawing of an empty place). |
| `web/shell/api.js` | every call to `/api`, with the token. Every POST carries an `Idempotency-Key` and is retried on a network failure. |
| `web/shell/events.js` | the browser's one event stream: the Web Lock, the BroadcastChannel, snapshots, deduplication, takeover. |
| `web/shell/router.js` | History API routing. Links inside the app never reload it. `mark()` changes the address without drawing (`sb.go`). The address drawn last is kept on the device, and the shell opened afresh at `/` (the app launched, a new tab) goes back to it. |
| `web/shell/frames.js` | pages and popups, kept loaded in one pool (§6, "Kept pages"): opening a page, `prepare()` (puts `sb.js` and a `<base>` into the page's HTML), what a frame may ask (`handle()`), "changed" notices, covers, the "was updated" notice, the favorites. |
| `web/shell/pages.js` | every plugin's pages (`GET /api/pages`), read once for the whole shell and again when the server says they changed: `frames.js` (the favorites, a page whose plugin stopped), Home's map and the command bar follow the one list. Starring a page writes through it. |
| `web/shell/frame.html` | the document every frame starts as. It takes one message from the shell, the page's HTML, and becomes that page. Until then it is drawn in the shell's scheme (`#light` or `#dark` on its address), so a page opening in the dark doesn't flash white; the frame is hidden until it gets there, and the page it becomes starts with that scheme as a `<meta>`, for the same reason. |
| `web/shell/sb.js` | runs inside every page. It is the page's API (§4). |
| `web/shell/streams.js` | pages' streams on this browser: open, route items, claim them after a reconnect (and are sent what they missed), leave them when the tab closes, "interrupted". |
| `web/shell/dialogs.js` | the kernel's dialogs, drawn from their schema, with drafts kept on the device. Like the path picker and a popup's frame, drawn as the bar is (square, black on white or white on black, JetBrains Mono), so what the shell asks never looks like part of a page. |
| `web/shell/signal.js` | the drawing over an approval: the call as a signal, from who started it through each plugin of its chain to the one that asks, which stops short of what it wants (the kernel is the gap). The person is green, so work a plugin started by itself has no green in it; a plugin that asks and is not bundled is hollow. What is wanted is named by the call's capability (`net`: Internet, `fs`: Files; a plugin's by its name). Allowed, the two sides fuse; always allowed, the join thickens; denied, the branch draws back; always denied, what it reached for goes dark too. |
| `web/shell/drawings.js` | two more drawings made of the kit's shapes. Signing in (`main.js`): a receptor with an empty slot, and what is typed a green molecule; the right token folds into the slot and the cell closes over it and takes it in, a wrong one does not fit. Home comes once it is in, about a second later. A page that stopped or did not start (`frames.js`, `cover`): the fiber from its plugin to the page has come apart. Reload grows it together, and the page is shown once it is whole (at most 0.85 s, spent loading). |
| `web/shell/keep.js` | `localStorage` with writes collapsed to one per 500 ms, flushed when the page hides. |
| `web/shell/bar.js` | the bar's breadcrumbs. |
| `web/shell/notices.js` | the right end of the bar: Notifications and the list it opens, and toasts, beside it after a slash for a moment (in its place on a narrow screen). |
| `web/shell/cards.js` | the cards: a new plugin, a new page, a plugin deleted, a page or the web app to reload, each over whatever is on screen with a small scene of its cells (§10, "Cards"). |
| `web/shell/scenes.js` | those scenes: a handful of cells in which one thing happens (a cell divides, a page grows in one, a page is renewed out of the nucleus, every cell is renewed, a cell comes apart) and then all is still. A page whose plugin is not running has one too (`frames.js`): its cell as it is on Home, which fills again when the plugin runs. For a person who asked for less motion, only the last picture. |
| `web/shell/power.js` | Second Brain itself, as this browser knows it: running, updating, quitting, restarting or off. From the event `stopping` and from Power on Home; it is back at the next `hello` after the connection went. During a restart it asks `/api/health` every 0.7 s, and after 90 s it counts as off. |
| `web/shell/push.js`, `web/shell/push-sw.js` | push notifications, the browser's side: permission and the subscription (`push.js`, checked at every start), and the service worker's push and tap handlers (`push-sw.js`, imported by `sw.js`). With the push plugin's `message()`, the only code that knows how a browser takes a push. §10, "Push". |
| `web/shell/home.js` | Home, the control panel, drawn with the kit (in Blocky, its default look): the command bar; the plugins and their pages as one map (`cells.js`), where a plugin is looked into, turned on or off, and its pages starred; light or dark, this device's notifications (with the push plugin), the approval mode, and Power (one menu: Update, which is the console's `/update`: the checkout made exactly the branch it follows on GitHub, edits, unpushed commits and untracked files thrown away and listed; Update and restart; Restart; Quit). |
| `web/shell/brain.svg` | the brain at the foot of Home, in lines of one width. The shell uses it as a mask, so it takes the color of the light or dark look; opened by itself it is teal. |
| `web/shell/cells.js` | the map on Home. Every plugin is a cell, and its pages are cells inside it: links, the favorites the largest, green, along the top. A plugin with no page is a small cell without a name. One that is off is dark, one that failed is red. Pressing a cell's dot looks inside: the cell swells and shows what the plugin is, its switch, and its pages with their stars, while it grows a dendrite to each plugin it needs, and each that needs it grows one to it (`wires.js`); those are named, and the line under the map says the same in words. While the kernel asks about turning one off, what would stop with it is dashed. Everything moves on springs, and nothing is drawn while the map is still; with reduced motion asked for, it changes at once. The command bar opens a cell by name (`lookInto`). The map also shows what happens to a plugin and to Second Brain itself. A new plugin's cell grows from a dot while the others make room, one that was edited is renewed out of its nucleus, and one that was deleted comes apart. When Second Brain quits or restarts, each cell draws back into its nucleus in the kernel's order (what needs others first), and after a restart they come back the other way round; while it is off the nuclei are hollow. While it updates, a slow wave passes through the cells. The line under the map says each in words. What happens while the map is out of sight is shown when the person is back on it. |
| `web/shell/skin.js` | what cells are drawn and moved with, for the map and the scenes: the springs, the outlines, the words, a cell's renewal and its remains. |
| `web/shell/foam.js` | the map's geometry, with no drawing in it: where the cells lie at rest and around an open one (a weighted Voronoi diagram, settled step by step; the map moves along those steps, so no cell crosses another), their rounded outlines, and the room for names and pages. Each plugin has its own place, so a new one or a starred page moves the others little. |
| `web/shell/wires.js` | the ways of the dendrites: along the empty space between the cells, the shortest from the open cell to each other one, joined where they share a street and thicker there. |
| `web/shell/commands.js` | the command bar: on Home, and over any page with Ctrl+K (Cmd+K on a Mac). Runs commands (the kind `command`), opens pages, plugins (on Home's map) and settings, picks light or dark. |
| `web/shell/scheme.js` | light or dark: the person's choice (System, Light, Dark), kept on the device, set on the shell and on every page. |
| `web/shell/scheme-first.js` | the same choice set on the shell before its first paint: modules run only once all have arrived, too late to keep a dark shell from showing white first. |
| `web/shell/picker.js` | the path picker (`fs.list`), for dialogs and `sb.pick`. |
| `web/shell/recorder.js` | the recorder, for `sb.record`: a page's frame has no origin, so the browser refuses it the microphone ("Invalid security origin", in Chrome, whatever its `allow`); the shell records in a small rounded bar that names the page when pointed at, over the box the page names or low in the middle. It also makes pages' sound play in an iPhone's Silent Mode (§5, "Sound"), except while the microphone is in use. |
| `web/shell/dom.js` | the shell's re-export of the kit's `h()`. |
| `web/shell/shell.css` | the shell's styles. |
| `web/kit/v1/` | `tokens.css` (every value, by name, in cascade layers), `base.css` (the elements; imports `form.css` and `ui.css`), `preact.js` (Preact 10 + hooks + HTM, bundled once), `ui.js` (components and hooks), `ui.css`, `icons.js`, `code.js` (`Code`: text coloured by language), `markdown.js` (`Markdown`: drawn as elements), `file.js` (`FileView`: a file drawn as what it is), `pdf/` (pdf.js, which `file.js` loads the first time it draws a PDF), `mark.svg` (the working mark), `dom.js` (`h`, which puts text in as text), `form.js` (fields drawn from a schema), `shapes.js` (organic shapes that touch, swell and fuse, worked out as distances: what the drawings over an approval, a stopped page, the sign-in and a summarized chat are made of; a page may use it too). |
| `web/kit/v1/fonts/`, `licenses/` | JetBrains Mono, 400 and 600, Latin, and Second Brain Display (Latin, one weight), made for Second Brain from its logo's lettering; the licences of JetBrains Mono (OFL), Preact (MIT), HTM (Apache-2.0), Lucide's icons (ISC) and pdf.js (Apache-2.0). |
| `pages/settings/` | `/settings`: every plugin's settings, through the members `all_settings` and `change_setting`, with an index of the plugins (beside them, or above them on a phone) and a search. |
| `pages/permissions/` | `/http/permissions`: the person's standing answers ("Always allow" and "Always deny"), allowed then denied, each named by its method's label, and each taken back with a button (the members `permissions` and `take_back`; the kernel asks first, as for `/permissions remove`). Home's Approval mode row links here. |
| `pages/diagnostic/` | `/http/diagnostic` (hidden from Home and the command bar, like `/http/kit`: for developers): checks each link (script, `sb.ready`, a call, a stream, a tap, `keep` across a reload, a popup, no network) and shows how the device stands. Open it first when a page misbehaves on a phone. Below, a question of every kind, put through the member `try_question`, to try the dialogs with. |

## 3. Writing a page

A page is two things in a folder plugin:

```
my_plugin/
  plugin.py                 the members its pages call
  pages/
    notes/
      index.html            required; its <title> names it on Home (<meta name="robots" content="noindex"> leaves it off Home and the command bar);
                            its <meta name="description"> says what it is for, in a line in the person's words: the info tool shows it
                            (topic "pages", the http plugin's member pages) and its search finds the page by it
                            <meta name="sb-popup" content="large"> opens it as a popup that fills most of the screen (a browser, a map)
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

Home lists a new page at once. A person viewing a page whose files change is offered a reload; it never reloads under them. One not on screen is made afresh before it is next seen, without a word. An error a page's script throws is shown once as a toast and written to the log, where the agent that wrote the page can read it.

### The kit

The kit (`/kit/v1/`) is the baseline look and the parts a page is built from. It is three layers, each optional, each built on the one under it. `/http/kit` (hidden: open it by its address) shows every part, in both of the kit's looks, with tokens on sliders.

**1. Tokens** (`tokens.css`, given to every page). Every colour, font, size, corner and duration, as a CSS variable: `--sb-bg`, `--sb-fg`, `--sb-card`, `--sb-surface`, `--sb-muted`, `--sb-line`, `--sb-accent`, `--sb-bad`, `--sb-caution`, `--sb-notice`, `--sb-highlight` (selected text and `<mark>`), `--sb-font`, `--sb-font-mono`, `--sb-text`, `--sb-space`, the radii, control heights and motion. The values are the old UI's (V3's `theme.js`): achromatic `oklch` and only three hues, each with a meaning, plus a highlighter yellow for selected text. Two more come from the poster: `--sb-live` (teal: what Second Brain is or does, such as the send button, the map on Home and the bars of Token usage) and `--sb-you` (green: what is the person's, such as their words in a chat). Text on them is `--sb-live-fg` and `--sb-you-fg`. Colour says one of these things or is left out. Each colour is `light-dark(light, dark)`: the person picks System, Light or Dark on Home, the shell sets `<html data-scheme>` on every page, and the tokens follow at once, with no reload (a page that sets `color-scheme` itself wins). A page drawing its own colours (a canvas) hears the change in `sb.on("scheme")`. Nothing else in the kit writes a raw value. A few tokens exist to be turned: `--sb-round` (scales every corner; 0 is square), `--sb-font-display` (headings' face), `--sb-heading-weight`, `--sb-heading-case`, `--sb-heading-tracking`, `--sb-hairline`, `--sb-measure` (the reading column). A page's flair (its own colours, faces and effects) is its own: the kit gives it none.

**2. Base** (`base.css`, given to every page). The elements themselves: body, headings, links, `<main>` as a reading column, buttons, fields, tables, code, quotes, scrollbars and one focus ring. A page that uses no class at all still looks like Second Brain. The first kit's classes (`.sb-secondary`, `.sb-ghost`, `.sb-card`, `.sb-muted`, `.sb-problem`) still work.

**3. Components** (`ui.js`, imported by pages that want them). Preact + HTM: a component is a function from data to what to draw, and HTM writes that in a plain template string, so there is no build step.

```js
import { html, mount, Page, Section, List, Row, Button, useCall, useAction } from "/kit/v1/ui.js";

function App() {
  const notes = useCall("recent", { limit: 20 });      // read, and read again whenever the plugin is used
  const [add, adding] = useAction("add");
  return html`<${Page} title="Notes" actions=${html`<${Button} icon="plus" busy=${adding.busy} onClick=${() => add({ text: "New" })}>Add<//>`}>
    <${Section} title="Recent">
      <${List}>${(notes.data || []).map((n) => html`<${Row} key=${n.id} title=${n.title} meta=${n.when} />`)}<//>
    <//>
  <//>`;
}
mount(App);                                              // waits for sb.ready(), then draws into <body>
```

- **Layout:** `Page` (title, subtitle, actions, mark; `wide`), `Header`, `Section` (its title is a small mono label), `Stack`, `Cluster`, `Card`, `List`, `Row` (title, detail, meta, actions; `href` or `onClick` makes it a link or a button).
- **Controls:** `Button` (`variant` primary, secondary, ghost or danger; `size="sm"`; `icon`; `busy`), `IconButton`, `Field` (label, hint, error around an input), `Select`, `Switch`, `Tabs`, `Menu`, `Collapsible`.
- **Status:** `Pill` and `Callout` (tone bad, caution or notice), `Empty` (`drawing` puts the kit's drawing of an empty place over it, for a page with nothing to show yet; by hand, `<div class="sb-nothing"></div>`; `mark` puts the page's own mark there, not finished yet), `Mark` (a page's mark: `lines`, a list of path data drawn 100 x 100 with a line 7 wide, in `--sb-line-art`, teal in the light and green in the dark; `Page` and `Header` put it beside the title. Each page keeps its own in a `mark.js`; a page drawn by hand puts `<svg class="sb-mark" viewBox="0 0 100 100">` in its `sb-header`), `Spinner` (`<span class="sb-spinner">` by hand), `<span class="sb-working">` (the icon's curl, turning, for an agent at work; a spinner is for anything else), `Icon` (`icons.js`: a few of Lucide's; a page may add its own).
- **Hooks:** `useCall(name, args)` gives `{data, error, loading, reload}` and reads again on `sb.on("changed")`; `useAction(name)` gives `[run, {busy, error}]`; `useKept(key, initial)` is `useState` kept on the device; `useAddress()` gives the page's query as `URLSearchParams` and `go()`; `useCrumbs(list)` sets the bar's crumbs. `useFollow(name, args, changed)` calls `changed()` for each item a stream member yields and when the tab comes back into view (args `null`: not now). `sendFile(file, send, onPart)` sends a file a part at a time: `send({data, token, last})` makes one call, data in base64, token from the answer before.
- Every component takes `class` and `style` and passes other attributes to its element. `html`, `render` and Preact's hooks are exported from `ui.js` too, so a page imports from one place.

**Code and Markdown** are modules of their own, loaded only by the pages that import them (a file viewer, a chat):
- `Code` (`/kit/v1/code.js`): `` html`<${Code} text=${source} lang=${languageOf("a.py")} wrap=${false} />` ``. It colours by pattern, not by parsing (comments, strings, numbers, keywords, called names, types, and a few marks per language) for Python, JavaScript and TypeScript, the C family (C, C++, C#, Java, Go, Rust, Swift, Kotlin...), shell, PowerShell, CSS, HTML and XML, JSON, YAML, TOML and INI, SQL, Markdown and diffs; `languageOf(name)` picks one from a file's name, `languageNamed(word)` from a fence's ```` ```py ````. Line numbers are drawn by CSS, so copying takes none, and stay put as a long line scrolls. Past 400,000 characters it draws plain text, and past 20,000 lines it numbers none. Its colours are tokens: `--sb-code-comment`, `-keyword`, `-string`, `-number`, `-function`, `-type`, `-property`, `-meta`, `-added`, `-removed`.
- `Markdown` (`/kit/v1/markdown.js`): `` html`<${Markdown} text=${reply} />` ``. Headings (with ids, for `#links`), emphasis, strike, code (coloured by `Code`), quotes, nested and task lists, tables, rules, links and images. It builds elements and never HTML, so what a model or a file wrote can't run or restyle anything; HTML in the text shows as text, except `<br>`. `link(href)` and `image(src)` props let the page decide where links go and where pictures load from (by default, as written, and only `data:` pictures, since a page loads nothing from outside).
- `FileView` (`/kit/v1/file.js`): `` const { file } = useFile(path); html`<${FileView} file=${file} />` ``. A file drawn as what it is: text and code (with `Code`), Markdown (drawn, or its source with `view="source"`), CSV and TSV as a table (or their source), PDFs (pdf.js, loaded only then), pictures, sound and video, and for anything else its type and size. `short` draws a preview: the first lines of a text, a picture or player kept small. It is the file viewer's drawing half, so every page shows a file alike; the reading half is page members named `describe`, `text`, `file` and `chunk` (the viewer plugin's), reached through a source `{call(name, args), url(path)}`: by default the page's own plugin's, and for a page of another plugin, members of its own that pass the call to the viewer's. `href(path)` says where a link in a Markdown file to another file goes.

**Two looks.** Blocky is the default (Henry, 2026-12-02): one mono font, square corners, hard 1px lines, no shadows, the title after a `> `, the other headings in capitals, and the terminal's line spinner (`| / - \`). Round is for a page that writes `<html data-look="round">`: V3's, with round corners, a sans face and a ring spinner (a chat with bubbles, say, for variety). Any element with `data-look="round"` is Round inside, so a Blocky page can hold a Round part: the agent's chat has a Blocky side panel beside a Round column of bubbles. (The tokens made from others, the corners and the focus line, are made again on that element: a custom property is worked out where it is set.) Blocky is a set of tokens and a few rules over Round's (`:root:not([data-look="round"])`), in the kit's layers like the rest, so a page's own CSS still wins over it.

**The title's font.** Titles are in Second Brain Display, in both looks: a page's `h1`, a name from the disk included (the file explorer, the viewer), and the titles of the shell's dialogs, popups and cards. Any element of a page takes it with the class `sb-title` (`<h2 class="sb-title">`), and a page's own CSS has it as `var(--sb-font-title)`. Its letters fuse with their neighbours as the logo's do (the OpenType feature `calt`), which reads well only from about 60px, so the base sheet turns that off; a page with a title that large turns it on with `font-feature-settings: normal`, as Home does, and leaves `letter-spacing` at 0. Headings inside `Markdown` stay in the text's font, and a section's label in mono. `--sb-font-display`, set by a page, replaces it, for every heading. The font's source is `bundled/font/` in the repository.

**Where a page's own look goes.** The kit's rules are in cascade layers (`sb.tokens`, `sb.base`, `sb.components`). Whatever a page writes outside a layer wins over all of them: no `!important`, no specificity contest. The kit is the floor, never the ceiling. In order of how far a page goes:
1. **Set tokens:** `:root { --sb-accent: hotpink; --sb-round: 0; --sb-font-display: "My Face", serif; }`. Every component follows.
2. **Add rules:** `.sb-card { border-style: dashed; }`, a background texture, a heading's stretched letters.
3. **Bring its own:** fonts and images in its own folder (the frame loads them), its own markup and classes, or none of the kit at all.

The kit's own Blocky look (`tokens.css`, set over Round's values) is a worked example of the first two.

## 4. `sb.js`, the page's one way out

The shell puts `sb.js` first in every page, so `window.sb` exists before the page's scripts run. Messages to the shell are JSON-RPC 2.0, using MCP Apps' method names where they mean the same (`ui/initialize`, `tools/call`, `ui/open-link`).

| call | what it does |
|---|---|
| `await sb.ready()` | the context: `{url: {path, search}, displayMode: "page" \| "popup", theme, platform, locale, timeZone, shell: {secure, installed, serviceWorker, connection, userAgent}, kept}`. |
| `await sb.call(name, args)` | a page member of this page's own plugin, and the value it returns. A failure rejects with an `Error` carrying `.code` and `.status`. It may wait while the person answers a question. |
| `await sb.url(name, args)` | an address for the bytes a page member of this page's own plugin returns, for `<img>`, `<video>`, `<audio>`, an `<iframe>` or a download link. The member is called when the browser reads the address, so it reads with its plugin's own rights; http only passes the bytes on. It returns bytes, text, or `{data: bytes, type: "image/png", size}` (with no `type`, one is guessed from an argument `name` or `path`). A `save_as` name in it makes the answer a download of that name (`Content-Disposition: attachment`): a page's `download` attribute is ignored, since its frame is another origin. One that also takes `offset` and `length` is asked for a window at a time (4 MiB at most), as a player seeks or a big file arrives; one that doesn't is read whole and the range cut from it. One that yields is a reply left open: its first item is `{type}` (`"multipart/x-mixed-replace; boundary=frame"` for a live picture in an `<img>`), and each later item, bytes, is written as it comes. A write waits while the reader is slow, so a member that yields its newest picture each time never runs ahead of the network. It is never cached and takes no range. The same name and args give the same address, which lasts an hour since it was last read (256 kept). An HTML or SVG answer is served sandboxed. |
| `sb.on("seen", fn)` | `fn({seen})` when the page goes out of sight (the person went to another page, or closed its popup: it stays loaded) and when it comes back. A page that streams or animates pauses while unseen; its sound stops and comes back by itself (§5, "Sound"). |
| `for await (const item of sb.stream(name, args))` | a member that yields, item by item. Leaving the loop (`break`, `return`, a throw) stops it, and the generator's `finally` runs. It ends with an `Error` as a call fails. Code `"interrupted"` means the device was away while the stream went on past what the server keeps (its last 1,000 items), or ended without it: open it again. |
| `const s = sb.socket(name, args, receiver)` | a live connection both ways with this page's plugin (§9a), for what goes fast and both ways at once (a live picture and the clicks on it). What the member `name` yields (it is also given `socket=`, an id of this connection) comes to `s.on("message", fn)` as it is made: bytes as an `ArrayBuffer`, anything else as JSON. `s.send(value)` sends JSON, or an `ArrayBuffer` as bytes, to the member `receiver` (one that does not yield), called with the args, `socket=` and `message=`, one message at a time and in order. What is sent before `s.on("open")` waits for it. `s.on("close", fn)` once it ends, with `{error, code}` if it failed. `s.close()` ends it, and is not told back. Nothing paces it: a page that shows pictures says which it has drawn, and the member sends no more ahead of that. |
| `sb.on(type, fn)` | `"changed"`: `fn({reason})` when what the page shows may have changed. The reason is `"used"`, `"resync"` after the shell lost touch, or `"shown"` when a page or popup kept loaded while hidden is seen again and something changed meanwhile. `"address"`: `fn({search})` when back, forward or a link changes this page's address. `"scheme"`: `fn({scheme, theme})` when the person picks light, dark or the system's on Home (the kit's colours follow by themselves). It returns a function that stops listening. |
| `sb.go(search, {replace})` | this page's own address: the query string after its path (`"?c=5"`; `""` for none). It adds a history entry, or replaces the current one, without reloading. A page that listens for `"address"` is told about back and forward. A page that doesn't is reloaded at the new address. In a popup it is only remembered. An address cannot carry a token. |
| `sb.crumbs([label \| {label, search}])` | this page's own levels in the bar, after its title: Home > page > these. The last is where the person is. One with a `search` (`"?c=5"`) is a link to this page at that address, as `sb.go` would go. `sb.crumbs([])` for none; at most 8. They are forgotten when the page is loaded again. |
| `sb.open(url)` | `"/plugin/page"` goes there in the shell. An `http(s)` address opens in a new tab after the person confirms (one such question at a time). Nothing under `/api`, and a token in the address is dropped. Links (`<a href="/plugin/page">`) do the same. A link `#part` scrolls to it in the page, `?c=5` is this page at that address (in the shell's view as a crumb is: a page that listens for `"address"` is told, one that doesn't is loaded there; in a popup it is only told), and a relative one (`../other`) is another page of this plugin: none takes the frame off its page. |
| `await sb.panel("/plugin/page")` | that page as a popup over this one. It may be any plugin's page, and it calls its own plugin. It resolves when the popup closes, with `{ready}`: ms to its `sb.ready`, or `null` if its frame was kept from before. |
| `sb.close()` | in a popup: close it. |
| `await sb.pick("file" \| "folder", start)` | the shell's path picker; a path, or `null`. One at a time. |
| `await sb.record({most, over, held})` | the shell records the microphone for the page, in a bar of its own that says which page it is for (when pointed at), over the element `over` if given (the chat covers its composer's buttons) or low in the middle of the window, until the person presses Stop or `most` seconds pass (300 unless said, 600 at most): a `File` (webm, m4a or ogg, as the browser records), or `null` if they cancelled. The browser asks the person for the site's microphone, and only at a secure address (https, or localhost); the Microphone row on Home asks ahead, and again after a no (Safari and iOS; elsewhere it says where the site's setting is, and follows it). An iOS Home Screen app is asked again each time it is opened (WebKit bug 327237). One at a time, with the picker. `held`: the page saw a press on its button and steers the recording with `sb.recording` (below); the bar lets the pointer through to the button under it meanwhile, and a press let go over the shell, off the page, is dropped. |
| `sb.recording(state, at)` | steers a held `sb.record` as the press goes: `"at"` with `{x, y}` (where the pointer is now, in the page), `"hold"` (held long enough: the bar says "Release to send" while the pointer is on it, "Release to cancel" off it), `"tap"` (it was a click: the bar's own Stop and Cancel end it), then `"release"` (kept if let go on the bar, dropped off it) or `"cancel"`. Once up, the bar stands for the button it covers. The chat's microphone uses it: tap to speak into the message, hold to send what was said when you let go. |
| `sb.keep(key, value)` / `sb.keep(key)` | a small value kept for this page on this device (a draft, a choice), back after a reload. `sb.keep(key, undefined)` forgets it. Read it after `sb.ready()`. At most 256 K characters per page, keys and values; past that a value is not kept, and the log says so once. |

**Keys the shell keeps:** Escape (it closes a popup, unless something is drawn over it: a dialog, the picker, the command bar) and Ctrl+K (not while a dialog is open), Cmd+K on a Mac (the command bar) are passed to the shell from a page's frame, unless the page took them first (`event.preventDefault()` in a handler of its own).

**`sb.*` only grows.** Pages the agent wrote are not rewritten when the shell changes, so a change to `sb.js` adds and never breaks.

## 5. How a page is boxed

The shell trusts no page. A page may be written by the agent or come from an installed plugin.

**How a page loads.**
1. The shell asks for the page in one request (`POST /api/frames {plugin, page}`): its key, its `index.html` and title, and its own modules (the module scripts `index.html` names and what they import from the page's folder, found by a regex, 32 at most). It is refused with 409 if the plugin isn't running.
2. `prepare()` puts `<base href="/pages/<key>/<plugin>/<page>/">`, `<script src="/shell/sb.js">`, `/kit/v1/tokens.css` and `/kit/v1/base.css` at the top of the page's `<head>`, and a `<link rel="modulepreload">` for each of the page's own modules and the kit's at the very end. A frame caches nothing (its origin is opaque), and a module's imports are found only once it arrives, so without them each level of imports is another round trip; at the end, they queue behind the page's own scripts, not ahead of them.
3. It makes an iframe with `sandbox="allow-scripts allow-forms allow-downloads"` (downloads, so a page can offer a file: `<a download href=${await sb.url(...)}>`) and `src="/shell/frame.html?w=<the shell's stamp>"`, which is served with the frame CSP, and at that address as never changing, so the browser keeps it. The frame posts `sb/frame`. The shell answers once with the HTML, and `frame.html` writes it in and becomes the page. It takes no second message.
4. What was on screen (the page before, or Home) stays there, untouchable, until the new page has drawn: `sb.js` says `sb/drawn` once the page's first frame is drawn in its own fonts. The new frame is there meanwhile, unseen (opacity 0). After 1.5 s (`SWAP_WAIT`) the new page is shown as far as it got. The breadcrumbs change at once, and a pressed tile on Home stays inverted until its page is shown. A frame is never taken out of the document and put back: that reloads it, and it would never be sent its page again. So every page's frame lives in `#pages`, every popup's in the popup, and only which one is seen changes (`paint()`).

**Kept pages.** Every frame, a page's or a popup's, is a box in one pool (`pool` in `frames.js`), and stays loaded when the person leaves it: hidden (`visibility`, not only opacity: Safari on a phone gave an unseen frame the page's scrolling), taking no keys, its streams still open. Going back to one shows it as it was left, once the server has said its files are the same (one small request, often made already while the pointer was on the link; not made while offline). Kept are the person's **favorites** and the last 3 others left (`KEEP`), pages and popups together; the least recently used goes first. Home stays drawn under the pages too, so back on it is instant and scrolled where it was. A hidden page is told nothing; when it is seen again it is told `"changed"` once (`"shown"`) if something changed meanwhile. One whose files changed is made afresh as it is entered. All the hidden ones are let go when Second Brain starts again (`run` in `hello`), the favorites then loaded afresh. A page whose plugin stops is covered if it is on screen and let go if hidden.

**Favorites.** Up to 4 pages (a row of them on a computer, two rows of two on a phone), starred on Home, in their plugin's open cell (press the star beside the page; the setting `http.favorites`, their addresses, `["/chat"]` at first; the same on every device). Home shows them first, the largest cells of its map, green, and every device loads them at start, hidden, one at a time once what is on screen has drawn, and keeps them. `GET /api/pages` says each page's place (`favorite`: 1 to 4, or 0); writing the setting, here or at the terminal, sends `pages`.

**Sound.** A page may play sound, from a tap. Left alone, Safari on an iPhone plays Web Audio as background sound, which Silent Mode mutes with no error, and it ignores `navigator.audioSession` from a frame that may not use the microphone, which is every page's. So the shell says `"playback"` for them all (`recorder.js`): pages are heard in Silent Mode, and may pause another app's music. Safari refuses the microphone while that is said, so the shell takes it back (`"auto"`) for as long as it listens. This is read from WebKit's source (December 2026). 

A page is heard only while it is on screen, though it stays loaded: when the person goes to another page or closes its popup, `sb.js` pauses its `<audio>` and `<video>` (they go on when it is back; `play()` meanwhile is refused with `NotAllowedError`), ends its speech, and mutes its Web Audio. `sb.js` puts a gain node of its own before each AudioContext's destination for that. It does not suspend the context: the page's timers run on, and every note they had started against a stopped clock would sound at once on the way back. A page under an open popup is still on screen, and is heard. So is one in a browser tab that is not in front. Background music is not offered.

**Opening early.** A mouse follows a link in the shell when it is pressed, not when it is let go (`router.js`); its click is then not followed again. A finger's press only reads ahead, since it may be the start of a scroll. When the pointer rests on a link for 65 ms, the shell reads that page's key and `index.html` ahead (`readAhead` in `frames.js`) and keeps them for 10 s, or until a page or plugin changes, for the click to take once.

**What holds the line:**
- **An opaque origin.** The sandbox has no `allow-same-origin`, so the frame shares no storage, cookies or DOM with the shell, and cannot read the token.
- **No network.** The frame CSP (`FRAME_CSP` in `plugin.py`) has `connect-src 'none'`, `form-action 'none'`, no frames and no objects. Besides inline scripts and styles, a frame loads only from the server itself, which serves the page's own folder by key, `/shell/sb.js` and the kit. A frame's requests carry `Origin: null`, which is let through only for `/pages/`, `/kit/` and `/shell/sb.js` (Chrome in Incognito sends it with that plain script too); `/api` refuses it.
- **The shell names the plugin.** A page never says which plugin it calls. `frames.js` sends `b.plugin`, the plugin whose page that frame is. So `sb.call` reaches only the page's own plugin's `page` members: `_member` looks the method up in `kinds.list("page")` for that plugin and nothing else.
- **Messages are matched to their frame.** The shell answers only messages whose `event.source` is one of its frames' windows, and handles each as that box.
- **Keys are per page.** A key is good for the one plugin and page it was given for, and nothing outside that page's folder. It is made from the page's name and a secret in http's storage folder, so it needs no list and does not run out. Path segments must match `SEGMENT` (no `..`, nothing hidden). Only known file types are served, up to 2 MiB; sounds (mp3, m4a, wav, ogg) also in ranges, which Safari's player needs.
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
- **Origin.** A browser request from another origin is refused, unless the origin is this computer on a port http listens on, or is listed in `http.allowed_origins` (the public URL's origin is added). So a site you visit can't drive Second Brain, and neither can another program's page on this computer: a dev server the agent runs on `localhost:5173` is another site, and its cross-port `fetch` carries no cookie, so the agent's-browser mark below would miss it.
- **Token.** Every `/api` request through the proxy (any Host that is not this computer's) must carry `http.secret_token`, as `Authorization: Bearer <token>` or, for EventSource, `?token=`, compared in constant time. With no token set, proxied `/api` requests are refused. A local request needs it only if one is set. The shell's files, the kit and `/pages` need no token: they hold no secrets, and a home-screen app must load before it can ask for one. Page files need their key instead.
- **On a phone:** run `tailscale serve` in front, and set `http.public_url` and `http.secret_token`. Never publish the port to the open internet. Service workers and installing to the home screen need HTTPS, which `tailscale serve` gives.
- **An agent's browser is not the person.** The browser plugin puts a cookie, `second_brain_agent`, on `127.0.0.1`, `localhost` and `[::1]` when it starts (HttpOnly, so no page script reads or removes it). A POST that carries it is refused the person's controls (`_persons`): answering or closing a question, `config.write`, `approvals.set_mode`, `plugins.enable` and `disable`, `commands.run`, `app.restart` and `shutdown`, and the settings and permissions pages' `change_setting` and `take_back`. Those two also refuse any caller but http itself (a `@policy` each), so model code can't call them as http to widen http's own settings or remove a standing "always deny". Everything else works, so the agent can open its pages and click through them to check them.
- **A proxy should pass the browser's Host on.** `tailscale serve` does. A request that carries `Forwarded`, `X-Forwarded-For` or `X-Forwarded-Host` counts as proxied even when its Host says `127.0.0.1` (nginx's default `proxy_set_header Host $proxy_host`), so it needs the token. A proxy that rewrites Host and adds none of those headers still looks local: with nginx, set `proxy_set_header Host $host`.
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
| `notice` | something for the person (the `show` member). One about a plugin or a page also has `plugin` and `change` (`new`, `edited` or `removed`), and for a page `page` (its address) and `title` | yes |
| `stopping` | `restart`: Second Brain is about to stop, or to start again, whoever asked for it | live |
| `pages` | a plugin or page came, went or changed state: read `GET /api/pages` again | yes |
| `page_changed` | `plugin`, `page`: a file of that page changed (`""` is any of the plugin's) | yes |
| `used` | `plugin`: its open pages read again | yes |
| `web_changed` | `web`: the shell's own files changed (a stamp of them); the shell has its service worker fetch them, then loads itself again or offers to (§8) | yes |
| `mode` | `mode`: the approval mode changed (Home, the command bar, or the terminal's `/mode`); Home shows the new one | yes |
| `hello` | `connection`: this stream's name; `web`: the shell's files as they are now; `run`: another after each restart | live |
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

Not heard: data a plugin keeps in another plugin's store (a database), and a command that changes files its command line didn't name. Observing every call (`"*"`) would hear them, but would put http in the way of every call any plugin makes. A page that shows such data can follow it with a shared stream (§9).

**Call ids.** Every POST from the shell carries an `Idempotency-Key`. On a network failure it is sent again with the same key after 0.5, 1.5 and 4 s. The server (`_once`) does a key once per path:
- a repeat waits for the first, up to 330 s (a call may run 300), and gets its answer;
- the same key with another body is refused;
- keys are kept 10 minutes, at most 1,000;
- they live in memory, so a repeat that arrives just after the plugin reloads runs again.

**Pages in step with their plugin.**
- A page whose plugin stops is covered with a note and comes back by itself when the plugin runs again.
- A page that never starts (no `sb.ready` in 10 s) is covered with Reload.
- A page in sight that stops answering is covered with Reload, and uncovered if it answers again. The shell asks it every 3 s (`"sb/ping"`, which `sb.js` answers), and covers it after 10 s of silence: its scripts are stuck, it ran out of memory, or its frame crashed. Chrome runs the pages' frames in a process apart from the shell, so the shell still works then. It is one process for every page, though (measured 2026-12-15, Chrome on Windows): a page stuck in a loop stops the others too, and Chrome puts a reloaded page, the whole app reloaded and even a new tab back into that same stuck process. Only ending it in the browser's Task manager (Shift+Esc; the line that begins with "Subframe") brings them back, short of restarting the browser, and the cover says so. Nothing is asked while the tab is out of sight.
- The last breadcrumb, the page on screen, is a button that loads that page again, from its files. Only the page: what its plugin holds (a browser tab and what is typed into it, a conversation) is untouched.
- A page whose files change **while the person is on it** is offered a reload, in Notifications and on a card. Left, or loaded again, its notice and card go. One that is not on screen is made afresh before it is entered, and nothing is said. After a restart of Second Brain a page on screen whose files changed is loaded again at once. Changes are heard through `page_changed`; an edit made outside Second Brain (an editor) is caught by comparing the page's stamp (`GET /api/pages/<plugin>/<page>`) when the tab or frame gets focus, and when a kept page is entered.

**The shell's own files.** The service worker answers them from the device and never asks the server on the way. The server writes the stamp of its files into the shell's HTML; when a `hello` or `web_changed` says otherwise, the worker fetches them all into a new copy and tells the tabs. A tab loads itself again without a word where that changes nothing under the person: after a restart of Second Brain, in the first 10 s after it was opened, and on Home in a tab out of sight (once per stamp, so it can never go round). Otherwise "Second Brain's web app was updated" comes in Notifications and on a card, with Reload, and the next place the person goes to is opened with the new shell anyway. The notice goes once the shell loads again.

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

## 9a. Pages' sockets

A stream goes one way, over the one event connection every page shares, and keeps its items to send again after a reconnect. That is wrong for a live picture: frames must not queue behind each other or behind other pages' events, an old one is worth nothing, and the clicks on it should go back at once and in order. A socket is a WebSocket of its own for each page that opens one (`sb.socket`), passed through the shell, since a frame has no network.

**Opening.**
- `POST /api/sockets {plugin, method, args, receiver}` checks that `method` yields and `receiver` (if given) does not, both kind="page" members of the page's own plugin, and answers `{ticket}`, good for 30 s.
- The shell opens a WebSocket to `/api/sockets/<ticket>` on its own origin, with the token as `?token=`: the same Origin, Host and token checks as every `/api` request. A ticket opens one socket. At most 10 are open at once (503 `busy`).
- Once the handshake is written, the kernel says the socket is open (`{opened}`), and that starts the member, read on one of http's own threads (`_socket_pump`).

**Messages.** Each item the member yields is one message: bytes as binary, anything else as JSON text. A write waits while the device is slow to take it. Each message from the page is one call of the receiver, on the kernel's thread for that connection, so they come one at a time and in order: JSON text is parsed, binary comes as bytes. A message from the agent's browser carries its mark (`agent_browser`), as its requests do.

**The end.** When the member ends or fails, `{"sb/end": {}}` or `{"sb/end": {error, code}}` goes last, then the socket closes. When the page closes it, or the device drops, the member is closed (its `finally` runs). Nothing is sent again after a reconnect: the page opens a new socket, and the member starts afresh.

**In the shell** (`sockets.js`), a frame may have 4 sockets open. Closing or replacing the frame closes them. Binary is handed to the frame as a transferred `ArrayBuffer`, not copied.

**The browser page, as an example.** Each view of a tab (the browser page, a popup, a chat card) is one socket to `browser.watch`, and the browser films the tab for that view alone, on a DevTools session of its own, at the view's own screen pixels. The view says `hello` with its size and density, and `drawn` after each picture it draws: no more than 3 pictures are sent and not yet drawn, so a slow phone gets fewer and a fast computer all of them, and neither slows the other (measured 2026-12-15: a view with its processor slowed 30 times got 11 pictures a second while another beside it got 25). The browser plugin's `stream_quality` sets the frame rate and JPEG quality ceilings, and the resolution and bitrate limits for direct video. The default is Medium. When the controller receives direct video, the same socket carries signaling and input while pictures travel over WebRTC. Each picture comes after its head, the tab's CSS size it shows, so a click is read against the picture it was made on. A press on a picture of a size the tab no longer has is dropped, and the view says "The page changed size. Try again". The tab has one layout: the view in use (pointed at, touched) sets it (`fit`). A view whose socket drops or goes silent for 6 s, or whose pictures come and are not drawn for as long, says "Connecting", and opens a new one, waiting 1, 2, 4, 8, then 10 s. Reconnect, on the page's bar at all times (with no tab too), makes the view afresh at once: a new socket and filming, the tab laid out again (`fit` with `again`), the tabs listed again. The site is untouched. It runs in the page, so it cannot help a page whose own scripts are stuck: the shell's cover (§8), outside the page, with its Reload, is for that. Ctrl+C and Ctrl+V use the person's own clipboard: the copy gets what the tab last said is selected, and a paste is typed into the tab. A right click (a long press on a phone) goes to the site, and when the site shows no menu of its own the page shows one: Cut, Copy, Select all, and on a link Open link in new tab and Copy link address. It has no Paste, since a click brings no clipboard as Ctrl+V's key does. Only the person, on a page of http's, uses the tab (`input` and `fit`, and `new_tab` with an address, each a `@policy`): a chat card only watches.

## 10. Dialogs, notices and the bridge

**Dialogs.**
- `ask` is a member of the kernel's `dialog` kind. It puts the question on every stream and waits for `POST /api/dialogs/<id>` (`{answer}`, or `{dismiss: true}` for the X).
- The answer is checked with `sdk.dialog.check`; one that doesn't fit is a 400 shown under the field, and the dialog stays open.
- An answer closes the dialog on every device (`dialog_closed`), and so does the kernel's cancel.
- With no browser connected, `ask` raises `unavailable` and the kernel asks another front end.
- An approval has a drawing of its chain over it (`signal.js`), made from `detail.chain`, `detail.caller` and `detail.capability`. It plays once, in under a second, and the buttons work all along. A plugin between the first and the last is a bead: pointed at or touched, it shows its name. A dialog with nothing to type in takes the focus itself, not its first button, so that the Enter of somebody typing never answers it. The answer is sent at once; then the drawing shows how it ended (about 0.7 s), while the page under it is free again. One answered on another device just closes.
- The person here is asked one question at a time. One that is asked on another computer (NETWORK.md) can be open meanwhile.
- `POST /api/ask` puts a sample question, so the dialogs can be tried with no other plugin (the tests use it; the diagnostic page uses the member `try_question`, which waits for the answer).

**The bar.** The one thing the shell draws on every page: a thin row of its own at the top (2 rem, 2.25 on a touch screen, plus the notch), so nothing a page draws goes under it. Plain black on white, white on black in the dark, in JetBrains Mono.
- **At the left, the breadcrumbs:** Home > the page's title > its own (`sb.crumbs`). Only places one can go are crumbs, so a plugin is not one. On a narrow screen they scroll sideways, and each page's trail starts at "Home".
- **At the right, "Notifications"**, with the unread count (a "|" before it only while the breadcrumbs scroll), opens the list of notices under the bar (the width of the screen on a phone). A tap elsewhere or Escape closes it.
- **A toast is only for an urgent error**: what the person just did failed (the approval mode, a plugin turned on or off, a popup that would not open), or the page on screen broke (its first error, with Reload). It shows by "Notifications" for a moment, a slash between them (in its place on a screen under 40rem wide), with a flash: 8 s, or until it is answered when it offers something ("Tools: x is not defined (reload, dismiss)"). The breadcrumbs keep at least "Home >". Everything else is a notice, which never comes with a toast.
- **The connection** shows before "Notifications" only when it is not online ("offline /"), or "off /" once Second Brain said it would stop and did.
- Dialogs and popups are drawn over the bar.

**The command bar** (`commands.js`). Always on Home, under its title; on a desktop, Ctrl+K (Cmd+K on a Mac) brings it over any page, and on Home puts the cursor in it. A phone uses Home's. "Type a page or a plugin, or / for a command":
- **`/` lists the commands**, the members of the kind `command`: the ones the terminal runs, from any plugin that offers one (the console defines the kind; without it there are none). One per name, a bundled plugin's first. The rest of the best match shows as ghost text; Tab or the right arrow takes it. Once a command's name is whole, its usage (`meta.usage`) shows the same way, and isn't taken.
- **Enter runs it** through the bridge (`commands.run`), as the person's own work: what it asks comes up as a dialog, over the bar. Its answer shows under the bar, after `> /the line`; a refusal shows the kernel's words for it. A × closes the answer. As on the terminal, the `/` may be left out: a line that finds nothing else and starts with a command's name runs it.
- **Plain words find** pages (Home included, and a stopped plugin's, which opens on why it isn't running, with "Turn it on": the page comes up by itself once it runs), plugins (one goes Home and opens its cell on the map), the Light, Dark and System appearances, the approval modes, commands by name, and every plugin's settings (by plugin, name, title or description, read with `all_settings`; one opens Settings at it, `/settings?key=`). Every word typed must match; what starts with the words comes first, and a setting comes after the pages and commands.
- **`/web`**, the http plugin's own command (on the terminal too), says where the web front end is: its address on this computer, the phone's (`http.public_url`, or how to set it up), whether a token is set (never the token), and the browsers connected now, each named from its User-Agent ("Edge on Windows, on this computer, for 12 min"). The tabs of one browser share a stream, so they count once; a tab just closed still counts until the keep-alive finds it gone (about 30 s).
- The arrows go through what is listed. With nothing listed, they go through the lines run before on this device (the last 50, in `localStorage`). Escape closes the bar over a page; on Home it clears the line, then the answer.

**Notices.** The `show` member (kind `frontend`) sends a `notice` event. The shell keeps the last 50 in the Notifications list on the device, and the unread count on "Notifications" says one came; none comes with a toast. http sends one for each new page ("New page: [its title](/plugin/page)"), when its `index.html` first appears or a plugin with pages comes; and one when a plugin is added, edited or removed ("Plugin edited: notes"); a card shows most of these too (below). Edited means its files changed: a plugin reloaded along with one it needs, or restarted, is not news, and nor are the plugins there when Second Brain starts. An edit that does not load says nothing here: the kernel keeps running the last good copy and logs why. A notice's text may link with markdown, `[label](address)`: `"Setting updated: [agent.api_key](/settings?key=agent.api_key)"` shows the label, linked. Only a page here (`/plugin/page?...`, never under `/api`) or an `http(s)` site, which opens in a new tab, becomes a link; any other is left as written. `url` still links the whole text of a notice without links of its own.

**Cards.** A new plugin, a new page and a plugin deleted also show as a card over whatever is on screen, at the bottom right (on a phone, under the bar), with a small scene of the cells it happened to. So does a page on screen, or the web app itself, whose files changed, with Reload. One card at a time: what comes within 0.9 s is one card ("3 new plugins"), and a plugin that comes with a page is one card too. A card waits until the tab is in view, shows in one tab of a browser only, takes no focus, and leaves after 15 s, not counting while the pointer or the focus is in it; one with Reload stays until it is answered. A plugin that was edited has no card, since an agent at work on one edits it many times: the map and Notifications show it. Nor has one deleted while the map is in view, where it is seen to go.

**Settings opens at one setting** with `/settings?key=<plugin>.<setting>`: scrolled to, marked, its field focused where there is a mouse, and named in the bar (Home > Settings > agent.api_key).

**The bridge** (`POST /api/<capability>/<method>`, always a POST: a GET answers 405) makes one SDK call per request, for the kernel's own calls the shell needs:
- `config` read and write;
- `approvals` mode, modes and `set_mode`;
- `plugins` list, describe, enable and disable;
- `kinds` defined and list;
- `commands.run {name, args}`: a member of the kind `command`, by full name, given the text after its name (the command bar);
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

**Push.** A notice marked `"push": true` also reaches the person's devices as a system notification, with the app closed: the push plugin (`bundled/plugins/push`) is a member of the kind `frontend`, so it hears every notice, and sends on those. Today only a schedule's runs mark theirs (the subagents plugin, unless the job is silent). Any plugin may mark one (`conversations.notify`), or call `push.send(title, body, url)`. The plugin is optional; without it Home has no Notifications row.

- **Turning it on** is per device and from the device: the Notifications row on Home, then Turn on (Test and Turn off once it is on). `push.js` subscribes the browser with the plugin's key (`push.key`, through `/api/call`, as all of this does) straight from the tap (iOS asks only then), hands the subscription to `push.subscribe`, and the plugin sends a first notification. That first send asks to reach the push service (`net.http`, from the person's own tap): answer **Always**, because a schedule's run is unattended and cannot ask (only an approval mode such as auto could let it through).
- **What is sent** is Declarative Web Push's JSON, `{web_push: 8030, notification: {title, body, navigate}}`, encrypted (RFC 8291) and signed (VAPID, RFC 8292) in plain Python (`push/webpush.py`, checked against the RFCs' examples). Safari 18.4 and later can show it with no service worker; `push-sw.js` shows it the same way on every browser (a notification the worker shows replaces Safari's own), and a tap opens `navigate`, in the open window if there is one.
- **iOS rules** (iOS 26, December 2026): only the Home Screen app gets push (16.4 and later), so Safari in a tab is told how to add it; permission is asked only from a tap; every push must show a notification, or the subscription is revoked; subscriptions vanish after an update, a reinstall or long disuse, so `push.check()` subscribes again at every start when permission was given. A service that answers 404 or 410 has dropped the subscription, and the plugin forgets it.
- **The servicing points** are `push.js`, `push-sw.js`, the plugin's `message()` and its `SUBJECT` (the contact Apple checks is a `mailto:` or `https:` address). `/push` lists the devices and how the last send to each went.

## 11. Limits

| limit | value | where |
|---|---|---|
| events kept for replay | 2,000 | `RING`, plugin.py |
| keep-alive, and how soon a closed tab is noticed | 15 s | `BEAT`, plugin.py |
| a look at the shell's own files (`web/`), so an edit reaches the open tabs | every 2 s | `WEB_CHECK`, plugin.py |
| a served file | 2 MiB | `MAX_FILE`, plugin.py |
| an `sb.url` address's life since last read; addresses kept | 1 h; 256 | `URL_LIFE`, `MAX_URLS`, plugin.py |
| "used" collected for | 0.2 s | `USED_GAP`, plugin.py |
| call ids kept; for; a repeat waits | 1,000; 10 min; 330 s | `ONCE`, `ONCE_LIFE`, `ONCE_WAIT`, plugin.py |
| pages' streams open at once | 16 | `MAX_FLOWS`, plugin.py |
| pages' sockets open at once; a ticket's life | 10; 30 s | `MAX_SOCKETS`, `TICKET_LIFE`, plugin.py |
| a lost device's grace before its streams close | 30 s | `LOST_GRACE`, plugin.py |
| a stream's items kept, to send again after a connection changes | 1,000 | `FLOW_RING`, plugin.py |
| a request body | 4 MiB (413 above) | `MAX_BODY`, kernel/syscalls/listen.py |
| open requests and streams per listener | 64 (503 above) | `MAX_OPEN`, kernel/syscalls/listen.py |
| a plugin's threads | 32 | the kernel (pages' streams use 16 of http's, and sockets 10) |
| calls one frame may have waiting | 64 | `MAX_PENDING`, frames.js |
| streams one frame may read | 8 | `MAX_STREAMS`, frames.js |
| sockets one frame may have open | 4 | `MAX_SOCKETS`, frames.js |
| pages and popups kept loaded besides the favorites; favorites | 3; 4 | `KEEP`, frames.js; `FAVORITES`, plugin.py |
| "changed" told to one page | once a second | `CHANGE_GAP`, frames.js |
| time for a page to start | 10 s | `START_WAIT`, frames.js |
| a page's address (`sb.go`) | 2,000 characters | `MAX_ADDRESS`, frames.js |
| what one page keeps on the device (`sb.keep`) | 256 K characters | `MAX_KEEP`, frames.js |
| the holder's beat; quiet before a takeover | 10 s; 25 s | `BEAT`, `QUIET`, events.js |
| a stream's last events kept in a tab, for an open not yet answered | 200, for 10 s | `EARLY`, streams.js |
| retries after a network failure | 0.5, 1.5, 4 s | `RETRIES`, api.js |
| a page's errors logged | the first 5 | sb.js, and `MAX_ERRORS`, frames.js |
| notices kept | 50 | `MAX`, notices.js |
| a card on screen | 15 s, not counting while it is pointed at or out of view | `STAY`, cards.js |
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

**Sound, after an iOS update.** On an iPhone in Silent Mode, a page's Web Audio and its sound files are heard, and the chat's microphone still records, before and after a sound is played.

**Push, after an iOS or Chrome update.** On the device, open Home: its Notifications row should say "This device gets notifications"; press Test. Then open `/push`, which lists every device with the push service's answer to the last send (`BadJwtToken`: Apple refused the signed token, look at `SUBJECT` in the push plugin; 410: the service dropped the subscription, turn it on again on that device). Write what broke into `docs/KNOWN_ISSUES.md` with the iOS version.

## 13. Not done yet

The main ones:
- **The command bar** offers no conversations yet (they come with chat), and completes only a command's name, not its arguments (`/plugins enable <name>` could list the plugins).
- **The look:** choosing Second Brain's own look (the kit has two: Blocky, the default, and Round, V3's), and the larger components (`Markdown`, `Code`, a chat transcript).
- **Page calls that wait** should answer 202 at once, with the result on the stream. A call held open by an approval keeps one of the browser's six connections on `localhost`.
- **Binary data:** uploads over 4 MiB sent in pieces, and `sb.download` (`sb.url` is done: §4).
- **What a frame may use on the device:** clipboard, downloads, microphone and camera (declared permissions).
- **Which page each device is showing,** for notices and push.
- **Pairing,** and a token per device.
- **The rest of the sync work:** `sb.keep` on the server, the read cache, and queued offline writes.
- **Kept-alive page frames** (only popups are kept today), and drawers and sheets.
- **Push notifications** reach the devices for the notices marked `push` (today, a schedule's runs): §10, "Push".
- **The gaps in "used"** (§8).
