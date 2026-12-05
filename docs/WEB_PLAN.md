# The web front end: a spec

*Draft of 2026-11-30. Everything here may change; once a part is built, its code and `docs/` hold the truth and this file stops being the reference. Steps 1 and 2 are largely built (2026-12-02): `docs/HTTP.md` is the map of what is.*

Second Brain gets a website: a shell that hosts pages, where each page comes from a plugin. It works on desktop and phone, in light and dark, and on several devices at once (over Tailscale). The agent can write new pages, and they appear live, like any other plugin.

The website is not built around one agent. Several agent loops can be installed side by side, each its own plugin with its own chat page: one modeled on Pi, one on DeepSeek's style, one on OpenAI's. So the `http` plugin that hosts the site depends on none of them.

In one sentence: **a page is a folder of web files a plugin hands to the shell; the shell gives it a look, a bridge, and a safe box; and the page talks only to its own plugin.**

## Principles, in priority order

1. **Easy to build and reason about.**
   - A page is plain HTML, JavaScript and CSS in the plugin's `pages/` folder, plus a few plugin methods.
   - It uses a fixed kit and a small bridge shaped like MCP Apps, which models have seen before.
   - It never needs a build step.
2. **Professional and consistent.**
   - The kit *is* the old Second Brain's design system: its tokens, base sheet and components.
   - A page that opts into nothing still looks like the app.
   - A page has to try in order to look bad.
3. **Fast and reliable.**
   - The shell loads once, and pages stay alive when you move between them.
   - Nothing you type is lost to a reload.
   - Every device ends up in the same state.
4. **Secure within the kernel's policy.**
   - A page has no more power than its plugin.
   - Only the shell draws approvals.
   - Nothing here adds a way around `docs/POLICY.md`.
5. **Simple and composable.** A few parts that fit together: kit components inside a page, pages opened full-size or as panels, links between pages.

The kernel does not change for any of this: it costs zero kernel lines. Everything lives in the `http` plugin, the kit it serves, and the plugins that offer pages.

## The http plugin: the root of the front end, depending on nothing

**It has `requires = []`.** It uses only the kernel's own calls: `net`, `fs`, `plugins`, `kinds`, `config`, `approvals`, `info`, `timers`, `threading`, `log` and `@observe`. It knows nothing about conversations, agents or any other plugin. Other plugins' pages come to it as folders, and their calls go through `kinds.call`.

**What it owns:**

- the listener and its checks: host, origin, token;
- the shell, the kit, the page index, frames and frame keys;
- the bridge: page calls, streams, `sb.keep`, `sb.url`;
- the one event stream with its sequence numbers, the dialogs (`dialog` is a kernel kind), and remembered write IDs;
- its own pages, which need only kernel calls:
  - **Home/Plugins:** the index, with enable and disable;
  - **Settings;**
  - **the diagnostic page;**
  - **Not found.**

**What it doesn't own.** Chat belongs to each agent loop: the bundled `chat` plugin ships `chat/pages/index/` (at `/chat`) for the bundled `agent`, and another loop ships its own. File viewer and Workspace belong to the `viewer` and `explorer` plugins, Backups to `backups`, and push to `push`. The http plugin's old chat routes (`/api/conversations/...`) are removed. Each chat page's backend is its own plugin's `kind="page"` methods, such as send, stop, fork and undo.

**Page plugins don't require http either.** A `pages/` folder is just files, and `kind="page"` is a label. Without the http plugin, the kernel notes "nobody defines the kind 'page'" and those methods load as ordinary methods. Nothing hard-depends on http, and http depends on nothing.

**Several agent loops at once.** Each loop is a plugin with its own chat page, listed on Home like any other page. A loop may share the bundled pieces, such as the `conversations` store, `file_tracker` and `backups`, or bring its own. Nothing in the shell assumes a single agent. It most likely wouldn't be practical to have more than one, but in theory it should be possible:

- **Mentions go to the right chat.** `sb.say` (mention a file in chat) goes to the chat page that opened the panel, or else the chat page used most recently. A page that accepts mentions says so in its `<head>`: `<meta name="sb:accepts" content="mention">`.
- **"Turn finished" notices name their source.** Each agent loop decides when a turn ended unseen: its chat page tells it which conversation is on screen. It raises the notice with its plugin and conversation, so a tap opens that loop's chat. Dialogs need no source: the kernel's dialog carries none, and the shell draws dialogs on top of every page anyway.
- **The http plugin keeps its `kind="frontend"` member** for showing notices. That kind is defined on the agent side, and only its definer calls it, so with no agent loop installed the member simply goes unused. It doesn't need a `requires`.

**Composing plugins: a frame boundary goes only where the eye already sees one.**

- **Continuous surfaces are components.** Sidebars, docked drawers, lists and toolbars are part of the page's own layout, so they are components in that page, even when they show another plugin's data.
  - A frame there would show seams: scrolling, focus, text selection, blur and shadows don't cross a frame edge.
  - So the page's own plugin fetches the data and the page draws it. For example, the chat page's files drawer is drawn by the chat page from the `chat` plugin's `page` methods, which call `file_tracker`.
  - An optional dependency is just a `try`/`except` around the call: with `file_tracker` absent, the drawer stays empty. A hard one goes in `requires`.
- **Separate surfaces may be frames.** Popups, sheets, floating viewers and full pages already look like their own place. Opening another plugin's page there (`sb.panel`) is the natural way to compose. It suits content that's heavy or quirky, which is better kept in its own box:
  - Settings as a popup;
  - the file viewer as a popup (PDF, video, large code);
  - the Workspace browser as a sheet.
- **A typical screen** is one page frame, plus now and then one popup frame from another plugin.
- Complex settings live with their owner. The http plugin's Settings page edits any setting through the kernel's calls, and links to an owner's own page for anything richer, such as the `llm` plugin's model configuration page.

**The kit stays generic.** It ships no chat components or anything else agent-shaped. Each agent loop builds its own UI; a loop that wants the bundled chat's code copies it.

**Outside programs** (a desktop client, a script) use the same routes a page does, with the token:

- `POST /api/call` for any plugin's `page` and `tool` members, by plugin and method name;
- the kernel's own calls the http plugin offers: settings, approval modes, plugins, kinds and info.

## The parts

```
 browser                                               Second Brain
+--------------------------------------------+        +-------------------------------+
| shell (one per tab, loads once)            |  HTTP  | http plugin                   |
|  - router, home button, dialogs, toasts    | <----> |  /           the shell        |
|  - the one event stream (/api/events)      |  SSE   |  /kit/...    the kit (public) |
|  - the page cache (live frames, drafts)    |        |  /pages/...  page files       |
|                                            |        |  /api/...    JSON + bridge    |
|  +-----------+  +-----------+              |        +---------------+---------------+
|  | page      |  | page      |  postMessage |                        |  SDK calls, through
|  | (frame)   |  | (panel)   | <----------> |                        |  the kernel's chain
|  +-----------+  +-----------+   JSON-RPC   |                        v
+--------------------------------------------+               the page's own plugin
```

### The shell

The http plugin serves one app at `/`. It owns everything that has to be the same on every page:

- **The router.** Maps URLs to pages, and handles back/forward and deep links.
- **The overlaid home button.** Always reachable, and a page can't cover it.
- **The theme choice:** system, light or dark. The shell decides the scheme and tells every page. A page never asks the operating system itself; otherwise one box out of many disagrees with the rest after the person picks a theme.
- **Dialogs.**
  - Approvals and questions from the kernel are drawn only here, on top of every page. A question is drawn from its schema (a small part of JSON Schema, the same as settings): text and number fields, two buttons for a boolean, a list for an `enum`/`oneOf`, a hidden field for `writeOnly`, a form for an `object`, a list of fields for an `array`, and a **path picker** for `format: "file"`/`"folder"` that browses the whole machine (with `fs.list`, which is free), starting at the default or the workspace. Before it answers, the shell asks `sdk.dialog.check` through the bridge, so a mistake is shown there. Approvals are always the plain allow/deny question. The settings page draws each plugin's settings the same way, from `plugins.describe`'s one schema.
  - They come from `/api/events`. Answering on one device closes the dialog on all of them (`dialog_closed`); that part works today.
- **The notifications panel and toasts,** and the connection state (online, catching up, offline).
- **The one event stream per device.** Browsers allow only about six HTTP/1.1 connections per host, so pages never open their own. The shell forwards the events each page asked for.
- **The command bar** (Ctrl-K) over pages, conversations and actions. Built 2026-12-02 (Henry: always on Home, since a phone has no Ctrl+K; Ctrl+K over any page on a desktop; "/" completes commands, the kind the terminal runs, with ghost text; no dialogs, which the shell already draws). Conversations come with chat. docs/HTTP.md §10.

### Pages

**A page is a folder in its plugin's `pages/` folder.** No Python is needed to serve it.

```
vcs/
  plugin.py
  pages/
    history/              ->  /vcs/history
      index.html
      app.js
      style.css
```

- **One folder, any layout.** `index.html` is the entry point, and the folder may hold any scripts, styles and images. A page small enough for one file is a folder with only `index.html`.
- **The page describes itself in its `<head>`,** the way the web already does:

  ```html
  <title>History</title>
  <meta name="sb:icon" content="clock">
  <meta name="sb:panel" content="yes">               <!-- also works as a small panel -->
  <meta name="sb:permissions" content="microphone">  <!-- browser permissions it needs -->
  ```
- **The http plugin reads page files itself.** `fs.read` is free everywhere except the kernel's own record files, so boxed and installed plugins need nothing special. It accepts only a plain relative path inside the page's folder: no `..`, no absolute paths, and a known file type.
- **Only folder plugins can have pages.** A single-file plugin that wants one becomes a folder.
- **Two URLs per page.**

  - `/<plugin>/<page>` (here `/vcs/history`) is where a person navigates. Query strings pass through to the page.
  - `/pages/<key>/<plugin>/<page>/<file>` is where the frame fetches the page's files. The key is explained under "How a page is boxed".
- **Relative URLs inside the page work.** The shell gives the page a `<base href>` pointing at its folder, so `<script src="app.js">` and `<img src="icon.svg">` resolve there.
- **Limits:** a page file is at most 2 MiB, which is plenty for a no-build page.

**What a page may call: its plugin's methods marked `kind="page"`, and its plugin's tools.**

```python
@capability("vcs", kind="page")
def restore(self, sdk, checkpoint: str) -> dict:
    """Put the workspace back as it was at a checkpoint."""
    ...
```

- **The marking is the list of what a page can reach.** Nothing else on the plugin is reachable from its pages, the same idea as MCP Apps' tools marked callable by the app.
- **A page may also call its plugin's model tools** (`kind="tool"`), so a method that's already a tool needs no wrapper. Tool calls go through the same approvals as when the model makes them.
- **Why a kind is needed.** The kernel only allows calls a plugin's code visibly names. A page's `sb.call("restore")` reaches the http plugin as a name learned at run time. The kernel's way to call a member by a computed name is `sdk.kinds.call("page", name, args)`, with the kind written literally, the same mechanism the agent loop uses for tools. So the http plugin calls `kinds.call("page", ...)` or `kinds.call("tool", ...)`, depending on the member's kind, and the kernel needs no change.

## The look

The old Second Brain web UI (`frame_ui` in the old repository) took a long time to get right, and the new one must look like it. So the kit takes its design system over **as values, not as inspiration**. The source is the old UI's `src/theme.js`, which already exists to hand that look to separately written documents.

**Tokens.** Plain CSS custom properties, prefixed `--sb-`, copied from `theme.js`:

- **Colour.**
  - Achromatic `oklch` with zero chroma: every apparent colour is a lightness.
  - Page, card and surface: `--sb-bg`, `--sb-card`, `--sb-surface`. Text: `--sb-fg`, `--sb-muted`.
  - Lines and focus: `--sb-line`, `--sb-ring`. The accent pair: `--sb-accent`, `--sb-accent-fg`.
  - Also `--sb-selection`, `--sb-tint`, `--sb-ambient` and `--sb-edge`.
  - Exactly three hues, each with a meaning: `--sb-bad`, `--sb-caution` and `--sb-notice`. A saturated colour anywhere else looks like it came from another app.
  - Mix colours in `oklch` with `color-mix`, which stays neutral where mixing hex drifts.
- **Shape, picked by what a thing is, never by eye.**
  - Radii: `--sb-radius-control`, `-row`, `-surface`, `-dialog`, `-message` and `-pill` (0.625 to 1.125 rem, and 999px).
  - Control heights: `--sb-control-sm`, `--sb-control-md`, `--sb-touch`. Spacing: `--sb-space`.
  - A 0.5px hairline divider drawn as a fraction of the text colour, so seams read the same on white and near-black.
- **Type.**
  - The system font stack `--sb-font`. `--sb-font-mono` puts JetBrains Mono first (the bar's font, kept in `kit/v1/fonts/`); no other web fonts.
  - Sizes `--sb-text` (0.875rem), `--sb-text-sm` and `--sb-text-xs`, at a line height of 1.6.
- **Motion.**
  - One easing curve, `--sb-ease`.
  - A short ladder of durations: `--sb-motion-press` (70ms), `-fast`, `-control`, `-reveal`, `-enter` and `-panel` (220ms).
  - Everything turns off under `prefers-reduced-motion`.
- **Material.**
  - `--sb-shadow`, `-subtle` and `-dialog`.
  - Glass popovers and sheets: a blur over 85–96% opacity, with opaque fallbacks. Approval surfaces stay solid.
  - Under `prefers-reduced-transparency` and `forced-colors`, blur and gradients drop away.

**The base sheet: element selectors, not classes.** The realistic failure of a quickly written page is not using the wrong class; it's using no class at all. So the kit styles the elements themselves: `body`, headings, `p`, `a`, `hr`, `button` (with `.sb-secondary` and `.sb-ghost`), the form fields, `label`, `table`, `code` and `pre`, `blockquote`, scrollbars, and one `:focus-visible` ring everywhere. On top of that come a few classes: `.sb-card`, `.sb-row`, `.sb-pill` and `.sb-muted`. None is `!important`, so a page can override any of it deliberately.

**Chrome and content get different sheets.**

- The shell gets the tokens only, because it's chrome: its panels meet with no gap, and the base sheet's padding and filled buttons would be wrong there.
- Pages get the tokens plus the base sheet, injected *before* the page's own styles, so a page overrides a token on purpose and never by accident.

**Changing the scheme never reloads a page.** The injected sheet has a fixed id (`sb-theme`). A theme change replaces that one element's text and sets `color-scheme`, so native scrollbars, `<select>` dropdowns and date pickers follow. A page that reloaded would lose what it was holding.

**MCP Apps names.** The kit's `app.js` hands a view the standard's variable names (`--color-background-primary` and the rest), worked out from `--sb-*` on the page, so a view that uses them looks native; `--sb-*` remains the vocabulary of our own pages.

**The old UI's details to carry over:**

- the session bar: blurred and overlaid, with an opaque version on the iOS home screen that respects the safe area;
- the composer, with its tinted focus halo and its drag-over state;
- the ambient gradient behind an empty conversation;
- user messages in `--sb-radius-message` bubbles;
- the pill-shaped header controls;
- the conversation sidebar with category dots and pills (`oklch` hues);
- settings groups as bordered stacks of rows;
- press-scale on icon buttons.

The source files are `src/theme.js`, `src/styles/design-system.css` and `src/index.css`.

**Fidelity is checked, not assumed.** Chat, settings and the file viewer are compared with the old UI by screenshots taken side by side: light and dark, phone and desktop. A difference is either fixed or deliberately kept.

## The kit

Served from `/kit/`, versioned, and cached forever by the browser. It's public, with no secrets, so it needs no token.

- **`theme.css`:** the tokens and the base sheet above.
- **`frame.html`:** the host document every page runs in (see "How a page is boxed").
- **`sb.js`:** the bridge (below).
- **Preact + HTM, vendored** (about 5 KB, with no build step and no CDN). The default way to build a page, not a requirement.
- **`ui.js`: components** in Preact and the tokens, matching the old UI's set:

  - page frame: `Page`, `Header`, `Section`;
  - containers: `Card`, `List`/`Row`, `Table`, `Tabs`, `Collapsible`;
  - controls: `Button` (primary, secondary, ghost, icon), `Field`, `Toggle`, `Select`, `Menu`, `Popover`, `Tooltip`;
  - feedback: `Avatar`, `Empty`, `Spinner`, `Badge`/`Pill`;
  - content: `Markdown`, `Code`, `FilePreview`, `Time`.

  Responsive by default, with 44px touch targets on phones. In-page popovers and menus are fine; dialogs that cover the app belong to the shell.
- **Markdown and code highlighting,** vendored: a small markdown renderer with GitHub-style tables and task lists, and a syntax highlighter.

  - The markdown renderer **never passes raw HTML through**. Model output is untrusted text even inside a trusted page.
- **Icons:** the Lucide set the old UI used, as an SVG subset.
- **As built, round 1 (2026-12-02):** `tokens.css` (V3's values, in cascade layers `sb.tokens`, `sb.base`, `sb.components`, so a page's own CSS always wins; plus knobs for a page's own look: `--sb-round`, `--sb-font-display`, heading weight, case and tracking), `base.css` (the elements), `preact.js` (Preact 10.29 + hooks + HTM 3.1, bundled once with esbuild, 16 KB), `ui.js` and `ui.css` (Page, Header, Section, Stack, Cluster, Card, List, Row, Button, IconButton, Field, Select, Switch, Tabs, Menu, Collapsible, Pill, Callout, Empty, Spinner, Icon; hooks useCall, useAction, useKept, useAddress, useCrumbs), `icons.js` (18 of Lucide's). The shell's own styles use the same tokens. `/http/kit` is the gallery: every part, three sample looks (baseline, terminal, loud) and tokens on sliders. Not yet: Table, Popover, Tooltip, Avatar, Markdown, Code, FilePreview, Time; a theme choice in the app. docs/HTTP.md §3, "The kit".
- **As built, round 2 (2026-12-02):** the colours are `light-dark()` pairs and the shell sets `<html data-scheme>` on every page, so the choice of System, Light or Dark on Home reaches every open page at once without a reload. Home is the control panel, drawn with the kit: every page as a tile, then the controls (appearance; the approval mode, a Select over `approvals.modes` that lists a plugin's modes too, where loosening asks the person and a no puts it back, added 2026-12-03 with the event `mode` and command-bar entries; Restart, Quit: `app.restart` and `app.shutdown`, which the kernel always asks the person about), then the plugins; the sample questions moved to the diagnostic page. The shell's own surfaces (dialogs, the path picker, a popup's frame) are drawn as the bar is: square, black on white or white on black, JetBrains Mono. Settings has an index of the plugins and a search. The kit has two looks: Round, the default (round slider thumbs, the ring spinner), and Blocky, for a page that writes `<html data-look="blocky">` (square, all mono, and the terminal's line spinner, `| / - \`, picked from fourteen candidates). Home and Settings are drawn in Blocky. A "Loud" switch (stretched letters, a per-plugin hue, a dotted grid, a halftone) was tried and taken out: a page's flair is its own, not the kit's.
- **Blocky is the default (Henry, 2026-12-02),** Round the option (`data-look="round"`). Blocky could get old on its own, so the agent's chat is to be drawn with rounded bubbles and the like, for variety.
- **Later: wide letters,** an automatic effect, maybe in the kit, maybe in a plugin of effects and algorithmic art. Done as daliwali.neocities.org does it: sparingly; only lowercase p, d, s and e (o, c and u would likely work too); never a word's first or last letter; and the letter's two ends keep their shape while its middle stretches, which `scaleX` cannot do. A way that can: a font with a wide alternate of each of those letters (made once, by moving the right half of each outline to the right, so the joins stretch and the ends do not), switched on per letter (`font-feature-settings: "ss01"`) by a small script that picks the letters.
- **The diagnostic page** (the http plugin's own, `http/pages/diagnostic/`) shows, step by step, whether scripts ran, whether a tap arrived, and whether a bridge call completed. It's for checking a deploy on the phone. The old UI's `docs/examples/html-app-diagnostic.html` is the model.

## The bridge: compatible with MCP Apps, not dependent on it

A call from a page passes through three layers. Only the middle one has anything to do with MCP Apps:

```
page                 sb.js <-> shell                       shell <-> http plugin
sb.call("restore")   JSON-RPC 2.0 over postMessage         ordinary HTTP routes
(our API)            (MCP Apps' shape)                     (ours)
```

1. **The page's API is ours:** `sb.call`, `sb.keep` and the rest. It's what page authors and the skill use, and it stays stable whatever happens to any standard.
2. **The messages between `sb.js` and the shell** are JSON-RPC 2.0 over `postMessage`. Both ends are JavaScript we write, so this is a private agreement.
3. **The http plugin's routes are ours.** They are:

   - the page files;
   - the page index;
   - **one** call route for pages, which only allows calls to the page's own plugin;
   - streams from those calls, sent down the shell's event stream;
   - saving `sb.keep` state;
   - issuing `sb.url` links.

   Bundled pages also reach the kernel's own calls on `/api` (settings, approval modes, plugins) through the shell.

**MCP Apps** (extension `io.modelcontextprotocol/ui`, stable since 2026-01-26) is the open standard for showing HTML from an MCP server in a sandboxed iframe. Claude, ChatGPT, VS Code Copilot and others host it. Layer 2 follows its shape:

- **Where a message means the same thing in both systems, it uses the MCP Apps method name.** For example `ui/initialize`, `tools/call`, `ui/open-link` and `ui/notifications/size-changed`.
- **Where it doesn't, it uses our own `sb/` name.** For example `sb/keep` and `sb/url`.
- **The kit defines the standard's theme variable names** as aliases.

That made the shell nearly an MCP Apps host already. Outside MCP servers' views are shown since 2026-12-05 (`docs/MCP_APPS_PLAN.md`): the adapter is the kit's `app.js`, in a frame inside a page's frame, with no change to the shell.

**The rule: compatible where it costs nothing, never dependent.**

- We decide what our messages mean.
- A change to the standard is adopted only when a page needs it.
- Nothing in Second Brain requires MCP to be installed.
- Running our pages in other MCP hosts is not a goal. They use `sb/` extensions those hosts don't have.

| Page calls                               | Message (MCP Apps name, or ours)  | What Second Brain does                                                                                                                                                               |
| ---------------------------------------- | --------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `sb.ready()`                           | `ui/initialize`                 | Answers with the host context: `theme`, `styles.variables`, `displayMode`, `platform` ("web"/"mobile"), `locale`, `timeZone`, `safeAreaInsets`                         |
| `sb.call(method, args)`                | `tools/call`                    | Calls a `page` or `tool` member **of the page's own plugin only**, through `sdk.kinds.call`. Bundled pages may also call the http plugin's `/api` routes.              |
| `sb.open(url)`                         | `ui/open-link`                  | A page path navigates in the shell. An outside URL opens a new tab after the shell confirms it.                                                                                      |
| `sb.panel(path)` / `sb.fullscreen()` | `ui/request-display-mode`       | `inline` = a panel, `fullscreen` = the whole view                                                                                                                                |
| `sb.stream(method, args)`              | (ours, `sb/stream`)             | The same as `sb.call`, for a method that returns a stream. The page gets an async iterator. Chat lives on this: `for await (const part of sb.stream("follow", {conversation}))`. |
| `sb.say(text)`                         | `ui/message`                    | Puts the text **into a chat composer** for the person to send: the chat page that opened the panel, or else the one used most recently. It is never sent on its own.           |
| `sb.on(event, fn)`                     | `ui/notifications/*`            | `host-context-changed` (theme, size) is standard. `sb/event` is our extension for Second Brain events the page asked for.                                                        |
| `sb.keep(key, value)`                  | (ours, `sb/keep`)               | The page's saved state: drafts, scroll position, choices. MCP Apps has none yet.                                                                                                     |
| `sb.url(file)`                         | (ours, `sb/url`)                | A short-lived URL for one file's bytes, for `<video>`, `<audio>`, a big image or a PDF: anything that needs byte-range requests                                                  |
| `sb.download(blob, name)`              | (ours, `sb/download`)           | The shell saves it; a sandboxed frame can't                                                                                                                                          |
| —                                       | `ui/notifications/size-changed` | Panels size themselves to their content                                                                                                                                              |

How calls behave:

- **Arguments and results are JSON, plus `Blob`/`ArrayBuffer`.** `postMessage` carries binary data, so uploads and small files cross without base64. The result is the value itself, not an HTTP envelope.
- **A failed call rejects with `{message, code, status}`**, using the kernel's codes, so a page can show something understandable.
- **No time limit while a call waits for an approval.** The person may take a minute. Keep the page responsive meanwhile, and disable the button that started the call.
- **At most 64 calls pending per page,** so a runaway loop stops quickly.
- **Streams.**
  - The http plugin reads a page's stream on its own thread (`sdk.threading.start`, so the chain is kept) and sends each part down the shell's one event stream, tagged for that page. The shell hands the parts to the page's iterator.
  - Closing the iterator, or the page, stops the read. A stream the provider cuts ends the iterator with an error, never quietly: a quiet end once recorded a truncated model reply as complete.
- **Repeating a call is safe.** Every call carries an ID made on the device, so a retry after a lost answer never runs a method twice (see "Speed, sync and reliability").

We write `sb.js` and the shell's side ourselves rather than ship the official npm SDK (`@modelcontextprotocol/ext-apps`). That SDK pulls in more than a page needs, and would tie us to its release schedule.

## The index, links and not-found

- **Home** (`/`) is the index: every page grouped by plugin, with each plugin's state and an enable/disable toggle. The live tree graphic comes later, as a view of the same data.
- **How the index is built.**
  - `sdk.plugins.list()` returns every plugin on disk, running or not, with its folder and its state.
  - The http plugin looks for `pages/*/index.html` in each folder and reads the `<head>` for the title, icon and permissions.
  - This works for plugins that are unloaded or that the validator refused, so the index can show their pages, marked as not running.
  - The http plugin keeps the result. It rebuilds the index when it observes `"plugins"` (a plugin was added, removed or changed state) and when it hears a page's files change (below).
- **Links** between pages are plain `<a href="/vcs/history">`. `sb.js` catches the click and asks the shell to navigate.
- **Hot reload, through observers.** The http plugin hears both kinds of change and sends the shell an event. The shell refreshes the index and reloads only the affected frames, keeping each page's `sb.keep` state.
  - **A page's files changed.** The http plugin observes the calls that change files and takes the paths each one reports. When a path falls under some plugin's `pages/<page>/`, exactly that page reloads.

    - `fs.write`, `fs.write_bytes`, `fs.delete` and `fs.move`: the path is in the call's arguments.
    - `proc.run`: the result's `changed` lists the files the command line named that it changed or deleted, so `cp`, `mv` or a `git restore` of named files is heard too.
    - **Scripts are covered already.** A script the agent runs (`scripts.run`, `run_python`) writes through its `sdk`, so its writes arrive as `fs.*` calls.

    ```python
    @observe("fs.write", "fs.write_bytes", "fs.delete", "fs.move", "proc.run")
    def files_changed(self, sdk, event):
        """Files under some plugin's pages/ changed: reload the frames showing those pages."""
    ```
  - **A plugin changed state.** The http plugin observes `"plugins"`: the frames of that plugin reload, and the index updates.
  - **What isn't heard:**

    - `proc.run`'s `changed` is a hint and never complete. It misses files the command line doesn't name (a `git checkout` of a branch, `npm install`) and lines with `>` or `$(...)`.
    - It also misses commands started with `proc.start`, and anything edited outside Second Brain, such as in an outside editor.

    For those, the shell rechecks a page's `ETag` when its frame comes back into view, and any new visit gets the fresh file. There's no timer and no polling.
  - The kernel does not reload a plugin when only its page files change, because its fingerprint covers its Python files only. So editing a page never restarts the plugin's backend.
- **Not found.**
  - A URL whose plugin exists but isn't running (disabled, waiting on a requirement, or refused by the validator) shows which plugin provides it and why it isn't running, from `sdk.plugins.list()`. If enabling would help, it offers an **Enable** button. That action goes through the kernel like any other, so it may ask.
  - A URL nobody provides shows "no page here", plus a button that asks the agent to build one.

## How a page is boxed

Every page runs in an iframe, bundled or not. Uniform boxing keeps a page's CSS and crashes away from the shell. It also makes hot reload a reload of one frame, and the shell's chrome is always on top.

- **The frame loads `/kit/frame.html`, not `srcdoc`.**

  - A `srcdoc` frame inherits the shell's content-security policy, and a `<meta>` policy inside it can only tighten that, never loosen it. So inline scripts that work in development are blocked once a strict policy is deployed. (The old UI hit exactly this, and fixed it this way.)
  - `frame.html` is a real document with **its own CSP header**. It waits for one message from the shell holding the prepared page, then writes it in with `document.write`.
  - It accepts that message once, only from its parent, and never a replacement. This is the "sandbox proxy" pattern of MCP Apps.
- **What the shell does before handing the page over:**

  - prepends the `sb-theme` sheet;
  - adds a `<base href>` at the page's folder;
  - adds the `sb.js` bridge before the author's own scripts.
- **The CSP on `frame.html`:**

  - `sandbox allow-scripts allow-forms`;
  - `script-src` and `style-src` allow inline code, `/kit/` and `/pages/`;
  - `img-src` and `media-src` allow those paths, `data:`, `blob:` and short-lived `sb.url` URLs;
  - `connect-src 'none'`, `object-src 'none'`, `base-uri` the page's own folder.

  A page can't reach the network on its own. Everything goes through the bridge, where the kernel sees it. *The exact policy is confirmed on iOS Safari in step 2.*
- **The frame has an opaque origin: `sandbox` without `allow-same-origin`.** Its origin is shared with nothing:

  - it can't read the shell's storage or cookies;
  - every request it makes carries `Origin: null`, which the http plugin already refuses on `/api`.
- **Frame keys instead of the token.**

  - Through the Tailscale proxy, every request needs the token, which a frame must never hold. The shell mints a **key** for each open frame: random, short-lived, and good only for reading that one page's files (`/pages/<key>/...`) and the files `sb.url` named.
  - *As built:* a key is not dropped when its frame closes. Each page has one key, shared by every frame of it, and it lasts an hour after its last use (`docs/HTTP.md`, §5).
  - The kit itself is public.
- **Browser permissions are declared.**

  - A page lists what it needs in its `<head>`: `<meta name="sb:permissions" content="microphone clipboard-write">`, the MCP Apps `permissions` field.
  - The shell grants them through the iframe's `allow` attribute.
  - A bundled page gets what it declares. For any other page, the declaration is the plugin asking, so the person is asked once, and a standing answer settles it.
- **What trust changes.**

  - Bundled pages may also use the kernel's own calls the http plugin offers on `/api` (settings, approval modes, plugins), because they run as the person's front end.
  - Every other page may call only its own plugin's methods. Those calls form the chain *person → http → plugin*, so anything the plugin then does is judged as that plugin, lockdown included.
- **What no page can do:**

  - draw an approval;
  - answer a dialog;
  - send a message as the person;
  - change settings;
  - call another plugin's methods;
  - open its own event stream;
  - reach the network.

  A plugin that needs any of these does it in Python, where the kernel's policy applies.

*How this differs from MCP Apps:* the standard asks for `allow-same-origin` on a separate origin, such as a second port. That would give pages their own storage, but means a second port and a second `tailscale serve` mapping. An opaque origin is stricter and needs one port. `sb.keep` covers the storage a page needs. Switch to a second origin only if a real page needs something an opaque origin can't do.

## Speed, sync and reliability

**Loading.**

- The shell and kit are cached by a service worker, so a cold start on the phone draws instantly from the device.
- Page files are fetched with an `ETag`.
- The shell **keeps the last few pages' frames alive**, hidden, so going back to a page is instant and keeps its state.
- **Panels follow the same rules, because creating a frame costs something and showing one costs almost nothing:**
  - **Create once.** A panel's frame is made the first time it opens, or ahead of time while idle, and then kept.
    - A frame made ahead of time must be made **on screen**, for example underneath the page or transparent. Chromium-based browsers throttle a cross-origin frame that is off screen, so a frame created off screen doesn't finish drawing until it's first shown. That showed in the panel test on 2026-11-30.
    - Not yet checked on iOS Safari.
  - **Show and hide by moving, not removing.** The shell slides or fades the container with a CSS transform or opacity, which the browser's compositor handles without laying out the frame's contents again. Not `display: none`, which forces layout on every show. A closed popup is also `visibility: hidden` (2026-12-04): with only opacity and `pointer-events: none`, Safari on a phone still gave the unseen frame every swipe, so no page would scroll until a reload.
  - **Size from the shell.** A drawer has a fixed width set by the shell and the page fills it. Only small inline embeds size themselves (`size-changed`), since that costs a message round-trip and can flicker for a frame.
  - **Known limits:** dragging something from one frame into another goes through the shell and is clumsier than inside one page; `sb.js` forwards app shortcuts such as Ctrl-K to the shell; a theme change updates each live frame's stylesheet.
- **Long streams share their reader.** A plugin may run at most 32 threads at once, and each stream is read on one. So the http plugin reads each stream once and fans it out: two devices following the same conversation share one thread.
- A web-app manifest makes the site installable on a phone's home screen.
- **The phone needs HTTPS.** Service workers, installing to the home screen and push all require a secure connection. `localhost` on the desktop counts as secure; a phone must come through `tailscale serve` (HTTPS), never a plain `http://` address.
- Big views load lazily: the file viewer's heavy parts, such as the PDF and code renderers, load the first time they're needed.

**One source of truth.** The server owns all state. Devices never treat their own copy as the truth. Keeping devices in step takes three tiers, and plugin authors write code only for the third:

1. **Saved state, free for every page.**
   - `sb.keep` saves drafts, scroll position and choices, and puts them back on load. The shell keeps them per page and per conversation, so iOS reloading the app is invisible.
   - Saves are collapsed to at most one write per 500 ms, not one per keystroke, and flushed before a reload or a page switch.
   - They also go to the server, so a draft follows you to another device. The last state the server received wins.
2. **Cached reads and safe writes, free for every page.**
   - **Reads.** Every `sb.call` read is cached by its arguments. The cached answer shows at once and refreshes in the background. The cache refreshes:
     - when the page comes back into view;
     - when an event the page subscribes to arrives;
     - whenever a call to the same plugin returns after a write;
     - **whenever anyone else uses the page's plugin.** The http plugin observes calls (`@observe("*")`), and when one reaches a plugin that has an open page, it tells that page to refetch. So a History page refreshes when the agent restores a checkpoint.
       - The filter must be cheap: calls to plugins with no open page are dropped at once.
       - An observer can't tell a read from a write, so a page may refetch a little more often than needed, which is harmless.
       - Calls that came from the page itself are skipped, since the page already knows.
   - **Writes.** Every call carries an ID made on the device. The http plugin remembers recent IDs and answers a repeat with the first answer, so a retry never runs a method twice. Writes made offline wait in a queue and show as "sending".
   - The remembered IDs live in the http plugin's memory and are lost when it reloads, so a retry that arrives just after a reload could run twice. That's rare and accepted for now. It goes in `docs/KNOWN_ISSUES.md` when this is built.
3. **Instant writes, for chat pages only.** Your message appears immediately with its ID made on the device, survives going offline, and is confirmed by the server's event. This lives in the shared `conversations` store, so every agent loop that uses it gets it.
   - The conversation store accepts a node ID made on the device, a UUID.
   - A repeat with the same content answers "already have it".
   - A repeat with different content is refused.
   - Nodes are only ever added, so two devices can't conflict, and the server's order wins.

**Catching up.** Every event on the stream carries a sequence number. A device that reconnects sends the last number it saw and receives what it missed. If the gap is too old, it fetches a fresh snapshot. The log is the last few thousand events, kept in the http plugin's memory. When the plugin reloads, the numbering starts a new series and every device takes a snapshot. Persisting the log would buy little. A turn runs on the server whether or not a tab is watching, so a reply that finished while the phone slept is simply there.

**Conflict rules** (one person, several devices):

| Data                               | Rule                                                                           |
| ---------------------------------- | ------------------------------------------------------------------------------ |
| Nodes, events                      | Only ever added; server order                                                  |
| Single values (titles, settings)   | Last write the server received wins                                            |
| Forms                              | The write says "based on version N"; a stale one gets 409 and the form reloads |
| Sets (tags, enabled plugins)       | "Add" and "remove", never "it is now"                                          |
| Text edited on two devices at once | Not supported. Drafts are per conversation, and the last write wins.           |

**Push notifications** are their own subsystem; see the next section.

**One test of convergence.** Simulated devices make random changes with random delays, disconnects and repeated sends, and must all end in the same state. It's the one test the sync work must keep passing.

## Push notifications

"Approval needed" and "the agent finished" reach the phone while the app is closed. Web push on iOS works only for home-screen apps and is fussy: it has broken in subtle ways between iOS releases and will need attention after updates. So it is **a separate, optional subsystem behind a small fixed contract**. The rest of the site never depends on it: in-app toasts and the notifications panel keep working without it.

**Two halves, one contract.**

- **The browser half** lives in two kit files, and only these touch the browser's Push and Notification APIs:

  - `/kit/push.js` asks for permission and subscribes;
  - `/kit/push-sw.js` is the service worker's push and notification-click handler.
- **The server half** is a bundled plugin, `push`. It's optional, and the only part of the web work with a pip dependency. Web push needs elliptic-curve signing and AES-GCM encryption, which Python's standard library doesn't have, so it declares `pip = ["pywebpush"]`. It holds:

  - the signing keys (VAPID), in the data folder;
  - the devices' subscriptions;
  - the sending.
- **The contract between the halves**, versioned:

  - the browser's standard `PushSubscription` JSON, going up;
  - `{v, title, body, url, tag}`, coming down.

  Neither half knows anything else about the other.

**What sends a notification.**

- The push plugin observes what's already there:

  - a dialog waiting for the person;
  - a turn ending in a conversation no device is showing (the existing `notice`).

  *To check before building:* which calls these are, and whether an observer hears them. A dialog is raised by the kernel, and it isn't yet confirmed that an observer hears it. If not, the http plugin, which already receives every dialog, tells the push plugin.
- Other plugins may call `push.send(title, body, url)`.
- Nothing is sent while a device has the app open and visible.
- `tag` collapses repeats.
- A tap opens `url` in the app, or focuses it if it's already open.

**iOS rules, as known today.** Re-check these after every iOS release:

- Only apps added to the home screen get push (iOS 16.4 and later), never a Safari tab.
- The site needs HTTPS and a manifest with `display: standalone`.
- Permission can only be asked for from a tap.
- Every push must show a visible notification. Silent pushes get the subscription revoked, so a push can't be used to quietly close another one.
- Subscriptions can vanish without notice: after a reinstall, an iOS update, or long disuse. The app checks its subscription every time it opens and subscribes again if needed. The server drops any subscription Apple answers with 404 or 410.
- The VAPID "subject" must be a valid `mailto:` or `https:` URL; Apple checks it. Use a generic address, never the person's own.

**A push page for checking and repairs** (`/push`) shows:

- the permission state;
- whether this device is subscribed, and to which push service;
- the service worker's version;
- the last send's result, with its HTTP status;
- a **Send test** button;
- a **Resubscribe** button.

After each iOS update, open it on the phone and send a test. Breakages go in `docs/KNOWN_ISSUES.md`, with the iOS version.

**Privacy.** Payloads are encrypted end to end, but Apple's or Google's push service sees when notifications happen, and Second Brain needs outbound internet to send them. This is the one part of the website that involves an outside service, which is one more reason it's optional and separate.

## What the agent gets

A **skill for making pages** teaches the agent to add a page:

1. Make `pages/<name>/index.html`, which loads the kit.
2. Give it a `<title>`, and an `sb:icon` if wanted.
3. Mark the methods the page may call with `kind="page"`. Its plugin's tools are callable already.

The skill includes one complete example built from kit components. It also covers what the old UI learned the hard way:

- **Text from calls goes in as text.** Render results with text nodes or kit components, never `innerHTML`.
- **Calls fail and wait.** Catch errors and show them. Expect a call to wait on an approval, and disable the button meanwhile.
- **Scrolling and touch.** Let the page scroll normally, and never put `overflow: hidden` or gesture limits on `html`, `body` or a page-sized wrapper. Scope `touch-action` to the control that needs it.
- **Use the kit.** Its tokens and elements, not new colours, radii or durations.
- **What a page can't do,** and the Python way to do it instead.

Because a page is plain files in a fixed shape, a weak model can write one. Because the box is strict, a wrong one can't do harm.

## Pages we want

- **Home/Plugins** (the http plugin's): the index, toggles, "show in workspace", "Get more plugins". Every agent loop's chat page shows up here like any other page.
- **Chat** (the `chat` plugin's, `chat/pages/index/`, at `/chat`; Henry's design of 2026-12-03, Muse/Duet style, redrawn to his walkthrough the same day): the model for other agent loops' chat pages.

  - **One main chat, for good** (compaction keeps it small), at `/chat`; side chats beside it at `/chat?c=<id>`, never needed; `&t=<id>` opens a task in the right panel. Each tab follows its own conversation, so several are open at once.
  - **The look:** a little lo-fi. Henry's rule of thumb (2026-12-03): what looks like it took more than Python to make is Rounded, the rest Blocky. So the chat columns are Rounded and modern: the person's bubbles, the composer (the kit's Round look on the centre), smooth scrolling. Everything else is Blocky, with text and ASCII marks rather than icons (`[ make side chat ]`, `->`, `~~~`), and moves at once: the side panels appear and go with no sliding. The composer's icons (+, voice, the mode's shield) are the exception, after V3's, and so is a task's done key, a box with a tick drawn in pixels.
  - **The left panel** (header "Chats", "+ new"): the main chat on top, then the side chats, newest first; a side chat can be renamed or deleted (with its tasks; asked in the row), the main chat neither. The open chat is highlighted. Settings and the explorer are not here: the shell's bar has navigation, and files open from where they are named.
  - **The centre has no header.** Each side panel is shown and hidden by one button at the window's outer corner on its side, where the panel opens, so it is in the same place whether the panel is open or not: a second click undoes the first without the pointer moving (Henry, 2026-12-03: these are clicked very often). Both carry the same icon, a window with that side's strip drawn in pixels and filled while the panel is open, the one exception to text over icons on this page because there is no room for words. While a panel is open its button is a square cell at the outer end of the panel's header, cut off by a line, apart from the panel's own controls at the other end (`+ new`; the tabs); hidden, the right one shows how many tasks are working. An empty chat shows the logotype with the composer under it, in the middle. The agent's words have no bubble; under each answer its time and, when the turn changed files, "[file] 2 files", shown on hover (always on the last answer). Clicking that lists the files the turn changed, deleted or read under the answer, each with its mark (E, D or V), as a task's transcript does. Tool calls are not logged. While a turn runs, one line at the foot of its answer, with the Blocky spinner, says what the agent is doing until the turn is over: *thinking*, *writing* (words are coming), *working · read a file* (the tools running now, each named for a moment at least, so a quick one is seen), or, once the turn is over and tasks it started are still at work, *waiting on 2 tasks* (their reports wake it; a task the person is talking with in its own view isn't counted, as its answers stay there). After 3 seconds it says how long ("12s", "1m 3s"), as V3's did, except while writing. The transcript gives a running turn's open tool calls, so a page opened mid-turn shows them too. A file the agent shows, `![what it is](path)` on a line of its own (the system prompt asks for the one that matters most), is drawn there: the answer's first as a preview in a square frame with its name and `[ open ]` (the start of a text or code, Markdown drawn and clipped, a picture or player kept small, one line for anything else), any more as one line each, so an answer never fills with files; the rest are under "N files". Previews are the kit's `file.js`, the file viewer's drawing half, reading through the viewer plugin (the chat plugin passes `describe`, `text`, `file` and `chunk` on), so a file is read and drawn in one place for both. A plain mention stays a link to the viewer. The view of an MCP tool call (an MCP App, 2026-12-05) shows under the answer whose turn made the call, without the agent asking for it: the chat's newest runs, in the same square frame with its name and `[ open ]`; each older one is one line that opens it as a popup (`/mcp/app?view=`), so a long chat never has a dozen views running at once. Words a view asks to say go into the composer, never sent by themselves. The person's pictures show small in their message. In the composer (the main chat's and a task's alike), each file attached is a chip with two keys: its name opens it in the viewer (the whole name on hover) and `x` takes it off the message. When the person sends something, their message is taken up near the top of the column, and the column keeps still while the answer is written under it, so they read it from its start without fighting the scroll (as V3's `turnAnchor="top"` did; room is made under the message so it can sit there). Scrolled to the end by hand, the column follows the answer again. The setting `chat.after_sending` = "follow" keeps the column at its end instead; `chat.enter_sends` off makes Ctrl+Enter send. (The chat plugin's settings hold small matters of taste like these.) A column keeps to its end while the person is there; scrolled up, it stays put, and a round button with a down arrow above the composer brings them back (a dot on it once something new arrived). A task the agent starts, a report back, a task it stops and a summary for the model are each one mono line; a line opens its task in the right panel. A scheduled run's result is a small Blocky card with its report, in the main chat only.
  - **The composer** (as Henry drew it): the text above; below it +, voice (a placeholder), the approval mode, then the model on the right and Send, a circle in the corner as far from both edges. With no model it is "Add a model", which opens the Models page; else a menu: how full the chat is for that model on top ("This chat 42K of 128K", from the chat's latest model call, which counts what the model read after its latest compaction) with "compact" (agent.compact), then the profiles, then "Manage models..." and "Token usage...", each a popup. Send becomes Stop while a turn runs and the box is empty; words sent meanwhile join that turn. Files come by +, a drop or a paste, uploaded in 2 MiB parts into `uploads/`.
  - **The right panel** has three tabs: Tasks (this chat's: those not done on top, newest first, working or waiting on someone; the done ones folded under `+ DONE (12)`, shut at first so the chat's own work comes back into view once a task is over, newest first, 20 at a time with `[ 20 more ]`; one opens in the panel: its number and name in the panel's head, which goes back to the list; one bar with the one thing the person decides about a task, `[x] DONE` or not (a key that stays down; whether it is working shows in its transcript, and the composer's Stop stops its turn, sending nothing back), a word when something went wrong (stopped, out of steps, failed), and `[ make side chat ]`; its plan folded to one line, `plan 2/5 > the step now`; then its transcript, with its brief folded to one line, `+ CONTEXT ...`, and a composer to message it; a turn's "2 files" there lists them under it), Scheduled (the jobs, laid out as the tasks are: `#2 title` and where it stands, those still to run on top, newest first, and the done ones, a one-time job that has run, folded under their own `+ DONE (N)`, newest first; opened, a job offers pause or resume, run now, delete, and lists its runs, which open as tasks do; making and changing jobs is the agent's, asked in the person's own words, so the page has no form for "every weekday at 9") and Files (the chat's files, edited, deleted, opened or named, newest first: the 25 touched last, the rest folded under `+ EARLIER FILES (N)` and read when it opens; a name opens the viewer, a folder the explorer). The transcript carries only the files of the turns it holds (what each answer changed, and the names its words link), read from the file record by turn; the tab reads its own list, the whole chat's, only while it is shown. Each side column is made wider or narrower by dragging its inner edge (within limits, leaving the centre room; double-click it for the usual width), kept with `sb.keep`.

  Its backend is the `chat` plugin's `kind="page"` methods, and its live replies come through `sb.stream`: `follow` for the open chat (and for an open task), `watch` for every other change (the plugin hears `conversations.*` and `timekeeper.*` calls with `@observe`), so lists stay current without polling. **Built (2026-12-03).** Not yet: voice notes, editing a sent message, "Waiting for your answer" (the page doesn't know a dialog is open), the plan of the main chat.
- **Models** (the `llm` plugin's, `/llm/models`): profiles (backend, model, parameters, the default starred), adding one as a short flow (provider, key if missing, model, name), and keys per provider, set or replaced, never shown. Not built.
- **Settings** (the http plugin's): grouped rows, with sub-pages for complex settings such as models and providers. The old settings dialog becomes a page.
- **File viewer** (its own plugin, `viewer`): any modality: text, code, markdown with preview, image, audio, video, PDF. Also works as a panel. The old `file-view.tsx` is the reference for each type.
  - **Built (2026-12-03)**, as the bundled `viewer` plugin at `/viewer/view?path=...`: text and code (coloured, numbered, wrap on a switch; the first 2 MiB of a longer file, said so), Markdown (drawn or as source; links to other files open in the viewer, pictures beside it load through `sb.url`), images (fitted or at their own size), audio and video (seeking through `sb.url`'s ranges), and a download for the rest. Text is UTF-8, UTF-16 with a mark, or cp1252. Code and Markdown went into the kit (`code.js`, `markdown.js`) for the chat to share; the frame sandbox gained `allow-downloads`. **Watching the agent work** is built too: the viewer observes `fs.*` and `proc.run` itself and a page follows its file through a shared stream (`follow`), and an edit made outside Second Brain shows when the tab comes back into view.
  - **PDFs and tables (2026-12-05).** A PDF's pages are drawn by pdf.js 6.5 (Apache-2.0), in the kit at `/kit/v1/pdf/`, loaded the first time a PDF is shown. A frame has no network, no `<object>` and no worker, so the page reads the file through the viewer's `chunk` member (4 MiB of base64 at a time; over 64 MB it offers a download), and pdf.js runs its worker's code on the page's own thread. Pages are drawn as they scroll into view, at the screen's sharpness; a preview draws the first. CSV and TSV are a table (View) or their text (Source): the header row stays at the top, columns of numbers are aligned right, and the first 1,000 rows are shown, said so.
  - **Not yet:** JSON as a tree, spreadsheets (`.xlsx`), and HTML shown drawn (it shows as code).
- **Workspace** (now the `explorer` plugin's): browse the agent's workspace with an address bar, open files, and "mention in chat" (`sb.say`, which goes to the right chat page). Also works as a panel inside any chat page.
  - **Built (2026-12-03)**, as the bundled `explorer` plugin at `/explorer/browse?path=...` (the workspace with none): folders first, sorted by name, newest or largest, a filter (Enter opens the one match, or looks in every folder below by name), hidden files on a switch, the bar's crumbs as the address bar (each level a link up), and a file opens in the viewer over the list, or as a page. It follows the folder as the viewer follows a file. The viewer's folder line links to it. **File operations (2026-12-03):** a new folder, rename (in place; the name chosen without its extension), move and copy (to a folder from `sb.pick`), delete (asked once, in the page, for one or many), and upload (the button, or files dropped on the page; 2 MiB parts into a temporary file, then one `fs.move`, so it asks at most once and nothing half-written shows). Several files are chosen with checkboxes and acted on from a bar below. Calls are the person's: free in the workspace, asked about elsewhere; a batch stops at the first "no" and says what wasn't tried; a name that is taken is never replaced unless the person says Replace. A quiet Drives menu: the workspace, Second Brain's own code (Kernel), then each drive. The viewer, as a popup, offers "Show in viewer" in place of its own file picker. **Not yet:** "mention in chat", and choosing files for another page.
- **History** (the `vcs` plugin): checkpoints matched to agent messages, diffs over time, restore. *Built 2026-12-05 as Backups (the `backups` plugin, `/backups`): one timeline of the workspace's files, labelled with the chat whose turn changed them, never tied to a conversation's nodes; restore one file or all.*
- **Store:** discover and install plugins.
- **Usage:** tokens in and out, cached in and out, cache %. Needs token tracking in the bundled plugins.
- **The live tree graphic on home:** a view of the index.

Bundled-plugin work these depend on:

- **Token tracking, in the model backends.** An observer can't do this: a model reply comes back as a stream, and an observer sees a stream only when it opens, not what's in it.
- **`vcs` checkpoints linked to conversation nodes.** The `vcs` plugin observes file-changing calls (`fs.*`, `proc.run`). Each carries the call's `conversation` and `turn` tags, so every checkpoint can record the turn that caused it. That's the same pattern the `file_tracker` plugin uses.
- **The conversation store as a DAG** that accepts node IDs made on the device.

## Steps

Each step ends with something to try on a phone and on a desktop.

1. **The shell and kit, in an independent http plugin.**
   - `requires = []`. The chat routes and every call to `conversations.*`, `agent.*` and `files.*` are removed; `/api` keeps only the kernel's own calls.
   - `theme.css` ported from the old `theme.js`, `frame.html`, the router, the home button, and the theme choice.
   - Dialogs from `/api/events`, including forms. The notifications panel.
   - Sequence numbers on events, the service worker, the manifest, and draft saving in the shell.
   - For this step, pretend that no plugins other than HTTP exist. It must be self-contained.
   - *Built 2026-12-02 as a minimal shell: plain ES modules (no Preact yet), one shared `http.secret_token`, drafts kept on the device only.*
     - Moved to step 2: `frame.html` and the frame's CSP, sending drafts to the server with `sb.keep`, and page calls that answer 202 with the result on the stream.
     - Moved to step 3, with the look: `theme.css` and the theme choice. Nothing is in `/kit/v1/` yet.
     - Moved to later: pairing, and a token for each device.
     - `POST /api/ask` puts a question to the person, so the dialogs can be tried with no other plugin.
   - **Done when:**
     - the http plugin loads with no agent or conversations plugin installed;
     - an approval shows on phone and desktop at once, and answering on one closes it on the other;
     - a half-typed text survives iOS reloading the app;
     - the shell's chrome matches the old UI in a side-by-side screenshot.
2. **Pages and the bridge.**
   - Page folders, the `page` kind for calls, frame keys, the frame's CSP, and `sb.js` with `ready`/`call`/`open`/`keep`.
   - The diagnostic page (the http plugin's own) and one trivial page from another bundled plugin.
   - *Started 2026-12-02.* The bundled `example` plugin (two pages) showed the parts work; it was removed once the http plugin's own Settings page took its place.
     - **Built:**
       - `pages/<page>/` folders, listed on Home under their plugin (`GET /api/pages`), with an enable/disable button on each plugin;
       - Home updating as plugins and pages come and go (event `pages`). A page on screen whose files change offers "This page was updated" with Reload, as a toast that stays until answered, rather than reloading under the person.
         - Changes made through Second Brain are heard by observing `fs.*` and `proc.run` (`page_changed`).
         - An edit from outside, such as VS Code, is caught when the tab gets focus or comes back into view: the shell compares the page's stamp (`GET /api/pages/<plugin>/<page>`, from its files' sizes and times). Focus that lands inside the page's frame is passed on by `sb.js` (`sb/focus`).
       - The shell's own files: the service worker serves the device's copy and fetches the server's behind it. When the two differ, it tells the tab, which offers "Second Brain's web app was updated" with Reload; otherwise an edit would show only at the second load.
       - the `page` kind, defined by http, and `POST /api/call`, which answers when the call ends, even after a question;
       - frame keys (`POST /api/frames`; a key lasts an hour after it was last used);
       - `/shell/frame.html` with its CSP, and a `sandbox` attribute on the iframe;
       - `sb.js` with `ready`, `call`, `stream`, `on`, `go`, `open`, `panel`, `close`, `pick` (the shell's path picker) and `keep`. `keep` is kept on the device only.
         - **A page's own address** (`sb.go("?c=5")`, 2026-12-02): the query string after its path, pushed onto the history (or `{replace: true}`) without reloading the page, so a reload, back and forward and a copied link come back to what it shows. A page that listens (`sb.on("address")`) is told when back, forward or a link changes it and keeps running; one that doesn't is loaded again at the new address. In a popup it is only remembered. Checked in headless Edge.
         - **Reviewed cold (2026-12-02)**, by two independent reviewers: the box's security, and sync and streams. The fixes:
           - **Security:** the bridge acts only on POST, and `/api` refuses a request an image, script or frame made (`Sec-Fetch-Dest`). An `<img src="/api/app/restart">` in any page or website had raised the restart approval. Nobody else may frame the shell. WebRTC is taken out of pages. A page cannot put a token or an `/api` address in the shell's address. Page errors are capped and kept to one line each in the log. `sb.keep` is capped. Only one picker or "open this link?" at a time. A page's text no longer reaches the toasts. One frame key per page. The token check is constant-time and needs `Bearer `.
           - **Sync:**
             - a stream keeps its last 1,000 items, and a claim on a new connection is sent what it missed, so switching tabs no longer interrupts (and cancels) a busy stream;
             - an open in flight across a connection change is claimed;
             - a closing tab leaves its streams;
             - events are queued per connection and sent outside the lock, so one sleeping phone no longer freezes every device for 30 s;
             - a closing or starting shared stream is not joined;
             - a stream that ended while its reader was away is still delivered, end included;
             - a member joins a connection under the same lock that drops it;
             - a repeated call waits as long as a call may run, and the same key with another body is refused;
             - in `sb.go`, a page that stops listening is reloaded again, and a `#`-only change draws nothing.
           - Each fix was checked against the reviewer's own reproduction, in headless Edge or by script. What was left is in `docs/KNOWN_ISSUES.md` (KI-105).
         - **`sb.*` only grows.** Once pages the agent wrote exist, a change to `sb.js` adds and never breaks: they are not rewritten when it changes.
       - **Popups** (`sb.panel("/plugin/page")`), the popup kind only (no drawers or sheets yet):
         - The shell draws another page, any plugin's, over the page that asked. It is a frame beside the page's, never inside it, and its calls go to its own plugin.
         - It closes with its X, Escape (forwarded by `sb.js`), a click outside, or `sb.close()`.
         - The last 3 popups' frames are kept, hidden but on screen, so reopening one is instant and finds it as it was left.
         - `sb.panel` resolves when the popup closes, with `{ready}`, the ms until its page was ready (`null` when it was kept).
       - **The diagnostic page** (`/http/diagnostic`) checks each link in turn: the script runs, `sb.ready`, a call to Python and back, a stream, a tap, a kept value across a reload, a popup, and that the page can't reach the network. It also shows the device: https, installed, service worker, event stream.
       - the kit's first files: `/kit/v1/dom.js` (`h`), `/kit/v1/form.js` (fields from a schema: the shell's dialogs and pages draw with the same code), `form.css` and `base.css`, which every page is given. Dialogs stay the shell's alone.
       - **Settings** (`/settings`, the http plugin's page `http/pages/settings/`): every plugin's settings drawn with the kit's fields, through the http plugin's `page` methods `all_settings` and `change_setting`. A secret's value never reaches the page. An unsaved edit survives a reload.
       - **Keeping devices and tabs in step** (2026-12-02), before the kit grows:
         - **"Used" tells pages to read again.** When a plugin with pages is used, every device gets `used {plugin}`, and the shell tells that plugin's open pages: `sb.on("changed", fn)`, at most once a second per page. That covers another tab or device, the agent and a reload. On a snapshot (the stream lost touch) every page is told, with the reason `"resync"`. Settings redraws what changed elsewhere and keeps an unsaved edit.
           - "Used" means: the plugin wrote a file or a setting, a command it ran changed files, another plugin wrote one of its settings, or one of its kind members was called (other than `page`). A page's own calls are not a use, or its reads would echo back for ever; what they write is heard as the write.
           - Uses are collected for 0.2 s, so a burst of writes is one event.
           - **Not `@observe("*")`, as planned above.** An observer of every call made each plugin call about 4 times slower (28 to 121 µs, measured 2026-12-02). Nearly all of that is the kernel reading settings.json again on every observed call to know which secrets to hide (KI-103). Until that is cached, http observes the named writes and `kinds.call` only, so a plugin's own data store (a database) is not heard (KI-104).
         - **Call ids.** Every POST from the shell carries an `Idempotency-Key`. It is tried again with the same key, up to 3 times in about 6 s, when Second Brain could not be reached. The server does a repeated key once and answers it with the first answer; keys are kept 10 minutes in memory (KI-104).
         - **One event stream per browser.** One tab holds it (a Web Lock) and passes events to the others (a BroadcastChannel). The tab on screen takes it over; a new tab starts from `GET /api/snapshot`; events are deduplicated by id. Measured in headless Edge on localhost: with a stream per tab, the 6th of 8 tabs never loaded and the 7th and 8th never connected (the browser's limit of 6 connections per host). With one stream, all 8 run, and a change in one tab reaches the others within a second. Where there are no Web Locks (a plain http address that is not localhost), every tab keeps its own stream.
         - **A page that is broken says so.** A page whose plugin stops is covered with a note, and comes back by itself when the plugin runs again. A page that never starts (no word from its `sb.js` in 10 s) is covered with Reload. An error its script throws is shown once as a toast and written to the log (`POST /api/pages/<plugin>/<page>/error`), where the agent that wrote the page can read it.
         - **`sb.stream(name, args)`** (2026-12-02): a page member that yields, read with `for await`. Leaving the loop early stops it, and the generator's `finally` runs.
           - **No connection of its own.** The http plugin reads each stream on one of its threads (at most 16 streams at once). It sends the items on the browser's one event connection as live events: no id, not kept, never replayed. Only the connections reading that stream get them, so a long reply can't push dialogs out of the replay log.
           - **Shared streams.** A member marked `shared=True` (a "follow": news from now on, the same for every reader; the page kind's one meta keyword) is read once. A second page that opens it with the same arguments joins from that point. It is closed when its last reader leaves.
           - **Reconnects.** Each connection begins with a live `hello`. After a reconnect, or a tab takeover, the shell claims its streams on the new connection. If items were sent while it was away, or the stream is gone, the page's stream ends with code `"interrupted"`, and the page opens it again.
           - **A device that goes for good.** If no device claims the stream within 30 s, it is closed.
           - Checked in headless Edge:
             - two tabs followed one shared stream, and the second took the connection over;
             - the first kept every item through the takeover, with nothing lost and no interruption;
             - the stream closed when the second tab left, and 32 s after both tabs were closed without leaving;
             - the diagnostic page's new row received 5 pieces 300 ms apart.
         - **The convergence test** (tests/plugins/test_http_plugin.py): three devices drop off and reconnect at random while questions are asked and answered, some answers sent twice, and all end with the server's open questions. It fails if a replay loses one event.
     - **Placed differently:**
       - `frame.html` and `sb.js` are served from `/shell/`, not the kit.
       - The kit is checked with an ETag, and the service worker refreshes it (`KIT_SETTLED = false`), rather than both caching it forever. Both change once v1 is settled.
     - **Not yet:**
       - kept-alive page frames (only popups are kept);
       - drawers and sheets;
       - page calls to the plugin's `tool` members;
       - `sb.keep` on the server; the read cache, and writes queued while offline (tier 2's rest);
       - the iOS checks.
   - **Done when:**
     - the diagnostic page passes on iOS Safari and on desktop;
     - on the iPhone, a kept-alive panel frame opens and closes with no visible delay, and a panel's first open takes under about 150 ms (measure both; a scratch test page can settle this before step 1);
     - two pages link to each other, and back/forward works;
     - a page cannot `fetch('/api/...')`.
3. **Index, hot reload, not-found, and the http plugin's own pages.**
   - `ui.js`, then Home/Plugins and Settings, checked against the old UI by screenshots.
   - **Done when** the agent writes a new page plugin and it appears on home without a reload, and a link to a disabled plugin's page offers to enable it.
4. **Untrusted pages and streams, reviewed.**
   - Calls limited to the page's own plugin, declared permissions, binary data and `sb.url`, `sb.stream`, the ID-based write safety, and the read cache.
   - An independent review of the whole box before anything builds on it.
5. **Chat, the first big page from another plugin.**
   - The vendored markdown and highlighter.
   - `agent/pages/chat/` with its `kind="page"` methods and `sb.stream`, plus tier 3, which needs device-made IDs in the conversation store.
   - The File viewer in `files`.
   - Each is checked against the old UI by screenshots.
   - Then the page-making skill.
   - **Done when** a second, minimal agent loop plugin with its own chat page runs beside the first, and mentions and notices reach the right one.
6. **The rest.**
   - Workspace, History, Store, Usage, panels inside chat, conversations in the command bar, the tree graphic, the convergence test across all of it.
7. **Push notifications**, last and on their own.
   - First, settle which observed calls mean "a dialog is waiting" and "a turn ended unseen" (see "Push notifications").
   - The `push` plugin, `push.js` and `push-sw.js`, and the push page.
     - **Built 2026-12-05, for a schedule's runs** (docs/HTTP.md §10, "Push"). Different from the plan above: no pip dependency (the cryptography is plain Python, `push/webpush.py`, checked against RFC 8291 and RFC 6979's examples; pywebpush would also have sent past the kernel's `net.http`); the contract going down is Declarative Web Push's JSON (`{web_push: 8030, notification: {title, body, navigate}}`), a standard Safari 18.4 shows by itself, not one of our own; a device is turned on from Home's Notifications row (shell code: a page's frame cannot subscribe); what is sent is any notice marked `"push": true` (the plugin is a front end), and only a schedule's runs mark theirs so far. Not yet: the "nothing while a device shows the app" rule. **Questions (2026-12-05):** an approval left unanswered was pushed after a few minutes; built and taken out the same day (Henry: never wanted for work he is at). Runs on a real iPhone.
   - **Done when:**
     - an approval asked while the phone is locked arrives as a notification, and tapping it opens the dialog;
     - **Send test** works after the app is removed from the home screen and added again.

## Decisions taken

These are settled for now. Revisit any of them if building shows otherwise.

- **The http plugin depends on nothing** (`requires = []`). It's the root of the front end, and knows no agent, conversation or other plugin by name.
- **One main chat, background tasks, a model per chat** (Henry, 2026-12-03). The main chat lives for good; side chats are possible, never needed. Tasks run in the background and report back by waking the chat that started them; the person can open a task and message it. A conversation's model is its own (meta `profile`), set from the chat; the Models page sets the default.
- **Each agent loop owns its chat page.** The bundled one is `chat/pages/index/`, at `/chat`. Several loops can run side by side, each with its own page and largely its own architecture. Running several is a design requirement, not a plan.
- **No chat components in the kit.** The kit and the http plugin stay free of anything agent-shaped.
- **Frames only where the eye already sees a boundary.** Continuous surfaces such as sidebars and docked drawers are components, with data fetched through the page's own plugin. Popups, sheets and floating viewers may be another plugin's page in a frame. Frames are created once, kept alive, and shown by moving them, not rebuilding them.
- **The shell and kit live in `http`.** A separate plugin would buy nothing yet, and is easy to split out later. (The name `web` is taken by the URL-fetching plugin.)
- **`sb.keep` state lives in the http plugin's own file in the data folder.** Not in the database plugin, so the website doesn't stop working when the database is off.
- **The event log is in memory.** Reloading the http plugin starts a new series, and devices take a snapshot.
- **Message IDs made on the device are UUIDs.** A same-content repeat is accepted as already done; a different-content repeat is refused.
- **Page permissions are asked through the http plugin.** It's trusted, so it asks the person with `sdk.dialog` the first time a non-bundled page declares a permission, and keeps the standing answer in its own settings.
- **Remembered write IDs are in memory.** The rare double run after a reload is accepted and recorded as a known issue.
- **Push is a separate, optional plugin** with a fixed contract (see "Push notifications").
- **Pages open another plugin's page by its address** (Henry, 2026-12-02): a file is opened with `sb.panel("/<viewer>/view?path=...")`, the address the viewer plugin documents. The http plugin keeps no registry of openers (`sb.openFile` was proposed and dropped): a page may depend on the viewer; the shell names no plugin. The file viewer and the file explorer are two plugins, linking each other the same way. Files the agent changed are shown by the file tracker; in chat, only an explicit `@path` is a link.
- **The shell's chrome is one thin bar** (Henry, 2026-12-02), not a floating home button: a floating control fits no page's design, and a row of its own overlaps nothing. Breadcrumbs at the left (Home > page > the page's own, `sb.crumbs`; a plugin is not a crumb), "Notifications" at the right (a "|" before it only while the breadcrumbs scroll), and toasts in its place for a moment. The breadcrumbs stand in for a page index. Black on white, JetBrains Mono. The logo (`icon.ico`) is the favicon and the home-screen icon. Everything else (a header, a settings button, a status line) is the kit's, for pages to use as they like. docs/HTTP.md §10.

Nothing is open beyond the checks in the steps: the frame's CSP on iOS Safari (step 2), the look (steps 1 and 5), and push on a real iPhone (step 7).

## References in the old repository (`frame_ui/`)

| What                                                  | Where                                                                                                    |
| ----------------------------------------------------- | -------------------------------------------------------------------------------------------------------- |
| The tokens and base sheet, ready to port              | `src/theme.js`                                                                                         |
| Material, motion, glass                               | `src/styles/design-system.css`                                                                         |
| Chat layout: session bar, composer, sidebar, messages | `src/index.css`                                                                                        |
| Reply rendering rules                                 | `docs/CHAT_RENDERING.md`                                                                               |
| The page bridge it had, its limits and author rules   | `src/lib/html-app.ts`, `docs/HTML_APPS.md`                                                           |
| Why not `srcdoc`, and the host document             | `docs/HTML_APP_TROUBLESHOOTING.md`, `public/html-app-host.html`, `src/components/widget-frame.tsx` |
| The diagnostic page                                   | `docs/examples/html-app-diagnostic.html`                                                               |
| Each file type's viewer                               | `src/components/file-view.tsx`                                                                         |

## Plugin gaps found in review (2026-11-30)

None of these needs the kernel. Each is a decision the http plugin, or a plugin that offers pages, has to make before the step named.

- **Connections and threads, one budget (step 1).**
  - On `localhost` the browser speaks HTTP/1.1 and allows about six connections per host, and the kernel's listener closes every connection after one request.
  - A call held open while it waits for an approval keeps one of those six. A few of them, plus the event stream, and the whole site stalls, kit files included.
  - So a page call answers at once with `202` and its call ID, and the result comes down the event stream.
  - That moves the waiting onto the http plugin's own threads, and a plugin may run 32 at once. So one budget covers every device: pending calls plus open stream reads stay under about 24, and the rest wait in a queue in the shell.
  - The listener also holds at most 64 open requests in all (`MAX_OPEN`), so "at most 64 calls pending per page" can't stand. Make it a small number per page inside that budget.
  - Through `tailscale serve` the browser side is HTTP/2, so the phone is less affected. The desktop on `localhost` is where this shows first.
- **Uploads over 4 MiB (step 4).** The listener refuses a body over 4 MiB, and one sent without a `Content-Length`. `sb.call` with a big `Blob`, and voice notes, send in pieces of under 4 MiB, joined by the page's plugin.
- **What counts as "showing" (step 5, and push in step 7).**
  - Today `conversations` treats a follow from a `frontend` member as "this conversation is on screen", and any other follow as a reader.
  - With pages, both answers come out wrong:
    - a hidden frame kept alive holds its follow open, so a turn that ends while the phone is locked raises no notice and no push;
    - a chat page follows through its own plugin (`agent`), which isn't a front end, so notices fire while the person is watching. (Closed 2026-12-03: `agent` has a `frontend` member, so its follows count as showing. The hidden frame is KI-123.)
  - The shell tells the http plugin which page is visible on each device (Page Visibility API), and the agent loop asks that, not who follows.
  - The same report answers "nothing is sent while a device has the app open and visible."
- **Events from a plugin to its own pages (step 4).**
  - `sb.on("sb/event")` has nothing that produces it yet.
  - Observers don't hear what a plugin changes on its own timer or thread, such as a timekeeper job running. They also drop events once 1,000 are queued.
  - So the http plugin offers a call such as `http.emit(plugin, topic, data)`. A page plugin calls it inside `try`/`except`, so it still doesn't require http.
  - An observed event with `missed > 0` means "refetch every open page."
  - A page's own calls are tagged with `sdk.scope({"page": ...})`, so the observer can skip them by their `context`.
- **Tools without the `agent` plugin.** `tool` is a kind the `agent` plugin defines. With `agent` disabled, `kinds.call("tool", ...)` fails, so pages reach only their `page` members. A page whose buttons call tools says so on not-found.
- **The frame's CSP (step 2).**
  - Start from `default-src 'none'` and add the allowed sources back.
  - Add `form-action 'none'` and `frame-src 'none'`: `allow-forms` alone lets a page post its data to any site, and a nested frame can carry data in its URL.
  - Accepted, and to be written into `docs/KNOWN_ISSUES.md`: a sandboxed frame can still navigate itself to an outside address with data in the URL, and no CSP directive stops that. So an untrusted page can leak what its own plugin gave it, without the approval a `net` call would need. Keep secrets out of page data.
  - A page can also draw something that looks like an approval. Secrets are typed only into the shell's own dialogs, and the kit has no secret field for pages.
- **Devices and the token (step 1).**
  - The plan says the listener checks a token, but not how a device gets one. Pairing could show a QR code or a one-time code in the terminal or on an already-paired device.
  - Each device gets its own token, so one lost phone can be revoked from Settings without signing out the others.
  - The token lives only in the shell's origin, never in a frame.
- **Sending push (step 7).**
  - The "to check" is settled: a member of the kernel's `dialog` kind hears every dialog, so `push` can be one that sends the notification and then raises, leaving the answer to others. (Returning `None` would mean the person closed it, and would end the question everywhere.)
  - But a dialog member answers on the kernel's own chain, and anything it does that needs approval is refused. Nobody is there to ask while the phone is locked, either.
  - So the push services' hosts (`web.push.apple.com`, `fcm.googleapis.com` and the like) need an "Always allow". The person gives it once, by pressing **Send test** on the push page.
- **Feedback for pages the agent writes (step 5, with the page skill).**
  - `sb.js` forwards `window.onerror` and unhandled rejections to the page's plugin log, so the agent can see that its page broke and fix it. That's the write, check, fix loop of `docs/AGENT_GUIDE.md`.
  - The skill tells it to open the diagnostic page, and to read the log after a change.
- **Versioned kit URLs (step 1).**
  - "Cached forever" means a page asks for `/kit/v1/ui.js`, not `/kit/ui.js`.
  - A breaking change to the kit becomes `v2`, and `v1` stays served, so pages the agent wrote months ago keep working.
- **Offline writes replayed late (step 5).**
  - A write queued offline can run hours later. Each one carries the time it was made, and one older than a few minutes asks again before it runs.
  - That matters most for anything that sends, deletes or spends.
