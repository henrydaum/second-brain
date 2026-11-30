# The web front end: a spec

*Draft of 2026-11-30. Nothing is built yet. Everything here may change; once a part is built, its code and `docs/` hold the truth and this file stops being the reference.*

Second Brain gets a website: a shell that hosts pages, where each page comes from a plugin. It works on desktop and phone, in light and dark, and on several devices at once (over Tailscale). The agent can write new pages, and they appear live, like any other plugin.

In one sentence: **a page is a folder of web files a plugin hands to the shell; the shell gives it a look, a bridge, and a safe box; and the page talks only to its own plugin.**

## Principles, in priority order

1. **Easy to build and reason about.**
   - A page is plain HTML, JavaScript and CSS in the plugin's `pages/` folder, plus a few plugin methods.
   - It uses a fixed kit and a small bridge that models already know.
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
  - Approvals, questions and forms from the kernel are drawn only here, on top of every page. That includes text, choice, number, secret and form fields, and a **path picker** that browses the workspace.
  - They come from `/api/events`. Answering on one device closes the dialog on all of them (`dialog_closed`); that part works today.
- **The notifications panel and toasts,** and the connection state (online, catching up, offline).
- **The one event stream per device.** Browsers allow only about six HTTP/1.1 connections per host, so pages never open their own. The shell forwards the events each page asked for.
- **The command bar** (Ctrl-K) over pages, conversations and actions, later on.

### Pages

A page is a member of the kind `page`, which the http plugin defines. The decorator's keywords are literals the kernel reads from disk, so the shell can know a page exists even while its plugin is unloaded.

```python
@capability("vcs", kind="page", path="history", title="History", icon="clock")
def history_page(self, sdk, file: str = "index.html") -> bytes:
    """The workspace's checkpoints, one per agent turn, with restore."""
    return sdk.fs.read_bytes(f"{sdk.paths.get('self')}/pages/history/{file}")
```

- **A page is a folder.** For example `pages/history/` holding `index.html`, `app.js`, `style.css` and images, in any layout. A page small enough for one file is a folder with only `index.html`.
- **The method returns one file of the page.** The http plugin calls it with each file the page asks for.
  - The http plugin checks `file` first: a plain relative path, no `..`, no absolute paths, and a known file type.
  - Bytes cross a box's wall like any other value, so boxed plugins need nothing special.
- **Two kinds of URL.**
  - `/<plugin>/<path>` (here `/vcs/history`) is where a person navigates. Query strings pass through to the page.
  - `/pages/<key>/<plugin>/<path>/<file>` is where the frame fetches the page's files. The key is explained under "How a page is boxed".
- **Relative URLs inside the page work.** The shell gives the page a `<base href>` pointing at its folder, so `<script src="app.js">` and `<img src="icon.svg">` resolve there.
- **The page's backend is its plugin's ordinary capability methods.** There's no separate API to design.
- **Other keywords on the decorator:**
  - `icon` and `title`: shown in the index;
  - `panel=True`: marks a page that also works as a small panel;
  - `permissions`: browser permissions the page needs (see below).
- **Limits:** a page file is at most 2 MiB, which is plenty for a no-build page.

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
  - The system font stacks `--sb-font` and `--sb-font-mono`. No web fonts.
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

**MCP Apps names, as aliases.** The kit also defines the standard's variable names (`--color-background-primary` and the rest) in terms of `--sb-*`. A page written for MCP Apps looks native, but `--sb-*` remains the vocabulary.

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
- **`diagnostic/`:** a page that shows, step by step, whether scripts ran, whether a tap arrived, and whether a bridge call completed. It's for checking a deploy on the phone. The old UI's `docs/examples/html-app-diagnostic.html` is the model.

## The bridge, which speaks MCP Apps

**MCP Apps** (extension `io.modelcontextprotocol/ui`, stable since 2026-01-26) is the open standard for this situation. A server provides HTML, the host shows it in a sandboxed iframe, and the two talk JSON-RPC 2.0 over `postMessage`. Claude, ChatGPT, VS Code Copilot and others host it. Speaking it means:

- models already know the shape;
- we don't invent a protocol;
- the `mcp` plugin could one day show outside MCP servers' UIs as pages.

| Page calls                               | MCP Apps method                   | What Second Brain does                                                                                                                                       |
| ---------------------------------------- | --------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `sb.ready()`                           | `ui/initialize`                 | Answers with the host context: `theme`, `styles.variables`, `displayMode`, `platform` ("web"/"mobile"), `locale`, `timeZone`, `safeAreaInsets` |
| `sb.call(method, args)`                | `tools/call`                    | Calls `<plugin>.<method>`, **on the page's own plugin only**. Bundled pages may also call the http plugin's `/api` routes.                         |
| `sb.open(url)`                         | `ui/open-link`                  | A page path navigates in the shell. An outside URL opens a new tab after the shell confirms it.                                                              |
| `sb.panel(path)` / `sb.fullscreen()` | `ui/request-display-mode`       | `inline` = a panel, `fullscreen` = the whole view                                                                                                        |
| `sb.say(text)`                         | `ui/message`                    | Puts the text **into the chat composer** for the person to send. It is never sent on its own.                                                          |
| `sb.on(event, fn)`                     | `ui/notifications/*`            | `host-context-changed` (theme, size) is standard. `sb/event` is our extension for Second Brain events the page asked for.                                |
| `sb.keep(key, value)`                  | (ours, `sb/keep`)               | The page's saved state: drafts, scroll position, choices. MCP Apps has none yet.                                                                             |
| `sb.url(file)`                         | (ours, `sb/url`)                | A short-lived URL for one file's bytes, for `<video>`, `<audio>`, a big image or a PDF: anything that needs byte-range requests                          |
| `sb.download(blob, name)`              | (ours, `sb/download`)           | The shell saves it; a sandboxed frame can't                                                                                                                  |
| —                                       | `ui/notifications/size-changed` | Panels size themselves to their content                                                                                                                      |

How calls behave:

- **Arguments and results are JSON, plus `Blob`/`ArrayBuffer`.** `postMessage` carries binary data, so uploads and small files cross without base64. The result is the value itself, not an HTTP envelope.
- **A failed call rejects with `{message, code, status}`**, using the kernel's codes, so a page can show something understandable.
- **No time limit while a call waits for an approval.** The person may take a minute. Keep the page responsive meanwhile, and disable the button that started the call.
- **At most 64 calls pending per page,** so a runaway loop stops quickly.
- **Repeating a call is safe.** Every call carries an ID made on the device, so a retry after a lost answer never runs a method twice (see "Speed, sync and reliability").

Second Brain's own methods use the `sb/` prefix so they never collide with the standard. We write `sb.js` ourselves against the spec rather than ship the official npm SDK (`@modelcontextprotocol/ext-apps`), which pulls in more than a page needs.

## The index, links and not-found

- **Home** (`/`) is the index: every page grouped by plugin, with each plugin's state and an enable/disable toggle. The live tree graphic comes later, as a view of the same data.
- **Links** between pages are plain `<a href="/vcs/history">`. `sb.js` catches the click and asks the shell to navigate.
- **Hot reload.** The http plugin observes `"plugins"`. When a plugin loads, unloads or is edited, the shell gets an event. It refreshes the index and reloads any open frame of that plugin, keeping the page's `sb.keep` state.
- **Not found.**
  - A URL whose plugin exists but isn't running shows which plugin provides it, why it isn't running (from `sdk.plugins.list()`), and an **Enable** button. That action goes through the kernel like any other, so it may ask.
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
  - Closing the frame or reloading the shell drops its keys.
  - The kit itself is public.
- **Browser permissions are declared.**

  - A page lists what it needs on its decorator: `permissions=["microphone", "clipboard-write"]`, the MCP Apps `permissions` field.
  - The shell grants them through the iframe's `allow` attribute.
  - A bundled page gets what it declares. For any other page, the declaration is the plugin asking, so the person is asked once, and a standing answer settles it.
- **What trust changes.**

  - Bundled pages may use the http plugin's `/api` routes through the bridge, because they run as the person's front end.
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
- A web-app manifest makes the site installable on a phone's home screen.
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
     - whenever a call to the same plugin returns after a write.
   - **Writes.** Every call carries an ID made on the device. The http plugin remembers recent IDs and answers a repeat with the first answer, so a retry never runs a method twice. Writes made offline wait in a queue and show as "sending".
3. **Instant writes, for chat only.** Your message appears immediately with its ID made on the device, survives going offline, and is confirmed by the server's event.
   - The conversation store accepts the device's node ID and treats a repeat as already done.
   - Nodes are only ever added, so two devices can't conflict, and the server's order wins.

**Catching up.** Every event on the stream carries a sequence number. A device that reconnects sends the last number it saw and receives what it missed. If the gap is too old, it fetches a fresh snapshot. A turn runs on the server whether or not a tab is watching, so a reply that finished while the phone slept is simply there.

**Conflict rules** (one person, several devices):

| Data                               | Rule                                                                           |
| ---------------------------------- | ------------------------------------------------------------------------------ |
| Nodes, events                      | Only ever added; server order                                                  |
| Single values (titles, settings)   | Last write the server received wins                                            |
| Forms                              | The write says "based on version N"; a stale one gets 409 and the form reloads |
| Sets (tags, enabled plugins)       | "Add" and "remove", never "it is now"                                          |
| Text edited on two devices at once | Not supported. Drafts are per conversation, and the last write wins.           |

**Push notifications.** "The agent finished" and "approval needed" reach the phone while the app is closed. This uses web push through the service worker, which home-screen apps on iOS support. A tap opens the right page, or the dialog.

**One test of convergence.** Simulated devices make random changes with random delays, disconnects and repeated sends, and must all end in the same state. It's the one test the sync work must keep passing.

## What the agent gets

A **skill for making pages** teaches the agent to add a page:

1. Make `pages/<name>/index.html`, which loads the kit.
2. Add a `kind="page"` method that returns the page's files.
3. Expose plain methods for the page to call.

The skill includes one complete example built from kit components. It also covers what the old UI learned the hard way:

- **Text from calls goes in as text.** Render results with text nodes or kit components, never `innerHTML`.
- **Calls fail and wait.** Catch errors and show them. Expect a call to wait on an approval, and disable the button meanwhile.
- **Scrolling and touch.** Let the page scroll normally, and never put `overflow: hidden` or gesture limits on `html`, `body` or a page-sized wrapper. Scope `touch-action` to the control that needs it.
- **Use the kit.** Its tokens and elements, not new colours, radii or durations.
- **What a page can't do,** and the Python way to do it instead.

Because a page is plain files in a fixed shape, a weak model can write one. Because the box is strict, a wrong one can't do harm.

## Pages we want

- **Home/Plugins:** the index, toggles, "show in workspace", "Get more plugins".
- **Chat:** a rewrite of the old chat in Preact + HTM. It keeps:

  - the look (see "The look");
  - the reply rendering rules in the old UI's `docs/CHAT_RENDERING.md`;
  - the conversation sidebar with categories and the conversation menu;
  - streamed text with markdown and code blocks;
  - tool calls as collapsible groups;
  - compaction markers;
  - the activity line while a reply runs;
  - the copy/time/file-count footer;
  - files each reply touched, and the files drawer;
  - attachments and uploads with thumbnails, and voice notes;
  - the model picker and the approval-mode picker;
  - the slash-command panel with its forms.

  Sync is tier 3. Files open in the file viewer panel.
- **Settings:** grouped rows, with sub-pages for complex settings such as models and providers. The old settings dialog becomes a page.
- **File viewer:** any modality: text, code, markdown with preview, image, audio, video, PDF. Also works as a panel. The old `file-view.tsx` is the reference for each type.
- **Workspace:** browse the agent's workspace with an address bar, open files, and "mention in chat" (`sb.say`). Also works as a panel inside chat.
- **History** (the `vcs` plugin): checkpoints matched to agent messages, diffs over time, restore.
- **Store:** discover and install plugins.
- **Usage:** tokens in and out, cached in and out, cache %. Needs token tracking in the bundled plugins.
- **The live tree graphic on home:** a view of the index.

Bundled-plugin work these depend on: token tracking, `vcs` checkpoints linked to conversation nodes, and the conversation store as a DAG that accepts node IDs made on the device.

## Steps

Each step ends with something to try on a phone and on a desktop.

1. **The shell and kit.**
   - `theme.css` ported from the old `theme.js`, `frame.html`, the router, the home button, and the theme choice.
   - Dialogs from `/api/events`, including forms. The notifications panel.
   - Sequence numbers on events, the service worker, the manifest, and draft saving in the shell.
   - **Done when:**
     - an approval shows on phone and desktop at once, and answering on one closes it on the other;
     - a half-typed text survives iOS reloading the app;
     - the shell's chrome matches the old UI in a side-by-side screenshot.
2. **Pages and the bridge.**
   - The `page` kind, page folders, frame keys, the frame's CSP, and `sb.js` with `ready`/`call`/`open`/`keep`.
   - The diagnostic page and one trivial page from a bundled plugin.
   - **Done when:**
     - the diagnostic page passes on iOS Safari and on desktop;
     - two pages link to each other, and back/forward works;
     - a page cannot `fetch('/api/...')`.
3. **Index, hot reload, not-found.**
   - **Done when** the agent writes a new page plugin and it appears on home without a reload, and a link to a disabled plugin's page offers to enable it.
4. **Untrusted pages, reviewed.**
   - Calls limited to the page's own plugin, declared permissions, binary data and `sb.url`, the ID-based write safety, and the read cache.
   - An independent review of the whole box before anything builds on it.
5. **Core pages.**
   - `ui.js` and the vendored markdown and highlighter.
   - Home/Plugins, Chat (with tier 3, which needs device-made IDs in the conversation store), Settings, File viewer, each checked against the old UI by screenshots.
   - Then the page-making skill.
6. **The rest.**
   - Push notifications, Workspace, History, Store, Usage, panels inside chat, the command bar, the tree graphic, the convergence test across all of it.

## Questions still open

- **Can the index list pages of unloaded plugins?** `sdk.kinds.list` shows running members only. Check whether `sdk.plugins.describe` shows kind members and their keywords for a plugin that isn't running. The not-found page depends on it.
- **Who owns the chat page:** `agent`, `conversations`, or `http`?
- **Should the shell and kit live in `http`, or in their own plugin that requires it?** (The name `web` is taken by the URL-fetching plugin.)
- **Should `sb.keep` state live on the server in the database plugin, or in a small store of the http plugin's own?**
- **How closely to follow MCP Apps' draft revision.** It adds `tools/call` in both directions, file downloads and sampling, and relaxes the double-iframe rule. Adopt pieces as pages need them.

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
