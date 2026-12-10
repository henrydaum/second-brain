description: Turn a self-contained HTML file (a tool, a game, a demo, an export) into a page of the web app: what the page box forbids, the fix for each, and a checker.

# Turn an HTML file into a page

Use this when the person has an HTML file, made elsewhere or by another AI or downloaded, and wants
it as a page in Second Brain's web app. Most HTML runs as a page unchanged: inline scripts and
styles, canvas, WebGL, SVG, audio, CSS animation. What breaks, breaks quietly, because a page is
boxed. Find those places with the checker, fix each, and keep the rest of the file as it was.

## 1. Read it, then run the checker

Read the file with read_file. Note what it does, whether it saves anything, and whether it loads
anything from the web. Then, in run_python, where `folder` is the folder use_skill named for this
skill:

    sdk.scripts.run(folder + "/check_html.py", path="<the file>")["value"]

It lists every line that will break, grouped by kind, with the fix, and what is missing (a title, a
description, files the HTML names that are not beside it).

## 2. Make the plugin and put the file in

A page belongs to a plugin, even one that calls nothing. In the workspace:

    plugins/<name>/
      plugin.py                 the class, and any methods the page calls
      pages/index/index.html    the file: "index" opens at /<name>
      pages/index/<more>        its scripts, styles and pictures, beside it

    from kernel import Plugin


    class Orbits(Plugin):
        name = "orbits"
        description = "An orbit simulator, as a page."

Give it a `<title>` (the page's name on Home) and a `<meta name="description" content="...">` (a
line in the person's words saying what it is for). Several HTML files from one source can be
several pages of one plugin: pages/<page>/ each, at /<name>/<page>.

## 3. Fix what the box forbids

| What breaks | Why | Fix |
|---|---|---|
| Scripts, styles, fonts or pictures from the web (a CDN, Google Fonts) | a page has no network | Fetch the file once in run_python (sdk.net.http, then sdk.fs.write_bytes into the page's folder) and point to the copy. A font can go: the kit's is there already. |
| fetch, XMLHttpRequest, WebSocket, EventSource | no network | A page member in plugin.py does the work with sdk.net.http, and the page calls it with sb.call. See the write-a-page skill. |
| localStorage, sessionStorage, IndexedDB, cookies | the page has no origin of its own, so these throw, often at load, and the page dies | `sb.keep(key, value)` and `sb.keep(key)` for a small value on this device (read after `await sb.ready()`). For data that must last or reach another device, a page member that writes a file or a table. |
| alert, confirm, prompt | not allowed, so they do nothing | Draw the message or the question in the page. |
| window.open, leaving by `location = ...` | the page cannot open or leave | `sb.open(url)`: an outside address asks the person, then opens in a new tab. `sb.go("?x=1")` changes this page's own address. Plain `<a href>` links already work. |
| A form with an action | it cannot post | Handle submit in a script with `event.preventDefault()`. |
| eval, new Function, setTimeout with a string | refused | Real functions. An old library that needs eval must be replaced. |
| iframe, object, embed | not allowed | Link to it with sb.open, or draw it another way. |
| Web Workers | they do not start | Do the work on the page, a slice per frame with requestAnimationFrame, so it stays responsive. |
| A file over 2 MiB, or of a type other than html, js, css, svg, png, ico, json, woff2 and txt | not served | Split big inline parts into files. Convert a jpg, gif or webp to png, or put it in as a `data:` address (pictures, sound and fonts may be data: addresses). |
| `src="/x.js"`, a `<base>` tag | the shell sets the page's base | Make paths relative (`x.js`), and remove the `<base>`. |

Change only what the checker and the table call for. The person wanted their file, not a new one:
do not restyle it with the kit or rewrite its code unless they ask. The kit's base styles are put
in every page, so if its look shifts (fonts, margins), the file's own CSS for those wins, and a
rule or two there puts it back.

## 4. Check it

1. Run the checker on the new index.html. Nothing should be left except what you decided to keep,
   and you can say why.
2. info(topic="plugins", name="<name>") must say active. A plugin that failed says why.
3. Call each page member the way the page will, and read what it returns.
4. Tell the person the address (/<name>) and ask them to open it. A page's first errors are written
   to Second Brain's log, on lines that start "the page /<name>/<page> failed:" (the log is in the
   data folder, logs/second-brain.log). Read it, fix, and ask them to reload.

When you tell them it is done, list what you changed and anything you took out: "the Google
analytics script", "the web font, now the kit's", "saving, now kept on this device only".

## Mistakes to avoid

- Leaving a CDN link "for later". The page breaks now, and nothing says why.
- Keeping data in sb.keep that the person expects on their phone too. It stays on one device.
- Rebuilding the page in the kit when they asked for their own file to work.
- Trusting the checker alone. It reads patterns. Open the page, and read the log.
