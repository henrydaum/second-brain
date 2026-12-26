description: Make a web page in Second Brain's web app: a folder of plain files in a plugin, the members it calls, the kit, what the page box forbids, and a checker.

# Write a web page

Use this when the person wants something to look at or use in the web app (a dashboard, a list
they can tick off, a viewer for some data), rather than an answer in the chat. A page belongs to a
plugin: it shows that plugin's data and calls only that plugin's methods. Write the plugin first if
there is none (the write-a-plugin skill), as a folder: plugins/<name>/plugin.py.

## 1. The files

    plugins/<name>/
      plugin.py                 the methods the page calls, marked kind="page"
      pages/
        <page>/
          index.html            required; its <title> is the page's name on Home, and its
                                <meta name="description"> says in a line what it is for
          app.js                anything else beside it: scripts, styles, images

It opens at /<name>/<page>, and a page named "index" also opens at /<name>. Home lists it as soon as
index.html is written, and the person gets a notification linking to it. Folder and file names:
letters, digits, "-", "_" and ".", nothing hidden. A page people should not open from Home (one a
sign-in comes back to, or one only another page links to) says <meta name="robots" content="noindex">
in its index.html: Home and the command bar leave it out, no notification comes, and it still opens
at its address.

## 2. The methods the page calls

    from kernel import Plugin, capability

    class Plants(Plugin):
        name = "plants"
        description = "The person's house plants and when each was last watered."
        requires = ["db"]                         # its table, plants_list, made in on_install

        @capability("plants", kind="page")
        def plants(self, sdk) -> list:
            """Every plant, for the page."""
            return sdk.db.query("SELECT name, watered FROM plants_list ORDER BY name")

        @capability("plants", kind="page")
        def water(self, sdk, name: str) -> None:
            """Mark a plant watered now."""
            ...

- In the page, sb.call("plants") runs plants(), and sb.call("water", {name: "fern"}) runs water().
  Arguments go by name, JSON in and JSON out.
- A method that only reads must write nothing. Writing a file or a setting tells every open page of
  the plugin to read again, so a read that writes reads for ever.
- A database write is not heard, and neither is the page's own call. After a page call that changes
  something, read again yourself: `move(args).then(list.reload)`. Otherwise a control drawn from the
  old data (a menu's value) snaps back, and the change looks refused. The agent's tool calls are heard.
- A method that yields is a stream: read it with `for await (const x of sb.stream("name", args))`.
- Keep secrets out of what a page method returns: the page cannot be trusted with them.

## 3. The page

    <!DOCTYPE html>
    <html><head><title>Plants</title>
    <meta name="description" content="The plants, and when each was last watered."></head>
    <body><script type="module" src="app.js"></script></body></html>

    import { html, mount, Page, Section, List, Row, Button, useCall, useAction } from "/kit/v1/ui.js";

    function App() {
      const plants = useCall("plants");              // read, and read again whenever the plugin is used
      const [water, watering] = useAction("water");
      return html`<${Page} title="Plants">
        <${Section} title="All">
          <${List}>${(plants.data || []).map((p) => html`<${Row} key=${p.name} title=${p.name} meta=${p.watered}
            actions=${html`<${Button} size="sm" busy=${watering.busy} onClick=${() => water({ name: p.name })}>Water<//>`} />`)}<//>
        <//>
      <//>`;
    }
    mount(App);

- The kit (/kit/v1/) is the look every page shares, light and dark: ui.js has Page, Section, Card,
  List, Row, Button, Field, Select, Switch, Tabs, Menu, Pill, Callout, Empty, Spinner and Icon, and
  the hooks useCall, useAction, useKept (a value kept on the device) and useAddress. Pages with no
  kit at all still get its base styles. /kit/v1/markdown.js draws Markdown, /kit/v1/code.js code.
- Put text in as text: the kit, and h() from /kit/v1/dom.js, do. Never innerHTML for anything a
  plugin or a model wrote.
- The page has no network. Everything goes through sb.call, sb.stream and sb.url (an address for
  bytes a method returns, for an <img> or a download). Section 4 says what else the box forbids.
- A page that shows one of several things puts which in its address: sb.go("?id=5"), and reads it
  back with useAddress().
- Its own colours, fonts and rules go in its own CSS. They win over the kit's without !important.
- For a drawing (the data as a picture, a diagram, an animation), read the draw-with-cells skill. A page
  with nothing in it yet has one already: `<${Empty} drawing title="No plants yet">`. That skill also says
  how to give the page a mark of its own, beside its title.

Sound, which people mostly hear on a phone:

- Start it from a tap or a click, never on load: browsers refuse it otherwise. Make the AudioContext in that
  handler, and in every later one resume it first: `if (ctx.state !== "running") await ctx.resume()`. A phone
  suspends it whenever the person leaves the app.
- A sound file sits beside index.html: `new Audio("bell.mp3").play()`. mp3, m4a and wav play everywhere, ogg not on
  older iPhones. One over 2 MiB comes from a page member, with sb.url.
- A page is heard only while it is on screen. When the person leaves it or closes its popup, the shell pauses its
  players and mutes its Web Audio, and undoes both when they are back. Write nothing for that, and offer no
  background music: it cannot be done. play() while out of sight is refused (NotAllowedError).
- A phone's speaker plays almost nothing below about 200 Hz: give a deep sound some higher tones too.
- The shell already makes sound play in an iPhone's Silent Mode. Leave navigator.audioSession alone. A test with
  a fake AudioContext shows nothing about what is heard, so say that nobody has listened to it yet.

## 4. What the box forbids

A page runs boxed: no network, no origin of its own, no modal dialogs. Inline scripts and styles,
canvas, WebGL, SVG, audio and CSS animation all work. What breaks, breaks quietly, often only on
the person's screen, so know these before you write, and above all before you bring in code or a
library from elsewhere:

| What breaks | Why | Fix |
|---|---|---|
| Scripts, styles, fonts or pictures from the web (a CDN, Google Fonts) | a page has no network | Fetch the file once in run_python (sdk.net.http, then sdk.fs.write_bytes into the page's folder) and point to the copy. A font can go: the kit's is there already. |
| fetch, XMLHttpRequest, WebSocket, EventSource | no network | A page member in plugin.py does the work with sdk.net.http, and the page calls it with sb.call (section 2). |
| localStorage, sessionStorage, IndexedDB, cookies | the page has no origin of its own, so these throw, often at load, and the page dies | `sb.keep(key, value)` and `sb.keep(key)` for a small value on this device (read after `await sb.ready()`). For data that must last or reach another device, a page member that writes a file or a table. |
| alert, confirm, prompt | not allowed, so they do nothing | Draw the message or the question in the page. |
| window.open, leaving by `location = ...` | the page cannot open or leave | `sb.open(url)`: an outside address asks the person, then opens in a new tab. `sb.go("?x=1")` changes this page's own address. Plain `<a href>` links already work. |
| A form with an action | it cannot post | Handle submit in a script with `event.preventDefault()`. |
| eval, new Function, setTimeout with a string | refused | Real functions. An old library that needs eval must be replaced. |
| iframe, object, embed | not allowed | Link to it with sb.open, or draw it another way. |
| Web Workers | they do not start | Do the work on the page, a slice per frame with requestAnimationFrame, so it stays responsive. |
| A file over 2 MiB, or of a type other than html, js, css, svg, png, ico, json, woff2, txt, mp3, m4a, wav and ogg | not served | Split big inline parts into files. Convert a jpg, gif or webp to png, or put it in as a `data:` address (pictures, sound and fonts may be data: addresses). |
| `src="/x.js"`, a `<base>` tag | the shell sets the page's base | Make paths relative (`x.js`), and remove the `<base>`. |

check_html.py, in this skill's folder, finds all of these in a file, and in the scripts and styles
it names beside it. In run_python, where `folder` is the folder use_skill named for this skill:

    sdk.scripts.run(folder + "/check_html.py", path="plugins/<name>/pages/<page>/index.html")["value"]

## 5. Check it

1. Run the checker on index.html. Nothing should be left except what you meant to keep.
2. After writing plugin.py, check the plugin is running: info(topic="plugins", name="<name>").
   A plugin that failed says why.
3. Call each page method the way the page will, with the same arguments, and read what it returns.
4. Look at it: the check-a-page skill opens it in your browser, takes pictures of it in light and
   dark, and reports the errors its script threw. Fix what you see before you hand it over.
5. Tell the person the page's address, /<name>/<page>. An error the page's script throws later is
   written to Second Brain's log, on lines that start "the page /<name>/<page> failed:". Read it
   there and fix the page.
6. Editing a page's files offers the person a reload. It never reloads under them.

The full reference, with everything sb.js offers and how a page is boxed, is docs/HTTP.md in
Second Brain's own folder (the "Writing a page" and "sb.js" sections).
