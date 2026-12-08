description: Make a web page in Second Brain's web app - a folder of plain files in a plugin, the members it calls, the kit to draw it with, and how to check it works.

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

It opens at /<name>/<page>; a page named "index" also opens at /<name>. Home lists it as soon as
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

- In the page, sb.call("plants") runs plants(); sb.call("water", {name: "fern"}) runs water().
  Arguments go by name, JSON in and JSON out.
- A method that only reads must write nothing. Any write tells every open page of the plugin to
  read again, so a read that writes reads for ever.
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
  bytes a method returns, for an <img> or a download).
- A page that shows one of several things puts which in its address: sb.go("?id=5"), and reads it
  back with useAddress().
- Its own colours, fonts and rules go in its own CSS; they win over the kit's without !important.

## 4. Check it

1. After writing plugin.py, check the plugin is running: info(topic="plugins", name="<name>").
   A plugin that failed says why.
2. Call each page method the way the page will, with the same arguments, and read what it returns.
3. Tell the person the page's address, /<name>/<page>. An error the page's script throws is written
   to Second Brain's log as "the page /<name>/<page> failed: ..."; read it there and fix the page.
4. Editing a page's files offers the person a reload; it never reloads under them.

The full reference, with everything sb.js offers and how a page is boxed, is docs/HTTP.md in
Second Brain's own folder (the "Writing a page" and "sb.js" sections).
