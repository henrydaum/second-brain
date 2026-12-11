description: Turn a self-contained HTML file (a tool, a game, a demo, an export) into a page of the web app, changing only what the page box forbids.

# Turn an HTML file into a page

Use this when the person has an HTML file, made elsewhere or by another AI or downloaded, and wants
it as a page in Second Brain's web app. Most HTML runs as a page unchanged. What breaks, breaks
quietly, because a page is boxed. Read the write-a-page skill first: its section 4 lists what the
box forbids with the fix for each, and its folder holds check_html.py, which finds those places.

## 1. Read it, then run the checker

Read the file with read_file. Note what it does, whether it saves anything, and whether it loads
anything from the web. Then, in run_python, where `folder` is the folder use_skill named for
write-a-page:

    sdk.scripts.run(folder + "/check_html.py", path="<the file>")["value"]

It lists every line that will break, grouped by kind, with the fix, and what is missing (a title, a
description, files the HTML names that are not beside it).

## 2. Put it in a plugin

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

## 3. Fix only what the checker lists

Fix each place with write-a-page's table, and change nothing else. The person wanted their file,
not a new one: do not restyle it with the kit or rewrite its code unless they ask. The kit's base
styles are put in every page, so if its look shifts (fonts, margins), the file's own CSS for those
wins, and a rule or two there puts it back.

Where the file saved data, choose with the person: sb.keep keeps it on this device only, and a
page member that writes a file keeps it everywhere.

## 4. Check it

1. Run the checker on the new index.html. Nothing should be left except what you decided to keep,
   and you can say why.
2. info(topic="plugins", name="<name>") must say active. A plugin that failed says why.
3. Look at it with the check-a-page skill: pictures in light and dark, and its script's errors.
4. Tell the person the address (/<name>) and ask them to open it. A page's first errors are written
   to Second Brain's log, on lines that start "the page /<name>/<page> failed:" (the log is in the
   data folder, logs/second-brain.log). Read it, fix, and ask them to reload.

When you tell them it is done, list what you changed and anything you took out: "the Google
analytics script", "the web font, now the kit's", "saving, now kept on this device only".

## Mistakes to avoid

- Leaving a CDN link "for later". The page breaks now, and nothing says why.
- Rebuilding the page in the kit when they asked for their own file to work.
- Trusting the checker alone. It reads patterns. Open the page, and read the log.
