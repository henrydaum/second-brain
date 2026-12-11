description: Check a web page in Second Brain's web app with your own browser: pictures on a desktop and a phone in light and dark, its script's errors, clicking in it.

# Check a page in the browser

Use this after you write or change a page (the write-a-page and turn-html-into-a-page skills),
before you tell the person it is done, and when they say a page looks wrong. The checker and a call
to the page's methods show the code is sound. Only a picture shows what the person will see: text
that vanishes in dark, a list that never fills, a layout that spills off the side.

## 1. Run the check

In run_python, where `folder` is the folder use_skill named for this skill:

    print(sdk.scripts.run(folder + "/check_page.py", page="/plants")["value"])

It opens the page in your browser's tab "page check", as the person's browser would, on a desktop
screen and on a phone's (390 by 844, with touch), and takes a picture of each in light and in dark.
It reports the errors its script threw (from the log) and any
notice the web app showed about it. A page whose plugin is not running is not opened: the
report says why, so fix the plugin first. To picture fewer, name them:
`screens="phone"`, `schemes="dark"`.

The first run asks the person a few things: to start the browser, to let it go to this computer's
address, and to switch the scheme. "Always" settles each. If the web app has a token, they are
asked to type it, once.

## 2. Look at the pictures

Open each picture the report lists with read_file. It is shown to you, if the model takes pictures.
If it does not, you have only the report's errors: say so to the person. In all four, check that:

- the page drew at all. A blank or half-drawn page means its script failed, or a method it calls did.
- all text can be read against what is behind it. A colour set for one scheme only is the usual
  fault: use the kit's colours, or light-dark() in the page's CSS.
- the data is there and right. Compare it with what the page's method returns.
- nothing is cut off, overlaps, or runs off the side. On the phone, that rows and buttons wrap
  or shrink rather than push the page wider than the screen, and buttons are big enough for a finger.

A picture holds only what is in view: about 1250 by 800 pixels on the desktop, 390 by 844 on the phone.

## 3. Click and scroll in it

The page runs in a boxed frame that snapshot, read, find and evaluate cannot see into: they show
only the web app's bar around it. So act on the page by position, with points read off the
picture (one pixel of the picture is one unit of click_at):

    tab = sdk.browse.page("page check")      # left at the last screen's size: the phone
    sdk.browse.resize(tab, 0, 0)             # back to the desktop (390, 844, mobile=True: the phone)
    sdk.browse.reload(tab)                   # a page lays itself out as it loads
    sdk.browse.click_at(tab, 913, 202)      # the Pick button, where the desktop picture shows it
    sdk.browse.scroll(tab, down=700)         # most of a screen further down
    print(sdk.browse.screenshot(tab))        # a new picture: read_file it

Then look again: did the click do what it should? Read points off a picture of the same screen. You cannot type into the page's fields this
way, so check a form by calling the method it sends to.

## 4. Fix, check again, report

Fix what you saw and run the check again until the pictures are right. Then tell the person what
you checked and what you could not: "Looked at it on a desktop and a phone, in light and dark,
and clicked Water on the first plant. Not checked: typing in the form."

## Mistakes to avoid

- Judging the page from snapshot or read. They see the web app's bar, not the page, so a broken
  page looks fine to them.
- Looking in one scheme, or on one screen, only. Most colour faults show in one scheme, and most
  layout faults on the phone.
- Taking "Script error." as the message. A plain script's errors are hidden: load it with
  type="module" and run the check again to see the real one.
- Clicking what changes the person's data to test it. The page calls the plugin's real methods,
  so Delete really deletes. Click what is safe, or what you made for the test.
- Saying it works because the check ran. Say what the pictures showed.
