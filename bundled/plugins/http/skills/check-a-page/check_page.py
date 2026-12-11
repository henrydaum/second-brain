"""Open a Second Brain page in the agent's own browser, as the person would see it, take a picture of it on each
screen in each scheme, and gather what can be told without looking: whether its plugin runs, the errors its script threw, and
what the web app's bar said about it.

Run it from run_python with the check-a-page skill's folder (the one use_skill names):

    sdk.scripts.run(folder + "/check_page.py", page="/plants")["value"]

page is the page's address, "/plants" or "/plants/history". screens is "desktop phone" (the default) or one of
them, and schemes "light dark" or one of them. Look at every picture it returns (read_file on its path): the page is drawn in a boxed
frame that the browser's snapshot, read and find cannot see into, so only a picture shows it. The tab, "page
check", is left open on the page, at the last screen's size, for clicking and scrolling after.
"""

timeout = 120        # the person may be asked a few things on the first run

TAB = "page check"
SETTLE = 3            # seconds for the page to draw, and for its first errors to reach the log
SCHEME = ("(s) => { localStorage.setItem('sb.scheme', s); "
          "dispatchEvent(new StorageEvent('storage', { key: 'sb.scheme' })) }")   # the shell applies it at once
WALL = "Enter the token"
SCREENS = {"desktop": (0, 0, False), "phone": (390, 844, True)}     # 0 by 0: the browser window's own, 1280 wide


def main(sdk, page, screens="desktop phone", schemes="light dark", settle=SETTLE):
    screens, schemes = str(screens or "").split(), str(schemes or "").split()
    if not screens or not schemes:
        raise sdk.Failed("name at least one screen (desktop, phone) and one scheme (light, dark)", "invalid_argument")
    for word in screens + schemes:
        if word not in SCREENS and word not in ("light", "dark"):
            raise sdk.Failed(f"a screen is desktop or phone, and a scheme light or dark: not {word!r}", "invalid_argument")
    address = "/" + str(page or "").strip().strip("/")
    found = [p for p in sdk.http.pages() if address in (p["path"], f"/{p['plugin']}/{p['page']}")]
    if not found:
        raise sdk.Failed(f"there is no page at {address}: info(topic=\"pages\") lists them", "not_found")
    p = found[0]
    lines = [f"{p['path']}, \"{p['title']}\""]
    if not p["running"]:
        return "\n".join(lines + [f"Not opened: its plugin is {p['state']}" + (f": {p['error']}" if p.get("error") else "")
                                  + ". Fix the plugin first."])
    port = sdk.config.read("http.port")
    if not port:
        raise sdk.Failed("the web app is off: the setting http.port is 0", "unavailable")
    log = sdk.paths.get("data") + "/logs/second-brain.log"
    mark = f"the page /{p['plugin']}/{p['page']} failed: "
    before = _errors(sdk, log, mark)

    tab = sdk.browse.page(TAB)
    pictures, bars = [], []
    for screen in screens:
        sdk.browse.resize(tab, *SCREENS[screen])
        sdk.browse.navigate(tab, f"http://127.0.0.1:{port}{p['path']}")      # loaded at its size, as on that screen
        if WALL in sdk.browse.read(tab):           # http.secret_token is set: the person types it, once per browser
            field = next(i["ref"] for i in sdk.browse.snapshot(tab)["items"] if i.get("name") == "Token")
            sdk.browse.enter_secret(tab, field, what="Second Brain token")
            sdk.browse.press(tab, "Enter", target=field)
            sdk.browse.wait_for(tab, gone=WALL, timeout=15)
        sdk.browse.wait_for(tab, timeout=settle)
        for scheme in schemes:
            sdk.browse.evaluate(tab, SCHEME, scheme)
            sdk.browse.wait_for(tab, timeout=0.5)
            pictures.append(f"  {screen}, {scheme}: {sdk.browse.screenshot(tab)}")
        bars.append(_bar(sdk, tab, p["title"]))

    for bar in dict.fromkeys(b for b in bars if b):
        lines.append(bar)
    after = _errors(sdk, log, mark)
    errors = after[len(before):] if after[:len(before)] == before else after       # the log may have rolled over
    if errors:
        lines.append("Its script threw (from the log):")
        lines += [f"  {e}" for e in dict.fromkeys(errors)]                       # each load throws it again
        if any(e.startswith("Script error") for e in errors):
            lines.append("  \"Script error.\" hides the message: load the script with type=\"module\" to see it.")
    else:
        lines.append("Its script threw nothing.")
    lines.append("Look at each picture with read_file:")
    lines += pictures
    lines.append(f"The tab \"{TAB}\" stays on the page, at {screens[-1]} size: "
                 f"sdk.browse.page(\"{TAB}\") to click and scroll in it, and sdk.browse.resize(tab, 390, 844, "
                 "mobile=True) for a phone, (tab, 0, 0) for the desktop.")
    return "\n".join(lines)


def _bar(sdk, tab, title):
    """What is wrong in the web app's bar around the page, or "": a page's error shows there as a notice."""
    snap = sdk.browse.snapshot(tab)
    if snap.get("title") != f"{title} - Second Brain":
        return f"The tab's title is \"{snap.get('title')}\", not the page's: it may not have opened."
    said = " ".join(str(snap.get("text") or "").split())
    said = said.removeprefix(f"Home {title}").removesuffix("Notifications").strip()
    return f"The web app's bar says: {said[:400]}" if said else ""


def _errors(sdk, log, mark):
    """The page's errors in the log, oldest first."""
    if not sdk.fs.exists(log):
        return []
    return [line.split(mark, 1)[1] for line in sdk.fs.read(log).splitlines() if mark in line]
