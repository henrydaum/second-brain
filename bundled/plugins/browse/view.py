"""The page as the agent's browser tool shows it to the model: plain text, one element a line by its ref."""

ACTIONS = ("navigate", "navigate_back", "navigate_forward", "reload", "snapshot", "click", "drag", "type", "press_key",
           "hover", "select_option", "scroll", "file_upload", "enter_secret", "wait_for", "read", "evaluate",
           "take_screenshot", "tabs", "close")
ACTING = {"click", "drag", "type", "press_key", "select_option", "file_upload", "enter_secret"}   # wait for what they lead to


def page_text(snap: dict) -> str:
    """A snapshot as text: the title and address, what happened since the last look, the elements one can
    click or type into (in view first), and the start of the page's text."""
    lines = [snap.get("title") or "(no title)", snap.get("url") or ""]
    lines += [f"Note: {note}" for note in snap.get("notes") or []]
    scroll = snap.get("scroll") or {}
    if (scroll.get("height") or 0) > (scroll.get("view") or 0):
        lines.append(f"Scrolled {scroll.get('y', 0)} of {scroll['height']} pixels.")
    lines.append("")
    lines += [_item(it) for it in snap.get("items") or []]
    if snap.get("more"):
        lines.append(f"({snap['more']} more elements are not listed. Scroll to bring them into view.)")
    if not snap.get("items"):
        lines.append("(nothing to click or type into)")
    if snap.get("text"):
        cut = (snap.get("textLength") or 0) > len(snap["text"])
        lines += ["", "Text:", snap["text"] + (" ... (read gives more)" if cut else "")]
    return "\n".join(lines)


def _item(it: dict) -> str:
    """One element: e12 button "Place order", with what is in it and where it goes."""
    line = f'{it.get("ref")} {it.get("role") or "element"} "{it.get("name") or ""}"'
    if it.get("value") not in (None, ""):
        line += f' holding "{it["value"]}"'
    if it.get("checked"):
        line += " (checked)"
    if it.get("options"):
        line += " options: " + ", ".join(str(o) for o in it["options"][:12])
    if it.get("to"):
        line += f" goes to {it['to']}"
    if it.get("sensitive"):
        line += " (a secret field: use enter_secret)"
    if it.get("disabled"):
        line += " (disabled)"
    if it.get("inView") is False:
        line += " (out of view)"
    return line
