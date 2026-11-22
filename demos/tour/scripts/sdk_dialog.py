"""SDK tour, scene 10: asking the person — sdk.dialog. The approval mode is
'ask' here, and the 'frontend' plugin plays the person, giving the answers the
driver queued for it."""


def tour(sdk, rows):
    row(rows, "dialog.ask", "a question answered in words (type text)", "Henry",
        sdk.dialog.ask("What is your name?", "So the report can be signed."))
    row(rows, "dialog.ask", "one of several choices (type choice)", "txt",
        sdk.dialog.ask("Which format?", type="choice", options=["md", {"answer": "txt", "label": "Plain text"}]))
    row(rows, "dialog.ask", "yes or no (type boolean)", False, sdk.dialog.ask("Include the drafts?", type="boolean"))
    row(rows, "dialog.ask", "a number (type number)", 1.5, sdk.dialog.ask("Line spacing?", type="number", default=1.0))
    row(rows, "dialog.ask", "a whole number (type integer)", 3, sdk.dialog.ask("How many copies?", type="integer"))
    row(rows, "dialog.ask", "a choice without options", "invalid_argument",
        code_of(sdk, lambda: sdk.dialog.ask("Which format?", type="choice")))
    row(rows, "dialog.ask", "a default that is not a possible answer (a word for a whole number)", "invalid_argument",
        code_of(sdk, lambda: sdk.dialog.ask("How many copies?", type="integer", default="many")))

    row(rows, "dialog.approve", "asked for a yes or no; you allowed it", True,
        sdk.dialog.approve("Send the report to Ann?"))
    row(rows, "dialog.approve", "asked again; you said no", False, sdk.dialog.approve("Send it to everyone?"))
    row(rows, "dialog.approve", "asked with no reason given", "invalid_argument",
        code_of(sdk, lambda: sdk.dialog.approve("")))


# --- the same few lines in every tour script (a script is one file; it cannot import a neighbour) ---

def main(sdk, **given):
    rows = []
    try:
        tour(sdk, rows, **given)
    except Exception as e:       # anything unexpected becomes a failed row; the rows so far are kept
        rows.append(["(the script)", "ran to its end", "no error", f"{type(e).__name__}: {e}", False])
    return rows


def row(rows, method, did, expected, actual, ok=None):
    """Note one check. Normally it holds when actual == expected; for answers that
    can't be known beforehand (a fresh path, a process id) 'expected' says in
    words what must hold and 'ok' whether it did."""
    rows.append([method, did, expected, actual, expected == actual if ok is None else bool(ok)])


def code_of(sdk, call):
    """Make a call that should be refused or fail; return the code it raised ("" if it went through)."""
    try:
        call()
    except sdk.Failed as e:
        return e.code
    return ""
