"""SDK tour, scene 8: live objects — handles and streams. These need a plugin
to hand them out; tour_objects does. Its notebooks stay inside it and callers
hold references (handles). Its 'count' gives its answers one at a time (a
stream), which the SDK fetches in batches with stream.next."""


def tour(sdk, rows):
    # --- handles ---
    book = sdk.tour_objects.open("shopping")
    row(rows, "handle", "asked tour_objects for a notebook: a reference came back, not the notebook", "Handle",
        type(book).__name__)
    sdk.tour_objects.add(book, "milk")
    sdk.tour_objects.add(book, "eggs")
    row(rows, "handle", "passed the reference back twice to add lines, then to read: the same notebook each time",
        {"title": "shopping", "lines": ["milk", "eggs"]}, sdk.tour_objects.show(book))
    other = sdk.tour_objects.open("travel")
    row(rows, "handle", "a second notebook is a different object", {"title": "travel", "lines": []},
        sdk.tour_objects.show(other))
    row(rows, "handle", "gave the reference to a different plugin, tour_vault: it too sees only a reference", "Handle",
        sdk.tour_vault.looks_at(book))

    # --- streams ---
    row(rows, "stream.next", "read a stream of 200 numbers to its end with a plain for loop (batches of 64)",
        [200, 20100], [len(list(sdk.tour_objects.count(200))), sum(sdk.tour_objects.count(200))])
    seen = []
    for n in sdk.tour_objects.count(200):
        seen.append(n)
        if n == 3:
            break
    row(rows, "stream.close", "left a loop after the third number: the SDK closed the stream", [1, 2, 3], seen)
    row(rows, "stream.close", "the plugin was told to stop; it had run ahead by one batch, to 64", [64],
        sdk.tour_objects.stopped())

    numbers = sdk.tour_objects.count(200)
    batch = sdk.stream.next(numbers.handle, max_items=5)
    row(rows, "stream.next", "called stream.next by hand for a batch of 5", {"items": [1, 2, 3, 4, 5], "done": False}, batch)
    sdk.stream.close(numbers.handle)
    row(rows, "stream.close", "called stream.close by hand: the plugin stopped at 5", [64, 5], sdk.tour_objects.stopped())
    row(rows, "stream.next", "asked the closed stream for more", "unknown_handle",
        code_of(sdk, lambda: sdk.stream.next(numbers.handle)))
    row(rows, "stream.next", "asked a notebook (not a stream) for its next batch", "invalid_argument",
        code_of(sdk, lambda: sdk.stream.next(book)))

    # --- a reference dies with the plugin that made it ---
    sdk.plugins.reload("tour_objects")
    row(rows, "handle", "restarted tour_objects: the old notebook reference no longer works", "unknown_handle",
        code_of(sdk, lambda: sdk.tour_objects.show(book)))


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
