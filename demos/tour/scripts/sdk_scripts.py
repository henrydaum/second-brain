"""SDK tour, scene 5: scripts — sdk.scripts. This scene is itself a script the
driver ran with scripts.run; here it runs another one, sdk_child.py."""


def tour(sdk, rows):
    # --- run, and wait for the answer ---
    row(rows, "scripts.run", "ran sdk_child.py with keyword arguments word=\"ho\", times=3", "ho ho ho",
        sdk.scripts.run("sdk_child.py", word="ho", times=3))
    sdk.fs.write("tour/child_note.txt", "a note left for the child")
    row(rows, "scripts.run", "ran another function of it, entry=\"who\": it works under the same approval mode "
        "and can use the SDK itself", "yolo / a note left for the child", sdk.scripts.run("sdk_child.py", entry="who"))
    row(rows, "scripts.run", "a script that is not there", "not_found", code_of(sdk, lambda: sdk.scripts.run("nothing.py")))
    row(rows, "scripts.run", "a function that is not an entry (it does not take sdk)", "unavailable",
        code_of(sdk, lambda: sdk.scripts.run("sdk_child.py", entry="private_helper")))
    row(rows, "scripts.run", "a file outside the scripts folder", "invalid_argument",
        code_of(sdk, lambda: sdk.scripts.run("/etc/passwd")))

    # --- list: what is there to run ---
    mine = [s for s in sdk.scripts.list() if s["name"] == "sdk_child.py"]
    row(rows, "scripts.list", "listed the scripts; looked up sdk_child.py",
        [["workspace", ["main", "who", "wait", "stumble"], ""]], [[s["tree"], s["functions"], s["error"]] for s in mine])

    # --- side by side: start three in the background, plus one that would take 10 seconds ---
    a = sdk.scripts.run("sdk_child.py", wait=False, word="a", times=2)
    b = sdk.scripts.run("sdk_child.py", wait=False, word="b", times=2)
    c = sdk.scripts.run("sdk_child.py", wait=False, word="c", times=2)
    slow = sdk.scripts.run("sdk_child.py", entry="wait", wait=False, seconds=10)
    row(rows, "scripts.run", "started four runs in the background with wait=False: each answers at once with its own id",
        [True, True, True, True, 4],
        [a["started"], b["started"], c["started"], slow["started"], len({a["id"], b["id"], c["id"], slow["id"]})])
    looked = sdk.scripts.collect(slow["id"], timeout=0)
    row(rows, "scripts.collect", "only looked at the 10-second one (timeout=0)", "running", looked[0]["state"])
    stopped = sdk.scripts.stop(slow["id"])
    row(rows, "scripts.stop", "stopped the 10-second one", ["cancelled", False, "cancelled"],
        [stopped["state"], stopped["ok"], stopped["error"]["code"]])
    reports = sdk.scripts.collect()
    row(rows, "scripts.collect", "waited for everything still out, and collected it: the three quick ones, in the "
        "order they were started", [["done", "a a"], ["done", "b b"], ["done", "c c"]],
        [[r["state"], r["value"]] for r in reports])
    row(rows, "scripts.collect", "collected the first again: a result is handed over once", "not_found",
        code_of(sdk, lambda: sdk.scripts.collect(a["id"])))
    bad = sdk.scripts.run("sdk_child.py", entry="stumble", wait=False)
    report = sdk.scripts.collect(bad["id"])[0]
    row(rows, "scripts.collect", "a background run that fails (it reads a missing file): its report says why",
        ["failed", False, "not_found"], [report["state"], report["ok"], report["error"]["code"]])
    row(rows, "scripts.stop", "stopped a run that does not exist", "not_found",
        code_of(sdk, lambda: sdk.scripts.stop("no-such-id")))
    row(rows, "scripts.collect", "nothing is left to collect", [], sdk.scripts.collect(timeout=0))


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
