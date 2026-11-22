"""SDK tour, scene 4: commands — sdk.proc. A command is a program the floor
cannot see into, so every one needs approval; this scene runs in yolo mode,
which gives it without asking."""
import time


def tour(sdk, rows):
    # --- run: start a command and wait for it ---
    done = sdk.proc.run(["echo", "hi"])
    row(rows, "proc.run", "ran: echo hi", [0, "hi\n"], [done["code"], done["stdout"]])
    done = sdk.proc.run("echo one && echo two >&2 && exit 3", shell="default")
    row(rows, "proc.run", "a shell line that prints, complains and ends with exit code 3 (an answer, not an error)",
        [3, "one\n", "two\n"], [done["code"], done["stdout"], done["stderr"]])
    done = sdk.proc.run(["pwd"], cwd=sdk.paths.get("temp"))
    row(rows, "proc.run", "ran pwd in another folder (cwd = the temp folder)", sdk.paths.get("temp") + "\n", done["stdout"])
    row(rows, "proc.run", "sleep 5, allowed 1 second: stopped", "timeout",
        code_of(sdk, lambda: sdk.proc.run(["sleep", "5"], timeout=1)))
    row(rows, "proc.run", "a program that does not exist", "not_found",
        code_of(sdk, lambda: sdk.proc.run(["no-such-program-on-this-machine"])))
    row(rows, "proc.run", "a shell line given without saying shell=", "invalid_argument",
        code_of(sdk, lambda: sdk.proc.run("echo a | wc -c")))

    # --- start, status, stop: a command that keeps running ---
    started = sdk.proc.start("echo ready; sleep 30", shell="default", label="tour sleeper")
    row(rows, "proc.start", "started a command that keeps running in the background: echo ready; sleep 30",
        ["tour sleeper", True], [started["label"], started["running"]])
    state = sdk.proc.status(started["id"])
    for _ in range(100):                     # its first line of output takes a moment to reach its log
        if state["output"].endswith("ready\n"):
            break
        time.sleep(0.05)
        state = sdk.proc.status(started["id"])
    row(rows, "proc.status", "asked how it is doing: still running, and the last line of its output so far",
        [True, "ready"], [state["running"], state["output"].splitlines()[-1]])
    row(rows, "proc.status", "asked for the list of this script's processes", [[started["id"], True]],
        [[p["id"], p["running"]] for p in sdk.proc.status()])
    stopped = sdk.proc.stop(started["id"])
    row(rows, "proc.stop", "stopped it", True, stopped["stopped"])
    row(rows, "proc.status", "asked about it again: a stopped process is forgotten", "not_found",
        code_of(sdk, lambda: sdk.proc.status(started["id"])))
    row(rows, "proc.stop", "stopped a process that was never started", "not_found",
        code_of(sdk, lambda: sdk.proc.stop("no-such-id")))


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
