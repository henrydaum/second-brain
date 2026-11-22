"""SDK tour, scene 1: finding your way around — the list of methods, where
things are on disk, the log, and what a wrong call looks like."""


def tour(sdk, rows):
    # --- info: what can be called, and how ---
    listed = [m["name"] for m in sdk.info.list()]
    row(rows, "info.list", "asked for every method that can be called now",
        "the same methods sdk.available() names", sorted(listed), ok=sorted(listed) == sorted(sdk.available()))
    one = sdk.info.describe("fs.read")
    row(rows, "info.describe", "asked how fs.read is called", [["fs.read", "floor", ["path"]]],
        [[m["name"], m["provider"], [p["name"] for p in m["parameters"]]] for m in one])
    row(rows, "info.describe", "asked about a whole capability, 'fs'", 12, len(sdk.info.describe("fs")))
    row(rows, "info.describe", "asked about something that does not exist", "not_found",
        code_of(sdk, lambda: sdk.info.describe("teleport")))

    # --- what a wrong call looks like ---
    row(rows, "(any method)", "called a method nobody provides: sdk.teleport.go()", "unavailable",
        code_of(sdk, lambda: sdk.teleport.go()))
    row(rows, "(any method)", "called fs.read with no path at all", "invalid_argument",
        code_of(sdk, lambda: sdk.fs.read()))
    row(rows, "(any method)", "called fs.read with an argument it does not have", "invalid_argument",
        code_of(sdk, lambda: sdk.fs.read("a.txt", upside_down=True)))

    # --- paths: where things are ---
    data = sdk.paths.get("data")
    workspace = sdk.paths.get("workspace")
    row(rows, "paths.get", "workspace: the folder the agent may write in freely", "a folder inside the data folder",
        workspace, ok=workspace.startswith(data + "/") and sdk.fs.stat(workspace)["is_dir"])
    row(rows, "paths.get", "scripts", workspace + "/scripts", sdk.paths.get("scripts"))
    row(rows, "paths.get", "plugins", workspace + "/plugins", sdk.paths.get("plugins"))
    row(rows, "paths.get", "temp: scratch space", data + "/temp", sdk.paths.get("temp"))
    row(rows, "paths.get", "data: Second Brain's own folder", "a folder that exists", data,
        ok=sdk.fs.stat(data)["is_dir"])
    row(rows, "paths.get", "installed: plugins you installed", data + "/installed", sdk.paths.get("installed"))
    bundled = sdk.paths.get("bundled")
    row(rows, "paths.get", "bundled: what ships with the app", "a folder outside the data folder", bundled,
        ok=bool(bundled) and not bundled.startswith(data + "/"))
    python = sdk.paths.get("python")
    row(rows, "paths.get", "python: the Python running Second Brain", "a file that exists", python,
        ok=sdk.fs.stat(python)["is_file"])
    row(rows, "paths.get", "platform: the kind of machine", "one of linux, darwin, win32", sdk.paths.get("platform"),
        ok=sdk.paths.get("platform") in ("linux", "darwin", "win32"))
    row(rows, "paths.get", "asked for a name it does not know, 'moon'", "invalid_argument",
        code_of(sdk, lambda: sdk.paths.get("moon")))

    # --- log: four lines into Second Brain's log file (the driver looks for them afterwards) ---
    row(rows, "log.debug", "wrote 'tour-debug-line'", None, sdk.log.debug("tour-debug-line"))
    row(rows, "log.info", "wrote 'tour-info-line'", None, sdk.log.info("tour-info-line"))
    row(rows, "log.warning", "wrote 'tour-warning-line'", None, sdk.log.warning("tour-warning-line"))
    row(rows, "log.error", "wrote 'tour-error-line'", None, sdk.log.error("tour-error-line"))
    row(rows, "log.info", "logged something that is not text: a dict", None, sdk.log.info({"tour": "not text"}))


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
