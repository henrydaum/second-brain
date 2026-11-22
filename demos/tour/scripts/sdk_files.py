"""SDK tour, scene 2: files and folders — sdk.fs, all twelve methods."""

NOTE = "Buy milk\nCall Ann\n"


def tour(sdk, rows, outside):
    # --- make a small tree in the workspace (relative paths are in the workspace) ---
    sdk.fs.mkdir("tour_files/empty")
    row(rows, "fs.mkdir", "made an empty folder, tour_files/empty", [True, 0],
        [sdk.fs.stat("tour_files/empty")["is_dir"], len(sdk.fs.list("tour_files/empty")["entries"])])
    row(rows, "fs.mkdir", "made it again with exist_ok=False", "exists",
        code_of(sdk, lambda: sdk.fs.mkdir("tour_files/empty", exist_ok=False)))

    wrote = sdk.fs.write("tour_files/notes/today.md", NOTE)
    row(rows, "fs.write", "wrote a two-line note; the folder 'notes' did not exist yet", len(NOTE), wrote["bytes"])
    row(rows, "fs.read", "read the note back", NOTE, sdk.fs.read("tour_files/notes/today.md"))
    sdk.fs.write("tour_files/notes/today.md", "Water the plants\n", mode="append")
    row(rows, "fs.write", "added a third line with mode=\"append\"", NOTE + "Water the plants\n",
        sdk.fs.read("tour_files/notes/today.md"))
    row(rows, "fs.read", "read a file that is not there", "not_found",
        code_of(sdk, lambda: sdk.fs.read("tour_files/nothing.md")))

    # --- bytes: every value from 0 to 255, which is not valid text ---
    blob = bytes(range(256))
    sdk.fs.write_bytes("tour_files/blob.bin", blob)
    row(rows, "fs.write_bytes", "wrote 256 bytes that are not text", 256, sdk.fs.stat("tour_files/blob.bin")["size"])
    row(rows, "fs.read_bytes", "read them back and compared byte for byte", True,
        sdk.fs.read_bytes("tour_files/blob.bin") == blob)
    row(rows, "fs.read_bytes", "read a window: 4 bytes starting at byte 10", [10, 11, 12, 13],
        list(sdk.fs.read_bytes("tour_files/blob.bin", offset=10, length=4)))
    sdk.fs.write_bytes("tour_files/blob.bin", b"\x00\x01", mode="append")
    row(rows, "fs.write_bytes", "appended 2 more bytes", 258, sdk.fs.stat("tour_files/blob.bin")["size"])

    # --- looking ---
    info = sdk.fs.stat("tour_files/notes/today.md")
    row(rows, "fs.stat", "asked about the note", ["today.md", True, False, len(NOTE) + 17],
        [info["name"], info["is_file"], info["is_dir"], info["size"]])
    row(rows, "fs.stat", "asked about a file that is not there", "not_found",
        code_of(sdk, lambda: sdk.fs.stat("tour_files/nothing.md")))
    row(rows, "fs.exists", "is the note there? is 'nothing.md'?", [True, False],
        [sdk.fs.exists("tour_files/notes/today.md"), sdk.fs.exists("tour_files/nothing.md")])

    root = sdk.fs.list("tour_files")["root"]
    row(rows, "fs.list", "listed the folder tour_files", ["blob.bin", "empty", "notes"],
        [e[len(root) + 1:] for e in sdk.fs.list("tour_files")["entries"]])
    deep = sdk.fs.list("tour_files", glob="**/*.md", recursive=True, details=True)
    row(rows, "fs.list", "looked for files by name: every *.md, at any depth, with details",
        [["notes/today.md", len(NOTE) + 17]], [[e["path"][len(root) + 1:], e["size"]] for e in deep["entries"]])

    found = sdk.fs.search("Ann", path="tour_files")
    row(rows, "fs.search", "searched the files' contents for 'Ann'", ["notes/today.md:2: Call Ann"], found["results"])
    sdk.fs.write("tour_files/notes/old.txt", "ann was here\nAnn again\n")
    found = sdk.fs.search("ann", path="tour_files", glob="**/*.txt", mode="count", case_insensitive=True)
    row(rows, "fs.search", "counted 'ann' in any spelling, in *.txt files only", [["notes/old.txt", 2]],
        found["results"])
    found = sdk.fs.search("^Call \\w+$", path="tour_files", regex=True, mode="files")
    row(rows, "fs.search", "which files have a line matching the pattern ^Call \\w+$", ["notes/today.md"],
        found["results"])

    # --- moving, copying, deleting ---
    sdk.fs.move("tour_files/notes/today.md", "tour_files/archive/today.md")
    row(rows, "fs.move", "moved the note into a new folder, 'archive'", [False, True],
        [sdk.fs.exists("tour_files/notes/today.md"), sdk.fs.exists("tour_files/archive/today.md")])
    sdk.fs.move("tour_files/archive/today.md", "tour_files/notes/copy.md", copy=True)
    row(rows, "fs.move", "copied it back with copy=True: both exist now", [True, True],
        [sdk.fs.exists("tour_files/archive/today.md"), sdk.fs.exists("tour_files/notes/copy.md")])
    sdk.fs.delete("tour_files/notes/copy.md")
    row(rows, "fs.delete", "deleted the copy", False, sdk.fs.exists("tour_files/notes/copy.md"))
    sdk.fs.delete("tour_files")
    row(rows, "fs.delete", "deleted the whole folder tour_files, with everything in it", False,
        sdk.fs.exists("tour_files"))
    row(rows, "fs.delete", "deleted something that is not there", "not_found",
        code_of(sdk, lambda: sdk.fs.delete("tour_files")))

    # --- scratch space ---
    temp = sdk.paths.get("temp")
    scratch = sdk.fs.temp(suffix=".txt")
    row(rows, "fs.temp", "asked for a scratch file ending in .txt", "a new, empty file in the temp folder", scratch,
        ok=scratch.startswith(temp + "/") and scratch.endswith(".txt") and sdk.fs.stat(scratch)["size"] == 0)
    folder = sdk.fs.temp(directory=True)
    sdk.fs.write(folder + "/draft.txt", "scratch")
    row(rows, "fs.temp", "asked for a scratch folder, and wrote a file into it", "scratch",
        sdk.fs.read(folder + "/draft.txt"))
    row(rows, "fs.temp", "asked twice: two different files", True, sdk.fs.temp() != sdk.fs.temp())

    # --- outside the workspace: needs approval, which the yolo mode gives without asking ---
    sdk.fs.write(outside + "/report.txt", "written outside the workspace")
    row(rows, "fs.write", "wrote a file OUTSIDE the workspace (needs approval; yolo allows it)",
        "written outside the workspace", sdk.fs.read(outside + "/report.txt"))

    # --- Second Brain's own files: refused whatever the mode ---
    settings = sdk.paths.get("data") + "/settings.json"
    row(rows, "fs.write", "tried to overwrite Second Brain's own settings.json", "never",
        code_of(sdk, lambda: sdk.fs.write(settings, "{}")))
    row(rows, "fs.delete", "tried to delete it", "never", code_of(sdk, lambda: sdk.fs.delete(settings)))
    row(rows, "fs.move", "tried to move it away", "never",
        code_of(sdk, lambda: sdk.fs.move(settings, "stolen.json")))
    row(rows, "fs.move", "tried to copy it into the workspace", "protected",
        code_of(sdk, lambda: sdk.fs.move(settings, "stolen.json", copy=True)))
    row(rows, "fs.read", "tried to read it (it holds the secrets)", "protected", code_of(sdk, lambda: sdk.fs.read(settings)))
    row(rows, "fs.exists", "settings.json is still there, and nothing was copied", [True, False],
        [sdk.fs.exists(settings), sdk.fs.exists("stolen.json")])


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
