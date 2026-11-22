"""SDK tour, scene 7: plugins — sdk.plugins. The small plugin tour_sample is
listed, described, unloaded, loaded and reloaded; three plugin files are
checked with validate, one good, one that will not load, one that is not trusted."""

HEAD = "from secondbrain import Plugin, capability\n\n\nclass Draft(Plugin):\n    name = 'tour_draft'\n\n" \
       "    @capability('tour_draft')\n    def peek(self, sdk):\n"
OPENS_A_FILE = HEAD + "        return open('/etc/passwd').read()\n"
USES_A_DATABASE = "import sqlite3\n" + HEAD + "        return sqlite3.sqlite_version\n"


def tour(sdk, rows):
    states = {p["name"]: p["state"] for p in sdk.plugins.list()}
    row(rows, "plugins.list", "listed every plugin and its state",
        {"automode": "active", "frontend": "active", "tour_objects": "active", "tour_sample": "active",
         "tour_vault": "active"}, states)
    about = sdk.plugins.describe("tour_sample")
    row(rows, "plugins.describe", "asked what tour_sample offers", [["tour_sample.hello", ["name"]]],
        [[m["name"], [p["name"] for p in m["parameters"]]] for m in about["methods"]])
    row(rows, "plugins.describe", "asked about a plugin that does not exist", "not_found",
        code_of(sdk, lambda: sdk.plugins.describe("tour_nobody")))

    # --- validate: check a plugin's code before it is loaded ---
    good = sdk.plugins.validate("tour_sample.py")
    row(rows, "plugins.validate", "checked tour_sample.py: passes, and is trusted (all it does goes through the SDK)",
        [True, True, []], [good["ok"], good["trusted"], good["errors"]])
    draft = sdk.fs.temp(suffix=".py")
    sdk.fs.write(draft, OPENS_A_FILE)
    bad = sdk.plugins.validate(draft)
    row(rows, "plugins.validate", "checked a plugin that opens a file by itself with open(): will not load",
        [False, 1, True], [bad["ok"], len(bad["errors"]), "open()" in bad["errors"][0]])
    sdk.fs.write(draft, USES_A_DATABASE)
    odd = sdk.plugins.validate(draft)
    row(rows, "plugins.validate", "checked a plugin that imports sqlite3 (which opens files itself): loads, but is not trusted",
        [True, False, 1], [odd["ok"], odd["trusted"], len(odd["warnings"])])
    row(rows, "plugins.validate", "validating changed nothing: no plugin 'tour_draft' appeared", False,
        "tour_draft" in [p["name"] for p in sdk.plugins.list()])

    # --- unload, load, reload. tour_sample counts how often it was asked since it was loaded. ---
    row(rows, "plugins.unload", "first, two calls to the running plugin", ["hello Ann (#1)", "hello Ann (#2)"],
        [sdk.tour_sample.hello("Ann"), sdk.tour_sample.hello("Ann")])
    gone = sdk.plugins.unload("tour_sample")
    row(rows, "plugins.unload", "unloaded tour_sample", ["pending", False, "unloaded on request"],
        [gone["state"], gone["running"], gone["error"]])
    row(rows, "plugins.unload", "called it while unloaded", "unavailable", code_of(sdk, lambda: sdk.tour_sample.hello("Ann")))
    back = sdk.plugins.load("tour_sample")
    row(rows, "plugins.load", "loaded it again", ["active", True], [back["state"], back["running"]])
    row(rows, "plugins.load", "called it: it answers, and its count starts again", "hello Ann (#1)", sdk.tour_sample.hello("Ann"))
    again = sdk.plugins.reload("tour_sample")
    row(rows, "plugins.reload", "reloaded it (unload, then load, in one step)", ["active", True], [again["state"], again["running"]])
    row(rows, "plugins.reload", "called it: a fresh start again", "hello Ann (#1)", sdk.tour_sample.hello("Ann"))
    row(rows, "plugins.load", "loaded a plugin that does not exist", "not_found",
        code_of(sdk, lambda: sdk.plugins.load("tour_nobody")))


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
