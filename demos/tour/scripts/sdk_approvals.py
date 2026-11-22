"""SDK tour, scene 9: approval modes — sdk.approvals. The security tour covers
what each mode allows; this scene checks the four methods themselves."""


def tour(sdk, rows, outside):
    modes = sdk.approvals.modes()
    row(rows, "approvals.modes", "listed the modes: three built in, and 'auto', offered by the plugin automode",
        [["lockdown", "floor"], ["ask", "floor"], ["yolo", "floor"], ["auto", "automode"]],
        [[m["name"], m["provider"]] for m in modes])
    row(rows, "approvals.modes", "which one is marked as the current one", ["yolo"],
        [m["name"] for m in modes if m["current"]])
    row(rows, "approvals.mode", "asked which mode you chose", "yolo", sdk.approvals.mode())
    row(rows, "approvals.in_force", "asked which modes govern this script's work, and why",
        [{"mode": "yolo", "why": "your setting"}], sdk.approvals.in_force())

    # --- tightening is free ---
    row(rows, "approvals.set_mode", "switched to lockdown: tightening needs nobody's permission", "lockdown",
        sdk.approvals.set_mode("lockdown"))
    row(rows, "approvals.mode", "asked again", "lockdown", sdk.approvals.mode())
    row(rows, "approvals.in_force", "asked again", [{"mode": "lockdown", "why": "your setting"}], sdk.approvals.in_force())
    row(rows, "approvals.set_mode", "lockdown works: writing outside the workspace is now refused without asking",
        "lockdown", code_of(sdk, lambda: sdk.fs.write(outside + "/during_lockdown.txt", "x")))

    # --- loosening is the person's decision, whatever the mode ("you" in these rows is the person) ---
    row(rows, "approvals.set_mode", "asked to go back to yolo; you said no", "refused",
        code_of(sdk, lambda: sdk.approvals.set_mode("yolo")))
    row(rows, "approvals.mode", "still lockdown", "lockdown", sdk.approvals.mode())
    row(rows, "approvals.set_mode", "asked again; this time you said yes", "yolo", sdk.approvals.set_mode("yolo"))
    row(rows, "approvals.set_mode", "asked for a mode that does not exist", "not_found",
        code_of(sdk, lambda: sdk.approvals.set_mode("whatever")))
    row(rows, "approvals.set_mode", "switched from yolo to ask: tightening again, so free", "ask",
        sdk.approvals.set_mode("ask"))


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
