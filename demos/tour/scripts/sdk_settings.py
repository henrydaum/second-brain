"""SDK tour, scene 6: settings and secrets — sdk.config and sdk.secrets.

A script has no settings of its own, so the plugin tour_vault plays the owner:
it has a plain setting, 'greeting', and a credential, 'secret_token', which the
person set to the value passed here as 'token' before this script ran."""


def tour(sdk, rows, token):
    stand_in = "<secret:tour_vault.secret_token>"

    # --- reading ---
    row(rows, "config.read", "a script's own settings: it has none", {}, sdk.config.read())
    row(rows, "config.read", "another plugin's setting, tour_vault.greeting", "hello", sdk.config.read("tour_vault.greeting"))
    row(rows, "config.read", "one of Second Brain's own, floor.max_download_mb", 200, sdk.config.read("floor.max_download_mb"))
    row(rows, "config.read", "a setting nobody declared", "not_found",
        code_of(sdk, lambda: sdk.config.read("tour_vault.shoe_size")))
    row(rows, "config.read", "tour_vault read all of its own: the secret shows as a stand-in, even to its owner",
        {"greeting": "hello", "secret_token": stand_in}, sdk.tour_vault.everything())
    row(rows, "config.read", "this script read tour_vault's secret: a stand-in, never the value", stand_in,
        sdk.config.read("tour_vault.secret_token"))

    # --- writing ---
    row(rows, "config.write", "tour_vault changed its own greeting and read it back", "good morning",
        sdk.tour_vault.greet("good morning"))
    sdk.config.write("tour_vault.greeting", "changed by a script")
    row(rows, "config.write", "this script changed tour_vault's greeting (another's setting needs approval; yolo allows it)",
        "changed by a script", sdk.config.read("tour_vault.greeting"))
    row(rows, "config.write", "a setting nobody declared", "not_found",
        code_of(sdk, lambda: sdk.config.write("shoe_size", 43)))
    row(rows, "config.write", "tried to set the approval mode by writing the setting behind it", "never",
        code_of(sdk, lambda: sdk.config.write("floor.approval_mode", "yolo")))
    row(rows, "config.write", "tried to put itself on the list of sites that need no approval", "never",
        code_of(sdk, lambda: sdk.config.write("floor.standing", {"net.http": {"allow": ["example.com"]}})))
    row(rows, "config.write", "tried to move the workspace: only you may say yes, even in yolo mode, and "
        "you said no", "refused", code_of(sdk, lambda: sdk.config.write("floor.workspace", "/tmp/elsewhere")))
    row(rows, "config.read", "the workspace setting is unchanged", "", sdk.config.read("floor.workspace"))

    # --- the secret itself ---
    row(rows, "secrets.reveal", "this script asked for tour_vault's secret in plain text", "never",
        code_of(sdk, lambda: sdk.secrets.reveal("tour_vault.secret_token")))
    row(rows, "secrets.reveal", "tour_vault revealed it to itself and compared: the real value, and not a wrong guess",
        [True, False], [sdk.tour_vault.token_is(token), sdk.tour_vault.token_is("a wrong guess")])
    row(rows, "secrets.reveal", "asked to reveal a setting whose name does not start with secret_", "invalid_argument",
        code_of(sdk, lambda: sdk.secrets.reveal("greeting")))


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
