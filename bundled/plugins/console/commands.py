"""The console's commands' bodies. Each takes (sdk, args) and returns the text to show.

The members themselves are on the Console class (plugin.py), one line each, so the plugin stays one class; the work
is here. 'args' is the text after the command's name, stripped.
"""

import json
import posixpath

from . import render

UPDATE_LISTED = 10                 # new changes /update names by their subject
# /update, as one line for sh and cmd alike: what is edited, fetch, the new commits, the ones thrown away, the files
# changed, then the checkout made exactly the branch it follows (@{u}), untracked files removed (ignored ones stay).
UPDATE_LINE = ("git status --porcelain && echo -- && git fetch -q && git log --oneline HEAD..@{u} && echo -- && "
               "git log --oneline @{u}..HEAD && echo -- && git diff --name-only HEAD @{u} && "
               "git reset -q --hard @{u} && git clean -fdq")


def mode(sdk, args):
    if args:
        sdk.approvals.set_mode(args)
        return f"approval mode: {sdk.approvals.mode()}"
    now, lines = sdk.approvals.mode(), []
    for m in sdk.approvals.modes():
        name, said = (m.get("name"), m.get("description") or "") if isinstance(m, dict) else (str(m), "")
        lines.append(f"{'*' if name == now else ' '} {name}" + (f": {_sentence(said)}" if said else ""))
    return "\n".join([f"approval mode: {now}"] + lines + ["/mode <name> chooses one"])


def plugins(sdk, args):
    what, _, name = args.partition(" ")
    name = name.strip()
    if what == "disable" and name:
        p = sdk.plugins.disable(name)
        stopped = f"; {', '.join(p['also'])} stopped with it" if p.get("also") else ""
        return f"{p['name']}: turned off{stopped}; /plugins enable {p['name']} turns it back on"
    if what == "enable" and name:
        p = sdk.plugins.enable(name)
        also = f"  (also turned on: {', '.join(p['also'])})" if p.get("also") else ""
        return f"{p['name']}: {p['state']}{also}" + (f"  {p['error']}" if p.get("error") else "")
    if args:
        raise sdk.Failed("/plugins lists them; /plugins enable <name> or /plugins disable <name> turns one on or off",
                         "invalid_argument")
    lines = []
    for p in sdk.plugins.list():
        off = not p.get("enabled", True)
        why = f"  /plugins enable {p['name']} turns it on" if off else f"  {p['error']}" if p.get("error") else ""
        notes = f"  [{'; '.join(p['notes'])}]" if p.get("notes") else ""
        lines.append(f"{p['name']:<16} {'off' if off else p['state']:<9}{why}{notes}")
    return "\n".join(lines)


def help_(sdk, args):
    lines = []
    for m in sorted(sdk.kinds.list("command"), key=lambda m: m["method"]):
        usage = (m.get("meta") or {}).get("usage") or ""
        doc = _sentence(m.get("doc") or m.get("label") or "")
        lines.append(f"/{m['method']}{' ' + usage if usage else ''}" + (f"  - {doc}" if doc else ""))
    lines.append("(the / may be left out: 'config http' is '/config http')")
    return "\n".join(lines)


def _sentence(text):
    """A docstring's first sentence, its lines joined."""
    words = " ".join(str(text).split())
    end = words.find(". ")
    return words[:end + 1] if end >= 0 else words


# --- settings and standing permissions -------------------------------------------------------------

SECRET_NOTE = "It is stored in Second Brain's settings and is never shown again."
# Keys that are not methods; a method's standing answer is put in its own label, as its question was.
STANDING_WORDS = {"code": "run code that uses", "pip": "install Python packages"}


def settings(sdk, args):
    """/config, /config <plugin>, /config <plugin>.<name> (asks for it), /config <plugin>.<name> <value>."""
    target, _, value = args.partition(" ")
    value = value.strip()
    if not target:
        names = sorted(p["name"] for p in sdk.plugins.list() if p.get("running"))
        return "settings are kept per plugin; /config <plugin> shows one's:\n  " + ", ".join(names)
    plugin, _, name = target.partition(".")
    declared = (sdk.plugins.describe(plugin).get("settings") or {}).get("properties") or {}
    if not name:
        if not declared:
            return f"{plugin} has no settings"
        lines = [f"{plugin}:"] + [_setting_line(sdk, plugin, k, spec) for k, spec in sorted(declared.items())]
        return "\n".join(lines + [f"/config {plugin}.<name> <value> changes one"])
    if name not in declared:
        raise sdk.Failed(f"{plugin} has no setting '{name}'; it has: {', '.join(sorted(declared)) or 'none'}", "not_found")
    spec = declared[name]
    schema = {k: v for k, v in spec.items() if k != "default"}                       # asked as declared
    if not value:                                        # asked the way it is declared: y/n, numbered options, a path
        # The answer goes straight into config.write (dialog.answer), so answering is also the approval that
        # changing another plugin's setting needs: one question, not two.
        secret = spec.get("writeOnly")
        current = "" if secret else sdk.config.read(f"{plugin}.{name}")
        question = (f"{plugin}: {spec.get('description') or name}", SECRET_NOTE) if secret else \
            (f"{plugin}.{name}", spec.get("description") or "")
        try:
            try:
                answer = sdk.dialog.answer(*question, schema={**schema, **({"default": current} if current != "" else {})})
            except sdk.Failed:                           # what is stored no longer fits: ask without it
                answer = sdk.dialog.answer(*question, schema=schema)
            sdk.config.write(f"{plugin}.{name}", answer)
        except sdk.Denied as exc:
            if exc.code == "refused":                    # an empty line, or the question closed
                return f"{plugin}.{name} is unchanged"
            raise
        return f"{plugin}.{name} is stored" if secret else _setting_line(sdk, plugin, name, spec).strip()
    ok, parsed = render.parse_answer({"schema": spec}, value)        # read as the schema says, like a question
    if not ok:
        raise sdk.Failed(f"{plugin}.{name}: {parsed}", "invalid_argument")
    sdk.config.write(f"{plugin}.{name}", parsed)
    return _setting_line(sdk, plugin, name, spec).strip()


def _setting_line(sdk, plugin, name, spec):
    try:
        value = sdk.config.read(f"{plugin}.{name}")
    except sdk.Failed:
        value = spec.get("default")
    if spec.get("writeOnly"):
        shown = "(set)" if value else "(not set)"
    else:
        shown = _as_text(value)
        shown = shown if len(shown) <= 60 else shown[:57] + "..."
    note = f"  - {spec['description']}" if spec.get("description") else ""
    return f"  {name} = {shown}{note}"


def _as_text(value):
    if isinstance(value, bool):
        return "on" if value else "off"
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=True)
    return str(value) if str(value) else "(empty)"


def permissions(sdk, args):
    """/permissions lists the standing answers; /permissions remove <number> takes one back."""
    table = sdk.config.read("kernel.standing") or {}
    held = []                                            # (key, entry, line shown), in a stable order
    for key in sorted(table):
        words = STANDING_WORDS.get(key) or _label(sdk, key)
        for kind, verb in (("allow", "always allow"), ("deny", "always deny")):
            for entry in table[key].get(kind) or []:
                what = "anything" if entry == "*" else entry
                held.append((key, entry, f"{verb}: {words} {what}"))
    what, _, number = args.partition(" ")
    if what == "remove":
        if not held:
            raise sdk.Failed("there are no standing answers to take back", "not_found")
        if not number.strip().isdigit() or not 1 <= int(number) <= len(held):
            raise sdk.Failed(f"/permissions remove takes a number from the list (1 to {len(held)})", "invalid_argument")
        key, entry, shown = held[int(number) - 1]
        sdk.approvals.forget(key, entry)
        return f"taken back: {shown}; it will be asked again"
    if args:
        raise sdk.Failed("/permissions shows the list; /permissions remove <number> takes one back", "invalid_argument")
    if not held:
        return "no standing answers: nothing is always allowed or always denied"
    lines = [f"  {i}. {shown}" for i, (_, _, shown) in enumerate(held, 1)]
    return "\n".join(["your standing answers (given by answering 'Always' to a question):"] + lines
                     + ["/permissions remove <number> takes one back"])


def _label(sdk, key):
    """A plugin's method, for the person: its label ("reach a website"), else its name."""
    try:
        found = sdk.info.describe(key)
    except sdk.Failed:                                    # a plugin that is not running now
        return f"use {key}:"
    return next((f"{m['label']}:" for m in found if m["name"] == key and m.get("label")), f"use {key}:")


def update(sdk, args):
    """/update makes Second Brain's code exactly what its repository has: the newest commits of the branch it follows,
    with whatever else is in the checkout thrown away (edits, commits not pushed, files git does not track; files git
    ignores, such as .venv, stay). /update restart also restarts it after, changed or not. Changed plugins reload by
    themselves; a changed kernel needs the restart.

    It is one command line (UPDATE_LINE), so it is one question: a command run in Second Brain's own folder is asked
    about every time, which is the confirmation a step that discards work should have. The line prints, between
    lines of "--": what was edited or untracked, the new commits, the commits thrown away, and the files changed."""
    restart = args.lower() == "restart"
    if args and not restart:
        raise sdk.Failed("/update brings the newest code; /update restart restarts Second Brain after", "invalid_argument")
    root = posixpath.dirname(sdk.paths.get("bundled").replace("\\", "/").rstrip("/"))
    if not sdk.fs.exists(f"{root}/.git"):
        raise sdk.Failed(f"Second Brain's code ({root}) is not a git checkout, so it cannot update itself", "unavailable")
    ran = sdk.proc.run(UPDATE_LINE, timeout=300, cwd=root, shell="default")
    out = ran["stdout"].replace("\r", "").split("\n")
    marks = [i for i, line in enumerate(out) if line.strip() == "--"]
    if ran["code"] != 0 or len(marks) < 3:
        why = [line.strip() for line in (ran["stderr"] or ran["stdout"]).splitlines() if line.strip()]
        if any("upstream" in w or "@{u}" in w for w in why):
            why = ["the checkout's branch follows no branch on GitHub (git branch -u origin/main sets one)"]
        raise sdk.Failed(f"the update failed: {why[-1] if why else 'git ended with code ' + str(ran['code'])}",
                         "unavailable")
    status, new, gone, files = (
        [line for line in part if line.strip()]
        for part in (out[:marks[0]], out[marks[0] + 1:marks[1]], out[marks[1] + 1:marks[2]], out[marks[2] + 1:]))
    lines = [f"Updated: {len(new)} new change{'' if len(new) == 1 else 's'}." if new else "Second Brain is up to date."]
    lines += [f"  {line.partition(' ')[2]}" for line in new[:UPDATE_LISTED]]
    if len(new) > UPDATE_LISTED:
        lines.append(f"  ... and {len(new) - UPDATE_LISTED} more")
    edited = sum(not line.startswith("??") for line in status)
    untracked = len(status) - edited
    thrown = [f"edits to {edited} file{'' if edited == 1 else 's'}" if edited else "",
              f"{len(gone)} commit{'' if len(gone) == 1 else 's'} not on GitHub" if gone else "",
              f"{untracked} untracked file{'' if untracked == 1 else 's'} or folder{'' if untracked == 1 else 's'}"
              if untracked else ""]
    if any(thrown):
        lines.append("Thrown away: " + ", ".join(t for t in thrown if t) + ".")
    if restart:
        sdk.app.restart()
        lines.append("Restarting.")
    elif new:
        lines.append("The kernel changed: restart to use it (/restart)." if any(
            f.strip() == "main.py" or f.strip().startswith("kernel/") for f in files)
            else "The plugins that changed reload by themselves.")
    return "\n".join(lines)
