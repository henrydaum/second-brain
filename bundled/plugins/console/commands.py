"""The basic commands' bodies. Each takes (console, sdk, conversation, args) and returns the text to show.

The members themselves are on the Console class (plugin.py), one line each, so the plugin stays one
class; the work is here. 'args' is the text after the command's name, stripped. What they show names
conversations by title and by their number in /list; ids stay inside.
"""

from . import render


def new(console, sdk, conversation, args):
    c = sdk.conversations.create(args)
    console.go_to(sdk, c)
    return f"started {args}" if args else "started a new conversation"


def newest_first(sdk):
    """The conversations as /list numbers them: 1 is the newest."""
    return list(reversed(sdk.conversations.list()))


def list_(console, sdk, conversation, args):
    rows = newest_first(sdk)
    if not rows:
        return "no conversations"
    shown = []
    for r in rows:
        messages, last = 0, r.get("created")
        try:
            nodes = sdk.conversations.read(r["conversation"])
        except sdk.Failed:
            nodes = []
        for n in nodes:
            if (n["kind"] == "UserSaid" and not n["body"].get("hook")) or \
                    (n["kind"] == "ModelSaid" and (n["body"].get("text") or "").strip()):
                messages += 1
        if nodes:
            last = nodes[-1].get("at") or last
        shown.append({**r, "messages": messages, "last": last})
    return "\n".join(render.conversation_lines(shown, console.current))


def switch(console, sdk, conversation, args):
    if not args:
        raise sdk.Failed("say which conversation: /switch <number or title> (/list shows them)", "invalid_argument")
    rows = newest_first(sdk)
    if args.isdigit():
        if not 1 <= int(args) <= len(rows):
            raise sdk.Failed(f"there is no conversation {args}; /list numbers them 1 to {len(rows)}", "not_found")
        row = rows[int(args) - 1]
    else:
        want = " ".join(args.split()).lower()
        exact = [(i, r) for i, r in enumerate(rows, 1) if (r.get("title") or "").lower() == want]
        found = exact or [(i, r) for i, r in enumerate(rows, 1) if (r.get("title") or "").lower().startswith(want)]
        if not found:
            raise sdk.Failed(f"no conversation is called {args!r}; /list shows them", "not_found")
        if len(found) > 1:
            some = ", ".join(f"{i}. {render.short(r.get('title'))}" for i, r in found[:5])
            raise sdk.Failed(f"{args!r} could be {some}{' ...' if len(found) > 5 else ''}; /switch <number> picks one",
                             "invalid_argument")
        row = found[0][1]
    console.go_to(sdk, row["conversation"])
    return f"now in {row.get('title')}"


def fork(console, sdk, conversation, args):
    if args:
        raise sdk.Failed("/fork takes nothing after it: it forks the conversation where it is now", "invalid_argument")
    child = sdk.conversations.fork(conversation)
    console.go_to(sdk, child)
    return f"forked {console.title_of(sdk, conversation)}; now in {console.title_of(sdk, child)}"


def undo(console, sdk, conversation, args):
    if args and not (args.isdigit() and int(args) >= 1):
        raise sdk.Failed("say how many of your messages to go back: /undo or /undo 2", "invalid_argument")
    n = int(args) if args else 1
    to = _before_your_words(sdk, conversation, n)
    try:                                         # what those turns changed: only that is put back
        touched = [f["path"] for f in sdk.files.list(conversation, after=to) if f["change"] != "shown"]
    except sdk.Failed:
        touched = None                           # no files plugin: the whole workspace, as before it
    sdk.conversations.undo(conversation, to)
    out = "went back to before your last message" if n == 1 else f"went back to before your last {n} messages"
    return out + _files_back(sdk, conversation, to, touched, " it made") + " (/redo brings it back)"


def redo(console, sdk, conversation, args):
    if args:
        raise sdk.Failed("/redo takes nothing after it: it redoes the last /undo", "invalid_argument")
    phase = sdk.conversations.redo(conversation)
    try:                                         # what the turns that came back changed
        touched = [f["path"] for f in sdk.files.list(conversation, after=phase["undone_to"]) if f["change"] != "shown"]
    except sdk.Failed:
        touched = None
    return "came back to where you were before /undo" + _files_back(sdk, conversation, phase["head"], touched)


def _files_back(sdk, conversation, node, touched, made=""):
    """Put the workspace's files as they were at 'node' (only 'touched', unless None) and say what happened."""
    if touched == []:
        return "; no files had changed"
    try:
        reverted = sdk.vcs.revert(node, conversation, paths=touched)
    except sdk.Failed as exc:
        return "" if exc.code in ("not_found", "unavailable") else f"; the files were not put back: {exc}"
    if touched is None:
        return "; files: " + (reverted.get("message") or "put back") if reverted.get("commit") else "; files: unchanged"
    said = [_some("put back", reverted.get("restored")), _some("removed", reverted.get("removed"), made),
            _some("left", reverted.get("left"), " in place (outside the workspace, or never checkpointed)")]
    return "; " + "; ".join(s for s in said if s) if any(said) else "; files: unchanged"


def _some(verb, paths, after=""):
    """'put back 2 files: a.txt, b.txt' or '' for none; at most 5 names."""
    if not paths:
        return ""
    names = [p.replace("\\", "/").rsplit("/", 1)[-1] for p in paths]
    more = f" and {len(names) - 5} more" if len(names) > 5 else ""
    return f"{verb} {len(names)} file{'s' if len(names) != 1 else ''}{after}: {', '.join(names[:5])}{more}"


def _before_your_words(sdk, conversation, n):
    """The node just before the person's n-th last message: where /undo n goes back to."""
    nodes = sdk.conversations.read(conversation)
    mine = [node for node in nodes if node["kind"] == "UserSaid" and not node["body"].get("hook")]
    if not mine:
        raise sdk.Failed("nothing you said to undo", "illegal")
    if n > len(mine):
        raise sdk.Failed(f"you have said {len(mine)} thing{'' if len(mine) == 1 else 's'} here; "
                         f"/undo {len(mine)} goes back to the start", "illegal")
    node = mine[-n]
    if node.get("parent") is None:
        raise sdk.Failed("that is the conversation's first message; there is nothing earlier to go back to "
                         "(/new starts afresh)", "illegal")
    return node["parent"]


def title(console, sdk, conversation, args):
    if not args:
        raise sdk.Failed("give the title: /title <text>", "invalid_argument")
    sdk.conversations.title(conversation, args)
    return f"this conversation is now called {console.title_of(sdk, conversation)!r}"


def stop(console, sdk, conversation, args):
    if sdk.agent.stop(conversation):
        return "stopping the turn"
    return "no turn is running here"


def mode(console, sdk, conversation, args):
    if args:
        sdk.approvals.set_mode(args)
        return f"approval mode: {sdk.approvals.mode()}"
    names = [m.get("name") if isinstance(m, dict) else str(m) for m in sdk.approvals.modes()]
    return f"approval mode: {sdk.approvals.mode()}  (modes: {', '.join(str(n) for n in names)})"


def plugins(console, sdk, conversation, args):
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
    lines = []
    for p in sdk.plugins.list():
        off = not p.get("enabled", True)
        why = f"  /plugins enable {p['name']} turns it on" if off else f"  {p['error']}" if p.get("error") else ""
        notes = f"  [{'; '.join(p['notes'])}]" if p.get("notes") else ""
        lines.append(f"{p['name']:<16} {'off' if off else p['state']:<9}{why}{notes}")
    return "\n".join(lines)


def help_(console, sdk, conversation, args):
    lines = []
    for m in sdk.kinds.list("command"):
        usage = (m.get("meta") or {}).get("usage") or ""
        doc = (m.get("doc") or m.get("label") or "").strip().splitlines()
        lines.append(f"/{m['method']}{' ' + usage if usage else ''}" + (f"  - {doc[0]}" if doc else ""))
    lines.append("anything else is said to the agent; type while it works and it reads that too")
    return "\n".join(lines)


# --- settings and standing permissions -------------------------------------------------------------

SECRET_NOTE = "It is stored in Second Brain's settings and is never shown again."
STANDING_WORDS = {"proc.run": "run the command", "fs.write": "write files in", "fs.write_bytes": "write files in",
                  "fs.delete": "delete in", "fs.move": "move files in", "fs.mkdir": "make folders in",
                  "net.http": "reach the site", "net.listen": "listen as", "code": "run code that uses",
                  "pip": "install Python packages", "config.write": "change the setting"}


def settings(console, sdk, conversation, args):
    """/config, /config <plugin>, /config <plugin>.<name> (asks for it), /config <plugin>.<name> <value>."""
    target, _, value = args.partition(" ")
    value = value.strip()
    if not target:
        names = sorted(p["name"] for p in sdk.plugins.list() if p.get("running"))
        return "settings are kept per plugin; /config <plugin> shows one's:\n  " + ", ".join(names)
    plugin, _, name = target.partition(".")
    declared = sdk.plugins.describe(plugin).get("settings") or {}
    if not name:
        if not declared:
            return f"{plugin} has no settings"
        lines = [f"{plugin}:"] + [_setting_line(sdk, plugin, k, spec) for k, spec in sorted(declared.items())]
        return "\n".join(lines + [f"/config {plugin}.<name> <value> changes one"])
    if name not in declared:
        raise sdk.Failed(f"{plugin} has no setting '{name}'; it has: {', '.join(sorted(declared)) or 'none'}", "not_found")
    spec = declared[name]
    decl = {k: spec[k] for k in ("type", "options", "list", "secret") if k in spec}   # asked as declared
    if spec.get("secret"):                               # never typed on the command line: it would be recorded
        if value:
            return "a secret is not typed after the command (it would be kept in the conversation); run it without a value"
        answer = sdk.dialog.ask(f"{plugin}: {spec.get('description') or name}", SECRET_NOTE, **decl)
        if answer is None or answer == "":
            return f"{plugin}.{name} is unchanged"
        sdk.config.write(f"{plugin}.{name}", answer.strip() if isinstance(answer, str) else answer)
        return f"{plugin}.{name} is stored"
    if not value:                                        # asked the way it is declared: y/n, numbered options, a path
        current = sdk.config.read(f"{plugin}.{name}")
        question = (f"{plugin}.{name}", spec.get("description") or "")
        try:
            answer = sdk.dialog.ask(*question, **decl, default=current if current != "" else None)
        except sdk.Failed:                               # what is stored no longer fits: ask without it
            answer = sdk.dialog.ask(*question, **decl)
        if answer is None:
            return f"{plugin}.{name} is unchanged"
        sdk.config.write(f"{plugin}.{name}", answer)
        return _setting_line(sdk, plugin, name, spec).strip()
    sdk.config.write(f"{plugin}.{name}", _parse_value(sdk, value, spec.get("default")))
    return _setting_line(sdk, plugin, name, spec).strip()


def secret(sdk, target):
    """Is 'plugin.name' a secret setting? Unknown counts as one: what was typed is then not kept."""
    plugin, _, name = target.partition(".")
    try:
        return ((sdk.plugins.describe(plugin).get("settings") or {}).get(name) or {}).get("secret", False)
    except sdk.Failed:
        return True


def _setting_line(sdk, plugin, name, spec):
    try:
        value = sdk.config.read(f"{plugin}.{name}")
    except sdk.Failed:
        value = spec.get("default")
    if spec.get("secret"):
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
        import json
        return json.dumps(value, ensure_ascii=True)
    text = str(value)
    if not text:
        return "(empty)"
    if len(text) == 10 and text[1] == "-" and text[0] in "cn" and text[2:].isalnum():
        return "(kept by the plugin)"                    # a conversation's or node's id: not for showing
    return text


def _parse_value(sdk, text, default):
    """The typed value for a setting, read the way its default is typed."""
    import json
    low = text.lower()
    if isinstance(default, bool):
        if low in ("on", "true", "yes", "1"):
            return True
        if low in ("off", "false", "no", "0"):
            return False
        raise sdk.Failed("this setting is on or off", "invalid_argument")
    try:
        if isinstance(default, int):
            return int(text)
        if isinstance(default, float):
            return float(text)
        if isinstance(default, (dict, list)) or default is None:
            return json.loads(text)
    except ValueError:
        if default is None:
            return text
        kind = "a whole number" if isinstance(default, int) else "a number" if isinstance(default, float) else "JSON"
        raise sdk.Failed(f"this setting takes {kind}, like {_as_text(default)}", "invalid_argument") from None
    return text


def permissions(console, sdk, conversation, args):
    """/permissions lists the standing answers; /permissions remove <number> takes one back."""
    table = sdk.config.read("kernel.standing") or {}
    held = []                                            # (key, entry, line shown), in a stable order
    for key in sorted(table):
        words = STANDING_WORDS.get(key, f"use {key}:")
        for kind, verb in (("allow", "always allow"), ("deny", "always deny")):
            for entry in table[key].get(kind) or []:
                what = "anything" if entry == "*" else entry
                held.append((key, entry, f"{verb}: {words} {what}"))
    what, _, number = args.partition(" ")
    if what == "remove":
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
