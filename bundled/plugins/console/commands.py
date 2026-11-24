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
    sdk.conversations.undo(conversation, to)
    out = "went back to before your last message" if n == 1 else f"went back to before your last {n} messages"
    try:
        reverted = sdk.vcs.revert(to, conversation)
        if isinstance(reverted, dict) and reverted.get("commit"):
            out += "; files: " + (reverted.get("message") or "put back")
        else:
            out += "; files: unchanged"
    except sdk.Failed as exc:
        if exc.code not in ("not_found", "unavailable"):
            out += f"; the files were not put back: {exc}"
    return out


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
    if what == "load" and name.strip():
        p = sdk.plugins.load(name.strip())
        return f"{p['name']}: {p['state']}" + (f"  {p['error']}" if p.get("error") else "")
    lines = []
    for p in sdk.plugins.list():
        why = f"  {p['error']}" if p.get("error") else ""
        notes = f"  [{'; '.join(p['notes'])}]" if p.get("notes") else ""
        lines.append(f"{p['name']:<16} {p['state']:<9}{why}{notes}")
    return "\n".join(lines)


def help_(console, sdk, conversation, args):
    lines = []
    for m in sdk.kinds.list("command"):
        usage = (m.get("meta") or {}).get("usage") or ""
        doc = (m.get("doc") or m.get("label") or "").strip().splitlines()
        lines.append(f"/{m['method']}{' ' + usage if usage else ''}" + (f"  - {doc[0]}" if doc else ""))
    lines.append("anything else is said to the agent; type while it works and it reads that too")
    return "\n".join(lines)
