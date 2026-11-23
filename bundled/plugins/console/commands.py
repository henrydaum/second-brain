"""The basic commands' bodies. Each takes (console, sdk, conversation, args) and returns the text to show.

The members themselves are on the Console class (plugin.py), one line each, so the plugin stays one
class; the work is here. 'args' is the text after the command's name, stripped.
"""

from . import render


def new(console, sdk, conversation, args):
    c = sdk.conversations.create(args)
    console.go_to(sdk, c)
    return f"started {c}" + (f" ({args})" if args else "")


def list_(console, sdk, conversation, args):
    rows = list(reversed(sdk.conversations.list()))
    if not rows:
        return "no conversations"
    return "\n".join(render.conversation_line(r, console.current) for r in rows)


def switch(console, sdk, conversation, args):
    if not args:
        raise sdk.Failed("say which conversation: /switch <id> (/list names them)", "invalid_argument")
    rows = sdk.conversations.list()
    exact = [r for r in rows if r["conversation"] == args]
    found = exact or [r for r in rows if r["conversation"].startswith(args)]
    if not found:
        raise sdk.Failed(f"no conversation {args!r}; /list names them", "not_found")
    if len(found) > 1:
        raise sdk.Failed(f"{args!r} could be {', '.join(r['conversation'] for r in found)}", "invalid_argument")
    row = found[0]
    console.go_to(sdk, row["conversation"])
    return f"now in {row['conversation']}" + (f" ({row['title']})" if row.get("title") else "")


def fork(console, sdk, conversation, args):
    child = sdk.conversations.fork(conversation, args or None)
    console.go_to(sdk, child)
    return f"forked {conversation}" + (f" at {args}" if args else "") + f"; now in {child}"


def undo(console, sdk, conversation, args):
    to = args or _before_last_words(sdk, conversation)
    sdk.conversations.undo(conversation, to)
    out = f"moved {conversation} back to {to}"
    try:
        reverted = sdk.vcs.revert(to)
        out += "; workspace: " + render.one_line(reverted)
    except sdk.Failed as exc:
        if exc.code not in ("not_found", "unavailable"):
            out += f"; the workspace was not reverted: {exc}"
    return out


def _before_last_words(sdk, conversation):
    """The node just before the person's last message: where a plain /undo goes back to."""
    nodes = sdk.conversations.read(conversation)
    for i in range(len(nodes) - 1, -1, -1):
        n = nodes[i]
        if n["kind"] == "UserSaid" and not n["body"].get("hook"):
            if n.get("parent") is None:
                raise sdk.Failed("that is the conversation's first message; there is nothing earlier to go back to "
                                 "(/new starts afresh)", "illegal")
            return n["parent"]
    raise sdk.Failed("nothing you said to undo", "illegal")


def title(console, sdk, conversation, args):
    if not args:
        raise sdk.Failed("give the title: /title <text>", "invalid_argument")
    sdk.conversations.title(conversation, args)
    return f"{conversation} is now '{args}'"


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
        lines.append(f"/{m['method']}{' ' + usage if usage else ''}" + (f"  — {doc[0]}" if doc else ""))
    lines.append("anything else is said to the agent; type while it works and it reads that too")
    return "\n".join(lines)
