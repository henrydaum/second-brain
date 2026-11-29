"""Files: which files each turn of a conversation changed, heard after the fact (@observe).

Every fs write, move and delete made inside one of the agent's turns (the scope's 'turn'
tag) is one row: the turn, the tool call, the path and what happened to it. So is every
file a command named and changed (proc.run's 'changed': kernel/commands.py looks at the
files a command line names before and after it runs). A conversation's files are the rows
of the turns on its path: a fork shares its parent's earlier turns, and a turn that was
undone drops out, as it does from the transcript. A helper's (subagent's) files count for
the conversation that spawned it too.

A record of what happened, not a promise. Not seen: files a command changed without
naming them (npm install, make), a line with a redirection or $(...), what a library
inside run_python writes without sdk.fs, a program started in the background, the
person's own calls outside a turn. Misread: a file something else changed while a
command that names it ran (a server's log) counts as the command's. Not told apart: a
file made from one changed, and a folder from a file. Left out on purpose: the agent's
own bookkeeping, and anything inside .git or .secondbrain.

Files a tool showed (a ToolAnswered's attachments) are listed too, as "shown", so one list is a
whole files drawer.

Command: /files lists the current conversation's files, by the message that led to them.
"""

import re
import time

from kernel import Plugin, capability, observe

HIDDEN = {".git", ".secondbrain"}       # folders whose files are machinery, never the agent's work
LABEL = 50                              # characters of a message shown above its files
PAGE = 500                              # rows db.query hands back at most

SCHEMA = """
CREATE TABLE IF NOT EXISTS files_changes (
    turn TEXT NOT NULL, call TEXT NOT NULL DEFAULT '', conversation TEXT NOT NULL, path TEXT NOT NULL,
    change TEXT NOT NULL, via TEXT NOT NULL, at REAL NOT NULL);
CREATE INDEX IF NOT EXISTS files_changes_by_turn ON files_changes (turn)
"""


class Files(Plugin):
    name = "files"
    description = "Which files each turn of a conversation changed: listed per conversation and per message."
    requires = ["db", "conversations"]

    def on_uninstall(self, sdk):
        sdk.db.define("DROP INDEX IF EXISTS files_changes_by_turn; DROP TABLE IF EXISTS files_changes")

    def on_load(self, sdk):
        sdk.db.define(SCHEMA)

    # --- hearing ---------------------------------------------------------------------------

    @observe("fs.write", "fs.write_bytes", "fs.move", "fs.delete", "proc.run")
    def heard(self, sdk, event):
        """Write down what a call inside a turn did to which files."""
        tags = event["context"]
        if not event["ok"] or not tags.get("turn") or not tags.get("conversation") \
                or event["caller"]["name"] == "agent":           # its spill files: bookkeeping, not work
            return
        if event["missed"]:
            sdk.log.warning(f"{event['missed']} file changes went by unheard; the list may miss some")
        result, method = event["result"] if isinstance(event["result"], dict) else {}, event["observed"]
        if method == "proc.run":
            changes = [(c["path"], c["change"]) for c in result.get("changed") or []]
        elif method == "fs.move":
            changes = [(result["dst"], "changed")] + ([] if event["args"].get("copy") else [(result["src"], "deleted")])
        else:
            changes = [(result["path"], "deleted" if method == "fs.delete" else "changed")]
        via = "command" if method == "proc.run" else "fs"
        for path, change in changes:
            if HIDDEN & set(re.split(r"[\\/]", path)):
                continue
            sdk.db.write("INSERT INTO files_changes (turn, call, conversation, path, change, via, at) "
                         "VALUES (?, ?, ?, ?, ?, ?, ?)",
                         [str(tags["turn"]), str(tags.get("call") or ""), str(tags["conversation"]), path, change,
                          via, time.time()])

    # --- reading ---------------------------------------------------------------------------

    @capability("files", label="list the files a conversation changed")
    def list(self, sdk, conversation: str, turn: str = "", after: str = "") -> list:
        """The files a conversation's turns changed or showed, one entry per file, in the order first seen.

        Its turns are the ones on its path now: a fork's include its parent's earlier turns, and an
        undone turn's are gone. Its helpers' (subagents') files are included.

        Args:
            conversation: The conversation's id.
            turn: Only this turn's files (the id of its TurnBegan node); "" for the whole conversation.
            after: Only the turns after this node on the path: what going back to it would undo.

        Returns:
            [{path, change, via, shown, turns, calls, at}]: change is the last thing that happened to
            it, "changed" or "deleted", or "shown" for a file a tool only showed (an attachment);
            via is "command" when only a command line is known to have changed it (a weaker claim
            than a write), "fs" for a write, "" for a file only shown; shown says a tool showed it;
            turns and calls are the TurnBegan and ToolCalled node ids that touched it, oldest
            first; at is when it last changed (or was shown).
        """
        turns = self._turns(sdk, conversation, set(), after)
        if turn:
            turns = [t for t in turns if t["turn"] == turn]
        return _merged(self._rows(sdk, [t["turn"] for t in turns]) + [s for t in turns for s in t["shown"]])

    def _turns(self, sdk, conversation, seen, after=""):
        """[{turn, words, shown}] for the turns on the path (after the node 'after', if given), a helper's
        after the turn that spawned it: words are the person's that began it, shown the files its tools
        showed (as rows like the table's)."""
        seen.add(conversation)
        temp = str(sdk.paths.get("temp"))
        out, words, calls, current, started = [], "", {}, None, not after
        for node in sdk.conversations.read(conversation, folded=False):
            kind, body = node["kind"], node["body"]
            if not started:
                started = node["id"] == after
                continue
            if kind == "UserSaid":
                words = str(body.get("text") or "")
            elif kind == "TurnBegan":
                current = None
                if node["id"] not in seen:                      # a forked helper shares its parent's earlier turns
                    seen.add(node["id"])
                    current = {"turn": node["id"], "words": words, "shown": []}
                    out.append(current)
            elif kind == "ToolCalled":
                calls[body.get("call_id")] = node["id"]
            elif kind == "ToolAnswered" and current is not None:
                for path in body.get("attachments") or []:      # what a tool showed; not the agent's spill files
                    if isinstance(path, str) and path and not path.startswith(temp):
                        current["shown"].append({"turn": current["turn"], "call": calls.get(body.get("call_id"), ""),
                                                 "path": path, "change": "shown", "via": "", "at": node["at"]})
            elif kind == "SubagentSpawned" and body.get("child") not in seen:
                try:
                    out += self._turns(sdk, body["child"], seen)
                except sdk.Failed:                              # the helper's conversation is gone
                    pass
        return out

    def _rows(self, sdk, turns):
        """Every row of these turns, in the order they were written."""
        rows = []
        for i in range(0, len(turns), 400):               # SQLite takes so many parameters at once
            part, after = turns[i:i + 400], 0
            while True:                                   # db.query answers at most PAGE rows
                got = sdk.db.query(f"SELECT rowid, turn, call, path, change, via, at FROM files_changes WHERE turn IN "
                                   f"({', '.join('?' * len(part))}) AND rowid > ? ORDER BY rowid LIMIT {PAGE}",
                                   params=[*part, after], max_rows=PAGE)
                rows += got
                if len(got) < PAGE:
                    break
                after = got[-1]["rowid"]
        return sorted(rows, key=lambda r: r["rowid"])

    # --- the command -----------------------------------------------------------------------

    @capability("files", kind="command", show_to_model=False)
    def files(self, sdk, conversation, args):
        """The files this conversation changed or showed you, under the message that led to them."""
        if not conversation:
            return "No conversation is open."
        turns = self._turns(sdk, conversation, set())
        by_turn = {t["turn"]: list(t["shown"]) for t in turns}
        for row in self._rows(sdk, [t["turn"] for t in turns]):
            by_turn[row["turn"]].append(row)
        workspace = str(sdk.paths.get("workspace")).rstrip("\\/")
        lines, changed, shown = [], set(), set()
        for t in turns:
            if not by_turn[t["turn"]]:
                continue
            words = " ".join(t["words"].split()) or "(no message)"
            lines.append(f'"{words[:LABEL - 3] + "..." if len(words) > LABEL else words}"')
            for entry in _merged(by_turn[t["turn"]]):
                (shown if entry["change"] == "shown" else changed).add(entry["path"])
                path = entry["path"]
                if path.startswith(workspace) and path[len(workspace):len(workspace) + 1] in "\\/":
                    path = path[len(workspace) + 1:]
                note = "  (by a command)" if entry["via"] == "command" else ""
                lines.append(f"  {entry['change']:<8} {path}{note}")
        if not lines:
            return "No files changed or shown in this conversation yet."
        shown -= changed
        said = [f"{len(changed)} file{'s' if len(changed) != 1 else ''} changed" if changed else "",
                f"{len(shown)} shown" if shown else ""]
        return " and ".join(w for w in said if w) + " in this conversation:\n" + "\n".join(lines)


def _merged(rows):
    """One entry per path, in the order first seen; the last change wins, and a file only shown says "shown"."""
    out = {}
    for r in sorted(rows, key=lambda r: r["at"]):
        e = out.setdefault(r["path"], {"path": r["path"], "change": "", "via": "", "shown": False, "turns": [],
                                       "calls": [], "at": 0})
        if r["change"] == "shown":
            e["shown"], e["change"] = True, e["change"] or "shown"
        else:
            e["change"] = r["change"]
            e["via"] = "fs" if "fs" in (e["via"], r["via"]) else "command"
        e["at"] = r["at"]
        if r["turn"] not in e["turns"]:
            e["turns"].append(r["turn"])
        if r["call"] and r["call"] not in e["calls"]:
            e["calls"].append(r["call"])
    for gone in [e for e in out.values() if e["change"] == "deleted"]:      # a folder deleted: what was in it too
        for e in out.values():
            inside = e["path"].startswith(gone["path"]) and e["path"][len(gone["path"]):][:1] in ("/", "\\")
            if inside and e["at"] <= gone["at"]:
                e["change"] = "deleted"
    return [*out.values()]
