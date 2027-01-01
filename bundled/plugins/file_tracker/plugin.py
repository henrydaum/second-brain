"""File tracker: which files each turn of a conversation changed, heard after the fact (@observe).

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
file made from one changed, and a folder from a file. Left out on purpose: a plugin's
bookkeeping (the agent's spill files, and what a plugin writes in its own storage folder,
such as the backup a turn's end starts), and anything inside .git or .secondbrain.

Files a tool showed the model are listed too, as "viewed": what read_file read, and any
tool's attachments (images, a saved web page). So are files a message only names (the
agent's answer or the person's words: `inline code`, @path, or a word with a slash or an
extension, a Markdown link's target, when such a file exists), as "mentioned", for a search
of past chats; the chat page leaves those out. A mention in the person's words belongs to
that message (its node id stands for the turn).
"""

import re
import time

from kernel import Plugin, capability, observe

HIDDEN = {".git", ".secondbrain"}       # folders whose files are machinery, never the agent's work
NAMED = 40                              # at most this many path-like words of one message are looked up
CODE = re.compile(r"`([^`\r\n]{1,300})`")                     # `inline code`
AT = re.compile(r"(?<![\w@])@([^\s`'\"<>|]{1,300})")          # @path
LINK = re.compile(r"\]\(([^()\s]{1,300})\)")                  # [text](path), a Markdown link
EDGES = "()[]{}<>,;:!?\"'*"                                  # what clings to a bare word in prose
PAGE = 500                              # rows db.query hands back at most

SCHEMA = """
CREATE TABLE IF NOT EXISTS file_tracker_changes (
    turn TEXT NOT NULL, call TEXT NOT NULL DEFAULT '', conversation TEXT NOT NULL, path TEXT NOT NULL,
    change TEXT NOT NULL, via TEXT NOT NULL, at REAL NOT NULL);
CREATE INDEX IF NOT EXISTS file_tracker_changes_by_turn ON file_tracker_changes (turn)
"""


class FileTracker(Plugin):
    name = "file_tracker"
    description = "Which files each turn of a conversation changed: listed per conversation and per message."
    requires = ["db", "conversations"]

    def on_uninstall(self, sdk):
        sdk.db.define("DROP INDEX IF EXISTS file_tracker_changes_by_turn; DROP TABLE IF EXISTS file_tracker_changes")

    def on_load(self, sdk):
        sdk.db.define(SCHEMA)
        self._storage = _plain(sdk.paths.get("data")).rstrip("/") + "/storage/"     # a folder in it per plugin
        self._read = {}                                # (conversation, only its own part) -> (its head, _nodes' answer)

    # --- hearing ---------------------------------------------------------------------------

    @observe("kinds.call")
    def viewed(self, sdk, event):
        """Write down the files a tool inside a turn showed the model: read_file's, and any tool's attachments."""
        tags, args, result = event["context"], event["args"], event["result"]
        if not event["ok"] or args.get("kind") != "tool" or not tags.get("turn") or not tags.get("conversation"):
            return
        paths = result.get("attachments") if isinstance(result, dict) else None
        paths = [p for p in paths if isinstance(p, str) and p] if isinstance(paths, list) else []
        if not paths and args.get("name") == "tools.read_file":
            try:
                paths = [sdk.fs.stat(str((args.get("args") or {}).get("path") or ""))["path"]]
            except (sdk.Failed, sdk.Denied):
                return
        for path in paths:
            if not HIDDEN & set(re.split(r"[\\/]", path)):
                sdk.db.write("INSERT INTO file_tracker_changes (turn, call, conversation, path, change, via, at) "
                             "VALUES (?, ?, ?, ?, 'viewed', '', ?)",
                             [str(tags["turn"]), str(tags.get("call") or ""), str(tags["conversation"]), path, time.time()])

    @observe("fs.write", "fs.move", "fs.delete", "proc.run")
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
        own = self._storage + event["caller"]["name"].lower() + "/"    # the caller's own storage: a backup, a record
        for path, change in changes:
            if HIDDEN & set(re.split(r"[\\/]", path)) or _plain(path).startswith(own):
                continue
            sdk.db.write("INSERT INTO file_tracker_changes (turn, call, conversation, path, change, via, at) "
                         "VALUES (?, ?, ?, ?, ?, ?, ?)",
                         [str(tags["turn"]), str(tags.get("call") or ""), str(tags["conversation"]), path, change,
                          via, time.time()])

    @capability("file_tracker", kind="hook", points=["ModelSaid", "UserSaid"], order=800, label="note the files a message names")
    def mentioned(self, sdk, event: dict) -> None:
        """A message (the agent's answer, the person's words) was appended: note the files it names that exist."""
        node, conversation = event.get("node") or {}, event.get("conversation")
        body = node.get("body") or {}
        if not conversation or body.get("hook") or not isinstance(body.get("text"), str):
            return
        turn = node.get("turn") or node.get("id")
        for path in self._named(sdk, body["text"]):
            sdk.db.write("INSERT INTO file_tracker_changes (turn, call, conversation, path, change, via, at) "
                         "VALUES (?, '', ?, ?, 'mentioned', 'text', ?)", [turn, conversation, path, time.time()])

    def _named(self, sdk, text):
        """The files a text names that exist, as full paths, each once, in the order named."""
        words = CODE.findall(text) + AT.findall(text) + LINK.findall(text)
        words += [w.strip(EDGES).rstrip(".") for w in LINK.sub("]", CODE.sub(" ", text)).split()
                  if ("/" in w or "\\" in w or re.search(r"\w\.[A-Za-z0-9]{1,8}\W*$", w)) and "://" not in w]
        found, seen = [], set()
        for word in words[:NAMED]:
            word = word.strip()
            if not word or word in seen or "://" in word or len(word) > 300:
                continue
            seen.add(word)
            try:
                st = sdk.fs.stat(word)
            except (sdk.Failed, sdk.Denied):
                continue
            path = st.get("path") or word
            if st.get("is_dir") or path in found or HIDDEN & set(re.split(r"[\\/]", path)):
                continue
            found.append(path)
        return found

    # --- reading ---------------------------------------------------------------------------

    @capability("file_tracker", label="list the files a conversation changed")
    def list(self, sdk, conversation: str, turn: str = "", after: str = "", turns: list | None = None) -> list:
        """The files a conversation's turns changed, viewed or named, one entry per file, in the order first seen.

        Its turns are the ones on its path now: a fork's include its parent's earlier turns, and an
        undone turn's are gone. Its helpers' (subagents') files are included.

        Args:
            conversation: The conversation's id.
            turn: Only this turn's files (the id of its TurnBegan node); "" for the whole conversation.
            after: Only the turns after this node on the path: what going back to it would undo.
            turns: Only these turns (TurnBegan ids, and UserSaid ids for the person's words), without reading
                the conversation: not their helpers' files. Quick, for a page that shows a few turns of a long chat.

        Returns:
            [{path, change, via, viewed, mentioned, turns, calls, at}]: change is the last thing that
            happened to it, "changed" or "deleted", or "viewed" for a file a tool only showed the model
            (read_file, an attachment), or "mentioned" for one a message only named; via is "command" when
            only a command line is known to have changed it (a weaker claim than a write), "fs" for a
            write, "" otherwise; viewed and mentioned say a tool showed it, a message named it;
            turns and calls are the TurnBegan (or, for the person's words, UserSaid) and ToolCalled
            node ids that touched it, oldest first; at is when it last changed (or was viewed or named).
        """
        if turns is not None:
            return _merged(self._rows(sdk, [str(t) for t in turns if t]))
        turns = self._turns(sdk, conversation, set(), after)
        if turn:
            turns = [t for t in turns if t == turn]
        return _merged(self._rows(sdk, turns))

    def _turns(self, sdk, conversation, seen, after=""):
        """The ids of the turns on the path (after the node 'after', if given), a helper's after the turn that
        spawned it; the person's words (UserSaid) count as turns of their own, for the files they name."""
        nodes = self._nodes(sdk, conversation, after, helper=bool(seen))
        seen.add(conversation)
        out = []
        for id, child in nodes:
            if not child:
                out.append(id)
            elif child not in seen:
                try:
                    out += self._turns(sdk, child, seen)
                except sdk.Failed:                              # the helper's conversation is gone
                    pass
        return out

    def _nodes(self, sdk, conversation, after, helper):
        """[(id, the helper it started, or "" for a turn)] on the path: a forked helper's from where it was forked, as its
        parent has the turns before. Kept until the conversation goes on: a chat may have hundreds of helpers."""
        info = sdk.conversations.info(conversation)
        kept = self._read.get((conversation, helper))
        if after or not kept or kept[0] != info["head"]:
            since = after or (info["forked_at"] if helper else "")
            nodes = sdk.conversations.read(conversation, folded=False, since=since, kinds=["UserSaid", "TurnBegan", "SubagentSpawned"])
            kept = info["head"], [(n["id"], n["body"]["child"] if n["kind"] == "SubagentSpawned" else "") for n in nodes
                                  if n["id"] != since and not n["body"].get("hook")]
            if not after:
                self._read[(conversation, helper)] = kept
        return kept[1]

    def _rows(self, sdk, turns):
        """Every row of these turns, in the order they were written."""
        rows = []
        for i in range(0, len(turns), 400):               # SQLite takes so many parameters at once
            part, after = turns[i:i + 400], 0
            while True:                                   # db.query answers at most PAGE rows
                got = sdk.db.query(f"SELECT rowid, turn, call, path, change, via, at FROM file_tracker_changes WHERE turn IN "
                                   f"({', '.join('?' * len(part))}) AND rowid > ? ORDER BY rowid LIMIT {PAGE}",
                                   params=[*part, after], max_rows=PAGE)
                rows += got
                if len(got) < PAGE:
                    break
                after = got[-1]["rowid"]
        return sorted(rows, key=lambda r: r["rowid"])

def _plain(path):
    """A path to compare: forward slashes, lower case."""
    return str(path).replace("\\", "/").lower()


def _merged(rows):
    """One entry per path, in the order first seen; the last change wins, a file only viewed says "viewed",
    and one only named says "mentioned"."""
    out = {}
    for r in sorted(rows, key=lambda r: r["at"]):
        e = out.setdefault(r["path"], {"path": r["path"], "change": "", "via": "", "viewed": False, "mentioned": False,
                                       "turns": [], "calls": [], "at": 0})
        if r["change"] == "mentioned":
            e["mentioned"], e["change"] = True, e["change"] or "mentioned"
        elif r["change"] == "viewed":
            e["viewed"] = True
            e["change"] = "viewed" if e["change"] in ("", "mentioned") else e["change"]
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
