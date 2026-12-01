"""Git checkpoints of the workspace: one commit per turn, a revert to any node, a history.

A hook member at the point TurnEnded runs `git add -A` and `git commit` after
every turn (no change, no commit) and records node -> sha in vcs_commits.
`revert(node)` checks the files out as they were at (or just before) a node and
commits that as a new checkpoint, so a revert is itself undoable; hand edits
found at that moment are committed first as "your edits". Nothing is ever
reset hard or cleaned; untracked files are left alone. `revert(node, paths=...)`
puts back only those files (what the undone turns changed, from the files
plugin): the rest of the workspace, other conversations' work and the
person's own edits stay as they are. A file those turns made is removed only
when a checkpoint holds it, so it can always be got back.

Where the repository lives. The design asked for a git dir under the data
folder; when this was written the kernel asked about every command naming
anything there, with no "always" answer on offer. (It now keeps only its own
records, logs and installed plugins that way, so the repository could move
there.) The git dir is a hidden folder inside the
workspace, `<workspace>/.secondbrain/vcs.git`, excluded from its own
tracking; it is not a `.git`, so the person's folder does not become a
repository and a repository of their own there is untouched. Every git call
runs with that folder as cwd and plain argv (`git add -A`, `git commit -m
...`, `git checkout <sha> -- :/`), so "git add", "git commit" and "git
checkout" are each asked once and can be always-allowed; `git status`,
`git rev-parse` and `git log` are free.
"""

import posixpath
import re
import time

from kernel import Plugin, capability, policy

from . import repo

TABLE = """
CREATE TABLE IF NOT EXISTS vcs_commits (
    sha TEXT PRIMARY KEY,
    node TEXT,
    conversation TEXT,
    message TEXT,
    at REAL
);
CREATE INDEX IF NOT EXISTS vcs_commits_at ON vcs_commits (at);
"""
DROP = "DROP INDEX IF EXISTS vcs_commits_at; DROP TABLE IF EXISTS vcs_commits"

TURNS_SQL = """
WITH RECURSIVE up(id, parent, kind) AS (
    SELECT id, parent, kind FROM conversations_nodes WHERE id = ?
    UNION ALL
    SELECT n.id, n.parent, n.kind FROM conversations_nodes n JOIN up ON n.id = up.parent
)
SELECT COUNT(*) AS turns FROM up WHERE kind = 'TurnBegan'
"""
LEGACY = re.compile(r"^(turn|revert to) (n-[a-z0-9]+)$")     # messages from before they were readable


class Vcs(Plugin):
    name = "vcs"
    description = "Git checkpoints of the workspace: a commit after every turn, revert to any node, history."
    requires = ["db", "conversations"]
    settings = {
        "exclude": {"type": "array", "items": {"type": "string"}, "default": ["temp/", ".venv/", "venv/", "node_modules/", "__pycache__/", "*.sqlite",
                                "*.sqlite3", "*.db"],
                    "description": "Git exclude patterns for the workspace, besides files bigger than big_file_mb."},
        "big_file_mb": {"type": "integer", "default": 20,
                        "description": "Files bigger than this (in MB) when the repository is made are excluded."},
    }

    def on_install(self, sdk):
        sdk.db.define(TABLE)
        self._ensure_repo(sdk)

    def on_uninstall(self, sdk):
        sdk.db.define(DROP)

    # --- the hook ----------------------------------------------------------------------------

    @capability("vcs", kind="hook", points=["TurnEnded"], order=900, label="commit the workspace after a turn")
    def checkpoint(self, sdk, event: dict) -> dict | None:
        """Commit every change in the workspace as the turn's checkpoint.

        Runs at the hook point TurnEnded. With nothing changed, no commit is made.

        The commit message is "<conversation title>, turn <n>", n counting the turns on the
        conversation's path (1 for its first).

        Args:
            event: The hook event: {point, conversation, node, phase}; node is the TurnEnded node.

        Returns:
            {node, sha, message} for the commit made, or None when there was nothing to commit.
        """
        node = (event or {}).get("node") or {}
        node_id = node.get("id")
        conversation = (event or {}).get("conversation") or node.get("conversation")
        if not node_id:
            return None
        try:
            return self._commit(sdk, self._describe(sdk, node_id, conversation), node_id, conversation)
        except sdk.Denied as exc:
            # A helper's or a scheduled turn runs in lockdown, with nobody to ask: it checkpoints only
            # once the person has always-allowed git add and git commit. Until then it is skipped
            # quietly, and the next checkpoint of the person's own turn takes in what it changed.
            if exc.code not in ("lockdown", "unattended"):
                raise
            sdk.log.debug(f"vcs: no checkpoint for this turn: {exc}")
            return None

    # --- the capability ------------------------------------------------------------------------

    @capability("vcs", label="revert the workspace to a node")
    def revert(self, sdk, node: str, conversation: str | None = None, paths: list | None = None) -> dict:
        """Put the workspace's files back as they were at a node of a conversation: all of them, or some.

        Uses the checkpoint made at that node, or the last one made before it.
        Uncommitted edits are committed first as "your edits"; then the files
        are checked out and committed as "back to <title>, turn <n>", so the revert is
        itself a checkpoint that can be reverted. Files added since the node
        are left in place (nothing is deleted that git does not know), and
        excluded files are never touched.

        Args:
            node: The id of the node to go back to.
            conversation: The conversation whose title the message uses; the node's own by default.
            paths: Only these files (absolute paths, as files.list gives them); None for the whole
                workspace. A file that did not exist at the checkpoint is removed if a checkpoint
                holds it now; one outside the workspace, or never checkpointed, is left in place.

        Returns:
            {node, sha: the checkpoint restored, saved: the "your edits" commit's sha or None,
            commit: the new commit's sha, or None when the files already matched,
            message: "back to <title>, turn <n>", restored, removed, left: the paths put back,
            removed and left in place (with paths; empty without)}.
        """
        target = self._checkpoint_for(sdk, node)
        saved = self._commit(sdk, "your edits", None, None)
        restored, removed, left = [], [], []
        if paths is None:
            self._git(sdk, "checkout", "-q", target["sha"], "--", ":/")
        for path in paths or []:
            rel = self._inside(sdk, path)
            if rel and set(rel) & set("*?[\\"):                    # git would match it as a pattern: other files too
                rel = None
            then = rel and self._kind(sdk, target["sha"], rel)
            if then:                                                # ":/": from the top (git runs in its own folder);
                self._git(sdk, "checkout", "-q", target["sha"], "--", f":/{rel}")   # parentheses would ask every time
                restored.append(path)
            elif rel and self._kind(sdk, "HEAD", rel) == "blob":     # made since, and a checkpoint keeps it
                sdk.fs.delete(path)
                removed.append(path)
            elif not rel or sdk.fs.exists(path):                     # outside, a folder, or never checkpointed
                left.append(path)
        message = "back to " + self._describe(sdk, node, conversation)
        made = self._commit(sdk, message, node, conversation or target.get("conversation"))
        return {"node": node, "sha": target["sha"], "saved": saved and saved["sha"],
                "commit": made and made["sha"], "message": message,
                "restored": restored, "removed": removed, "left": left}

    # --- what the model sees -------------------------------------------------------------------

    @capability("vcs", kind="tool", label="list the workspace checkpoints",
                prompt="Every turn ends with a checkpoint of the workspace's files. If you broke something, "
                       "checkpoints lists them and restore_checkpoint puts the files back (the person is asked).")
    def checkpoints(self, sdk, limit: int = 10) -> str:
        """List the workspace's checkpoints, newest first: one is made after every turn that changed files.

        Use it to find the state to go back to when a change went wrong; then restore_checkpoint.

        Args:
            limit: How many to list, newest first (at most 50).
        """
        rows = self.history(sdk, max(1, min(int(limit), 50)))
        if not rows:
            return "No checkpoints yet: one is made after each turn that changes the workspace."
        now = time.time()
        return "\n".join(f"{i}. {r['message']}  ({_ago(now - float(r['at']))})" for i, r in enumerate(rows, 1))

    @capability("vcs", kind="tool", label="put the workspace files back to a checkpoint")
    def restore_checkpoint(self, sdk, number: int) -> str:
        """Put the workspace's files back as they were at a checkpoint from the checkpoints list.

        Files you or the person changed since are saved first as their own checkpoint, so this can be
        undone too. Files added since are left in place. The person is asked before anything changes.

        Args:
            number: The checkpoint's number in the list checkpoints gave (1 = the newest).
        """
        rows = self.history(sdk, 50)
        n = int(number)
        if not 1 <= n <= len(rows):
            raise sdk.Failed(f"there is no checkpoint {n}; checkpoints lists {len(rows)}", "not_found")
        row = rows[n - 1]
        self._ensure_repo(sdk)
        self._commit(sdk, "your edits", None, None)
        self._git(sdk, "checkout", "-q", row["sha"], "--", ":/")
        self._commit(sdk, "back to " + row["message"], row.get("node"), row.get("conversation"))
        return f"The workspace's files are back as they were at: {row['message']}."

    @policy("vcs.restore_checkpoint")
    def restore_policy(self, sdk, request):
        """Putting files back changes the person's workspace: always ask."""
        return sdk.ask("Put the workspace's files back to a checkpoint",
                       f"checkpoint {request['args'].get('number')} from the list; files changed since are saved first")

    @capability("vcs", label="list the workspace checkpoints")
    def history(self, sdk, limit: int = 20) -> list:
        """The checkpoints made so far, newest first.

        Args:
            limit: At most this many.

        Returns:
            [{sha, node, conversation, message, at}], newest first; message is readable:
            "<title>, turn <n>", "back to <title>, turn <n>" or "your edits".
        """
        limit = max(1, min(int(limit), 500))
        rows = sdk.db.query("SELECT sha, node, conversation, message, at FROM vcs_commits ORDER BY at DESC LIMIT ?",
                            [limit])
        for row in rows:                                # older checkpoints were named by node id
            old = LEGACY.match(row.get("message") or "")
            if old:
                told = self._describe(sdk, old.group(2), row.get("conversation"))
                row["message"] = told if old.group(1) == "turn" else "back to " + told
        return rows

    @capability("vcs", label="show where the checkpoints are kept")
    def status(self, sdk) -> dict:
        """Where the repository is and whether the workspace has uncommitted changes.

        Returns:
            {repository, workspace, dirty: bool, changes: the changed paths (git status --porcelain lines)}.
        """
        self._ensure_repo(sdk)
        lines = self._changes(sdk)
        return {"repository": self._gitdir(sdk), "workspace": sdk.paths.get("workspace"),
                "dirty": bool(lines), "changes": lines}

    # --- inside --------------------------------------------------------------------------------

    def _describe(self, sdk, node, conversation=None):
        """'<conversation title>, turn <n>' for a node: n counts the TurnBegan nodes from the root to it."""
        if not conversation:
            found = sdk.db.query("SELECT conversation FROM conversations_nodes WHERE id = ?", [node], max_rows=1)
            conversation = found[0]["conversation"] if found else None
        title = "a conversation"
        try:
            title = next((r["title"] for r in sdk.conversations.list() if r["conversation"] == conversation), title)
        except sdk.Failed:
            pass
        rows = sdk.db.query(TURNS_SQL, [node], max_rows=1)
        turns = rows[0]["turns"] if rows else 0
        return f"{title}, turn {turns}" if turns else f"{title}, before its first turn"

    def _gitdir(self, sdk):
        workspace = sdk.paths.get("workspace")
        sep = "\\" if "\\" in workspace else "/"                  # shown to people: one separator on Windows
        return sep.join((workspace.rstrip(sep), repo.FOLDER, repo.NAME))

    def _ensure_repo(self, sdk):
        gitdir = self._gitdir(sdk)
        if sdk.fs.exists(posixpath.join(gitdir, "HEAD")):
            return gitdir
        patterns = list(sdk.config.read("exclude") or [])
        limit_mb = sdk.config.read("big_file_mb") or 20
        big = repo.big_files(sdk, sdk.paths.get("workspace"), float(limit_mb) * 1024 * 1024)
        repo.make(sdk, gitdir, sdk.paths.get("workspace"), patterns + big)
        sdk.log.info(f"vcs: made the checkpoint repository at {gitdir}")
        return gitdir

    def _inside(self, sdk, path):
        """A path as the repository names it (relative to the workspace, with /), or None outside it."""
        workspace = str(sdk.paths.get("workspace")).replace("\\", "/").rstrip("/")
        path = str(path).replace("\\", "/")
        fold = sdk.paths.get("platform") in ("win32", "darwin")         # their disks ignore case
        head, rest = path[:len(workspace)], path[len(workspace):]
        same = head.lower() == workspace.lower() if fold else head == workspace
        return rest[1:] if same and rest[:1] == "/" and rest[1:] else None

    def _kind(self, sdk, sha, rel):
        """"blob" or "tree" for what a commit holds at a path, or None for nothing."""
        result = self._git(sdk, "cat-file", "-t", f"{sha}:{rel}", ok=(0, 1, 128))
        return (result["stdout"].strip() or None) if result["code"] == 0 else None

    def _git(self, sdk, *args, ok=(0,)):
        result = sdk.proc.run(["git", *args], cwd=self._ensure_repo(sdk))
        if result["code"] not in ok:
            detail = (result["stderr"] or result["stdout"] or "").strip()
            raise sdk.Failed(f"git {args[0]} failed (exit {result['code']}): {detail}", "failed")
        return result

    def _changes(self, sdk):
        out = self._git(sdk, "status", "--porcelain")["stdout"]
        return [line for line in out.splitlines() if line.strip()]

    def _commit(self, sdk, message, node, conversation):
        """add -A and commit with the message if anything changed; the row recorded, or None."""
        if not self._changes(sdk):
            return None
        self._git(sdk, "add", "-A")
        result = self._git(sdk, "commit", "-q", "-m", message, ok=(0, 1))
        if result["code"] == 1:                        # only excluded or unchanged paths: nothing staged
            return None
        sha = self._git(sdk, "rev-parse", "HEAD")["stdout"].strip()
        row = {"sha": sha, "node": node, "conversation": conversation, "message": message, "at": time.time()}
        sdk.db.write("INSERT OR REPLACE INTO vcs_commits (sha, node, conversation, message, at) VALUES (?, ?, ?, ?, ?)",
                     [sha, node, conversation, message, row["at"]])
        return row

    def _checkpoint_for(self, sdk, node):
        """The checkpoint row made at this node, or the latest one made before it."""
        rows = sdk.db.query("SELECT sha, node, conversation, message, at FROM vcs_commits WHERE node = ? "
                            "ORDER BY at DESC LIMIT 1", [node])
        if rows:
            return rows[0]
        found = sdk.db.query("SELECT at FROM conversations_nodes WHERE id = ?", [node])
        if not found:
            raise sdk.Failed(f"no node {node!r}", "not_found")
        rows = sdk.db.query("SELECT sha, node, conversation, message, at FROM vcs_commits WHERE at <= ? "
                            "ORDER BY at DESC LIMIT 1", [found[0]["at"]])
        if not rows:
            raise sdk.Failed(f"no checkpoint at or before node {node!r}", "not_found")
        return rows[0]


def _ago(seconds):
    """'just now', '5 minutes ago', '3 hours ago', '2 days ago'."""
    s = max(0, int(seconds))
    for size, word in ((86400, "day"), (3600, "hour"), (60, "minute")):
        if s >= size:
            n = s // size
            return f"{n} {word}{'s' if n != 1 else ''} ago"
    return "just now"
