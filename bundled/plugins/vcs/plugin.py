"""Git checkpoints of the workspace: one commit per turn, a revert to any node, a history.

A hook member at the point TurnEnded runs `git add -A` and `git commit` after
every turn (no change, no commit) and records node -> sha in vcs_commits.
`revert(node)` checks the files out as they were at (or just before) a node and
commits that as a new checkpoint, so a revert is itself undoable; hand edits
found at that moment are committed first as "your edits". Nothing is ever
reset hard or cleaned; untracked files are left alone.

Where the repository lives. The design asked for a git dir under the data
folder, but the floor asks the person about every command that names one of
Second Brain's own files (the data folder included) with no "always" answer
on offer, and a command run from a folder there has every bare word ("-A")
read as a path under it. So the git dir is a hidden folder inside the
workspace, `<workspace>/.secondbrain/vcs.git`, excluded from its own
tracking; it is not a `.git`, so the person's folder does not become a
repository and a repository of their own there is untouched. Every git call
runs with that folder as cwd and plain argv (`git add -A`, `git commit -m
...`, `git checkout <sha> -- :/`), so "git add", "git commit" and "git
checkout" are each asked once and can be always-allowed; `git status`,
`git rev-parse` and `git log` are free.
"""

import posixpath
import time

from secondbrain import Plugin, capability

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


class Vcs(Plugin):
    name = "vcs"
    description = "Git checkpoints of the workspace: a commit after every turn, revert to any node, history."
    requires = ["db", "conversations"]
    settings = {
        "exclude": {"default": ["temp/", ".venv/", "venv/", "node_modules/", "__pycache__/", "*.sqlite",
                                "*.sqlite3", "*.db"],
                    "description": "Git exclude patterns for the workspace, besides files bigger than big_file_mb."},
        "big_file_mb": {"default": 20,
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
        return self._commit(sdk, f"turn {node_id}", node_id, conversation)

    # --- the capability ------------------------------------------------------------------------

    @capability("vcs", label="revert the workspace to a node")
    def revert(self, sdk, node: str) -> dict:
        """Put the workspace's files back as they were at a node of a conversation.

        Uses the checkpoint made at that node, or the last one made before it.
        Uncommitted edits are committed first as "your edits"; then the files
        are checked out and committed as "revert to <node>", so the revert is
        itself a checkpoint that can be reverted. Files added since the node
        are left in place (nothing is deleted that git does not know), and
        excluded files are never touched.

        Args:
            node: The id of the node to go back to.

        Returns:
            {node, sha: the checkpoint restored, saved: the "your edits" commit's sha or None,
            commit: the new commit's sha, or None when the files already matched}.
        """
        target = self._checkpoint_for(sdk, node)
        saved = self._commit(sdk, "your edits", None, None)
        self._git(sdk, "checkout", "-q", target["sha"], "--", ":/")
        made = self._commit(sdk, f"revert to {node}", node, target.get("conversation"))
        return {"node": node, "sha": target["sha"], "saved": saved and saved["sha"],
                "commit": made and made["sha"]}

    @capability("vcs", label="list the workspace checkpoints")
    def history(self, sdk, limit: int = 20) -> list:
        """The checkpoints made so far, newest first.

        Args:
            limit: At most this many.

        Returns:
            [{sha, node, conversation, message, at}], newest first.
        """
        limit = max(1, min(int(limit), 500))
        return sdk.db.query("SELECT sha, node, conversation, message, at FROM vcs_commits ORDER BY at DESC LIMIT ?",
                            [limit])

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

    def _gitdir(self, sdk):
        return posixpath.join(sdk.paths.get("workspace"), repo.FOLDER, repo.NAME)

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
