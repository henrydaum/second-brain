"""The repository on disk: made by hand through sdk.fs, so no command has to name it.

A git repository needs only HEAD, config, objects/ and refs/ to exist; git
makes the rest as it goes. The files are written with sdk.fs (free inside the
workspace), which also spares the install a "git init" question.
"""

import posixpath

FOLDER = ".secondbrain"          # the hidden folder in the workspace that holds the repository
NAME = "vcs.git"

CONFIG = """[core]
\trepositoryformatversion = 0
\tfilemode = {filemode}
\tbare = false
\tautocrlf = false
\tignorecase = {ignorecase}
\tsymlinks = {symlinks}
\tworktree = {worktree}
[user]
\tname = Second Brain
\temail = sb@localhost
"""


def quoted(value):
    """A value as git's config file reads it: quoted, with backslashes and quotes escaped."""
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def make(sdk, gitdir, workspace, excludes):
    """Write a fresh repository at gitdir whose work tree is the workspace.

    Args:
        sdk: The SDK.
        gitdir: Where the repository goes (inside the workspace).
        workspace: The folder it tracks.
        excludes: Patterns for info/exclude; the repository's own folder is added.
    """
    for sub in ("objects", "refs", "info"):
        sdk.fs.mkdir(posixpath.join(gitdir, sub))
    sdk.fs.write(posixpath.join(gitdir, "HEAD"), "ref: refs/heads/main\n")
    platform = sdk.paths.get("platform")      # what "git init" would pick per platform
    windows = platform == "win32"
    sdk.fs.write(posixpath.join(gitdir, "config"), CONFIG.format(
        worktree=quoted(workspace), filemode=str(not windows).lower(), symlinks=str(not windows).lower(),
        ignorecase=str(windows or platform == "darwin").lower()))
    lines = [FOLDER + "/"] + [p for p in excludes if p and p != FOLDER + "/"]
    sdk.fs.write(posixpath.join(gitdir, "info", "exclude"), "\n".join(lines) + "\n")


def big_files(sdk, workspace, limit_bytes):
    """Exclude patterns for the files in the workspace bigger than limit_bytes (a pre-scan).

    Args:
        sdk: The SDK.
        workspace: The folder to scan.
        limit_bytes: Files at least this big are listed.

    Returns:
        A list of patterns, one per big file, as paths relative to the workspace.
    """
    found = []
    try:
        listing = sdk.fs.list(workspace, glob="**/*", recursive=True, files_only=True, details=True, limit=1000)
    except Exception as exc:  # noqa: BLE001 — a scan that fails excludes nothing
        sdk.log.warning(f"vcs: could not scan the workspace for big files: {exc}")
        return found
    root = str(listing.get("root") or workspace).replace("\\", "/").rstrip("/") + "/"   # Windows: "\" paths
    for entry in listing.get("entries", []):
        if not isinstance(entry, dict) or entry.get("size", 0) < limit_bytes:
            continue
        path = str(entry.get("path", "")).replace("\\", "/")
        rel = path[len(root):] if path.startswith(root) else path
        if rel and not rel.startswith(FOLDER + "/"):
            found.append("/" + rel)
    return found
