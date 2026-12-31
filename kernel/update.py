"""Updating Second Brain's own code: the checkout made what its branch is on GitHub.

plan() downloads the new changes and says what an update would do; nothing in the folder changes. apply() makes the
change, and main.py calls it between stopping every plugin and starting again: the kernel and the plugins that ship
with it change together, so neither ever runs beside the other's old code.
"""
from __future__ import annotations

import logging
import os
import subprocess
import time
from dataclasses import dataclass

from kernel import paths
from kernel.sdk import Failed
from kernel.syscalls.proc import _env

logger = logging.getLogger("kernel.update")

LISTED = 8                      # names a question gives of each list; then "and 3 more"


@dataclass(frozen=True)
class Plan:
    commit: str                 # what the checkout becomes
    new: tuple[str, ...]        # the changes it brings, by their first line, the newest first
    unpushed: tuple[str, ...]   # commits made here that GitHub does not have: thrown away
    edited: tuple[str, ...]     # files changed here since the last commit: thrown away
    added: tuple[str, ...]      # files git does not know: deleted (the ones it ignores, such as .venv, stay)

    def __str__(self) -> str:
        """What the person is asked about."""
        lost = [("your edits to", self.edited), ("files that were never committed:", self.added),
                ("commits that are not on GitHub:", self.unpushed)]
        parts = [f"{len(self.new)} new change{'s' * (len(self.new) > 1)}, then a restart.", _list(self.new)]
        if any(names for _, names in lost):
            parts += ["It also throws away, for good, work in Second Brain's own folder:"]
            parts += [f"{what}\n{_list(names)}" for what, names in lost if names]
        return "\n\n".join(parts)


def _list(names: tuple[str, ...]) -> str:
    more = [f"and {len(names) - LISTED} more"] if len(names) > LISTED else []
    return "\n".join(f"  {n}" for n in [*names[:LISTED], *more])


def plan(fetch: bool = True) -> Plan:
    """What an update would do now. Failed, with git's own words, if it can't be told."""
    if fetch:
        _git("fetch", "-q")
    status = _git("status", "--porcelain").splitlines()
    return Plan(_git("rev-parse", "@{u}").strip(), tuple(_git("log", "--format=%s", "HEAD..@{u}").splitlines()),
                tuple(_git("log", "--format=%s", "@{u}..HEAD").splitlines()),
                tuple(s[3:] for s in status if not s.startswith("??")), tuple(s[3:] for s in status if s.startswith("??")))


def apply(commit: str) -> None:
    """Make the checkout exactly this commit. If git can't, the log says why and the old code starts again."""
    for last in (False, False, True):                    # an editor's own git may hold the folder for a moment
        try:
            _git("reset", "-q", "--hard", commit)
            _git("clean", "-fdq")
            return logger.info("updated to %s", commit[:8])
        except Failed as e:
            logger.log(logging.ERROR if last else logging.INFO, "could not update to %s: %s", commit[:8], e)
            time.sleep(0 if last else 1)


def _git(*args: str) -> str:
    try:
        ran = subprocess.run(["git", "-c", "core.quotePath=false", *args], cwd=paths.ROOT_DIR, capture_output=True, encoding="utf-8",
                             errors="replace", stdin=subprocess.DEVNULL, timeout=60, env={**_env(), "GIT_TERMINAL_PROMPT": "0"},
                             creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise Failed(f"Second Brain cannot update itself: git {args[0]} did not run ({e})", "unavailable") from None
    if ran.returncode:
        said = ran.stderr.strip().splitlines() or [f"git {args[0]} ended with code {ran.returncode}"]
        why = next((s for s in said if s.startswith("fatal:")), said[-1])
        raise Failed(f"Second Brain cannot update itself: {why}", "unavailable")
    return ran.stdout
