"""scripts — run a file of SDK code in a fresh process box.

run() waits for the script and returns its value; with wait=False it starts
the script in the background and returns an id at once, which collect() and
stop() take. That is how several scripts run side by side. A background run
keeps the chain of the call that started it, so the security policy judges what
it does exactly as if it ran in the foreground.

The table of background runs is in memory: a restart forgets them.
"""
from __future__ import annotations

import secrets
import threading
import time
from pathlib import Path
from typing import Any

from floor import paths
from floor.syscalls import Caller, resolve_path
from secondbrain import wire
from secondbrain.manifest import ManifestError, read_script
from secondbrain.plugin import capability
from secondbrain.sdk import Failed

MAX_RUNNING = 16                # background scripts one caller may have running at once
KEEP = 64                       # finished background runs remembered until someone collects them
STOP_WAIT = 5.0                 # seconds stop() gives a killed run to clean up after itself


class Scripts:
    name = "scripts"            # every method is free: what a script does is judged call by call as it runs

    def __init__(self) -> None:
        self._runs: dict[str, dict[str, Any]] = {}          # background runs nobody has collected yet
        self._lock = threading.Lock()

    @capability("scripts", label="run a script")
    def run(self, caller: Caller, path: str, /, entry: str = "main", wait: bool = True, **kwargs: Any) -> Any:
        """Run entry(sdk, **kwargs) from the .py script at 'path' (relative paths
        are in the workspace's scripts folder) and return what it returns.
        Everything the script does through its SDK is checked on its own, as part
        of the caller's chain. The script's own 'timeout = ...' line says how long
        it may run (60 s if it has none).

        wait=False starts it in the background and returns {id, script, started}
        at once; pass the id to scripts.collect for the result, or to
        scripts.stop. 'entry' and 'wait' are this method's own words, so a script
        cannot be passed keyword arguments of those names."""
        if not isinstance(wait, bool):
            raise Failed("wait must be True (wait for the result) or False (run in the background)",
                         "invalid_argument")
        target = resolve_path(path, base=paths.WORKSPACE.path / "scripts")
        located = paths.locate(target, resolve=False)
        if target.suffix != ".py" or located is None or located.root != "scripts" or len(located.rel.parts) != 1:
            raise Failed(f"{path}: a script is a .py file directly inside a scripts folder "
                         f"(e.g. {paths.WORKSPACE.path / 'scripts' / 'tidy.py'})", "invalid_argument")
        if not target.is_file():
            raise Failed(f"no script at {target}", "not_found")
        if wait:
            return _run(target, caller, entry, kwargs)
        run = {"id": secrets.token_urlsafe(12), "script": target.name, "owner": caller.key, "state": "running",
               "value": None, "error": None, "kill": None, "ended": threading.Event(), "started": time.time()}
        with self._lock:
            running = sum(1 for r in self._runs.values() if r["owner"] == caller.key and r["state"] == "running")
            if running >= MAX_RUNNING:
                raise Failed(f"you already have {MAX_RUNNING} scripts running in the background; collect some with "
                             "scripts.collect() first, then try again", "busy", True)
            self._runs[run["id"]] = run
        run["thread"] = threading.Thread(target=self._work, args=(run, target, caller, entry, kwargs),
                                         name=f"script-{run['id']}", daemon=True)
        run["thread"].start()
        return {"id": run["id"], "script": run["script"], "started": True}

    @capability("scripts", label="collect a script's results")
    def collect(self, caller: Caller, ids: list[str] | str | None = None, timeout: float | None = None) -> list[dict]:
        """Wait for scripts started with run(wait=False) and return one report
        each: {id, script, state, ok, value, error}. 'state' is "running", "done",
        "failed" or "cancelled"; 'value' is what a done script returned; 'error'
        is {kind, message, code} for one that failed or was cancelled.

        ids=None means every background script of yours not collected yet.
        timeout is how many seconds to wait in all: None waits until each has
        ended (its own timeout bounds that), 0 only looks. One still running
        comes back as "running" and can be collected again; a finished one is
        handed over once and then forgotten."""
        if timeout is not None and (isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout < 0):
            raise Failed("timeout must be None (wait until they end), 0 (only look) or a number of seconds",
                         "invalid_argument")
        if isinstance(ids, str):
            ids = [ids]
        if ids is not None and not (isinstance(ids, list) and all(isinstance(i, str) for i in ids)):
            raise Failed("ids must be a list of the ids scripts.run(..., wait=False) returned, or None for all "
                         "of yours", "invalid_argument")
        if ids is None:
            with self._lock:
                runs = sorted((r for r in self._runs.values() if r["owner"] == caller.key), key=lambda r: r["started"])
        else:
            runs = [self._mine(caller, i) for i in dict.fromkeys(ids)]      # all checked before any is handed over
        deadline = None if timeout is None else time.monotonic() + timeout
        for run in runs:
            run["ended"].wait(None if deadline is None else max(0.0, deadline - time.monotonic()))
        return [self._hand_over(run) for run in runs]

    @capability("scripts", label="stop a script")
    def stop(self, caller: Caller, id: str) -> dict:
        """Cancel a background script: its process is killed and its report,
        with state "cancelled", is returned (and forgotten). One that had
        already finished is left as it ended; its report is returned the same way."""
        run = self._mine(caller, id)
        self._cancel(run)
        return self._hand_over(run)

    @capability("scripts", label="list the scripts")
    def list(self, caller: Caller) -> list[dict]:
        """Every script there is to run: {name, tree, path, functions, doc, error}
        for each .py file in the scripts folders, the workspace's first.
        'functions' are the entries it offers, 'doc' is the first line of its
        docstring, and 'error' says why it can't be run ("" when it can)."""
        out = []
        for tree, folder in zip(paths.TREES, paths.dirs("scripts")):
            for file in sorted(folder.glob("*.py")) if folder.is_dir() else ():
                entry = {"name": file.name, "tree": tree.name, "path": str(file), "functions": [], "doc": "", "error": ""}
                try:
                    sm = read_script(file)
                    entry |= {"functions": list(sm.functions), "doc": (sm.doc.splitlines() or [""])[0]}
                except ManifestError as e:
                    entry["error"] = str(e)
                out.append(entry)
        return out

    def _before_close(self) -> None:
        """Stop every background script still running — for the floor, at shutdown,
        before it stops the boxes (which would wait for each script to finish)."""
        with self._lock:
            runs = list(self._runs.values())
        for run in runs:
            self._cancel(run)

    # --- background runs --------------------------------------------------------
    def _work(self, run: dict, target: Path, caller: Caller, entry: str, kwargs: dict) -> None:
        """The thread of one background run: run the script, keep how it ended."""
        def started(kill) -> None:
            with self._lock:
                run["kill"] = kill
                cancelled = run["state"] == "cancelled"
            if cancelled:                       # stopped while it was still starting
                kill()

        try:
            outcome = {"state": "done", "value": _run(target, caller, entry, kwargs, on_start=started)}
        except BaseException as e:  # noqa: BLE001 — however it ended, the report says so
            outcome = {"state": "failed", "error": {k: v for k, v in wire.error_of(e).items() if k != "retryable"}}
        with self._lock:
            if run["state"] == "running":       # a cancelled run stays cancelled
                run.update(outcome)
            finished = sorted((r for r in self._runs.values() if r["state"] != "running"), key=lambda r: r["started"])
            for old in finished[:max(0, len(finished) - KEEP)]:
                del self._runs[old["id"]]
        run["ended"].set()

    def _cancel(self, run: dict) -> None:
        """Mark a running script cancelled and kill its box; a finished one is left alone."""
        with self._lock:
            if run["state"] != "running":
                return
            run.update(state="cancelled", error={"kind": "failed", "code": "cancelled",
                                                 "message": f"{run['script']} was stopped before it finished"})
            kill = run["kill"]
        if kill:
            kill()
            run["thread"].join(STOP_WAIT)       # so its box is gone by the time the caller hears
        run["ended"].set()

    def _mine(self, caller: Caller, id: Any) -> dict:
        with self._lock:
            run = self._runs.get(id) if isinstance(id, str) else None
        if run is None or run["owner"] != caller.key:          # someone else's looks like no one's
            raise Failed(f"no background script {id!r} of yours: either it was never started, or its result "
                         "was already collected (a result is handed over once)", "not_found")
        return run

    def _hand_over(self, run: dict) -> dict:
        """A run's report. Handing over a finished one forgets it: delivered once."""
        with self._lock:
            if run["state"] != "running":
                self._runs.pop(run["id"], None)
            return {"id": run["id"], "script": run["script"], "state": run["state"], "ok": run["state"] == "done",
                    "value": run["value"], "error": run["error"]}


def _run(target: Path, caller: Caller, entry: str, kwargs: dict, on_start=None) -> Any:
    """Run the script as part of the caller's chain; a script the floor can't read is the caller's mistake."""
    from floor.boxes import run_script
    try:
        return run_script(target, caller.dispatcher, entry=entry, chain=caller.chain, kwargs=kwargs, on_start=on_start)
    except ManifestError as e:
        raise Failed(str(e), "invalid") from None
