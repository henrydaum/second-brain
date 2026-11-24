"""Checkpoint 3 demo: a plugin is created in the watched folder; the watcher
notices; it is registered, validated and loaded; the SDK of every running
plugin gains its capability; and a plugin that requires that capability
loads right after it.

Run from the repo:  .venv/bin/python demos/checkpoint3.py
It uses a temporary data folder, so it leaves your real one alone.
--fast skips the pauses.
"""
from __future__ import annotations

import logging
import shutil
import sys
import tempfile
import textwrap
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from floor import log, paths                                  # noqa: E402
from floor.policy import Chain                                # noqa: E402
from floor.run import Floor                                   # noqa: E402

PAUSE = 0 if "--fast" in sys.argv else 1.5

PROBE = '''
from secondbrain import Plugin, capability


class Probe(Plugin):
    name = "probe"
    description = "Reports what its SDK can call right now"

    @capability("probe")
    def sdk_methods(self, sdk) -> list:
        return [m for m in sdk.available() if m.startswith(("db.", "notes."))]
'''

NOTES = '''
from secondbrain import Plugin, capability


class Notes(Plugin):
    name = "notes"
    requires = ["db"]

    def on_load(self, sdk):
        sdk.log.info("notes is loading; db says " + sdk.db.get())

    @capability("notes")
    def read(self, sdk) -> str:
        return "notes read: " + sdk.db.get()
'''

DB = '''
from secondbrain import Plugin, capability


class Db(Plugin):
    name = "db"
    description = "A pretend database"

    @capability("db")
    def get(self, sdk) -> str:
        return "row 1"
'''


def step(title: str) -> None:
    time.sleep(PAUSE)
    print(f"\n\033[1;36m== {title} ==\033[0m", flush=True)
    time.sleep(PAUSE / 2)


def say(text: str) -> None:
    print(f"\033[1;33m{text}\033[0m", flush=True)


def table(floor: Floor) -> None:
    time.sleep(0.2)
    print("\033[1mplugins.list():\033[0m")
    for p in floor.lifecycle.list():
        print(f"  {p['name']:<8} {p['state']:<8} {p['error']}")


def until(check, seconds: float = 10) -> None:
    deadline = time.monotonic() + seconds
    while not check():
        if time.monotonic() > deadline:
            raise SystemExit("the demo timed out waiting for the watcher")
        time.sleep(0.1)


def main() -> int:
    data = tempfile.mkdtemp(prefix="sb-demo-")
    paths.relocate(data, bundled=Path(data) / "no-bundled")        # only the demo's own plugins, none of the app's
    paths.ensure_layout()
    log.setup(console=True)
    logging.getLogger("floor.run").setLevel(logging.WARNING)
    folder = paths.WORKSPACE.path / "plugins"
    floor = Floor(watch_interval=0.5)

    step("1. Second Brain starts with two plugins in the workspace")
    (folder / "probe.py").write_text(textwrap.dedent(PROBE))
    (folder / "notes.py").write_text(textwrap.dedent(NOTES))
    print(f"watching {folder}")
    floor.start()
    table(floor)
    say("notes requires 'db', which nothing provides yet: it waits. probe is running.")
    methods = floor.dispatcher.dispatch(Chain("user"), "probe.sdk_methods", [], {})
    print(f"probe's SDK can call: {methods}")

    step("2. A new plugin, db.py, is created in the folder")
    print(textwrap.dedent(DB).strip())
    (folder / "db.py").write_text(textwrap.dedent(DB))
    say("(the watcher looks every half second; it reports a file once it has stopped changing)")
    until(lambda: {p["name"]: p["state"] for p in floor.lifecycle.list()}.get("notes") == "active")
    table(floor)
    say("db was found, validated and loaded; then notes, which requires it, loaded right after.")

    step("3. Every running plugin's SDK now has the new capability")
    methods = floor.dispatcher.dispatch(Chain("user"), "probe.sdk_methods", [], {})
    print(f"probe's SDK can call: {methods}")
    print("notes.read() -> " + repr(floor.dispatcher.dispatch(Chain("user"), "notes.read", [], {})))

    step("Done")
    floor.stop()
    shutil.rmtree(paths.DATA_DIR, ignore_errors=True)
    print("checkpoint 3: created -> noticed -> validated -> loaded -> SDK updated -> dependent loaded. ✓", flush=True)
    time.sleep(PAUSE * 2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
