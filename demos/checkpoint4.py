"""Checkpoint 4 demo: unloading. Three running plugins that depend on each
other; a plugin is edited (its dependents unload first, then everything comes
back), deleted (its dependents unload first and wait), unloaded and reloaded
on request through the lifecycle API, and finally the app shuts down,
unloading everything dependents-first.

Run from the repo:  .venv/bin/python demos/checkpoint4.py   (--fast skips the pauses)
It uses a temporary data folder, so it leaves your real one alone.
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

PAUSE = 0 if "--fast" in sys.argv else 2.0


def plugin(name: str, provides: str, requires: str | None, answer: str) -> str:
    return textwrap.dedent(f'''
        from secondbrain import Plugin, capability


        class P(Plugin):
            name = "{name}"
            requires = {[requires] if requires else []!r}

            def on_load(self, sdk):
                sdk.log.info("{name}: loaded")

            def on_unload(self, sdk):
                sdk.log.info("{name}: unloading, releasing what it holds")

            @capability("{provides}")
            def get(self, sdk) -> str:
                return {answer}
    ''')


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


def states(floor: Floor) -> dict:
    return {p["name"]: p["state"] for p in floor.lifecycle.list()}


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
    logging.getLogger("floor.boxes").setLevel(logging.WARNING)
    folder = paths.WORKSPACE.path / "plugins"
    db = folder / "db.py"
    db.write_text(plugin("db", "db", None, '"row 1"'))
    (folder / "notes.py").write_text(plugin("notes", "notes", "db", '"notes over " + sdk.db.get()'))
    (folder / "report.py").write_text(plugin("report", "report", "notes", '"report of " + sdk.notes.get()'))
    floor = Floor(watch_interval=0.5)
    logging.getLogger("floor.lifecycle").setLevel(logging.WARNING)     # startup is another demo's story
    logging.getLogger("plugin").setLevel(logging.WARNING)
    floor.start()
    logging.getLogger("floor.lifecycle").setLevel(logging.INFO)
    logging.getLogger("plugin").setLevel(logging.INFO)

    step("Three plugins are running: report requires notes, notes requires db")
    table(floor)
    print("report.get() -> " + repr(floor.dispatcher.dispatch(Chain("user"), "report.get", [], {})))

    step("1. db.py is edited (it now answers 'row 2')")
    db.write_text(plugin("db", "db", None, '"row 2"'))
    until(lambda: states(floor) == {"db": "active", "notes": "active", "report": "active"}
          and floor.dispatcher.dispatch(Chain("user"), "db.get", [], {}) == "row 2")
    table(floor)
    say("dependents first: report and notes unloaded before db; then db, notes, report came back in order.")
    print("report.get() -> " + repr(floor.dispatcher.dispatch(Chain("user"), "report.get", [], {})))

    step("2. db.py is deleted")
    db.unlink()
    until(lambda: states(floor) == {"notes": "pending", "report": "pending"})
    table(floor)
    say("report, then notes, unloaded before db went; both now wait for 'db'. Nothing of db is left.")
    print(f"running boxes: {sorted(floor.dispatcher.boxes)}; capabilities: {sorted(floor.dispatcher.providers)}")

    step("3. The lifecycle API: db.py is back, then notes is unloaded and reloaded on request")
    db.write_text(plugin("db", "db", None, '"row 3"'))
    until(lambda: states(floor) == {"db": "active", "notes": "active", "report": "active"})
    print("plugins.unload('notes') ->", floor.lifecycle.unload("notes")["state"])
    table(floor)
    say("report, which needs notes, went first; db stayed. notes stays unloaded until asked.")
    time.sleep(PAUSE)
    print("plugins.load('notes') ->", floor.lifecycle.load("notes")["state"])
    table(floor)

    step("4. Shutdown")
    floor.stop()
    say("everything unloaded, dependents first: report, notes, db; every on_unload ran; no boxes left.")
    print(f"running boxes: {sorted(floor.dispatcher.boxes)}")
    shutil.rmtree(paths.DATA_DIR, ignore_errors=True)
    print("checkpoint 4: edit -> reload in order; delete -> dependents unload and wait; unload/load on request; clean shutdown. ✓",
          flush=True)
    time.sleep(PAUSE * 2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
