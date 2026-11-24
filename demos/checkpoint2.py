"""Checkpoint 2 demo: a plugin is validated, loaded into its own process with
the SDK, and calls a built-in SDK method (sdk.log); then the security policy
intercepts a dangerous call before it runs.

Run from the repo:  .venv/bin/python demos/checkpoint2.py
It uses a temporary data folder, so it leaves your real one alone.
Add --auto to answer the approval question automatically (Deny).
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
import textwrap
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from floor import log, paths, validator                      # noqa: E402
from floor.boxes import open_plugin                           # noqa: E402
from floor.dispatch import Dispatcher                         # noqa: E402
from floor.policy import Chain                                # noqa: E402
from secondbrain import Denied, manifest                      # noqa: E402

AUTO = "--auto" in sys.argv
PAUSE = 0 if "--fast" in sys.argv else 1.5

PLUGIN = '''
from secondbrain import Plugin, capability


class Hello(Plugin):
    name = "hello"
    description = "Says hello through the SDK"

    @capability("hello")
    def greet(self, sdk, who: str = "world") -> str:
        sdk.log.info(f"Hello, {who}!")
        return f"said hello to {who}"

    @capability("hello")
    def delete(self, sdk, path: str) -> str:
        sdk.fs.delete(path)
        return f"deleted {path}"
'''


def step(title: str) -> None:
    time.sleep(PAUSE)
    print(f"\n\033[1;36m== {title} ==\033[0m", flush=True)
    time.sleep(PAUSE / 2)


def approver(dialog) -> str:
    """The user's side of an approval: shows the floor's question, returns the answer."""
    print("\n\033[1;33m┌ APPROVAL NEEDED ───────────────────────────────\033[0m")
    for line in (dialog.title, *dialog.body.splitlines(), "  ".join(f"[{o['label']}]" for o in dialog.options)):
        print(f"\033[1;33m│\033[0m {line}")
    print("\033[1;33m└────────────────────────────────────────────────\033[0m", flush=True)
    if AUTO:
        time.sleep(PAUSE * 2)
        print("user answers: Deny", flush=True)
        return "no"
    answer = input("once / always / no? ").strip().lower()
    return {"once": "once", "always": "always"}.get(answer, "no")


def main() -> int:
    paths.relocate(tempfile.mkdtemp(prefix="sb-demo-"))
    paths.ensure_layout()
    log.setup(console=True)

    step("1. A test plugin, written into the agent's workspace")
    path = paths.WORKSPACE.path / "plugins" / "hello.py"
    path.write_text(textwrap.dedent(PLUGIN))
    print(path)
    print(textwrap.dedent(PLUGIN).strip())

    step("2. The validator checks it (reads the code, never runs it)")
    m = manifest.read(path)
    report = validator.validate({rel: m.root / rel for rel in m.files})
    print(report.render())
    print(f"provides {list(m.provides)}; calls through the SDK: {list(m.grants)}")

    step("3. Loaded into its own process box, with the SDK")
    dispatcher = Dispatcher(answerer=approver)
    box = open_plugin(m, dispatcher)
    print(f"box: {box.where}; plugin process id {box.proc.pid}, Second Brain's process id {os.getpid()}")

    step("4. The user calls hello.greet; the plugin calls the built-in sdk.log.info")
    result = dispatcher.dispatch(Chain("user"), "hello.greet", [], {"who": "world"})
    time.sleep(0.3)
    print(f"returned: {result!r}")

    step("5. The security policy intercepts calls before they run")
    victim = Path(tempfile.mkdtemp(prefix="sb-demo-outside-")) / "important.txt"
    victim.write_text("please keep me")
    print(f"the plugin tries sdk.fs.delete({str(victim)!r}) — outside the workspace, can't be undone:")
    try:
        dispatcher.dispatch(Chain("user"), "hello.delete", [str(victim)], {})
    except Denied as e:
        print(f"refused ({e.code}): {e}")
    print(f"file still there: {victim.exists()}")
    time.sleep(PAUSE)
    own = paths.DATA_DIR / "settings.json"
    own.write_text("{}")
    print(f"\nthe plugin tries to delete Second Brain's own {own.name} — denied automatically, nobody is asked:")
    try:
        dispatcher.dispatch(Chain("user"), "hello.delete", [str(own)], {})
    except Denied as e:
        print(f"refused ({e.code}): {e}")
    print(f"file still there: {own.exists()}")

    step("Done")
    box.stop()
    shutil.rmtree(victim.parent, ignore_errors=True)
    shutil.rmtree(paths.DATA_DIR, ignore_errors=True)
    print("checkpoint 2: validated, loaded into a process box, SDK call made, policy intercepts. ✓", flush=True)
    time.sleep(PAUSE * 2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
