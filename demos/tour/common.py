"""What every part of the tour shares: the transcript, the checks, and a stage —
one real floor running on a scratch data folder, with the 'frontend' plugin as
the only thing answering dialogs.

    tour = Tour()
    with Stage(tour, plugins=["frontend", "helper"]) as stage:
        out = stage.call("helper.count", "a b c")          # as the person: chain user -> helper
        tour.check("helper.count", "✓", out.mark)

How the person is played: the 'frontend' plugin (plugins/frontend.py) answers
every dialog from a queue the stage writes into the workspace
(tour/answers.json) and records every dialog it is shown (tour/dialogs.json).
With an empty queue it answers "Allow once" to approvals and a plain default
to questions.
"""
from __future__ import annotations

import json
import logging
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))

from floor import log, paths, store                           # noqa: E402
from floor.policy import Chain                                # noqa: E402
from floor.run import Floor                                   # noqa: E402
from secondbrain.sdk import Denied, Failed                    # noqa: E402

PLUGINS = HERE / "plugins"
SCRIPTS = HERE / "scripts"

# How one action ended, as the tables in docs/TOUR_PLAN.md write it.
ALLOWED, ASKED_ALLOWED, REFUSED, ASKED_REFUSED = "✓", "✓?", "✗", "✗?"


@dataclass
class Outcome:
    """What one call did: its value or its refusal, and the dialogs it raised."""
    ok: bool
    value: Any = None
    code: str = ""                 # the refusal's code: "lockdown", "refused", "timeout", ...
    message: str = ""
    dialogs: list[dict] = field(default_factory=list)   # each: the dialog as shown, plus "answer"

    @property
    def mark(self) -> str:
        asked = bool(self.dialogs)
        return (ASKED_ALLOWED if asked else ALLOWED) if self.ok else (ASKED_REFUSED if asked else REFUSED)


class Tour:
    """The transcript being written, and every expected-versus-actual check."""

    def __init__(self) -> None:
        self.lines: list[str] = []
        self.checks: list[tuple[str, str, str, str, bool]] = []     # (chapter, what, expected, actual, ok)
        self.chapter = ""
        self.on_line = None                  # a presenter (demos/tour/present.py) sees every line as it is written

    # --- writing ----------------------------------------------------------------
    def part(self, title: str) -> None:
        for line in ("", f"# {title}", ""):
            self.say(line)
        if self.on_line is None:
            print(f"\n=== {title} ===", flush=True)

    def scene(self, title: str, about: str = "") -> None:
        self.chapter = title
        for line in ["", f"## {title}", ""] + ([about, ""] if about else []):
            self.say(line)
        if self.on_line is None:
            print(f"\n--- {title}", flush=True)

    def say(self, text: str = "") -> None:
        self.lines.append(text)
        if self.on_line is not None:
            self.on_line(text)

    def block(self, text: str) -> None:
        for line in ["```", text.rstrip(), "```"]:
            self.say(line)

    def table(self, header: list[str], rows: list[list[Any]]) -> None:
        self.say()
        self.say("| " + " | ".join(header) + " |")
        self.say("|" + "---|" * len(header))
        for row in rows:
            self.say("| " + " | ".join(str(c).replace("|", "\\|").replace("\n", " ") for c in row) + " |")
        self.say()

    # --- checking ---------------------------------------------------------------
    def check(self, what: str, expected: Any, actual: Any, show: bool = True) -> bool:
        """Record one expected-versus-actual pair; a mismatch fails the tour."""
        ok = expected == actual
        self.checks.append((self.chapter, what, short(expected), short(actual), ok))
        if show:
            self.say(f"- {'✅' if ok else '❌'} {what}: expected {short(expected)}, got {short(actual)}")
        if self.on_line is None:
            print(f"  {'ok  ' if ok else 'FAIL'} {what}: expected {short(expected)}, got {short(actual)}", flush=True)
        return ok

    def action(self, label: str, out: Outcome, expected: str | None = None, got: str | None = None) -> Outcome:
        """Write one call into the transcript — its dialogs, its outcome — and
        check its mark (✓ ✓? ✗ ✗?) if one is expected ('got' overrides the
        mark, for calls whose yes or no is their return value)."""
        if self.lines and self.lines[-1].strip():
            self.say()                               # a blank line, or Markdown folds the label into the list above
        self.say(f"**{label}**")
        for d in out.dialogs:
            buttons = "  ".join(f"[{o['label']}]" for o in d.get("options", [])) or f"({d.get('type')})"
            self.block(f"DIALOG ({d.get('kind')})  {d.get('title')}\n" + indent(d.get("body", "")) +
                       f"\n  {buttons}\n  -> frontend answers: {d.get('answer')!r}")
        if out.ok:
            self.say(f"- result: `{short(out.value, 120)}`" + ("" if out.dialogs else " — nobody was asked"))
        else:
            self.say(f"- refused (`{out.code}`): {out.message}" + ("" if out.dialogs else " — nobody was asked"))
        if expected is not None:
            self.check(label, expected, got or out.mark)
        self.say()
        return out

    # --- the end ----------------------------------------------------------------
    @property
    def failed(self) -> list[tuple[str, str, str, str, bool]]:
        return [c for c in self.checks if not c[4]]

    def summary(self) -> None:
        self.part("Summary")
        self.say(f"{len(self.checks)} checks, {len(self.failed)} failed.")
        if self.failed:
            self.table(["chapter", "what", "expected", "got"], [list(c[:4]) for c in self.failed])

    def write(self, path: Path) -> None:
        path.write_text("\n".join(self.lines).strip() + "\n", encoding="utf-8")


class Stage:
    """One floor, running for real on a scratch data folder. 'plugins' and
    'scripts' name files in demos/tour/plugins and demos/tour/scripts to put in
    the workspace before it starts (more can be added later with put())."""

    def __init__(self, tour: Tour, plugins: list[str] = (), scripts: list[str] = (), keep: Path | None = None,
                 watch_interval: float = 0.2) -> None:
        self.tour = tour
        self.root = keep or Path(tempfile.mkdtemp(prefix="sb-tour-"))
        self.owns_root = keep is None
        self.outside = self.root / "outside"          # a folder that is NOT the workspace: writing here needs approval
        self.watch_interval = watch_interval
        self.floor: Floor | None = None
        paths.relocate(self.root / "data", bundled=self.root / "bundled")
        paths.ensure_layout()
        self.outside.mkdir(exist_ok=True)
        (paths.WORKSPACE.path / "tour").mkdir(exist_ok=True)
        for name in plugins:
            self.put(name)
        for name in scripts:
            self.put_script(name)

    # --- files --------------------------------------------------------------------
    @property
    def workspace(self) -> Path:
        return paths.WORKSPACE.path

    def put(self, name: str, source: str | None = None, tree: str = "workspace") -> Path:
        """Write a plugin into a tree: a file from demos/tour/plugins, or 'source'."""
        folder = paths.tree(tree).path / "plugins"
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / f"{name}.py"
        target.write_text(source if source is not None else (PLUGINS / f"{name}.py").read_text())
        return target

    def put_script(self, name: str, source: str | None = None) -> Path:
        folder = self.workspace / "scripts"
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / f"{name}.py"
        target.write_text(source if source is not None else (SCRIPTS / f"{name}.py").read_text())
        return target

    # --- running --------------------------------------------------------------------
    def start(self) -> "Stage":
        self.logfile = log.setup(level=logging.INFO, console=False)
        self.floor = Floor(watch_interval=self.watch_interval)
        self.floor.start()
        return self

    def stop(self) -> None:
        if self.floor is not None:
            self.floor.stop()
            self.floor = None

    def restart(self) -> None:
        """Stop the floor and start a new one on the same data folder."""
        self.stop()
        self.start()

    def __enter__(self) -> "Stage":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()
        paths.relocate()
        if self.owns_root:
            shutil.rmtree(self.root, ignore_errors=True)

    @property
    def life(self):
        return self.floor.lifecycle

    @property
    def dispatcher(self):
        return self.floor.dispatcher

    def sync(self) -> None:
        """Have the floor look at the plugin folders now (instead of waiting for the watcher)."""
        self.life.sync()

    def states(self) -> dict[str, str]:
        return {p["name"]: p["state"] for p in self.life.list()}

    def plugin(self, name: str) -> dict:
        return next(p for p in self.life.list() if p["name"] == name)

    def wait_for(self, check, seconds: float = 10.0) -> bool:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if check():
                return True
            time.sleep(0.05)
        return bool(check())

    # --- the person -------------------------------------------------------------------
    def answers(self, *answers: Any) -> None:
        """Queue the person's next answers, in order (the frontend plugin pops them)."""
        (self.workspace / "tour" / "answers.json").write_text(json.dumps(list(answers)))

    def dialogs(self) -> list[dict]:
        """Every dialog the frontend plugin has been shown so far, with its answer."""
        f = self.workspace / "tour" / "dialogs.json"
        return json.loads(f.read_text()) if f.exists() else []

    _dialogs = dialogs

    def attempt(self, fn) -> Outcome:
        """Run something as the person and gather what happened, dialogs included."""
        before = len(self._dialogs())
        try:
            value, err = fn(), None
        except (Denied, Failed) as e:
            value, err = None, e
        dialogs = self._dialogs()[before:]
        if err is None:
            return Outcome(True, value, dialogs=dialogs)
        return Outcome(False, None, getattr(err, "code", "") or "", str(err), dialogs)

    def call(self, method: str, *args: Any, chain: Chain | None = None, **kwargs: Any) -> Outcome:
        """Call a plugin's method (or a built-in) as the person: chain 'user'."""
        return self.attempt(lambda: self.dispatcher.dispatch(chain or Chain("user"), method, list(args), kwargs))

    def load(self, name: str) -> Outcome:
        """Ask, as the person, for a plugin to be loaded; ok means it is active afterwards."""
        def go():
            entry = self.life.load(name, chain=Chain("user"))
            if entry["state"] != "active":
                raise Failed(entry["error"] or entry["state"], "lockdown" if "lockdown" in (entry["error"] or "") else "not_loaded")
            return "active"
        return self.attempt(go)

    def settings(self) -> dict:
        return store.read("settings")

    def reset_settings(self) -> None:
        """Forget the mode and every "always" answer (a clean start for a round)."""
        store.write("settings", {})

    def log_lines(self, needle: str = "") -> list[str]:
        for h in logging.getLogger().handlers:
            h.flush()
        return [line for line in self.logfile.read_text().splitlines() if needle in line]


def short(value: Any, limit: int = 90) -> str:
    """A value on one line, cut to 'limit' characters."""
    text = value if isinstance(value, str) else json.dumps(value, default=str, ensure_ascii=False)
    text = " ⏎ ".join(text.strip().splitlines())
    return text if len(text) <= limit else text[:limit] + "…"


def indent(text: str, by: str = "  ") -> str:
    return "\n".join(by + line for line in str(text).splitlines())
