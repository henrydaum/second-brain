"""The tour: one script that drives a real floor through everything the kernel
does, checks each result against what was expected, and writes a transcript.

    .venv/bin/python demos/tour/tour.py                  # all three parts
    .venv/bin/python demos/tour/tour.py --part security  # or: sdk, kernel

  security   five mock plugins through every approval mode (security.py)
  sdk        a script that calls every SDK method (sdk_tour.py)
  kernel     loading, reloading, crashes, limits, dialogs, restarts (kernel.py)

It writes demos/tour/TRANSCRIPT.md and exits 1 if any outcome differs from the
expected one. Everything runs on scratch data folders; your real one is left
alone. The design, with the tables of expected outcomes: docs/TOUR_PLAN.md.
"""
from __future__ import annotations

import importlib
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from common import Tour                                       # noqa: E402

PARTS = {"security": "security", "sdk": "sdk_tour", "kernel": "kernel"}


def main(argv: list[str]) -> int:
    wanted = [argv[argv.index("--part") + 1]] if "--part" in argv else list(PARTS)
    out = Path(argv[argv.index("--out") + 1]) if "--out" in argv else HERE / "TRANSCRIPT.md"
    tour = Tour()
    tour.say("*Written by demos/tour/tour.py. ✓ allowed · ✓? allowed after asking · ✗ refused without asking · "
             "✗? asked, then refused. Every ✅ is an outcome that matched what was expected before the run "
             "(the design and its tables: docs/TOUR_PLAN.md).*")
    started = time.monotonic()
    for name in wanted:
        importlib.import_module(PARTS[name]).run(tour)
    tour.summary()
    tour.say(f"\nRan in {time.monotonic() - started:.0f} seconds.")
    tour.write(out)
    print(f"\n{len(tour.checks)} checks, {len(tour.failed)} failed; transcript: {out}")
    return 1 if tour.failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
