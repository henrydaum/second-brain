"""The tour, shown live on a terminal at a reading pace — what the demo video
records. It runs the same code as tour.py (the same checks, on a real floor)
but prints every line of the transcript as it is written, styled and paced,
and skips nothing that matters while hurrying through the repetitive parts.

    .venv/bin/python demos/tour/present.py            # about six minutes
    PACE=0 .venv/bin/python demos/tour/present.py     # no pauses (for a quick look)
"""
from __future__ import annotations

import os
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from common import Tour                                       # noqa: E402

PACE = float(os.environ.get("PACE", "1"))                    # 1 = reading pace; 0 = no pauses
BOLD, DIM, RESET = "\033[1m", "\033[2m", "\033[0m"
CYAN, YELLOW, GREEN, RED, WHITE, GREY = "\033[1;36m", "\033[1;33m", "\033[1;32m", "\033[1;31m", "\033[1;37m", "\033[90m"


class Live(Tour):
    """A Tour that also prints each line as it is written, styled for a terminal."""

    def __init__(self) -> None:
        super().__init__()
        self.on_line = self._show
        self.speed = 1.0                     # 1 = reading pace; higher = faster (for repetitive scenes)
        self.in_block = False

    def pause(self, seconds: float) -> None:
        time.sleep(seconds * PACE / self.speed)

    def _show(self, line: str) -> None:
        if line.startswith("```"):
            self.in_block = not self.in_block
            if self.in_block:
                print(f"{YELLOW}┌──────────────────────────────────────────────────────────────────────{RESET}")
            else:
                print(f"{YELLOW}└──────────────────────────────────────────────────────────────────────{RESET}")
                self.pause(2.5)
            return
        if self.in_block:
            for part in line.split("\n"):
                print(f"{YELLOW}│{RESET} {part}")
            return
        if line.startswith("# "):
            print(f"\n{CYAN}{'═' * 100}\n  {line[2:]}\n{'═' * 100}{RESET}\n")
            self.pause(3)
        elif line.startswith("## "):
            print(f"\n{WHITE}▶ {line[3:]}{RESET}")
            self.pause(1)
        elif line.startswith("**") and line.endswith("**"):
            print(f"{BOLD}{line[2:-2]}{RESET}")
            self.pause(0.6)
        elif line.startswith("- ✅"):
            print(f"  {GREEN}✔{RESET} {GREY}{line[4:].strip()}{RESET}")
            self.pause(0.5)
        elif line.startswith("- ❌"):
            print(f"  {RED}✘ {line[4:].strip()}{RESET}")
            self.pause(1)
        elif line.startswith("- "):
            print(f"  {line[2:]}")
            self.pause(0.8)
        elif line.startswith("|"):
            print(f"  {GREY if set(line) <= set('|-') else ''}{line}{RESET}")
            self.pause(0.12)
        elif line.strip():
            print(_wrap(_plain(line)))
            self.pause(min(4.0, 0.6 + len(line) / 80))
        else:
            print()


def _plain(text: str) -> str:
    return re.sub(r"\*\*(.+?)\*\*", lambda m: f"{BOLD}{m.group(1)}{RESET}", text).replace("`", "")


def _wrap(text: str, width: int = 120) -> str:
    import textwrap
    return "\n".join(textwrap.wrap(text, width)) if len(text) > width else text


def title(tour: Live, text: str, *lines: str) -> None:
    print(f"\n{CYAN}{'═' * 100}\n  {text}\n{'═' * 100}{RESET}\n")
    for line in lines:
        print(_wrap(_plain(line)))
    tour.pause(3 + len(lines))


def main() -> int:
    import security
    import sdk_tour
    import kernel

    tour = Live()
    title(tour, "Second Brain — the tour",
          "One script drives a real kernel: it starts plugins, makes calls as you would, answers the questions "
          "that come up, and checks every outcome against what was expected before the run.",
          "",
          "Marks:  ✓ allowed   ✓? allowed after asking you   ✗ refused without asking   ✗? asked, then refused",
          "Each ✔ line is an outcome that matched the expectation; a ✘ would be a failure.",
          "",
          "Three parts: approvals through every mode · every SDK method · the kernel under stress.")

    # Part 1: the first round at reading pace, the other three hurried (the table sums them up).
    tour.part("Part 1 — approvals, through every mode")
    print(_wrap("Five mock plugins: automode offers the mode \"auto\"; fancy uses a library the floor can't see into; "
                "frontend answers every dialog (it plays you); helper is plain and trusted; subagent declares a "
                "lockdown for everything it starts."))
    tour.pause(4)
    actual = {label: [] for label in security.EXPECTED}
    for i, mode in enumerate(security.MODES):
        if i == 1:
            print(f"\n{DIM}The same 19 actions again, under the other three modes — faster; the table after sums them up.{RESET}")
            tour.pause(3)
            tour.speed = 6.0
        security._round(tour, mode, i, actual)
    tour.speed = 1.0
    tour.scene("The four rounds side by side", "Expected and what happened, for every action and every mode.")
    tour.table(["action", *security.MODES],
               [[label.strip(), *[f"{got} {'✅' if got == want else '❌ expected ' + want}"
                                  for got, want in zip(actual[label], security.EXPECTED[label])]]
                for label in security.EXPECTED])
    tour.pause(10)
    security._four_answers(tour)
    security._mode_as_minimum(tour)
    security._impostor(tour)
    security._restart(tour)

    # Part 2: every SDK method — the tables scroll by; the coverage line at the end is the point.
    tour.speed = 4.0
    sdk_tour.run(tour)
    tour.speed = 1.0
    tour.pause(5)

    # Part 3: a selection of chapters at reading pace.
    tour.part("Part 3 — the kernel under stress (a selection)")
    for chapter in (kernel.crash, kernel.busy, kernel.two_answerers, kernel.nobody_answers,
                    kernel.parallel_approvals, kernel.restart, kernel.speed):
        chapter(tour)
    tour.summary()
    tour.pause(6)
    return 1 if tour.failed else 0


if __name__ == "__main__":
    sys.exit(main())
