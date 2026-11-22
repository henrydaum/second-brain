"""The tour (demos/tour/tour.py) as a test: every part must end with no outcome
differing from the expected one. The transcript goes to the test's temp folder."""
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize("part", ["security", "sdk", "kernel"])
def test_the_tour(part, tmp_path):
    out = tmp_path / f"{part}.md"
    run = subprocess.run([sys.executable, str(ROOT / "demos" / "tour" / "tour.py"), "--part", part, "--out", str(out)],
                         capture_output=True, text=True, timeout=600)
    failed = [line for line in run.stdout.splitlines() if line.lstrip().startswith("FAIL")]
    assert run.returncode == 0 and not failed, "\n".join(failed) or run.stderr[-2000:] or run.stdout[-2000:]
    assert out.read_text().strip()
