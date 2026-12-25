"""The cross-repository stewardship test (inference-sim#3199): inference-sim's TestStewardshipEndToEnd draws grids from
fictional data, takes attempts, writes `ledger support-inputs`, runs this repository's testdata/e2e_driver.py on it (levels,
band, paired supplements, judgments, candidate lanes), and feeds the lanes and judgments back to `ledger steward-gate` and the
release's carry-forward. It runs in the simulator job, against the pinned inference-sim checkout ($BLIS_SUBSTRATE)."""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def test_the_stewarded_path_runs_end_to_end_across_both_repositories():
    sub = Path(os.environ["BLIS_SUBSTRATE"])
    if not (sub / "ledger" / "support.go").is_file():
        pytest.skip("the pinned inference-sim predates stewardship; bump SIM_REF after inference-sim#3211 merges")
    r = subprocess.run(["go", "test", "-count=1", "-v", "-run", "TestStewardshipEndToEnd", "./ledger/cmd/ledger"], cwd=sub,
                       env={**os.environ, "BLIS_DASHBOARD": str(ROOT)}, capture_output=True, text=True, timeout=1800)
    assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-2000:]
    assert "dashboard levels, band and lanes judged" in r.stdout
