#!/usr/bin/env python3
"""The steward gate's lanes (design VAL-6, D12): once a candidate grid's deadline has passed, its units are scored by the
release's build twice, once with the release's registry (the base) and once with the candidate's registry (the candidate):
the release's, in which only the chip's entries of the candidate's coefficient set are the candidate's pre-registered values
(`ledger candidate-set`, which prints the hash of the values it wrote, checked here against the pre-registration). The candidate passes the lane, its target,
only if it improves on the base there (VAL-6 Criteria): on every metric, the one-sided 95% BCa upper bound of (candidate
error - base error) over role keys lies below zero, Holm-corrected over the metrics. A missing point, or a unit not scored
or not replayed, fails every lane. The criterion is held-out error alone: the units carry mean latencies, from which the
distribution distance VAL-6 also names cannot be computed. The result is the StewardLanes document inference-sim's
`ledger steward-gate -lanes` reads, keyed by the pre-registration id and holding the values' hash, written once to
<out>/<candidate>.json.

    python3 orchestrator/steward/candidate.py score --inputs F --candidate ID --release TAG=COMMIT --blis BIN --catalog DIR \
        --registry DIR --candidate-set FILE --ledger BIN --engine-release V --out DIR --work DIR
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import levels as lv  # noqa: E402
import supplement as su  # noqa: E402


def lanes(c: dict, g: dict, units: list[dict], values: str) -> dict:
    """The StewardLanes of one closed candidate grid from its units scored on the sides "base" and "candidate"."""
    _, missing, unpaired = lv.grid_points(units, [], ("candidate", "base"))
    gone = g["missing"] + len(missing) + len(unpaired)   # a candidate is judged only on units both sides score
    better = lv.lane_improved(units, g["grid"], new="candidate", old="base")
    return {"kind": "StewardLanes", "candidate": g["candidate"], "values_sha256": values,
            "lanes": [{"lane": lv.lane(c["chip"], c["engine"]), "passed": better and not gone}]}


def grid_of(inputs: dict, candidate: str) -> tuple[dict, dict]:
    """The chip and the candidate grid of a pre-registration."""
    hit = [(c, g) for c in inputs["chips"] for g in c["candidate_grids"] if g["candidate"] == candidate]
    if len(hit) != 1:
        raise ValueError(f"the support inputs hold no candidate grid of {candidate}")
    return hit[0]


def registry(ledger: str, release: Path, set_file: str, c: dict, g: dict, dest: Path) -> str:
    """The candidate's registry at dest: a copy of the release's, whose set `ledger candidate-set` makes hold the candidate's
    values in place of the chip's entries; and the hash of the values it then holds, which is the pre-registered one."""
    shutil.copytree(release, dest)
    values = subprocess.run([ledger, "candidate-set", "-chip", c["chip"], "-set", g["set"], "-values", g["values_sha256"],
                             "-registry", str(dest), set_file],
                            check=True, capture_output=True, text=True).stdout.strip()
    if values != g["values_sha256"]:
        raise ValueError(f"{g['candidate']}: the candidate's registry holds values hashing to {values}, not the pre-registered "
                         f"{g['values_sha256']} (D12)")
    return values


def score(inputs: dict, candidate: str, base: dict, cand: dict, values: str, work: Path, fetcher=None, sim=su.simulate,
          now=None) -> dict:
    """The lanes of a closed candidate grid, the candidate side scored with values hashing to `values`. A host failure is
    retried on later nights as the supplement's is (su.Retry, until su.RETRY_DAYS after the deadline)."""
    c, g = grid_of(inputs, candidate)
    if not g["closed"]:
        raise ValueError(f"grid {g['grid']}: its deadline has not passed; the gate judges it after (D12)")
    if values != g["values_sha256"]:
        raise ValueError(f"{candidate}: the candidate side holds values hashing to {values}, not the pre-registered {g['values_sha256']}")
    units = su.score_units(g["units"], c["chip"], c["engine"], {"base": base, "candidate": cand}, work, fetcher, sim,
                           su.retrying(g["deadline"], now))
    return lanes(c, g, units, values)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    for f in ("inputs", "candidate", "release", "blis", "catalog", "registry", "candidate-set", "ledger", "engine-release", "out", "work"):
        s.add_argument(f"--{f}", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out) / f"{a.candidate}.json"
    if out.exists():
        raise SystemExit(f"{out} exists: a candidate grid is judged once (D12)")
    inputs, work = json.loads(Path(a.inputs).read_text()), Path(a.work)
    c, g = grid_of(inputs, a.candidate)
    reg = work / "candidate-registry"
    values = registry(a.ledger, Path(a.registry), a.candidate_set, c, g, reg)
    tag, _, commit = a.release.partition("=")
    build = {"tag": tag, "commit": commit, "blis": a.blis, "catalog": a.catalog, "engine_release": a.engine_release}
    try:
        doc = score(inputs, a.candidate, build | {"registry": a.registry},
                    build | {"tag": f"{tag}+{a.candidate}", "registry": str(reg)}, values, work)
    except su.Retry as e:
        raise SystemExit(f"candidate {a.candidate}: {e}; nothing is written, so a later night judges it")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
