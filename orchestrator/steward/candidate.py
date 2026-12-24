#!/usr/bin/env python3
"""The steward gate's lanes (design VAL-6, D12): once a candidate grid's deadline has passed, its units are scored by the
release's build twice, once with the release's registry (the base) and once with the candidate's pre-registered values in
place of its coefficient set (the candidate), and each lane is judged as the paired supplement judges a release grid: the
candidate passes a lane unless it is worse than the base beyond d there. A missing point, or a unit not scored or not
replayed, fails every lane. The result is the StewardLanes document inference-sim's `ledger steward-gate -lanes` reads,
keyed by the pre-registration id, written once to <out>/<candidate>.json.

    python3 orchestrator/steward/candidate.py score --inputs F --candidate ID --release TAG=COMMIT --blis BIN --catalog DIR \
        --registry DIR --candidate-registry DIR --engine-release V --out DIR --work DIR
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import levels as lv  # noqa: E402
import supplement as su  # noqa: E402


def lanes(c: dict, g: dict, units: list[dict], margin: float) -> dict:
    """The StewardLanes of one closed candidate grid from its units scored on the sides "base" and "candidate"."""
    _, missing = lv.grid_points(units, [], ("candidate", "base"))
    gone = g["missing"] + len(missing)
    worse = lv.lane_worse(units, margin, g["grid"], new="candidate", old="base")
    return {"kind": "StewardLanes", "candidate": g["candidate"],
            "lanes": [{"lane": lv.lane(c["chip"], c["engine"]), "passed": not worse and not gone}]}


def score(inputs: dict, candidate: str, base: dict, cand: dict, work: Path, fetcher=None, sim=su.simulate) -> dict:
    hit = [(c, g) for c in inputs["chips"] for g in c["candidate_grids"] if g["candidate"] == candidate]
    if len(hit) != 1:
        raise ValueError(f"the support inputs hold no candidate grid of {candidate}")
    c, g = hit[0]
    if not g["closed"]:
        raise ValueError(f"grid {g['grid']}: its deadline has not passed; the gate judges it after (D12)")
    units = su.score_units(g["units"], c["chip"], c["engine"], {"base": base, "candidate": cand}, work, fetcher, sim)
    return lanes(c, g, units, inputs["margin_pct"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    for f in ("inputs", "candidate", "release", "blis", "catalog", "registry", "candidate-registry", "engine-release", "out", "work"):
        s.add_argument(f"--{f}", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out) / f"{a.candidate}.json"
    if out.exists():
        raise SystemExit(f"{out} exists: a candidate grid is judged once (D12)")
    tag, _, commit = a.release.partition("=")
    build = {"tag": tag, "commit": commit, "blis": a.blis, "catalog": a.catalog, "engine_release": a.engine_release}
    doc = score(json.loads(Path(a.inputs).read_text()), a.candidate, build | {"registry": a.registry},
                build | {"tag": f"{tag}+{a.candidate}", "registry": a.candidate_registry}, Path(a.work))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
