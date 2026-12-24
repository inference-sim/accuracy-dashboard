#!/usr/bin/env python3
"""The dashboard's half of the cross-repository stewardship test (inference-sim's TestStewardshipEndToEnd runs it): from
`ledger support-inputs` and the stewards' measurement files, with a stub simulator that predicts every measurement 5% high
on every build (so no lane is worse), it writes what the nightly writes: DIR/supplements/<grid>.json for every closed release
grid, DIR/judgments/<grid>.json, DIR/lanes/<candidate>.json for every closed candidate grid, and DIR/support.json.

    python3 orchestrator/steward/testdata/e2e_driver.py --inputs F --data MAP.json [--refresh F] --release TAG=COMMIT --out DIR

MAP.json maps each unit's data URL to a local file.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import candidate as cd  # noqa: E402
import levels as lv  # noqa: E402
import supplement as su  # noqa: E402


def stub(unit, data, chip, engine, build, work) -> dict:
    meas = {"ttft": data["ttft_mean_ms"], "tpot": data["tpot_mean_ms"]}
    return {"grade": "G4", "predicted_ms": {m: v * 1.05 for m, v in meas.items()}, "measured_ms": meas,
            "error_pct": {m: 5.0 for m in meas}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    for f in ("inputs", "data", "release", "out"):
        ap.add_argument(f"--{f}", required=True)
    ap.add_argument("--refresh")
    a = ap.parse_args(argv)
    inputs = json.loads(Path(a.inputs).read_text())
    files = {u: Path(p).read_bytes() for u, p in json.loads(Path(a.data).read_text()).items()}
    tag, _, commit = a.release.partition("=")
    release, previous = {"tag": tag, "commit": commit}, {"tag": inputs["previous"], "commit": "0" * 40}
    out = Path(a.out)
    for d in ("supplements", "lanes", "judgments"):
        (out / d).mkdir(parents=True, exist_ok=True)
    for c in inputs["chips"]:
        for g in c["release_grids"]:
            if g["closed"]:
                if g["judges"] != tag:
                    raise SystemExit(f"grid {g['grid']} judges {g['judges']}; the driver pairs only grids of {tag}")
                doc = su.score_grid(g, c["chip"], c["engine"], release, previous, out / "work", files.__getitem__, stub)
                (out / "supplements" / f"{g['grid']}.json").write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
        for g in c["candidate_grids"]:
            if g["closed"]:
                doc = cd.score(inputs, g["candidate"], release, release | {"tag": f"{tag}+{g['candidate']}"}, out / "work",
                               files.__getitem__, stub)
                (out / "lanes" / f"{g['candidate']}.json").write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    summary = out / "summary.json"
    summary.write_text(json.dumps({"provenance": {"blis": {"release": tag, "commit_sha": commit}}, "matrix": []}))
    return lv.main(["build", "--inputs", a.inputs, "--summary", str(summary), "--release", a.release,
                    "--supplements", str(out / "supplements"), *(["--refresh", a.refresh] if a.refresh else []),
                    "--out", str(out / "support.json"), "--judgments", str(out / "judgments")])


if __name__ == "__main__":
    sys.exit(main())
