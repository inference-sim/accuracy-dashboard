#!/usr/bin/env python3
"""Draw the fixed fast-loop sample of a release from its answered universe (docs/agentic-fast-loop.md, "The fixed sample").

    draw_sample.py --records RECORDS.jsonl --size 283 --min 3 --seed 20261204 --out sample-ids.csv [--strata-out strata.json]

RECORDS.jsonl is the release's own full score (one record per unit: graded or not, with its strata and, for a unit not graded, `reason`). The universe is
every unit of it. A stratum is the cell (engine, chip family, model group, concurrency band) of an answered unit; the units the release refuses are strata
of their own, one per refusal reason, so that a lane that fixes a refusal has points to try it on. The size is shared out in proportion to the strata's sizes
by the largest-remainder rule, with at least `min` units in each stratum (all of a stratum smaller than that). Inside a stratum the units are taken in the
order of sha256(seed, unit id), so the same records, size, minimum and seed give the same ids on any machine. The output holds the seed and the rule in its
header, and one row per unit: its id, its stratum and whether the release answers it.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path


def stratum_of(r: dict) -> str:
    if r.get("graded"):
        return "/".join(str(r.get(k)) for k in ("engine", "chip_family", "model_group", "conc_band"))
    return "refused/" + str(r.get("reason") or "unknown")


def allocate(sizes: dict, size: int, minimum: int) -> dict:
    """Units per stratum: proportional (largest remainder), at least `minimum` (or the whole stratum when smaller), summing to `size` where the
    strata allow it. When the minimums alone exceed `size`, every stratum gets its minimum."""
    take = {k: min(n, minimum) for k, n in sizes.items()}
    left = size - sum(take.values())
    if left <= 0:
        return take
    total = sum(sizes.values())
    quota = {k: size * n / total for k, n in sizes.items()}
    want = {k: min(sizes[k], max(take[k], int(quota[k]))) for k in sizes}
    left = size - sum(want.values())
    order = sorted(sizes, key=lambda k: (-(quota[k] - int(quota[k])), k))
    while left > 0:
        grew = False
        for k in order:
            if left > 0 and want[k] < sizes[k]:
                want[k] += 1
                left -= 1
                grew = True
        if not grew:
            break
    while left < 0:                      # the minimums pushed the total over: take back from the largest strata above their minimum
        k = max((k for k in want if want[k] > take[k]), key=lambda k: (want[k] - take[k], k), default=None)
        if k is None:
            break
        want[k] -= 1
        left += 1
    return want


def draw(records: list[dict], size: int, minimum: int, seed: int) -> tuple[list[dict], dict]:
    by = defaultdict(list)
    for r in records:
        by[stratum_of(r)].append(r)
    sizes = {k: len(v) for k, v in by.items()}
    want = allocate(sizes, size, minimum)
    rows = []
    for k in sorted(by):
        ordered = sorted(by[k], key=lambda r: hashlib.sha256(f"{seed}:{r['point_id']}".encode()).hexdigest())
        for r in ordered[:want[k]]:
            rows.append({"point_id": r["point_id"], "stratum": k, "answered": bool(r.get("graded"))})
    return rows, {"sizes": sizes, "allocated": want}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--records", required=True, type=Path)
    ap.add_argument("--size", type=int, default=283)
    ap.add_argument("--min", type=int, default=3, dest="minimum")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--strata-out", type=Path)
    a = ap.parse_args(argv)
    recs = [json.loads(l) for l in a.records.read_text().splitlines() if l.strip()]
    rows, info = draw(recs, a.size, a.minimum, a.seed)
    digest = hashlib.sha256("\n".join(sorted(r["point_id"] for r in recs)).encode()).hexdigest()
    with open(a.out, "w", newline="") as f:
        f.write(f"# fast-loop sample: size {a.size}, minimum {a.minimum} per stratum, seed {a.seed}, universe {len(recs)} units (sha256 of the sorted ids {digest})\n")
        f.write("# rule: draw_sample.py, proportional allocation by (engine, chip family, model group, concurrency band) of the answered units, each refusal reason a stratum of its own\n")
        w = csv.DictWriter(f, fieldnames=["point_id", "stratum", "answered"])
        w.writeheader()
        w.writerows(rows)
    if a.strata_out:
        a.strata_out.write_text(json.dumps(info, indent=1, sort_keys=True) + "\n")
    print(f"{len(rows)} units in {len(info['sizes'])} strata -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
