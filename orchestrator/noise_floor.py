#!/usr/bin/env python3
"""The run-to-run noise floor: how far one InferenceX run of a point sits from its own replicates.

A replicate group is the contract's units that are one measurement setup run more than once: the same model, GPU, scenario, label,
workload, speculation method, vLLM build and concurrency, with at least two distinct runs (different point_id or measured_date).
For each run in a group of n >= 2 the reference is the median of the other n - 1 runs (leave-one-out), so a run is never compared with
itself and a group of two compares each run with the other. The run's error against that reference is, per objective (ttft, tpot):

    ape = |ref - m| / m          (the same form as BLIS's MAPE, with the reference in the place of the prediction)
    log = |ln(m / ref)|

Runs are pooled by stratum into MAPE, MdAPE (median ape) and the median of log. That is the error a perfect predictor of the setup's
typical value would still show, so BLIS's error is read against it. A stratum with no replicate group is emitted with groups 0, no
figures and the label "no replicates": it is never a number.

    python3 orchestrator/noise_floor.py CONTRACT_DIR OUT_DIR     writes noise_floor.csv and noise_floor.json

Deterministic: no randomness, no network, every output sorted. Reads points.csv and facets.json, the inputs build_summary_v2 reads.
"""
from __future__ import annotations

import csv
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

NO_REPLICATES = "no replicates"
OBJECTIVES = (("ttft", "meas_ttft_us"), ("tpot", "meas_tpot_us"))
HOPPER = ("h100", "h200")
BLACKWELL = ("b200", "b300", "gb200", "gb300")
SOURCE_NOTE = "run-to-run spread of replicate runs (attainable error)"
COLUMNS = ["stratum_kind", "stratum", "objective", "groups", "units", "mape", "mdape", "median_abs_log", "label"]


def conc_band(c: int) -> str:
    return "low" if c <= 4 else "mid" if c <= 32 else "high"


def chip_family(hw: str) -> str:
    return "hopper" if hw in HOPPER else "blackwell" if hw in BLACKWELL else hw


def model_group(model: str) -> str:
    m = model.lower()
    for key, g in (("gpt-oss", "gpt-oss"), ("llama", "llama-3.3"), ("deepseek", "deepseek"), ("kimi", "kimi"),
                   ("minimax", "minimax"), ("glm", "glm"), ("qwen", "qwen")):
        if key in m:
            return g
    return m


def engine_of(framework: str) -> str:
    return "sglang" if framework.endswith("sglang") else "vllm" if "vllm" in framework else framework


def read_runs(directory: Path) -> list[dict]:
    facets = json.loads((directory / "facets.json").read_text())
    runs = []
    with open(directory / "points.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            f = facets[r["point_id"]]
            conc = int(r["concurrency"])
            runs.append({
                "point_id": r["point_id"], "date": r["measured_date"], "conc": conc,
                "ttft": float(r["meas_ttft_us"]), "tpot": float(r["meas_tpot_us"]),
                "key": (f["model"], f["gpu"], f["scenario"], f["label"], f["workload"], f.get("spec_method") or "none",
                        f.get("vllm_version") or "", conc),
                "engine": engine_of(f["framework"]), "chip": chip_family(f["identity"]["hardware"]),
                "group": model_group(f["model"]), "band": conc_band(conc)})
    return runs


def replicate_groups(runs: list[dict]) -> list[list[dict]]:
    by = defaultdict(dict)
    for r in runs:
        by[r["key"]][(r["point_id"], r["date"])] = r        # one run per (point_id, date)
    return [sorted(g.values(), key=lambda r: (r["point_id"], r["date"])) for _, g in sorted(by.items()) if len(g) >= 2]


def unit_floors(groups: list[list[dict]]) -> list[dict]:
    """One record per run of a replicate group: its leave-one-out ape and |log| per objective."""
    out = []
    for g in groups:
        for i, r in enumerate(g):
            rec = {"point_id": r["point_id"], "engine": r["engine"], "chip": r["chip"], "group": r["group"], "band": r["band"],
                   "key": r["key"]}
            for obj, _ in OBJECTIVES:
                m = r[obj]
                ref = statistics.median(x[obj] for j, x in enumerate(g) if j != i)
                ok = m > 0 and ref > 0
                rec[obj] = (abs(ref - m) / m, abs(math.log(m / ref))) if ok else None
            out.append(rec)
    return out


STRATA = (("overall", lambda u: "all"), ("engine", lambda u: u["engine"]), ("chip_family", lambda u: u["chip"]),
          ("model_group", lambda u: u["group"]), ("conc_band", lambda u: u["band"]),
          ("engine x chip_family", lambda u: f"{u['engine']} x {u['chip']}"))


def compute(runs: list[dict]) -> list[dict]:
    """Every stratum of every kind that holds a run of the contract, with its floor or its 'no replicates' label."""
    units = unit_floors(replicate_groups(runs))
    rows = []
    for kind, keyf in STRATA:
        names = sorted({keyf(r) for r in runs})
        for name in names:
            mine = [u for u in units if keyf(u) == name]
            for obj, _ in OBJECTIVES:
                vals = [u[obj] for u in mine if u[obj] is not None]
                groups = len({u["key"] for u in mine if u[obj] is not None})
                row = {"stratum_kind": kind, "stratum": name, "objective": obj, "groups": groups, "units": len(vals),
                       "mape": None, "mdape": None, "median_abs_log": None, "label": NO_REPLICATES}
                if vals:
                    apes = [v[0] for v in vals]
                    row.update(mape=100 * sum(apes) / len(apes), mdape=100 * statistics.median(apes),
                               median_abs_log=statistics.median(v[1] for v in vals), label=SOURCE_NOTE)
                rows.append(row)
    return rows


def by_unit(runs: list[dict]) -> dict:
    """point_id -> {ttft: median ape in percent, tpot: ...} of the unit's replicate group (for the per-row noise_floor_pct)."""
    out = defaultdict(dict)
    groups = defaultdict(list)
    for u in unit_floors(replicate_groups(runs)):
        groups[u["key"]].append(u)
    for key, us in groups.items():
        for obj, _ in OBJECTIVES:
            v = [u[obj][0] for u in us if u[obj] is not None]
            if v:
                med = 100 * statistics.median(v)
                for u in us:
                    out[u["point_id"]][obj] = med
    return dict(out)


def block(directory: Path) -> dict:
    """The summary.json `noise_floor` block for a contract directory."""
    return block_of(read_runs(directory))


def block_of(runs: list[dict]) -> dict:
    rows = compute(runs)
    return {"definition": SOURCE_NOTE, "reference": "median of the other runs of the same setup (leave one out)",
            "strata": [{k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()} for r in rows]}


def write(directory: Path, out: Path) -> dict:
    b = block(directory)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "noise_floor.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS, lineterminator="\n")
        w.writeheader()
        for r in b["strata"]:
            w.writerow({k: ("" if r[k] is None else r[k]) for k in COLUMNS})
    (out / "noise_floor.json").write_text(json.dumps(b, indent=1, sort_keys=True) + "\n")
    return b


def main(argv=None) -> int:
    a = sys.argv[1:] if argv is None else argv
    if len(a) != 2:
        print(__doc__)
        return 2
    b = write(Path(a[0]), Path(a[1]))
    print(f"{len(b['strata'])} stratum rows written to {a[1]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
