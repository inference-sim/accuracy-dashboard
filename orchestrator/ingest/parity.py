"""Parity of `blis estimate` with `blis run`, per regime, for one BLIS release.

The scorer (score.py, `--estimate`) runs `blis estimate` beside the `blis replay` it always runs, from the same scenario and
the same frame, and records both Results' figures on the point's facets (`parity`). This module turns those records into a
table that a search tool reads as the error of its fast evaluator, and that the page shows.

What is compared is one BLIS producer with another, on the Result figures both write with one definition at cluster scope:
`ttft_mean_ms`, `tpot_mean_ms` and `total_tokens_per_second_per_gpu`. No measured value is read, held or published: the table
is a statement about the two evaluators and holds nothing of the benchmark data (X12; the licence of a source never limits it).

Two kinds of error, each a natural logarithm, per objective:

* level: log(estimate / run) at one point;
* difference: for two configurations of one decision case at the same concurrency, the estimate's log-ratio of the two points
  minus the run's, log(est_a / est_b) - log(run_a / run_b). What a choice between configurations rests on is this, and a bias
  the estimate has at every point of a case cancels in it.

The statistics are the median, p90, p99 and maximum of the absolute error, with the number of points (or pairs) behind each
and the median of the signed error (its bias). A quantile is the linear interpolation between order statistics (the
"type 7" quantile). Cells are by the estimate's regime, the dataset (the workload, `<isl>:<osl>`) and the engine, and
the table also holds each dimension's margin and the whole.

A regime is the estimate's `evaluator.regime` with every number written `N` (the Result states it in words, with the
figures of the point in them: "one vllm instance under a closed loop of 32 clients" is one regime for every concurrency).
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from itertools import combinations
from pathlib import Path

SCHEMA = 1
FORMAT = "parity-1"
INDEX_FORMAT = "parity-index-1"
INDEX = "index.json"
OBJECTIVES = ("ttft", "tpot", "throughput")
# The Result figure each objective is read from, at cluster scope (result.figure).
FIGURES = {"ttft": "ttft_mean_ms", "tpot": "tpot_mean_ms", "throughput": "total_tokens_per_second_per_gpu"}
ANY = "*"
MIXED = "mixed"
DIMENSIONS = ("regime", "dataset", "engine")
STATS = ("median", "p90", "p99", "max")
DEFINITION = {
    "level": "log(estimate / run) at one point, natural logarithm",
    "difference": "log(est_a / est_b) - log(run_a / run_b) for two configurations of a decision case at the same concurrency",
    "statistics": "median, p90, p99 and max of the absolute error (linear-interpolation quantiles); bias is the median of "
                  "the signed error; n is the number of points or pairs",
    "objectives": dict(FIGURES),
    "regime": "the estimate's evaluator.regime with each number written N",
    "dataset": "the workload, <isl>:<osl>",
    "mixed": "a pair of points whose regimes (or engines) differ",
    "timed": "a point the estimate answered by the timed form is counted and in no error: that form is run's own event loop",
    "run": "the same build's `blis replay` of the point's recorded requests, which is run's event loop on them",
    "measured_values": "none: the table compares two BLIS evaluators and holds no benchmark value",
}


class ParityError(ValueError):
    pass


# ----------------------------------------------------------------------------------------------------- the point record

def _positive(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v > 0


def regime_of(text: str) -> str:
    """The regime, with every number written N."""
    return re.sub(r"\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", "N", " ".join(str(text).split()))


def figures_of(doc: dict) -> dict:
    """The three objectives' figures of a Result, by objective; an objective the Result lacks (or states at another scope, or
    not positive) is None."""
    out = {}
    for obj, metric in FIGURES.items():
        f = (doc.get("metrics") or {}).get(metric)
        ok = isinstance(f, dict) and f.get("scope") == "cluster" and _positive(f.get("value"))
        out[obj] = float(f["value"]) if ok else None
    return out


def record_of(run_doc: dict, estimate_doc: dict | None, *, case, config, conc, engine, dataset,
              refused: str | None = None) -> dict:
    """The `parity` entry of a scored single-turn point's facets. `estimate_doc` is the validated Result of `blis estimate`,
    or None with `refused` naming why there is none."""
    rec = {"schema": SCHEMA, "case": case, "config": config, "conc": int(conc), "engine": engine, "dataset": dataset,
           "run": figures_of(run_doc)}
    if estimate_doc is None:
        rec["estimate"] = {"refused": refused or "estimate_refused"}
        return rec
    ev = estimate_doc.get("evaluator") or {}
    rec["estimate"] = {**figures_of(estimate_doc), "form": ev.get("form"), "regime": ev.get("regime"), "path": ev.get("path")}
    return rec


def record_problems(rec) -> list[str]:
    """Why a facets `parity` entry is malformed; empty when it reads."""
    if not isinstance(rec, dict):
        return ["not an object"]
    out = []
    if rec.get("schema") != SCHEMA:
        out.append(f"schema is not {SCHEMA}")
    for k in ("case", "config"):
        if rec.get(k) is not None and not (isinstance(rec.get(k), str) and rec[k]):
            out.append(f"{k} is neither a label nor null")
    if not isinstance(rec.get("conc"), int) or isinstance(rec.get("conc"), bool) or rec["conc"] < 1:
        out.append("conc is not a positive integer")
    for k in ("engine", "dataset"):
        if not isinstance(rec.get(k), str) or not rec[k]:
            out.append(f"{k} is not a label")
    for side in ("run", "estimate"):
        d = rec.get(side)
        if not isinstance(d, dict):
            out.append(f"{side} is not an object")
            continue
        if side == "estimate" and "refused" in d:
            if set(d) != {"refused"} or not isinstance(d["refused"], str) or not d["refused"]:
                out.append("estimate refused is not a reason alone")
            continue
        for o in OBJECTIVES:
            if o not in d or not (d[o] is None or _positive(d[o])):
                out.append(f"{side}.{o} is neither a positive number nor null")
        if side == "estimate" and not (isinstance(d.get("regime"), str) and d["regime"]):
            out.append("estimate.regime is not stated")
    return out


# --------------------------------------------------------------------------------------------------------- statistics

def quantile(sorted_values: list[float], q: float) -> float:
    """The linear-interpolation quantile (type 7) of an ascending list."""
    n = len(sorted_values)
    if n == 0:
        raise ParityError("a quantile of nothing")
    h = (n - 1) * q
    lo = math.floor(h)
    hi = min(lo + 1, n - 1)
    return sorted_values[lo] + (h - lo) * (sorted_values[hi] - sorted_values[lo])


def stats_of(errors: list[float]) -> dict:
    """n, the quantiles of the absolute error and the bias of a list of signed errors."""
    a = sorted(abs(e) for e in errors)
    s = sorted(errors)
    return {"n": len(errors), "median": round(quantile(a, 0.5), 6), "p90": round(quantile(a, 0.9), 6),
            "p99": round(quantile(a, 0.99), 6), "max": round(a[-1], 6), "bias": round(quantile(s, 0.5), 6)}


# --------------------------------------------------------------------------------------------------------------- errors

TIMED = "timed"


def _answered(rec: dict) -> bool:
    return "refused" not in (rec.get("estimate") or {})


def _compared(rec: dict) -> bool:
    """A point that says something of the estimate's error: one the estimate answered by its reduced form. The timed form is
    the event loop `blis run` and `blis replay` drive, so its Result is the run's own and its error is zero by construction;
    it is counted and left out of every error."""
    return _answered(rec) and (rec["estimate"].get("form") != TIMED)


def level_errors(records: list[dict]) -> list[dict]:
    """One error per point and objective that both evaluators answered: {objective, regime, dataset, engine, error}."""
    out = []
    for r in records:
        if not _compared(r):
            continue
        reg = regime_of(r["estimate"]["regime"])
        for o in OBJECTIVES:
            run, est = r["run"].get(o), r["estimate"].get(o)
            if _positive(run) and _positive(est):
                out.append({"objective": o, "regime": reg, "dataset": r["dataset"], "engine": r["engine"],
                            "error": math.log(est / run)})
    return out


def difference_errors(records: list[dict]) -> tuple[list[dict], int, int]:
    """One error per pair of configurations of a case at one concurrency and objective; the number of
    (case, configuration, concurrency) places left out because two points held them (the pair would be ambiguous); and the
    number of pairs formed. A point the estimate did not answer, or one with no case or configuration, is in no pair."""
    places: dict[tuple, list[dict]] = {}
    for r in records:
        if _compared(r) and r.get("case") and r.get("config"):
            places.setdefault((r["case"], r["conc"], r["config"]), []).append(r)
    ambiguous = sum(1 for v in places.values() if len(v) > 1)
    by_load: dict[tuple, list[dict]] = {}
    for (case, conc, _), v in sorted(places.items()):
        if len(v) == 1:
            by_load.setdefault((case, conc), []).append(v[0])
    out, pairs = [], 0
    for (_case, _conc), pts in sorted(by_load.items()):
        for a, b in combinations(sorted(pts, key=lambda r: r["config"]), 2):
            pairs += 1
            ra, rb = regime_of(a["estimate"]["regime"]), regime_of(b["estimate"]["regime"])
            engine = a["engine"] if a["engine"] == b["engine"] else MIXED
            for o in OBJECTIVES:
                vals = (a["run"].get(o), b["run"].get(o), a["estimate"].get(o), b["estimate"].get(o))
                if all(_positive(v) for v in vals):
                    out.append({"objective": o, "regime": ra if ra == rb else MIXED, "dataset": a["dataset"],
                                "engine": engine,
                                "error": math.log(vals[2] / vals[3]) - math.log(vals[0] / vals[1])})
    return out, ambiguous, pairs


# ---------------------------------------------------------------------------------------------------------------- table

# The cells a table holds: the whole, each dimension's margin, and the full cross.
_SHAPES = ((), *((d,) for d in DIMENSIONS), DIMENSIONS)


def cells(errors: list[dict]) -> list[dict]:
    """The table's cells, ordered by objective, then shape, then the cell's labels."""
    out = []
    for obj in OBJECTIVES:
        mine = [e for e in errors if e["objective"] == obj]
        for shape in _SHAPES:
            groups: dict[tuple, list[float]] = {}
            for e in mine:
                groups.setdefault(tuple(e[d] for d in shape), []).append(e["error"])
            for key in sorted(groups):
                label = {d: ANY for d in DIMENSIONS}
                label.update(zip(shape, key))
                out.append({"objective": obj, **label, **stats_of(groups[key])})
    return out


def build(records: list[dict], *, release: str, commit: str | None = None, harness_commit: str | None = None) -> dict:
    """The parity document of one release from the facets `parity` entries of its scored points."""
    for r in records:
        bad = record_problems(r)
        if bad:
            raise ParityError(f"a parity record is malformed: {'; '.join(bad)}")
    lv = level_errors(records)
    df, ambiguous, pairs = difference_errors(records)
    refused = Counter(r["estimate"]["refused"] for r in records if not _answered(r))
    answered = [r for r in records if _answered(r)]
    return {
        "format": FORMAT, "schema": SCHEMA,
        "release": release, "commit": commit, "harness_commit": harness_commit,
        "definition": DEFINITION,
        "counts": {"points": len(records), "answered": len(answered),
                   "refused": dict(sorted(refused.items())),
                   "timed_not_compared": sum(1 for r in answered if r["estimate"].get("form") == TIMED),
                   "forms": dict(sorted(Counter(str(r["estimate"].get("form")) for r in answered).items())),
                   "difference_pairs": pairs,
                   "difference_places_ambiguous": ambiguous},
        "level": cells(lv),
        "difference": cells(df),
    }


# -------------------------------------------------------------------------------------------------------- publication

CSV_HEADER = ["kind", "objective", "regime", "dataset", "engine", "n", "median", "p90", "p99", "max", "bias"]


def to_csv(doc: dict) -> str:
    """The table as CSV, one row per cell, level cells then difference cells."""
    def cell(v):
        s = str(v)
        return '"' + s.replace('"', '""') + '"' if any(c in s for c in ',"\n') else s
    lines = [",".join(CSV_HEADER)]
    for kind in ("level", "difference"):
        for c in doc[kind]:
            lines.append(",".join(cell(v) for v in (kind, c["objective"], c["regime"], c["dataset"], c["engine"], c["n"],
                                                    c["median"], c["p90"], c["p99"], c["max"], c["bias"])))
    return "\n".join(lines) + "\n"


def _version_key(tag: str):
    m = re.fullmatch(r"v?(\d+)\.(\d+)\.(\d+)(.*)", tag)
    # A pre-release suffix sorts before the release it precedes.
    return (int(m[1]), int(m[2]), int(m[3]), m[4] == "", m[4]) if m else (-1, 0, 0, False, tag)


def publish(doc: dict, directory: Path) -> list[Path]:
    """Write `parity-<release>.json` and `.csv` into `directory` and add the release to its index.json (newest release last).
    A release written again replaces its files and its index entry."""
    import atomic_write as aw
    rel = doc["release"]
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", rel or ""):
        raise ParityError(f"the release {rel!r} is not a name a file can carry")
    directory = Path(directory)
    jpath, cpath = directory / f"parity-{rel}.json", directory / f"parity-{rel}.csv"
    aw.write_text(jpath, json.dumps(doc, indent=1, sort_keys=False) + "\n")
    aw.write_text(cpath, to_csv(doc))
    ipath = directory / INDEX
    try:
        index = json.loads(ipath.read_text())
        if index.get("format") != INDEX_FORMAT:
            raise ParityError(f"{ipath} is not a {INDEX_FORMAT} document")
        rows = [r for r in index["releases"] if r["release"] != rel]
    except FileNotFoundError:
        rows = []
    rows.append({"release": rel, "json": jpath.name, "csv": cpath.name})
    rows.sort(key=lambda r: _version_key(r["release"]))
    aw.write_text(ipath, json.dumps({"format": INDEX_FORMAT, "releases": rows}, indent=1) + "\n")
    return [jpath, cpath, ipath]
