#!/usr/bin/env python3
"""Validate a summary.json v2, v3, v5, v6 or v7 against its schema (schemas/summary.v2.json, summary.v3.json, summary.v5.json,
summary.v6.json, summary.v7.json).

Each $refs its fidelity record's schema (schemas/fidelity.v2.json for v2; v3 defines none: the per-point record is the substrate's) by its $id,
so the validator is given a registry holding it. v2 is what snapshots published before grades
hold; they never change (COV-8), and are checked as they were. Beyond the schema, for both: the
coverage counts match the lists, no point is both scored and not scored, every not-scored
record's identity hashes to its point_id, and the matrix agrees with itself (tree_problems:
metrics recompute from points, labels match their rows, one point per concurrency per sweep).
v2 also: not_scored_reasons count the not-scored codes, every build is measured from the
snapshot's own vllm_ref, and an exact build sits within its vllm_max_distance. v3 and v5 also: every
point's grade agrees with its release and the engine release (grade.check: COV-4 to COV-6),
the headline and coverage recompute from the points and every figure under the minimum is "too
few points" (COV-11), the grade counts sum to the total (COV-1), and no failed point is other
than a runner limit (COV-8). v5 also: the `decisions` block's figures agree with its counts (decision_problems). Exits non-zero on any problem, never a silent pass.

v1 snapshots keep using orchestrator/validate_summary.py, unchanged.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "orchestrator" / "ingest"))
import contract  # noqa: E402
import interned  # noqa: E402
import legacy_ids  # noqa: E402


def point_id(identity: dict) -> str:
    """The id an identity hashes to: a ledger unit identity, or the eight-field identity of a
    snapshot published before point ids were unit ids (COV-8)."""
    if isinstance(identity, dict) and "recipe" in identity:
        return legacy_ids.legacy_point_id(identity)
    return contract.point_id(identity)
import assess  # noqa: E402
import backlog as bl  # noqa: E402
import grade as gr  # noqa: E402
from decision_grades import DESCRIPTIVE_MIN_GROUPS  # noqa: E402
import headline as hl  # noqa: E402

SCHEMAS = {2: (REPO / "schemas" / "summary.v2.json", REPO / "schemas" / "fidelity.v2.json"),
           3: (REPO / "schemas" / "summary.v3.json", None),      # v3 defines no fidelity schema: the per-point record is the substrate's (SUB-19)
           5: (REPO / "schemas" / "summary.v5.json", None),      # v5 is v3 plus `decisions`; v4 (coverage.by_source) is never written by the builder
           6: (REPO / "schemas" / "summary.v6.json", None),      # v6 is v5 plus a point's optional estimate/estimate_error_pct
           7: (REPO / "schemas" / "summary.v7.json", None)}      # v7 is v6 plus throughput per GPU as a third metric (#251)


def metrics_of(version: int) -> tuple[str, ...]:
    """The metrics a summary of this schema version carries: v7 adds throughput per GPU (#251) to TTFT and TPOT."""
    return ("ttft", "tpot", "tput") if version >= 7 else ("ttft", "tpot")


def validator(version: int):
    import jsonschema
    from referencing import Registry, Resource
    schema, fidelity = SCHEMAS[version]
    reg = Registry()
    if fidelity is not None:
        fid = json.loads(fidelity.read_text())
        reg = reg.with_resource(fid["$id"], Resource.from_contents(fid))
    return jsonschema.Draft7Validator(json.loads(schema.read_text()), registry=reg)


def points(doc: dict) -> list[dict]:
    return [p for m in doc.get("matrix", []) for w in m.get("rows", []) for g in w.get("rows", [])
            for t in g.get("rows", []) for p in t.get("rows", [])]


def problems(doc: dict) -> list[str]:
    version = doc.get("schema_version")
    if version not in SCHEMAS:
        return [f"schema_version is {version!r}, expected one of {sorted(SCHEMAS)}"]
    out = []
    for e in sorted(validator(version).iter_errors(doc), key=lambda e: list(e.path))[:25]:
        out.append(f"at {'/'.join(str(p) for p in e.path) or '(root)'}: {e.message[:300]}")
    if out:
        return out
    pts, ns, cov = points(doc), doc["not_scored"], doc["coverage"]
    if version == 2:
        if cov["scored"] != len(pts):
            out.append(f"coverage.scored {cov['scored']} != {len(pts)} points in the matrix")
        if cov["not_scored"] != len(ns):
            out.append(f"coverage.not_scored {cov['not_scored']} != {len(ns)} not_scored records")
        want = dict(sorted(Counter(c for n in ns for c in sorted({r.split(":", 1)[0] for r in n["reasons"]})).items()))
        if cov["not_scored_reasons"] != want:
            out.append(f"coverage.not_scored_reasons {cov['not_scored_reasons']} != the not_scored codes {want}")
    else:
        out += _v3_problems(doc, pts)
    if "decisions" in doc:
        out += decision_problems(doc["decisions"], len(pts), doc["coverage"])
    scored = [p["point_id"] for p in pts]
    if len(set(scored)) != len(scored):
        out.append("a point_id appears twice in the matrix")
    both = set(scored) & {n["point_id"] for n in ns}
    if both:
        out.append(f"{len(both)} point(s) both scored and not scored")
    # Folded repeat runs: each shown point lists itself among its runs, a run appears once, and
    # the shown measured value is the runs' mean.
    folded = []
    for p in pts:
        rs = p.get("repeats") or []
        if not rs:
            continue
        ids = [r["point_id"] for r in rs]
        if p["point_id"] != min(ids):
            out.append(f"{p['point_id'][:12]}: a folded point's id must be the smallest of its runs'")
        folded += [i for i in ids if i != p["point_id"]]
        for m in ("ttft_ms", "tpot_ms") + (("tput_per_gpu",) if version >= 7 else ()):
            vals = [r["measured"].get(m) for r in rs]
            if m == "tput_per_gpu":
                # A run without a throughput is left out of the mean (build_summary_v2.merge_repeats).
                vals = [x for x in vals if x is not None]
            shown = (p.get("measured") or {}).get(m)
            if vals and None not in vals and shown is not None and abs(sum(vals) / len(vals) - shown) > METRIC_TOLERANCE:
                out.append(f"{p['point_id'][:12]}: measured {m} {shown} isn't the mean of its runs")
    if len(folded) != len(set(folded)) or set(folded) & (set(scored) | {n["point_id"] for n in ns}):
        out.append("a folded repeat run also appears as another point")
    if cov.get("repeat_runs_folded", 0) != len(folded):
        out.append(f"coverage.repeat_runs_folded {cov.get('repeat_runs_folded', 0)} != {len(folded)} folded runs")
    prov = doc.get("provenance") or {}
    ref, window = prov.get("vllm_ref"), prov.get("vllm_max_distance")
    for p in pts:
        b = p["fidelity"]["build"]
        if ref and b["ref"] != ref:
            out.append(f"{p['point_id'][:12]}: build measured from {b['ref']}, not the snapshot's vllm_ref {ref}")
        if b.get("match") == "exact" and window is not None and (b["distance"] is None or abs(b["distance"]) > window):
            out.append(f"{p['point_id'][:12]}: an exact build {b['distance']} commits from {b['ref']} (window {window})")
    for n in ns:
        if point_id(n["identity"]) != n["point_id"]:
            out.append(f"not_scored {n['point_id'][:12]}: identity doesn't hash to its point_id")
    # A scored point's identity must hash to its id too, so summary.json inverts losslessly back
    # to a contract for IX-only merges (Discussion #15, revised 2026-10-25).
    for p in pts:
        if "identity" in p and point_id(p["identity"]) != p["point_id"]:
            out.append(f"scored {p['point_id'][:12]}: identity doesn't hash to its point_id")
    return out + tree_problems(doc)


def _source_problems(prov: dict) -> list[str]:
    """provenance.ground_truth.sources, where present: COV-9 per source (a source is not pulled before its own newest
    measurement), a source's dates in order, and the dump and the API feed on their own sides of the dump's cutoff."""
    out = []
    srcs = prov["ground_truth"].get("sources") or []
    ids = [x["id"] for x in srcs]
    if len(set(ids)) != len(ids):
        out.append(f"ground_truth.sources lists a source twice: {ids}")
    for x in srcs:
        lo, hi, pulled = x["measurement_date_from"], x["measurement_date_through"], x["pulled_at"][:10]
        if (lo is None) != (hi is None) or (lo and hi and lo > hi):
            out.append(f"source {x['id']}: measurement dates {lo}..{hi} are not a range")
        if hi and pulled < hi:
            out.append(f"source {x['id']} pulled {pulled}, before its newest measurement {hi} (COV-9)")
        cut = x.get("cutoff")
        if x["id"] == "dump":
            if not cut or x["ref"] != f"db-dump/{cut}":
                out.append(f"source dump: ref {x['ref']} is not db-dump/<cutoff {cut}>")
            elif hi and hi >= cut:
                out.append(f"source dump: newest measurement {hi} is not before its cutoff {cut}")
        elif cut:
            out.append(f"source {x['id']}: only the dump has a cutoff")
    dump = next((x for x in srcs if x["id"] == "dump"), None)
    api = next((x for x in srcs if x["id"] == "api"), None)
    if dump and api and api["measurement_date_from"] and dump.get("cutoff") and api["measurement_date_from"] < dump["cutoff"]:
        out.append(f"source api: oldest measurement {api['measurement_date_from']} is before the dump's cutoff {dump['cutoff']}")
    return out


def _v3_problems(doc: dict, pts: list[dict]) -> list[str]:
    """What schema v3 adds: the grades, headline, coverage and backlog agree with the points."""
    out = []
    ns, failed, cov = doc["not_scored"], doc["failed"], doc["coverage"]
    prov = doc["provenance"]
    # One engine: its release. Several (provenance.engines): a release per kind, and a point is held to its own engine's.
    engines = {e["kind"]: e["version"] for e in prov.get("engines") or [prov["engine"]]}
    engine = engines if len(engines) > 1 else prov["engine"]["version"]
    if prov["engine"]["kind"] not in engines or engines[prov["engine"]["kind"]] != prov["engine"]["version"]:
        out.append("provenance.engine is not one of provenance.engines")
    # Every graded point, repeats unfolded: each run is an anchor unit of its own.
    runs = []
    for m, w, g, t, p in _leaves(doc):
        for r in p.get("repeats") or [{"point_id": p["point_id"], "identity": p["identity"], "measured": p["measured"]}]:
            runs.append({**p["fidelity"], "point_id": r["point_id"], "build": {"release": p["fidelity"]["run_release"]},
                         "framework": t["framework"], "hardware": r["identity"]["hardware"],
                         "release": p["fidelity"]["run_release"], "grade": p["fidelity"]["grade"],
                         "meas_ttft_us": _us(r["measured"].get("ttft_ms")), "meas_tpot_us": _us(r["measured"].get("tpot_ms")),
                         "pred_ttft_us": _us((p.get("predicted") or {}).get("ttft_ms")),
                         "pred_tpot_us": _us((p.get("predicted") or {}).get("tpot_ms")),
                         "meas_tput_per_gpu": r["measured"].get("tput_per_gpu") or 0.0,
                         "pred_tput_per_gpu": (p.get("predicted") or {}).get("tput_per_gpu") or 0.0})
    g5 = [{**n, "build": {"release": n["run_release"]}, "release": n["run_release"]} for n in ns]
    out += [f"grade: {x}" for x in gr.check(runs + g5 + [{**f, "grade": gr.G5, "g5_reason": {"code": gr.G5_CODES[0]}}
                                                        for f in failed], engine)]
    gt = doc["provenance"]["ground_truth"]
    if gt.get("measurement_date_through") and doc["provenance"]["pulled_at"][:10] < gt["measurement_date_through"]:
        out.append(f"pulled {doc['provenance']['pulled_at'][:10]}, before its newest measurement "
                   f"{gt['measurement_date_through']} (COV-9)")
    out += _source_problems(doc["provenance"])
    sim = doc["provenance"]["simulator"]
    build = lambda s: {k: v for k, v in (s or {}).items() if k != "engine"}
    if any(build(x.get("simulator")) != build(sim) for x in runs + g5 + failed):
        out.append("a point names a simulator other than the provenance's; one build scores a release's points (COV-6)")
    for x in runs + g5 + failed:
        e = (x.get("simulator") or {}).get("engine") or {}
        if engines.get(e.get("kind")) != e.get("version"):
            out.append(f"a point names engine {e.get('kind')} {e.get('version')}, which provenance does not list "
                       f"({sorted(engines.items())}) (COV-6)")
            break
    if cov["graded"] != len(runs):
        out.append(f"coverage.graded {cov['graded']} != {len(runs)} graded points")
    if cov["not_scored"] != len(ns) or cov["failed"] != len(failed):
        out.append(f"coverage not_scored/failed {cov['not_scored']}/{cov['failed']} != {len(ns)}/{len(failed)} records")
    if cov["points"] != len(runs) + len(ns) + len(failed):
        out.append(f"coverage.points {cov['points']} != graded + not scored + failed (COV-1)")
    want = hl.coverage(runs + g5, left_out_records=cov["left_out_records"])
    for k in ("by_engine", "by_engine_release", "by_chip", "by_grade"):
        if cov[k] != want[k]:
            out.append(f"coverage.{k} does not recompute from the points")
    if cov["g5_reasons"] != dict(sorted(Counter(n["g5_reason"]["code"] for n in ns).items())):
        out.append("coverage.g5_reasons does not count the not_scored reasons")
    head = doc["headline"]
    out += [f"headline: {x}" for x in hl.check(head)]
    out += [f"COV-11: {x}" for x in hl.check_document(doc)]
    again = hl.headline(runs + g5)
    for m in metrics_of(doc["schema_version"]):
        a, b = head["headline"][m], again["headline"][m]
        if a["n"] != b["n"] or (isinstance(a["mape"], float) != isinstance(b["mape"], float)) or \
                (isinstance(a["mape"], float) and abs(a["mape"] - b["mape"]) > HEADLINE_TOLERANCE):
            out.append(f"headline.{m} {a} does not recompute from the points ({b})")
    for g in gr.GRADED:
        if head["grades"][g]["points"] != again["grades"][g]["points"]:
            out.append(f"headline.grades.{g} counts {head['grades'][g]['points']} points, the matrix {again['grades'][g]['points']}")
    if [e["reason"] for e in doc["backlog"]["top"]] != [r for r, _ in bl.top(runs + g5, len(doc["backlog"]["top"]))]:
        out.append("backlog.top does not recompute from the points")
    if "new_refusal_codes" in doc:
        again = sorted({assess.refusal_code(r.get("subject", "")) for p in doc["not_scored"]
                        for r in p.get("g5_reasons") or [p["g5_reason"]] if r.get("code") == "blis_refused"}
                       - set(assess.KNOWN_REFUSAL_CODES))
        if doc["new_refusal_codes"] != again:
            out.append("new_refusal_codes does not recompute from the not-scored points")
    for f in failed:
        if not set(f["faults"]) <= set(assess.RUNNER_LIMITS):
            out.append(f"failed {f['point_id'][:12]}: {f['faults']} is not a runner limit; nothing may be published (COV-8)")
    return out


UNIT_GRADES = ("f1", "f1_all", "precision", "recall", "order")


def decision_problems(d: dict, shown: int, cov: dict) -> list[str]:
    """What the `decisions` block's schema cannot say: a figure is a mean inside its own interval, a figure over too few groups
    is withheld and names its reason, a share stays in [0, 1], and the counts do not exceed the points the summary scores."""
    out = []
    c = d["counts"]
    if c["points"] > c["scored"] or c["cases"] > c["points"] or c["groups"] > c["cases"]:
        out.append("decisions.counts: the points, cases and groups do not nest")
    if c["scored"] > cov["graded"]:
        out.append(f"decisions.counts.scored {c['scored']} exceeds coverage.graded {cov['graded']}")
    if c["points"] + sum(c["excluded"].values()) != c["scored"]:
        out.append("decisions.counts: the points in cases and the exclusions do not sum to the points scored")
    if c["stage_cases"] > c["cases"]:
        out.append("decisions.counts.stage_cases exceeds the cases")
    for variant, fronts in d["variants"].items():
        if variant == "stage" and c["stage_cases"] == 0:
            out.append("decisions: a stage variant over no stage case")
        for front, grades in fronts.items():
            for name, b in grades.items():
                where = f"decisions.{variant}.{front}.{name}"
                if b["mean"] is None:
                    if b.get("reason") is None or b["lo"] is not None or b["hi"] is not None:
                        out.append(f"{where}: a withheld figure names its reason and has no interval")
                    continue
                if b["n_groups"] < d["min_groups"] or "reason" in b:
                    out.append(f"{where}: a figure over {b['n_groups']} groups, the minimum being {d['min_groups']}")
                if not (b["lo"] - 1e-9 <= b["mean"] <= b["hi"] + 1e-9):
                    out.append(f"{where}: the mean {b['mean']} is outside its interval [{b['lo']}, {b['hi']}]")
                if name in UNIT_GRADES and not (-1e-9 <= b["lo"] and b["hi"] <= 1 + 1e-9):
                    out.append(f"{where}: a share outside [0, 1]")
                if b["approximate"] != (b["n_groups"] < 30):
                    out.append(f"{where}: approximate does not follow the 30-group rule (design 11.8)")
    for variant, fronts in d.get("pooled", {}).items():
        for front, grades in fronts.items():
            for name, b in grades.items():
                where = f"decisions.pooled.{variant}.{front}.{name}"
                if b["mean"] is None:
                    if b.get("reason") is None or b["lo"] is not None or b["hi"] is not None:
                        out.append(f"{where}: a withheld figure names its reason and has no interval")
                elif name in UNIT_GRADES and not (-1e-9 <= b["lo"] and b["hi"] <= 1 + 1e-9 and -1e-9 <= b["mean"] <= 1 + 1e-9):
                    out.append(f"{where}: a share outside [0, 1]")
    for variant, fronts in d.get("order_descriptive", {}).items():
        for front, b in fronts.items():
            where = f"decisions.order_descriptive.{variant}.{front}"
            if b["n_groups"] >= d["min_groups"]:
                out.append(f"{where}: a descriptive figure over {b['n_groups']} groups, which is a headline figure")
            if b["correct"] > b["pairs"] or abs(b["mean"] - b["correct"] / b["pairs"]) > 1e-9:
                out.append(f"{where}: the share is not the named pairs over the ordered pairs")
            if b["lo"] > b["hi"]:
                out.append(f"{where}: the interval is reversed")
    for variant, fronts in d.get("pooled_descriptive", {}).items():
        for front, grades in fronts.items():
            for name, b in grades.items():
                where = f"decisions.pooled_descriptive.{variant}.{front}.{name}"
                if b["n_groups"] < DESCRIPTIVE_MIN_GROUPS:
                    out.append(f"{where}: a descriptive figure over {b['n_groups']} groups, fewer than {DESCRIPTIVE_MIN_GROUPS}")
                if b["n_groups"] >= d["min_groups"]:
                    out.append(f"{where}: a descriptive figure over {b['n_groups']} groups, which is a headline figure")
                if b["lo"] > b["hi"]:
                    out.append(f"{where}: the interval is reversed")
                if name == "f1" and not (-1e-9 <= b["lo"] and b["hi"] <= 1 + 1e-9 and -1e-9 <= b["mean"] <= 1 + 1e-9):
                    out.append(f"{where}: a share outside [0, 1]")
                withheld = d.get("pooled", {}).get(variant, {}).get(front, {}).get(name)
                if withheld is not None and withheld.get("mean") is not None:
                    out.append(f"{where}: given beside a headline figure, which is not withheld")
    if "cases" in d:
        if len(d["cases"]) != c["cases"]:
            out.append(f"decisions.cases holds {len(d['cases'])} cases, counts.cases says {c['cases']}")
        if sum(len(k["points"]) for k in d["cases"]) != c["points"]:
            out.append("decisions.cases: the points do not add up to counts.points")
        if sum(1 for k in d["cases"] if "stage" in k["fronts"]["XI"]) != c["stage_cases"]:
            out.append("decisions.cases: the cases with a stage do not add up to counts.stage_cases")
        for k in d["cases"]:
            n = len(k["points"])
            for f, lists in k["fronts"].items():
                if any(i >= n for v in lists.values() for i in v):
                    out.append(f"decisions.cases {k['key']}: a front names a point that is not in the case")
    return out


def _leaves(doc: dict):
    for m in doc.get("matrix", []):
        for w in m.get("rows", []):
            for g in w.get("rows", []):
                for t in g.get("rows", []):
                    for p in t.get("rows", []):
                        yield m, w, g, t, p


def _us(ms):
    return None if ms is None else float(ms) * 1000.0


# Points carry measured and predicted values rounded to 4 decimals of a millisecond, so a headline
# recomputed from them agrees with the one built from the contract to within this many points of
# percentage error.
HEADLINE_TOLERANCE = 1e-2


# Stored metrics are means of unrounded errors; points carry them rounded to 4 decimals, so a
# recomputation from the points agrees to within half a unit in the 4th place.
METRIC_TOLERANCE = 1e-3
TIERS = ("measured_or_resolved", "all")


def _mean_abs(values):
    vals = [abs(v) for v in values if v is not None]
    return (sum(vals) / len(vals) if vals else None), len(vals)


def recompute(pts: list[dict], tier: str, metrics: tuple[str, ...] = ("ttft", "tpot")) -> dict:
    """A metric block's mape/shape from its points, as build_summary.aggregate computes it."""
    if tier == "measured_or_resolved":
        pts = [p for p in pts if p["tier"] == "measured_or_resolved"]
    out = {}
    for kind, get in (("mape", lambda p, m: (p.get("error_pct") or {}).get(m)),
                      ("shape", lambda p, m: (p.get("shape") or {}).get(m))):
        figs = {m: _mean_abs([get(p, m) for p in pts]) for m in metrics}
        out[kind] = {**{m: f[0] for m, f in figs.items()}, "n": max(f[1] for f in figs.values())}
    return out


def _tier_pts(pts: list[dict], tier: str) -> list[dict]:
    return [p for p in pts if tier == "all" or p["tier"] == "measured_or_resolved"]


def _get(p: dict, kind: str, m: str):
    return (p.get("error_pct" if kind == "mape" else "shape") or {}).get(m)


def _metric_problems(where: str, node: dict, pts: list[dict], doc_version: int = 2) -> list[str]:
    out = []
    if node["coverage"]["scored"] != len(pts):
        out.append(f"{where}: coverage.scored {node['coverage']['scored']} != its {len(pts)} points")
    for tier in TIERS:
        want, got = recompute(pts, tier, metrics_of(doc_version)), node["metrics"][tier]
        for kind in ("mape", "shape"):
            if got[kind]["n"] != want[kind]["n"]:
                out.append(f"{where}: {tier} {kind} n {got[kind]['n']} != {want[kind]['n']} from its points")
            for m in metrics_of(doc_version):
                a, b = got[kind][m], want[kind][m]
                if doc_version >= 3 and a == hl.TOO_FEW:
                    # Published as too few points: the points under it must be fewer than the minimum.
                    if sum(1 for p in _tier_pts(pts, tier) if _get(p, kind, m) is not None) >= hl.MIN_POINTS:
                        out.append(f"{where}: {tier} {kind}.{m} is 'too few points' over enough points")
                    continue
                if doc_version >= 3 and b is not None and \
                        sum(1 for p in _tier_pts(pts, tier) if _get(p, kind, m) is not None) < hl.MIN_POINTS:
                    out.append(f"{where}: {tier} {kind}.{m} is a number over fewer than {hl.MIN_POINTS} points (COV-11)")
                    continue
                if (a is None) != (b is None) or (a is not None and abs(a - b) > METRIC_TOLERANCE):
                    out.append(f"{where}: {tier} {kind}.{m} {a} != {b} from its points")
    return out


def _spec(method) -> str | None:
    return None if method in (None, "", "none") else method


def tree_problems(doc: dict) -> list[str]:
    """The matrix agrees with itself: every level's metrics recompute from the points under it;
    a deployment row's label states its precision and drafter, and is unique within its GPU; a
    GPU states a precision only if all its rows share it; within a row, a sweep has one point per
    concurrency and its lowest one is the trend's anchor (no trend); a sweep lives in one row."""
    out = []
    pts_of = lambda n: points({"matrix": [n]}) if n["level"] == "model" else (  # noqa: E731
        [p for g in n["rows"] for t in g["rows"] for p in t["rows"]] if n["level"] == "workload" else
        [p for t in n["rows"] for p in t["rows"]] if n["level"] == "gpu" else n["rows"])
    # v2 counts the matrix's points as coverage.scored; v3 counts graded anchor units, so the
    # matrix's own count (repeats folded) is what its totals cover.
    shown = doc["coverage"]["scored"] if doc["schema_version"] == 2 else len(points(doc))
    v = doc["schema_version"]
    out += _metric_problems("totals", {"coverage": {"scored": shown}, "metrics": doc["totals"]}, points(doc), v)
    row_of_sweep: dict = {}
    for m in doc["matrix"]:
        out += _metric_problems(f"{m['model']}", m, pts_of(m), v)
        for w in m["rows"]:
            out += _metric_problems(f"{m['model']} › {w['label']}", w, pts_of(w), v)
            for g in w["rows"]:
                gw = f"{m['model']} › {w['label']} › {g['label']}"
                out += _metric_problems(gw, g, pts_of(g), v)
                labels = [t["label"] for t in g["rows"]]
                if len(labels) != len(set(labels)):
                    out.append(f"{gw}: two deployment rows share a label")
                if g.get("precision") is not None and any(t.get("precision") != g["precision"] for t in g["rows"]):
                    out.append(f"{gw}: GPU precision {g['precision']} but a row has another")
                for t in g["rows"]:
                    tw = f"{gw} › {t['label']}"
                    out += _metric_problems(tw, t, t["rows"], v)
                    # "<parallelism> · <precision>[ · <drafter>][ · vLLM <version>]"
                    label = t["label"].split(" · vLLM ", 1)[0]
                    spec = _spec(t.get("spec_method"))
                    want = f" · {t.get('precision')}" + (f" · {spec}" if spec else "")
                    if not label.endswith(want):
                        out.append(f"{tw}: label doesn't state the row's precision and drafter ({want.lstrip(' ·')})")
                    by_sweep: dict = {}
                    for p in t["rows"]:
                        by_sweep.setdefault(p["sweep_id"], []).append(p)
                    for sid, sp in by_sweep.items():
                        if row_of_sweep.setdefault(sid, tw) != tw:
                            out.append(f"sweep {sid} is split across rows {row_of_sweep[sid]!r} and {tw!r}")
                        concs = [p["concurrency"] for p in sp]
                        if len(concs) != len(set(concs)):
                            out.append(f"{tw}: sweep {sid} has two points at one concurrency")
                        shaped = [p for p in sp if p.get("shape") is not None]
                        if shaped:
                            anchor = min(shaped, key=lambda p: p["concurrency"])
                            if any(v is not None for v in anchor["shape"].values()):
                                out.append(f"{tw}: sweep {sid}'s lowest concurrency has a trend value; it's the anchor")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("summary", nargs="+")
    a = ap.parse_args(argv)
    bad = 0
    for path in a.summary:
        found = problems(interned.load(path))
        if found:
            bad += 1
            print(f"INVALID: {path}", file=sys.stderr)
            for p in found:
                print(f"  {p}", file=sys.stderr)
        else:
            print(f"VALID: {path} conforms to schema_version {json.loads(Path(path).read_text())['schema_version']}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
