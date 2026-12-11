#!/usr/bin/env python3
"""Build summary.json v7 from a contract directory (orchestrator/ingest/CONTRACT.md).

Input: a contract directory -- points.csv, fidelity.jsonl, facets.json, not_scored.jsonl,
failed.jsonl, provenance.json. Output: summary.json v7 (schemas/summary.v7.json).

The tree's arithmetic is v1's, imported from build_summary rather than copied: per-point error,
sweep shape re-anchored at the lowest surviving concurrency, every level averaging |point
errors|, and the self-consistency oracle. Each point carries its identity, measured date and
fidelity record with its grade; a G1 point is in the strict tier (measured_or_resolved), every
other graded point in "all" only. Repeated InferenceX runs of one measurement (same deployment,
concurrency, day and BLIS inputs) are shown as one point in the tree (merge_repeats).

At the top (design §11.3, §11.6): the headline over every graded point, G1 to G4, with each
grade's share and accuracy and every figure's point count (headline.headline, COV-11);
coverage by engine, engine release, chip and grade (headline.coverage, COV-7); the G5 and
failed points; and the ten most common reasons a point is not G1 (backlog.top). The headline
and coverage count every point of the contract, repeats included: each is one anchor unit.

When the contract holds decision_cases.json (decision_cases.py, written by `cli.py decide`), the summary carries a `decisions`
block: the decision grades aggregated over cases and model-chip groups (decision_grades.py), the counts and the stage's artifact.
Without the file the key is absent. Each case is also published as a view for the page: its points' configuration, concurrency and
measured and predicted objectives, and the points on each front, with no unit id. No decision grade of one case is published (design 15.6).

A contract holding a failed point whose fault is not a runner limit is refused: such a run has
not finished scoring, and publishes nothing (COV-8; CONTRACT.md, Failed points).

Usage:
    python3 orchestrator/build_summary_v2.py --contract DIR --out summary.json \
        [--generated-at ISO] [--evaluator-commit SHA]
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from collections import Counter, OrderedDict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "ingest"))
import assess  # noqa: E402
import backlog as bl  # noqa: E402
import build_summary as v1  # noqa: E402
import contract  # noqa: E402
import decision_cases as dcs  # noqa: E402
import grade as gr  # noqa: E402
import headline as hl  # noqa: E402

# 5: v3 plus the `decisions` block (schemas/summary.v5.json). v4 (v3 plus coverage.by_source, the configiq source) is a schema of
# its own and no builder writes it. 6: v5 plus a point's optional estimate/estimate_error_pct (schemas/summary.v6.json) -- blis
# estimate's figure beside blis replay's predicted/error_pct. 7: v6 plus throughput per GPU (#251) as a third metric beside TTFT
# and TPOT, on every point and in every metric block and headline figure (schemas/summary.v7.json).
SCHEMA_VERSION = 7
BACKLOG_TOP = 10


class ContractError(RuntimeError):
    """The contract directory isn't valid; never build a summary from it."""


def tier(grade: str) -> str:
    """The tree's tier for a grade: G1 is the strict tier, every other graded point is in "all"."""
    if grade not in gr.GRADED:
        raise ContractError(f"a scored point is graded {grade!r}")
    return "measured_or_resolved" if grade == gr.G1 else "all"


def read_points(directory: Path, fidelity: dict) -> list[dict]:
    """points.csv rows with numbers parsed, each tiered by its grade."""
    with open(directory / contract.POINTS_CSV, newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames != contract.POINTS_HEADER:
            raise ContractError(f"{contract.POINTS_CSV} header {reader.fieldnames} != {contract.POINTS_HEADER}")
        rows = []
        for r in reader:
            r["concurrency"] = int(r["concurrency"])
            for k in ("meas_tpot_us", "pred_tpot_us", "meas_ttft_us", "pred_ttft_us",
                      "estimate_tpot_us", "estimate_ttft_us", *contract.TPUT_COLUMNS):
                r[k] = float(r[k])
            r["tier"] = tier(fidelity[r["point_id"]]["grade"])
            rows.append(r)
    return rows


def _lines(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


MEAS_KEYS = ("meas_ttft_us", "meas_tpot_us", "meas_tput_per_gpu")
PRED_KEYS = ("pred_ttft_us", "pred_tpot_us", "pred_tput_per_gpu")


def merge_repeats(rows: list[dict], facets: dict, fidelity: dict) -> tuple[list[dict], dict]:
    """Fold repeated InferenceX runs into one measurement.

    Two runs are repeats when they are one deployment row (scenario, build, drafter, workload),
    at one concurrency, on one day, and BLIS was given exactly the same inputs for both (the
    whole fidelity record) and so predicted the same: InferenceX ran the same experiment twice
    (e.g. two recipe rows whose engines logged identical settings). They become one point whose
    measured value is the runs' mean, carrying every run in `repeats`. The InferenceX sweeps they
    came from are joined into one curve for the trend; if that would put two different points at
    one concurrency, nothing in that group of sweeps is merged. Runs on different days, or with
    different inputs, stay separate points. Returns (rows, {point_id: [runs]}) where each kept
    point's id is the smallest of its runs'."""
    def key(r):
        f = facets[r["point_id"]]
        rec = {k: v for k, v in fidelity[r["point_id"]].items() if k != "point_id"}
        return (f["model"], f["workload"], f["gpu"], f["scenario"], f["label"], f.get("vllm_version") or "",
                f["spec_method"] or "none", r["concurrency"], r["measured_date"],
                contract.canonical_dumps(rec), tuple(r[k] for k in PRED_KEYS))
    groups = _group(sorted(rows, key=lambda r: r["point_id"]), key)
    # Join the sweeps of each merge (union-find on sweep ids).
    parent: dict = {}

    def find(s):
        parent.setdefault(s, s)
        while parent[s] != s:
            parent[s] = parent[parent[s]]
            s = parent[s]
        return s
    for g in groups.values():
        sids = sorted({facets[r["point_id"]]["sweep_id"] for r in g})
        for s in sids[1:]:
            parent[find(s)] = find(sids[0])
    # A joined curve must still hold one point per concurrency once merged; else undo it.
    by_curve: dict = {}
    for g in groups.values():
        by_curve.setdefault(find(facets[g[0]["point_id"]]["sweep_id"]), []).append(g)
    bad = {c for c, gs in by_curve.items()
           if len([g[0]["concurrency"] for g in gs]) != len({g[0]["concurrency"] for g in gs})}
    out, runs = [], {}
    for g in groups.values():
        curve = find(facets[g[0]["point_id"]]["sweep_id"])
        if len(g) == 1 or curve in bad:
            for r in g:
                r["_curve"] = facets[r["point_id"]]["sweep_id"] if curve in bad else curve
                out.append(r)
            continue
        kept = dict(g[0])
        for k in MEAS_KEYS:
            # A run without the figure (0.0, absent) is left out of its mean, as score.measured leaves a measurement out.
            vals = [r[k] for r in g if r[k] > 0]
            kept[k] = sum(vals) / len(vals) if vals else 0.0
        kept["_curve"] = curve
        # Each run keeps its own identity (not just the shown point's), so a folded repeat inverts
        # losslessly back to one contract row per run -- the merge reads summary.json as its store.
        runs[kept["point_id"]] = [{"point_id": r["point_id"], "identity": facets[r["point_id"]]["identity"],
                                   "measured": {"ttft_ms": _ms(r["meas_ttft_us"]), "tpot_ms": _ms(r["meas_tpot_us"]),
                                                "tput_per_gpu": v1.rate(r["meas_tput_per_gpu"])}}
                                  for r in g]
        out.append(kept)
    return out, runs


def _ms(us):
    return round(us / 1000.0, 4) if us and us > 0 else None


def enrich(rows: list[dict], facets: dict) -> "OrderedDict[str, list[dict]]":
    """Per-point error and shape, the shape computed within each measured sweep (facets'
    sweep_id), so two dates or two curves never mix into one shape. A sweep is one curve, one
    point per concurrency (the contract validator already refuses anything else); it's checked
    again here because v1's sweep_shape keys by concurrency and would silently keep the last."""
    curve = lambda r: r.get("_curve") or facets[r["point_id"]]["sweep_id"]  # noqa: E731 (merge_repeats' join)
    sweeps: "OrderedDict[str, list[dict]]" = OrderedDict()
    for r in sorted(rows, key=lambda r: (curve(r), r["concurrency"], r["point_id"])):
        sweeps.setdefault(curve(r), []).append(r)
    for sid, pts in sweeps.items():
        concs = [p["concurrency"] for p in pts]
        if len(concs) != len(set(concs)):
            raise ContractError(f"sweep {sid} has two points at one concurrency")
        for p in pts:
            p["sweep_id"] = sid
        for metric in v1.METRICS:
            meas, pred, est = v1.col("meas", metric), v1.col("pred", metric), v1.col("estimate", metric)
            for p in pts:
                p[f"mape_{metric}"] = v1.point_mape(p[pred], p[meas])
                p[f"mape_estimate_{metric}"] = v1.point_mape(p.get(est), p[meas])
            sh = v1.sweep_shape(pts, metric)
            sh_est = v1.sweep_shape(pts, metric, pred_col=est)
            for p in pts:
                p[f"shape_{metric}"] = sh.get(p["concurrency"])
                p[f"shape_estimate_{metric}"] = sh_est.get(p["concurrency"])
        shapeless = len([p for p in pts if p["meas_ttft_us"] > 0 and p["pred_ttft_us"] > 0]) < v1.MIN_SHAPE_POINTS
        shapeless_estimate = len([p for p in pts if p["meas_ttft_us"] > 0 and p.get("estimate_ttft_us", 0) > 0]) < v1.MIN_SHAPE_POINTS
        for p in pts:
            p["_shapeless"] = shapeless
            p["_shapeless_estimate"] = shapeless_estimate
            p["noise_floor_pct"] = None
    return sweeps


def _group(points, keyfn):
    g: "OrderedDict" = OrderedDict()
    for p in points:
        g.setdefault(keyfn(p), []).append(p)
    return g


def metric_pair(points: list[dict]) -> dict:
    """v1's metric blocks over `points`, with every error figure under hl.MIN_POINTS points shown as
    "too few points" (COV-11). A figure's own count is the points that have its value; `n` stays
    the larger of the two metrics' counts, as v1 states it."""
    pair = v1.metric_block_pair(points)
    for tier, block in pair.items():
        pts = [p for p in points if tier == "all" or p["tier"] == "measured_or_resolved"]
        for kind in ("mape", "shape"):
            for m in v1.METRICS:
                if sum(1 for p in pts if p[f"{kind}_{m}"] is not None) < hl.MIN_POINTS:
                    block[kind][m] = hl.TOO_FEW
    return pair


def build_matrix(flat: list[dict], facets: dict, fidelity: dict) -> list[dict]:
    """model -> workload -> gpu -> topology -> point, as v1, with v2's point fields."""
    for p in flat:
        p["_f"] = facets[p["point_id"]]
    matrix = []
    for model, mpts in sorted(_group(flat, lambda p: p["_f"]["model"]).items()):
        versions = sorted({p["_f"].get("vllm_version") for p in mpts if p["_f"].get("vllm_version")})
        mnode = {"level": "model", "model": model, "source": "inferencex",
                 "vllm_version": versions[0] if len(versions) == 1 else None,
                 "coverage": {"scored": len(mpts), "total": len(mpts)},
                 "metrics": metric_pair(mpts), "rows": []}
        for wl, wpts in sorted(_group(mpts, lambda p: p["_f"]["workload"]).items()):
            isl = osl = None
            if ":" in str(wl):
                isl, osl = (int(x) for x in str(wl).split(":"))
            wnode = {"level": "workload", "label": str(wl), "isl": isl, "osl": osl,
                     "coverage": {"scored": len(wpts), "total": len(wpts)},
                     "metrics": metric_pair(wpts), "rows": []}
            for gpu, gpts in sorted(_group(wpts, lambda p: p["_f"]["gpu"]).items()):
                # A GPU's precision only when its rows agree; one GPU can serve fp4 and int4 runs.
                precs = {p["_f"]["precision"] for p in gpts}
                gnode = {"level": "gpu", "label": gpu, "precision": precs.pop() if len(precs) == 1 else None,
                         "coverage": {"scored": len(gpts), "total": len(gpts)},
                         "metrics": metric_pair(gpts), "rows": []}
                for _, tpts in sorted(_group(gpts, _deployment).items()):
                    gnode["rows"].append(topology_node(tpts, fidelity))
                _unique_labels(gnode["rows"])
                gnode["rows"].sort(key=lambda n: (n["label"], n["engine_version"] or ""))
                wnode["rows"].append(gnode)
            mnode["rows"].append(wnode)
        matrix.append(mnode)
    return matrix


def _deployment(p: dict) -> tuple:
    """A topology row is one deployment on one vLLM build: the scenario (model, part, precision,
    parallelism), the build, and the drafter, so a spec and a no-spec run never share a row."""
    f = p["_f"]
    return (f["scenario"], f.get("vllm_version") or "", f["spec_method"] or "none")


def _spec(method) -> str | None:
    return None if method in (None, "", "none") else method


def topology_node(tpts: list[dict], fidelity: dict) -> dict:
    f0 = tpts[0]["_f"]
    for p in tpts:
        # The row's labels describe every point under it (the key guarantees it; checked anyway).
        if (p["_f"]["precision"], p["_f"]["parallelism"], p["_f"]["serving"], p["_f"]["framework"]) != \
                (f0["precision"], f0["parallelism"], f0["serving"], f0["framework"]):
            raise ContractError(f"scenario {f0['scenario']} mixes deployments")
    par = {k: v for k, v in sorted(f0["parallelism"].items()) if v is not None}
    base = " · ".join(f"{k}{v}" for k, v in par.items()) or "default"
    spec = _spec(f0["spec_method"])
    ver = f0.get("vllm_version") or None
    return {"level": "topology", "framework": f0["framework"], "engine_version": ver,
            "precision": f0["precision"], "is_multinode": False, "parallelism": par,
            "serving": f0["serving"], "spec_method": f0["spec_method"],
            "label": f"{base} · {f0['precision']}" + (f" · {spec}" if spec else ""),
            "coverage": {"scored": len(tpts), "total": len(tpts)},
            "metrics": metric_pair(tpts),
            "rows": [point_node(p, fidelity[p["point_id"]])
                     for p in sorted(tpts, key=lambda p: (p["concurrency"], p["measured_date"], p["sweep_id"]))]}


def _unique_labels(rows: list[dict]) -> None:
    """One deployment measured on two vLLM builds is two rows; the UI keys rows by label, so
    those rows name their build."""
    seen = Counter(r["label"] for r in rows)
    for r in rows:
        if seen[r["label"]] > 1:
            r["label"] += f" · vLLM {r['engine_version'] or 'unknown'}"
    labels = [r["label"] for r in rows]
    if len(labels) != len(set(labels)):
        raise ContractError(f"two deployment rows share the label {Counter(labels).most_common(1)[0][0]!r}")


def point_node(p: dict, fid: dict) -> dict:
    node = v1.point_node(p)
    node["point_id"] = p["point_id"]
    # The point's InferenceX identity, so summary.json is losslessly invertible back to a contract
    # row -- an IX-only night merges new points into the published summary without any raw store
    # (Discussion #15, revised 2026-10-25). It's the same identity not_scored records already carry.
    node["identity"] = p["_f"]["identity"]
    # The measured curve the point's trend is computed in.
    node["sweep_id"] = p["sweep_id"]
    if p.get("_repeats"):
        # InferenceX ran this measurement more than once with identical inputs; `measured` is
        # the runs' mean, and each run is listed with its own measured value.
        node["repeats"] = p["_repeats"]
    node["measured_date"] = p["measured_date"]
    node["fidelity"] = {k: v for k, v in fid.items() if k != "point_id"}
    return node


class PublishRefused(ContractError):
    """The contract holds a failed point that is not a runner limit: nothing is published."""


def refused_faults(failed: list[dict]) -> list[str]:
    """The failed points that stop a publish (COV-8): every one whose faults are not all runner
    limits (assess.RUNNER_LIMITS)."""
    return [f"{f['point_id'][:12]}: {', '.join(f['faults'])}" for f in failed
            if not set(f["faults"]) <= set(assess.RUNNER_LIMITS)]


def new_refusal_codes(not_scored: list[dict]) -> list[str]:
    """The codes of the simulator's named refusals (G5 blis_refused) among the not-scored points that the nightly has not met before
    (assess.KNOWN_REFUSAL_CODES), sorted. A new code is published like any other; the list is how a person comes to read it."""
    seen = {assess.refusal_code(r.get("subject", "")) for p in not_scored for r in p.get("g5_reasons") or [p["g5_reason"]]
            if r.get("code") == "blis_refused"}
    return sorted(seen - set(assess.KNOWN_REFUSAL_CODES))


def scored_engines(prov_in: dict, points: list[dict]) -> list[dict] | None:
    """One entry per engine kind the contract's points were scored on, {kind, version[, module]}, sorted by kind, when more
    than one kind is present; None otherwise, and then the summary keeps its single `engine` block, unchanged. The kind and
    release are each point's simulator.engine; the module is the one the contract's provenance lists for that kind."""
    seen: dict = {}
    for x in points:
        e = (x.get("simulator") or {}).get("engine") or {}
        if e.get("kind"):
            seen[e["kind"]] = e.get("version")
    if len(seen) < 2:
        return None
    listed = {e.get("kind"): e for e in prov_in.get("engines") or []}
    return [{"kind": k, "version": v, **({"module": listed[k]["module"]} if listed.get(k, {}).get("module") else {})}
            for k, v in sorted(seen.items())]


def refuse_recipe_class(prov_in: dict) -> None:
    """A contract whose provenance names a recipe class (the reconstructed launches of supplemental.py) is a run beside the regular
    one, scored with launches that are not the runs' own; it is never given to the summary as a release."""
    rc = prov_in.get("recipe_class")
    if rc:
        raise ContractError(f"this contract is the {rc.get('class')!r} recipe class ({rc.get('units')} units), not a regular run; "
                            "the summary builder takes regular runs only")


def build(directory: Path, *, generated_at: str, evaluator_commit: str) -> dict:
    problems = contract.validate_dir(directory)
    if problems:
        raise ContractError("contract directory is invalid:\n  " + "\n  ".join(problems))
    failed = _lines(directory / contract.FAILED_JSONL)
    stop = refused_faults(failed)
    if stop:
        raise PublishRefused(f"{len(stop)} point(s) failed for a reason that is not a runner limit; the run "
                             "publishes nothing (COV-8):\n  " + "\n  ".join(stop))
    fidelity = {r["point_id"]: r for r in _lines(directory / contract.FIDELITY_JSONL)}
    rows = read_points(directory, fidelity)
    facets = json.loads((directory / contract.FACETS_JSON).read_text())
    not_scored = _lines(directory / contract.NOT_SCORED_JSONL)
    prov_in = json.loads((directory / contract.PROVENANCE_JSON).read_text())
    refuse_recipe_class(prov_in)

    # Every point of the contract, graded or not, in the shape headline and backlog read.
    graded = [{**r, "grade": fidelity[r["point_id"]]["grade"], "framework": facets[r["point_id"]]["framework"],
               "hardware": facets[r["point_id"]]["identity"]["hardware"],
               "release": fidelity[r["point_id"]]["run_release"],
               "substitutions": fidelity[r["point_id"]]["substitutions"]} for r in rows]
    g5 = [{**n, "release": n["run_release"]} for n in not_scored]
    head = hl.headline(graded + g5)
    problems = hl.check(head)
    if problems:
        raise ContractError("headline: " + "; ".join(problems))
    cov = hl.coverage(graded + g5, left_out_records=prov_in["left_out_records"])

    rows, runs = merge_repeats(rows, facets, fidelity)
    sweeps = enrich(rows, facets)
    flat = [p for pts in sweeps.values() for p in pts]
    for p in flat:
        if p["point_id"] in runs:
            p["_repeats"] = runs[p["point_id"]]
    matrix = build_matrix(flat, facets, fidelity)
    totals = v1.metric_block_pair(flat)
    v1.assert_self_consistent(flat, totals)
    totals = metric_pair(flat)

    folded = sum(len(r) - 1 for r in runs.values())
    coverage = {"points": cov["points"] + len(failed), "graded": cov["graded"], "not_scored": len(not_scored),
                "failed": len(failed), "share_graded": cov["share_graded"],
                "left_out_records": cov["left_out_records"], "repeat_runs_folded": folded,
                "by_engine": cov["by_engine"], "by_engine_release": cov["by_engine_release"],
                "by_chip": cov["by_chip"], "by_grade": cov["by_grade"],
                "g5_reasons": dict(sorted(Counter(n["g5_reason"]["code"] for n in not_scored).items()))}
    if coverage["points"] != prov_in["points"]:
        raise ContractError(f"coverage counts {coverage['points']} points, the contract {prov_in['points']} (COV-1)")
    ids = [p["point_id"] for p in flat if p["point_id"] not in runs] + \
        [x["point_id"] for r in runs.values() for x in r]
    if len(ids) != len(graded) or len(set(ids)) != len(ids):
        raise ContractError("repeat folding lost or doubled a point")

    engines = scored_engines(prov_in, list(fidelity.values()) + not_scored + failed)
    pull_date = prov_in["pulled_at"][:10]
    dates = sorted({p["measured_date"] for p in flat} | {ns["measured_date"] for ns in not_scored})
    gt_sources = ground_truth_sources(prov_in, dates, release_tag=f"api-{pull_date}")
    provenance = {
        "blis": prov_in["blis"],
        "simulator": prov_in["simulator"],
        "harness_commit": prov_in["harness_commit"],
        "experimental": prov_in["experimental"],
        "units": prov_in["units"],
        "engine": prov_in["engine"],
        **({"engines": engines} if engines else {}),
        # What the extractor pulled, as it recorded it (provenance.json's source).
        "ground_truth": {"source": prov_in["source"]["name"], "source_url": prov_in["source"]["url"],
                         "release_tag": f"api-{pull_date}",
                         "measurement_date_through": dates[-1] if dates else None,
                         "measurement_sha256": prov_in["pull_manifest_sha256"],
                         "sources": gt_sources},
        "evaluator_commit": evaluator_commit, "scorer": "orchestrator/ingest/score.py", "ingest": "api",
        "vllm_ref": prov_in["vllm_ref"], "vllm_max_distance": prov_in["vllm_max_distance"],
        "fields_sha256": prov_in["fields_sha256"], "pulled_at": prov_in["pulled_at"], "corpora": prov_in["corpora"],
    }
    decisions = decisions_of(directory, facets)
    return {
        "schema_version": SCHEMA_VERSION,
        "snapshot_id": f"{generated_at[:10]}_blis-{prov_in['blis']['release']}_ix-api-{pull_date}",
        "generated_at": generated_at,
        "provenance": provenance,
        "min_points": hl.MIN_POINTS,
        "headline": head,
        "coverage": coverage,
        "backlog": {"top": [{"reason": r, "points": n} for r, n in bl.top(graded + g5, BACKLOG_TOP)]},
        "new_refusal_codes": new_refusal_codes(not_scored),
        "known_artefacts": [],
        "metrics": list(v1.METRICS),
        "metricscore_comparison": None,
        "totals": totals,
        "matrix": matrix,
        "scope": {"measured_exclusions": [], "vllm_version_filter": "all"},
        "not_scored": not_scored,
        "failed": failed,
        **({"decisions": decisions} if decisions is not None else {}),
    }


def decisions_of(directory: Path, facets: dict) -> dict | None:
    """The `decisions` block of the contract's decision_cases.json, or None when it holds none (the key is then absent)."""
    path = directory / dcs.FILE
    if not path.is_file():
        return None
    try:
        doc = dcs.reconcile(dcs.load(path), facets)
        return dcs.summary_block(doc, facets)
    except (dcs.DecisionCasesError, ValueError) as e:
        raise ContractError(f"{dcs.FILE}: {e}") from e


def _us(ms):
    """ms (as summary stores) back to the µs points.csv carries; None stays 0.0 as the CSV does."""
    return 0.0 if ms is None else round(float(ms) * 1000.0, 3)


def _rate(v):
    """A throughput per GPU as summary stores it, back to the CSV's form: absent (None, or a v6 summary's missing key) is 0.0."""
    return 0.0 if v is None else float(v)


def iter_scored(summary: dict):
    """Every scored leaf point of a summary, with the ancestry a contract row needs (model, gpu,
    workload from the tree; parallelism/serving/spec/precision from the topology)."""
    for m in summary.get("matrix", []):
        for w in m.get("rows", []):
            for g in w.get("rows", []):
                for t in g.get("rows", []):
                    for p in t.get("rows", []):
                        yield m, w, g, t, p


def summary_to_contract(summary: dict, out: Path) -> None:
    """Write the five contract files that reproduce `summary` -- the inverse of build(), so a
    published summary.json is the score store an IX-only merge reads (Discussion #15, revised:
    summary.json IS the store; nothing else is persisted). Lossless: a folded repeat is un-folded
    into one row per run (each run's own measured value), and every point carries the identity and
    fidelity the summary kept, so build() over this contract yields the same summary back."""
    import csv as _csv
    import io as _io
    out.mkdir(parents=True, exist_ok=True)
    rows, fids, facets = [], [], {}
    for m, w, g, t, p in iter_scored(summary):
        fid = p["fidelity"]
        # sweep_id is "{run}|{scenario}|{label}|{hash}": the facet's scenario and label (the sweep's
        # own workload label, e.g. "1k1k" / "agentx", NOT the topology's deployment label) are its
        # 2nd and 3rd segments. Both were set wrong before; they come straight out of the sweep_id.
        _sw = (p.get("sweep_id") or "").split("|")
        scenario = _sw[1] if len(_sw) > 1 else p.get("sweep_id") or ""
        sweep_label = _sw[2] if len(_sw) > 2 else w["label"]
        # Each run of a folded repeat becomes its own contract row, with its own measured value and
        # id; an unfolded point is just itself. build()'s merge_repeats re-folds them identically.
        runs = p.get("repeats") or [{"point_id": p["point_id"], "identity": p["identity"],
                                     "measured": p.get("measured") or {}}]
        folded = len(runs) > 1
        for r in runs:
            ident = r["identity"]
            pid = r["point_id"]
            meas = r["measured"]
            # A folded point's runs shared one concurrency across separate original sweeps (one per
            # recipe row), which merge_repeats re-joins. The summary keeps only the joined sweep_id,
            # so give each run a distinct one (suffixed by its id) -- the validator then sees one
            # point per concurrency per sweep, and merge_repeats re-folds them by the fold key.
            sweep = f"{p['sweep_id']}#{pid[:12]}" if folded else p["sweep_id"]
            rows.append({"scenario": scenario, "model": m["model"], "gpu": g["label"], "label": sweep_label,
                         "concurrency": p["concurrency"],
                         "meas_tpot_us": _us(meas.get("tpot_ms")), "pred_tpot_us": _us((p.get("predicted") or {}).get("tpot_ms")),
                         "meas_ttft_us": _us(meas.get("ttft_ms")), "pred_ttft_us": _us((p.get("predicted") or {}).get("ttft_ms")),
                         "estimate_tpot_us": _us((p.get("estimate") or {}).get("tpot_ms")),
                         "estimate_ttft_us": _us((p.get("estimate") or {}).get("ttft_ms")),
                         # Throughput per GPU (#251); a point of a summary before v7 has none, and inverts to absent.
                         "meas_tput_per_gpu": _rate(meas.get("tput_per_gpu")),
                         "pred_tput_per_gpu": _rate((p.get("predicted") or {}).get("tput_per_gpu")),
                         "estimate_tput_per_gpu": _rate((p.get("estimate") or {}).get("tput_per_gpu")),
                         contract.GRADE_COLUMN: fid["grade"], "point_id": pid, "measured_date": p["measured_date"]})
            fids.append({"point_id": pid, **fid})
            facets[pid] = {"framework": t["framework"], "gpu": g["label"], "identity": ident,
                           "model": m["model"], "parallelism": t["parallelism"], "precision": t["precision"],
                           "scenario": scenario, "serving": t["serving"], "spec_method": t["spec_method"],
                           "sweep_id": sweep, "workload": w["label"],
                           "vllm_version": t.get("engine_version"), "label": sweep_label}
    rows.sort(key=lambda r: contract.points_sort_key({**r, "concurrency": str(r["concurrency"])}))
    buf = _io.StringIO()
    wr = _csv.DictWriter(buf, fieldnames=contract.POINTS_HEADER, extrasaction="ignore")
    wr.writeheader()
    for r in rows:
        wr.writerow(r)
    (out / contract.POINTS_CSV).write_text(buf.getvalue())
    fids.sort(key=lambda r: r["point_id"])
    (out / contract.FIDELITY_JSONL).write_text("".join(contract.canonical_dumps(r) + "\n" for r in fids))
    (out / contract.FACETS_JSON).write_text(contract.canonical_dumps(facets) + "\n")
    for name, key in ((contract.NOT_SCORED_JSONL, "not_scored"), (contract.FAILED_JSONL, "failed")):
        recs = sorted(summary.get(key, []), key=lambda n: n["point_id"])
        (out / name).write_text("".join(contract.canonical_dumps(n) + "\n" for n in recs))
    # The summary does not carry the substrate point records, so the inverted contract has none: the file
    # is present and empty, which validate_dir accepts ("or none").
    (out / contract.POINTRECORDS_JSONL).write_text("")
    (out / contract.PROVENANCE_JSON).write_text(
        contract.canonical_dumps(_prov_out_to_in(summary["provenance"], summary["coverage"])) + "\n")


DUMP_SOURCE_NAME = "SemiAnalysis InferenceX database dump"


def ground_truth_sources(prov_in: dict, dates: list[str], *, release_tag: str) -> list[dict]:
    """provenance.ground_truth.sources: one entry per ground-truth source with its own measurement dates and its own
    pull date. With no `dump` in the contract's provenance the API feed supplies every unit, and the list holds the
    `api` entry alone. With one (the frozen archive `db-dump/<D>` the ledger pins, scored in its own lane), the dump
    supplies the units measured before D, the day it was cut, and the API feed the units measured on or after D; a
    source with no unit has no entry and no date. `dates` are the measurement dates of every point, sorted."""
    dump = prov_in.get("dump")
    cutoff = dump["ref"].split("/", 1)[1] if dump else None
    api_dates = [d for d in dates if cutoff is None or d >= cutoff]
    out = []
    if dump:
        dump_dates = [d for d in dates if d < cutoff]
        if not dump_dates:
            raise ContractError(f"provenance.dump names {dump['ref']}, but no point was measured before {cutoff}")
        out.append({"id": "dump", "name": DUMP_SOURCE_NAME, "ref": dump["ref"], "ref_sha256": dump["sha256"],
                    "cutoff": cutoff, "measurement_date_from": dump_dates[0], "measurement_date_through": dump_dates[-1],
                    "pulled_at": dump["pulled_at"]})
    if api_dates or not dump:
        out.append({"id": "api", "name": prov_in["source"]["name"], "ref": release_tag,
                    "ref_sha256": prov_in["pull_manifest_sha256"],
                    "measurement_date_from": api_dates[0] if api_dates else None,
                    "measurement_date_through": api_dates[-1] if api_dates else None,
                    "pulled_at": prov_in["pulled_at"]})
    return out


def _prov_out_to_in(prov: dict, coverage: dict) -> dict:
    """The summary's provenance back to the contract's provenance.json shape build() expects."""
    gt = prov.get("ground_truth", {})
    return {"ingest": "api", "blis": prov["blis"], "simulator": prov["simulator"],
            "harness_commit": prov["harness_commit"], "experimental": prov["experimental"], "units": prov["units"],
            "engine": prov["engine"],
            **({"engines": prov["engines"]} if prov.get("engines") else {}),
            "points": coverage["points"],
            "left_out_records": coverage["left_out_records"], "vllm_ref": prov["vllm_ref"],
            "vllm_max_distance": prov["vllm_max_distance"], "fields_sha256": prov["fields_sha256"],
            "pulled_at": prov["pulled_at"], "corpora": prov["corpora"],
            "pull_manifest_sha256": gt.get("measurement_sha256", ""),
            "source": {"name": gt.get("source", ""), "url": gt.get("source_url", "")},
            # The dump is a frozen archive, so a merge carries its entry over as it was.
            **({"dump": {"ref": dump["ref"], "sha256": dump["ref_sha256"], "pulled_at": dump["pulled_at"]}}
               if (dump := next((x for x in gt.get("sources") or [] if x["id"] == "dump"), None)) else {})}


def build_merged(prior_summary: dict, delta_dir: Path, window_ids: set, *, generated_at: str,
                 evaluator_commit: str, work: Path, lane_dir: Path | None = None) -> dict:
    """An IX-only night's summary (Discussion #15, revised: summary.json IS the store). Start from
    last night's published summary, drop points that aged out of the window, overlay the newly
    scored delta (new points win), and rebuild. Only the delta was fetched and scored; every
    carried-over point comes from the prior summary, never re-fetched or re-scored.

      prior_summary  last night's published summary.json (the score store).
      delta_dir      a contract directory holding ONLY this night's new points.
      window_ids     every point id in the current 180-day window; anything else is pruned.

    Reconstructs a full contract (prior inverted + delta overlaid − aged-out) in `work`, then runs
    the same build() as a fresh night, so the merged summary is produced by one code path. The
    merged provenance keeps the prior run's BLIS release, field list and corpus (nothing was re-scored) but takes the
    delta pull's `pulled_at` / `pull_manifest_sha256`, so the API pull date tracks the newest data
    (issue #35).

      lane_dir       the dump lane's contract (dump_lane.py), added after the overlay. `window_ids` are the API
                     lane's, so the prior's dump points are pruned and the lane's current ones take their place."""
    merged = work / "merged-contract"
    summary_to_contract(prior_summary, merged)
    _overlay_delta(merged, delta_dir, window_ids)
    if lane_dir is not None:
        import dump_lane
        dump_lane.add_lane(merged, lane_dir)
    return build(merged, generated_at=generated_at, evaluator_commit=evaluator_commit)


def _overlay_delta(base: Path, delta_dir: Path, window_ids: set) -> None:
    """In `base` (a reconstructed contract), drop every point not in window_ids, then add/replace
    with the delta's points. A point id present in both is the delta's (a re-score of the same id
    never happens -- a re-measurement is a NEW id -- but if it did, newest wins)."""
    import csv as _csv
    keep = set(map(str, window_ids))
    dpoints = {r["point_id"]: r for r in _csv.DictReader(open(delta_dir / contract.POINTS_CSV))}
    dfid = {r["point_id"]: r for r in _lines(delta_dir / contract.FIDELITY_JSONL)}
    dfacets = json.loads((delta_dir / contract.FACETS_JSON).read_text())
    dns = {n["point_id"]: n for n in _lines(delta_dir / contract.NOT_SCORED_JSONL)}
    dfailed = {n["point_id"]: n for n in _lines(delta_dir / contract.FAILED_JSONL)}
    delta_ids = set(dpoints) | set(dns) | set(dfailed)

    # points.csv: keep base rows in-window and not superseded by the delta, then append delta rows.
    base_rows = [r for r in _csv.DictReader(open(base / contract.POINTS_CSV))
                 if r["point_id"] in keep and r["point_id"] not in delta_ids]
    rows = base_rows + [r for pid, r in dpoints.items() if pid in keep]
    rows.sort(key=contract.points_sort_key)
    buf = io.StringIO()
    wr = _csv.DictWriter(buf, fieldnames=contract.POINTS_HEADER, extrasaction="ignore")
    wr.writeheader()
    wr.writerows(rows)
    (base / contract.POINTS_CSV).write_text(buf.getvalue())

    # fidelity.jsonl / facets.json / not_scored.jsonl: same keep-and-overlay, re-sorted.
    bfid = {r["point_id"]: r for r in _lines(base / contract.FIDELITY_JSONL)
            if r["point_id"] in keep and r["point_id"] not in delta_ids}
    bfid.update({pid: f for pid, f in dfid.items() if pid in keep})
    (base / contract.FIDELITY_JSONL).write_text(
        "".join(contract.canonical_dumps(bfid[k]) + "\n" for k in sorted(bfid)))

    bfac = {pid: f for pid, f in json.loads((base / contract.FACETS_JSON).read_text()).items()
            if pid in keep and pid not in delta_ids}
    bfac.update({pid: f for pid, f in dfacets.items() if pid in keep})
    (base / contract.FACETS_JSON).write_text(contract.canonical_dumps(bfac) + "\n")

    counts = len(rows)
    for name, delta in ((contract.NOT_SCORED_JSONL, dns), (contract.FAILED_JSONL, dfailed)):
        kept = {n["point_id"]: n for n in _lines(base / name) if n["point_id"] in keep and n["point_id"] not in delta_ids}
        kept.update({pid: n for pid, n in delta.items() if pid in keep})
        (base / name).write_text("".join(contract.canonical_dumps(kept[k]) + "\n" for k in sorted(kept)))
        counts += len(kept)

    # decision_cases.json: the delta's. The points that left the window, and the stage of a case that lost one, are dropped by
    # dcs.reconcile (decisions_of) against the merged facets, which can see the thinning only while the points are still there.
    # The prior summary keeps no decision record, so the reconstructed base has none (cli.carries_api_decisions makes a night
    # that would lose some rescore the window).
    if (delta_dir / dcs.FILE).is_file():
        (base / dcs.FILE).write_text(contract.canonical_dumps(dcs.load(delta_dir / dcs.FILE)) + "\n")
    else:
        (base / dcs.FILE).unlink(missing_ok=True)

    # Provenance stays the prior run's for everything that genuinely didn't change on an IX-only
    # night -- BLIS release, field list, corpus, vllm_ref, source -- since nothing was re-scored. But a
    # NEW pull DID fetch the delta, so the two fields that describe the pull event itself must come
    # from the delta: `pulled_at` (the "API pull date" the UI shows, and what build() derives the
    # release_tag / snapshot_id from) and `pull_manifest_sha256` (the "pull sha256", which must
    # identify the same pull). Leaving these as the prior's would freeze the pull date to the base
    # and, because each night merges the prior summary, chain it backwards to the oldest pull while
    # the data range advances daily -- an API pull date that lags its own data (issue #35).
    bprov = json.loads((base / contract.PROVENANCE_JSON).read_text())
    dprov = json.loads((delta_dir / contract.PROVENANCE_JSON).read_text())
    bprov["pulled_at"] = dprov["pulled_at"]
    bprov["pull_manifest_sha256"] = dprov["pull_manifest_sha256"]
    # The merged window's own counts: its points, and the records the newest ledger left out.
    bprov["points"] = counts
    bprov["left_out_records"] = dprov["left_out_records"]
    (base / contract.PROVENANCE_JSON).write_text(contract.canonical_dumps(bprov) + "\n")


BACKLOG_KIND = "Backlog"


def backlog_of(summary: dict) -> dict:
    """The blocker backlog published beside a summary (design §11.6, COV-7): per engine, every
    G5 reason and every substitution that holds a point below G1, ranked by the points it blocks
    or demotes (backlog.build). Built from the summary's own points, repeats unfolded, so it is
    the same whether the night scored the window or merged a delta into it."""
    points = []
    for m, w, g, t, p in iter_scored(summary):
        for _ in p.get("repeats") or [p]:
            points.append({"framework": t["framework"], "grade": p["fidelity"]["grade"],
                           "substitutions": p["fidelity"]["substitutions"]})
    points += [{"framework": n["framework"], "grade": "G5", "g5_reasons": n["g5_reasons"]}
               for n in summary["not_scored"]]
    return {"kind": BACKLOG_KIND, "snapshot_id": summary["snapshot_id"],
            "simulator": summary["provenance"]["simulator"], "engines": bl.build(points)}


def dumps(summary: dict) -> str:
    """The published text (contract.published_dumps, which the night's own writer uses too). orchestrator/nightly/file_size.py
    stops a publish before GitHub's 100 MB limit for one file."""
    return contract.published_dumps(summary)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--contract", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--generated-at", help="ISO timestamp; defaults to the pull time, so a rebuild is byte-identical")
    ap.add_argument("--evaluator-commit", default="local")
    a = ap.parse_args(argv)
    prov = json.loads((a.contract / contract.PROVENANCE_JSON).read_text())
    summary = build(a.contract, generated_at=a.generated_at or prov["pulled_at"], evaluator_commit=a.evaluator_commit)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(dumps(summary))
    c = summary["coverage"]
    print(f"summary.json v{SCHEMA_VERSION} written: {a.out} (graded {c['graded']}, not scored {c['not_scored']}, "
          f"failed {c['failed']})", file=sys.stderr)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except ContractError as e:
        print(f"FATAL: {e}", file=sys.stderr)
        sys.exit(3)
