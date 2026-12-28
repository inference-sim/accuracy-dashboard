#!/usr/bin/env python3
"""Score a BLIS binary on a list of dashboard points with the dashboard's own scoring code (the local run behind the numbers of
docs/decision-grades.md; README.md beside this file gives the commands). NODEC=1 scores without the decision stage; run
`cli.py decide` on the contract afterwards.

  local_score.py --blis BIN --ids FILE --out DIR [--pull DIR] [--sim-tree DIR] [--workers 3]

A night of the dashboard (orchestrator/ingest/cli.py nightly) picks the anchor units, freezes each unit's recorded inputs
(a "pull": manifest.json and points/<unit>/), then runs harness/run.sh, which builds the simulator and calls
`cli.py score`, and `build_summary_v2.build` turns the contract directory into the published summary. The smallest unit
of that which can be rerun is the middle step: `cmd_score` over a frozen pull, on a list of units. This script runs
exactly that, by importing cli.cmd_score and build_summary_v2 from the dashboard checkout (nothing is copied), on the
units of --ids, and writes:

  DIR/contract/        the contract directory (points.csv, fidelity.jsonl, facets.json, not_scored.jsonl, ...)
  DIR/summary.json     the dashboard's summary of that contract (the published form)
  DIR/records.jsonl    one record per point: ids, strata, measured and predicted figures, errors, shape, grade
  DIR/aggregates.json  the published metrics (MAPE and shape of TTFT and TPOT, headline) overall and by engine,
                       model group, role, chip family and concurrency band
  DIR/run.json         the binary, the tree, the commits, the wall time

The frozen pull is made once by `orchestrator/ingest/dump_extract.py extract` (README.md beside this file). The binary must be the build of the checkout --sim-tree
(default: the directory the binary sits in): the scorer reads the release, commit, stack.json, go.mod, the catalog, the
registry and the engines' field lists from that checkout, as the nightly reads them from the checkout it builds.

--validate-against SUMMARY compares each point's published node (measured, predicted, error, shape, grade) with the
same point of a published summary.json and prints the share equal.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import types
from collections import OrderedDict
from pathlib import Path

HERE = Path(__file__).resolve().parent
DASH = Path(os.environ.get("DASH_REPO", HERE.parents[2]))      # the dashboard checkout whose scoring code is run (default: this one)
DEFAULT_PULL = None                                              # required: the frozen pull (cli.py / dump_extract.py extract)
DEFAULT_CORPORA = DASH / "data" / "corpora"                      # read only for agentic units; the dump lane scores none
METRICS = ("mape_ttft", "mape_tpot", "shape_ttft", "shape_tpot")


def dashboard_modules():
    """The dashboard's code, imported from its checkout, never copied."""
    for sub in ("orchestrator/ingest", "orchestrator", "."):
        p = str(DASH / sub)
        if p not in sys.path:
            sys.path.insert(0, p)
    import cli                      # noqa: E402
    import build_summary as v1      # noqa: E402
    import build_summary_v2 as bsv2  # noqa: E402
    import contract                 # noqa: E402
    import interned                 # noqa: E402
    return types.SimpleNamespace(cli=cli, v1=v1, bsv2=bsv2, contract=contract, interned=interned)


HOPPER = {"h100", "h200"}
BLACKWELL = {"b200", "b300", "gb200", "gb300"}


def model_group(catalog_model: str) -> str:
    """The family a catalog model belongs to: the unit of the per-group aggregates."""
    m = catalog_model.lower()
    for key, g in (("gpt-oss", "gpt-oss"), ("llama", "llama-3.3"), ("deepseek", "deepseek"), ("kimi", "kimi"),
                   ("minimax", "minimax"), ("glm", "glm"), ("qwen", "qwen")):
        if key in m:
            return g
    return m


def conc_band(c: int) -> str:
    """low up to concurrency 4, mid up to 32, high above."""
    return "low" if c <= 4 else "mid" if c <= 32 else "high"


def chip_family(hw: str) -> str:
    return "hopper" if hw in HOPPER else "blackwell" if hw in BLACKWELL else hw


def sh(*cmd, cwd=None) -> str:
    return subprocess.run(list(cmd), capture_output=True, text=True, cwd=cwd).stdout.strip()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def stage_binary(blis: Path, tree: Path) -> Path:
    """The scorer reads the build's files from the directory the binary sits in, so the binary is placed at <tree>/blis
    (a copy; the tree keeps no other change). Refuses a binary whose own version line names another commit than the tree."""
    head = sh("git", "-C", str(tree), "rev-parse", "HEAD")
    ver = sh(str(blis), "version").splitlines()[0] if blis.is_file() else ""
    m = re.search(r"\+([0-9a-f]{40})\s*$", ver)
    if m and m.group(1) != head:
        raise SystemExit(f"{blis} reports commit {m.group(1)} but {tree} is at {head}: --sim-tree must be the checkout the binary was built from")
    dest = tree / "blis"
    if dest.resolve() != blis.resolve():
        if not dest.is_file() or sha256_file(dest) != sha256_file(blis):
            shutil.copy2(blis, dest)
    return dest


def sim_build_name(tree: Path) -> str:
    tag = sh("git", "-C", str(tree), "describe", "--tags", "--exact-match")
    return tag if re.fullmatch(r"v\d+\.\d+\.\d+(-[0-9A-Za-z.-]+)?", tag or "") else sh("git", "-C", str(tree), "rev-parse", "HEAD")


def read_ids(path: Path) -> tuple[list[str], dict]:
    """The unit ids of --ids (one per line, or a CSV with a point_id column; '#' lines are comments), and the CSV's rows."""
    lines = [l for l in Path(path).read_text().splitlines() if l.strip() and not l.startswith("#")]
    if lines and "," in lines[0] and lines[0].split(",")[0] in ("point_id", "unit_id"):
        rows = list(csv.DictReader(lines))
        return [r["point_id"] if "point_id" in r else r["unit_id"] for r in rows], {r.get("point_id") or r["unit_id"]: r for r in rows}
    ids = [l.strip() for l in lines if l.strip() not in ("point_id", "unit_id")]
    return ids, {}


def engine_fields(tree: Path, engine: str, dest: Path) -> Path | None:
    """engines/<engine>/fields.json of the checkout written to dest, read from fields.json.gz (inference-sim#3218 on) or the
    plain file (older tags), as orchestrator/engine_fields.sh does for the nightly; None when the checkout has neither."""
    src = tree / "engines" / engine / "fields.json"
    gz = src.with_name("fields.json.gz")
    if gz.is_file():
        dest.write_bytes(gzip.decompress(gz.read_bytes()))
    elif src.is_file():
        shutil.copyfile(src, dest)
    else:
        return None
    return dest


def prepare_env(d, tree: Path, out: Path, corpora: Path) -> dict:
    """What the nightly derives from the checkout it built (api-nightly.yml, `score` step): the field lists and the
    SGLang declarations. The catalog, registry and ledger are the checkout's substrate/."""
    env = out / "_env"
    env.mkdir(parents=True, exist_ok=True)
    fields = engine_fields(tree, "vllm", env / "vllm-fields.json")
    if fields is None:
        raise SystemExit(f"{tree}/engines/vllm/fields.json: neither it nor its .gz exists")
    sg = engine_fields(tree, "sglang", env / "sglang-fields.json")
    kw = {"fields": fields, "sglang_fields": None, "sglang_declarations": None}
    if sg is not None:
        version = json.loads(sg.read_text())["engine"]["version"]
        decl = env / "sglang-declarations.json"
        r = subprocess.run([sys.executable, "-I", str(DASH / "orchestrator/ingest/gen_sglang_declarations.py"),
                            str(tree / "engines/sglang/fields/declarations.json"), "--engine-version", version,
                            "--source", f"inference-sim {sh('git', '-C', str(tree), 'rev-parse', '--short=8', 'HEAD')} engines/sglang/fields/declarations.json",
                            "--out", str(decl)], capture_output=True, text=True)
        if r.returncode:
            raise SystemExit("gen_sglang_declarations failed: " + r.stderr[-500:])
        kw.update(sglang_fields=sg, sglang_declarations=decl)
    return kw


def run_score(d, a, tree: Path, blis: Path, ids_file: Path, out: Path) -> float:
    kw = prepare_env(d, tree, out, Path(a.corpus_dir))
    commit = sh("git", "-C", str(tree), "rev-parse", "HEAD")
    harness = sh("git", "-C", str(DASH), "rev-parse", "HEAD")
    ns = types.SimpleNamespace(
        pull=str(a.pull), out=str(out / "contract"), blis=str(blis), units=str(ids_file), sim_build=sim_build_name(tree),
        harness_commit=harness, catalog=str(tree / "substrate/catalog"), registry=str(tree / "substrate/registry"),
        catalog_release=commit, registry_release=commit, fields=str(kw["fields"]),
        sglang_fields=str(kw["sglang_fields"]) if kw["sglang_fields"] else None,
        sglang_declarations=str(kw["sglang_declarations"]) if kw["sglang_declarations"] else None,
        stack=None, corpus_dir=str(a.corpus_dir), corpus_cache=None, engine_report=None, engine_checkout=None,
        resolve_builds=a.resolve_builds, work=str(out / "work"), timeout=a.timeout, only=None, workers=a.workers,
        agentic_workers=1, max_rss_mb=a.max_rss_mb, supplemental=None, supplemental_sources=None, router_table=None,
        assume_router_revision=None, router_policy_experiment=None, speculative_fallback_category=None,
        router_checkout=None, decisions=(os.environ.get("NODEC") is None))
    t0 = time.time()
    rc = d.cli.cmd_score(ns)
    dt = time.time() - t0
    if rc != 0:
        raise SystemExit(f"cmd_score returned {rc}")
    # The pull is the dump lane's extract: say so on each point, as dump_lane.stamp does for a night, so that the decision
    # grades count the lane of each point from its own stamp (decision_cases.lane_of) and never by its absence.
    facets_path = out / "contract" / d.contract.FACETS_JSON
    facets = json.loads(facets_path.read_text())
    for f in facets.values():
        f.setdefault("source", "dump")
    facets_path.write_text(d.contract.canonical_dumps(facets) + "\n")
    return dt


def read_roles(tree: Path) -> dict:
    import yaml
    out = {}
    for role in ("fit", "anchor"):
        p = tree / f"substrate/catalog/ledger/published/{role}.yaml"
        if p.is_file():
            for u in yaml.safe_load(p.read_text())["units"]:
                out[u] = role
    return out


def build_records(d, contract_dir: Path, meta: dict, roles: dict):
    """The dashboard's own per-point numbers: build_summary_v2's read_points, merge_repeats and enrich (the steps `build` runs
    before it makes the tree), and one record per unit of the contract."""
    bsv2, contract = d.bsv2, d.contract
    fid = {r["point_id"]: r for r in bsv2._lines(contract_dir / contract.FIDELITY_JSONL)}
    rows = bsv2.read_points(contract_dir, fid)
    facets = json.loads((contract_dir / contract.FACETS_JSON).read_text())
    rows, runs = bsv2.merge_repeats(rows, facets, fid)
    sweeps = bsv2.enrich(rows, facets)
    flat = [p for pts in sweeps.values() for p in pts]
    recs = OrderedDict()
    for p in flat:
        pid = p["point_id"]
        f, m = facets[pid], meta.get(pid, {})
        ident = f["identity"]
        recs[pid] = {
            "point_id": pid, "graded": True, "grade": fid[pid]["grade"], "role": m.get("role") or roles.get(pid, "unknown"),
            "engine": "sglang" if f["framework"].endswith("sglang") else "vllm" if "vllm" in f["framework"] else f["framework"],
            "framework": f["framework"], "model": f["model"], "model_group": model_group(f["model"]),
            "hardware": ident["hardware"], "chip_family": chip_family(ident["hardware"]), "conc": p["concurrency"],
            "conc_band": conc_band(p["concurrency"]), "workload": f["workload"], "workload_kind": "agentic" if f["label"] == "agentx" else "fixed-length",
            "sweep_id": p["sweep_id"], "repeats": len(runs.get(pid, [])) or 1,
            "meas_ttft_ms": p["meas_ttft_us"] / 1000, "meas_tpot_ms": p["meas_tpot_us"] / 1000,
            "pred_ttft_ms": p["pred_ttft_us"] / 1000, "pred_tpot_ms": p["pred_tpot_us"] / 1000,
            **{k: p[k] for k in METRICS}, "tier": p["tier"]}
    return recs, flat


def not_scored_records(d, contract_dir: Path, meta: dict, roles: dict) -> list:
    out = []
    for name, why in ((d.contract.NOT_SCORED_JSONL, "not_scored"), (d.contract.FAILED_JSONL, "failed")):
        p = contract_dir / name
        if p.is_file():
            for r in d.bsv2._lines(p):
                code = (r.get("g5_reason") or {}).get("code") or ";".join(r.get("faults") or [])
                out.append({"point_id": r["point_id"], "graded": False, "status": why, "reason": code,
                            "role": (meta.get(r["point_id"]) or {}).get("role") or roles.get(r["point_id"], "unknown")})
    return out


def mean_abs(vals):
    v = [abs(x) for x in vals if x is not None]
    return (sum(v) / len(v) if v else None), len(v)


def block(recs: list[dict]) -> dict:
    out = {"points": len(recs)}
    for k in METRICS:
        m, n = mean_abs(r[k] for r in recs)
        out[k] = {"mean_abs_pct": m, "n": n}
    return out


def aggregates(recs: list[dict], summary: dict) -> dict:
    graded = [r for r in recs if r.get("graded")]
    out = {"headline": summary["headline"]["headline"], "totals_all_tier": summary["totals"]["all"],
           "overall": block(graded)}
    for dim in ("engine", "model_group", "role", "chip_family", "conc_band", "workload", "hardware"):
        out["by_" + dim] = {k: block([r for r in graded if r[dim] == k]) for k in sorted({r[dim] for r in graded})}
    out["by_engine_model_group"] = {f"{e}/{g}": block([r for r in graded if r["engine"] == e and r["model_group"] == g])
                                    for e, g in sorted({(r["engine"], r["model_group"]) for r in graded})}
    out["coverage"] = {"points": len(recs), "graded": len(graded),
                       "not_scored": [r for r in recs if not r.get("graded")] and
                       dict(__import__("collections").Counter(r["reason"] for r in recs if not r.get("graded")))}
    return out


def published_nodes(summary: dict) -> dict:
    nodes = {}

    def walk(n):
        if isinstance(n, dict):
            if "point_id" in n and "fidelity" in n:
                nodes[n["point_id"]] = n
                return
            for v in n.values():
                walk(v)
        elif isinstance(n, list):
            for v in n:
                walk(v)
    walk(summary["matrix"])
    return nodes


def validate(d, summary: dict, against: Path, out: Path) -> dict:
    """Each point of this run against the same point of a published summary: the published node's measured and predicted
    figures, error, grade, and shape. A point's shape is the error of its place on its sweep's curve, anchored at the
    sweep's lowest concurrency, so it is comparable only when this run holds the sweep's concurrencies the published one
    does; the other points' shapes are not counted."""
    pub = published_nodes(d.interned.load(against))
    mine = published_nodes(summary)

    def concs(nodes):
        g = {}
        for n in nodes.values():
            g.setdefault(n["sweep_id"], set()).add(n["concurrency"])
        return g
    cm, cp = concs(mine), concs(pub)
    cmpd = {}
    for pid, n in mine.items():
        if pid not in pub:
            continue
        p = pub[pid]
        c = {f: n.get(f) == p.get(f) for f in ("measured", "predicted", "error_pct")}
        c["grade"] = n["fidelity"]["grade"] == p["fidelity"]["grade"]
        c["shape_comparable"] = cm[n["sweep_id"]] == cp.get(p["sweep_id"])
        c["shape"] = n.get("shape") == p.get("shape") if c["shape_comparable"] else None
        c["all"] = all(c[f] for f in ("measured", "predicted", "error_pct", "grade")) and c["shape"] is not False
        if not c["all"]:
            c["mine"] = {f: n.get(f) for f in ("predicted", "error_pct", "shape")}
            c["published"] = {f: p.get(f) for f in ("predicted", "error_pct", "shape")}
        cmpd[pid] = c
    comparable = [c for c in cmpd.values() if c["shape_comparable"]]
    res = {"against": str(against), "points_compared": len(cmpd), "points_not_in_published": sorted(set(mine) - set(pub)),
           "equal_all": sum(c["all"] for c in cmpd.values()),
           "equal_measured": sum(c["measured"] for c in cmpd.values()),
           "equal_predicted": sum(c["predicted"] for c in cmpd.values()),
           "equal_error_pct": sum(c["error_pct"] for c in cmpd.values()),
           "equal_grade": sum(c["grade"] for c in cmpd.values()),
           "shape_comparable": len(comparable), "equal_shape_of_comparable": sum(bool(c["shape"]) for c in comparable),
           "differences": {p: c for p, c in cmpd.items() if not c["all"]}}
    (out / "validation.json").write_text(json.dumps(res, indent=1, sort_keys=True))
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--blis", required=True, help="the blis binary to score")
    ap.add_argument("--ids", required=True, help="the units: a file of ids, or a CSV with a point_id column (sample-ids.csv)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--pull", required=True, help="the frozen pull holding the units (dump_extract.py extract)")
    ap.add_argument("--sim-tree", help="the inference-sim checkout the binary was built from (default: the binary's own directory)")
    ap.add_argument("--workers", type=int, default=3, help="blis processes at once (at most 3)")
    ap.add_argument("--max-rss-mb", type=int, default=8000, help="a replay over this is recorded insufficient_memory")
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--corpus-dir", default=str(DEFAULT_CORPORA))
    ap.add_argument("--resolve-builds", action="store_true", help="resolve each build to a commit over the network (changes no figure)")
    ap.add_argument("--validate-against", help="a published summary.json: compare each point's published node with this run's")
    a = ap.parse_args(argv)
    if a.workers > 3:
        raise SystemExit("--workers is limited to 3 BLIS processes")
    try:
        os.nice(12)
    except OSError:
        pass
    d = dashboard_modules()
    blis = Path(a.blis).resolve()
    tree = Path(a.sim_tree).resolve() if a.sim_tree else blis.parent
    if not (tree / "stack.json").is_file():
        raise SystemExit(f"{tree} is not an inference-sim checkout (no stack.json); pass --sim-tree")
    blis = stage_binary(blis, tree)
    out = Path(a.out)
    if (out / "contract").exists():
        shutil.rmtree(out / "contract")
    out.mkdir(parents=True, exist_ok=True)
    ids, meta = read_ids(Path(a.ids))
    ids_file = out / "units.txt"
    ids_file.write_text("\n".join(ids) + "\n")
    secs = run_score(d, a, tree, blis, ids_file, out)
    contract_dir = out / "contract"
    roles = read_roles(tree)
    summary = d.bsv2.build(contract_dir, generated_at="1970-01-01T00:00:00Z", evaluator_commit=sh("git", "-C", str(DASH), "rev-parse", "HEAD"))
    (out / "summary.json").write_text(d.contract.published_dumps(summary))
    recs, flat = build_records(d, contract_dir, meta, roles)
    allrecs = list(recs.values()) + not_scored_records(d, contract_dir, meta, roles)
    missing = [i for i in ids if i not in {r["point_id"] for r in allrecs} and not any(i in x for x in [])]
    with open(out / "records.jsonl", "w") as f:
        for r in sorted(allrecs, key=lambda r: r["point_id"]):
            f.write(json.dumps(r, sort_keys=True) + "\n")
    agg = aggregates(allrecs, summary)
    (out / "aggregates.json").write_text(json.dumps(agg, indent=1, sort_keys=True))
    run = {"blis": str(blis), "blis_sha256": sha256_file(blis), "blis_version": sh(str(blis), "version").splitlines()[:1],
           "sim_tree": str(tree), "sim_commit": sh("git", "-C", str(tree), "rev-parse", "HEAD"),
           "harness_commit": sh("git", "-C", str(DASH), "rev-parse", "HEAD"), "ids": str(a.ids), "units": len(ids),
           "pull": str(a.pull), "workers": a.workers, "score_seconds": round(secs, 1), "graded": len(recs),
           "units_not_in_records": missing}
    (out / "run.json").write_text(json.dumps(run, indent=1, sort_keys=True))
    print(f"scored {len(recs)} of {len(ids)} units in {secs:.0f} s (workers {a.workers}); "
          f"TTFT MAPE {agg['overall']['mape_ttft']['mean_abs_pct']:.2f}  TPOT MAPE {agg['overall']['mape_tpot']['mean_abs_pct']:.2f}  "
          f"TTFT shape {agg['overall']['shape_ttft']['mean_abs_pct'] or float('nan'):.2f}  TPOT shape {agg['overall']['shape_tpot']['mean_abs_pct'] or float('nan'):.2f}",
          file=sys.stderr)
    if a.validate_against:
        res = validate(d, summary, Path(a.validate_against), out)
        print(f"validation against {a.validate_against}: {res['equal_all']} of {res['points_compared']} points equal "
              f"(measured {res['equal_measured']}, predicted {res['equal_predicted']}, error {res['equal_error_pct']}, "
              f"grade {res['equal_grade']}; shape {res['equal_shape_of_comparable']} of {res['shape_comparable']} whose sweep is whole)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
