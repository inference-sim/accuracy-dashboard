#!/usr/bin/env python3
"""Pull vllm-ci-perf and sglang-nightly, score BLIS against their prospective rows, and write their classes (issue #237).

  prospective_night.py --sources-yaml FILE --store DIR --out DIR --blis BLIS --catalog DIR --registry DIR --fields FILE
                       --sim-build TAG --harness-commit SHA [--stack FILE] [--source S ...] [--workers N]

inference-sim's ledger (sources.yaml) stays the pin-and-hash authority: each source's freeze is read from it
(orchestrator/prospective/freeze.py), and only rows published after the freeze are scored here. They are a development
split, never the ledger's official held-out: nothing here feeds a fit or a selection, and every file written carries the
disclaimer. sglang-traces is dormant upstream and not pulled (freeze.DORMANT).

For each source, in turn (one source's failure does not stop the other; the exit status is 1 when any failed):
  1 pull into STORE/prospective/<source>/ (rows, perf-eval clone, artifacts: the upstream values stay in the store)
  2 the prospective points, then scored (prospective_score.py): OUT/<source>/outcomes.jsonl and OUT/<source>/summary.json
  3 build_classes.py derive-vllmci | derive-sglangnightly -> OUT/classes/<source>.json (derived values only)

The nightly (api-nightly.yml) copies each class file it wrote over data/supplemental/classes/<source>.json; the classes step
then builds the page from them. GITHUB_TOKEN, when set, authenticates the GitHub API (sglang-nightly's runs and artifacts).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ORCH = HERE.parent
sys.path.insert(0, str(ORCH / "prospective"))
sys.path.insert(0, str(ORCH / "ingest"))
import freeze as fz  # noqa: E402
import prospective_score as ps  # noqa: E402
import sglang_nightly as sgn  # noqa: E402
import vllm_ci_perf as vcp  # noqa: E402

LABEL = {fz.VLLM_CI_PERF: "vLLM CI perf, prospective rows", fz.SGLANG_NIGHTLY: "SGLang nightly, prospective rows"}
NOTE = {
    fz.VLLM_CI_PERF: ("Rows ci.vllm.ai/api/perf published after the ledger's last-fit cutoff, each joined to the perf-eval recipe "
                      "in force on its date and simulated as vllm bench serve ran it: num_prompts requests at the fixed input and "
                      "output lengths, max_concurrency in flight. A CI image is a main-branch build, so a scored row is G4."),
    fz.SGLANG_NIGHTLY: ("Rows of the SGLang nightly's consolidated metrics from workflow runs after the ledger's pinned ones. Each "
                        "is one bench_one_batch_server measurement; a row is scored only when its artifact records the server "
                        "arguments, which recent runs do not."),
}
DERIVE = {fz.VLLM_CI_PERF: "derive-vllmci", fz.SGLANG_NIGHTLY: "derive-sglangnightly"}


class NightError(RuntimeError):
    pass


def make_env(a) -> ps.Env:
    import cli
    import support as sp
    blis = Path(a.blis).resolve()
    bad = cli.check_harness_commit(a.harness_commit)
    if bad:
        raise NightError("; ".join(bad))
    engine_release = cli.read_stack(blis, a.stack).engine("vllm")
    field_list, _ = cli.read_fields(Path(a.fields), engine_release)
    catalog, registry = Path(a.catalog).resolve(), Path(a.registry).resolve()
    env = ps.Env(blis=str(blis), catalog=catalog, registry=registry, engine_release=engine_release, sim_build=a.sim_build,
                 harness_commit=a.harness_commit, field_list=field_list, timeout_s=a.timeout)
    env.catalog_obj = sp.Catalog(blis=str(blis), root=catalog)
    env.parts = sp.registry_parts(registry)
    return env


def score_one(p: dict, env, work: Path) -> dict:
    """One point scored; an exception costs that point (failed), not the whole source."""
    try:
        return ps.score_point(p, env, work)
    except Exception as e:  # noqa: BLE001  one bad stored row never stops the rest
        return {**p, "status": "failed", "fault": f"harness_error:{type(e).__name__}: {e}"}


def unique(points: list[dict]) -> list[dict]:
    """The points with a reason added to each one whose point_id an earlier point has: two points never share a work
    directory."""
    seen, out = set(), []
    for p in points:
        if p["point_id"] in seen:
            p = {**p, "reasons": sorted(set(p.get("reasons") or []) | {"value_conflict:point_id: another point has this id"})}
        seen.add(p["point_id"])
        out.append(p)
    return out


def score_all(points: list[dict], env, work: Path, workers: int) -> list[dict]:
    with cf.ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        return list(pool.map(lambda p: score_one(p, env, work), unique(points)))


def write_source(out: Path, source: str, freeze: fz.Freeze, outcomes: list[dict], pull: dict, meta: dict) -> Path:
    d = out / source
    d.mkdir(parents=True, exist_ok=True)
    (d / "outcomes.jsonl").write_text("".join(json.dumps(o, sort_keys=True) + "\n" for o in outcomes))
    (d / "summary.json").write_text(json.dumps(ps.summary(source, freeze, outcomes, pull), indent=1, sort_keys=True) + "\n")
    (d / "meta.json").write_text(json.dumps(meta, sort_keys=True))
    (out / "classes").mkdir(exist_ok=True)
    cls = out / "classes" / f"{source}.json"
    subprocess.run([sys.executable, str(ORCH / "build_classes.py"), DERIVE[source], str(d), "--label", LABEL[source],
                    "--note", NOTE[source], "--meta", str(d / "meta.json"), "--out", str(cls)], check=True)
    return cls


def run_vllm(a, doc: dict, store: Path, out: Path, env_of) -> Path:
    freeze = fz.freeze_of(doc, fz.VLLM_CI_PERF)
    pull = vcp.pull(store)
    rows = [json.loads(x) for x in (store / "prospective" / vcp.SOURCE / "rows.jsonl").read_text().splitlines() if x]
    pts = vcp.points(rows, freeze, vcp.Recipes(store / "prospective" / vcp.SOURCE / "perf-eval"))
    env = env_of()
    outcomes = score_all(pts, env, out / "work", a.workers)
    meta = {"command": "orchestrator/nightly/prospective_night.py: vllm_ci_perf pull, prospective_score.py, build_classes.py derive-vllmci",
            "heads": {"blis": env.sim_build, "harness": env.harness_commit, "perf_eval": pull["perf_eval_head"]},
            "pulled_at": dt.date.today().isoformat()}
    return write_source(out, fz.VLLM_CI_PERF, freeze, outcomes, pull, meta)


def run_sglang(a, doc: dict, store: Path, out: Path, env_of) -> Path:
    import artifacts
    import clients
    freeze = fz.freeze_of(doc, fz.SGLANG_NIGHTLY)
    gh = artifacts.GitHubArtifacts(sgn.REPO, os.environ.get("GITHUB_TOKEN") or None,
                                   cache_dir=store / "prospective" / sgn.SOURCE / "artifacts")
    freeze, pull = sgn.pull(store, freeze, lambda url: clients._get_json(url, gh._headers(), 120), gh)
    import support as sp
    part_of = None
    try:
        env = env_of()
        part_of = lambda hw: sp.catalog_part(env.catalog_obj, env.parts, hw)  # noqa: E731  as the vLLM path maps a chip
    except Exception as e:  # noqa: BLE001  no SGLang row is simulated yet: without a scoring env every row is still named
        print(f"prospective_night: {sgn.SOURCE}: no scoring env ({type(e).__name__}: {e}); chips are not checked",
              file=sys.stderr)
        env = None
    pts = sgn.points(sgn.stored_docs(store), freeze, part_of=part_of)
    outcomes = [score_one(p, env, out / "work") for p in unique(pts)]
    meta = {"command": "orchestrator/nightly/prospective_night.py: sglang_nightly pull, prospective_score.py, build_classes.py "
                       "derive-sglangnightly",
            "heads": {"harness": a.harness_commit, "workflow": f"{sgn.REPO} actions workflow {sgn.WORKFLOW}"},
            "pulled_at": dt.date.today().isoformat()}
    return write_source(out, fz.SGLANG_NIGHTLY, freeze, outcomes, pull, meta)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--sources-yaml", required=True, help="the substrate's catalog/ledger/sources.yaml")
    ap.add_argument("--store", required=True, help="the persistent store ($NIGHTLY_STORE)")
    ap.add_argument("--out", required=True)
    for k in ("blis", "catalog", "registry", "fields", "sim-build"):
        ap.add_argument(f"--{k}")
    ap.add_argument("--harness-commit", required=True)
    ap.add_argument("--stack", default=None)
    ap.add_argument("--source", action="append", choices=fz.SOURCES, help="only these sources (default: all)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--timeout", type=int, default=1800)
    a = ap.parse_args(argv)
    store, out = Path(a.store), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    env_cache: dict = {}

    def env_of():
        if "env" not in env_cache:
            if not all((a.blis, a.catalog, a.registry, a.fields, a.sim_build)):
                raise NightError("scoring needs --blis, --catalog, --registry, --fields and --sim-build")
            env_cache["env"] = make_env(a)
        return env_cache["env"]

    doc = fz.load(a.sources_yaml)
    failed = []
    for source, run in ((fz.VLLM_CI_PERF, run_vllm), (fz.SGLANG_NIGHTLY, run_sglang)):
        if a.source and source not in a.source:
            continue
        try:
            cls = run(a, doc, store, out, env_of)
            print(f"prospective_night: {source} -> {cls}", file=sys.stderr)
        except Exception as e:  # noqa: BLE001  one source's failure never stops the other
            print(f"prospective_night: {source}: {type(e).__name__}: {e}", file=sys.stderr)
            failed.append(source)
    for source, why in fz.DORMANT.items():
        print(f"prospective_night: {source}: not pulled, {why}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
