"""Score BLIS against each source's prospective points, and rank them (issue #237).

A point comes from vllm_ci_perf.points or sglang_nightly.points. One the pull already refused (its "reasons") is G5 and
never simulated. Every other vLLM point is built into a scenario the way score.py builds a launch-config run (the
recorded serve arguments read as the launch configuration, decided by the engine's fields.json, checked against the
catalog) and replayed as configiq_score.py replays a closed loop: num_prompts requests at the row's fixed input and output
lengths, max_concurrency in flight, cold start. The figures are the client's means over those requests, compared with the
row's mean TTFT and TPOT. A vLLM CI image is a main-branch build, so a scored point is G4 (nightly_or_custom).

The points are a development split, never the ledger's held-out: nothing here feeds a fit or a selection, and every
summary carries freeze.DISCLAIMER.

Regret: ranking.evaluate over the scored points of one source, one point per configuration (the newest measurement of
each config_sha256), grouped by model, hardware and lengths. With fewer than ranking.MIN_GROUPS groups it says so.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import re
import statistics
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
ORCH = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ORCH / "ingest"))
sys.path.insert(0, str(ORCH / "baseline"))
import freeze as fz  # noqa: E402
import ranking  # noqa: E402

SEED = 42
GRADED = ("G1", "G2", "G3", "G4")
# A chip whose catalog entry fixes no node size: as configiq_score, an HGX baseboard of 8 GPUs (InferenceX's runner table
# says 8 for H200 and B200).
ASSUMED_GPUS_PER_NODE = 8
NODE_SUBSTITUTION = {"kind": "estimated", "subject": "cluster.gpus_per_node",
                     "detail": f"perf-eval records no node size (a recipe's num_gpus is the job's GPU request); "
                               f"{ASSUMED_GPUS_PER_NODE} GPUs, an HGX baseboard (the catalog's B200 comment names it the "
                               f"common chassis)"}


@dataclass
class Env:
    """What scoring runs against: as configiq_score.Env (the simulator build, the pinned catalog and registry)."""
    blis: str
    catalog: Path
    registry: Path
    engine_release: str
    sim_build: str
    harness_commit: str
    field_list: object = None
    timeout_s: int = 3600
    catalog_obj: object = None
    parts: set = field(default_factory=set)

    def simulator(self) -> dict:
        return {"build": self.sim_build, "engine": {"kind": "vllm", "version": self.engine_release},
                "harness_commit": self.harness_commit}


def g5_reasons(reasons: list[str]) -> list[dict]:
    import assess as asx
    import grade as gr
    return sorted((asx.g5_of(r) for r in reasons), key=lambda r: (gr.G5_CODES.index(r["code"]), r.get("subject", "")))


def refused(p: dict, reasons: list[str]) -> dict:
    g5 = g5_reasons(reasons)
    return {**p, "status": "refused", "grade": "G5", "g5_reason": g5[0], "g5_further": g5[1:]}


def _client_substitutions(p: dict) -> list[dict]:
    """What the simulated requests leave out of `vllm bench serve` (COV-12): each a client_difference, so the point is
    at best G2 even before its build makes it G4."""
    import inferencex_client as ix
    w = p["workload"]
    subs = [{"kind": "client_difference", "subject": "vllm bench serve", "detail": ix.SEND_GAP_DETAIL}]
    if w.get("num_warmups"):
        subs.append({"kind": "client_difference", "subject": "warm-up requests",
                     "detail": f"the client sent {w['num_warmups']} warm-up requests before the measured ones; the "
                               f"simulation starts cold"})
    if (w.get("repetitions") or 1) > 1:
        subs.append({"kind": "client_difference", "subject": "repetitions",
                     "detail": f"the row is perf-eval's median over {w['repetitions']} repetitions of the benchmark; the "
                               f"simulation runs it once"})
    return subs


_NUMBER = re.compile(r"-?(\d+|\d*\.\d+([eE][-+]?\d+)?|\d+[eE][-+]?\d+)")


def _typed(v):
    """A serve flag's value as a launch-config YAML would carry it: a number as a number, the rest as written."""
    if isinstance(v, str) and _NUMBER.fullmatch(v):
        return int(v) if v.lstrip("-").isdigit() else float(v)
    return v


def scenario(p: dict, env: Env) -> tuple[str | None, list[str], list[dict], object]:
    """(the scenario text, scorer reasons, substitutions, the Built) of a vLLM point, built as score.py builds a launch-config run."""
    import inferencex_runners as ir
    import score as sc
    import settings as st
    import support as sp
    args = {k: _typed(v) for k, v in p["launch"]["args"].items()}
    reasons, subs = [], []
    # As pd.py's pseudo_launch: a size the recipe leaves unstated is vLLM's default (1), the tensor-parallel size the row's.
    defaults = {"tensor-parallel-size": int(p["config"]["gpus"]), "pipeline-parallel-size": 1, "data-parallel-size": 1}
    derived = sorted(k for k in defaults if k not in args)
    for k, v in defaults.items():
        args.setdefault(k, v)
    if args["tensor-parallel-size"] != defaults["tensor-parallel-size"]:
        reasons.append(f"value_conflict:parallel.tp: the recipe states {args['tensor-parallel-size']}, the row {p['config']['gpus']}")
    if derived:
        subs.append({"kind": "estimated", "subject": "engine.parallel",
                     "detail": f"sizes perf-eval's serve_args leave unstated, taken as vLLM's default (tensor parallel: the "
                               f"row's tp): {', '.join(derived)}"})
    launch = {"roles": {"vllm": {"args": args, "env": dict(p["launch"]["env"])}}}
    readings = {s: st.Reading() for s in st.SOURCES}
    readings["launch_config"] = st.read_launch_config(launch)
    if readings["launch_config"].problems:
        reasons.append("conflict:launch_config_unreadable")
    if p["launch"].get("positional"):
        reasons.append("value_conflict:launch: serve_args carry positional values " + " ".join(p["launch"]["positional"]))
    cat = env.catalog_obj
    hw = str(p["config"]["hardware"]).lower()
    part_name = sp.catalog_part(cat, env.parts, hw) or hw
    c = st.decide(st.merge(readings, {}), env.field_list, part_name,
                  sc._facts_of(env, part_name, st.recorded_node_size(launch)))
    reasons += c.reasons
    subs += c.substitutions
    spec = c.mapped.get("engine.speculative.method", (None, None))[1]
    sup = sp.check(cat, env.parts, checkpoints=[p["launch"]["model"]], base_models={}, hardware=part_name,
                   spec_method=spec, num_spec_tokens=c.mapped.get("engine.speculative.num_spec_tokens", (None, None))[1])
    reasons += sup.reasons
    if reasons or sup.model is None or sup.chip is None:
        missing = f"model_not_in_catalog:{p['launch']['model']}" if sup.model is None else f"hardware_no_coefficients:{part_name}"
        return None, sorted(set(reasons or [missing])), subs, None
    catalog_size = cat.packaging(sup.chip)["gpus_per_node"]
    node = ir.NodeSize()
    if catalog_size is None:
        # As configiq_score.build: perf-eval records no node size (the recipe's num_gpus is the job's GPU request), so an
        # HGX baseboard is assumed and named.
        node = ir.NodeSize(gpus_per_node=ASSUMED_GPUS_PER_NODE, provenance="cluster.gpus_per_node: assumed HGX baseboard",
                           substitution=dict(NODE_SUBSTITUTION))
    name = f"p-{p['point_id'][:16]}"
    b = st.build(c, name=name, model=sup.model, part=st.Part(name=part_name), field_list=env.field_list,
                 catalog_node_size=catalog_size, node=node, draft_model=sup.drafter, launch_config=launch,
                 engine_kind="vllm")
    reasons += b.reasons
    subs += b.substitutions
    spec_block, _ = st.speculative_block(b.deployment["pools"][0]["engine"])
    if spec_block and b.acceptance_length is None:
        reasons.append("value_not_recorded:replay.acceptance_length: the row records no speculative acceptance")
    header = [f"point {p['point_id']}", f"{p['source']} row of {p['recorded']['date']} (prospective)",
              "GENERATED by orchestrator/prospective/prospective_score.py from the row's perf-eval recipe. Do not edit."]
    routed = dataclasses.replace(b, deployment={**b.deployment, "router": {"endpoint_picker_config": _ix().ROUTER_CONFIG_NAME}})
    text = st.to_yaml(routed, header)
    if not reasons:
        reasons += sc._diff_args(c.args, sc._parse_back(text), b)
    return text, sorted(set(reasons)), subs, b


def _ix():
    import inferencex_client as ix
    return ix


def score_point(p: dict, env: Env, work: Path, *, simulate: bool = True) -> dict:
    """One point: refused (G5), failed (a fault of the run), or scored with its grade, predictions and errors."""
    import assess as asx
    import configiq_score as cqs
    import grade as gr
    import result
    import score as sc
    ix = _ix()
    if p.get("reasons"):
        return refused(p, p["reasons"])
    if p["source"] != fz.VLLM_CI_PERF:
        return refused(p, ["engine_unsupported:prospective scoring of this source is not wired"])
    text, reasons, subs, b = scenario(p, env)
    faults = [r for r in reasons if asx.is_fault(r)]
    if faults:
        return {**p, "status": "failed", "fault": faults[0]}
    if reasons:
        return refused(p, reasons)
    cfg, w = p["config"], p["workload"]
    n = int(w["num_prompts"])
    ins, outs = [int(cfg["isl"])] * n, [int(cfg["osl"])] * n
    replay = ix.main_phase(ins, outs, int(cfg["concurrency"]))
    pdir = (Path(work) / "prospective" / p["point_id"]).resolve()
    pdir.mkdir(parents=True, exist_ok=True)
    name = f"p-{p['point_id'][:16]}"
    (pdir / f"{name}.yaml").write_text(text)
    router = ix.router_config_bytes()
    (pdir / ix.ROUTER_CONFIG_NAME).write_bytes(router)
    header_path, data_path = ix.write_trace(replay, pdir)
    argv = ix.replay_argv(env.blis, f"{name}.yaml", pdir, header_path, data_path, replay.sessions, replay.pool, SEED)
    argv += ["--catalog", str(env.catalog), "--registry", str(env.registry)] + sc.thinking_argv(b) + sc.api_server_argv(b)
    subs = subs + _client_substitutions(p)
    if not simulate:
        return {**p, "status": "unscored", "argv": argv[1:]}
    key = hashlib.sha256(b"\0".join([text.encode(), router, header_path.read_bytes(), data_path.read_bytes(),
                                      "\0".join(argv[1:]).encode()])).hexdigest()
    cache, kpath = pdir / "result.json", pdir / "result.key"
    if cache.exists() and kpath.exists() and kpath.read_text() == key:
        doc = json.loads(cache.read_text())
    else:
        doc, fault, g5 = cqs._run(argv, env, Path(work), p["point_id"])
        if g5:
            return {**p, "status": "refused", "grade": "G5", "g5_reason": g5, "g5_further": []}
        if fault:
            return {**p, "status": "failed", "fault": fault}
        cache.write_text(json.dumps(doc))
        kpath.write_text(key)
    try:
        result.requests_complete(doc, n)
        rows = result.rows(doc)
        s = ix.summarize(rows, ins, outs)
        subs += result.coefficient_substitutions(doc)
    except result.ResultError as e:
        return {**p, "status": "failed", "fault": f"blis_refused:{e.slug}"}
    except ValueError:
        return {**p, "status": "failed", "fault": "blis_refused:requests_not_the_points"}
    if s["mean_tpot_us"] is None:
        return {**p, "status": "failed", "fault": "blis_refused:metrics_incomplete"}
    pred = {"ttft_us": s["mean_ttft_us"], "tpot_us": s["mean_tpot_us"],
            "output_tput_per_gpu": output_tput_per_gpu(rows, int(p["config"]["gpus"]))}
    g = gr.grade(engine_version=env.engine_release,
                 release=gr.Release(None, True, why=f"{p['recorded']['image']} (a vLLM main-branch build)"),
                 substitutions=[x for x in subs if x["kind"] in gr.G2_KINDS] + gr.unchecked())
    return {**p, "status": "scored", "grade": g.grade, "substitutions": g.substitutions, "predicted": pred,
            "errors": errors(pred, p["measured"]), "simulator": env.simulator()}


def output_tput_per_gpu(rows: list[dict], gpus: int) -> float | None:
    """The simulated run's output throughput per GPU as vllm bench serve measures its own: every completed request's output
    tokens over the run's duration (the first request sent to the last finished), divided by the GPUs (perf-eval divides by
    tp). None when no request completed."""
    done = [r for r in rows if r.get("fate") == "completed"]
    if not done or gpus <= 0:
        return None
    start = min(r["arrival_us"] for r in done)
    end = max(r["arrival_us"] + r["e2e_us"] for r in done)
    if end <= start:
        return None
    return sum(r["output_tokens"] for r in done) / ((end - start) / 1e6) / gpus


def errors(pred: dict, meas: dict) -> dict:
    """Signed relative error in percent, (predicted - measured) / measured."""
    return {k: (pred[k] - meas[k]) / meas[k] * 100 for k in sorted(meas)
            if pred.get(k) is not None and meas.get(k) not in (None, 0)}


# ------------------------------------------------------------------ summaries

def config_key(p: dict) -> str:
    i = p["identity"]
    return str(i.get("config_sha256") or json.dumps({k: v for k, v in i.items() if k not in ("run_id", "artifact", "commit")},
                                                    sort_keys=True))


# The figure the ranking ranks on: the output throughput per GPU the benchmark recorded, against the simulated run's own. Not
# ranking.throughput_per_gpu, which derives a throughput from the two mean latencies: over the prospective rows that derivation
# is within 0.1% of the recorded figure at the median but 16% or more off for a tenth of them.
TPUT = "output_tput_per_gpu"


def regret(scored: list[dict]) -> dict:
    """The ranking (ranking.evaluate_values) over one point per configuration, the newest scored measurement of each, by its
    output throughput per GPU: recorded against simulated."""
    newest: dict[str, dict] = {}
    for p in scored:
        k = config_key(p)
        if k not in newest or p["recorded"]["date"] > newest[k]["recorded"]["date"]:
            newest[k] = p
    pts = []
    for k, p in sorted(newest.items()):
        c, pred, meas = p["config"], p["predicted"].get(TPUT), p["measured"].get(TPUT)
        if pred is None or not meas:
            continue
        pts.append({"model": c["model"], "hardware": c["hardware"], "isl": c["isl"], "osl": c["osl"], "key": k,
                    "pred": pred, "meas": meas})
    return {**ranking.evaluate_values(pts, TPUT), "configs": len(pts)}


def _err_stats(xs: list[float]) -> dict | None:
    if not xs:
        return None
    a = [abs(x) for x in xs]
    return {"n": len(xs), "mape": sum(a) / len(a), "median_ape": statistics.median(a), "mean_signed": sum(xs) / len(xs)}


def summary(source: str, freeze: fz.Freeze, outcomes: list[dict], pull: dict | None = None) -> dict:
    """The derived figures of one source's prospective rows: counts, the G5 reasons, the error of each figure and the
    ranking's regret. No measured or predicted value is in it (the upstream values are not ours to republish)."""
    scored = [o for o in outcomes if o["status"] == "scored"]
    by_status = Counter(o["status"] for o in outcomes)
    g5 = Counter(o["g5_reason"]["code"] for o in outcomes if o["status"] == "refused")
    subjects = Counter(f"{o['g5_reason']['code']}: {o['g5_reason'].get('subject', '')}".rstrip(": ")
                       for o in outcomes if o["status"] == "refused")
    return {"source": source, "split": "prospective", "disclaimer": fz.DISCLAIMER,
            "freeze": {"date": freeze.date, "basis": freeze.basis},
            "points": len(outcomes), "scored": by_status["scored"], "refused": by_status["refused"],
            "failed": by_status["failed"], "grades": dict(sorted(Counter(o["grade"] for o in scored).items())),
            "g5": dict(sorted(g5.items())), "g5_subjects": dict(subjects.most_common(10)),
            "errors": {k: _err_stats([o["errors"][k] for o in scored if k in o.get("errors", {})]) for k in ("ttft_us", "tpot_us", TPUT)},
            "regret": regret(scored),
            "measured_dates": {"first": min((o["recorded"]["measured_date"] for o in outcomes), default=None),
                               "last": max((o["recorded"]["measured_date"] for o in outcomes), default=None)},
            "pull": pull or {}}


def dormant(source: str) -> dict:
    """The summary of a source the harness does not pull yet."""
    return {"source": source, "split": "prospective", "disclaimer": fz.DISCLAIMER, "dormant": fz.DORMANT[source]}
