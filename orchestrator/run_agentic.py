#!/usr/bin/env python3
"""Score BLIS against one agentic InferenceX row: mean TTFT + TPOT, apples-to-apples.

An `agentic_traces` row is one AgentX benchmark against one vLLM server. inference-sim
replays that benchmark exactly (`blis replay --agentic-scenario inferencex-agentx-mvp`),
emitting the same mean TTFT and mean inter-token latency the row measured. This driver
ties the pieces together and shapes the result into the dashboard's existing per-point
CSV, so `build_summary.py` scores it with no new scoring code:

  the row            fetch_agentic_rows.py (API) -> measured mean_ttft / mean_tpot (the
                     MEASURED side) + the deployment topology (model, gpu, precision,
                     parallelism, spec method).
  the replay args    agentic_replay_args(row, server) -> --concurrency (from the row),
                     --benchmark-duration 3600s (the documented AgentX window the measured
                     runs used) and --speculative-acceptance-length (from the server log,
                     with PR #19's no-guess rule). --seed is left to blis's default of 42,
                     which matches InferenceX's --random-seed 42 -- not READ per row, so
                     still a FIXED workload rather than a bit-exact per-row replay.
  the corpus         the alias the run's aiperf command loaded (--public-dataset, from the
                     job log, or --corpus-alias) names the catalog replay workload
                     (agentx-mvp-uncapped or agentx-mvp). resolve_agentic_corpus.py downloads
                     its traces.jsonl at the entry's revision; here the file must have the
                     entry's full sha256, and the entry is passed whole as --workload-spec.
  the scenario       gen_scenarios.emit() over the row's topology -> the Scenario +
                     Deployment YAML `blis replay` prices the server from (the SAME writer
                     the single-turn path uses, so the deployment is described identically).
  the prediction     `blis replay … --format json` -> the Result document on standard
                     output, validated (orchestrator/ingest/result.py); its metrics
                     ttft_mean_ms / tpot_mean_ms (the PREDICTED side, DEV-8).

LEGACY. The scored pipeline is ingest/score.py with ingest/replay.py, which reads every replay
input from the run's own aiperf export and passes it: the seed, the duration, the 300 s
per-trajectory idle cap (trace_idle_gap_cap_s), the per-lane warm-up (warmup requests per
lane), the trajectory window, the grace period and the corpus filter. This driver passes none
of the last four, so its numbers are not comparable with the scored points'. BLIS can state
the cap and the warm-up (inference-sim #1971, closed); this driver has not been updated to.

A row with a refusal (unsupported model/hardware, or a speculative run with no stated
synthetic acceptance) is emitted as NOT scored, never run with a guessed value.

Fidelity: because the seed is not read per row (it is left at blis's default of 42, which
matches InferenceX's runs) this scores blis against a FIXED agentic workload -- seed 42 over
a 3600s window -- NOT a bit-exact reproduction of each measured run. The emitted corpus
records this (AGENTIC_FIDELITY) so a reader does not read it as the latter.

Mean TTFT + TPOT only: this reuses the existing summary.json shape and UI. An agentic row
is a single concurrency point, so it has no shape curve -- build_summary.py already treats
a <3-point sweep as shapeless (MAPE computed, shape null), so nothing downstream changes.

This is a LOCAL driver (run by hand against API data), NOT wired into the automated
nightly/ci-verify pipeline -- that still scores the db-dump. The blis binary, catalog and
registry it uses are the ones evaluate.sh already built into $WORK.

Usage:
    python orchestrator/run_agentic.py \
        --row .work/agentic/row-439932.json \
        --server-log .work/agentic/server-439932.log \
        --corpus-alias semianalysis_cc_traces_weka_062126 \
        --corpus .work/agentic/corpus/traces.jsonl \
        --blis $WORK/inference-sim/blis --catalog $WORK/catalog --registry $WORK/registry \
        --out-dir .work/agentic/scored
        # --job-log is optional: it pins --max-context-length, and its --public-dataset
        # must agree with --corpus-alias when both are given.
"""

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "ingest"))

import result  # noqa: E402

from extract_agentic_replay_args import (AGENTX_SCENARIO, _nested, parse_job_log,  # noqa: E402
                                         parse_server_log)
from gen_scenarios import DrafterError, PackagingError, emit, speculative_drafter  # noqa: E402
import blis_commands as bc  # noqa: E402
import support as sp  # noqa: E402
from resolve_agentic_corpus import CorpusError, catalog_entry, check  # noqa: E402
from settings import recorded_node_size  # noqa: E402

# Agentic InferenceX model/GPU slug -> blis-catalog name. SEPARATE from the single-turn
# extractor's maps (direct_corpus_common.MODELS/CHIPS), which were curated for the models
# NVIDIA published on the db-dump: the agentic rows measure newer models the catalog has
# since gained graphs for. Keeping the two maps independent is the plan's "two sources,
# one pipeline" separation -- extending the single-turn map here would drift it from its
# documented provenance. A slug absent here is NOT scored (see sweep_from_row): the #15
# "unsupported model" rule -- carried as not-scored, never priced with a guess.
#
# Verified against blis-catalog 0.3.0's models/ directory (each name is a graph dir there).
AGENTIC_MODELS = {
    "kimik3": "kimi-k3",
    "kimik2.5": "kimi-k2.5",
    "kimik2.6": "kimi-k2.6",
    "dsv4": "deepseek-v4-pro",
    "dsv4flash": "deepseek-v4.1-flash",
    "minimaxm3": "minimax-m3",
    "glm5": "glm-5",
    "glm5.1": "glm-5",
    "qwen3.5": "qwen3.5-397b-a17b",
}

# Agentic GPU slug -> blis-catalog hardware. Only parts blis-registry prices are scoreable;
# a chip absent here (gb200/gb300/mi355x/tpuv7 appear in agentic rows) is NOT scored, the
# same rule as the model map -- the registry has no coefficients for a new hardware family.
AGENTIC_CHIPS = {"h100": "h100", "h200": "h200", "b200": "b200", "b300": "b300"}

# The CSV columns build_summary.py requires (its EXPECTED_HEADER). Latencies in MICROSECONDS.
# Derive from build_summary so a column added there never silently drifts here.
import build_summary as _bs  # noqa: E402  (only for the header contract)
CSV_HEADER = _bs.EXPECTED_HEADER

# The scored tier. build_summary.py maps "ALL (approximate)" to the "all" bucket ONLY --
# NOT the stricter "measured_or_resolved". Agentic points belong in "all": the deployment is
# rebuilt from API fields and seed/duration are defaulted (not read per row), so they are not
# the bit-exact, fully-stated configuration the measured_or_resolved tier is for. Putting them
# there would show them beside exactly-configured single-turn points as if equally pinned
# (PR #21 review, point 5).
AGENTIC_TIER = "ALL (approximate)"

# Whether the agentic replay reproduces the exact measured run (bit-exact) or a fixed
# workload. Surfaced in the emitted corpus so a reader never mistakes one for the other.
AGENTIC_FIDELITY = "fixed-workload"

# The AgentX sending window passed to every agentic replay. 3600s is the documented setting
# every InferenceX agentic job log checked actually ran (blis's scenario default is 1800s),
# so passing it matches the measured runs' request population without reading the job log.
AGENTIC_DURATION_S = 3600

# Agentic rows carry no isl/osl workload; label them by the scenario the harness replays.
AGENTIC_LABEL = "agentx"

# The deployment's max_model_len is the run's own, never chosen here (X19, design §11.2): it is
# copied from the run's recorded engine configuration (the launch configuration or the passed
# args, else the resolved config's max_seq_len), as the API scorer reads it (ingest/settings.py). One the run did not
# record is left unset in the scenario, and blis refuses what it cannot resolve. The replay
# filters traces against it (the workload's max_context_length: max_model_len), so a context the
# run never stated would drop or keep the wrong traces.
MAX_MODEL_LEN = "max_model_len"


def recorded_max_model_len(server_log: str, launch: dict | None) -> tuple[dict, list[str]]:
    """The stated_config entry for the max_model_len the run's server log records (None when it
    records none: gen_scenarios.emit then leaves it unset, so the engine resolves it, or blis
    refuses), and the refusals: two sources of the same stage that disagree are value_conflict
    (design §11.2, §11.4)."""
    import settings as st

    readings, _ = st.read_all(server_log, launch)
    setting = st.merge(readings, st.load_vllm_defaults()[0]).get(MAX_MODEL_LEN)
    if setting is None or setting.value is None:
        return {MAX_MODEL_LEN: None}, []
    if setting.conflict:
        return {}, [f"value_conflict: the run records max_model_len as {setting.conflict}"]
    return {MAX_MODEL_LEN: int(setting.value)}, []


def support_refusals(row: dict) -> list[str]:
    """Reasons the row's deployment cannot be priced: an unsupported model or chip.

    These are the #15 "unsupported model / new hardware" cases -- a row InferenceX measured
    that the pinned catalog/registry has no graph or coefficients for. They are reported as
    refusals (carried as not-scored), never priced with a guess, exactly as PR #19's
    log-derived refusals are.
    """
    out = []
    slug, gpu_raw = row.get("model"), row.get("hardware")
    if slug not in AGENTIC_MODELS:
        out.append(f"model {slug!r} is not in the pinned catalog (no graph to price it)")
    if gpu_raw not in AGENTIC_CHIPS:
        out.append(f"hardware {gpu_raw!r} has no registry coefficients")
    return out


def agentic_replay_args(row: dict, server: dict) -> tuple[list[str], list[str]]:
    """The `blis replay --agentic-scenario` args for one row, and any refusals.

    Unlike PR #19's `replay_args` (which reads every input from the CI job log and REFUSES a
    row whose seed/corpus it cannot read), this builds the args from what is reachable
    WITHOUT the job log, because the job log lives on an external GitHub repo
    (SemiAnalysisAI/InferenceX) whose Actions logs the dashboard's token cannot read:

      --concurrency                 from the row (the API states it)
      --benchmark-duration 3600s    the documented AgentX sending window: every InferenceX
                                    agentic job log checked ran --benchmark-duration 3600,
                                    so passing it (rather than blis's 1800s scenario default)
                                    matches the measured runs' request population without
                                    needing the job log (AGENTIC_DURATION_S).
      --speculative-acceptance-length  from the SERVER log (restored in the dump / API),
                                    with PR #19's rule: a speculative run is refused unless
                                    its acceptance is a stated synthetic value, never guessed
      --corpus / --corpus-sha256    supplied by the caller, checked against the catalog entry of
                                    the corpus alias the run loaded

    What it does NOT pass, and why that is a documented tradeoff rather than a refusal:

      --seed              only the job log states the exact seed; omitted, blis uses its
                          default of 42 (cmd/root.go:853). That default HAPPENS to match
                          InferenceX, whose job logs all run --random-seed 42, so the fixed
                          workload likely matches the measured seed -- but we do not read it
                          to confirm per row, so this is still a fixed, not bit-exact, replay.
                          The seed selects WHICH traces populate the lanes.

    So the comparison is blis-vs-InferenceX on a FIXED agentic workload (seed 42, 3600s),
    not a bit-exact per-row reproduction (the seed/duration are not read from each row's job
    log). The emitted corpus records this (AGENTIC_FIDELITY). Two speculation cases are
    REFUSED rather than guessed: a run with no stated synthetic acceptance (its acceptance
    would be invented), and a row the API marks speculative whose server log states no
    speculative_config at all (it would otherwise be priced as plain decoding).
    """
    refusals = []
    args = ["--agentic-scenario", AGENTX_SCENARIO,
            "--benchmark-duration", f"{AGENTIC_DURATION_S}s"]
    conc = row.get("conc")
    if conc is None:
        refusals.append("row does not state concurrency")
    else:
        args += ["--concurrency", str(int(conc))]
    # A row the API marks speculative whose server log does NOT state a speculative_config
    # must be refused, not scored. Most agentic server logs have no `non-default args` line
    # (3 of 5 models sampled), so `server` is empty for them. Without this check the row is
    # priced as PLAIN decoding -- a drafting deployment scored with no draft -- and the
    # resulting error is reported as BLIS's, when it is really a dropped speculation setting
    # (PR #21 review). This is a WRONG number, worse than a missing one.
    row_spec = (row.get("spec_method") or "none")
    if row_spec != "none" and "speculative_method" not in server:
        refusals.append(f"row is speculative (spec_method={row_spec!r}) but its server log "
                        f"states no speculative_config: it would be priced as plain decoding")
    if "speculative_method" in server:
        if server.get("rejection_sample_method") != "synthetic":
            refusals.append("speculative run without a synthetic acceptance setting: "
                            "its acceptance is an outcome, not a stated value")
        elif "synthetic_acceptance_length" not in server:
            refusals.append("synthetic speculative run with no synthetic_acceptance_length")
        else:
            # repr: the shortest text that reads back as the same float (3.84 stays "3.84").
            args += ["--speculative-acceptance-length",
                     repr(server["synthetic_acceptance_length"])]
    return args, refusals


def _attention_dp_size(row: dict) -> int:
    """The attention-DP width of a DP-attention decode deployment, from the row.

    A DP-attention run shards attention over num_decode_gpu / decode_tp replicas (e.g.
    32 GPUs / tp8 = dp4). Derived rather than guessed; falls back to 1 when the row does
    not mark DP attention, and to 2 only if the fields are missing on a DP-attention row
    (a conservative non-1 default rather than a silent 1)."""
    if not row.get("decode_dp_attention"):
        return 1
    gpus = int(row.get("num_decode_gpu") or 0)
    tp = int(row.get("decode_tp") or 0)
    if gpus and tp and gpus % tp == 0 and gpus // tp > 1:
        return gpus // tp
    # InferenceX divides a DP-attention run's GPUs by the tensor width for some multi-node rows, so num_decode_gpu reads tp (4 for a
    # tp4 x dp4 run on 16 GPUs). Expert parallelism over the attention groups then states the width: ep = tp x dp.
    ep = int(row.get("decode_ep") or 0)
    if gpus and tp and gpus <= tp and ep > tp and ep % tp == 0:
        return ep // tp
    return 2


def read_server_log(server_log: str) -> dict:
    """parse_server_log's speculative setting, and the draft checkpoint the log's
    speculative_config names (`draft_model`, as the log spells it), which the scenario's drafter
    is resolved from (gen_scenarios.speculative_drafter). Read here, not in
    extract_agentic_replay_args.py, which the contract scorer imports and this does not change."""
    out = parse_server_log(server_log)
    i = server_log.find("non-default args: {")
    spec = _nested(server_log[i:], "speculative_config") if i >= 0 else None
    if spec is not None and (m := re.search(r"'model':\s*'([^']+)'", spec)):
        out["draft_model"] = m.group(1)
    return out


def sweep_from_row(row: dict, server: dict | None = None, node_size: int | None = None,
                   engine: dict | None = None) -> dict:
    """A gen_scenarios.emit()-shaped deployment dict from an agentic API row.

    Maps the row's slugs to catalog names and its parallelism the same way the direct
    extractor does, so the scenario describes the measured deployment. The caller must
    first check support_refusals(row) is empty; this assumes the model and chip are known.

    `server` (parse_server_log output) supplies the speculative method and K. A speculative
    row's scenario MUST carry a `speculative:` block: `blis replay` refuses
    --speculative-acceptance-length when the scenario drafts no tokens
    (cmd/speculative_acceptance.go:87). So the method + num_speculative_tokens are written
    into stated_config, and gen_scenarios.emit() renders the block.

    `engine` holds the engine settings taken from the run (recorded_max_model_len), copied into
    stated_config.
    """
    server = server or {}
    slug, gpu_raw = row.get("model"), row.get("hardware")
    model = AGENTIC_MODELS[slug]
    chip = AGENTIC_CHIPS[gpu_raw]
    tp = int(row.get("decode_tp") or 1)
    ep = int(row.get("decode_ep") or 1)
    dp = _attention_dp_size(row)
    precision = row.get("precision") or "fp8"
    spec = row.get("spec_method") or "none"
    tag = f"tp{tp}"
    if ep > 1:
        tag += f"-ep{ep}"
    if dp > 1:
        tag += f"-dp{dp}"
    if spec != "none":
        tag += f"-{spec}"
    scenario = f"{model}-{chip}-{precision}-vllm-{tag}-agentx.yaml"
    # The scenario must draft for the acceptance-length flag to apply. method comes from the
    # server log's speculative_config (its vLLM name, e.g. dspark/mtp/eagle3 -- all priced by
    # blis, sim/config.go:317); K from num_speculative_tokens. Every other engine setting
    # is written only when the run stated it, as on the single-turn path (X19).
    stated: dict = dict(engine or {})
    if spec != "none" and server.get("num_speculative_tokens"):
        stated["speculative_method"] = server.get("speculative_method") or spec
        stated["num_speculative_tokens"] = int(server["num_speculative_tokens"])
        if server.get("draft_model"):
            stated["draft_model"] = server["draft_model"]
    return {
        "scenario": scenario,
        "model": model,
        "gpu": chip,
        "framework": "vllm",
        "precision": precision,
        "serving": "aggregated",
        "spec_method": spec,
        "parallelism": {"tp_size": tp, "pp_size": 1,
                        "attention_dp_size": dp,
                        "moe_ep_size": ep,
                        "moe_tp_size": 1 if ep > 1 else tp},
        "stated_config": stated,
        # An agentic run has no isl:osl pair. Its max_model_len is the run's own (stated_config).
        "workload": "0:0",
        # The GPUs in one node as the run recorded them (settings.recorded_node_size), or None:
        # gen_scenarios.emit() writes it only for a chip whose catalog entry fixes none.
        "gpus_per_node": node_size,
    }


def measured_us(row: dict) -> tuple[float, float]:
    """(measured_ttft_us, measured_tpot_us) from the row. The API reports SECONDS; the CSV
    convention is microseconds, so both are scaled by 1e6."""
    m = row.get("metrics") or {}
    ttft_s = m.get("mean_ttft")
    tpot_s = m.get("mean_tpot")
    if ttft_s is None or tpot_s is None:
        raise SystemExit("row.metrics is missing mean_ttft/mean_tpot")
    return float(ttft_s) * 1e6, float(tpot_s) * 1e6


def predicted_us(doc: dict) -> tuple[float, float]:
    """(pred_ttft_us, pred_tpot_us) from a blis Result document, in microseconds.

    Both are read by their metric-registry identifiers (DEV-8): ttft_mean_ms, and tpot_mean_ms,
    the per-token (latency - TTFT) / (OSL - 1) averaged per request, which is what
    InferenceX/aiperf reports as mean_tpot. It is not the per-decode-step interval, which under
    speculative decoding is about the acceptance length times larger. A Result without either
    figure fails loud.
    """
    try:
        return result.figure(doc, result.TTFT_MEAN_MS) * 1e3, result.figure(doc, result.TPOT_MEAN_MS) * 1e3
    except result.ResultError as e:
        raise SystemExit(f"blis Result: {e}")


def csv_row(row: dict, sweep: dict, pred_ttft_us: float, pred_tpot_us: float) -> dict:
    """One build_summary.py CSV row for a scored agentic point."""
    meas_ttft_us, meas_tpot_us = measured_us(row)
    return {
        "scenario": sweep["scenario"],
        "model": sweep["model"],
        "gpu": sweep["gpu"],
        "label": AGENTIC_LABEL,
        "concurrency": int(row.get("conc") or 1),
        "meas_tpot_us": round(meas_tpot_us, 3),
        "pred_tpot_us": round(pred_tpot_us, 3),
        "meas_ttft_us": round(meas_ttft_us, 3),
        "pred_ttft_us": round(pred_ttft_us, 3),
        "estimate_tpot_us": 0.0,
        "estimate_ttft_us": 0.0,
        "tier_unbracketed": AGENTIC_TIER,
    }


def facets_corpus(sweep: dict, row: dict) -> dict:
    """A minimal corpus JSON in the shape build_summary.py:read_corpus_facets joins on
    (scenario, label). Carries the deployment facets and marks the workload agentic."""
    return {
        "source": "SemiAnalysis InferenceX (agentic_traces, live API)",
        "benchmark_type": "agentic_traces",
        # Not a bit-exact per-row replay: seed and sending-window duration are left at blis's
        # defaults (the CI job log that states them is on an unreadable external repo), so the
        # replay is a FIXED agentic workload. Recorded so a reader never reads these numbers
        # as an exact reproduction of each measured run.
        "fidelity": AGENTIC_FIDELITY,
        "fidelity_note": ("seed and benchmark-duration are blis defaults, not the measured "
                          "run's values; concurrency and speculative acceptance are read"),
        "sweeps": [{
            "scenario": sweep["scenario"],
            "label": AGENTIC_LABEL,
            "model": sweep["model"],
            "gpu": sweep["gpu"],
            # The UI groups a workload by isl_osl; agentic has none, so surface the label
            # (sweep["workload"] is the 0:0 placeholder an agentic run has).
            "workload": AGENTIC_LABEL,
            "framework": sweep["framework"],
            "precision": sweep["precision"],
            "serving": sweep["serving"],
            "spec_method": sweep["spec_method"],
            "parallelism": sweep["parallelism"],
            "source_row_id": str(row.get("id")),
            "source_run_url": row.get("run_url"),
            "image": row.get("image"),
        }],
    }


def corpus_alias(job: dict, stated: str | None) -> tuple[str | None, list[str]]:
    """The corpus alias the run loaded, and every reason it is not known. The job log's
    --public-dataset and --corpus-alias are two records of one fact: either one is enough,
    and two that differ are a conflict. With neither, the corpus is not recorded, and no
    alias is assumed."""
    logged = job.get("corpus_alias")
    if logged and stated and logged != stated:
        return None, [f"the job log's --public-dataset {logged!r} and --corpus-alias {stated!r} differ"]
    alias = logged or stated
    if not alias:
        return None, ["the corpus the run loaded is not recorded: give --corpus-alias or a job log "
                      "with the aiperf command"]
    return alias, []


def workload_spec(entry: dict) -> str:
    """The catalog entry's replay definition, as the --workload-spec document blis reads."""
    import yaml

    doc = yaml.safe_load(Path(entry["path"]).read_text())
    return yaml.safe_dump({"replay": doc["replay"]}, sort_keys=False)


def build_blis_argv(blis: str, scenario_name: str, scenarios_dir: str, catalog: str,
                    registry: str, corpus: str, corpus_sha256: str,
                    replay: list[str], workload_spec_path: str) -> list[str]:
    """The full `blis replay --agentic-scenario` command. `replay` is PR #19's arg list,
    which already carries --agentic-scenario + --seed/--concurrency/--benchmark-duration
    and (for a synthetic-acceptance run) --speculative-acceptance-length; the flags override
    the workload spec, which is the catalog entry of the corpus the run loaded. The Result is
    written to standard output as JSON."""
    return [
        blis, "replay",
        *replay,
        "--workload-spec", workload_spec_path,
        "--corpus", corpus,
        "--corpus-sha256", corpus_sha256,
        "--scenario", scenario_name,
        "--scenarios", scenarios_dir,
        "--catalog", catalog,
        "--registry", registry,
        "--format", "json",
    ]


def write_csv(rows: list[dict], path: Path) -> None:
    import csv
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_HEADER)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--row", required=True, help="row-<id>.json from fetch_agentic_rows.py")
    ap.add_argument("--server-log", required=True)
    ap.add_argument("--job-log", default=None,
                    help="optional CI job log; its aiperf --max-context-length is passed to the replay, "
                         "and its --public-dataset names the corpus. Omit when the external repo's "
                         "Actions logs are unreadable; seed/duration are left to blis's defaults regardless.")
    ap.add_argument("--corpus-alias", default=None,
                    help="the --public-dataset alias the run's aiperf command loaded; required "
                         "unless --job-log states it")
    ap.add_argument("--corpus", required=True,
                    help="traces.jsonl, as resolve_agentic_corpus.py downloaded it for the alias")
    ap.add_argument("--corpus-sha256", default=None,
                    help="optional; when given it must equal the catalog entry's sha256")
    ap.add_argument("--blis", required=True, help="the blis binary; it runs in its own directory")
    ap.add_argument("--catalog", required=True)
    ap.add_argument("--registry", required=True)
    ap.add_argument("--launch-config", default=None,
                    help="the run's launch_config JSON; its resources.gpus_per_node is the node size, "
                         "needed for a chip whose catalog entry fixes none")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    # blis runs in its binary's directory, so every path it is given is absolute.
    out = Path(args.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    row = json.loads(Path(args.row).read_text())
    server = read_server_log(Path(args.server_log).read_text())
    # The job log is OPTIONAL: the external repo's Actions logs are usually unreadable, and
    # seed/duration are deliberately left to blis's defaults (see agentic_replay_args). When
    # present, its --public-dataset names the corpus and its --max-context-length (the client's
    # trace filter, not the engine's max_model_len) is passed to the replay as recorded.
    job = {}
    if args.job_log:
        jt = Path(args.job_log).read_text()
        job = parse_job_log(jt) if jt.strip() else {}

    replay, refusals = agentic_replay_args(row, server)
    if "max_context_length" in job:
        replay += ["--max-context-length", str(job["max_context_length"])]
    # The deployment's max_model_len, from the run (design §11.2; X19).
    launch = json.loads(Path(args.launch_config).read_text()) if args.launch_config else None
    engine, why = recorded_max_model_len(Path(args.server_log).read_text(), launch)
    refusals += why
    # Unsupported model / new hardware (the #15 case) is a refusal too, read from the row
    # itself. Combine both so an unscoreable row is not run at all.
    refusals = support_refusals(row) + refusals
    # The corpus the run loaded decides the catalog workload it is scored with (COV-12).
    alias, why = corpus_alias(job, args.corpus_alias)
    refusals += why
    entry = None
    if alias is not None:
        try:
            entry = catalog_entry(Path(args.catalog), alias)
        except CorpusError as e:
            refusals.append(str(e))

    if refusals:
        # Not scored: either the replay args are incomplete (running would require guessing
        # a value, which the no-tuning rule forbids) or the model/hardware is unsupported
        # (#15). Record why and stop (no CSV row, no blis run).
        (out / "refusals.json").write_text(json.dumps(
            {"row_id": str(row.get("id")), "refusals": refusals}, indent=2) + "\n")
        print(f"row {row.get('id')} NOT scored ({len(refusals)} refusal(s)):", file=sys.stderr)
        for r in refusals:
            print(f"  - {r}", file=sys.stderr)
        return 0

    # Supported and replayable: build the deployment sweep + its facets corpus. `server`
    # supplies the speculative method/K the scenario must draft with, `engine` the run's
    # max_model_len (copied, or left unset when the run records none).
    sweep = sweep_from_row(row, server=server, node_size=recorded_node_size(launch), engine=engine)
    corpus_doc = facets_corpus(sweep, row)
    (out / "agentic_corpus.json").write_text(json.dumps(corpus_doc, indent=2) + "\n")

    # Write the scenario the row's deployment prices from, into a scenarios dir blis reads.
    scen_dir = out / "scenarios"
    scen_dir.mkdir(exist_ok=True)
    # The file must be the entry's corpus, by its full sha256; a stated --corpus-sha256 that
    # differs from the entry's is refused as well, never preferred to it.
    if args.corpus_sha256 is not None and args.corpus_sha256.lower() != entry["sha256"]:
        raise SystemExit(f"--corpus-sha256 {args.corpus_sha256} is not the sha256 the catalog workload "
                         f"{entry['workload']} pins ({entry['sha256']})")
    try:
        check(Path(args.corpus), entry)
    except CorpusError as e:
        raise SystemExit(str(e))
    spec_path = out / "workload-spec.yaml"
    spec_path.write_text(workload_spec(entry))

    blis = str(Path(args.blis).resolve())
    try:
        cat = sp.Catalog(blis=blis, root=Path(args.catalog).resolve())
        packaging = cat.packaging(sweep["gpu"])
        text = emit(sweep, {AGENTIC_LABEL}, packaging, speculative_drafter(cat, sweep))
    except DrafterError as e:
        # The run drafts with a checkpoint the catalog has no drafter entry for: pricing it
        # without the draft would score a drafting run as plain decoding.
        (out / "refusals.json").write_text(json.dumps(
            {"row_id": str(row.get("id")), "refusals": [str(e)]}, indent=2) + "\n")
        print(f"row {row.get('id')} NOT scored: {e}", file=sys.stderr)
        return 0
    except PackagingError as e:
        # The chip's entry fixes no node size and the row records none: the point is not scored
        # (G5 value_not_recorded), and no size is assumed.
        (out / "refusals.json").write_text(json.dumps(
            {"row_id": str(row.get("id")), "refusals": [f"value_not_recorded:cluster.gpus_per_node: {e}"]}, indent=2) + "\n")
        print(f"row {row.get('id')} NOT scored: {e}", file=sys.stderr)
        return 0
    except bc.CommandError as e:
        raise SystemExit(f"row {row.get('id')}: {e}")
    (scen_dir / sweep["scenario"]).write_text(text)

    argv = build_blis_argv(
        blis, sweep["scenario"], str(scen_dir), str(Path(args.catalog).resolve()),
        str(Path(args.registry).resolve()), str(Path(args.corpus).resolve()), entry["sha256"], replay,
        str(spec_path))
    print("running:", " ".join(argv), file=sys.stderr)
    try:
        doc, raw, _ = result.run(argv, blis=blis, cwd=str(Path(blis).parent))
    except result.RunFailed as e:
        sys.stderr.write(e.stderr[-4000:])
        raise SystemExit(f"blis replay failed for row {row.get('id')}")
    except result.ResultError as e:
        raise SystemExit(f"blis replay for row {row.get('id')}: {e}")
    (out / f"blis-result-{row.get('id')}.json").write_bytes(raw)

    pred_ttft_us, pred_tpot_us = predicted_us(doc)
    r = csv_row(row, sweep, pred_ttft_us, pred_tpot_us)
    write_csv([r], out / "points.csv")  # the shape build_summary.py --csv reads

    print(f"row {row.get('id')} scored -> {out/'points.csv'}")
    print(f"  measured ttft={r['meas_ttft_us']/1e3:.1f}ms tpot={r['meas_tpot_us']/1e3:.3f}ms "
          f"| predicted ttft={r['pred_ttft_us']/1e3:.1f}ms tpot={r['pred_tpot_us']/1e3:.3f}ms")
    return 0


if __name__ == "__main__":
    sys.exit(main())
