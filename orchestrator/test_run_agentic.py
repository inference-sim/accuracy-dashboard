#!/usr/bin/env python3
"""Behavioural tests for the agentic scoring driver.

No network and no real blis build: these feed a fixed agentic row and a fixed blis Result
document and check that the driver (1) maps the row to a scoreable deployment, (2) places
measured and predicted mean TTFT/TPOT in the right CSV columns and units, (3) refuses an
unsupported model/hardware or an unreplayable row rather than scoring it with a guess.

Run: python3 orchestrator/test_run_agentic.py
"""

import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_agentic as ra  # noqa: E402

HERE = Path(__file__).resolve().parent
FAILURES = []

# A fixed agentic row (the shape fetch_agentic_rows.py writes), trimmed to what the driver
# reads. mean_ttft / mean_tpot are in SECONDS, as the API reports them.
ROW = {
    "id": "439932", "model": "kimik3", "hardware": "b300", "precision": "fp4",
    "spec_method": "mtp", "decode_tp": 8, "decode_ep": 1, "decode_dp_attention": False,
    "conc": 2, "image": "vllm/vllm-openai:nightly-dev-x86_64-cu13.0.1-5894fdf",
    "run_url": "https://github.com/SemiAnalysisAI/InferenceX/actions/runs/31893747354",
    "benchmark_type": "agentic_traces",
    "metrics": {"mean_ttft": 1.69433, "mean_tpot": 0.00454},
}

# A Kimi-K3 server + job log pair that replay_args resolves with zero refusals.
SERVER_LOG = (
    "(APIServer pid=1) INFO  version 0.17.2rc1.dev4996+g5894fdf98\n"
    "non-default args: {'model': '/scratch/models/Kimi-K3', 'tensor_parallel_size': 8, "
    "'max_model_len': 262144, "
    "'speculative_config': {'method': 'dspark', 'model': 'Inferact/Kimi-K3-DSpark', 'num_speculative_tokens': 7, "
    "'rejection_sample_method': 'synthetic', 'synthetic_acceptance_length': 3.84}}\n"
)
# The same run with no max_model_len recorded anywhere in its server log.
SERVER_LOG_NO_LEN = SERVER_LOG.replace("'max_model_len': 262144, ", "")
def _result(metrics: dict) -> dict:
    """A schema-version-2 Result document with these figures (metric id -> value)."""
    return {"kind": "Result", "schema_version": 2, "name": "x",
            "metrics": {k: {"value": v, "samples": 10} for k, v in metrics.items()},
            "requests": {"generated": 10, "completed": 10, "timed_out": 0, "in_flight_at_horizon": 0,
                         "queued_at_horizon": 0, "not_started": 0, "length_capped": 0}}


def ck(label, ok, detail=""):
    print(f"  {'OK  ' if ok else 'FAIL'} {label}{(': ' + detail) if detail else ''}")
    if not ok:
        FAILURES.append(label)


def test_pure_functions():
    ck("a supported row has no support refusals", ra.support_refusals(ROW) == [])
    ck("an unsupported model is refused",
       any("not in the pinned catalog" in r
           for r in ra.support_refusals(dict(ROW, model="brand-new-model"))))
    ck("an unsupported chip is refused",
       any("no registry coefficients" in r
           for r in ra.support_refusals(dict(ROW, hardware="mi355x"))))

    server = ra.parse_server_log(SERVER_LOG)
    sweep = ra.sweep_from_row(ROW, server=server)
    ck("the row maps to the catalog model/chip",
       sweep["model"] == "kimi-k3" and sweep["gpu"] == "b300", str(sweep["scenario"]))
    ck("the scenario name marks it agentic",
       sweep["scenario"].endswith("-agentx.yaml"), sweep["scenario"])
    # Point 6: the scenario MUST draft (method + K) or blis refuses the acceptance flag.
    ck("the speculative method and K are written into the scenario config",
       sweep["stated_config"].get("speculative_method") == "dspark"
       and sweep["stated_config"].get("num_speculative_tokens") == 7,
       str(sweep["stated_config"]))

    # The draft checkpoint the log names reaches the scenario config, so the generator can name
    # the catalog drafter (inference-sim/blis-substrate#124); a log that names none adds none.
    eagle = ra.read_server_log(SERVER_LOG.replace(
        "{'method': 'dspark', 'model': 'Inferact/Kimi-K3-DSpark', ",
        "{'method': 'eagle3', 'model': 'Inferact/MiniMax-M3-EAGLE3', "))
    ck("the log's draft checkpoint is read", eagle.get("draft_model") == "Inferact/MiniMax-M3-EAGLE3", str(eagle))
    ck("the draft checkpoint is written into the scenario config",
       ra.sweep_from_row(ROW, server=eagle)["stated_config"].get("draft_model") == "Inferact/MiniMax-M3-EAGLE3")
    bare = ra.read_server_log(SERVER_LOG.replace("'model': 'Inferact/Kimi-K3-DSpark', ", ""))
    ck("a log that names no draft checkpoint adds none",
       "draft_model" not in ra.sweep_from_row(ROW, server=bare)["stated_config"])

    mt, mp = ra.measured_us(ROW)  # seconds -> microseconds
    ck("measured TTFT is seconds scaled to microseconds",
       abs(mt - 1.69433e6) < 1, f"{mt}")
    ck("measured TPOT is seconds scaled to microseconds",
       abs(mp - 4540.0) < 1, f"{mp}")

    # Point 1: predicted TPOT is the registry's tpot_mean_ms (per TOKEN), not the per-step
    # interval (itl_mean_ms here). Under DSpark they differ by ~AL, so reading the wrong one
    # inflates TPOT ~AL x.
    pt, pp = ra.predicted_us(_result({"ttft_mean_ms": 1500.0, "tpot_mean_ms": 4.5, "itl_mean_ms": 17.0}))
    ck("predicted TTFT is ms scaled to microseconds", abs(pt - 1.5e6) < 1, f"{pt}")
    ck("predicted TPOT comes from tpot_mean_ms (per token), not itl_mean_ms",
       abs(pp - 4500.0) < 1, f"{pp}")
    # A Result without tpot_mean_ms fails loud rather than silently using another figure.
    try:
        ra.predicted_us(_result({"ttft_mean_ms": 1500.0, "itl_mean_ms": 17.0}))
        ck("a Result without tpot_mean_ms is rejected", False, "no error raised")
    except SystemExit:
        ck("a Result without tpot_mean_ms is rejected", True)

    r = ra.csv_row(ROW, sweep, pt, pp)
    import build_summary as bs
    ck("the CSV row has exactly build_summary's columns",
       list(r.keys()) == bs.EXPECTED_HEADER, str(list(r.keys())))
    ck("measured and predicted land in the right columns",
       r["meas_ttft_us"] == round(mt, 3) and r["pred_ttft_us"] == round(pt, 3)
       and r["meas_tpot_us"] == round(mp, 3) and r["pred_tpot_us"] == round(pp, 3))
    # Point 5: agentic points go in the "all" bucket, not the stricter measured_or_resolved.
    ck("the point is tagged the ALL tier (not measured_or_resolved)",
       r["tier_unbracketed"] == "ALL (approximate)", r["tier_unbracketed"])

    # agentic_replay_args: built from row + server log, NOT the CI job log.
    args, refusals = ra.agentic_replay_args(ROW, server)
    ck("no refusals for a supported, synthetic-acceptance row", refusals == [], str(refusals))
    ck("concurrency is taken from the row",
       "--concurrency" in args and args[args.index("--concurrency") + 1] == "2")
    # Point 3: duration 3600s is passed explicitly (the measured runs' window).
    ck("the AgentX duration 3600s is passed",
       "--benchmark-duration" in args
       and args[args.index("--benchmark-duration") + 1] == "3600s", str(args))
    ck("the synthetic acceptance length is passed from the server log",
       "--speculative-acceptance-length" in args
       and args[args.index("--speculative-acceptance-length") + 1] == "3.84")
    # Point 2: seed is NOT passed (left to blis's default of 42, which matches InferenceX).
    ck("seed is NOT passed (blis defaults to 42, matching InferenceX)",
       "--seed" not in args, str(args))
    # A speculative run whose acceptance is an outcome (not synthetic) is still refused.
    srv_nonsynth = {"speculative_method": "dspark", "rejection_sample_method": "rejection"}
    _, ref2 = ra.agentic_replay_args(ROW, srv_nonsynth)
    ck("a non-synthetic speculative run is refused (acceptance not a stated value)",
       any("synthetic acceptance" in x for x in ref2), str(ref2))
    # A row missing concurrency is refused rather than defaulted.
    _, ref3 = ra.agentic_replay_args({k: v for k, v in ROW.items() if k != "conc"}, {})
    ck("a row with no concurrency is refused", any("concurrency" in x for x in ref3), str(ref3))

    # The silent-speculation case (PR #21 re-review): the API row says spec_method=mtp
    # but the server log states no speculative_config (empty server dict -- most agentic logs
    # have no args line). Scoring it would price a drafting deployment as PLAIN decoding, so
    # it must be REFUSED, not scored. A wrong number is worse than a missing one.
    _, ref4 = ra.agentic_replay_args(dict(ROW, spec_method="mtp"), {})
    ck("a speculative row whose server log has no speculative_config is refused",
       any("priced as plain decoding" in x for x in ref4), str(ref4))
    ck("the refusal names the row's spec_method",
       any("mtp" in x for x in ref4), str(ref4))
    # A NON-speculative row with an empty server log is fine (no speculation to lose).
    _, ref5 = ra.agentic_replay_args(dict(ROW, spec_method="none"), {})
    ck("a non-speculative row with an empty server log is not refused for speculation",
       not any("plain decoding" in x for x in ref5), str(ref5))

    # Point 4: DP-attention width is derived from the row (num_decode_gpu / decode_tp),
    # not hard-coded to 2. A 32-GPU tp8 DP-attention row is dp4.
    dp_row = dict(ROW, decode_dp_attention=True, num_decode_gpu=32, decode_tp=8, decode_ep=32)
    ck("attention-DP width is derived from the row (32/8 = 4, not a hard-coded 2)",
       ra._attention_dp_size(dp_row) == 4, str(ra._attention_dp_size(dp_row)))
    ck("a non-DP row has attention_dp_size 1", ra._attention_dp_size(ROW) == 1)
    # A row whose GPU count reads the tensor width (the dump row of a tp4 ep16 DP-attention run says 4 GPUs; the run held 16): ep = tp x dp.
    ep_row = dict(ROW, decode_dp_attention=True, num_decode_gpu=4, decode_tp=4, decode_ep=16)
    ck("a DP-attention row whose GPU count reads the tensor width takes dp from ep / tp (16 / 4 = 4, not the fallback 2)",
       ra._attention_dp_size(ep_row) == 4, str(ra._attention_dp_size(ep_row)))
    ck("a DP-attention row with no usable fields still falls back to 2",
       ra._attention_dp_size(dict(ROW, decode_dp_attention=True, num_decode_gpu=4, decode_tp=4, decode_ep=0)) == 2)


# `blis catalog resolve --chip X --json` as inference-sim m1/packaging prints it, for a chip whose
# entry fixes no packaging (an 8-GPU HGX server): the scenario then states the node size.
CATALOG_CASE = (
    "if [ \"$1\" = catalog ]; then\n"
    "  echo \"{\\\"query\\\": \\\"$6\\\", \\\"identity\\\": \\\"$6\\\", \\\"reason\\\": \\\"\\\", "
    "\\\"packaging\\\": {\\\"gpus_per_node\\\": null, \\\"gpus_per_rack\\\": null}}\"; exit 0\n"
    "fi\n")


UNCAPPED = "semianalysis_cc_traces_weka_062126"
CAPPED = "semianalysis_cc_traces_weka_062126_256k"
CORPUS = b"{}\n"


def write_catalog(td: Path, uncapped_sha: str | None = None, capped_sha: str | None = None) -> None:
    """A catalog checkout with the two AgentX replay workloads, pinned to the test corpus's hash
    unless told otherwise."""
    want = hashlib.sha256(CORPUS).hexdigest()
    (td / "workloads").mkdir(exist_ok=True)
    for name, alias, repo, rev, sha in (
            ("agentx-mvp-uncapped", UNCAPPED, "semianalysisai/cc-traces-weka-062126",
             "23f152f6f0f9399a85901b89a6458def0ef16729", uncapped_sha or want),
            ("agentx-mvp", CAPPED, "semianalysisai/cc-traces-weka-062126-256k",
             "8fecd2fc56694469f758f0afbbb6335ad3043740", capped_sha or want)):
        (td / "workloads" / f"{name}.yaml").write_text(
            f"_comment: \"{name}\"\nreplay:\n  scenario: inferencex-agentx-mvp\n  harness_version: 0.12.0\n"
            f"  corpus:\n    loader: {alias}\n    format: weka-trace-v7\n    encoding: jsonl\n"
            f"    source:\n      huggingface: {repo}\n      revision: {rev}\n      file: traces.jsonl\n"
            f"      split: train\n    sha256: {sha}\n  random_seed: 42\n  max_context_length: max_model_len\n"
            f"  category: coding\n")
    # Kimi-K3 and the DSpark drafter its runs serve, which name each other (the run's
    # speculative_config names the drafter's repository).
    for name, doc, method in (
            ("kimi-k3", "source: {repo: moonshotai/Kimi-K3}\ndrafters: [kimi-k3-dspark]\n", None),
            ("kimi-k3-dspark", "source: {repo: Inferact/Kimi-K3-DSpark}\ntargets: [kimi-k3]\n", "dspark")):
        d = td / "models" / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "model.yaml").write_text(f"name: {name}\n{doc}")
        if method:
            (d / "graph.yaml").write_text(f"global: {{}}\nspeculator:\n  method: {method}\n")



NODE8 = {"resources": {"gpus_per_node": 8}}


def run_driver(td: Path, row: dict, blis_stub: str, alias: str | None = UNCAPPED,
               job_log: str | None = None, extra: list | None = None,
               launch: dict | None = NODE8, server_log: str = SERVER_LOG) -> subprocess.CompletedProcess:
    """Drive run_agentic.main() with a fake blis that prints a fixed Result document.

    By default passes NO --job-log: the external repo's Actions log is usually unreadable,
    and the driver must score without it (seed/duration default, concurrency from the row).
    The corpus the run loaded is then stated with --corpus-alias.
    """
    (td / "row.json").write_text(json.dumps(row))
    (td / "server.log").write_text(server_log)
    if not (td / "workloads").exists():
        write_catalog(td)
    blis = td / "blis_stub.sh"
    blis.write_text(blis_stub)
    blis.chmod(0o755)
    argv = [sys.executable, str(HERE / "run_agentic.py"),
            "--row", str(td / "row.json"), "--server-log", str(td / "server.log"),
            "--corpus", str(td / "traces.jsonl"), "--blis", str(blis),
            "--catalog", str(td), "--registry", str(td), "--out-dir", str(td / "out")]
    if alias is not None:
        argv += ["--corpus-alias", alias]
    if job_log is not None:
        (td / "job.log").write_text(job_log)
        argv += ["--job-log", str(td / "job.log")]
    if launch is not None:
        (td / "launch.json").write_text(json.dumps(launch))
        argv += ["--launch-config", str(td / "launch.json")]
    return subprocess.run(argv + (extra or []), capture_output=True, text=True)


RECORDING_STUB_HEAD = (
    "#!/usr/bin/env bash\n" + CATALOG_CASE +
    "[ \"$1\" = schema ] && exit 0\n"
    "printf '%s\\n' \"$@\" > \"$(dirname \"$0\")/argv.txt\"\n"
    "pwd > \"$(dirname \"$0\")/cwd.txt\"\n"
)


def _flag(argv: list, flag: str):
    return argv[argv.index(flag) + 1] if flag in argv else None


def test_driver_scores_each_alias_with_its_own_entry():
    doc = json.dumps(_result({"ttft_mean_ms": 1500.0, "tpot_mean_ms": 4.5}))
    for alias, name in ((UNCAPPED, "agentx-mvp-uncapped"), (CAPPED, "agentx-mvp")):
        with tempfile.TemporaryDirectory() as d:
            td = Path(d)
            (td / "traces.jsonl").write_bytes(CORPUS)
            r = run_driver(td, ROW, RECORDING_STUB_HEAD + f"echo '{doc}'\n", alias=alias)
            ck(f"{alias}: the driver scores", r.returncode == 0, r.stderr[-300:])
            argv = (td / "argv.txt").read_text().splitlines() if (td / "argv.txt").exists() else []
            spec = _flag(argv, "--workload-spec")
            text = Path(spec).read_text() if spec else ""
            ck(f"{alias}: blis is given the catalog entry {name} as --workload-spec",
               f"loader: {alias}\n" in text and "category: coding" in text and "_comment" not in text, text[:200])
            ck(f"{alias}: --corpus-sha256 is the entry's full hash",
               _flag(argv, "--corpus-sha256") == hashlib.sha256(CORPUS).hexdigest(), str(argv))


def test_driver_refuses_a_corpus_that_is_not_the_entrys():
    stub = "#!/usr/bin/env bash\n[ \"$1\" = schema ] && exit 0\necho 'blis should not run' >&2\nexit 7\n"
    with tempfile.TemporaryDirectory() as d:
        td = Path(d)
        (td / "traces.jsonl").write_bytes(CORPUS)
        full = hashlib.sha256(CORPUS).hexdigest()
        # The entry shares the file's 12-hex prefix but not its whole hash.
        write_catalog(td, uncapped_sha=full[:12] + ("0" if full[12] != "0" else "1") + full[13:])
        r = run_driver(td, ROW, stub)
        ck("a corpus matching the entry's hash only in its prefix is refused",
           r.returncode != 0 and "mismatch" in r.stderr and "should not run" not in r.stderr, r.stderr[-300:])
    with tempfile.TemporaryDirectory() as d:
        td = Path(d)
        (td / "traces.jsonl").write_bytes(CORPUS)
        r = run_driver(td, ROW, stub, extra=["--corpus-sha256", "0" * 64])
        ck("a --corpus-sha256 that is not the entry's is refused",
           r.returncode != 0 and "is not the sha256" in r.stderr, r.stderr[-300:])


def _scenario_engine(td: Path) -> dict:
    import yaml
    scen = list((td / "out" / "scenarios").glob("*.yaml"))
    return list(yaml.safe_load_all(scen[0].read_text()))[1]["pools"][0]["engine"] if scen else {}


def test_max_model_len_is_the_runs_own_and_never_a_default():
    doc = json.dumps(_result({"ttft_mean_ms": 1500.0, "tpot_mean_ms": 4.5}))
    ck("no AGENTIC_CONTEXT_DEFAULT constant remains", not hasattr(ra, "AGENTIC_CONTEXT_DEFAULT"))
    # An uncapped row with a recorded 1048576, and no job log: the scenario serves 1M tokens, so
    # the replay's max_context_length: max_model_len keeps the traces over 256k.
    long_log = SERVER_LOG.replace("'max_model_len': 262144", "'max_model_len': 1048576")
    with tempfile.TemporaryDirectory() as d:
        td = Path(d)
        (td / "traces.jsonl").write_bytes(CORPUS)
        r = run_driver(td, ROW, RECORDING_STUB_HEAD + f"echo '{doc}'\n", server_log=long_log)
        eng = _scenario_engine(td)
        argv = (td / "argv.txt").read_text().splitlines() if (td / "argv.txt").exists() else []
        spec = _flag(argv, "--workload-spec")
        ck("a recorded max_model_len 1048576 is copied, not replaced by 262144",
           r.returncode == 0 and eng.get("max_model_len") == 1048576, f"{eng} {r.stderr[-300:]}")
        ck("the uncapped replay filters by the deployment's max_model_len, so traces over 256k are kept",
           spec is not None and "max_context_length: max_model_len" in Path(spec).read_text()
           and "--max-context-length" not in argv, str(argv))
    # The resolved engine-config line alone (max_seq_len) is a record of the run as well.
    resolved = ("(EngineCore pid=7) INFO Initializing a V1 LLM engine (v0.32.0) with config: model='x', "
                "max_seq_len=524288, tensor_parallel_size=8\n")
    with tempfile.TemporaryDirectory() as d:
        td = Path(d)
        (td / "traces.jsonl").write_bytes(CORPUS)
        r = run_driver(td, ROW, RECORDING_STUB_HEAD + f"echo '{doc}'\n", server_log=SERVER_LOG_NO_LEN + resolved)
        ck("a max_model_len recorded only as resolved (max_seq_len) is copied",
           _scenario_engine(td).get("max_model_len") == 524288, r.stderr[-300:])
    # Not recorded: nothing is written. The scenario leaves max_model_len unset, and blis
    # resolves it or refuses the scenario; the driver assumes no value and asks for no field list.
    with tempfile.TemporaryDirectory() as d:
        td = Path(d)
        (td / "traces.jsonl").write_bytes(CORPUS)
        r = run_driver(td, ROW, RECORDING_STUB_HEAD + f"echo '{doc}'\n", server_log=SERVER_LOG_NO_LEN)
        ck("an unrecorded max_model_len is left unset in the scenario",
           r.returncode == 0 and "max_model_len" not in _scenario_engine(td) and bool(_scenario_engine(td)),
           r.stderr[-300:])
    # The launch configuration and the passed args are two records of the run; if they disagree
    # the point is not scored (value_conflict).
    launch = {"resources": {"gpus_per_node": 8},
              "roles": {"decode": {"args": {"max-model-len": 786432}}}}
    with tempfile.TemporaryDirectory() as d:
        td = Path(d)
        (td / "traces.jsonl").write_bytes(CORPUS)
        r = run_driver(td, ROW, "#!/usr/bin/env bash\nexit 7\n", launch=launch)
        ref = td / "out" / "refusals.json"
        ck("a run whose launch configuration and args give different max_model_len is not scored (value_conflict)",
           r.returncode == 0 and ref.exists()
           and any(x.startswith("value_conflict") for x in json.loads(ref.read_text())["refusals"]),
           r.stderr[-300:])
    # A launch configuration that states it is a record of the run as well.
    with tempfile.TemporaryDirectory() as d:
        td = Path(d)
        (td / "traces.jsonl").write_bytes(CORPUS)
        r = run_driver(td, ROW, RECORDING_STUB_HEAD + f"echo '{doc}'\n", server_log=SERVER_LOG_NO_LEN, launch=launch)
        ck("a max_model_len the launch configuration states is copied",
           _scenario_engine(td).get("max_model_len") == 786432, r.stderr[-300:])


def test_driver_reads_the_alias_from_the_job_log():
    doc = json.dumps(_result({"ttft_mean_ms": 1500.0, "tpot_mean_ms": 4.5}))
    log = f"+ aiperf profile --scenario inferencex-agentx-mvp --concurrency 2 --public-dataset {CAPPED}\n"
    with tempfile.TemporaryDirectory() as d:
        td = Path(d)
        (td / "traces.jsonl").write_bytes(CORPUS)
        r = run_driver(td, ROW, RECORDING_STUB_HEAD + f"echo '{doc}'\n", alias=None, job_log=log)
        argv = (td / "argv.txt").read_text().splitlines() if (td / "argv.txt").exists() else []
        spec = _flag(argv, "--workload-spec")
        ck("the job log's --public-dataset picks the capped entry",
           r.returncode == 0 and spec is not None and f"loader: {CAPPED}\n" in Path(spec).read_text(),
           r.stderr[-300:])
    for alias, log_, want in ((UNCAPPED, log, "differ"), (None, None, "not recorded")):
        with tempfile.TemporaryDirectory() as d:
            td = Path(d)
            (td / "traces.jsonl").write_bytes(CORPUS)
            r = run_driver(td, ROW, "#!/usr/bin/env bash\nexit 7\n", alias=alias, job_log=log_)
            ref = td / "out" / "refusals.json"
            ck(f"a corpus that is {want} is not scored",
               r.returncode == 0 and ref.exists() and any(want in x for x in json.loads(ref.read_text())["refusals"]),
               r.stderr[-300:])


def test_driver_scores_a_supported_row():
    with tempfile.TemporaryDirectory() as d:
        td = Path(d)
        (td / "traces.jsonl").write_bytes(CORPUS)
        # A fake blis: `schema validate result` accepts; `replay` records its argv and its
        # working directory and prints a fixed Result. The Result carries BOTH itl_mean_ms
        # (step interval) and tpot_mean_ms (per token) so the test confirms the driver reads
        # the per-token one.
        doc = json.dumps(_result({"ttft_mean_ms": 1500.0, "tpot_mean_ms": 4.5, "itl_mean_ms": 17.0}))
        stub = (
            "#!/usr/bin/env bash\n" + CATALOG_CASE +
            "[ \"$1\" = schema ] && exit 0\n"
            "printf '%s\\n' \"$@\" > \"$(dirname \"$0\")/argv.txt\"\n"
            "pwd > \"$(dirname \"$0\")/cwd.txt\"\n"
            f"echo '{doc}'\n"
        )
        r = run_driver(td, ROW, stub, launch={"resources": {"gpu_type": "b300", "gpus_per_node": 8}})
        ck("driver exits 0 on a supported, replayable row", r.returncode == 0,
           r.stderr[-300:])
        csv = td / "out" / "points.csv"
        ck("a points.csv is written", csv.exists())
        if csv.exists():
            lines = csv.read_text().strip().splitlines()
            ck("the CSV has a header + one data row", len(lines) == 2, str(lines))
            import build_summary as bs2
            ck("the header is build_summary's EXPECTED_HEADER",
               lines[0] == ",".join(bs2.EXPECTED_HEADER))
            row_cells = dict(zip(bs2.EXPECTED_HEADER, lines[1].split(",")))
            # Predicted TPOT = tpot_mean_ms (4.5ms = 4500us), NOT itl_mean_ms (17ms).
            ck("predicted TPOT in the CSV is the per-token metric (4500us, not 17000)",
               row_cells["pred_tpot_us"] == "4500.0", row_cells["pred_tpot_us"])
            ck("the CSV point is ALL tier", row_cells["tier_unbracketed"] == "ALL (approximate)")
        # Point 6: the scenario blis was given must carry a speculative: block (it drafts),
        # else blis would refuse --speculative-acceptance-length. And that flag is passed.
        argv = (td / "argv.txt").read_text() if (td / "argv.txt").exists() else ""
        ck("--speculative-acceptance-length is passed to blis",
           "--speculative-acceptance-length" in argv)
        ck("--benchmark-duration 3600s is passed to blis", "3600s" in argv)
        ck("no --metrics-path is passed; the Result is read from standard output",
           "--metrics-path" not in argv and "--format\njson" in argv, argv)
        cwd = (td / "cwd.txt").read_text().strip() if (td / "cwd.txt").exists() else ""
        ck("blis runs in its binary's directory", Path(cwd).resolve() == td.resolve(), cwd)
        scen = list((td / "out" / "scenarios").glob("*.yaml"))
        ck("a scenario file is written", len(scen) == 1, str(scen))
        if scen:
            y = scen[0].read_text()
            ck("the scenario drafts (has a speculative: block so the accept flag applies)",
               "speculative:" in y and "num_spec_tokens:" in y, y[-200:])
            ck("the scenario states engine: {kind: vllm} alone: no release or commit, no engine_version",
               yaml.safe_load(y.split("\n---\n", 1)[0])["engine"] == {"kind": "vllm"} and "engine_version" not in y, y[:600])
        corpus = td / "out" / "agentic_corpus.json"
        ck("a facets corpus is written", corpus.exists())
        if corpus.exists():
            doc = json.loads(corpus.read_text())
            ck("the corpus records the fixed-workload fidelity",
               doc.get("fidelity") == "fixed-workload", str(doc.get("fidelity")))


def test_driver_refuses_unsupported():
    with tempfile.TemporaryDirectory() as d:
        td = Path(d)
        (td / "traces.jsonl").write_text("{}\n")
        stub = "#!/usr/bin/env bash\necho 'blis should not run' >&2\nexit 7\n"
        r = run_driver(td, dict(ROW, model="brand-new-model"), stub)
        ck("driver exits 0 (not scored, not an error) on an unsupported model",
           r.returncode == 0, r.stderr[-200:])
        ck("no CSV is written for an unsupported row",
           not (td / "out" / "points.csv").exists())
        refusals = td / "out" / "refusals.json"
        ck("a refusals.json records why", refusals.exists())
        if refusals.exists():
            doc = json.loads(refusals.read_text())
            ck("the refusal names the unsupported model",
               any("brand-new-model" in x for x in doc["refusals"]), str(doc["refusals"]))


def test_driver_writes_the_recorded_node_size_and_refuses_a_row_that_records_none():
    import re
    with tempfile.TemporaryDirectory() as d:
        td = Path(d)
        (td / "traces.jsonl").write_text("{}\n")
        doc = json.dumps(_result({"ttft_mean_ms": 1500.0, "tpot_mean_ms": 4.5}))
        stub = "#!/usr/bin/env bash\n" + CATALOG_CASE + "[ \"$1\" = schema ] && exit 0\n" + f"echo '{doc}'\n"
        r = run_driver(td, ROW, stub, launch={"resources": {"gpu_type": "b300", "gpus_per_node": 8}})
        scen = next((td / "out" / "scenarios").glob("*.yaml")).read_text()
        m = re.search(r"^  gpus_per_node: (\d+)$", scen, re.M)
        ck("the recorded node size is written (b300, 8 per node)", r.returncode == 0 and m and m.group(1) == "8", scen[:400])
    with tempfile.TemporaryDirectory() as d:
        td = Path(d)
        (td / "traces.jsonl").write_text("{}\n")
        r = run_driver(td, ROW, "#!/usr/bin/env bash\n" + CATALOG_CASE + "echo 'blis should not run' >&2\nexit 7\n", launch=None)
        ref = td / "out" / "refusals.json"
        ck("a row with no recorded node size is not scored (exit 0, no CSV)", r.returncode == 0 and not (td / "out" / "points.csv").exists(), r.stderr[-200:])
        ck("the refusal is value_not_recorded:cluster.gpus_per_node",
           ref.exists() and any(x.startswith("value_not_recorded:cluster.gpus_per_node") for x in json.loads(ref.read_text())["refusals"]))


def test_driver_refuses_a_result_that_does_not_validate():
    with tempfile.TemporaryDirectory() as d:
        td = Path(d)
        (td / "traces.jsonl").write_text("{}\n")
        doc = json.dumps(_result({"ttft_mean_ms": 1500.0, "tpot_mean_ms": 4.5}))
        stub = ("#!/usr/bin/env bash\n" + CATALOG_CASE +
                "[ \"$1\" = schema ] && { echo 'metrics: bad' >&2; exit 1; }\n"
                f"echo '{doc}'\n")
        r = run_driver(td, ROW, stub, launch={"resources": {"gpus_per_node": 8}})
        ck("a Result that does not validate stops the driver", r.returncode != 0, r.stderr[-200:])
        ck("the refusal says the Result does not validate", "does not validate" in r.stderr, r.stderr[-200:])
        ck("no CSV is written for an invalid Result", not (td / "out" / "points.csv").exists())


def main() -> int:
    test_pure_functions()
    test_driver_scores_a_supported_row()
    test_driver_refuses_unsupported()
    test_driver_writes_the_recorded_node_size_and_refuses_a_row_that_records_none()
    test_driver_refuses_a_result_that_does_not_validate()
    test_driver_scores_each_alias_with_its_own_entry()
    test_driver_refuses_a_corpus_that_is_not_the_entrys()
    test_driver_reads_the_alias_from_the_job_log()
    test_max_model_len_is_the_runs_own_and_never_a_default()
    print()
    if FAILURES:
        print(f"FAIL: {len(FAILURES)} failure(s): {FAILURES}")
        return 1
    print("PASS: 0 failure(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
