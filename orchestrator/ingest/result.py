"""Run the simulator and read its Result document (SUB-19, DEV-8, DEV-9).

`blis run` and `blis replay` write the Result, schema version 2 (blis-substrate
contracts/spec/result), on standard output. The harness reads it there: no --metrics-path or
--results-path file, which the pinned inference-sim release removes. Every Result is validated with
`blis schema validate result` before a figure is read from it, so the harness holds no schema
of its own (SUB-19).

A figure is read by its identifier in the metric registry (contracts/metrics; DEV-8):
ttft_mean_ms and tpot_mean_ms are the client's mean TTFT and mean TPOT over the measured
window. Per-request figures are read from request_rows, each with its fate (DEV-9).

Every error is a ResultError whose slug names the failure in a not-scored reason
(blis_refused:<slug>). A run that exits non-zero is a RunFailed, which carries the simulator's
standard error, so the caller can name the simulator's own refusal.
"""
from __future__ import annotations

import json
import re
import subprocess
import tempfile

# Version 3 requires each metric to state its scope (the substrate since DEV-8); version 2 is what the
# simulator releases before it write. Version 4 (M3.2) adds the statement that every figure is a point
# estimate with no interval. The metrics the harness reads are the same in all three.
SCHEMA_VERSIONS = (2, 3, 4)
KIND = "Result"
TTFT_MEAN_MS = "ttft_mean_ms"
TPOT_MEAN_MS = "tpot_mean_ms"

# The measured side's figures (DEV-8): what the InferenceX client reports as mean TTFT and mean TPOT
# (inferencex_client.summarize). Mean TTFT is the mean over requests of each request's time to first
# token; mean TPOT is the mean, over requests with two or more output tokens, of each request's
# (E2E - TTFT) / (output tokens - 1). Both over the measured window, in milliseconds, with requests
# unfinished at the horizon giving no sample.
#
# A figure is a definition and a context (blis-substrate contracts/metrics, Compare and
# ComparableFigures). The definition has eight meaning fields, and two figures are comparable only
# when every one is equal, an empty optional field included: an empty denominator or percentile method
# is a statement, not an absence. The context is the scope, the member, and an aggregate with the scope
# it ranges over. The comparison made here is of the simulator's DIRECT CLUSTER figure with the client's:
# cluster scope, no member, no aggregate, no scope ranged over.
MEANING_FIELDS = ("formula", "statistic", "population", "window", "unit", "percentile_method", "unfinished",
                  "denominator")
CLIENT_CONTEXT = {"scope": "cluster", "member": "", "aggregate": "", "over": ""}
_MEAN_MS = {"statistic": "mean", "window": "measured", "unit": "ms", "percentile_method": "",
            "unfinished": "excluded", "denominator": ""}
CLIENT_DEFINITIONS = {
    TTFT_MEAN_MS: {**_MEAN_MS, "formula": "ttft", "population": "requests"},
    TPOT_MEAN_MS: {**_MEAN_MS, "formula": "tpot", "population": "requests_min_2_output_tokens"},
}


# The other figures InferenceX reports, with the definition each has there. The dashboard compares
# total_tokens_per_second_per_gpu (throughput per GPU, #251; throughput.py) and none of the others
# yet; one is added to COMPARED_FIGURES only together with a registry metric that has this
# definition, and check_definitions refuses the registry when it does not. The ids and keys are
# those blis-substrate#52 shipped in layer 7 (contracts/metrics/metrics.go, 41ae65f):
#   total_tokens_per_second_per_gpu          InferenceX tput_per_gpu: (input + output tokens/s) / all GPUs
#   output_tokens_per_second_per_decode_gpu  InferenceX output_tput_per_gpu: output tokens/s / the decode GPUs
#   interactivity_of_mean_tpot               InferenceX mean_intvty: 1000 / mean(TPOT), the reciprocal of the mean
# interactivity_mean is the mean of each request's 1/TPOT, a different number (2% to 27% higher on TP8 H200
# replays); the registry keeps it unchanged and it is not the client's figure. InferenceX's
# input_tput_per_gpu (input tokens/s over the prefill GPUs) has no registry metric yet.
_RATE = {"statistic": "rate", "population": "requests", "window": "measured", "unit": "tokens_per_s",
         "percentile_method": "", "unfinished": "not_applicable"}
CLIENT_RATE_DEFINITIONS = {
    "total_tokens_per_second_per_gpu": {**_RATE, "formula": "total_throughput", "denominator": "window_and_gpus"},
    "output_tokens_per_second_per_decode_gpu": {**_RATE, "formula": "output_throughput",
                                                "denominator": "window_and_decode_gpus"},
    "interactivity_of_mean_tpot": {"formula": "interactivity", "statistic": "mean",
                                   "population": "requests_min_2_output_tokens", "window": "measured",
                                   "unit": "tokens_per_s_per_user", "percentile_method": "",
                                   "unfinished": "excluded", "denominator": ""},
}
# The figures the harness compares with the client's. check_definitions runs for exactly these, at the
# start of every scoring run (cli.py cmd_score).
COMPARED_FIGURES = (TTFT_MEAN_MS, TPOT_MEAN_MS, "total_tokens_per_second_per_gpu")

# What each benchmark client's latency field is, as a definition (DEV-8; inference-sim#2128). The clients
# call three different figures ITL, and under speculative decoding, where one step streams several tokens
# in one chunk, they differ by the tokens per chunk. A client field is matched to a simulator metric by
# these meaning fields, never by its name (blis-substrate contracts/metrics, docs/contracts/reference/
# metrics.md, which cites the code of each):
#   tpot: per request, (latency - TTFT) / (output tokens - 1). InferenceX's mean_tpot (vllm bench serve's
#         TPOT), aiperf's inter_token_latency, inference-perf's time_per_output_token.
#   itl:  pooled, one gap per output token, zero between tokens of one chunk. inference-perf's
#         inter_token_latency when it re-tokenizes the stream (a tokenizer configured).
#   icl:  pooled, one gap per streamed chunk. vllm bench serve's ITL (InferenceX's mean_itl), aiperf's
#         inter_chunk_latency, inference-perf's inter_token_latency without a tokenizer.
# The scored comparison uses tpot only. aiperf's inter_chunk_latency percentiles are t-digest estimates,
# a different percentile method, so only its mean has a simulator metric.
_TPOT = {"formula": "tpot", "population": "requests_min_2_output_tokens"}
_ITL = {"formula": "itl", "population": "tokens"}
_ICL = {"formula": "icl", "population": "chunks"}
CLIENT_FIELDS = {
    ("vllm bench serve", "tpot"): _TPOT,
    ("vllm bench serve", "itl"): _ICL,
    ("aiperf", "inter_token_latency"): _TPOT,
    ("aiperf", "inter_chunk_latency"): {**_ICL, "statistics": ("mean",)},
    ("inference-perf", "time_per_output_token"): _TPOT,
    ("inference-perf", "inter_token_latency, tokenizer"): _ITL,
    ("inference-perf", "inter_token_latency, no tokenizer"): _ICL,
}


def client_field_problems(client: str, field: str, metric: str, registry: dict) -> list[str]:
    """Why the simulator's `metric` cannot be compared with `client`'s `field`, or [] when it can. The
    simulator's definition is read from its registry; the client's from CLIENT_FIELDS. aiperf's ITL
    (inter_token_latency) is per request, so it is the simulator's tpot and never its itl or icl."""
    want = CLIENT_FIELDS.get((client, field))
    if want is None:
        return [f"{client} {field} has no definition here: it is not compared"]
    d = registry.get(metric)
    if d is None:
        return [f"the simulator's metric registry has no {metric}"]
    out = [f"{client} {field} has {k} {want[k]!r}; the simulator's {metric} has {d.get(k)!r}"
           for k in ("formula", "population") if d.get(k) != want[k]]
    stats = want.get("statistics")
    if stats and d.get("statistic") not in stats:
        out.append(f"{client} {field} states only {', '.join(stats)} with the simulator's percentile method; "
                   f"{metric} is a {d.get('statistic')}")
    return out


def check_definitions(registry: dict, compared=COMPARED_FIGURES) -> list[str]:
    """Why the simulator's metric registry (`blis metrics`, an M2 command: the M1 simulator has
    none; inference-sim/accuracy-dashboard#52) cannot be compared with the client, or [] when it
    can. Each figure compared must exist in the registry with the client's definition in EVERY
    meaning field (an absent optional field reads as empty), and be defined at the cluster scope,
    where the direct figure the harness reads lives. A per-GPU rate or an interactivity is checked
    against CLIENT_RATE_DEFINITIONS, so a figure is never compared with another of the same name
    but another scope, token kind or aggregate (output against total tokens, all GPUs against the
    decode GPUs, 1/mean(ITL) against the mean of 1/ITL)."""
    out = []
    known = {**CLIENT_DEFINITIONS, **CLIENT_RATE_DEFINITIONS}
    for metric in compared:
        want = known.get(metric)
        if want is None:
            out.append(f"the harness has no client definition for {metric}: it is not compared")
            continue
        d = registry.get(metric)
        if d is None:
            out.append(f"the simulator's metric registry has no {metric}")
            continue
        for k in MEANING_FIELDS:
            have = d.get(k) or ""
            if have != want[k]:
                out.append(f"the simulator's {metric} has {k} {have!r}; the InferenceX client's has {want[k]!r}")
        scopes = d.get("scopes")
        if not isinstance(scopes, list) or CLIENT_CONTEXT["scope"] not in scopes:
            out.append(f"the simulator's {metric} is not defined at the {CLIENT_CONTEXT['scope']} scope "
                       f"(scopes {scopes!r}): the figure compared is the direct cluster figure")
    return out


def figure_context_problems(name: str, entry: dict) -> list[str]:
    """Why the Result's figure `name` is not the direct cluster figure the client's is compared with.
    A Result of schema version 3 states scope, member, aggregate and over on every figure; an earlier one
    states none and is the cluster figure by construction. A figure at a pool or an instance, or an
    aggregate over narrower scopes (the largest p99 over the instances), is another figure."""
    out = []
    scope = entry.get("scope")
    if scope is not None and scope != CLIENT_CONTEXT["scope"]:
        out.append(f"{name} is at the {scope!r} scope, not the cluster")
    for k in ("member", "aggregate", "over"):
        if entry.get(k) not in (None, ""):
            out.append(f"{name} states {k} {entry[k]!r}; the compared figure has none")
    return out


class ResultError(RuntimeError):
    """The simulator refused the run, or wrote a document the harness cannot read."""

    def __init__(self, message: str, slug: str):
        super().__init__(message)
        self.slug = slug


class RunFailed(ResultError):
    """The simulator exited non-zero; stderr is its standard error."""

    def __init__(self, returncode: int, stderr: str):
        super().__init__(f"the simulator exited {returncode}: {stderr.strip()[-2000:]}", "run_failed")
        self.stderr = stderr


def _subprocess_run(argv, *, timeout, cwd):
    return subprocess.run(argv, capture_output=True, text=True, timeout=timeout, cwd=cwd)


def validate(blis: str, document: bytes, *, cwd=None, timeout: int = 600) -> None:
    """`blis schema validate result <file>`: exit 0 valid, 1 invalid (the message names each
    problem), 2 a usage error."""
    with tempfile.NamedTemporaryFile(suffix=".json") as f:
        f.write(document)
        f.flush()
        out = subprocess.run([blis, "schema", "validate", "result", f.name], capture_output=True, text=True,
                             timeout=timeout, cwd=cwd)
    if out.returncode == 1:
        raise ResultError(f"the Result does not validate: {(out.stderr or out.stdout).strip()[-2000:]}",
                          "result_invalid")
    if out.returncode != 0:
        raise ResultError(f"blis schema validate result exited {out.returncode}: {out.stderr.strip()[-2000:]}",
                          "result_validate_failed")


def parse(document: bytes) -> dict:
    """The Result as a dict, after the checks the harness's reading depends on."""
    try:
        doc = json.loads(document)
    except json.JSONDecodeError as e:
        raise ResultError(f"the simulator's standard output is not a JSON Result: {e}", "result_unreadable") from e
    if not isinstance(doc, dict) or doc.get("kind") != KIND:
        raise ResultError("the simulator's standard output is not a Result document", "result_unreadable")
    if doc.get("schema_version") not in SCHEMA_VERSIONS:
        raise ResultError(f"Result schema_version {doc.get('schema_version')!r}; the harness reads versions "
                          f"{', '.join(map(str, SCHEMA_VERSIONS))}", "result_schema_version")
    return doc


def run(argv: list[str], *, blis: str, cwd=None, timeout=None, runner=None) -> tuple[dict, bytes, str]:
    """Run one simulation, validate its Result, and return it with its bytes and the run's
    standard error. `runner(argv, timeout=, cwd=)` returns a CompletedProcess with text output:
    subprocess.run by default, or score.run_capped. subprocess.TimeoutExpired and the runner's
    own exceptions pass through."""
    proc = (runner or _subprocess_run)(argv, timeout=timeout, cwd=cwd)
    if proc.returncode != 0:
        raise RunFailed(proc.returncode, proc.stderr)
    document = proc.stdout.encode("utf-8")
    validate(blis, document, cwd=cwd)
    return parse(document), document, proc.stderr


def figure(doc: dict, metric: str) -> float:
    """A predicted figure by its registry identifier. A run that failed an acceptance condition
    of its frame reports no metrics (DEV-7), and that is an error here, never a zero."""
    m = (doc.get("metrics") or {}).get(metric)
    if not isinstance(m, dict) or not isinstance(m.get("value"), (int, float)) or isinstance(m.get("value"), bool):
        failed = [c for c in (doc.get("frame") or {}).get("acceptance") or [] if not c.get("met")]
        why = f"; frame acceptance not met: {failed}" if failed else ""
        raise ResultError(f"the Result reports no {metric}{why}", "metrics_incomplete")
    bad = figure_context_problems(metric, m)
    if bad:
        raise ResultError("; ".join(bad), "figure_not_cluster_direct")
    return float(m["value"])


def data_block(doc: dict) -> dict | None:
    """The Result's `data` block: the catalog and registry the run read, with their content hashes,
    whether the data is a released one, and the simulator build (contracts/spec/result Data). The point
    record states it as `simulator.data`. None when the Result carries none."""
    d = doc.get("data")
    return d if isinstance(d, dict) and isinstance(d.get("catalog"), dict) and isinstance(d.get("registry"), dict) else None


def engine_commit(doc: dict) -> str | None:
    """The upstream commit of the engine the Result's build modelled (engine.commit, LIF-6): 40 lowercase
    hex digits. None when the Result states none (a build before row 3 of M3.2). Anything else is a
    malformed Result, never a missing commit."""
    c = (doc.get("engine") or {}).get("commit")
    if c is None:
        return None
    if not isinstance(c, str) or not re.fullmatch(r"[0-9a-f]{40}", c):
        raise ResultError(f"the Result's engine.commit {c!r} is not a 40-digit lowercase hex commit", "result_invalid")
    return c


def rows(doc: dict) -> list[dict]:
    """The Result's per-request rows. The harness asks for them, so their absence is an error."""
    r = doc.get("request_rows")
    if not isinstance(r, list):
        raise ResultError("the Result has no request_rows", "request_rows_missing")
    return r


def requests_complete(doc: dict, sent: int) -> None:
    """The measured run completed every request it sent, so the simulated one must too: a mean
    over the survivors of a run that dropped, timed out or never finished requests describes a
    different, easier point (the slowest are the ones lost). The Result counts every generated
    request's fate once, and the counts sum to generated (DEV-9), so generated and completed
    both equal to `sent` leave no request with another fate. A request that stopped at a length
    limit ran other lengths than the ones sent, so it refuses the run too."""
    q = doc.get("requests") or {}
    if q.get("generated") != sent or q.get("completed") != sent or q.get("length_capped"):
        dropped = sum((q.get("dropped") or {}).values())
        raise ResultError(f"the run completed {q.get('completed')} of {q.get('generated')} generated request(s), "
                          f"{sent} sent ({dropped} dropped, {q.get('timed_out')} timed out, "
                          f"{q.get('in_flight_at_horizon')} in flight and {q.get('queued_at_horizon')} queued at the "
                          f"horizon, {q.get('not_started')} not started, {q.get('length_capped')} length-capped)",
                          "requests_incomplete")


def engine_report(doc: dict, key: str):
    """A value from the engine's own report (reports.engine.cluster), or None."""
    return (((doc.get("reports") or {}).get("engine") or {}).get("cluster") or {}).get(key)


def kernel_report(doc: dict) -> dict | None:
    """The kernel's own report (reports.kernel), verbatim, or None when the run has none."""
    k = (doc.get("reports") or {}).get("kernel")
    return k if k else None


# Coefficient methods (design section 9.2). measured and calibrated keep a point at G1;
# not_charged is deliberately zero. The rest are G2 substitutions (design 11.3):
# transferred, literature, vendor_spec, roofline and assumed by the design's list, and
# copied (carried over from another scope, a transfer by another name).
TRUSTED_METHODS = ("measured", "calibrated", "not_charged")
SUBSTITUTED_METHODS = ("transferred", "literature", "vendor_spec", "roofline", "assumed", "copied")
REPORT_SUBJECT = "selected-entry report"


def coefficient_substitutions(doc: dict) -> list[dict]:
    """The G2 substitutions the Result's selected-entry report names (design 11.3).

    Each coefficient the run priced with is in doc["selected_entries"]["coefficients"] with its
    set, name and method. A method other than measured or calibrated is a `coefficient_method`
    substitution (subject set/name, detail the method). A Result with no selected-entry report
    (an older build) names the single substitution `coefficient_method` on the report itself, so
    no G1 is published for coefficients nobody read.

    The design's `coefficient_range` (an extrapolated or unidentified lookup) is read from the
    Result's flags by g1.coefficient_range."""
    report = doc.get("selected_entries")
    if not isinstance(report, dict):
        return [{"kind": "coefficient_method", "subject": REPORT_SUBJECT, "detail": "not read"}]
    out = []
    for c in report.get("coefficients") or []:
        method = c.get("method")
        if method in TRUSTED_METHODS:
            continue
        if method not in SUBSTITUTED_METHODS:
            raise ResultError(f"selected_entries: coefficient {c.get('set')}/{c.get('name')} has method "
                              f"{method!r}, not one of design 9.2's", "coefficient_method_unknown")
        out.append({"kind": "coefficient_method", "subject": f"{c['set']}/{c['name']}", "detail": method})
    return sorted(out, key=lambda s: (s["subject"], s["detail"]))


ACCEPTANCE_SUBJECT = "speculative_config.acceptance_length"


def _realised_text(realised) -> str:
    if realised is False:             # the log was not read (a point graded without the simulator)
        return ""
    if not realised:
        return "; the server log reports no mean acceptance length"
    return (f"; the server log reports mean acceptance length {realised['mean_acceptance_length']} "
            f"over {realised['log_lines']} interval(s), {realised['drafted_tokens']} drafted tokens")


def acceptance_substitution(doc: dict | None, realised=False) -> dict:
    """The G2 substitution for a drafter whose acceptance the run did not record (design D8):
    blis resolves it from the substrate's profile, and the Result's input.workload_properties
    says which. Kind estimated; the detail names the profile (set/key), or says the Result does
    not report it. With no Result yet (doc None, a point graded without the simulator) the detail
    says the profile is not read. `realised` is settings.realised_acceptance(log): the detail
    names the acceptance length the run's server logged beside the profile, so the substituted
    value can be read against it."""
    tail = _realised_text(realised)
    if doc is None:
        return {"kind": "estimated", "subject": ACCEPTANCE_SUBJECT, "detail": "profile not read" + tail}
    for p in (doc.get("input") or {}).get("workload_properties") or []:
        if p.get("name") == "speculative_acceptance":
            if p.get("source") == "profile" and p.get("profile"):
                detail = f"profile {p['profile']} from the registry"
            else:
                detail = f"supplied by {p.get('source')}, not a registry profile"
            return {"kind": "estimated", "subject": ACCEPTANCE_SUBJECT, "detail": detail + tail}
    return {"kind": "estimated", "subject": ACCEPTANCE_SUBJECT, "detail": "profile not reported" + tail}
