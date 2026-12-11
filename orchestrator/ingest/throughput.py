"""Throughput per GPU, the third per-point figure beside mean TTFT and TPOT (#251).

The figure is InferenceX's `tput_per_gpu`: prompt plus output tokens per second, over every GPU of the deployment, prefill GPUs
included. BLIS's Result names the same figure `total_tokens_per_second_per_gpu` (result.CLIENT_RATE_DEFINITIONS).

The measured side is the InferenceX row's `tput_per_gpu`, averaged over the unit's measurements like every other metric
(score.measured).

The predicted side of a single-turn point is computed the way its TTFT and TPOT are: from the Result's per-request rows, over the
main-phase requests only (a primed run's warm-up copies are left out, as inferencex_client.summarize leaves them out). Its tokens
are the completed requests' prompt and output tokens, its window runs from the first such request's arrival to the last one's end,
as the client's benchmark duration does, and the GPUs are the Result's own count: its cluster output_tok_s over its cluster
output_tok_s_per_gpu, the same window over the same GPUs as its total_tokens_per_second_per_gpu (inference-sim
cmd/result_build.go standardMetrics and throughputForms divide all three by one count). No BLIS release writes total_tok_s into a
Result, though the registry defines it. An agentic point, whose TTFT and TPOT are the Result's
cluster figures, takes the Result's cluster total_tokens_per_second_per_gpu.

Every function returns None, never zero, when the figure cannot be formed; the contract writes None as 0.0, its "absent".
"""
from __future__ import annotations

TOTAL_PER_GPU = "total_tokens_per_second_per_gpu"
OUTPUT = "output_tok_s"
OUTPUT_PER_GPU = "output_tok_s_per_gpu"
MEASURED_KEY = "tput_per_gpu"
# The ratio of two figures divided by one whole count is that count to within float rounding.
WHOLE_TOLERANCE = 1e-6


def _positive(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0


def cluster_figure(doc: dict | None, metric: str) -> float | None:
    """A Result figure at the cluster scope, or None when it is absent, not positive, or at another scope."""
    f = ((doc or {}).get("metrics") or {}).get(metric)
    if not isinstance(f, dict) or f.get("scope") not in (None, "cluster") or not _positive(f.get("value")):
        return None
    return float(f["value"])


def result_gpus(doc: dict | None) -> int | None:
    """The GPUs a Result divides its throughput by: cluster output_tok_s over cluster output_tok_s_per_gpu, one window over one
    count of GPUs (the count its total_tokens_per_second_per_gpu is divided by too), so the ratio is the count. None when either
    is absent or the ratio is not a whole number."""
    total, per_gpu = cluster_figure(doc, OUTPUT), cluster_figure(doc, OUTPUT_PER_GPU)
    if total is None or per_gpu is None:
        return None
    n = total / per_gpu
    whole = round(n)
    if whole < 1 or abs(n - whole) > WHOLE_TOLERANCE * n:
        return None
    return int(whole)


def from_rows(rows: list[dict], gpus: int | None, ignore=None) -> float | None:
    """Prompt and output tokens per second per GPU over the completed requests `ignore` keeps, from the first one's arrival to
    the last one's end. None with no GPU count, no completed request, or an empty window."""
    if not gpus or gpus < 1:
        return None
    done = [r for r in rows if r.get("fate") == "completed" and not (ignore is not None and ignore(r["id"]))]
    if not done:
        return None
    try:
        start = min(float(r["arrival_us"]) for r in done)
        end = max(float(r["arrival_us"]) + float(r["e2e_us"]) for r in done)
        tokens = sum(int(r["prompt_tokens"]) + int(r["output_tokens"]) for r in done)
    except (KeyError, TypeError, ValueError):
        return None
    if end <= start or tokens <= 0:
        return None
    return tokens / ((end - start) / 1e6) / gpus


def measured(m: dict) -> float | None:
    """The measured tput_per_gpu from score.measured's means, or None."""
    v = m.get(MEASURED_KEY)
    return float(v) if _positive(v) else None


def csv(v: float | None) -> float:
    """The contract's form: rounded, and 0.0 for absent."""
    return round(v, 3) if v is not None else 0.0
