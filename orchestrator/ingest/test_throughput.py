"""Throughput per GPU (throughput.py, #251): the GPU count a Result divides by, the rows' figure over the main phase only, and the
cases that give no figure."""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import inferencex_client as ix  # noqa: E402
import throughput as tput  # noqa: E402


def fig(value, scope="cluster"):
    return {"value": value, "scope": scope}


def doc(total=None, per_gpu=None):
    """A Result with its cluster output_tok_s and output_tok_s_per_gpu (what result_gpus reads)."""
    m = {}
    if total is not None:
        m[tput.OUTPUT] = fig(total)
    if per_gpu is not None:
        m[tput.OUTPUT_PER_GPU] = fig(per_gpu)
    return {"metrics": m}


def row(i, arrival_s, e2e_s, prompt=1000, output=100, fate="completed"):
    return {"id": f"request_{i}", "fate": fate, "arrival_us": arrival_s * 1e6, "e2e_us": e2e_s * 1e6,
            "prompt_tokens": prompt, "output_tokens": output}


def test_the_gpu_count_is_the_results_total_over_its_per_gpu_figure():
    assert tput.result_gpus(doc(total=8000.0, per_gpu=1000.0)) == 8
    assert tput.result_gpus(doc(total=8000.0, per_gpu=8000.0 / 8 * (1 + 1e-12))) == 8    # float rounding
    assert tput.result_gpus(doc(total=8000.0, per_gpu=1100.0)) is None      # 7.27: not a count
    assert tput.result_gpus(doc(total=512.49 * 10.0, per_gpu=10.0)) is None  # 512.49: not a count, however large
    # The figures the real simulator writes (v0.24.2, a glm-5 3P1D Result): 32 GPUs, prefill included.
    assert tput.result_gpus(doc(total=32 * 151.25, per_gpu=151.25)) == 32
    # total_tok_s is never in a Result; output_tok_s and its per-GPU form are the pair read.
    assert tput.result_gpus({"metrics": {"total_tok_s": fig(8000.0), tput.TOTAL_PER_GPU: fig(1000.0)}}) is None
    assert tput.result_gpus(doc(total=8000.0)) is None
    assert tput.result_gpus(doc(per_gpu=1000.0)) is None
    assert tput.result_gpus(None) is None


def test_a_figure_at_another_scope_or_not_positive_is_none():
    assert tput.cluster_figure({"metrics": {tput.TOTAL_PER_GPU: fig(5.0, scope="pool")}}, tput.TOTAL_PER_GPU) is None
    assert tput.cluster_figure({"metrics": {tput.TOTAL_PER_GPU: fig(0.0)}}, tput.TOTAL_PER_GPU) is None
    assert tput.cluster_figure({"metrics": {tput.TOTAL_PER_GPU: fig(True)}}, tput.TOTAL_PER_GPU) is None
    # A Result before scopes were stated is the cluster figure by construction (result.figure_context_problems).
    assert tput.cluster_figure({"metrics": {tput.TOTAL_PER_GPU: {"value": 12.5}}}, tput.TOTAL_PER_GPU) == 12.5


def test_the_rows_figure_is_every_token_over_the_first_arrival_to_the_last_end_over_the_gpus():
    rows = [row(0, 0.0, 2.0), row(1, 1.0, 3.0)]          # window 0 s to 4 s; 2 x 1100 tokens
    assert tput.from_rows(rows, 2) == 2200 / 4.0 / 2


def test_a_primed_runs_warmup_copies_are_left_out_as_the_two_means_leave_them_out():
    main = [row(0, 10.0, 2.0), row(1, 11.0, 3.0)]
    warmup = [row(2, 0.0, 1.0, prompt=5000), row(3, 0.5, 1.0, prompt=5000)]   # ids past the main phase's n
    ignore = ix.main_phase_only(2)
    assert tput.from_rows(main + warmup, 4, ignore=ignore) == tput.from_rows(main, 4) == 2200 / 4.0 / 4
    assert tput.from_rows(main + warmup, 4) != tput.from_rows(main, 4)


def test_requests_that_did_not_complete_are_not_counted():
    rows = [row(0, 0.0, 2.0), row(1, 0.0, 9.0, fate="timed_out")]
    assert tput.from_rows(rows, 1) == 1100 / 2.0


def test_no_gpu_count_no_completed_request_or_an_empty_window_gives_none():
    assert tput.from_rows([row(0, 0.0, 2.0)], None) is None
    assert tput.from_rows([row(0, 0.0, 2.0)], 0) is None
    assert tput.from_rows([row(0, 0.0, 2.0, fate="timed_out")], 1) is None
    assert tput.from_rows([row(0, 1.0, 0.0)], 1) is None
    assert tput.from_rows([{"id": "request_0", "fate": "completed"}], 1) is None      # a row without its timing


def test_the_measured_side_and_the_contracts_form():
    assert tput.measured({"tput_per_gpu": 1234.5}) == 1234.5
    assert tput.measured({"tput_per_gpu": 0}) is None and tput.measured({}) is None
    assert tput.csv(1234.56789) == 1234.568 and tput.csv(None) == 0.0


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-q"]))
