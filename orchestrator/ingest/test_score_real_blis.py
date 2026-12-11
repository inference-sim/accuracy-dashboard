"""A frozen point through the scorer's own entry points with a real `blis` (COV-12, DEV-8).

BLIS_BIN names the blis binary and BLIS_SUBSTRATE the blis-substrate checkout its stack.json
pins (the catalog and the registry are read from it). The point is scored by score._score_one and
written by score.write_contract, so the real Result passes `blis schema validate result`, its
request_rows give the TTFT and TPOT means, and the contract validates. Without the two
variables every test here fails: a skipped test is not a passing one (X16).
"""
from __future__ import annotations

import csv
import dataclasses
import os
import sys
import tempfile
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import contract as c  # noqa: E402
import score as sc  # noqa: E402
import support as sp  # noqa: E402
import test_score_e2e as e2e  # noqa: E402

LOG = (
    "INFO [api_utils.py:286] non-default args: {'model': 'openai/gpt-oss-120b', 'tensor_parallel_size': 1, "
    "'max_num_seqs': 16, 'max_num_batched_tokens': 8192, 'block_size': 16, 'gpu_memory_utilization': 0.9, "
    "'max_model_len': 4096, 'enable_prefix_caching': False}\n"
    "INFO [core.py:129] Initializing a V1 LLM engine (v0.33.0) with config: model='openai/gpt-oss-120b', "
    "tensor_parallel_size=1, pipeline_parallel_size=1, data_parallel_size=1, quantization=mxfp4, "
    "kv_cache_dtype=fp8, enable_prefix_caching=False\n"
    "INFO [kv_cache_utils.py:1] GPU KV cache size: 400,000 tokens\n"
    + '"POST /v1/completions HTTP/1.1" 200\n' * 48)      # 12 x conc 4: the requests the point's client sent (contamination.py)


def _real():
    blis, sub = os.environ.get("BLIS_BIN"), os.environ.get("BLIS_SUBSTRATE")
    if not blis or not sub:
        pytest.fail("set BLIS_BIN to a blis binary and BLIS_SUBSTRATE to the blis-substrate checkout its "
                    "stack.json pins; these tests simulate and are never skipped (X16)")
    return blis, Path(sub)


def test_a_single_turn_point_is_scored_through_the_real_simulator(monkeypatch):
    blis, sub = _real()
    seen = []
    real_run = sc.result.run

    def capture(*a, **k):
        out = real_run(*a, **k)
        seen.append(out[0])
        return out
    monkeypatch.setattr(sc.result, "run", capture)
    tmp = Path(tempfile.mkdtemp())
    entry, env = e2e._setup(tmp, log=LOG, repo="openai/gpt-oss-120b", hardware="h100", conc=4, isl=1024, osl=128,
                            spec="none", chips={"h100": (8, 8)})
    entry["row"]["image"] = entry["build"]["image"] = "vllm/vllm-openai:v0.33.0"
    entry["build"]["ref"] = "v0.33.0"
    env = dataclasses.replace(env, blis=blis, catalog=sub / "catalog", registry=sub / "registry",
                              engine_release="0.33.0", field_list=e2e._vllm_names_fields())
    env.catalog_obj = sp.Catalog(blis=blis, root=sub / "catalog")
    env.parts = {"h100"}
    o = sc._score_one(entry, tmp / "pull", tmp / "work", env)
    prov = {"ingest": "api", "blis": {"release": "v0.12.0", "commit_sha": "b" * 40, "catalog": "0.3.0",
                                      "registry": "v0.2.0", "extractor_version": "blis-latency-kernel@v0.3.0"},
            "simulator": env.simulator(), "harness_commit": env.harness_commit, "experimental": False, "units": None,
            "engine": {"kind": "vllm", "version": "0.33.0"}, "left_out_records": 0,
            "vllm_ref": "v0.33.0", "vllm_max_distance": 2000, "fields_sha256": "d" * 64,
            "pulled_at": "2026-10-23T00:00:00Z", "corpora": [], "pull_manifest_sha256": "e" * 64,
            "source": {"name": "test", "url": "https://example.invalid/"}}
    sc.write_contract(tmp / "c1", [o], prov)
    assert o.fidelity is not None, o.reasons
    assert c.validate_dir(tmp / "c1") == []
    pts = list(csv.DictReader((tmp / "c1" / c.POINTS_CSV).open()))
    assert len(pts) == 1
    ttft, tpot = float(pts[0]["pred_ttft_us"]), float(pts[0]["pred_tpot_us"])
    assert 0 < ttft < 60e6 and 0 < tpot < 1e6, (ttft, tpot)
    # The scored figures are the means over the Result's own completed requests, derived here from
    # its rows and not through the scorer's summarize: TTFT is the mean of ttft_us, and TPOT the mean
    # of tpot_us over the requests of two or more output tokens (the client's definitions, DEV-8).
    # A swap to another figure (a percentile, a pooled mean) or a unit slip fails these equalities.
    doc = seen[0]      # the replay's Result; a build with `blis estimate` runs it second, through the same result.run
    done = [r for r in doc["request_rows"] if r["fate"] == "completed" and r["id"].startswith("request_")]
    assert len(done) == 40, len(done)     # the client sends 10 prompts per unit of concurrency (4)
    want_ttft = sum(r["ttft_us"] for r in done) / len(done)
    multi = [r["tpot_us"] for r in done if r["output_tokens"] > 1]
    want_tpot = sum(multi) / len(multi)
    assert ttft == pytest.approx(want_ttft, abs=5e-4) and tpot == pytest.approx(want_tpot, abs=5e-4)   # points.csv rounds to 3 places
    assert max(r["ttft_us"] for r in done) != pytest.approx(want_ttft, rel=1e-6)   # not the maximum
    assert (ttft, tpot) != (200000.0, 10000.0)                                    # not the measurement
    # Throughput per GPU (#251). This point is cold, so the main phase is the whole run: the scorer's figure from the rows, over
    # the Result's own GPU count (output_tok_s over output_tok_s_per_gpu), is the Result's own cluster
    # total_tokens_per_second_per_gpu. A count read from a figure the Result does not write leaves it 0.0, and fails here.
    want_tput = doc["metrics"]["total_tokens_per_second_per_gpu"]["value"]
    assert want_tput > 0
    assert float(pts[0]["pred_tput_per_gpu"]) == pytest.approx(want_tput, rel=1e-6, abs=5e-4)
    assert float(pts[0]["meas_tput_per_gpu"]) == float(entry["row"]["metrics"]["tput_per_gpu"])
