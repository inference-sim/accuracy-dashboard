# Prospective rows of vllm-ci-perf and sglang-nightly

Issue #237. Each night this harness pulls the two live non-InferenceX sources and scores BLIS against the rows they published after the ledger froze them. These rows are a **development split, not the ledger's official held-out**. Every file the harness writes, and every card the page shows for them, carries that label.

inference-sim's ledger (`substrate/catalog/ledger/sources.yaml`) stays the pin-and-hash authority. The ledger's own units of these sources keep their training roles (`orchestrator/baseline/sources.py`), and nothing here reads or changes them. A prospective row is never fit or selected on (`orchestrator/baseline/split.py`, `is_prospective`).

| Source | Freeze (`freeze.py`) | Pull | Point |
|---|---|---|---|
| vllm-ci-perf | `revision.cutoff`: a row dated on a later day is prospective | The whole `ci.vllm.ai/api/perf` export, merged into `STORE/prospective/vllm-ci-perf/rows.jsonl` (a row the API later drops is kept), plus a clone of perf-eval | The row joined to the perf-eval recipe in force at the row's date (model, GPU, ISL, OSL and concurrency), with the ledger's identity fields |
| sglang-nightly | The pinned workflow runs: a run after every pinned run is prospective; the card's date is the newest pinned run's day | Each new run's `consolidated-metrics-*` artifact, fetched once into `STORE/prospective/sglang-nightly/` | One per result and batch size; TPOT is (latency - TTFT) / (output length - 1) |
| sglang-traces | Dormant upstream: not pulled (`freeze.DORMANT`) | None yet | None yet |

## Scoring

`prospective_score.py` builds each vLLM point's scenario the way `orchestrator/ingest/score.py` builds a launch-config run (the same settings decision, support check, build and argument check), replays the recipe's request count closed loop, and grades it with `grade.py`. A CI image is a nightly build, so a scored point is G4 at best. A parallel size the recipe leaves unstated is vLLM's default (tensor parallel: the row's `tp`), named as an estimated substitution. A point that cannot be scored is G5 with a reason code from `assess.py`.

Each scored point has three errors: TTFT, TPOT and output throughput per GPU. The measured throughput is the row's `output_tput_per_gpu`, which perf-eval's `lib/ingest_perf.py` sets to vllm bench serve's `output_throughput / tp`. The predicted throughput is the simulated run's own figure, measured the same way: every completed request's output tokens over the run's duration (first request sent to last finished), divided by `tp`.

The summary also has the ranking's regret (`ranking.evaluate_values`), over the newest scored measurement of each configuration. It ranks on the same two throughputs, recorded against simulated. It doesn't use `ranking.throughput_per_gpu`, which derives throughput from the two mean latencies: over the prospective rows, that derivation is within 0.1% of the recorded figure at the median but 16% or more off for a tenth of them. A figure over fewer than 10 groups reads "too few groups".

SGLang points are pulled and counted, but none is scored yet. The recent consolidated artifacts record no `server_args`, and the SGLang launch from these files is not wired. Each point is refused by name.

## Running it

```
python3 orchestrator/nightly/prospective_night.py --sources-yaml SIM/substrate/catalog/ledger/sources.yaml --store "$NIGHTLY_STORE" \
    --out OUT --blis SIM/blis --catalog SIM/substrate/catalog --registry SIM/substrate/registry --fields fields.json \
    --sim-build TAG --harness-commit SHA
```

It writes `OUT/<source>/{outcomes.jsonl,summary.json,meta.json}` and `OUT/classes/<source>.json`. `api-nightly.yml` runs it only on a night with a store, and copies each class file it wrote to `data/supplemental/classes/`. Upstream values stay in the store; only derived values (counts, errors and the ranking) reach the site.

Tests: `python3 -m pytest orchestrator/prospective/test_prospective.py`.
