# Estimate against run

`blis estimate` answers the aggregates of a scenario by a fast form; `blis run` simulates every request. This page says how the dashboard measures how far apart they are, per BLIS release, and what it publishes. The table is read by a search tool as the error of its fast evaluator (its tabulated epsilon), and by experiment B1 of the A23 plan. It compares two evaluators of BLIS. It holds no benchmark value and so no licence limits it.

The code is `orchestrator/ingest/parity.py`. The scorer records the figures (`score --estimate`, `harness/run.sh --estimate`); `cli.py parity` builds and publishes the table.

## What is compared

For each scored single-turn point the scorer runs `blis replay` as always, then `blis estimate` with the same arguments (same scenario, same trace, same frame). Both Results give three figures, each at cluster scope and with one definition: `ttft_mean_ms`, `tpot_mean_ms` and `total_tokens_per_second_per_gpu`. The estimate's `evaluator` section gives its form (`reduced` or `timed`), its regime and its path. A point the estimate answers by its timed form is counted (`timed_not_compared`) and is in no error: the timed form is `blis replay`'s own event loop, so its Result is identical to the replay's and its error is zero by construction. An estimate the simulator refuses is recorded with the simulator's reason and counted; it is in no error. Prefill/decode points and agentic points are not compared in this release.

## The two errors

All errors are natural logarithms.

- **Level error** at a point and an objective: `log(estimate / run)`.
- **Difference error** for two configurations a and b of one decision case at the same concurrency: `log(est_a / est_b) - log(run_a / run_b)`. It is the error of what a choice between the configurations rests on. A bias that is the same at every point of the case cancels in it. A place held by two points (one case, configuration and concurrency) makes no pair and is counted.

A **case** is the decision case of `decision-grades.md` (`model|chip|precision|<isl>x<osl>`), and a configuration is its configuration label.

## The statistics

Each cell holds `n` (points or pairs), the median, p90, p99 and maximum of the absolute error, and `bias`, the median of the signed error. A quantile is the linear interpolation between order statistics. Cells are by:

- **regime**: the estimate's `evaluator.regime` with every number written `N`, so one regime holds every concurrency ("one vllm instance under a closed loop of N clients"). A pair whose two points differ in regime is in regime `mixed`;
- **dataset**: the workload, `<isl>:<osl>`;
- **engine**: the engine kind of the point.

The table holds the whole (`*` for all three), each dimension's margin, and the full cross. Small cells are shown with their `n`; read a p99 over fewer than 100 points as a maximum.

## What is published

Per release, `data/parity/parity-<release>.json` and `.csv`, and `data/parity/index.json` listing the releases, oldest first. The JSON has `format` (`parity-1`), the release, the build and harness commits, the counts (points, answered, refused by reason, forms, pairs), and the `level` and `difference` cells. No point id, no measured value and no per-request figure is in it. The page's "Estimate against run" section shows the newest release.

```
python3 orchestrator/ingest/cli.py score ... --estimate     # also writes the table beside the contract
python3 orchestrator/ingest/cli.py parity --contract CONTRACT --out data/parity
```

## Limits

- The "run" side is the same build's `blis replay` of the point's recorded requests, which is `blis run`'s event loop on those requests; it is not `blis run` of a generated workload. Recorded benchmark points are fixed-length closed loops, and a table built from few, low-concurrency points (small clients, long outputs) understates the estimate's error at high concurrency, where hand runs of `blis estimate` against `blis run` show TTFT errors of 0.2 to 0.25 in log. Read the regime's concurrency spread before using a cell as a bound.

- The table is about one release's estimate on the points the dashboard scores. A regime with few points has a loose bound; read `n`.
- It says nothing of the estimate's accuracy against a measurement. The closeness grades say that.
- The table holds the points that `blis replay` scored. A point the replay refused is in no cell.
