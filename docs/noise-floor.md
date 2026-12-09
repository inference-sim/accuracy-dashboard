# Noise floor: error against what is attainable

A prediction cannot be closer to a measurement than the measurement is to itself. InferenceX ran many setups more than once, so the dashboard
measures that spread from its own units and publishes it beside BLIS's error (`summary.json` field `noise_floor`; the page's "Error against
what is attainable").

**Replicate group.** The contract units with the same model, GPU, scenario, label, workload, speculation method, vLLM build and concurrency,
and at least two distinct runs (different `point_id` or `measured_date`). A setup whose build is not recorded groups on the other fields.

**Floor.** For each run in a group, the reference is the median of the other runs (leave one out), so a run is never compared with itself and
two runs are each other's reference. Per objective (TTFT, TPOT): `ape = |ref - m| / m`, `log = |ln(m / ref)|`. Runs pool by stratum (all points,
engine, chip family, model group, concurrency band, engine by chip family) into MAPE, MdAPE (median `ape`) and the median `log`.

**No replicates.** A stratum with no replicate group has `groups` 0, null figures and the label `no replicates`. It is never shown as a number.

**Per-row `noise_floor_pct`.** A unit in a replicate group carries its group's median `ape`, averaged over the two objectives; any other unit
keeps `null`, and the aggregate then uses its 1.6 percent fallback.

**Reproduce.** `python3 orchestrator/noise_floor.py CONTRACT_DIR OUT_DIR` writes `noise_floor.csv` and `noise_floor.json` from `points.csv` and
`facets.json` alone: no network, no randomness, sorted output. The same call runs inside `build_summary_v2.py`.

**Limits.** Replicates may span days and engine builds that the record does not name (`vllm_version` is null for many runs), so the floor includes
some build drift: it is an upper bound on pure measurement noise and the right yardstick for "attainable from this data".
