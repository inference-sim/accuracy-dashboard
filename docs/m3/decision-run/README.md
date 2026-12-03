# The local run behind the decision grades

This directory holds what reproduces the numbers of [decision-grades.md](../../decision-grades.md) and of the pull request that added them: the runner, the unit list and the unit ids of the published night they are compared with.

- `local_score.py` scores a BLIS binary on a list of units over a frozen pull with the dashboard's own scoring code (`cli.cmd_score` and `build_summary_v2`, imported from this checkout, nothing copied). It writes the contract, `summary.json`, `records.jsonl` (one record per unit), `aggregates.json` and `run.json`. `NODEC=1` leaves out the decision stage.
- `units.txt` is the 6,785 anchor units of the dump lane (single-turn vLLM and SGLang runs on NVIDIA chips).
- `main-published-units.txt` is the 1,011 units the published night `2026-12-01_blis-v0.20.0_ix-api-2026-12-01` scored. Over these the mean absolute percentage error of TTFT and TPOT is 23.734 and 16.890 in the published night (BLIS v0.20.0) and 23.732 and 16.886 on v0.21.0 (`records.jsonl` of the run): equal at two decimals (23.73 and 16.89), not at three. Individual predictions differ between the two releases (in an audit sample, 483 of 598 TTFT and TPOT predictions differ: median relative difference 5.6e-6, largest 1.3 percent).

## Commands

```
# 1. the simulator at the pinned release, built next to its data (the scorer reads the catalog, registry and field lists from the tree)
git clone https://github.com/inference-sim/inference-sim sim && git -C sim checkout v0.21.0
(cd sim && go build -o blis main.go)

# 2. the frozen pull of the dump lane (about 25 minutes; the pinned dump's parts are fetched or given with --parts-dir)
python3 orchestrator/ingest/dump_extract.py extract --ledger sim/substrate/catalog/ledger \
  --anchor sim/substrate/catalog/ledger/published/anchor.yaml --out PULL --download --reconstruct --workers 2

# 3. the replay corpora the scorer checks by hash, even when no unit of the run is agentic (2.3 GB, about 40 seconds)
python3 orchestrator/resolve_agentic_corpus.py --all --catalog sim/substrate/catalog -o CORPORA

# 4. score (3 BLIS processes, about 100 minutes on a laptop shared with other jobs), without the stage
NODEC=1 python3 -I docs/m3/decision-run/local_score.py --blis sim/blis --sim-tree sim --ids docs/m3/decision-run/units.txt \
  --pull PULL --corpus-dir CORPORA --out OUT --workers 3 --max-rss-mb 9000

# 5. the decision stage and the grades
python3 -I orchestrator/ingest/cli.py decide --contract OUT/contract --work OUT/work --blis sim/blis --catalog sim/substrate/catalog
```

`local_score.py` stamps `source: dump` on each scored point, as a night's dump lane does, because the decision grades count the lane of each point from its stamp and refuse a point with none.

The grades are `decision_cases.summary_block` over `OUT/contract/decision_cases.json`; `build_summary_v2.build(OUT/contract)` writes them into the summary.

## Checked from a fresh clone

Three units of `units.txt`, scored from a fresh clone of the branch with only the standard library, PyYAML and this repository (no other checkout on the path):

```
git clone <this repository> fresh && cd fresh
python3 -I orchestrator/resolve_agentic_corpus.py --all --catalog sim/substrate/catalog -o CORPORA
python3 -I docs/m3/decision-run/local_score.py --blis sim/blis --sim-tree sim --ids ids3.txt --pull PULL \
  --corpus-dir CORPORA --out OUT --workers 1
  [1/3] gptoss120b b200 c8 00195d4162d5 -> G4
  [2/3] minimaxm3 h200 c4 014a5d6b1f71 -> G4
  [3/3] llama70b b200 c4 031b65b81053 -> G4
scored 3 of 3 units in 8 s (workers 1); TTFT MAPE 22.75  TPOT MAPE 5.68
```

The three records equal those of the full run (measured and predicted TTFT and TPOT, grade).
