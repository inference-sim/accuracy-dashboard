# Scoring agentic anchors in the local loop

The local loop (`local_score.py` on the decision-grades branch, and the research repo's `dash_fastloop.py`) is `cli.py score` run on a frozen pull. `cmd_score` already scores agentic units: it splits a pull by benchmark type, runs the single-turn units `--workers` wide and the agentic units `--agentic-workers` wide (default 1: each replay holds the parsed corpus in memory), and reads the corpus by the alias the run's aiperf command loaded (`--corpus-dir`). What a pull made by the dump lane lacked was the agentic units themselves, for two reasons, both addressed here.

1. **The dump extractor skipped agentic runs as having no log.** An agentic run's server log is in the dump like a single-turn run's, linked through `benchmark_results.server_log_id`. `dump_extract.select_rule` now selects `agentic_traces` rows as well, so the probe counts them as recoverable and `extract` freezes their logs (with the `files_complete` flag, so a log kept in part is never read for what it does not print).
2. **The client's own record is not in the dump.** An agentic point needs the aiperf export (the request counts, the window, the concurrency, the seed, the trace filter) and the job log, which the live API and GitHub hold. Freeze those units from the API:

```sh
python orchestrator/baseline/freeze.py --units-file UNITS.txt --ledger LEDGER --today YYYY-MM-DD --out PULL --cache CACHE
```

Then score, one agentic replay at a time:

```sh
DASH_REPO=. python docs/m3/decision-run/local_score.py --blis BIN --sim-tree TREE --pull PULL \
    --ids UNITS.txt --out OUT --workers 1 --corpus-dir CORPORA
```

`CORPORA` holds one directory per alias (`agentx-mvp`, `agentx-mvp-uncapped`) with the catalog entry's `traces.jsonl`; the scorer checks its sha256.

An agentic point replays the corpus's recorded output length for every request, while the run's server stopped each request at its own end of sequence (the row records the mean of both). The scorer passes the row's actual over expected ratio to `blis replay --output-length-ratio` and names the difference on the point (`client_difference`, subject `output_length`); a build whose replay has no such flag cannot score an agentic point that records a ratio below 1.

## The fixed sample

The fast loop scores a fixed sample of the answered universe, so that two builds are compared on the same points. After a release is tagged, its sample is drawn again from that release's own score of the whole set (`orchestrator/baseline/draw_sample.py`):

```sh
python orchestrator/baseline/draw_sample.py --records RELEASE/records.jsonl --size 283 --min 3 --seed SEED --out sample-ids.csv --strata-out strata.json
```

- The universe is every unit of the release's score, answered or refused.
- A stratum is the cell of engine, chip family, model group and concurrency band of an answered unit. The units the release refuses are strata of their own, one per refusal reason, so a change that removes a refusal has points to be tried on.
- The size is shared out in proportion to the strata's sizes (largest remainder), with at least `--min` units in each stratum, or all of a stratum that is smaller.
- Inside a stratum the units are taken in the order of sha256 of the seed and the unit id: the same records, size, minimum and seed give the same ids on any machine, whatever order the records are in.
- The file holds the seed, the rule and the universe's digest in its header, one row per unit with its stratum and whether the release answers it; `strata.json` holds each stratum's size and allocation. Both are saved with the release.

The sample drawn from v0.22.0 is the fixed sample of the next release's lanes. The 283-point sample of earlier releases (`sample-ids.csv` of the research repository's fast loop, drawn by a seeded rule over the v0.19.1 candidates) is kept for reference only.
