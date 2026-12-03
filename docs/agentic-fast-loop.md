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
