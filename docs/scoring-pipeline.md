# The scoring pipeline

All paths are relative to the repository root. The code is in `orchestrator/ingest/` unless stated.

## 1. Ingest from the InferenceX API (`api.py`)

- `GET https://inferencex.semianalysis.com/api/v1/availability` lists every series (model slug, chip, engine, precision, speculation, disaggregation, benchmark type, ISL/OSL, with a date). It is gzip JSON. A series is one deployment shape; it has several rows.
- `GET .../api/v1/benchmarks?model=<display name>` returns the rows of a model: one per concurrency and run. A row carries the identity fields, the engine image, the parallelism of each pool, the measured metrics and the `run_url` of the GitHub Actions run that produced it. The display name of a slug is read from the site's scripts.
- **Window.** There is no age limit (COV-2): `api.pull` keeps every row dated on or before the pull's `today`, and the measured date is a slice attribute. `--window-days N` is an explicit cut for a reproducible baseline only; the nightly passes none. The row `date` is used, not the curve's date. A row whose date does not parse is reported, never dropped silently. An anchor unit the API no longer serves is G5 `value_not_recorded:not_in_api_feed`.
- **What the API lane scores.** The dump lane takes every anchor unit that is a single-turn vLLM or SGLang run on an NVIDIA chip (6,785 of the 20,364 units). The API lane takes the other 13,579, and BLIS can score none of them today: 6,923 are on AMD chips (not in the catalog), 5,197 are TensorRT-LLM or ATOM runs (engines BLIS does not model), 1,205 run behind another serving stack (a router or a disaggregated deployment the harness has no router entry for), and 254 are agentic runs whose GitHub artifacts have expired. The live feed also serves only the latest rows (8,535 of the ledger's 85,325 records on 2026-12-01), so 12,538 of the 13,579 units have no row in it (G5 `value_not_recorded:not_in_api_feed`). The InferenceX decision points among the anchor units are all single-turn NVIDIA vLLM and SGLang runs, so they are in the dump lane; this is where they are scored and graded.
- **Frameworks.** `engines.FRAMEWORKS` names every engine label the API uses, with its engine, router and topology. A label not named stops the pull (`engines.unknown_labels`): the harness will not guess an engine. Only vLLM labels fetch artifacts; every other label's points are G5 without a fetch.

## 2. Ledger units (`ledger.py`, `contract.py`)

A point is a **ledger unit** of blis-substrate's `catalog/ledger` (source revision `db-dump/2026-09-28` in the substrate this work was run against). The unit id is the SHA-256 of the canonical JSON of eleven identity fields: source, model, hardware, precision, framework, benchmark type, configuration hash, recipe fingerprint, concurrency, measured date and benchmark run. The `point_id` of every record is that unit id, so a point is the same point under any BLIS release. Rows the ledger does not hold are counted as `left_out_records` and are in no figure; a row whose recomputed identity differs from the ledger's raises `RowDiffers` and is dropped and recorded.

## 3. Freezing a pull (`cli.py pull`, `pull.py`, `orchestrator/baseline/freeze.py`)

`cli.py pull [--window-days N] --today D --out DIR --cache DIR --ledger DIR [--only UNIT...]` writes, for each unit, the files under `DIR/points/<unit>/` and a `manifest.json` entry:

| Stored per point | Source |
|---|---|
| `server_log.gz` | the API's `/server-log` for the row (the engine's printed arguments and resolved configuration) |
| `result_json.gz`, `job_log.gz`, client files | the GitHub Actions artifact and the client job's log |
| `row`, `identity` | the API row and the ledger identity |
| `build` | the engine build resolved from the image and the log banner (`build.py`) |
| `checkpoint` | the served checkpoint taken from the run's recipe (below), when the log names only a local path |
| `checkpoint_conflict` | the recipe's one checkpoint where the served path names another |
| `draft_checkpoint` | the draft model the run's benchmark script set (below), with script, line and commit |
| `client_args`, `client_commit` | how the load generator was called, from the job log |
| `files` | the stored files and their SHA-256 |

The manifest's own SHA-256 is recorded in every run's `provenance.json` (`pull_manifest_sha256`); two runs are comparable only when it is equal. GitHub expires artifacts after 90 days, and the nightly keeps no raw data, so a pull is made once and kept: [reproducing](reproducing.md) says how. `freeze.py` re-freezes the units of an earlier snapshot (`--snapshot-state`, `--legacy-map`) or any list of units (`--units-file`), and records in `drift.json` what the live API no longer matches (rows that differ from the ledger, labels not named).

## 4. Recipes and checkpoint sources (`recipes.py`)

A run's log often names only a local path (`/scratch/models/MiniMax-M3-NVFP4`), not a Hugging Face repository. InferenceX's own repository says which: `GET /repos/SemiAnalysisAI/InferenceX/actions/runs/<id>` gives the run's `head_sha`; the `configs/*master.yaml` files at that commit bind each recipe to a model, image, framework, precision and runner.

- **Served checkpoint.** The recipes whose image, framework, precision and runner hardware equal the row's are candidates; the served path's last component must equal the recipe model's name (or a directory the commit's `runners.yaml` stages it under). Exactly one repository must survive. Otherwise nothing is taken; if the recipe names one repository and the path names another, the pull records `checkpoint_conflict` and the point is G5 `value_conflict:model` naming both.
- **Draft model.** For a run whose log names the draft model by a local path, the benchmark script `<model-prefix>_<precision>_<hardware>_mtp.sh` at the same commit sets `DRAFT_MODEL`; the pull records the repository, script and line. The scorer takes it only when the logged path's last component equals the repository's name ([evidence](m2/local-path-checkpoints.md)). No recipe draft gives G5 `value_not_recorded:speculative_config.model`.

The recipe at the run's commit is part of the run's own record (the same kind of source as the server log), not a substituted fact.

- **A prefill/decode run's recipe.** For a row with `disagg`, the pull also keeps the srt-slurm recipe the run launched from (the role `recipe`), found as [disaggregation](disaggregation.md) describes: the one search-space item of the commit's master configuration that is the row, the file the runner's launch script overlays for its `CONFIG_FILE`. The scorer reads each pool's engine arguments from it; unlike the checkpoint above, these are named on the point as a recovery (`estimated`), because the recipe states what the launcher was told and the run's own log of it is gone. A commit the repository does not hold (a fork's pull request) is `recipe_unresolved:run_commit_unreadable`, not a failed pull.

## 5. The harness: `harness/run.sh`

```
harness/run.sh --sim <tag|40-hex commit> [--sim-repo URL|PATH]
               --units FILE --pull DIR --out DIR
               --catalog DIR --registry DIR --corpus-dir DIR --fields FILE
               --catalog-release <tag|40-hex> --registry-release <tag|40-hex> [--max-rss-mb N]
```

| Flag | Meaning |
|---|---|
| `--sim` | the inference-sim release tag (`vMAJOR.MINOR.PATCH[-suffix]`) or a full 40-hex commit; a branch name is refused because it moves. run.sh clones it (`--sim-repo`, default GitHub; a local path works), builds `blis` with the Go toolchain the repository's `go.mod` names, and runs the scorer. |
| `--units` | the ledger units to score, one id per line; its SHA-256 is recorded. |
| `--pull` | the frozen pull. |
| `--catalog`, `--registry` | the substrate's `catalog/` and `registry/` directories, with `--catalog-release` and `--registry-release` naming what they are at (a release tag or a full 40-hex commit; a short hash or a branch is refused). A pin by commit is as good as a tag: both are exact, and the figures record the pin. A figure is **experimental** only when it used an overlay or an experiment flag, or a pin that is neither a tag nor a full commit. |
| `--corpus-dir` | the agentic corpora (`resolve_agentic_corpus.py --all` fetches them at the revisions and SHA-256 the catalog pins). |
| `--fields` | the engine's `fields.json` at the blis-vllm release the simulator runs: which fields are modelled, and each field's estimation rule. |

It refuses to run if the harness files (`harness/`, `orchestrator/`, `schemas/`, `requirements-ci.txt`) differ from the checkout's `HEAD`, and records `HEAD` as `harness_commit` in `provenance.json` and every point's `simulator` block (design rule X8). A tree with no history names its commit in `HARNESS_COMMIT`, which is trusted, not checked.

## 6. Scenario, replay, and a point's TTFT and TPOT

1. **State, decide, estimate** (`settings.py`, `fields.py`). Every setting the run recorded (launch configuration, the arguments the log prints as passed, the resolved configuration, lines the engine printed) is read; a value the run passed, and a resolved value of a field the engine models or proves inert, is copied into the engine block under the engine's own names, while a resolved-only value of any other field is recorded on the point and not stated (see [coverage accounting](coverage-accounting.md), "Resolved-only values"); two same-stage sources that disagree are G5 `value_conflict`. Each field the run set is decided by `fields.json`: modelled or proven inert changes nothing; not modelled with no rule is G5 `field_not_modelled`; a rule (`leave_unset`, `substitute`) is applied and named as an `estimated` substitution. See [coverage accounting](coverage-accounting.md).
2. **Support** (`support.py`). The served model, the chip and the drafter must be in the substrate catalog; the chip needs registry coefficients; a stated draft length must be one vLLM accepts.
3. **Cluster.** The node size is taken from the launch configuration, else from InferenceX's `runners.yaml` records (`inferencex_runners.py`).
4. **Replay.** A single-turn point replays the client's own requests (`inferencex_client.py`: prompt lengths from the result file, the client's flags from the job log) through `blis replay`; an agentic point replays the trace corpus at the run's concurrency. One `blis` process per point.
5. **Figures.** The Result's `ttft_mean_ms` and `tpot_mean_ms` (`result.TTFT_MEAN_MS`, `TPOT_MEAN_MS`, mean over the requests of the measured window) are written to `points.csv` in microseconds as `pred_ttft_us` and `pred_tpot_us`; `meas_*` is the mean, over the unit's measurements, of the API row's metrics. MAPE is `|pred - meas| / meas`; the shape error is computed per sweep from both curves anchored at the lowest concurrency (a sweep needs three points).
6. **Outcome.** A point is scored (G1 to G4), not scored (G5, with a reason from a closed list), or failed (the simulator refused a scenario the harness wrote from recorded values; listed in `failed.jsonl` with the fault).

## 7. The contract directory and the table

The six files (and the optional `decision_cases.json`) are specified in `orchestrator/ingest/CONTRACT.md` and validated by `contract.py`. `compare.py run|pair` reads them and writes the table; it refuses two runs that differ in harness commit, units, pull or point set. [Reading the table](before-after.md).

## 8. Decision grades

Beside each point's closeness, the harness grades decisions (design §15.6): whether BLIS picks the configurations that are on the measured front of a model, chip, precision and workload. `cli.py score --decisions`, which `harness/run.sh` passes, writes each scored single-turn point's decision record into its facets, forms the decision cases from those facets, and writes `decision_cases.json` beside the contract. The summary carries the grades as an aggregate over cases and model-chip groups, never per point. (An earlier release also graded a fitted decision stage, computed by `blis front`; that stage is gone and the dashboard no longer invokes `blis front`.) [Decision grades](decision-grades.md) says how.

## 9. Commit distance and the funnels

**Commit distance** (`commit_distance.py`, design §11.3). A run on an upstream commit other than the one the simulator models is graded by `grade.grade_by_commit`: G3 when no ported function, constant, surface item, field or kernel implementation differs between the two commits, G4 when one does, and G4 `ported_functions_unpublished` when no diff is published for the pair. The diff is read from upgrade-report JSON files (`cli.py score --engine-report FILE`, repeatable; the files are the output of the engine's upgrade report for one pair). With `--engine-checkout DIR`, a git checkout of the engine's source, each such point's `commit_distance` also carries the commits from the merge base to each commit, the merge base, and the tags between. `harness/run.sh` and `cli.py nightly` pass both flags on. Every point with a modelled commit records `commit_distance` in its fidelity record, with or without a checkout: a `state` (`same`, `no_ported_change`, `ported_change`, `unpublished`, or the build's own `custom_build`, `commit_unresolvable`, `commit_conflict`), the two commits, and `ported_changes` (the count the report names) where a report exists. The state is the reason of the grade. The one commit-count bound is `build.MAX_COMMIT_DISTANCE` (2000), read by both engines (`VLLM_MAX_DISTANCE` is its old name, and summary.json keeps the key `vllm_max_distance`); an optional per-engine override (`Env.max_distance`, engine kind to commits) is unset by default. When `--engine-checkout` counts the commits between the run's commit and the modelled one (the commits from their merge base to each) and the count exceeds it, the state is `outside_distance` (with `commits_apart` and `max_distance`) and the point is G4 `nightly_or_custom`, whose detail names the count and the bound; build.py already calls such a build estimated with `why: outside_distance`. The point is still scored. Without a checkout no count exists and the bound is not applied. `slices.py` and the web slice view cut by it (`commit_distance`; `none` for a point scored before the field). The dashboard imports nothing from the engine repositories; the report is the interface.

**Funnels** (`orchestrator/baseline/funnel.py`, design §11.6). One funnel per source, InferenceX and configiq, with the count at each stage (rows held, units, in scope, recoverable, scored), every exclusion under a named reason, the G5 reasons, the failed and withheld units, and the largest blockers. No stage is a date. `m3_baseline.py report --funnel funnel.json` publishes the funnels and the scored count of each source beside the recoverable count (`recoverable.py`). Input: the contract directory of a scored run, `recoverable.py --units-out`, and the configiq run's `configiq-points.jsonl`. A training-only source has no funnel here: its fit use is not recorded in the ledger yet.

**Support levels** (`orchestrator/steward/levels.py`, design COV-14, COV-11, D12, LIF-9). The nightly writes `data/latest/support.json` (`schemas/support.v1.json`) for the release the summary scored (the build refuses any other): for every catalog chip and engine its level (priced, calibrated, steward-checked, validated), the release whose prices that level judged, its evidence and the calibrated condition, and for a stewarded chip its band with a 95% interval, each release grid's missing configurations and each candidate grid's missing points as a count only (COV-7). Its inputs are inference-sim's `ledger support-inputs`, this summary, the paired supplements and the refresh items' windows (the `stewardship-state` branch of inference-sim, keyed by chip and engine). Every closed release grid is scored once against the release it judges and the one before it (`orchestrator/steward/supplement.py`, `data/supplemental/steward/<grid>.json`, COV-9); the chip's latest closed grid whose release priced the chip as this one does is its stewarded evidence, and a missing point, or a unit not scored or not replayed, counts at 100% error or its lane's largest and is a regression on every lane. Each grid's judgment is written to `data/supplemental/steward/judgments/<grid>.json`, and every closed candidate grid is scored once by the release with and without the candidate's values into the StewardLanes document `data/supplemental/steward/lanes/<pre-registration>.json` (`orchestrator/steward/candidate.py`, VAL-6); inference-sim's release and gate-steward jobs read both at a pinned commit of this repository. Independent points reaching min_points role keys set the level; a stewarded point is never in the summary, its headline or prospective accuracy, and the published `stewarded.yaml` lets the anchor reconciliation accept stewarded anchors without scoring them. The file's `findings` are the refresh triggers inference-sim's stewardship nightly opens items for (an engine upgrade that makes a lane worse is `engine_upgrade`), and `required` is its catalog check's RequiredConfigurations. The whole-run gate reports every stewarded chip with no held role key in its run as unjudged, for a maintainer (H5). Setup: the nightly reads only public data (inference-sim and its `stewardship-state` branch) and needs no secret.

## How the published files are stored

GitHub refuses a file over 100 MB, and the night's publish stops at 90 MB (`orchestrator/nightly/file_size.py`). The size of a night grows with the points scored, because each scored point carries its whole fidelity record. Two encodings keep every unit and every field and keep the files small:

- **A published summary stores its repeated blocks once** (`orchestrator/ingest/interned.py`). The `args`, `substitutions` and `blis_kernel_provenance` blocks of a point's fidelity are the same for many points. The summary holds each distinct block once in a top-level table `interned`, and a point holds `{"$interned": "<key>"}` in its place. A night of 4,799 scored points is 47 MB written this way and 143 MB written in full. The schemas describe the expanded document. The site's loader (`web/src/interned.ts`), the nightly's merge, the classes and funnel builders and the validators expand it first; a summary published before this encoding has no table and is read as it is.
- **The dump lane's two large files are kept gzipped** (`state/dump/fidelity.jsonl.gz` and `pointrecords.jsonl.gz`; `orchestrator/ingest/dump_lane.py` `pack` and `unpack`). The night unpacks them to read the kept result and packs them again when it ends, with no time in the gzip header, so a result that did not change is the same bytes.
