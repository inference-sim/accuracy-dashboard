# The classes page

The dashboard counts four classes of points apart. No class is added into another's counts. The regular class and the SGLang class are the nightly's summary: the SGLang class is the regular class's SGLang points shown on their own, rebuilt each night by `build_classes.py build`, so it always shows the release the nightly ran. The regular card says so beside its SGLang row. The other classes are the final census's runs.

| Class | What it is | Grades | Where its numbers come from |
|---|---|---|---|
| InferenceX, regular recipes | Every InferenceX point whose launch the run recorded, vLLM and SGLang, and the dump lane's units whose launch was rebuilt from the benchmark script (see [Two kinds of reconstruction](#two-kinds-of-reconstruction)). | G1 to G4, or G5 with a named reason | `data/latest/summary.json`, the nightly's own run. The headline is this class. |
| InferenceX, SGLang (nightly) | The regular class's SGLang points, shown on their own with their own accuracy, refusal reasons and substitutions, labelled with the BLIS release that scored them. Part of the regular class's counts, never added to them. | G1 to G4, or G5 with a named reason | `data/latest/summary.json`, built into `classes.json` by `build_classes.py build` |
| InferenceX, reconstructed recipe | Llama-3.3-70B InferenceX points whose launch the run did not record; the recipe was reconstructed and the points are scored as a run of their own, never into the headline. | G4 at best, with the substitutions that say so | `data/supplemental/classes/inferencex-reconstructed.json` |
| Red Hat configiq | The configiq dataset, scored by simulation (see [configiq scored by simulation](../configiq/README.md)). | Provisional, capped at G3 | `data/supplemental/classes/configiq.json` |
| vllm-ci-perf, sglang-nightly (prospective) | Rows each source published after its freeze in the ledger's `sources.yaml`, pulled nightly into the store and scored apart (see [the prospective harness](../../../orchestrator/prospective/README.md)). Never fit or selected. | G4 at best; every card says "development split, not the ledger's official held-out" | `data/supplemental/classes/vllm-ci-perf.json`, `data/supplemental/classes/sglang-nightly.json` |

The summary builder refuses a contract that carries the reconstructed-recipe marker, so that class cannot reach the headline.

## Two kinds of reconstruction

A launch the run did not record can be rebuilt from the InferenceX benchmark script of its day. Two paths do this, and only one of them is a separate class.

| | Reconstructed-recipe class | Database-dump reconstruction |
|---|---|---|
| Units | Matched Llama-3.3-70B units whose own workflow run and server log answer HTTP 404, rebuilt by `orchestrator/supplemental/reconstruct.py` and kept in `data/supplemental/matched-llama70b-2025-10-recipes.json`. | Single-node vLLM (gpt-oss-120b, Llama-3.3-70B) and SGLang (DeepSeek-R1) anchor units whose server log the dump lacks, rebuilt by `orchestrator/supplemental/reconstruct_dump.py` at the run's own `head_sha`; the dump extract takes them with `dump_extract.py --reconstruct`. |
| Scored by | `cli.py score --supplemental ...`, a run of its own: `manifest["points"]` is replaced by those units and the contract's provenance gets `recipe_class`. | The night's dump lane, in the same run as every other point: `dump_extract.reconstructed_point` writes the unit into the pull manifest beside the units whose log the dump holds. |
| Goes to | `data/supplemental/classes/inferencex-reconstructed.json`. `build_summary_v2.refuse_recipe_class` raises on the contract, so it cannot reach `summary.json`. | `summary.json`, the headline class. No `recipe_class` is set. |
| Marked | The class's own card, tagged "reconstructed recipe, G4". | On each point, as a named substitution: the launch is read from the script and not the run's record (`reconstruct_dump.SUBSTITUTION` for vLLM, `SGLANG_SUBSTITUTION` for SGLang, which adds that the values SGLang resolved for fields the script leaves unset are not recorded). A unit whose launch cannot be rebuilt is a G5 `server_log_missing`. |

The code that tells them apart: `cli.py` sets `supplemental_class` and `prov["recipe_class"]` only under `--supplemental` ("A run of the reconstructed class alone, beside the regular run and never inside it"), and `dump_extract.reconstructed_point` returns an ordinary manifest entry ("the manifest entry of a unit whose server log the dump lacks"). The dump path's reconstruction is checked against the units whose log the dump does hold: `dump_extract.py` runs `validate_reconstruction` and records, per model, how many were equal and which arguments differed.

## Where `classes.json` comes from

`data/latest/classes.json` (format `classes-1`, schema [classes.v1.schema.json](classes.v1.schema.json)) is built by `orchestrator/build_classes.py build` from the night's `summary.json` and the files under `data/supplemental/classes/`, and from nothing else. The nightly runs it with no GPU, cluster or census step: no configiq or reconstructed-recipe point is scored there. The prospective class files are written by the night's own step before it (orchestrator/nightly/prospective_night.py), and only with a store.

Each file under `data/supplemental/classes/` is derived once from a scoring run's output, holds derived values only (counts and errors, no raw data), and records in `provenance` the command that made it, the heads it ran at and the date of the data it read. A file made from a census that is not the final one carries `"interim": true`, and the page says so.

```
python3 orchestrator/build_classes.py derive-contract CONTRACT_DIR --id inferencex-reconstructed --label L --note N --meta META.json --interim --out data/supplemental/classes/inferencex-reconstructed.json
python3 orchestrator/build_classes.py derive-configiq SCORE_DIR    --id configiq --label L --note N --meta META.json --interim --out data/supplemental/classes/configiq.json
python3 orchestrator/build_classes.py derive-vllmci OUT/vllm-ci-perf --label L --note N --meta META.json --out data/supplemental/classes/vllm-ci-perf.json
python3 orchestrator/build_classes.py derive-sglangnightly OUT/sglang-nightly --label L --note N --meta META.json --out data/supplemental/classes/sglang-nightly.json
python3 orchestrator/build_classes.py build
python3 orchestrator/build_classes.py check data/latest/classes.json
```

## What each figure means

* Accuracy by grade is the mean absolute percent error (MAPE) and the signed median error of the simulator's TTFT and TPOT against the measurement, over the graded points of that grade. A figure over fewer than 10 points reads "too few points" (COV-11).
* A card's face shows one figure per statistic over the class's graded points, read from those grades and never recomputed from points (`web/src/classes.ts` `headlineOf`). When one grade holds every graded point it is that grade's figure, median included. When several grades hold them, each with a number, it is their point-weighted MAPE, which is exact because each is a mean over its own points, and no median, since medians cannot be combined. When a grade holding points withholds its figure ("too few points"), the face reads "by grade", and the grade table under "About this class" has each grade's.
* configiq's card shows the rows in the dataset, the rows scored and the partition (configiq is anchor-only, D9: every row is an anchor row and none is withheld as a test split; the card's `anchor` flag says so, apart from its provisional kind, which only keeps it outside the headline), and one plain line for the rows that are not scored. It lists no refusal. Its accuracy is TPOT (GuideLLM's median, which counts the first token) and ITL (its mean: the per-request time per output token after the first), by grade and by model. A model whose error is larger because of the simulator, not the data, is labelled as such.
* configiq's first-token time (TTFT) is not shown as an accuracy figure, because its definition (client-side delay) is unconfirmed. That rule was fixed on the clarity of the data, before any error was looked at; the class's `figure_notes` says it and nothing else is hidden.
* The SGLang card has TTFT and TPOT figures only. The census file it replaced also had an ITL figure, but the nightly's summary records no per-point ITL, so there is no ITL figure to show; the missing row is not a lost result.
* A prospective card (kind `prospective`) carries its source's freeze (the date and where it was read), the dates its rows were measured, its throughput error (output throughput per GPU, the benchmark's recorded figure against the simulated run's, as `tput` in `accuracy_by_grade`), and the ranking's regret over its scored rows (`orchestrator/baseline/ranking.py`, the newest measurement of each configuration, ranked on those two throughputs): a figure over fewer than 10 groups of 3 or more configurations reads "too few groups". Its banner, the disclaimer, is required: `build_classes.py check` refuses a prospective class without it.
* A refusal reason with fewer than 6 points is counted under "other settings" of its code instead of being listed by name; its points stay in the refused count.
