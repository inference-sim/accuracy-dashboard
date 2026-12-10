# Decision grades

Closeness grades say how near BLIS is to one measured point. Decision grades say whether BLIS picks the right configurations. An operator who chooses a serving configuration looks at several of them at several concurrencies, and keeps the ones that no other configuration beats. This page says how the dashboard grades that choice (design v5.0.0, section 15.6), what it publishes and how to read it.

The code is `orchestrator/ingest/decision_grades.py` (the grades), `decision_cases.py` (which points form a case) and `decision_run.py` (the decision stage). The summary carries the result as its `decisions` block (`schemas/summary.v6.json`).

## The three grades

A point has three objectives, each stated so that larger is better:

- **X**, throughput per GPU.
- **I**, interactivity: 1000 over the P90 time per output token in milliseconds, the P90 taken over requests of each request's time per output token (design v5/v6 section 15). It is InferenceX's `p90_intvty`. It is not the P90 inter-token latency: tokens of one step reach the client together, so under speculation most gaps are zero.
- **T**, the P90 time to first token, seen through its reciprocal. In logarithms this is its negative.

All comparisons are made on the logarithms of X, I and the reciprocal of T. A point beats another on a front when it is better by more than the tolerance on every objective of that front. The tolerance is `epsilon`, 0.05: a ratio of 1.05. A point is on the front when no other point beats it.

There are four fronts, one for each choice of objectives: **XI**, **XT**, **IT** and **XIT**. The grades are computed for each front.

1. **Front F1.** The measured front is the set of points on the front by their measured values. The predicted front is the same set by the predicted values. Precision is the share of the predicted front that is on the measured one, recall the share of the measured front that was found, and F1 combines them. Beside it is `f1_all`, the F1 of the rule that calls every point a front point. A predictor is only worth something where its F1 is above that one.
2. **Configuration order.** Take the pairs of points of different configurations, at the same concurrency, that the measurements order: one beats the other by more than the tolerance on every objective of the front. The order grade is the share of those pairs for which the predictor names the point that wins.
3. **Front distance.** How far the predicted front is from covering the measured one, in logarithms, at the measured values. Zero or below means the predicted front covers the measured one. The distance is not clipped at zero: it is negative when, for every measured front point, some predicted front point is better than it on every objective (by less than the tolerance, or the point would have beaten it on the measured front). A larger number is worse. It is not defined when the predicted front is empty, and such a case is left out of the average and counted under `undefined`.

## What a decision case is

A decision case is the set of points an operator chooses among: one model, one chip, one precision and one workload (the input and output lengths), with several configurations, each measured at several concurrencies. The key of a case is `model|chip|precision|<isl>x<osl>`.

A **configuration** is the InferenceX configuration label of the run, without its engine image and without its concurrency:

- a colocated run: the framework and the tensor and expert parallel widths of the pool, with `dpa` for data-parallel attention, as in `vllm|tp8ep8dpa`; a multinode run adds `/<n>gpu`;
- a disaggregated run: the workers and widths of each pool, as in `vllm|PD[2xP:tp8ep1+1xD:tp8ep8dpa]`;
- then `|<spec method>` when the run speculates, and `|offload` when it offloads.

A scored point enters a case when it is single turn and its API row states its throughput per GPU, its P90 interactivity and its P90 time to first token. The older rows of the database dump hold only some of these; a point without them is not in a case and is counted under its reason (`row_lacks_p90_ttft` and the like). Agentic points are not graded in this release and are counted under `agentic`.

**Why most points have no case.** A row measured before March 2026 holds the mean, median, P99 and standard deviation of each latency, and no P90 (in the pinned dump, 5,156 of the 6,785 anchor units; the live API serves the same fields for the rows it still holds). The P99 is a different statistic and the dashboard does not use it in place of the P90, nor does it estimate a P90 from the other figures: that would change what the grade measures. Of the other 1,629 units, the ones BLIS scores form the cases. The count of points left out for this reason is published (`row_lacks_p90_intvty`).

A case is a decision case when it holds at least three configurations, each at three or more distinct concurrencies. A configuration with fewer concurrencies is left out of its case and counted (`configuration_below_3_concurrencies`). A case left with fewer than three configurations is no case, and its points are counted (`case_below_3_configurations`).

Where the same case, configuration and concurrency was measured more than once, the later measurement supersedes the earlier: the later date, then the larger API row id. The earlier is counted under `superseded_by_a_later_measurement` and is in no case. A unit that holds several measurements enters with their mean, as the closeness grades use it.

Every scored point of a night is therefore either in a case or counted under one reason, and the counts add up to the points scored.

## BLIS alone, and BLIS with its decision stage

Each point of a case has the figures BLIS predicted for it, at cluster scope: `total_tokens_per_second_per_gpu`, `interactivity_p90` (the reciprocal of the p90 time per output token, which is what InferenceX's `p90_intvty` is) and `ttft_p90_ms`. The Result's `itl_p90_ms` is not used: a replay Result carries the client's chunk gap there, and it is 0 for most points.

- **BLIS alone** names the predicted front from these figures directly. For the order, it names the point with the larger sum of the logarithms of the front's objectives.
- **BLIS with its decision stage** runs `blis front` (inference-sim v0.21.0, report schema version 2) on the case's Results with `--all-pairs --epsilon 0.05`. The stage is a model fitted on measured runs, shipped with the pinned build as data. It answers, for each point and front, whether the point is on the predicted front, and for each pair the probability that one dominates the other. A point is on the predicted front when it lies in a source strongly connected component of the graph with an edge from q to p whenever the stage gives q a probability above one half of dominating p; the front is never empty. A point the stage could not place is on no front. The report's `front_score` is an uncalibrated ranking score within one report, not a probability, and the dashboard does not read it. A report of schema version 1 is refused (its front rule and its field meant something else).

`blis front` reads interactivity as 1000 over the Result's `tpot_p90_ms`, the same figure BLIS alone uses, so the two variants read the same three Result figures and the dashboard hands the Results over as the scorer kept them. (Before v0.21.0 the stage read `itl_p90_ms`, and the dashboard replaced that figure in a copy of each Result; that workaround is removed.)

The stage was fitted with an epsilon of its own. The dashboard grades with the epsilon the stage's artifact records and refuses a report of another (DEC-5). The artifact's `training_data_hash`, `writer_commit`, role counts and feature count are published with the grades. The v0.21.0 stage was refitted without a data-source input and trains only on ledger-role rows (fit and select).

`blis front` runs once per case, one case after another. Its report becomes the case's `stage` block in `decision_cases.json`.

### What `--context` gives the stage

The stage was trained with seven figures of each case, in the training table's units: `m_tot` and `m_act` (the logs of the model's total and active parameters in billions), `c_hbm` (GB), `c_bw` (TB/s) and `c_fp8` (dense FP8 PFLOP/s) of the chip, and `lisl` and `losl` (the logs of the input and output lengths in tokens). `blis front` fills the model's and the chip's from the artifact's `case_context`, by the Result's scenario model and cluster hardware; a model or chip the artifact does not hold is refused unless `--context` gives the figures. The dashboard passes:

| Figure | Passed | Source |
|---|---|---|
| `lisl`, `losl` | every case | the natural log of the case's input and output tokens (the InferenceX row's workload). A replayed Result states its workload as a trace, with no single length, and `blis front` then leaves the lengths missing, which the training rows of fixed-length workloads never were. Left missing, 52 of 1,656 front flags on the earlier run's cases changed, mostly on the 8192-token-input cases |
| `m_tot`, `m_act` | only for a model the artifact does not hold | counted from the catalog's graph of the model the way the training table counts: every GEMM's n x k, three n x k matrices for each of a grouped GEMM's experts, the lm_head and the embedding table once, over the stack's layers; the active count takes top-k of the experts and leaves out the input embedding. For every model the table holds, this count equals the table's figure (`test_decision_front_sim.py` checks it against the shipped artifact), for example 671.0 and 36.6 billion for DeepSeek-R1-0528 |
| model and chip figures of a model and chip the artifact holds | never | `blis front` reads them from the artifact |
| the chip's figures for a chip the artifact does not hold | not derived | the table's chip figures are not the catalog's (B200: 8.0 TB/s and 180 GB in the table, 7.7 TB/s and 178.35 GiB in the catalog), so none can be derived. The case is not sent to the stage, the log says why, and it is graded for BLIS alone |

A model the artifact lists with no size (its `case_context` entry has null sizes, such as GLM-5.1 to 5.3) stays without one: the trees were fitted with it missing.

## What is published

The summary's `decisions` block holds three things. No unit id is published.

**The mean of the four fronts** is taken only over the groups (and, pooled, the cases) that have a value on every one of the four fronts, so its group count is never above its fronts' and it is withheld under the same rule: when one front of a grade is withheld because too few groups have a measured ordered pair, the mean row of that grade is withheld too.

**1. The mean over model-GPU groups.** For each variant (`blis`, `stage`), each front and the mean over the four fronts, and each grade (`f1`, `f1_all`, `precision`, `recall`, `order`, `distance`):

- For each model-chip group, the mean of the grade over the group's cases. The cases of one group share a model and a chip, so they are not independent, and a group is the unit the stage's training holds out.
- The mean of those group means, and its 95 percent interval: the percentile bootstrap over groups, 4000 draws, with a fixed seed, so that a rerun gives the same interval.
- `n_groups`, `n_cases` (cases that gave a value) and `undefined` (cases that gave none).
- `approximate` is true under 30 groups (design 11.8): the interval is then wide and rough.
- Over fewer than `min_groups` (10) groups the figure is withheld: `mean`, `lo` and `hi` are null and `reason` is `too few groups`. Its counts are still given.

The `counts` say how many points the night scored, how many are in cases, how many cases and groups there are, how many cases the stage answered, and every exclusion by reason. The block's `artifact` is the stage artifact, `null` when no case was staged.

```json
{
  "schema": 1, "epsilon": 0.05, "min_groups": 10,
  "case_rule": {"min_configs": 3, "min_concurrencies": 3},
  "counts": {"scored": 4799, "with_record": 4210, "points": 3120, "cases": 212, "groups": 31, "stage_cases": 212,
             "points_from_api_lane": 0,
             "excluded": {"agentic": 47, "case_below_3_configurations": 640, "row_lacks_p90_ttft": 589}},
  "artifact": {"dir": "the shipped artifact", "training_data_hash": "sha256:…", "role_counts": {"fit": 1547, "select": 518, "validate": 0},
               "writer_commit": "…", "features": 29},
  "variants": {"blis": {"XI": {"f1": {"mean": 0.71, "lo": 0.66, "hi": 0.76, "approximate": false, "n_groups": 31, "n_cases": 212, "undefined": 0}}}}
}
```

(The numbers above show the shape only.)

**2. The grades pooled over cases** (`pooled`), the way the stage artifact's own `chosen.grades` pools its held-out cases: front F1 is the mean over cases, each case once; configuration order is the named pairs over all the cases' eligible pairs together; front distance is the mean over the cases where it is defined. The interval is the percentile bootstrap resampling model-chip groups (all the cases of a drawn group enter the draw). The mean row is the mean of the four fronts' pooled figures. The same withholding and `approximate` rules apply, and a figure rests on the cases (and groups) that have a value on its front.

**Configuration order below the group minimum** (`order_descriptive`). Where fewer than 10 model-GPU groups have a measured ordered pair, the order is withheld as a headline in both aggregations (and so is the mean row). It is still shown, in its own row, labelled "descriptive: fewer than 10 model–GPU groups; not a headline": pooled over cases, for BLIS alone and the stage on each front that has at least one ordered pair, with the share of ordered pairs named right, the 95 percent group-bootstrap interval, and the numbers of groups, cases and ordered pairs it rests on. A front whose order is a headline figure has no such row. Nor does a front whose ordered pairs come from fewer than 3 model-GPU groups (`DESCRIPTIVE_MIN_GROUPS`): over one group every bootstrap draw is that group, so the interval has no width, and over one case the figure is that case's grade.

**Front F1 and front distance below the group minimum** (`pooled_descriptive`). The same rule, for the other two grades: where fewer than 10 model-GPU groups give a value, the pooled front F1 and front distance are withheld as headlines, and each is given here instead, descriptive and labelled so. For BLIS alone and the stage, on each front and grade with at least one case that gives a value: the pooled figure (front F1 the mean over the cases, front distance the mean over the cases where it is defined), the 95 percent group-bootstrap interval drawn as `pooled` draws it, and the numbers of groups and cases it rests on, with `undefined` counting the cases of the front with no value. A grade with a headline figure has no such entry, nor does one whose values come from fewer than 3 model-GPU groups (the same `DESCRIPTIVE_MIN_GROUPS` as the order's): so no figure of one case or one group is in it.

**3. The cases** (`cases`), for the page's figure and points table: each decision case's points in a fixed order (configuration label, concurrency, measured and predicted objectives), and the positions on each front (measured, BLIS alone, stage). A point is named by its position in the case. No grade of one case is in the block: each decision grade is published only as an aggregate over cases and model-chip groups, with the groups minimum (design 15.6), so a case drawn from one group never shows a figure the aggregate withholds.

## How to read it

- Compare `f1` with `f1_all` in the same row. Where `f1` is not above it, the predictor tells the operator no more than "keep everything".
- `order` is the number to look at when the choice is between two configurations. 0.5 is a coin.
- `distance` is in logarithms: 0.1 means the predicted front misses the measured one by about 10 percent on its worst objective.
- The stage is compared with BLIS alone in the same row. The stage is fitted on measured runs and BLIS alone is not, so a gain is what the fit adds.
- A withheld figure means too few groups, not a poor result.
- The `approximate` flag matters before the mean does.

## Limits

- **Anchor units only.** Every unit the dashboard scores is an anchor unit. Nothing else enters a case.
- **Single turn only.** Agentic points have no decision record in this release.
- **A constant bias does not change the grades.** A predictor that is 20 percent low on throughput at every point of a case has the same fronts and the same order as one that is exact. The decision grades are blind to a shift that is the same for every point of a case. The closeness grades are not.
- **The stage is the artifact the pinned build ships.** A new release of BLIS may ship another artifact, and the grades move with it. The artifact's hash is published with them.
- **Certification is not a working guarantee.** `blis front` marks some pairs `certified`. The shipped artifact's own out-of-fold grades certify 24 of 6,752 pairs with a measured winner, 17 of them right, so a certified pair is rare and its accuracy is not established. The dashboard does not use the flag.
- **The stage's gain is not a held-out-group estimate.** All 17 cases are on model-chip groups the stage was fitted on: its training table holds the same models and chips (its `case_context` lists them), and the ledger roles keep the dashboard's anchor units out of the fit, but not the groups. A gain of the stage over BLIS alone here is a gain on groups the stage has seen, from other units. The artifact's own grades hold out whole groups (`chosen.grades`) and are the estimate to read for a group the stage has not seen.
- **Every headline figure is withheld at the pinned release.** On the 6,785 dump-lane units at v0.21.0 the dashboard scores 5,133 points; 364 of them are in 17 decision cases over 8 model-chip groups, fewer than the 10 the groups minimum asks for, so no front F1, configuration order or front distance is published as a headline. The page shows the fronts of each case and the configuration order as a descriptive figure. The engine's field lists mark some settings `not_modelled` (SGLang speculation among them); a point that states one is refused until the list changes, and a dashboard-side table that scored it anyway would break COV-3.
- **The decision set is small.** Cases are the scored points with measured P90 rows; older dump rows hold none (below), so the figures rest on few cases and groups, and the intervals are wide.
- **The chip must be in the artifact.** A case on a chip the artifact does not hold is graded for BLIS alone only (above).
- **Cases are what the data holds.** A case has the configurations InferenceX ran, not every configuration an operator could run.
- **A configuration is its label.** Two runs with one label and different images are the same configuration, and the later supersedes.

## Where it runs

`harness/run.sh` passes `--decisions` to the scorer. After the contract is written, `cli.py score --decisions` runs `cli.py decide`, which reads the contract's facets (each scored single-turn point has a `decision` entry), forms the cases, runs `blis front` and writes `decision_cases.json` beside the contract. The summary builder reads that file when it is present, and the summary has no `decisions` key when it is not.

```
python3 orchestrator/ingest/cli.py decide --contract CONTRACT --work WORK --blis BLIS [--catalog CATALOG]
```

`WORK` is the scorer's work directory, where each point's Result is kept (`single_turn/<unit>/result.json`). A command that fails, a report with another epsilon, a report that does not name every point of the case and a missing Result each stop the run; none is skipped.

The night keeps the dump lane's `decision_cases.json` with the lane's other result files in `state/dump/` and reuses it on a night when nothing changed. The lane's key names whether the result holds decision cases, so a result kept before they existed is scored again once. A night merges the dump lane's cases with the API lane's. A summary that holds decision grades over the API lane's points is not merged into: the API lane's points are not in it, and the night scores the window again.

## The shared fixture

`orchestrator/ingest/testdata/decision_cases/cases.json` holds hand-built decision cases with their answers worked out by hand. It is language-neutral, so that inference-sim's `blis front` tests can load the same cases and check their own code against the same answers; inference-sim does not load it yet, so today only this repository's grader is checked against it. One case, `pairs_either_side_of_the_tolerance`, holds a pair 1.06 apart (outside the 5 percent tolerance) and a pair 1.04 apart (inside it), so a grader that moves the tolerance edge gives other fronts.

```
{"schema": 1, "epsilon": 0.05, "note": "...",
 "cases": [{"name": "...", "note": "the arithmetic",
            "points": [{"name", "config", "conc", "measured": {"x", "i", "t"}, "predicted": {"x", "i", "t"} | null}],
            "stage": null | {"on_front": {"XI": [names]}, "p": {"XI": [{"a", "b", "p_a_dominates_b", "p_b_dominates_a"}]}},
            "expected": {...}}]}
```

`x` is throughput per GPU, `i` is interactivity and `t` is the P90 time to first token in seconds. `predicted` is null for a point nothing was predicted for. `stage` is the answer of the decision stage to the case, or null. `expected` holds, per front, the measured front, the predicted front of each variant (`blis`, `stage`) and the eligible pairs, and the F1, order and distance worked out by hand. `orchestrator/ingest/test_decision_grades.py` checks the Python grades against it.
