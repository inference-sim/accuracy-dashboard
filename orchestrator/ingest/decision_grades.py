"""Decision grades: front F1, configuration order and front distance (design v5.0.0, section 15.6).

A decision case is the points of one model, chip, precision and workload. Each point has a configuration key, a
concurrency and measured objectives: X (throughput per GPU, higher is better), I (interactivity, higher is better)
and T (p90 TTFT in seconds, lower is better). The objectives are put in oriented log units, where larger is better
on every axis: log X, log I and -log T. Four fronts are graded: XI, XT, IT and XIT.

With e = log(1 + epsilon), a point is better than another by more than the tolerance on a front when it is better
by more than e, in oriented log units, on every objective of that front. A point is on a front unless some other
point is better than it by more than the tolerance.

Three grades are computed per case, per front and per variant ("blis" is the simulator alone, "stage" is the
simulator with the decision stage):

  front F1        precision, recall and F1 of the predicted front against the measured front, beside the F1 of
                  the rule that calls every point a front point.
  front distance  the additive epsilon indicator, in oriented log units, at measured values. Zero or below means
                  the predicted front covers the measured front. Not clipped. None when the predicted front is
                  empty.
  order           among pairs of points of different configurations at the same concurrency that the measurements
                  order, the share for which the dominating point is named.

The distance is not clipped at zero. A predicted front point that is better than a measured front point by less
than the tolerance on every objective covers it with room to spare, and the distance can then be negative. A
predicted front that holds every measured front point scores 0.0 or below.

Comparisons of logs carry a slack of TOL (1e-12), so that a difference that is exactly e in exact arithmetic is not ordered
and a sum that is tied in exact arithmetic is a tie, whatever the rounding of log().

`aggregate` publishes the grades over cases and model-chip groups, with percentile bootstrap intervals that resample
groups. `stage_from_front_report` turns the JSON of `blis front --all-pairs` into the stage input of `grade_case`.
"""
from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence

FRONTS = {"XI": ("x", "i"), "XT": ("x", "t"), "IT": ("i", "t"), "XIT": ("x", "i", "t")}
DEFAULT_EPSILON = 0.05
TOL = 1e-12
TOO_FEW_GROUPS = "too few groups"
BOOT_B = 4000
BOOT_SEED = 20261201
APPROX_BELOW_GROUPS = 30  # design 11.8
VARIANTS = ("blis", "stage")
GRADE_NAMES = ("f1", "f1_all", "precision", "recall", "order", "distance")


def oriented(values: Mapping[str, float | None] | None) -> dict[str, float | None]:
    """Oriented log objectives of one point: x -> log x, i -> log i, t -> -log t. An absent, None or non-positive
    value gives None. `values` None (an unanswered point) gives all None."""
    out: dict[str, float | None] = {"x": None, "i": None, "t": None}
    if not values:
        return out
    for k in out:
        v = values.get(k)
        if v is not None and v > 0 and math.isfinite(v):
            out[k] = math.log(v) if k != "t" else -math.log(v)
    return out


def _vec(o: Mapping[str, float | None], front: str) -> list[float] | None:
    v = [o[k] for k in FRONTS[front]]
    return None if any(x is None for x in v) else v  # type: ignore[return-value]


def _beats(a: Sequence[float], b: Sequence[float], e: float) -> bool:
    return all(x - y > e + TOL for x, y in zip(a, b))


def front_members(vectors: Mapping[str, Sequence[float] | None], e: float) -> set[str]:
    """Names on the front: those with a vector that no other vector beats by more than e on every coordinate.
    A name whose vector is None is on no front."""
    live = {n: v for n, v in vectors.items() if v is not None}
    return {n for n, v in live.items() if not any(_beats(w, v, e) for m, w in live.items() if m != n)}


def _f1(pred: set[str], meas: set[str], n_points: int) -> dict:
    tp = len(pred & meas)
    precision = tp / len(pred) if pred else 0.0
    recall = tp / len(meas) if meas else 1.0
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    b = len(meas) / n_points
    return {"precision": precision, "recall": recall, "f1": f1, "f1_all": 2 * b / (1 + b)}


def _distance(pred: set[str], meas: set[str], v: Mapping[str, Sequence[float]]) -> float | None:
    """max over measured front points m of min over predicted front points p of max over objectives of
    (V_m - V_p), at measured values."""
    if not pred or not meas:
        return None
    return max(min(max(a - b for a, b in zip(v[m], v[p])) for p in pred) for m in meas)


def _order_share(correct: int, eligible: int) -> dict:
    return {"correct": correct, "eligible": eligible, "share": correct / eligible if eligible else None}


def grade_case(case: Mapping, stage: Mapping | None = None, eps: float = DEFAULT_EPSILON) -> dict:
    """Grade one decision case.

    case: {"key": "model|chip|precision|workload" (or "name"),
           "points": [{"name": str, "config": str, "conc": int,
                       "measured": {"x": float, "i": float, "t": float},
                       "predicted": {"x": float|None, "i": float|None, "t": float|None} | None}, ...]}
    stage (or case["stage"] when not given): None, or
           {"on_front": {front: [names]}, "p": {front: [{"a", "b", "p_a_dominates_b"[, "p_b_dominates_a"]}]}}
    The stage variant is graded on the fronts named in stage["on_front"]; a point on no list is off the front, a
    pair absent from stage["p"] is not named.

    Returns {"key", "group", "points", "variants": {"blis": {front: grade}, "stage": {front: grade}}} where a grade
    is {"points", "measured_front", "predicted_front" (sizes), "measured_names", "predicted_names",
    "precision", "recall", "f1", "f1_all", "order": {"correct", "eligible", "share"}, "eligible_pairs":
    [{"winner", "loser"}], "distance"}. The "stage" variant is absent when there is no stage block.
    """
    e = math.log1p(eps)
    pts = list(case["points"])
    if not pts:
        raise ValueError("a decision case needs at least one point")
    names = [p["name"] for p in pts]
    if len(set(names)) != len(names):
        raise ValueError("two points of a case share a name")
    if stage is None:
        stage = case.get("stage")
    key = case.get("key", case.get("name", ""))
    meas = {p["name"]: oriented(p["measured"]) for p in pts}
    pred = {p["name"]: oriented(p.get("predicted")) for p in pts}
    out: dict = {"key": key, "group": group_of(key), "points": len(pts), "variants": {"blis": {}}}

    for front in FRONTS:
        mv = {n: _vec(meas[n], front) for n in names}
        if any(v is None for v in mv.values()):
            raise ValueError(f"a point of case {key!r} lacks a measured objective of {front}")
        measured = front_members(mv, e)
        pairs = _eligible_pairs(pts, mv, e)
        pv = {n: _vec(pred[n], front) for n in names}

        def blis_named(w: str, l: str, pv=pv) -> bool:
            if pv[w] is None or pv[l] is None:
                return False
            return sum(pv[w]) - sum(pv[l]) > TOL

        out["variants"]["blis"][front] = _grade(len(pts), measured, pairs, mv, front_members(pv, e), blis_named)

    if stage is not None:
        out["variants"]["stage"] = {}
        known = set(names)
        for front, flagged in stage.get("on_front", {}).items():
            if front not in FRONTS:
                raise ValueError(f"stage names an unknown front {front!r}")
            if not set(flagged) <= known:
                raise ValueError(f"stage places {sorted(set(flagged) - known)} on {front}, not points of the case")
            probs = _stage_probs(stage.get("p", {}).get(front, []), known)
            mv = {n: _vec(meas[n], front) for n in names}
            measured = front_members(mv, e)
            pairs = _eligible_pairs(pts, mv, e)

            def named(w: str, l: str, probs=probs) -> bool:
                a, b = probs.get((w, l)), probs.get((l, w))
                return a is not None and b is not None and a > b

            out["variants"]["stage"][front] = _grade(len(pts), measured, pairs, mv, set(flagged), named)
    return out


def _grade(n_points: int, measured: set[str], pairs: Sequence[tuple[str, str]], mv: Mapping[str, Sequence[float]],
           pset: set[str], named) -> dict:
    """The grades of one variant on one front: `pset` the predicted front, `named(winner, loser)` whether the variant names the
    winner of an eligible pair. The simulator alone and the stage are built by this one function, so the two have one shape."""
    g = {"points": n_points, "measured_front": len(measured), "predicted_front": len(pset),
         "measured_names": sorted(measured), "predicted_names": sorted(pset)}
    g.update(_f1(pset, measured, n_points))
    g["order"] = _order_share(sum(1 for w, l in pairs if named(w, l)), len(pairs))
    g["eligible_pairs"] = [{"winner": w, "loser": l} for w, l in pairs]
    g["distance"] = _distance(pset, measured, mv)
    return g


def _eligible_pairs(pts: Sequence[Mapping], mv: Mapping[str, Sequence[float]], e: float) -> list[tuple[str, str]]:
    """(winner, loser) for every pair of points of different configurations at the same concurrency of which one
    is better than the other by more than e on every objective of the front."""
    out = []
    for ai, a in enumerate(pts):
        for b in pts[ai + 1:]:
            if a["config"] == b["config"] or a["conc"] != b["conc"]:
                continue
            if _beats(mv[a["name"]], mv[b["name"]], e):
                out.append((a["name"], b["name"]))
            elif _beats(mv[b["name"]], mv[a["name"]], e):
                out.append((b["name"], a["name"]))
    return out


def _stage_probs(entries: Sequence[Mapping], known: set[str]) -> dict[tuple[str, str], float]:
    probs: dict[tuple[str, str], float] = {}
    for en in entries:
        a, b = en["a"], en["b"]
        if a not in known or b not in known:
            raise ValueError(f"stage gives a pair ({a!r}, {b!r}) that is not points of the case")
        if en.get("p_a_dominates_b") is not None:
            probs[(a, b)] = en["p_a_dominates_b"]
        if en.get("p_b_dominates_a") is not None:
            probs[(b, a)] = en["p_b_dominates_a"]
    return probs


def group_of(key: str) -> str:
    """The model-chip group of a case key 'model|chip|precision|workload': its first two parts."""
    return "|".join(key.split("|")[:2])


# ----------------------------------------------------------------------------------------------------- aggregation

def _grade_value(g: Mapping, name: str) -> float | None:
    return g["order"]["share"] if name == "order" else g[name]


def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs)


def _interval(values: Sequence[float], boot: int, seed: int) -> tuple[float, float]:
    """Percentile bootstrap of the mean over `values` (one value per group), resampling with replacement."""
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(boot))
    return means[int(0.025 * boot)], means[math.ceil(0.975 * boot) - 1]


def _block(group_values: list[float], n_cases: int, undefined: int, min_groups: int, boot: int, seed: int) -> dict:
    n = len(group_values)
    blk = {"mean": None, "lo": None, "hi": None, "approximate": n < APPROX_BELOW_GROUPS, "n_groups": n,
           "n_cases": n_cases, "undefined": undefined}
    if n < min_groups or n == 0:
        blk["reason"] = TOO_FEW_GROUPS
        return blk
    blk["mean"] = _mean(group_values)
    blk["lo"], blk["hi"] = _interval(group_values, boot, seed)
    return blk


def aggregate(case_grades: Sequence[Mapping], min_groups: int = 10, boot: int = BOOT_B, seed: int = BOOT_SEED) -> dict:
    """Aggregate `grade_case` results.

    For each variant, front and grade: the mean over the cases of a model-chip group (cases with no value, for
    example an undefined distance, are skipped), then the mean over groups. The "mean" row averages the four fronts:
    for each group that has a value on all four fronts, the mean of its per-front means, then the mean over those groups. The 95% interval is the percentile
    bootstrap of the mean over groups (resampling groups with replacement, `boot` draws, seeded, so a rerun gives
    the same interval); "approximate" is true under 30 groups (design 11.8). A block over fewer than `min_groups`
    groups carries mean, lo and hi None and reason "too few groups"; its counts are still given.

    Returns {"counts": {"cases", "groups", "points"}, "min_groups", "variants": {variant: {front or "mean":
    {grade: {"mean", "lo", "hi", "approximate", "n_groups", "n_cases", "undefined"[, "reason"]}}}}}.
    n_cases counts the cases that gave a value, undefined those that gave none.
    """
    groups = sorted({c["group"] for c in case_grades})
    counts = {"cases": len(case_grades), "groups": len(groups), "points": sum(c["points"] for c in case_grades)}
    result: dict = {"counts": counts, "min_groups": min_groups, "variants": {}}
    for variant in VARIANTS:
        cases = [c for c in case_grades if variant in c["variants"]]
        if not cases:
            continue
        fronts = [f for f in FRONTS if all(f in c["variants"][variant] for c in cases)]
        vres: dict = {}
        for gname in GRADE_NAMES:
            per_front_group: dict[str, dict[str, float]] = {}
            for f in fronts:
                vals: dict[str, list[float]] = {}
                n_def = n_undef = 0
                for c in cases:
                    v = _grade_value(c["variants"][variant][f], gname)
                    if v is None:
                        n_undef += 1
                    else:
                        n_def += 1
                        vals.setdefault(c["group"], []).append(v)
                gm = {g: _mean(xs) for g, xs in vals.items()}
                per_front_group[f] = gm
                vres.setdefault(f, {})[gname] = _block(list(gm.values()), n_def, n_undef, min_groups, boot, seed)
            # The mean row averages a group's four fronts only when the group has a value on every one of them, so that it covers
            # the groups the single fronts cover and is withheld under the same rule: it never shows a figure over more groups
            # than its own fronts have.
            gv: dict[str, float] = {}
            for g in groups:
                fs = [per_front_group[f][g] for f in fronts if g in per_front_group[f]]
                if fs and len(fs) == len(fronts):
                    gv[g] = _mean(fs)
            n_def = sum(1 for c in cases if c["group"] in gv and all(_grade_value(c["variants"][variant][f], gname) is not None
                                                                     for f in fronts))
            vres.setdefault("mean", {})[gname] = _block(list(gv.values()), n_def, len(cases) - n_def,
                                                         min_groups, boot, seed)
        result["variants"][variant] = vres
    return result


# ----------------------------------------------------------------------------------------------------- pooled over cases

def _pooled_stat(cases: Sequence[Mapping], variant: str, front: str, name: str) -> float | None:
    """One pooled figure over `cases`, as the stage artifact's `chosen.grades` pools its held-out cases: front F1 (and its
    parts, and the all-points reference) is the mean over the cases, each case counting once; configuration order is the share
    over all the cases' eligible pairs together (named pairs over eligible pairs), so a case with more ordered pairs weighs more;
    front distance is the mean over the cases where it is defined. None when no case gives a value."""
    gs = [c["variants"][variant][front] for c in cases if variant in c["variants"] and front in c["variants"][variant]]
    if name == "order":
        eligible = sum(g["order"]["eligible"] for g in gs)
        return sum(g["order"]["correct"] for g in gs) / eligible if eligible else None
    vals = [g[name] for g in gs if g[name] is not None]
    return _mean(vals) if vals else None


def _pooled_row(cases: Sequence[Mapping], variant: str, row: str, name: str, fronts: Sequence[str]) -> float | None:
    if row == "mean":
        vals = [v for v in (_pooled_stat(cases, variant, f, name) for f in fronts) if v is not None]
        return _mean(vals) if vals else None
    return _pooled_stat(cases, variant, row, name)


def aggregate_pooled(case_grades: Sequence[Mapping], min_groups: int = 10, boot: int = BOOT_B, seed: int = BOOT_SEED) -> dict:
    """The grades pooled over cases (`_pooled_stat`), with a 95% percentile bootstrap interval that resamples model-chip groups
    (all the cases of a drawn group enter the draw), `boot` draws, seeded. Same block shape as `aggregate`; n_cases counts the
    cases that gave a value and `undefined` those that gave none. The "mean" row is the mean of the four fronts' pooled figures.
    Withheld under `min_groups` groups, as `aggregate` does."""
    by_group: dict[str, list[Mapping]] = {}
    for c in case_grades:
        by_group.setdefault(c["group"], []).append(c)
    groups = sorted(by_group)
    result: dict = {"variants": {}}
    for variant in VARIANTS:
        cases = [c for c in case_grades if variant in c["variants"]]
        if not cases:
            continue
        fronts = [f for f in FRONTS if all(f in c["variants"][variant] for c in cases)]
        vres: dict = {}
        for row in (*fronts, "mean"):
            for gname in GRADE_NAMES:
                defined = lambda c, f: _grade_value(c["variants"][variant][f], gname) is not None  # noqa: E731
                # the cases and groups the figure rests on: those with a value on its front, on every front for the mean row
                used = [c for c in cases if (all(defined(c, f) for f in fronts) if row == "mean" else defined(c, row))]
                n_def = len(used)
                n = len({c["group"] for c in used})
                point = _pooled_row(used, variant, row, gname, fronts)
                blk = {"mean": None, "lo": None, "hi": None, "approximate": n < APPROX_BELOW_GROUPS, "n_groups": n,
                       "n_cases": n_def, "undefined": len(cases) - n_def}
                if n < min_groups or n == 0 or point is None:
                    blk["reason"] = TOO_FEW_GROUPS if n < min_groups else "not defined"
                else:
                    rng = random.Random(seed)
                    gl = sorted({c["group"] for c in used})
                    by_used: dict[str, list[Mapping]] = {}
                    for c in used:
                        by_used.setdefault(c["group"], []).append(c)
                    draws = []
                    for _ in range(boot):
                        picked = [c for g in rng.choices(gl, k=len(gl)) for c in by_used[g]]
                        v = _pooled_row(picked, variant, row, gname, fronts)
                        if v is not None:
                            draws.append(v)
                    draws.sort()
                    blk["mean"] = point
                    blk["lo"] = draws[int(0.025 * len(draws))]
                    blk["hi"] = draws[math.ceil(0.975 * len(draws)) - 1]
                vres.setdefault(row, {})[gname] = blk
        result["variants"][variant] = vres
    return result


def descriptive_order(case_grades: Sequence[Mapping], min_groups: int = 10, boot: int = BOOT_B, seed: int = BOOT_SEED) -> dict:
    """Configuration order pooled over cases, for each variant and front whose figure is withheld as a headline (fewer than
    `min_groups` model-chip groups have an ordered pair) and has at least one ordered pair. {variant: {front: {"mean", "lo",
    "hi", "n_groups", "n_cases", "pairs", "correct"}}}: the share of the ordered pairs named right, its percentile bootstrap
    interval over groups (the same draws as `aggregate_pooled`), and what it rests on. A descriptive figure, not a headline: it
    is shown beside the withheld one with its counts and is labelled as such. Variants and fronts with a headline figure, or
    with no ordered pair, are absent."""
    out: dict = {}
    for variant in VARIANTS:
        cases = [c for c in case_grades if variant in c["variants"]]
        for front in FRONTS:
            used = [c for c in cases if front in c["variants"][variant] and c["variants"][variant][front]["order"]["eligible"] > 0]
            groups = sorted({c["group"] for c in used})
            if not used or len(groups) >= min_groups:
                continue
            pairs = sum(c["variants"][variant][front]["order"]["eligible"] for c in used)
            correct = sum(c["variants"][variant][front]["order"]["correct"] for c in used)
            by_group: dict[str, list[Mapping]] = {}
            for c in used:
                by_group.setdefault(c["group"], []).append(c)
            rng = random.Random(seed)
            draws = []
            for _ in range(boot):
                picked = [c for g in rng.choices(groups, k=len(groups)) for c in by_group[g]]
                v = _pooled_stat(picked, variant, front, "order")
                if v is not None:
                    draws.append(v)
            draws.sort()
            out.setdefault(variant, {})[front] = {
                "mean": correct / pairs, "lo": draws[int(0.025 * len(draws))], "hi": draws[math.ceil(0.975 * len(draws)) - 1],
                "n_groups": len(groups), "n_cases": len(used), "pairs": pairs, "correct": correct}
    return out


DESCRIPTIVE_GRADES = ("f1", "distance")


def descriptive_pooled(case_grades: Sequence[Mapping], min_groups: int = 10, boot: int = BOOT_B,
                       seed: int = BOOT_SEED) -> dict:
    """Front F1 and front distance pooled over cases (`_pooled_stat`: each the mean over the cases where it is defined), for
    each variant and front whose pooled figure is withheld as a headline (fewer than `min_groups` model-chip groups give a
    value) and that has at least one case with a value. {variant: {front: {grade: {"mean", "lo", "hi", "n_groups", "n_cases",
    "undefined"}}}}: the pooled figure, its percentile bootstrap interval over groups (the draws of `aggregate_pooled`), and
    the groups and cases it rests on, `undefined` counting the cases with no value. The companion of `descriptive_order` for
    the other two grades: a descriptive figure, not a headline, labelled as such where it is shown. Variants, fronts and
    grades with a headline figure, or with no case that gives a value, are absent. No figure of one case is in it."""
    out: dict = {}
    for variant in VARIANTS:
        cases = [c for c in case_grades if variant in c["variants"]]
        for front in FRONTS:
            on_front = [c for c in cases if front in c["variants"][variant]]
            for name in DESCRIPTIVE_GRADES:
                used = [c for c in on_front if _grade_value(c["variants"][variant][front], name) is not None]
                groups = sorted({c["group"] for c in used})
                if not used or len(groups) >= min_groups:
                    continue
                by_group: dict[str, list[Mapping]] = {}
                for c in used:
                    by_group.setdefault(c["group"], []).append(c)
                rng = random.Random(seed)
                draws = []
                for _ in range(boot):
                    picked = [c for g in rng.choices(groups, k=len(groups)) for c in by_group[g]]
                    v = _pooled_stat(picked, variant, front, name)
                    if v is not None:
                        draws.append(v)
                draws.sort()
                out.setdefault(variant, {}).setdefault(front, {})[name] = {
                    "mean": _pooled_stat(used, variant, front, name),
                    "lo": draws[int(0.025 * len(draws))], "hi": draws[math.ceil(0.975 * len(draws)) - 1],
                    "n_groups": len(groups), "n_cases": len(used), "undefined": len(on_front) - len(used)}
    return out


# ------------------------------------------------------------------------------------------------- the stage adapter

REPORT_SCHEMA = 2


def stage_from_front_report(report: dict) -> dict:
    """Turn the JSON `blis front --all-pairs` prints into the stage input of `grade_case`.

    The shape is the Go type frontReport in cmd/front_command.go (inference-sim v0.21.0): {"kind": "FrontReport",
    "schema_version": 2, "epsilon", "points": [frontPoint], "pairs": [frontPairProb], "certification"}, with frontPoint =
    {"name", "basis": "simulated" | "estimated" | "not_simulated", "fronts": {front: {"answered", "estimated", "on_front",
    "front_score"}}} and frontPairProb = {"front", "a", "b", "p_a_dominates_b", "p_b_dominates_a", "basis", "certified"}.

    `on_front` is the stage's answer: the point is in a source strongly connected component of the graph that has an edge from q
    to p when the stage gives q a probability above one half of dominating p. `front_score` is an uncalibrated ranking score,
    not a probability, and is not read here: a front is the on_front flags, and the order of a pair is its two pair probabilities.
    Schema version 1 called the score `probability` and defined the front by a different rule; it is refused.

    A point is on a front when the stage flags it so and placed it (answered or estimated). A point with basis
    "not_simulated" carries no fronts and so is on none. Every front that appears in the report gets an entry in
    "on_front", empty when no point is on it.
    """
    if not isinstance(report, dict) or report.get("kind") != "FrontReport":
        raise ValueError(f"not a FrontReport: {type(report).__name__}"
                         + (f" kind={report.get('kind')!r}" if isinstance(report, dict) else ""))
    if report.get("schema_version") != REPORT_SCHEMA:
        raise ValueError(f"FrontReport schema version {report.get('schema_version')!r}; this reads version {REPORT_SCHEMA}")
    on_front: dict[str, list[str]] = {}
    for pt in report.get("points", []):
        if pt.get("basis") == "not_simulated":
            continue
        for front, m in (pt.get("fronts") or {}).items():
            lst = on_front.setdefault(front, [])
            if m.get("on_front") and (m.get("answered") or m.get("estimated")):
                lst.append(pt["name"])
    p: dict[str, list[dict]] = {f: [] for f in on_front}
    for pr in report.get("pairs", []) or []:
        p.setdefault(pr["front"], []).append({"a": pr["a"], "b": pr["b"],
                                              "p_a_dominates_b": pr["p_a_dominates_b"],
                                              "p_b_dominates_a": pr["p_b_dominates_a"]})
        on_front.setdefault(pr["front"], [])
    return {"on_front": on_front, "p": p}
