"""Decision grades: hand-built cases checked against answers worked out by hand (testdata/decision_cases/cases.json),
and the properties the grades must have.

Run: python3 -m pytest orchestrator/ingest/test_decision_grades.py
"""
import copy
import json
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import decision_grades as dg  # noqa: E402

FIXTURE = Path(__file__).resolve().parent / "testdata" / "decision_cases" / "cases.json"
DOC = json.loads(FIXTURE.read_text())
CASES = {c["name"]: c for c in DOC["cases"]}
FRONTS = list(dg.FRONTS)


def pt(name, config, conc, m, p):
    return {"name": name, "config": config, "conc": conc, "measured": dict(zip("xit", m)),
            "predicted": None if p is None else dict(zip("xit", p))}


def fronts_of(g, variant, field):
    return {f: g["variants"][variant][f][field] for f in FRONTS}


# ---------------------------------------------------------------------------------------------- the shared fixture

@pytest.mark.parametrize("name", list(CASES))
def test_fixture_case_matches_the_hand_computed_answers(name):
    case = CASES[name]
    g = dg.grade_case(case, eps=DOC["epsilon"])
    exp = case["expected"]
    for variant in ("blis", "stage"):
        if not exp["predicted_front"][variant]:
            assert variant not in g["variants"]
            continue
        v = g["variants"][variant]
        for f in FRONTS:
            tag = f"{name}/{variant}/{f}"
            if variant == "blis":
                assert v[f]["measured_names"] == sorted(exp["measured_front"][f]), tag
                assert [(p["winner"], p["loser"]) for p in v[f]["eligible_pairs"]] == \
                       [(p["winner"], p["loser"]) for p in exp["eligible_pairs"][f]], tag
            assert v[f]["predicted_names"] == sorted(exp["predicted_front"][variant][f]), tag
            assert v[f]["order"]["correct"] == exp["order"][variant][f]["correct"], tag
            assert v[f]["order"]["eligible"] == exp["order"][variant][f]["eligible"], tag
            want = exp["distance"][variant][f]
            if want is None:
                assert v[f]["distance"] is None, tag
            else:
                assert v[f]["distance"] == pytest.approx(want, abs=1e-9), tag
            assert v[f]["f1"] == pytest.approx(exp["f1"][variant][f], abs=1e-9), tag


def test_fixture_has_the_cases_the_other_graders_need():
    names = set(CASES)
    assert len(names) >= 4
    a = CASES["three_configs_two_concurrencies"]
    assert len({p["config"] for p in a["points"]}) == 3 and len({p["conc"] for p in a["points"]}) >= 2
    assert any(p["predicted"] is None for p in CASES["tie_and_unanswered_points"]["points"])
    assert all(p["predicted"] is None for p in CASES["empty_predicted_front"]["points"])
    assert a["stage"] and CASES["tie_and_unanswered_points"]["stage"]


def test_the_fixture_holds_a_pair_on_each_side_of_the_tolerance_so_that_a_grader_that_moves_it_disagrees():
    """a2 beats a1 by 1.06 (outside the 5 percent tolerance) and b2 beats b1 by only 1.04 (inside it): the measured front
    holds a2 and both b points but not a1. A grader whose tolerance were 0.03 or 0.07 gives other fronts."""
    case = CASES["pairs_either_side_of_the_tolerance"]
    g = dg.grade_case(case, eps=DOC["epsilon"])["variants"]["blis"]["XI"]
    assert g["measured_names"] == ["a2", "b1", "b2"]
    for eps, front in ((0.03, ["a2", "b2"]), (0.07, ["a1", "a2", "b1", "b2"])):
        assert dg.grade_case(case, eps=eps)["variants"]["blis"]["XI"]["measured_names"] == front


# -------------------------------------------------------------------------------------------------- properties

def test_a_constant_shift_of_the_predictions_leaves_every_grade_unchanged():
    """Multiplying every predicted X, I, T by one constant each adds a constant to every oriented log, so sums,
    differences and dominance of the predictions are unchanged. A grader that compared predicted values with
    measured ones (a level error) would change."""
    for name in ("three_configs_two_concurrencies", "predicted_front_misses_a_point", "one_configuration_perfect_prediction"):
        base = CASES[name]
        shifted = copy.deepcopy(base)
        for p in shifted["points"]:
            if p["predicted"]:
                for k, c in zip("xit", (4.0, 0.5, 2.0)):
                    if p["predicted"][k] is not None:
                        p["predicted"][k] *= c
        a, b = dg.grade_case(base), dg.grade_case(shifted)
        for f in FRONTS:
            for field in ("predicted_names", "precision", "recall", "f1", "f1_all", "distance"):
                assert a["variants"]["blis"][f][field] == b["variants"]["blis"][f][field], (name, f, field)
            assert a["variants"]["blis"][f]["order"] == b["variants"]["blis"][f]["order"], (name, f)
        if "stage" in a["variants"]:
            assert a["variants"]["stage"] == b["variants"]["stage"]


def _pair_case(pred_a, pred_b):
    return {"key": "m|c|p|w", "points": [pt("a", "c1", 1, (200, 20, 1.0), pred_a), pt("b", "c2", 1, (100, 10, 2.0), pred_b)]}


def test_swapping_the_predictions_of_an_ordered_pair_flips_the_call():
    """a beats b on every objective by 2x or more. Named right with the true order; swapping the two predictions
    names b, and the count falls by exactly one. A grader that credited any pair it answered would not change."""
    right = dg.grade_case(_pair_case((190, 21, 1.1), (110, 9, 2.2)))
    swapped = dg.grade_case(_pair_case((110, 9, 2.2), (190, 21, 1.1)))
    for f in FRONTS:
        assert right["variants"]["blis"][f]["order"] == {"correct": 1, "eligible": 1, "share": 1.0}
        assert swapped["variants"]["blis"][f]["order"] == {"correct": 0, "eligible": 1, "share": 0.0}


def test_an_empty_predicted_front_has_no_distance_and_zero_f1():
    """Without the None, an empty min would raise or return infinity; without the zero rule, F1 would be 0/0."""
    g = dg.grade_case(CASES["empty_predicted_front"])
    for f in FRONTS:
        v = g["variants"]["blis"][f]
        assert v["distance"] is None and v["f1"] == 0.0 and v["precision"] == 0.0 and v["predicted_front"] == 0


def test_an_unanswered_point_is_off_the_front_and_its_pair_is_not_named_but_counts():
    case = {"key": "m|c|p|w", "points": [pt("a", "c1", 1, (200, 20, 1.0), None),
                                         pt("b", "c2", 1, (100, 10, 2.0), (100, 10, 2.0)),
                                         pt("c", "c3", 1, (50, 5, 4.0), (50, 5, 4.0))]}
    v = dg.grade_case(case)["variants"]["blis"]["XIT"]
    assert v["predicted_names"] == ["b"]            # a is off, though the measurements put it on the front
    assert v["measured_names"] == ["a"]
    # pairs a>b, a>c, b>c are all eligible; only b>c is answered on both sides.
    assert v["order"] == {"correct": 1, "eligible": 3, "share": 1 / 3}


def test_a_point_answered_on_xi_only_is_placed_on_xi_and_not_on_fronts_with_t():
    case = {"key": "m|c|p|w", "points": [pt("a", "c1", 1, (200, 20, 1.0), (200, 20, None)),
                                         pt("b", "c2", 1, (100, 10, 2.0), (100, 10, 2.0))]}
    g = dg.grade_case(case)["variants"]["blis"]
    assert g["XI"]["predicted_names"] == ["a"] and g["XI"]["order"]["correct"] == 1
    assert g["XT"]["predicted_names"] == ["b"] and g["XT"]["order"]["correct"] == 0


def test_a_tie_in_the_sums_is_not_named_but_stays_in_the_denominator():
    """x*i is 1000 for both predictions. Naming the first point on a tie would give 1 of 1."""
    case = {"key": "m|c|p|w", "points": [pt("a", "c1", 1, (200, 20, 1.0), (100, 10, 1.0)),
                                         pt("b", "c2", 1, (100, 10, 2.0), (50, 20, 2.0))]}
    assert dg.grade_case(case)["variants"]["blis"]["XI"]["order"] == {"correct": 0, "eligible": 1, "share": 0.0}
    assert dg.grade_case(CASES["tie_and_unanswered_points"])["variants"]["blis"]["XI"]["order"]["correct"] == 1


def test_the_tolerance_is_strict_and_a_pair_just_above_it_is_ordered():
    """With eps = 1 the tolerance is ln 2. Doubling every objective is exactly the tolerance: unordered, both
    points on the front. Making every objective 0.1 percent better than double orders the pair on every front
    and puts b off the front. A grader using >= would order the pair at exactly 2."""
    def case(k):
        return {"key": "m|c|p|w", "points": [pt("a", "c1", 1, (2 * k, 2 * k, 0.5 / k), (2 * k, 2 * k, 0.5 / k)),
                                             pt("b", "c2", 1, (1, 1, 1.0), (1, 1, 1.0))]}
    at = dg.grade_case(case(1.0), eps=1.0)["variants"]["blis"]
    assert at["XIT"]["order"]["eligible"] == 0 and at["XIT"]["measured_names"] == ["a", "b"]
    above = dg.grade_case(case(1.001), eps=1.0)["variants"]["blis"]
    assert above["XIT"]["order"]["eligible"] == 1 and above["XIT"]["measured_names"] == ["a"]
    assert above["XI"]["order"]["eligible"] == 1
    # the same pair under the default epsilon is ordered at 2.0: the tolerance is a parameter
    assert dg.grade_case(case(1.0))["variants"]["blis"]["XIT"]["order"]["eligible"] == 1


def test_a_covering_predicted_front_has_distance_zero_and_is_not_clipped():
    """The distance is exactly 0.0 when the predicted front holds the measured front. A positive value is
    returned as is: ln 3 for the case where the prediction drops w. Hand arithmetic is in the fixture notes."""
    a = dg.grade_case(CASES["three_configs_two_concurrencies"])["variants"]["blis"]
    assert a["XIT"]["distance"] == 0.0 and a["XIT"]["predicted_front"] >= a["XIT"]["measured_front"]
    d = dg.grade_case(CASES["predicted_front_misses_a_point"])["variants"]["blis"]["XI"]
    assert d["distance"] == pytest.approx(math.log(3), abs=1e-12)
    assert d["distance"] > 0  # it is a gap, and it is not rounded to a flag
    # predicted front that is a superset with a better-by-a-little point: still zero, never below it
    case = {"key": "m|c|p|w", "points": [pt("m", "c1", 1, (100, 40, 1.0), (100, 40, 1.0)),
                                         pt("q", "c2", 1, (102, 41, 0.98), (102, 41, 0.98))]}
    v = dg.grade_case(case)["variants"]["blis"]["XIT"]
    assert v["predicted_names"] == ["m", "q"] and v["distance"] == 0.0


def test_the_stage_names_the_higher_probability_and_a_tie_or_a_gap_is_not_named():
    g = dg.grade_case(CASES["three_configs_two_concurrencies"])["variants"]["stage"]
    assert g["XI"]["order"]["correct"] == 3      # reversed entry read right; 0.5/0.5 tie and a missing pair not named
    assert g["XIT"]["order"] == {"correct": 0, "eligible": 4, "share": 0.0}
    with pytest.raises(ValueError):
        bad = copy.deepcopy(CASES["three_configs_two_concurrencies"])
        bad["stage"]["on_front"]["XI"].append("zz")
        dg.grade_case(bad)


def test_f1_all_is_the_rule_that_calls_every_point_a_front_point():
    g = dg.grade_case(CASES["empty_predicted_front"])["variants"]["blis"]
    assert g["XI"]["f1_all"] == pytest.approx(0.5) and g["XT"]["f1_all"] == 1.0


# -------------------------------------------------------------------------------------------------- aggregation

def _fg(f1=None, dist=None, share=None):
    return {"f1": f1, "f1_all": 0.5, "precision": f1, "recall": f1, "order": {"share": share}, "distance": dist}


def _cg(group, n, f1=None, dist=None, share=None):
    return {"key": group + "|x|y", "group": group, "points": n, "variants": {"blis": {f: _fg(f1, dist, share) for f in FRONTS}}}


def test_aggregate_is_the_mean_of_group_means_and_counts_undefined_cases():
    cg = [_cg("a|c", 4, 1.0, None), _cg("a|c", 4, 0.0, 2.0), _cg("b|c", 5, 0.2, None)]
    r = dg.aggregate(cg, min_groups=1)
    assert r["counts"] == {"cases": 3, "groups": 2, "points": 13}
    f1 = r["variants"]["blis"]["XI"]["f1"]
    assert f1["mean"] == pytest.approx(0.35)       # (0.5 + 0.2) / 2; the pooled mean would be 0.4
    assert f1["n_cases"] == 3 and f1["undefined"] == 0 and f1["approximate"] is True
    dist = r["variants"]["blis"]["XI"]["distance"]
    assert dist["mean"] == 2.0 and dist["n_groups"] == 1 and dist["n_cases"] == 1 and dist["undefined"] == 2
    assert r["variants"]["blis"]["mean"]["f1"]["mean"] == pytest.approx(0.35)


def test_the_mean_row_is_per_group_over_the_fronts_then_over_groups():
    def case(group, vals):
        c = _cg(group, 3, 0.0)
        for f, v in zip(FRONTS, vals):
            c["variants"]["blis"][f]["f1"] = v
        return c
    r = dg.aggregate([case("a|c", (1.0, 1.0, 1.0, 1.0)), case("b|c", (0.0, 0.0, 0.0, 0.4))], min_groups=1)
    assert r["variants"]["blis"]["mean"]["f1"]["mean"] == pytest.approx((1.0 + 0.1) / 2)


def test_too_few_groups_withholds_the_grade_but_keeps_the_counts():
    cg = [_cg(f"g{i}|c", 3, 0.5, 1.0, 1.0) for i in range(9)]
    r = dg.aggregate(cg)  # min_groups 10
    b = r["variants"]["blis"]["XI"]["f1"]
    assert b["mean"] is None and b["lo"] is None and b["reason"] == dg.TOO_FEW_GROUPS == "too few groups"
    assert b["n_groups"] == 9 and b["n_cases"] == 9 and r["counts"]["groups"] == 9
    ok = dg.aggregate(cg + [_cg("g9|c", 3, 0.5, 1.0, 1.0)])
    assert ok["variants"]["blis"]["XI"]["f1"]["mean"] == 0.5 and "reason" not in ok["variants"]["blis"]["XI"]["f1"]


def test_the_bootstrap_is_reproducible_and_brackets_the_mean():
    vals = [0.1, 0.9, 0.4, 0.7, 0.2, 0.55, 0.8, 0.35, 0.6, 0.05, 0.95, 0.5]
    cg = [_cg(f"g{i}|c", 3, v, v, v) for i, v in enumerate(vals)]
    a, b = dg.aggregate(cg), dg.aggregate(copy.deepcopy(cg))
    assert a == b
    blk = a["variants"]["blis"]["XI"]["f1"]
    assert blk["mean"] == pytest.approx(sum(vals) / len(vals))
    assert blk["lo"] < blk["mean"] < blk["hi"] and blk["approximate"] is True
    assert 0.05 <= blk["lo"] and blk["hi"] <= 0.95
    # a different seed gives a different interval, so the seed is what fixes it
    c = dg.aggregate(cg, seed=1)
    assert (c["variants"]["blis"]["XI"]["f1"]["lo"], c["variants"]["blis"]["XI"]["f1"]["hi"]) != (blk["lo"], blk["hi"])
    many = dg.aggregate([_cg(f"g{i}|c", 3, vals[i % 12] + i * 1e-3) for i in range(30)])
    assert many["variants"]["blis"]["XI"]["f1"]["approximate"] is False


def test_aggregate_of_graded_fixture_cases_groups_by_model_and_chip():
    cases = []
    for i, c in enumerate(DOC["cases"]):
        c = dict(c, key=f"model{i % 2}|chip|fp8|w{i}")
        cases.append(dg.grade_case(c))
    r = dg.aggregate(cases, min_groups=2)
    assert r["counts"]["cases"] == len(DOC["cases"]) and r["counts"]["groups"] == 2
    assert set(r["variants"]) == {"blis", "stage"}
    assert r["variants"]["stage"]["XI"]["f1"]["n_cases"] == 2   # the two cases that carry a stage block
    assert r["variants"]["blis"]["XI"]["f1"]["n_cases"] == len(DOC["cases"])


# ------------------------------------------------------------------------------------------------ the adapter

# The shape of frontReport in cmd/front_command.go of inference-sim (JSON tags kind, schema_version, epsilon, points,
# pairs; frontPoint: name, basis, log_*, fronts; frontMembership: answered, estimated, on_front, front_score;
# frontPairProb: front, a, b, p_a_dominates_b, p_b_dominates_a, basis, estimated, certified).
REPORT = {
    "kind": "FrontReport", "schema_version": 2, "epsilon": 0.05,
    "artifact": {"dir": "x", "training_data_hash": "h", "role_counts": {}, "writer_commit": "c", "features": 8},
    "points": [
        {"name": "p1", "basis": "simulated", "log_throughput_per_gpu": 5.0, "log_interactivity": 3.0, "log_p90_ttft_ms": 6.0,
         "fronts": {"XI": {"answered": True, "on_front": True, "front_score": 0.9},
                    "XT": {"answered": True, "on_front": False, "front_score": 0.2}}},
        {"name": "p2", "basis": "estimated", "estimated_because": "no value",
         "fronts": {"XI": {"answered": False, "estimated": True, "on_front": True, "front_score": 0.6},
                    "XT": {"answered": False, "estimated": False, "on_front": False, "front_score": 0}}},
        {"name": "p3", "basis": "not_simulated", "excluded": "refused"},
        {"name": "p4", "basis": "simulated",
         "fronts": {"XI": {"answered": True, "on_front": False, "front_score": 0.1},
                    "XT": {"answered": True, "on_front": True, "front_score": 0.8}}},
    ],
    "pairs": [{"front": "XI", "a": "p1", "b": "p4", "p_a_dominates_b": 0.7, "p_b_dominates_a": 0.1, "basis": "simulator",
               "certified": False},
              {"front": "XT", "a": "p4", "b": "p1", "p_a_dominates_b": 0.5, "p_b_dominates_a": 0.3, "basis": "simulator",
               "certified": True}],
    "certification": {"available": False},
}


def test_the_adapter_reads_membership_pairs_and_leaves_unsimulated_points_off():
    s = dg.stage_from_front_report(REPORT)
    assert s["on_front"] == {"XI": ["p1", "p2"], "XT": ["p4"]}      # p2 is placed (estimated) on XI; p3 on none
    assert s["p"]["XI"] == [{"a": "p1", "b": "p4", "p_a_dominates_b": 0.7, "p_b_dominates_a": 0.1}]
    assert s["p"]["XT"][0]["a"] == "p4"
    with pytest.raises(ValueError):
        dg.stage_from_front_report({"kind": "other"})


def test_a_report_of_the_first_schema_is_refused_because_its_front_rule_and_score_meant_something_else():
    with pytest.raises(ValueError, match="schema version 1"):
        dg.stage_from_front_report({**REPORT, "schema_version": 1})


def test_the_front_score_is_not_read_so_changing_it_changes_no_front():
    scored = json.loads(json.dumps(REPORT))
    for pt in scored["points"]:
        for m in (pt.get("fronts") or {}).values():
            m["front_score"] = 0.5
    assert dg.stage_from_front_report(scored) == dg.stage_from_front_report(REPORT)


def test_the_adapter_output_grades_a_case_of_the_same_points():
    case = {"key": "m|c|p|w", "points": [pt("p1", "c1", 1, (200, 20, 1.0), (1, 1, 1)), pt("p2", "c2", 1, (50, 5, 4.0), None),
                                         pt("p3", "c3", 1, (60, 6, 3.0), None), pt("p4", "c4", 1, (100, 10, 2.0), (1, 1, 1))]}
    g = dg.grade_case(case, stage=dg.stage_from_front_report(REPORT))["variants"]["stage"]
    assert set(g) == {"XI", "XT"}
    assert g["XI"]["predicted_names"] == ["p1", "p2"]
    assert g["XI"]["order"]["correct"] == 1  # p1 beats p4 on XI and the report gives p1 0.7 against 0.1
    assert g["XT"]["predicted_names"] == ["p4"]


# ----------------------------------------------------------------------------------------------- pooled over cases

def _graded_fixture():
    out = []
    for i, (name, case) in enumerate(CASES.items()):
        g = dg.grade_case({**case, "key": f"m{i % 2}|chip|fp8|1024x1024"}, eps=DOC["epsilon"])
        out.append(g)
    return out


def test_pooled_order_is_named_pairs_over_all_eligible_pairs_and_f1_is_the_mean_over_cases():
    graded = _graded_fixture()
    pooled = dg.aggregate_pooled(graded, min_groups=1, boot=50)["variants"]["blis"]
    for f in FRONTS:
        gs = [g["variants"]["blis"][f] for g in graded]
        eligible = sum(x["order"]["eligible"] for x in gs)
        want = sum(x["order"]["correct"] for x in gs) / eligible if eligible else None
        assert pooled[f]["order"]["mean"] == (pytest.approx(want) if want is not None else None)
        assert pooled[f]["f1"]["mean"] == pytest.approx(sum(x["f1"] for x in gs) / len(gs))


def test_a_case_with_more_ordered_pairs_weighs_more_in_pooled_order_but_not_in_the_group_mean():
    def case(key, correct, eligible):
        g = {"points": 4, "measured_front": 1, "predicted_front": 1, "precision": 1.0, "recall": 1.0, "f1": 1.0, "f1_all": 0.4,
             "order": {"correct": correct, "eligible": eligible, "share": correct / eligible}, "distance": 0.0}
        return {"key": key, "group": dg.group_of(key), "points": 4, "variants": {"blis": {f: g for f in FRONTS}}}
    cases = [case("a|c|p|w", 1, 1), case("b|c|p|w", 0, 9)]
    pooled = dg.aggregate_pooled(cases, min_groups=1, boot=20)["variants"]["blis"]["XI"]["order"]["mean"]
    by_group = dg.aggregate(cases, min_groups=1, boot=20)["variants"]["blis"]["XI"]["order"]["mean"]
    assert pooled == pytest.approx(0.1) and by_group == pytest.approx(0.5)


def test_pooled_figures_are_withheld_under_the_group_minimum_and_the_interval_is_reproducible():
    graded = _graded_fixture()
    assert dg.aggregate_pooled(graded, min_groups=10, boot=20)["variants"]["blis"]["XI"]["f1"]["reason"] == dg.TOO_FEW_GROUPS
    a = dg.aggregate_pooled(graded, min_groups=1, boot=200)
    assert a == dg.aggregate_pooled(graded, min_groups=1, boot=200)
    b = a["variants"]["blis"]["XIT"]["f1"]
    assert b["lo"] <= b["mean"] <= b["hi"] or b["lo"] - 1e-9 <= b["mean"] <= b["hi"] + 1e-9


# ------------------------------------------------------------------ the mean row follows the rule of its fronts

def _case_with_pairs(key, pairs_by_front):
    def g(front):
        n = pairs_by_front[front]
        return {"points": 4, "measured_front": 1, "predicted_front": 1, "precision": 1.0, "recall": 1.0, "f1": 1.0, "f1_all": 0.4,
                "order": {"correct": n // 2, "eligible": n, "share": (n // 2) / n if n else None}, "distance": 0.0}
    return {"key": key, "group": dg.group_of(key), "points": 4, "variants": {"blis": {f: g(f) for f in FRONTS}}}


def _twelve_groups():
    """Twelve groups; every front has ordered pairs in all of them except XIT, which has them in six only."""
    return [_case_with_pairs(f"m{k}|c|p|w", {"XI": 4, "XT": 4, "IT": 4, "XIT": 4 if k < 6 else 0}) for k in range(12)]


def test_the_mean_row_is_withheld_when_a_front_it_averages_is_withheld_and_shows_the_groups_it_covers():
    for agg in (lambda c: dg.aggregate(c, min_groups=10, boot=50)["variants"]["blis"],
                lambda c: dg.aggregate_pooled(c, min_groups=10, boot=50)["variants"]["blis"]):
        v = agg(_twelve_groups())
        assert v["XIT"]["order"]["reason"] == dg.TOO_FEW_GROUPS and v["XIT"]["order"]["n_groups"] == 6
        assert v["XI"]["order"]["mean"] is not None and v["XI"]["order"]["n_groups"] == 12
        mean = v["mean"]["order"]
        assert mean["mean"] is None and mean["reason"] == dg.TOO_FEW_GROUPS     # no figure over more groups than its fronts have
        assert mean["n_groups"] == 6
        assert v["mean"]["f1"]["n_groups"] == 12 and v["mean"]["f1"]["mean"] is not None   # a grade every front has is shown


def test_the_mean_row_is_shown_when_every_front_is_shown_and_is_the_mean_of_the_four():
    cases = [_case_with_pairs(f"m{k}|c|p|w", {"XI": 4, "XT": 4, "IT": 4, "XIT": 4}) for k in range(12)]
    v = dg.aggregate(cases, min_groups=10, boot=50)["variants"]["blis"]
    assert v["mean"]["order"]["n_groups"] == 12 and v["mean"]["order"]["mean"] == pytest.approx(0.5)


def test_descriptive_order_is_given_where_the_headline_is_withheld_with_its_groups_pairs_and_interval():
    v = dg.descriptive_order(_twelve_groups(), min_groups=10, boot=100)["blis"]
    assert set(v) == {"XIT"}                       # XI, XT and IT have 12 groups: their order is a headline figure
    x = v["XIT"]
    assert (x["n_groups"], x["n_cases"], x["pairs"], x["correct"]) == (6, 6, 24, 12) and x["mean"] == 0.5
    assert x["lo"] <= 0.5 <= x["hi"]


def test_descriptive_order_is_absent_for_a_front_with_no_ordered_pair_and_for_a_variant_with_no_case():
    cases = [_case_with_pairs(f"m{k}|c|p|w", {"XI": 0, "XT": 4, "IT": 0, "XIT": 0}) for k in range(3)]
    d = dg.descriptive_order(cases, boot=20)
    assert set(d) == {"blis"} and set(d["blis"]) == {"XT"} and d["blis"]["XT"]["n_groups"] == 3


# ------------------------------------------------------------------ descriptive F1 and front distance (pooled_descriptive)

def _case_f1_dist(key, f1, dist):
    g = {"points": 4, "measured_front": 2, "predicted_front": 2, "precision": f1, "recall": f1, "f1": f1, "f1_all": 0.4,
         "order": {"correct": 0, "eligible": 0, "share": None}, "distance": dist}
    return {"key": key, "group": dg.group_of(key), "points": 4, "variants": {"blis": {f: dict(g) for f in FRONTS}}}


def test_descriptive_pooled_is_the_mean_over_cases_where_the_headline_is_withheld():
    cases = [_case_f1_dist("a|c|p|w", 1.0, 0.0), _case_f1_dist("a|c|p|v", 0.5, 0.2), _case_f1_dist("b|c|p|w", 0.0, None),
             _case_f1_dist("d|c|p|w", 0.5, 0.4), _case_f1_dist("e|c|p|w", 0.0, 0.2)]
    d = dg.descriptive_pooled(cases, min_groups=10, boot=200)["blis"]["XI"]
    assert d["f1"]["mean"] == pytest.approx(0.4)            # (1.0 + 0.5 + 0.0 + 0.5 + 0.0) / 5: pooled, each case once
    assert (d["f1"]["n_groups"], d["f1"]["n_cases"], d["f1"]["undefined"]) == (4, 5, 0)
    assert d["distance"]["mean"] == pytest.approx(0.2)      # the case with no distance is left out and counted
    assert (d["distance"]["n_groups"], d["distance"]["n_cases"], d["distance"]["undefined"]) == (3, 4, 1)
    assert d["f1"]["lo"] < d["f1"]["hi"] and d["distance"]["lo"] <= d["distance"]["hi"]


def test_a_descriptive_figure_needs_the_minimum_of_groups_so_no_case_or_group_is_shown_alone():
    one_case = [_case_f1_dist("a|c|p|w", 0.9, 0.1)]
    one_group = [_case_f1_dist("a|c|p|w", 0.8, 0.1), _case_f1_dist("a|c|p|v", 0.5, 0.2), _case_f1_dist("a|c|q|w", 0.6, 0.3)]
    two_groups = one_group + [_case_f1_dist("b|c|p|w", 0.4, 0.1)]
    for cases in (one_case, one_group, two_groups):
        assert dg.descriptive_pooled(cases, min_groups=10, boot=50) == {}
        assert dg.descriptive_order(cases, min_groups=10, boot=50) == {}
    three = two_groups + [_case_f1_dist("c|c|p|w", 0.7, 0.2)]
    assert dg.descriptive_pooled(three, min_groups=10, boot=50)["blis"]["XI"]["f1"]["n_groups"] == dg.DESCRIPTIVE_MIN_GROUPS
    paired = [_case_with_pairs(f"m{k}|c|p|w", {"XI": 4, "XT": 4, "IT": 4, "XIT": 4}) for k in range(2)]
    assert dg.descriptive_order(paired, min_groups=10, boot=20) == {}


def test_descriptive_pooled_agrees_with_the_withheld_pooled_figure():
    graded = [dg.grade_case({**case, "key": f"m{i % 3}|chip|fp8|1024x1024"}, eps=DOC["epsilon"])   # three groups
              for i, case in enumerate(CASES.values())]
    assert len({g["group"] for g in graded}) == 3
    shown = dg.aggregate_pooled(graded, min_groups=1, boot=50)["variants"]["blis"]
    desc = dg.descriptive_pooled(graded, min_groups=10, boot=50)["blis"]
    assert desc
    for front, grades in desc.items():
        for name, b in grades.items():
            assert (b["mean"], b["lo"], b["hi"]) == pytest.approx(
                (shown[front][name]["mean"], shown[front][name]["lo"], shown[front][name]["hi"]))   # the same draws


def test_descriptive_pooled_is_absent_at_the_group_minimum_and_reproducible():
    cases = [_case_f1_dist(f"m{k}|c|p|w", 0.8, 0.1) for k in range(12)]
    assert dg.descriptive_pooled(cases, min_groups=10, boot=50) == {}
    few = cases[:4]                                          # 4 groups: above the descriptive minimum, below the headline's
    assert dg.descriptive_pooled(few, min_groups=10, boot=100) == dg.descriptive_pooled(few, min_groups=10, boot=100)
