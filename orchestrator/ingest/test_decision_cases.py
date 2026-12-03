"""Decision cases: a point's decision record, the case rule, superseded measurements, the merge of two lanes and the summary block.

Run: python3 -m pytest orchestrator/ingest/test_decision_cases.py
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import decision_cases as dcs  # noqa: E402

METRICS = {"tput_per_gpu": 900.0, "p90_intvty": 100.0, "p90_ttft": 0.5}


def row(**over):
    r = {"id": "100", "model": "qwen3.5", "hardware": "h100", "precision": "fp8", "framework": "vllm", "isl": 8192, "osl": 1024,
         "conc": 16, "image": "vllm/vllm-openai:v0.21.0", "spec_method": "none", "offload_mode": "off", "disagg": False,
         "is_multinode": False, "decode_tp": 4, "decode_ep": 1, "decode_dp_attention": False, "decode_num_workers": 0,
         "prefill_tp": 4, "prefill_ep": 1, "prefill_dp_attention": False, "prefill_num_workers": 0,
         "num_prefill_gpu": 4, "num_decode_gpu": 4}
    r.update(over)
    return r


def result(x=2000.0, interactivity=200.0, ttft_ms=300.0, scope="cluster", itl_ms=0.0):
    """A replay Result's figures: itl_p90_ms is the client's chunk gap, 0 for most points; interactivity_p90 is the figure used."""
    f = lambda v: {"value": v, "samples": 10, "scope": scope}  # noqa: E731
    return {"metrics": {"total_tokens_per_second_per_gpu": f(x), "interactivity_p90": f(interactivity),
                        "itl_p90_ms": f(itl_ms), "ttft_p90_ms": f(ttft_ms)}}


def record(**over):
    return dcs.decision_of(row(**over), METRICS, result(), date="2026-06-01")


# ---------------------------------------------------------------------------------------- the configuration key

def test_the_key_ignores_the_image_and_the_concurrency_and_separates_tensor_parallel_widths():
    base = dcs.configuration_key(row())
    assert dcs.configuration_key(row(image="vllm/vllm-openai:v0.25.1", conc=512, id="9")) == base
    assert dcs.configuration_key(row(decode_tp=8)) != base
    assert base == "vllm|tp4ep1"


def test_the_key_names_expert_parallel_attention_spec_method_offload_and_multinode_runs():
    assert dcs.configuration_key(row(decode_tp=8, decode_ep=8, decode_dp_attention=True)) == "vllm|tp8ep8dpa"
    assert dcs.configuration_key(row(spec_method="mtp")) == "vllm|tp4ep1|mtp"
    assert dcs.configuration_key(row(offload_mode="cpu")) == "vllm|tp4ep1|offload"
    assert dcs.configuration_key(row(is_multinode=True, num_decode_gpu=16)) == "vllm|tp4ep1/16gpu"
    assert dcs.configuration_key(row(spec_method=None, offload_mode=None)) == "vllm|tp4ep1"


def test_a_disaggregated_key_names_both_pools_and_their_workers():
    k = dcs.configuration_key(row(disagg=True, prefill_tp=8, prefill_ep=1, prefill_num_workers=2, decode_tp=8, decode_ep=8,
                                  decode_dp_attention=True, decode_num_workers=1))
    assert k == "vllm|PD[2xP:tp8ep1+1xD:tp8ep8dpa]"
    other = dcs.configuration_key(row(disagg=True, prefill_tp=8, prefill_ep=1, prefill_num_workers=1, decode_tp=8, decode_ep=8,
                                      decode_dp_attention=True, decode_num_workers=1))
    assert other != k


def test_a_row_that_states_no_parallelism_has_no_key():
    with pytest.raises(ValueError):
        dcs.configuration_key(row(decode_tp=None))


# -------------------------------------------------------------------------------------------------- the record

def test_the_record_holds_the_measured_means_and_the_three_figures_blis_front_reads():
    rec = record()
    assert rec["case"] == "qwen3.5|h100|fp8|8192x1024" and rec["config"] == "vllm|tp4ep1" and rec["conc"] == 16
    assert rec["measured"] == {"x": 900.0, "i": 100.0, "t": 0.5}
    assert rec["predicted"] == {"x": 2000.0, "i": 200.0, "t": 0.3}       # interactivity_p90, ttft_p90_ms / 1000


def test_a_chunk_gap_of_zero_does_not_hide_the_prediction_and_a_missing_interactivity_does():
    doc = result(itl_ms=0.0)
    assert dcs.predicted_of(doc)["i"] == 200.0                           # itl_p90_ms is not read
    del doc["metrics"]["interactivity_p90"]
    assert dcs.predicted_of(doc) is None


def test_the_record_carries_the_date_and_row_id():
    rec = record()
    assert (rec["date"], rec["row_id"]) == ("2026-06-01", 100)


def test_the_record_takes_the_latest_row_id_of_the_unit():
    assert dcs.decision_of(row(), METRICS, result(), date="d", records=["7", "300", "12"])["row_id"] == 300


@pytest.mark.parametrize("metric", ["tput_per_gpu", "p90_intvty", "p90_ttft"])
def test_a_row_without_one_of_the_three_figures_has_a_named_exclusion_not_a_record(metric):
    m = {k: v for k, v in METRICS.items() if k != metric}
    assert dcs.decision_of(row(), m, result(), date="d") == {"excluded": f"row_lacks_{metric}"}
    assert dcs.decision_of(row(), {**METRICS, metric: 0.0}, result(), date="d") == {"excluded": f"row_lacks_{metric}"}


def test_a_result_without_a_cluster_figure_leaves_the_prediction_open():
    assert dcs.decision_of(row(), METRICS, result(scope="replica"), date="d")["predicted"] is None
    assert dcs.decision_of(row(), METRICS, None, date="d")["predicted"] is None
    assert dcs.decision_of(row(), METRICS, {"metrics": {}}, date="d")["predicted"] is None


def test_the_record_validator_accepts_a_record_and_an_exclusion_and_refuses_the_rest():
    assert dcs.record_problems(record()) == []
    assert dcs.record_problems({"excluded": "row_lacks_p90_ttft"}) == []
    bad = record()
    for mutate in (lambda r: r.update(conc=0), lambda r: r["measured"].update(t=-1), lambda r: r.update(case="a|b"),
                   lambda r: r.update(predicted={"x": 1}), lambda r: r.pop("date"), lambda r: r.update(config="")):
        r = json.loads(json.dumps(bad))
        mutate(r)
        assert dcs.record_problems(r), r
    assert dcs.record_problems({"excluded": ""}) and dcs.record_problems("x")


# ------------------------------------------------------------------------------------------ cases and counts

def facets_of(specs, **common):
    """facets.json of points given as (config tp, conc, date, row id, x) tuples, each a one-point unit named by its arguments."""
    out = {}
    for tp, conc, date, rid, x in specs:
        pid = f"u-{tp}-{conc}-{date}-{rid}"
        rec = dcs.decision_of(row(decode_tp=tp, conc=conc, id=str(rid), **common), {**METRICS, "tput_per_gpu": x},
                              result(), date=date)
        out[pid] = {"identity": {"benchmark_type": "single_turn"}, "workload": "8192:1024", "decision": rec}
    return out


GRID = [(tp, c, "2026-06-01", 1, 100.0 + tp + c) for tp in (2, 4, 8) for c in (4, 16, 64)]


def test_three_configurations_at_three_concurrencies_are_a_case_and_two_are_not():
    cases, counts = dcs.select(dcs.collect(facets_of(GRID)))
    assert [c["key"] for c in cases] == ["qwen3.5|h100|fp8|8192x1024"] and len(cases[0]["points"]) == 9
    assert counts["cases"] == 1 and counts["groups"] == 1 and counts["points"] == 9 and counts["excluded"] == {}
    two = [g for g in GRID if g[0] != 8]
    cases, counts = dcs.select(dcs.collect(facets_of(two)))
    assert cases == [] and counts["points"] == 0
    assert counts["excluded"] == {dcs.THIN_CASE: 6}


def test_a_configuration_at_two_concurrencies_is_left_out_of_its_case_and_counted():
    grid = GRID + [(16, 4, "2026-06-01", 1, 50.0), (16, 16, "2026-06-01", 1, 60.0)]
    cases, counts = dcs.select(dcs.collect(facets_of(grid)))
    assert len(cases) == 1 and {p["config"] for p in cases[0]["points"]} == {"vllm|tp2ep1", "vllm|tp4ep1", "vllm|tp8ep1"}
    assert counts["excluded"] == {dcs.THIN_CONFIGURATION: 2}
    assert counts["scored"] == counts["points"] + sum(counts["excluded"].values()) == 11


def test_points_of_two_workloads_are_two_cases_and_the_groups_are_model_and_chip():
    other = facets_of(GRID, osl=2048)
    f = {**facets_of(GRID), **{k + "-b": v for k, v in other.items()}}
    cases, counts = dcs.select(dcs.collect(f))
    assert [c["key"] for c in cases] == ["qwen3.5|h100|fp8|8192x1024", "qwen3.5|h100|fp8|8192x2048"]
    assert counts["cases"] == 2 and counts["groups"] == 1


def test_a_later_measurement_of_the_same_case_configuration_and_concurrency_supersedes_an_earlier_one():
    older = (4, 16, "2026-06-01", 5, 111.0)
    newer_date = (4, 16, "2026-06-09", 2, 222.0)
    same_day_bigger_row = (4, 16, "2026-06-09", 9, 333.0)
    doc = dcs.collect(facets_of(GRID[:4] + GRID[5:] + [older, newer_date, same_day_bigger_row]))
    cases, counts = dcs.select(doc)
    kept = [p for p in cases[0]["points"] if (p["config"], p["conc"]) == ("vllm|tp4ep1", 16)]
    assert [p["measured"]["x"] for p in kept] == [333.0]            # later date, then the larger row id
    assert counts["excluded"] == {dcs.SUPERSEDED: 2}
    assert counts["scored"] == 11 and counts["points"] == 9


def test_a_superseded_measurement_does_not_enter_the_case_whatever_the_order_of_the_facets():
    a = facets_of([(4, 16, "2026-06-09", 2, 222.0), (4, 16, "2026-06-01", 5, 111.0)])
    b = dict(reversed(list(a.items())))
    assert dcs.collect(a)["groups"] == dcs.collect(b)["groups"]


def test_a_point_with_no_record_an_agentic_point_and_an_excluded_one_are_each_counted_under_a_reason():
    f = facets_of(GRID)
    f["agentic"] = {"identity": {"benchmark_type": "agentic_traces"}, "workload": "agentx"}
    f["old"] = {"identity": {"benchmark_type": "single_turn"}, "workload": "8192:1024"}
    f["no-p90"] = {"identity": {"benchmark_type": "single_turn"}, "workload": "8192:1024",
                   "decision": {"excluded": "row_lacks_p90_ttft"}}
    _, counts = dcs.select(dcs.collect(f))
    assert counts["excluded"] == {dcs.AGENTIC: 1, dcs.NO_RECORD: 1, "row_lacks_p90_ttft": 1}
    assert counts["scored"] == 12 and counts["points"] == 9


def test_a_point_not_graded_g1_to_g4_is_counted_and_not_in_a_case():
    f = facets_of(GRID)
    grades = {k: "G2" for k in f}
    grades[next(iter(f))] = "G5"
    cases, counts = dcs.select(dcs.collect(f, grades))
    assert counts["excluded"][dcs.NOT_GRADED] == 1
    assert cases == []


# ------------------------------------------------------------------------------------------------ two lanes

def staged(doc, key):
    doc["groups"][key]["stage"] = {"on_front": {"XI": []}, "p": {"XI": []}}
    doc["artifact"] = {"dir": "d", "training_data_hash": "h", "role_counts": {}, "writer_commit": "c", "features": 1}
    return doc


def test_merging_two_lanes_keeps_each_lanes_cases_and_adds_the_counts():
    a = dcs.collect(facets_of(GRID))
    b = dcs.collect({k + "-dump": v for k, v in facets_of(GRID, hardware="h200").items()})
    m = dcs.merge(a, b)
    assert sorted(m["groups"]) == ["qwen3.5|h100|fp8|8192x1024", "qwen3.5|h200|fp8|8192x1024"]
    assert m["scored"] == 18 and dcs.select(m)[1]["cases"] == 2


def test_a_case_that_is_in_both_lanes_is_one_case_without_a_stage_and_may_be_made_by_the_two():
    a = dcs.collect(facets_of([g for g in GRID if g[0] != 8]))
    b = dcs.collect({k + "-dump": v for k, v in facets_of([g for g in GRID if g[0] == 8]).items()})
    assert dcs.select(a)[0] == [] and dcs.select(b)[0] == []
    key = "qwen3.5|h100|fp8|8192x1024"
    m = dcs.merge(staged(a, key), staged(b, key))
    cases, _ = dcs.select(m)
    assert len(cases) == 1 and len(cases[0]["points"]) == 9 and cases[0]["stage"] is None


def test_a_later_measurement_in_the_other_lane_supersedes_across_lanes():
    a = dcs.collect(facets_of(GRID))
    b = dcs.collect({"x-dump": facets_of([(4, 16, "2026-07-01", 1, 999.0)])["u-4-16-2026-07-01-1"]})
    m = dcs.merge(a, b)
    cases, counts = dcs.select(m)
    assert [p["measured"]["x"] for p in cases[0]["points"] if (p["config"], p["conc"]) == ("vllm|tp4ep1", 16)] == [999.0]
    assert counts["excluded"] == {dcs.SUPERSEDED: 1}


def test_two_lanes_with_different_artifacts_or_epsilons_are_refused():
    key = "qwen3.5|h100|fp8|8192x1024"
    a, b = staged(dcs.collect(facets_of(GRID)), key), staged(dcs.collect(facets_of(GRID, hardware="h200")), "qwen3.5|h200|fp8|8192x1024")
    b["artifact"] = {**b["artifact"], "training_data_hash": "other"}
    with pytest.raises(dcs.DecisionCasesError):
        dcs.merge(a, b)
    with pytest.raises(dcs.DecisionCasesError):
        dcs.merge(dcs.collect(facets_of(GRID)), dcs.collect(facets_of(GRID), epsilon=0.1))


def test_reconcile_counts_a_scored_point_the_document_does_not_account_for():
    f = facets_of(GRID)
    doc = dcs.collect(f)
    f["rebuilt-from-a-summary"] = {"identity": {"benchmark_type": "single_turn"}}
    out = dcs.reconcile(doc, f)
    assert out["scored"] == 10 and out["excluded"] == {dcs.NO_RECORD: 1}
    gone = dcs.reconcile(doc, dict(list(f.items())[:8]))        # a point left the window: it is not counted, its case is thinner
    assert sum(len(g["points"]) for g in gone["groups"].values()) == 8


# --------------------------------------------------------------------------------------------- the summary block

def many_groups(n):
    f = {}
    for g in range(n):
        for k, v in facets_of(GRID, model=f"m{g}").items():
            f[f"{k}-{g}"] = v
    return f


def test_the_summary_block_holds_aggregates_counts_and_the_cases_for_the_figure_and_no_unit_id():
    doc = dcs.collect(many_groups(12))
    block = dcs.summary_block(doc, boot=200)
    assert block["schema"] == 1 and block["epsilon"] == 0.05 and block["artifact"] is None
    assert block["case_rule"] == {"min_configs": 3, "min_concurrencies": 3}
    c = block["counts"]
    assert (c["scored"], c["points"], c["cases"], c["groups"]) == (108, 108, 12, 12) and c["excluded"] == {}
    f1 = block["variants"]["blis"]["XI"]["f1"]
    assert f1["n_groups"] == 12 and f1["approximate"] is True and f1["lo"] <= f1["mean"] <= f1["hi"]
    assert "stage" not in block["variants"]               # no case was staged
    text = json.dumps(block)
    assert not any(p["name"] in text for g in doc["groups"].values() for p in g["points"])      # no unit id is published
    assert len(block["cases"]) == 12 and sum(len(k["points"]) for k in block["cases"]) == 108   # the cases are, for the figure
    assert set(block["pooled"]["blis"]) == {"XI", "XT", "IT", "XIT", "mean"}


def test_a_figure_over_fewer_groups_than_the_minimum_is_withheld_with_its_counts():
    block = dcs.summary_block(dcs.collect(many_groups(3)), boot=50)
    f1 = block["variants"]["blis"]["XI"]["f1"]
    assert f1["mean"] is None and f1["reason"] == "too few groups" and f1["n_groups"] == 3 and f1["n_cases"] == 3


def test_a_staged_case_gives_the_stage_variant_and_the_artifact_is_published():
    doc = dcs.collect(many_groups(10))
    names = {p["name"]: p for g in doc["groups"].values() for p in g["points"]}
    for key, g in doc["groups"].items():
        g["stage"] = {"on_front": {f: [p["name"] for p in g["points"][:2]] for f in ("XI", "XT", "IT", "XIT")},
                      "p": {f: [] for f in ("XI", "XT", "IT", "XIT")}}
    doc["artifact"] = {"dir": "the shipped artifact", "training_data_hash": "sha256:ab", "role_counts": {"fit": 5},
                       "writer_commit": "c0", "features": 29}
    block = dcs.summary_block(doc, boot=50)
    assert block["counts"]["stage_cases"] == 10 and block["artifact"]["training_data_hash"] == "sha256:ab"
    assert set(block["variants"]) == {"blis", "stage"} and block["variants"]["stage"]["XIT"]["f1"]["n_cases"] == 10
    assert len(names) == 90


def test_the_document_validator_refuses_a_malformed_document():
    doc = dcs.collect(facets_of(GRID))
    assert dcs.document_problems(doc) == []
    bad = json.loads(json.dumps(doc))
    bad["groups"]["qwen3.5|h100|fp8|8192x1024"]["points"][0]["conc"] = "x"
    assert dcs.document_problems(bad)
    assert dcs.document_problems({**doc, "schema": 2}) and dcs.document_problems([])


def test_a_case_view_names_front_members_by_position_and_agrees_with_the_grades():
    import decision_grades as dg
    doc = dcs.collect(many_groups(1))
    (case,), _ = dcs.select(doc)[0], None
    view = dcs.case_view(case, dg.grade_case(case, eps=0.05))
    g = dg.grade_case(case, eps=0.05)
    pts = sorted(case["points"], key=lambda p: p["name"])
    for f in dg.FRONTS:
        assert [pts[i]["name"] for i in view["fronts"][f]["measured"]] == g["variants"]["blis"][f]["measured_names"]
        assert [pts[i]["name"] for i in view["fronts"][f]["blis"]] == g["variants"]["blis"][f]["predicted_names"]
        assert view["grades"]["blis"][f]["f1"] == g["variants"]["blis"][f]["f1"]
    assert [(p["config"], p["conc"]) for p in view["points"]] == [(p["config"], p["conc"]) for p in pts]


# ------------------------------------------------------------------------------------------ the median grade (inference-sim#2777)

# Rows carry both statistics; the figures of the two are far apart, so a record that read the wrong one is plain.
BOTH = {"tput_per_gpu": 900.0, "p90_intvty": 100.0, "p90_ttft": 0.5, "median_intvty": 40.0, "median_ttft": 0.1}


def result_both(**kw):
    doc = result(**kw)
    doc["metrics"].update({"interactivity_p50": {"value": 55.0, "samples": 4, "scope": "cluster"},
                           "ttft_p50_ms": {"value": 80.0, "samples": 4, "scope": "cluster"}})
    return doc


def test_the_median_record_reads_median_fields_only_and_the_p90_record_reads_no_median():
    """Plants P90 values that would show at once: the median record is made of the row's median_intvty and median_ttft and the Result's
    interactivity_p50 and ttft_p50_ms, and never of a P90 figure; the P90 record is the same with the medians planted."""
    med = dcs.decision_of(row(), BOTH, result_both(), date="d", statistic="median")
    assert med["measured"] == {"x": 900.0, "i": 40.0, "t": 0.1}
    assert med["predicted"] == {"x": 2000.0, "i": 55.0, "t": 0.08}
    p90 = dcs.decision_of(row(), BOTH, result_both(), date="d")
    assert p90["measured"] == {"x": 900.0, "i": 100.0, "t": 0.5}
    assert p90["predicted"] == {"x": 2000.0, "i": 200.0, "t": 0.3}
    # a row with P90 and no median has no median record (it is not a case of the median grade), and the reverse
    no_median = {k: v for k, v in BOTH.items() if not k.startswith("median")}
    assert dcs.decision_of(row(), no_median, result_both(), date="d", statistic="median") == {"excluded": "row_lacks_median_intvty"}
    no_p90 = {k: v for k, v in BOTH.items() if not k.startswith("p90")}
    assert dcs.decision_of(row(), no_p90, result_both(), date="d") == {"excluded": "row_lacks_p90_intvty"}
    # a Result with no median figure leaves the median prediction open and does not fall back to the P90
    doc = result_both()
    del doc["metrics"]["interactivity_p50"]
    assert dcs.decision_of(row(), BOTH, doc, date="d", statistic="median")["predicted"] is None


def both_facets(specs):
    out = {}
    for tp, conc, date, rid, x in specs:
        pid = f"u-{tp}-{conc}-{date}-{rid}"
        kw = dict(decode_tp=tp, conc=conc, id=str(rid))
        out[pid] = {"identity": {"benchmark_type": "single_turn"}, "workload": "8192:1024",
                    "decision": dcs.decision_of(row(**kw), {**BOTH, "tput_per_gpu": x}, result_both(), date=date),
                    "decision_median": dcs.decision_of(row(**kw), {**BOTH, "tput_per_gpu": x}, result_both(), date=date, statistic="median")}
    return out


def test_the_p90_document_is_byte_identical_with_and_without_the_median_records():
    from contract import canonical_dumps
    with_median = both_facets(GRID)
    without = {k: {kk: vv for kk, vv in f.items() if kk != "decision_median"} for k, f in with_median.items()}
    a, b = dcs.collect(with_median), dcs.collect(without)
    assert canonical_dumps(a) == canonical_dumps(b)
    assert "statistic" not in a
    ja = dcs.summary_block(a, boot=50)
    assert "statistic" not in ja and canonical_dumps(ja) == canonical_dumps(dcs.summary_block(b, boot=50))


def test_the_median_document_is_labelled_has_no_stage_and_is_never_merged_with_a_p90_one():
    med = dcs.collect(both_facets(GRID), statistic="median")
    assert med["statistic"] == "median" and dcs.document_problems(med) == []
    cases, counts = dcs.select(med)
    assert counts["cases"] == 1 and all(c["stage"] is None for c in cases)
    block = dcs.summary_block(med, boot=50)
    assert block["statistic"] == "median" and set(block["variants"]) == {"blis"}          # BLIS alone: no stage is fitted on medians
    # the grades are computed on the median fields: the measured points of the case are the medians
    assert {p["measured"]["i"] for p in cases[0]["points"]} == {40.0}
    with pytest.raises(dcs.DecisionCasesError, match="never merged"):
        dcs.merge(med, dcs.collect(both_facets(GRID)))
    assert dcs.document_problems({**med, "statistic": "p99"})


def test_a_row_with_a_median_and_no_p90_forms_a_median_case_only():
    """The point of the second grade: 24,434 of InferenceX's 34,247 rows have no P90."""
    facets = {}
    for tp in (2, 4, 8):
        for conc in (4, 16, 64):
            pid = f"m-{tp}-{conc}"
            m = {"tput_per_gpu": 100.0 + tp + conc, "median_intvty": 40.0, "median_ttft": 0.1}
            facets[pid] = {"identity": {"benchmark_type": "single_turn"}, "workload": "8192:1024",
                           "decision": dcs.decision_of(row(decode_tp=tp, conc=conc, id=pid), m, result_both(), date="d"),
                           "decision_median": dcs.decision_of(row(decode_tp=tp, conc=conc, id=pid), m, result_both(), date="d", statistic="median")}
    assert dcs.select(dcs.collect(facets))[1]["cases"] == 0
    assert dcs.select(dcs.collect(facets, statistic="median"))[1]["cases"] == 1
