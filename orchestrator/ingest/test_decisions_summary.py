"""The decisions block of the summary: built from decision_cases.json, absent without it, valid against schemas/summary.v5.json;
the contract's own checks of a decision record; the version bump and the frozen older versions.

Run: python3 -m pytest orchestrator/ingest/test_decisions_summary.py
"""
import json
import shutil
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent))
import build_summary_v2 as b2  # noqa: E402
import cli  # noqa: E402
import contract as c  # noqa: E402
import decision_cases as dcs  # noqa: E402
import validate_summary_v2 as vs2  # noqa: E402
from test_decision_cases import METRICS, result, row  # noqa: E402

REPO = HERE.parent.parent
FIXTURE = HERE / "testdata" / "contract" / "run-a"
STAMP = "2026-10-23T00:00:00Z"


def contract_copy(tmp_path, name="c") -> Path:
    d = tmp_path / name
    shutil.copytree(FIXTURE, d)
    return d


def cases_doc(contract_dir: Path, **row_over) -> dict:
    """A decision_cases document over the contract's own units: 3 configurations at 3 concurrencies from its nine points."""
    pids = sorted(json.loads((contract_dir / c.FACETS_JSON).read_text()))
    facets = {}
    for k, pid in enumerate(pids):
        rec = dcs.decision_of(row(decode_tp=(2, 4, 8)[k // 3], conc=(4, 16, 64)[k % 3], **row_over), {**METRICS, "tput_per_gpu": 100.0 + 7 * k},
                              result(x=100.0 + 5 * k), date="2026-06-01")
        facets[pid] = {"identity": {"benchmark_type": "single_turn"}, "decision": rec}
    return dcs.collect(facets)


def with_decisions(tmp_path, name="c", **row_over) -> Path:
    d = contract_copy(tmp_path, name)
    (d / dcs.FILE).write_text(c.canonical_dumps(cases_doc(d, **row_over)) + "\n")
    facets = json.loads((d / c.FACETS_JSON).read_text())
    for f in facets.values():                       # the stamp dump_lane.add_lane gives the API lane's points
        f["source_revision"] = "api/2026-10-23T00:00:00Z"
    (d / c.FACETS_JSON).write_text(c.canonical_dumps(facets) + "\n")
    return d


def test_the_summary_is_the_current_version_and_has_no_decisions_without_decision_cases_json(tmp_path):
    doc = b2.build(contract_copy(tmp_path), generated_at=STAMP, evaluator_commit="test")
    assert doc["schema_version"] == b2.SCHEMA_VERSION and "decisions" not in doc
    assert vs2.problems(doc) == []


def test_the_summary_carries_the_decisions_block_when_the_contract_holds_the_cases(tmp_path):
    d = with_decisions(tmp_path)
    assert c.validate_dir(d) == []
    doc = b2.build(d, generated_at=STAMP, evaluator_commit="test")
    dec = doc["decisions"]
    assert dec["epsilon"] == 0.05 and dec["min_groups"] == 10 and dec["case_rule"] == {"min_configs": 3, "min_concurrencies": 3}
    n = doc["coverage"]["graded"]
    assert dec["counts"]["scored"] == n and dec["counts"]["points"] == 9 and dec["counts"]["cases"] == 1
    assert dec["counts"]["points"] + sum(dec["counts"]["excluded"].values()) == n
    f1 = dec["variants"]["blis"]["XIT"]["f1"]
    assert f1["mean"] is None and f1["reason"] == "too few groups" and f1["n_groups"] == 1      # one group: withheld
    assert vs2.problems(doc) == []


def test_a_one_group_block_publishes_no_descriptive_f1_or_distance(tmp_path):
    doc = b2.build(with_decisions(tmp_path), generated_at=STAMP, evaluator_commit="test")
    dec = doc["decisions"]
    assert dec["counts"]["groups"] == 1 and dec["pooled"]["blis"]["XIT"]["f1"]["reason"] == "too few groups"
    assert dec["pooled_descriptive"] == {}          # one group, one case: its interval would have no width and be the case's grade
    assert vs2.problems(doc) == []


def _descriptive(n_groups):
    return {"mean": 0.6, "lo": 0.5, "hi": 0.7, "n_groups": n_groups, "n_cases": n_groups + 1, "undefined": 0}


def test_the_validator_accepts_a_descriptive_figure_at_the_minimum_and_refuses_one_below_it_or_beside_a_headline(tmp_path):
    doc = b2.build(with_decisions(tmp_path), generated_at=STAMP, evaluator_commit="test")
    pd = doc["decisions"]["pooled_descriptive"]
    pd["blis"] = {"XIT": {"f1": _descriptive(3)}}
    assert vs2.problems(doc) == []
    pd["blis"]["XIT"]["f1"]["n_groups"] = 10
    assert any("which is a headline figure" in p for p in vs2.problems(doc))
    pd["blis"]["XIT"]["f1"]["n_groups"] = 1
    assert vs2.problems(doc)                                    # the schema's minimum, and the validator's own message
    pd["blis"]["XIT"]["f1"]["n_groups"] = 3
    shown = doc["decisions"]["pooled"]["blis"]["XIT"]["f1"]
    shown.update(mean=0.5, lo=0.4, hi=0.6, n_groups=12, n_cases=12)
    del shown["reason"]
    assert any("beside a headline figure" in p for p in vs2.problems(doc))


def test_no_unit_id_is_published_in_the_block(tmp_path):
    d = with_decisions(tmp_path)
    text = json.dumps(b2.build(d, generated_at=STAMP, evaluator_commit="test")["decisions"])
    for pid in json.loads((d / c.FACETS_JSON).read_text()):
        assert pid not in text and pid[:12] not in text


def figures(doc):
    b = doc["decisions"]["variants"]["blis"]["XI"]["f1"]
    b.update(mean=0.5, lo=0.4, hi=0.6, n_groups=12, n_cases=12, approximate=True)
    del b["reason"]
    return b


def test_a_summary_with_a_withheld_figure_made_a_figure_validates_and_a_bad_interval_does_not(tmp_path):
    doc = b2.build(with_decisions(tmp_path), generated_at=STAMP, evaluator_commit="test")
    b = figures(doc)
    assert vs2.problems(doc) == []
    b["lo"], b["hi"] = 0.7, 0.9                                  # the mean outside its interval
    assert any("outside its interval" in p for p in vs2.problems(doc))
    b.update(lo=0.4, hi=1.3)                                     # a share above 1
    assert any("share outside" in p for p in vs2.problems(doc))
    b.update(hi=0.6, approximate=False)                          # 12 groups are approximate
    assert any("approximate" in p for p in vs2.problems(doc))
    b.update(approximate=True, n_groups=4)                       # a figure over fewer groups than the minimum
    assert any("minimum" in p for p in vs2.problems(doc))


@pytest.mark.parametrize("mutate", [
    lambda d: d["variants"]["blis"]["XI"]["f1"].pop("lo"),
    lambda d: d["variants"]["blis"]["XI"].pop("distance"),
    lambda d: d["variants"]["blis"].update(extra={}),
    lambda d: d.update(extra=1),
    lambda d: d["counts"].pop("excluded"),
    lambda d: d.update(epsilon=0),
    lambda d: d["variants"]["blis"]["XI"]["f1"].update(reason="other"),
    lambda d: d.update(artifact={"dir": "x"}),
])
def test_the_schema_refuses_a_malformed_decisions_block(tmp_path, mutate):
    doc = b2.build(with_decisions(tmp_path), generated_at=STAMP, evaluator_commit="test")
    mutate(doc["decisions"])
    assert vs2.problems(doc)


def test_the_counts_must_nest_and_sum(tmp_path):
    doc = b2.build(with_decisions(tmp_path), generated_at=STAMP, evaluator_commit="test")
    doc["decisions"]["counts"]["points"] += 1
    assert any("do not" in p for p in vs2.problems(doc))


# ---------------------------------------------------------------------------------------------- the contract

def facet_decision(tmp_path, mutate=None, name="f"):
    d = contract_copy(tmp_path, name)
    facets = json.loads((d / c.FACETS_JSON).read_text())
    pid, f = next((p, f) for p, f in sorted(facets.items()) if f["identity"]["benchmark_type"] == "single_turn")
    ident = f["identity"]
    rec = dcs.decision_of(row(conc=ident["conc"]), METRICS, result(), date=ident["measured_date"])
    if mutate:
        mutate(rec)
    f["decision"] = rec
    (d / c.FACETS_JSON).write_text(c.canonical_dumps(facets) + "\n")
    return d


def test_the_contract_validator_accepts_facets_with_a_decision_record_or_an_exclusion(tmp_path):
    assert c.validate_dir(facet_decision(tmp_path)) == []
    d = facet_decision(tmp_path, name="g")
    facets = json.loads((d / c.FACETS_JSON).read_text())
    for f in facets.values():
        f["decision"] = {"excluded": "row_lacks_p90_ttft"}
    (d / c.FACETS_JSON).write_text(c.canonical_dumps(facets) + "\n")
    assert c.validate_dir(d) == []


@pytest.mark.parametrize("mutate", [lambda r: r["measured"].update(t=0), lambda r: r.update(conc=-1), lambda r: r.pop("config"),
                                    lambda r: r.update(case="x"), lambda r: r.update(predicted=[1, 2, 3]),
                                    lambda r: r.update(conc=999)])        # the last: not the point's own concurrency
def test_the_contract_validator_refuses_a_malformed_decision_record(tmp_path, mutate):
    problems = c.validate_dir(facet_decision(tmp_path, mutate))
    assert problems and all("decision" in p for p in problems)


def test_the_contract_validator_refuses_a_malformed_decision_cases_file(tmp_path):
    d = with_decisions(tmp_path)
    doc = json.loads((d / dcs.FILE).read_text())
    next(iter(doc["groups"].values()))["points"][0]["measured"]["x"] = -5
    (d / dcs.FILE).write_text(json.dumps(doc))
    assert any(dcs.FILE in p for p in c.validate_dir(d))
    (d / dcs.FILE).write_text("{")
    assert any(dcs.FILE in p for p in c.validate_dir(d))


# ------------------------------------------------------------------------ the version and the frozen older ones

def test_older_summaries_still_validate_and_a_prior_of_another_version_is_never_merged_into_the_current_one():
    for name in ("render-fixture.v3.summary.json", "render-fixture.v3b.summary.json", "render-fixture.v2.summary.json"):
        assert vs2.problems(json.loads((REPO / "web" / "testdata" / name).read_text())) == [], name
    v3 = json.loads((REPO / "web" / "testdata" / "render-fixture.v3.summary.json").read_text())
    assert cli.mergeable(v3, b2.SCHEMA_VERSION) is False
    # A prior tagged exactly the current version merges; one tagged an older version (5) does not
    # -- mergeable() is a strict version match, by design (COV-8): a version mismatch always
    # rescores the whole window.
    assert cli.mergeable({**v3, "schema_version": b2.SCHEMA_VERSION}, b2.SCHEMA_VERSION) is True
    assert cli.mergeable({**v3, "schema_version": 5}, b2.SCHEMA_VERSION) is False


def test_the_frozen_schemas_keep_their_versions_and_v5_adds_only_decisions():
    load = lambda n: json.loads((REPO / "schemas" / n).read_text())  # noqa: E731
    v3, v4, v5 = load("summary.v3.json"), load("summary.v4.json"), load("summary.v5.json")
    assert v3["properties"]["schema_version"] == {"const": 3} and v4["properties"]["schema_version"] == {"const": 4}
    assert v5["properties"]["schema_version"] == {"const": 5}
    assert set(v5["properties"]) - set(v3["properties"]) == {"decisions"}
    assert set(v3["properties"]) - set(v5["properties"]) == set()
    assert "decisions" not in v3["properties"] and "decisions" not in v4["properties"]
    assert v5["required"] == v3["required"]               # the key stays optional


def test_v6_keeps_a_points_deprecated_estimate_figure_optional_beside_v5():
    load = lambda n: json.loads((REPO / "schemas" / n).read_text())  # noqa: E731
    v5, v6 = load("summary.v5.json"), load("summary.v6.json")
    assert v6["properties"]["schema_version"] == {"const": 6}
    # Only the point node differs; every other top-level property is unchanged from v5.
    assert set(v6["properties"]) == set(v5["properties"])
    point5 = v5["definitions"]["pointNode"]["properties"]
    point6 = v6["definitions"]["pointNode"]["properties"]
    # blis estimate was removed (inference-sim#3026) so the builder no longer writes these, but v6 keeps them accepted (and
    # optional) so already-published v6 snapshots still validate.
    assert set(point6) - set(point5) == {"estimate", "estimate_error_pct", "estimate_shape", "estimate_shape_reason"}
    assert v6["definitions"]["pointNode"]["required"] == v5["definitions"]["pointNode"]["required"]  # both stay optional
    # The decisions block gains only the optional pooled_descriptive (descriptive F1 and front distance).
    d5, d6 = v5["definitions"]["decisions"], v6["definitions"]["decisions"]
    assert set(d6["properties"]) - set(d5["properties"]) == {"pooled_descriptive"}
    assert d6["required"] == d5["required"]


def test_the_night_validator_reads_a_v5_summary_and_names_a_summary_of_another_version(tmp_path):
    sys.path.insert(0, str(HERE.parent / "nightly"))
    import validate_view as vv
    doc = b2.build(with_decisions(tmp_path), generated_at=STAMP, evaluator_commit="test")
    view = tmp_path / "view"
    (view / "latest").mkdir(parents=True)
    (view / "index.json").write_text("{}")
    (view / "latest" / "backlog.json").write_text(json.dumps(b2.backlog_of(doc)))

    def problems(d):
        (view / "latest" / "summary.json").write_text(b2.dumps(d))
        return [p for p in vv.problems(view) if "publishes no coverage" in p]
    assert problems(doc) == []
    assert problems({**doc, "schema_version": 4}) != []


# ----------------------------------------------------------------------------------------------------- a merge

def subset(tmp_path, ids, name="delta") -> Path:
    sys.path.insert(0, str(HERE.parent))
    import test_build_summary_v2 as t
    d = tmp_path / name
    t._subset_contract(FIXTURE, d, ids)
    return d


def test_a_merged_night_takes_its_decision_cases_from_the_delta_and_leaves_the_key_out_without_any(tmp_path):
    full = b2.build(contract_copy(tmp_path), generated_at=STAMP, evaluator_commit="test")
    ids = {p["point_id"] for _, _, _, _, p in b2.iter_scored(full)}
    window = ids | {n["point_id"] for n in full["not_scored"]}
    delta_ids = sorted(ids)[:3]
    delta = subset(tmp_path, delta_ids)
    bare = b2.build_merged(full, delta, window, generated_at=STAMP, evaluator_commit="test", work=tmp_path / "w1")
    assert "decisions" not in bare
    doc = cases_doc(contract_copy(tmp_path, "src"))
    for g in doc["groups"].values():
        g["points"] = [p for p in g["points"] if p["name"] in delta_ids]
    (delta / dcs.FILE).write_text(c.canonical_dumps(doc) + "\n")
    merged = b2.build_merged(full, delta, window, generated_at=STAMP, evaluator_commit="test", work=tmp_path / "w2")
    dec = merged["decisions"]
    assert dec["counts"]["scored"] == merged["coverage"]["graded"] and dec["counts"]["points"] == 0     # three points are no case
    assert vs2.problems(merged) == []
    narrow = {i for i in window if i not in delta_ids[:1]}        # one of the delta's points left the window
    out = b2.build_merged(full, delta, narrow, generated_at=STAMP, evaluator_commit="test", work=tmp_path / "w3")
    assert vs2.problems(out) == []


def test_a_summary_whose_cases_do_not_add_up_to_its_counts_or_name_a_missing_point_does_not_validate(tmp_path):
    doc = b2.build(with_decisions(tmp_path), generated_at=STAMP, evaluator_commit="test")
    assert vs2.problems(doc) == []
    doc["decisions"]["cases"][0]["fronts"]["XI"]["measured"] = [999]
    assert any("not in the case" in p for p in vs2.problems(doc))
    doc["decisions"]["cases"].pop()
    assert any("counts.cases says" in p for p in vs2.problems(doc))


def test_points_are_counted_by_the_lane_stamped_on_them_and_a_point_with_no_stamp_is_refused(tmp_path):
    d = with_decisions(tmp_path)
    facets = json.loads((d / c.FACETS_JSON).read_text())
    pids = sorted(facets)
    for pid in pids[:4]:
        facets[pid].pop("source_revision")
        facets[pid]["source"] = "dump"
    (d / c.FACETS_JSON).write_text(c.canonical_dumps(facets) + "\n")
    counts = b2.build(d, generated_at=STAMP, evaluator_commit="test")["decisions"]["counts"]
    assert counts["points"] == 9 and counts["points_from_api_lane"] == 5            # four dump points, five API points
    for pid in pids[4:]:
        facets[pid].pop("source_revision")                                         # a local run: no lane stamped
    (d / c.FACETS_JSON).write_text(c.canonical_dumps(facets) + "\n")
    facets[pids[0]].pop("source")
    (d / c.FACETS_JSON).write_text(c.canonical_dumps(facets) + "\n")
    with pytest.raises(b2.ContractError, match="no lane stamped"):
        b2.build(d, generated_at=STAMP, evaluator_commit="test")
