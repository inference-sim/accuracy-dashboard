"""Parity of `blis estimate` with `blis run`, on synthetic Results (no simulator, no measured value).

Run: python3 -m pytest orchestrator/ingest/test_parity.py
"""
import json
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import parity as pty  # noqa: E402
import score as sc  # noqa: E402

REGIME = "one vllm instance under a closed loop of {n} clients"


def result(ttft, tpot, x, *, regime=None, form="reduced", extra=None):
    """A Result with the three cluster figures; an estimate's carries an evaluator section."""
    def fig(v):
        return {"value": v, "scope": "cluster"}
    doc = {"metrics": {"ttft_mean_ms": fig(ttft), "tpot_mean_ms": fig(tpot), "total_tokens_per_second_per_gpu": fig(x)}}
    if regime is not None:
        doc["evaluator"] = {"command": "estimate", "form": form, "regime": regime, "path": "p"}
    doc.update(extra or {})
    return doc


def rec(run, est, *, case="m|h|fp8|1024x1024", config="vllm|tp8ep1", conc=4, engine="vllm", dataset="1024:1024",
        regime=None, refused=None, form="reduced"):
    """A point's parity record: `run` and `est` are (ttft, tpot, x)."""
    est_doc = None if est is None else result(*est, regime=regime or REGIME.format(n=conc), form=form)
    return pty.record_of(result(*run), est_doc, case=case, config=config, conc=conc, engine=engine, dataset=dataset,
                         refused=refused)


def cell(doc, kind, objective, **labels):
    want = {"regime": pty.ANY, "dataset": pty.ANY, "engine": pty.ANY, **labels}
    hits = [c for c in doc[kind] if c["objective"] == objective and all(c[k] == v for k, v in want.items())]
    assert len(hits) == 1, (kind, objective, labels, hits)
    return hits[0]


def build(records):
    return pty.build(records, release="v0.23.0", commit="a" * 40, harness_commit="b" * 40)


# ------------------------------------------------------------------------------------------------------ level errors

def test_level_error_is_the_log_ratio_of_estimate_to_run():
    doc = build([rec((100, 10, 500), (110, 8, 500))])
    assert cell(doc, "level", "ttft")["median"] == pytest.approx(math.log(1.1), abs=1e-6)
    assert cell(doc, "level", "tpot")["bias"] == pytest.approx(math.log(0.8), abs=1e-6)   # signed: estimate below run
    assert cell(doc, "level", "tpot")["median"] == pytest.approx(-math.log(0.8), abs=1e-6)  # absolute
    assert cell(doc, "level", "throughput")["max"] == 0.0


def test_statistics_over_known_errors():
    # TTFT errors log(1+e) for e in 0..9 per cent, ten points at ten concurrencies.
    pts = [rec((100, 10, 500), (100 + e, 10, 500), conc=c) for c, e in zip(range(1, 11), range(10))]
    got = cell(build(pts), "level", "ttft")
    ev = sorted(math.log(1 + e / 100) for e in range(10))
    assert got["n"] == 10
    assert got["max"] == pytest.approx(ev[-1], abs=1e-6)
    assert got["median"] == pytest.approx((ev[4] + ev[5]) / 2, abs=1e-6)
    assert got["p90"] == pytest.approx(ev[8] + 0.1 * (ev[9] - ev[8]), abs=1e-6)       # linear interpolation at rank 8.1
    assert got["p99"] == pytest.approx(ev[8] + 0.91 * (ev[9] - ev[8]), abs=1e-6)


def test_quantile_of_one_value_is_that_value():
    got = cell(build([rec((100, 10, 500), (150, 10, 500))]), "level", "ttft")
    assert got["median"] == got["p90"] == got["p99"] == got["max"] == pytest.approx(math.log(1.5), abs=1e-6)


# --------------------------------------------------------------------------------------------------- difference errors

def test_a_bias_the_same_at_every_point_cancels_in_the_difference():
    a = rec((100, 10, 500), (120, 12, 600), config="vllm|tp8ep1")
    b = rec((50, 5, 250), (60, 6, 300), config="vllm|tp4ep1")
    doc = build([a, b])
    assert cell(doc, "level", "ttft")["median"] == pytest.approx(math.log(1.2), abs=1e-6)   # each point is 20 percent high
    for o in pty.OBJECTIVES:
        assert cell(doc, "difference", o)["max"] == pytest.approx(0.0, abs=1e-6)
    assert doc["counts"]["difference_pairs"] == 1


def test_a_difference_error_is_the_estimates_log_ratio_minus_the_runs():
    a = rec((100, 10, 500), (100, 10, 500), config="A")
    b = rec((50, 5, 250), (100, 5, 250), config="B")        # the estimate puts B's TTFT at twice the run's
    got = cell(build([a, b]), "difference", "ttft")
    assert got["n"] == 1
    # est_a / est_b = 1, run_a / run_b = 2, so the error is log(1) - log(2) for the pair (A, B): its absolute value is log 2.
    assert got["median"] == pytest.approx(math.log(2), abs=1e-6)
    assert got["bias"] == pytest.approx(-math.log(2), abs=1e-6)
    assert cell(build([a, b]), "difference", "tpot")["max"] == 0.0


def test_pairs_are_only_of_one_case_at_one_concurrency():
    pts = [rec((100, 10, 500), (100, 10, 500), config="A", conc=4),
           rec((100, 10, 500), (100, 10, 500), config="B", conc=8),                      # another concurrency
           rec((100, 10, 500), (100, 10, 500), config="C", conc=4, case="other|h|fp8|1024x1024"),  # another case
           rec((100, 10, 500), (100, 10, 500), config="A", conc=8)]
    assert build(pts)["counts"]["difference_pairs"] == 1                               # only (A, B) at 8


def test_three_configurations_make_three_pairs():
    pts = [rec((100 * k, 10, 500), (100 * k, 10, 500), config=c) for k, c in ((1, "A"), (2, "B"), (3, "C"))]
    assert build(pts)["counts"]["difference_pairs"] == 3


def test_two_points_in_one_place_make_no_pair_there():
    pts = [rec((100, 10, 500), (100, 10, 500), config="A"), rec((100, 10, 500), (100, 10, 500), config="A"),
           rec((100, 10, 500), (100, 10, 500), config="B")]
    doc = build(pts)
    assert doc["counts"]["difference_pairs"] == 0 and doc["counts"]["difference_places_ambiguous"] == 1


def test_a_pair_across_regimes_is_mixed():
    a = rec((100, 10, 500), (100, 10, 500), config="A", regime="a closed loop of 4 clients")
    b = rec((100, 10, 500), (100, 10, 500), config="B", regime="a disaggregated pair under a closed loop of 4 clients")
    assert cell(build([a, b]), "difference", "ttft", regime=pty.MIXED)["n"] == 1


# ------------------------------------------------------------------------------------------------------------- regimes

def test_numbers_in_a_regime_do_not_make_regimes():
    pts = [rec((100, 10, 500), (110, 10, 500), conc=c) for c in (4, 16, 128)]
    doc = build(pts)
    regimes = {c["regime"] for c in doc["level"] if c["regime"] != pty.ANY}
    assert regimes == {"one vllm instance under a closed loop of N clients"}
    assert cell(doc, "level", "ttft", regime="one vllm instance under a closed loop of N clients")["n"] == 3


def test_regime_dataset_and_engine_split_the_cells_and_their_margins_add_up():
    pts = [rec((100, 10, 500), (110, 10, 500), regime="alpha", engine="vllm", dataset="1:1", conc=1),
           rec((100, 10, 500), (120, 10, 500), regime="beta", engine="sglang", dataset="1:1", conc=2),
           rec((100, 10, 500), (130, 10, 500), regime="beta", engine="vllm", dataset="2:2", conc=3)]
    doc = build(pts)
    assert cell(doc, "level", "ttft")["n"] == 3
    assert cell(doc, "level", "ttft", regime="beta")["n"] == 2
    assert cell(doc, "level", "ttft", engine="vllm")["n"] == 2
    assert cell(doc, "level", "ttft", dataset="1:1")["n"] == 2
    assert cell(doc, "level", "ttft", regime="beta", dataset="2:2", engine="vllm")["median"] == \
        pytest.approx(math.log(1.3), abs=1e-6)


# ----------------------------------------------------------------------------------------------- what the estimate left

def test_a_refused_estimate_is_counted_and_in_no_error():
    pts = [rec((100, 10, 500), (110, 10, 500), config="A"),
           rec((100, 10, 500), None, config="B", refused="blis_refused:not_modelled"),
           rec((100, 10, 500), None, config="C", refused="blis_refused:not_modelled")]
    doc = build(pts)
    assert doc["counts"]["points"] == 3 and doc["counts"]["answered"] == 1
    assert doc["counts"]["refused"] == {"blis_refused:not_modelled": 2}
    assert cell(doc, "level", "ttft")["n"] == 1
    assert doc["counts"]["difference_pairs"] == 0


def test_an_objective_a_result_lacks_is_skipped_for_that_objective_only():
    run = result(100, 10, 500)
    est = result(110, 11, 0.0, regime="R")                  # no usable throughput
    r = pty.record_of(run, est, case="c", config="A", conc=1, engine="vllm", dataset="d")
    doc = build([r])
    assert cell(doc, "level", "ttft")["n"] == 1
    assert not [c for c in doc["level"] if c["objective"] == "throughput"]


def test_a_figure_at_another_scope_is_not_read():
    bad = result(100, 10, 500)
    bad["metrics"]["ttft_mean_ms"]["scope"] = "instance"
    assert pty.figures_of(bad)["ttft"] is None


def test_forms_are_counted():
    a = pty.record_of(result(1, 1, 1), result(1, 1, 1, regime="R", form="timed"), case="c", config="A", conc=1, engine="e", dataset="d")
    b = pty.record_of(result(1, 1, 1), result(1, 1, 1, regime="R", form="reduced"), case="c", config="B", conc=1, engine="e", dataset="d")
    assert build([a, b])["counts"]["forms"] == {"reduced": 1, "timed": 1}


# ------------------------------------------------------------------------------------------ the same input, the same table

def test_the_table_does_not_depend_on_the_order_of_the_points():
    pts = [rec((100 + 7 * k, 10 + k, 500 + 3 * k), (105 + 5 * k, 9 + k, 510 + 2 * k), config=f"C{k}", conc=c)
           for k in range(4) for c in (1, 2)]
    assert json.dumps(build(pts)) == json.dumps(build(list(reversed(pts))))
    assert json.dumps(build(pts)) == json.dumps(build(pts))


def test_no_value_of_the_results_beyond_the_three_figures_reaches_the_table():
    secret = 987654.321
    run = result(100, 10, 500, extra={"request_rows": [{"ttft_ms": secret}], "measured": {"mean_ttft": secret}})
    est = result(110, 10, 500, regime="R", extra={"measured": {"mean_ttft": secret}})
    r = pty.record_of(run, est, case="c", config="A", conc=1, engine="vllm", dataset="d")
    text = json.dumps(build([r])) + pty.to_csv(build([r]))
    assert "987654" not in text and "request_rows" not in text


def test_a_malformed_record_is_refused():
    good = rec((100, 10, 500), (110, 10, 500))
    for bad in ({**good, "conc": 0}, {**good, "run": {"ttft": -1, "tpot": 1, "throughput": 1}},
                {**good, "estimate": {"refused": ""}}, {**good, "schema": 2}, "x"):
        assert pty.record_problems(bad)
        with pytest.raises(pty.ParityError):
            build([bad])
    assert pty.record_problems(good) == []


# ------------------------------------------------------------------------------------------------------- publication

def test_publish_writes_json_csv_and_an_index_newest_last(tmp_path):
    for tag in ("v0.23.0", "v0.9.0", "v0.23.0"):          # v0.23.0 twice: replaced, not repeated
        pty.publish(pty.build([rec((100, 10, 500), (110, 10, 500))], release=tag), tmp_path)
    index = json.loads((tmp_path / "index.json").read_text())
    assert [r["release"] for r in index["releases"]] == ["v0.9.0", "v0.23.0"]
    doc = json.loads((tmp_path / "parity-v0.23.0.json").read_text())
    assert doc["format"] == pty.FORMAT and doc["release"] == "v0.23.0"
    lines = (tmp_path / "parity-v0.23.0.csv").read_text().splitlines()
    assert lines[0] == ",".join(pty.CSV_HEADER)
    assert len(lines) == 1 + len(doc["level"]) + len(doc["difference"])
    assert lines[1].startswith("level,ttft,*,*,*,1,")


def test_a_pre_release_sorts_before_its_release(tmp_path):
    for tag in ("v0.24.0", "v0.24.0-rc1", "v0.23.0"):
        pty.publish(pty.build([rec((100, 10, 500), (110, 10, 500))], release=tag), tmp_path)
    assert [r["release"] for r in json.loads((tmp_path / "index.json").read_text())["releases"]] == \
        ["v0.23.0", "v0.24.0-rc1", "v0.24.0"]


def test_a_release_that_is_not_a_file_name_is_refused(tmp_path):
    with pytest.raises(pty.ParityError):
        pty.publish(pty.build([rec((100, 10, 500), (110, 10, 500))], release="../x"), tmp_path)


# ------------------------------------------------------------------------------------- the scorer's side (a fake blis)

def test_the_scorer_runs_estimate_on_the_replays_arguments_and_records_both(monkeypatch, tmp_path):
    seen = []

    def fake_run_result(o, argv, key, cache, env, work, runner=None):
        seen.append((argv, key))
        return result(120, 12, 600, regime="R") if argv[1] == "estimate" else None

    monkeypatch.setattr(sc, "_run_result", fake_run_result)
    row = {"model": "m", "hardware": "h", "precision": "fp8", "isl": 1024, "osl": 1024, "conc": 4, "framework": "vllm",
           "decode_tp": 8}
    o = sc.Outcome(point_id="p", identity={}, row=row)
    argv = ["/bin/blis", "replay", "--scenario", "s.yaml", "--seed", "1"]
    out = sc._estimate_parity(o, argv, "k", tmp_path, None, tmp_path, result(100, 10, 500), row, 1024, 1024, 4)
    assert [a[1] for a, _ in seen] == ["estimate"] and seen[0][0][2:] == argv[2:]
    assert seen[0][1] != "k"                                   # a cached replay is never read as the estimate
    assert out["run"]["ttft"] == 100 and out["estimate"]["ttft"] == 120 and out["estimate"]["regime"] == "R"
    assert out["case"] == "m|h|fp8|1024x1024" and out["config"] == "vllm|tp8ep1" and out["dataset"] == "1024:1024"
    assert pty.record_problems(out) == []


def test_an_estimate_the_simulator_refuses_is_recorded_with_its_reason(monkeypatch, tmp_path):
    def fake_run_result(o, argv, key, cache, env, work, runner=None):
        o.reasons = ["blis_refused:no_such_regime"]
        return None

    monkeypatch.setattr(sc, "_run_result", fake_run_result)
    row = {"model": "m", "hardware": "h", "precision": "fp8", "isl": 1, "osl": 1, "conc": 1, "framework": "vllm", "decode_tp": 1}
    o = sc.Outcome(point_id="p", identity={}, row=row)
    out = sc._estimate_parity(o, ["b", "replay"], "k", tmp_path, None, tmp_path, result(1, 1, 1), row, 1, 1, 1)
    assert out["estimate"] == {"refused": "blis_refused:no_such_regime"}
    assert o.reasons == []                                     # the point itself stays scored


# ------------------------------------------------------------------------------------------------- the parity command

def test_the_command_reads_a_contracts_parity_facets_and_names_the_release(tmp_path):
    import cli
    facets = {"p1": {"parity": rec((100, 10, 500), (110, 10, 500), config="A")},
              "p2": {"parity": rec((50, 5, 250), (60, 5, 250), config="B")},
              "p3": {}}                                              # a point scored without --estimate: not in the table
    (tmp_path / "facets.json").write_text(json.dumps(facets))
    (tmp_path / "provenance.json").write_text(json.dumps({"blis": {"release": "v0.23.0", "commit_sha": "c" * 40},
                                                          "harness_commit": "d" * 40}))
    out = tmp_path / "pub"
    assert cli.main(["parity", "--contract", str(tmp_path), "--out", str(out)]) == 0
    doc = json.loads((out / "parity-v0.23.0.json").read_text())
    assert doc["counts"]["points"] == 2 and doc["counts"]["difference_pairs"] == 1
    assert doc["commit"] == "c" * 40 and doc["harness_commit"] == "d" * 40


def test_the_command_refuses_a_contract_scored_without_estimate(tmp_path):
    import cli
    (tmp_path / "facets.json").write_text(json.dumps({"p1": {}}))
    (tmp_path / "provenance.json").write_text(json.dumps({"blis": {"release": "v0.23.0"}}))
    assert cli.main(["parity", "--contract", str(tmp_path)]) == 2
    assert not list(tmp_path.glob("parity-*"))


# ------------------------------------------------------------------------------------------------- the timed form

def test_a_point_answered_by_the_timed_form_is_counted_and_in_no_error():
    # The timed form is run's own event loop: its zero error says nothing of the estimate and must not pull the median down.
    pts = [rec((100, 10, 500), (110, 10, 500), conc=1, config="a"),
           rec((100, 10, 500), (100, 10, 500), conc=2, config="b", form="timed"),
           rec((100, 10, 500), (100, 10, 500), conc=3, config="c", form="timed")]
    doc = build(pts)
    assert cell(doc, "level", "ttft")["n"] == 1
    assert cell(doc, "level", "ttft")["median"] == pytest.approx(math.log(1.1), abs=1e-6)
    assert doc["counts"]["timed_not_compared"] == 2 and doc["counts"]["answered"] == 3


def test_a_timed_point_makes_no_pair_and_leaves_the_others_pairs():
    base = dict(case="c", conc=4)
    pts = [rec((100, 10, 500), (120, 10, 500), config="a", **base),
           rec((200, 10, 500), (200, 10, 500), config="b", **base),
           rec((300, 10, 500), (300, 10, 500), config="t", form="timed", **base)]
    doc = build(pts)
    assert doc["counts"]["difference_pairs"] == 1
    assert cell(doc, "difference", "ttft")["n"] == 1
