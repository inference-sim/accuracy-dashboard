"""Tests for orchestrator/noise_floor.py: the run-to-run floor from replicate runs, worked by hand on synthetic contracts."""
import csv
import json
import math
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import noise_floor as nf  # noqa: E402

HEADER = ["scenario", "model", "gpu", "label", "concurrency", "meas_tpot_us", "pred_tpot_us", "meas_ttft_us", "pred_ttft_us",
          "grade", "point_id", "measured_date"]


def contract(tmp: Path, runs: list[dict]) -> Path:
    """runs: dict(id, date, conc, ttft, tpot, plus optional model, hw, fw, scenario, version)."""
    with open(tmp / "points.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(HEADER)
        facets = {}
        for r in runs:
            sc = r.get("scenario", "s1")
            w.writerow([sc, r.get("model", "llama-3.3-70b"), r.get("hw", "h100"), "1k1k", r.get("conc", 8), r["tpot"], r["tpot"],
                        r["ttft"], r["ttft"], "G4", r["id"], r["date"]])
            facets[r["id"]] = {"framework": r.get("fw", "vllm"), "model": r.get("model", "llama-3.3-70b"), "gpu": r.get("hw", "h100"),
                               "identity": {"hardware": r.get("hw", "h100")}, "scenario": sc, "label": "1k1k",
                               "workload": "1024:1024", "spec_method": "none", "vllm_version": r.get("version")}
    (tmp / "facets.json").write_text(json.dumps(facets))
    return tmp


def rows_of(runs, kind="overall", stratum="all", obj="ttft"):
    with tempfile.TemporaryDirectory() as t:
        got = nf.compute(nf.read_runs(contract(Path(t), runs)))
    return next(r for r in got if (r["stratum_kind"], r["stratum"], r["objective"]) == (kind, stratum, obj))


def run(i, date, ttft, tpot=1000.0, **kw):
    return {"id": i, "date": date, "ttft": ttft, "tpot": tpot, **kw}


def test_two_replicates_are_each_others_reference():
    r = rows_of([run("a", "2026-01-01", 100.0), run("b", "2026-01-02", 110.0)])
    # a vs b: |110-100|/100 = 10%; b vs a: |100-110|/110 = 9.0909%
    assert r["groups"] == 1 and r["units"] == 2
    assert math.isclose(r["mape"], (10 + 100 * 10 / 110) / 2)
    assert math.isclose(r["mdape"], r["mape"])
    assert math.isclose(r["median_abs_log"], (math.log(1.1) + math.log(1.1)) / 2)


def test_three_replicates_use_the_median_of_the_other_two_leave_one_out():
    r = rows_of([run("a", "d1", 100.0), run("b", "d2", 110.0), run("c", "d3", 130.0)])
    # a: ref median(110,130)=120 -> 20%; b: ref median(100,130)=115 -> 5/110; c: ref median(100,110)=105 -> 25/130
    apes = sorted([20.0, 100 * 5 / 110, 100 * 25 / 130])
    assert r["units"] == 3
    assert math.isclose(r["mape"], sum(apes) / 3)
    assert math.isclose(r["mdape"], apes[1])


def test_a_single_run_or_a_repeated_row_is_not_a_replicate():
    assert rows_of([run("a", "d1", 100.0)])["label"] == nf.NO_REPLICATES
    assert rows_of([run("a", "d1", 100.0), run("a", "d1", 100.0)])["groups"] == 0   # the same run twice


def test_a_stratum_without_replicates_is_labelled_and_has_no_number():
    runs = [run("a", "d1", 100.0), run("b", "d2", 120.0),
            run("c", "d1", 50.0, hw="b200", scenario="s2", fw="sglang")]
    r = rows_of(runs, "chip_family", "blackwell")
    assert r["groups"] == 0 and r["label"] == nf.NO_REPLICATES
    assert r["mape"] is None and r["mdape"] is None and r["median_abs_log"] is None
    assert rows_of(runs, "chip_family", "hopper")["groups"] == 1


def test_different_setups_never_pool_into_one_group():
    # same ids' dates but another concurrency / scenario / build: no group of two exists
    runs = [run("a", "d1", 100.0, conc=1), run("b", "d2", 200.0, conc=2), run("c", "d3", 300.0, scenario="s9"),
            run("d", "d4", 400.0, version="0.10.2"), run("e", "d5", 500.0, version="0.11.0")]
    assert rows_of(runs)["groups"] == 0


def test_the_floor_is_independent_of_row_order_and_deterministic():
    runs = [run("a", "d1", 100.0, 10.0), run("b", "d2", 110.0, 12.0), run("c", "d3", 130.0, 9.0)]
    a = rows_of(runs, obj="tpot")
    b = rows_of(list(reversed(runs)), obj="tpot")
    assert a == b


def test_cli_writes_csv_and_json_that_agree(tmp_path):
    d = contract(tmp_path / "c", []) if False else None
    cdir = tmp_path / "c"
    cdir.mkdir()
    contract(cdir, [run("a", "d1", 100.0), run("b", "d2", 110.0)])
    out = tmp_path / "o"
    assert nf.main([str(cdir), str(out)]) == 0
    j = json.loads((out / "noise_floor.json").read_text())
    c = list(csv.DictReader(open(out / "noise_floor.csv")))
    assert [r["stratum"] for r in j["strata"]] == [r["stratum"] for r in c]
    assert c[0]["stratum_kind"] == "overall" and c[0]["label"] == nf.SOURCE_NOTE
    assert j["definition"] == nf.SOURCE_NOTE
