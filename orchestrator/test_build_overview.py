"""overview.json (build_overview.py): its point set, its schema and consistency checks, and parity with summary.json.

Parity is checked against the summary's own published aggregates, which the summary builder computed independently: the headline,
the totals, and the MAPE and shape of every node of its tree (model, workload, GPU, topology). A page that aggregates the overview's
points the way the summary does gets the summary's numbers.
"""
from __future__ import annotations

import copy
import hashlib
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "ingest"))
import build_overview as bo  # noqa: E402
import interned  # noqa: E402

REPO = HERE.parent
LATEST = REPO / "data" / "latest" / "summary.json"
C = {c: i for i, c in enumerate(bo.COLUMNS)}
TOL = 1e-4   # percentage points: per-point values are published to four decimals (half a unit in the fourth: 5e-5)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def latest():
    if not LATEST.is_file():
        pytest.skip("no committed data/latest/summary.json")
    s = interned.load(LATEST)
    return s, bo.build(s, _sha(LATEST))


def _mean_abs(rows, col):
    vals = [abs(r[C[col]]) for r in rows if r[C[col]] is not None]
    return (sum(vals) / len(vals), len(vals)) if vals else (None, 0)


# ------------------------------------------------------------------ parity with the summary's own aggregates

def test_the_overview_of_the_committed_summary_is_valid_and_is_that_summarys(latest):
    s, doc = latest
    assert bo.problems(doc) == []
    assert bo.check_against(doc, s, _sha(LATEST)) == []


def test_the_headline_recomputed_from_the_points_is_the_summarys_headline_and_totals(latest):
    s, doc = latest
    rows = doc["points"]
    for metric in ("ttft", "tpot"):
        mape, n = _mean_abs(rows, f"error_{metric}_pct")
        assert mape == pytest.approx(s["headline"]["headline"][metric]["mape"], abs=TOL)
        assert n == s["headline"]["headline"][metric]["n"]
        assert mape == pytest.approx(s["totals"]["all"]["mape"][metric], abs=TOL)
        shape, sn = _mean_abs(rows, f"shape_{metric}")
        if isinstance(s["totals"]["all"]["shape"][metric], (int, float)):
            assert shape == pytest.approx(s["totals"]["all"]["shape"][metric], abs=TOL)
            assert sn == s["totals"]["all"]["shape"]["n"]


def test_every_node_of_the_summarys_tree_is_recomputed_from_the_points(latest):
    """Model, workload, GPU and topology: the MAPE and shape the summary publishes for each node (where it is a number) are the
    mean |error| and |shape| of the overview points under that node."""
    s, doc = latest
    rows = doc["points"]
    model_of = {m["model"]: i for i, m in enumerate(doc["models"])}
    wl_of = {w["label"]: i for i, w in enumerate(doc["workloads"])}
    gpu_of = {g["label"]: i for i, g in enumerate(doc["gpus"])}
    checked = 0
    for m in s["matrix"]:
        if m["model"] not in model_of:
            continue
        mi = model_of[m["model"]]
        stack = [(m, lambda r, mi=mi: r[C["model"]] == mi)]
        while stack:
            node, keep = stack.pop()
            sub = [r for r in rows if keep(r)]
            block = node["metrics"]["all"]
            for grade in ("mape", "shape"):
                for metric in ("ttft", "tpot"):
                    want = block[grade][metric]
                    if not isinstance(want, (int, float)):
                        continue
                    col = f"error_{metric}_pct" if grade == "mape" else f"shape_{metric}"
                    got, _ = _mean_abs(sub, col)
                    assert got == pytest.approx(want, abs=TOL), (node.get("level"), node.get("label") or node.get("model"), grade, metric)
                    checked += 1
            for child in node.get("rows", []):
                lv = child.get("level")
                if lv == "workload":
                    wi = wl_of[child["label"]]
                    stack.append((child, lambda r, k=keep, wi=wi: k(r) and r[C["workload"]] == wi))
                elif lv == "gpu":
                    gi = gpu_of[child["label"]]
                    stack.append((child, lambda r, k=keep, gi=gi: k(r) and r[C["gpu"]] == gi))
                elif lv == "topology":
                    tis = {i for i, t in enumerate(doc["topologies"]) if t["label"] == child["label"]
                           and t["framework"] == child.get("framework") and t["precision"] == child.get("precision")}
                    stack.append((child, lambda r, k=keep, tis=tis: k(r) and r[C["topology"]] in tis))
    assert checked > 100        # the committed summary has hundreds of numeric nodes; a vacuous pass would be a bug


def test_the_estimate_columns_are_the_points_own_estimate_figures(latest):
    """No summary aggregate covers blis estimate, so parity is per point: every estimate value is the point's own."""
    s, doc = latest
    by_order = [p for *_, p in bo.leaves(s) if not _[-1].get("is_multinode")]
    assert len(by_order) == len(doc["points"])
    n_est = 0
    for p, r in zip(by_order, doc["points"]):
        est, err, shp = p.get("estimate") or {}, p.get("estimate_error_pct") or {}, p.get("estimate_shape") or {}
        assert r[C["estimate_ttft_ms"]] == est.get("ttft_ms") and r[C["estimate_tpot_ms"]] == est.get("tpot_ms")
        assert r[C["estimate_error_ttft_pct"]] == err.get("ttft") and r[C["estimate_error_tpot_pct"]] == err.get("tpot")
        assert r[C["estimate_shape_ttft"]] == shp.get("ttft") and r[C["estimate_shape_tpot"]] == shp.get("tpot")
        n_est += est.get("ttft_ms") is not None
    assert n_est == sum(1 for p in by_order if (p.get("estimate") or {}).get("ttft_ms") is not None)


def test_the_decisions_block_is_the_summarys_unchanged(latest):
    s, doc = latest
    assert doc.get("decisions") == s.get("decisions")


# ------------------------------------------------------------------ the point set

def _tiny(points_by_topology):
    """A two-topology summary: points_by_topology maps (label, is_multinode) to [(conc, date, point_id, err_ttft)]."""
    def point(conc, date, pid, e):
        return {"level": "point", "concurrency": conc, "tier": "all", "measured_date": date, "point_id": pid, "sweep_id": "s",
                "measured": {"ttft_ms": 100.0, "tpot_ms": 10.0}, "predicted": {"ttft_ms": 100.0 + e, "tpot_ms": 10.0},
                "error_pct": {"ttft": e, "tpot": 0.0}, "shape": {"ttft": None, "tpot": None}, "fidelity": {"grade": "G4"}}
    tops = [{"level": "topology", "label": lab, "framework": "vllm", "engine_version": None, "precision": "fp8",
             "is_multinode": mn, "parallelism": {"tp": 1}, "serving": "aggregated", "spec_method": "none",
             "rows": [point(*x) for x in pts]} for (lab, mn), pts in points_by_topology.items()]
    n = sum(len(t["rows"]) for t in tops)
    return {"snapshot_id": "s1", "generated_at": "t", "schema_version": 6, "provenance": {}, "min_points": 10,
            "coverage": {"points": n, "graded": n, "not_scored": 0},
            "matrix": [{"level": "model", "model": "m", "vllm_version": None, "rows": [
                {"level": "workload", "label": "1024:1024", "isl": 1024, "osl": 1024, "rows": [
                    {"level": "gpu", "label": "h100", "rows": tops}]}]}]}


def test_every_graded_point_is_kept_and_latest_marks_the_newest_of_each_configuration():
    s = _tiny({("a", False): [(8, "2026-01-01", "p1", 1.0), (8, "2026-02-01", "p2", 2.0), (16, "2026-01-01", "p3", 3.0)],
               ("b", False): [(8, "2026-02-01", "p5", 5.0), (8, "2026-02-01", "p4", 4.0)]})
    doc = bo.build(s, "0" * 64)
    assert bo.problems(doc) == []
    latest = {r[C["error_ttft_pct"]]: r[C["latest"]] for r in doc["points"]}
    assert latest == {1.0: False, 2.0: True, 3.0: True, 5.0: True, 4.0: False}     # same date: the higher point id is newest
    assert doc["point_set"]["points"] == 5 and doc["point_set"]["superseded"] == 2


def test_multinode_points_are_left_out_and_counted():
    s = _tiny({("a", False): [(8, "2026-01-01", "p1", 1.0)], ("b", True): [(8, "2026-01-01", "p2", 2.0)]})
    doc = bo.build(s, "0" * 64)
    assert [r[C["error_ttft_pct"]] for r in doc["points"]] == [1.0] and doc["point_set"]["multinode_left_out"] == 1
    assert bo.problems(doc) == []


def test_an_ungraded_point_in_the_matrix_is_refused():
    s = _tiny({("a", False): [(8, "2026-01-01", "p1", 1.0)]})
    s["matrix"][0]["rows"][0]["rows"][0]["rows"][0]["rows"][0]["fidelity"]["grade"] = "G5"
    with pytest.raises(bo.OverviewError):
        bo.build(s, "0" * 64)


# ------------------------------------------------------------------ the checks refuse what they should

def test_check_refuses_a_bad_reference_a_wrong_count_and_another_summary():
    s = _tiny({("a", False): [(8, "2026-01-01", "p1", 1.0), (8, "2026-02-01", "p2", 2.0)]})
    doc = bo.build(s, "0" * 64)
    bad = copy.deepcopy(doc)
    bad["points"][0][C["gpu"]] = 9
    assert any("names no entry" in p for p in bo.problems(bad))
    bad = copy.deepcopy(doc)
    bad["point_set"]["points"] = 7
    assert any("point_set.points" in p for p in bo.problems(bad))
    bad = copy.deepcopy(doc)
    bad["points"][0][C["latest"]] = True
    assert any("superseded" in p for p in bo.problems(bad))
    assert any("sha256" in p for p in bo.check_against(doc, s, "1" * 64))
    other = copy.deepcopy(s)
    other["matrix"][0]["rows"][0]["rows"][0]["rows"][0]["rows"][1]["error_pct"]["ttft"] = 9.0
    assert any("not the overview" in p for p in bo.check_against(doc, other, "0" * 64))


def test_the_schema_refuses_an_unknown_key_and_a_short_row():
    doc = bo.build(_tiny({("a", False): [(8, "2026-01-01", "p1", 1.0)]}), "0" * 64)
    bad = copy.deepcopy(doc)
    bad["extra"] = 1
    assert bo.problems(bad)
    bad = copy.deepcopy(doc)
    bad["points"][0] = bad["points"][0][:-1]
    assert bo.problems(bad)


def test_the_cli_builds_and_checks_a_file(tmp_path):
    src = tmp_path / "summary.json"
    src.write_text(json.dumps(_tiny({("a", False): [(8, "2026-01-01", "p1", 1.0)]})))
    out = tmp_path / "overview.json"
    assert bo.main(["build", "--summary", str(src), "--out", str(out)]) == 0
    assert bo.main(["check", str(out), "--summary", str(src)]) == 0
    src.write_text(json.dumps(_tiny({("a", False): [(8, "2026-01-01", "p1", 2.0)]})))
    assert bo.main(["check", str(out), "--summary", str(src)]) == 1
