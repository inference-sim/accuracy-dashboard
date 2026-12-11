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
    # The summary's own metrics: TTFT and TPOT, and throughput per GPU from summary v7 (#251).
    for metric in s.get("metrics") or ("ttft", "tpot"):
        mape, n = _mean_abs(rows, f"error_{metric}_pct")
        if not isinstance(s["headline"]["headline"][metric]["mape"], (int, float)):
            assert n < s["min_points"]                       # published as "too few points"
            continue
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
                for metric in s.get("metrics") or ("ttft", "tpot"):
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


# ------------------------------------------------------------------ folded repeats (merge_repeats)

def _folded(throughput: bool = False):
    import test_build_summary_v2 as tb
    import build_summary_v2 as b2
    d, _, _ = tb._twin_contract(same_inputs=True, throughput=throughput)
    return b2.build(d, generated_at=tb.STAMP, evaluator_commit="test")


# The measured value's key in a summary point's `measured` and in the overview's columns, by metric.
MEAS_KEY = {"ttft": "ttft_ms", "tpot": "tpot_ms", "tput": "tput_per_gpu"}


def _headline_runs(doc, metric):
    """The page's headline over runs: every row, with a folded row replaced by its runs."""
    folded = {r[0] for r in doc["repeat_runs"]}
    R = {c: i for i, c in enumerate(bo.RUN_COLUMNS)}
    vals = [r[C[f"error_{metric}_pct"]] for n, r in enumerate(doc["points"]) if n not in folded]
    vals += [r[R[f"error_{metric}_pct"]] for r in doc["repeat_runs"]]
    vals = [abs(v) for v in vals if v is not None]
    return sum(vals) / len(vals), len(vals)


def test_each_folded_run_carries_its_own_measured_values_error_and_role_key():
    """Every run of a folded row: its own measured TTFT, TPOT and throughput per GPU, its error against the row's shared prediction
    (computed here from the summary's own repeat record, to well under the headline's tolerance), and its own identity's role
    key."""
    s = _folded(throughput=True)
    doc = bo.build(s, "0" * 64)
    R = {c: i for i, c in enumerate(bo.RUN_COLUMNS)}
    rk = ["|".join(str(k[f]) for f in bo.ROLE_KEY_FIELDS) for k in doc["role_keys"]]
    want = {}
    for *_, p in bo.leaves(s):
        for r in p.get("repeats") or []:
            want[r["point_id"]] = (r, p["predicted"])
    assert len(want) == len(doc["repeat_runs"]) == 2
    for run in doc["repeat_runs"]:
        r, pred = want[run[R["point_id"]]]
        for m in ("ttft", "tpot", "tput"):
            k = MEAS_KEY[m]
            meas = r["measured"][k]
            assert meas is not None
            assert run[R[f"measured_{k}"]] == meas
            assert run[R[f"error_{m}_pct"]] == pytest.approx((pred[k] - meas) / meas * 100.0, abs=1e-9)
        assert rk[run[R["role_key"]]] == _role_key_string(r["identity"])
    for m in ("ttft", "tput"):
        errs = [run[R[f"error_{m}_pct"]] for run in doc["repeat_runs"]]
        assert errs[0] != errs[1]      # the two runs measured differently, so their errors differ: not the row's error twice


def test_a_summary_with_a_folded_repeat_builds_checks_and_gives_the_headline_over_runs():
    s = _folded(throughput=True)
    assert s["coverage"]["repeat_runs_folded"] == 1 and s["coverage"]["graded"] == 10
    doc = bo.build(s, "0" * 64)
    assert bo.problems(doc) == []
    assert len(doc["points"]) == 9 and len(doc["repeat_runs"]) == 2 and doc["coverage"]["repeat_runs_folded"] == 1
    for metric in ("ttft", "tpot", "tput"):
        mape, n = _headline_runs(doc, metric)
        assert n == s["headline"]["headline"][metric]["n"] == 10
        assert mape == pytest.approx(s["headline"]["headline"][metric]["mape"], abs=TOL)


def test_the_count_check_counts_folded_runs_and_refuses_a_wrong_graded_count():
    doc = bo.build(_folded(), "0" * 64)
    bad = copy.deepcopy(doc)
    bad["coverage"]["graded"] = 9
    assert any("coverage.graded" in p for p in bo.problems(bad))
    bad = copy.deepcopy(doc)
    bad["coverage"]["repeat_runs_folded"] = 0
    assert any("repeat_runs_folded" in p for p in bo.problems(bad))


# ------------------------------------------------------------------ role keys (COV-13)

def _role_key_string(identity):
    """roleKeyOf (web/src/aggregate.ts), joined here independently of the builder: source (inferencex when unstated), model,
    hardware, precision, framework, benchmark_type, and the configuration hash (`recipe` before unit ids)."""
    return "|".join(str(v) for v in (identity.get("source") or "inferencex", identity.get("model"), identity.get("hardware"),
                                    identity.get("precision"), identity.get("framework"), identity.get("benchmark_type"),
                                    identity.get("configuration_hash") or identity.get("recipe") or ""))


def test_every_group_has_the_summarys_role_key_count(latest):
    """Model, model x GPU and model x GPU x workload: the distinct role keys of the overview's rows and runs are those the
    summary's own identities give, so the page can withhold a figure under min_points role keys as it does today."""
    s, doc = latest
    want: dict = {}
    for m, w, g, t, p in bo.leaves(s):
        if t.get("is_multinode"):
            continue
        ids = [r["identity"] for r in p.get("repeats") or []] or [p["identity"]]
        for key in ((m["model"],), (m["model"], g["label"]), (m["model"], g["label"], w["label"])):
            want.setdefault(key, set()).update(_role_key_string(i) for i in ids)
    got: dict = {}
    rk = ["|".join(str(k[f]) for f in bo.ROLE_KEY_FIELDS) for k in doc["role_keys"]]
    for r in doc["points"]:
        m, g, w = doc["models"][r[C["model"]]]["model"], doc["gpus"][r[C["gpu"]]]["label"], doc["workloads"][r[C["workload"]]]["label"]
        for key in ((m,), (m, g), (m, g, w)):
            got.setdefault(key, set()).add(rk[r[C["role_key"]]])
    assert {k: len(v) for k, v in got.items()} == {k: len(v) for k, v in want.items()}
    assert len(doc["role_keys"]) == len({x for v in want.values() for x in v})


# ------------------------------------------------------------------ the rest of the point set and the reasons

def test_an_undated_point_counts_as_the_latest_of_its_configuration():
    s = _tiny({("a", False): [(8, None, "p1", 1.0), (8, None, "p2", 2.0), (16, "2026-01-01", "p3", 3.0)]})
    doc = bo.build(s, "0" * 64)
    assert bo.problems(doc) == []
    assert all(r[C["latest"]] for r in doc["points"]) and doc["point_set"]["superseded"] == 0


def test_the_shape_reasons_are_carried(latest):
    s, doc = latest
    for col, key in (("shape_reason", "shape_reason"), ("estimate_shape_reason", "estimate_shape_reason")):
        want = sum(1 for *_, t, p in bo.leaves(s) if not t.get("is_multinode") and p.get(key))
        assert sum(1 for r in doc["points"] if r[C[col]]) == want


# ------------------------------------------------------------------ the web's fixtures

@pytest.mark.parametrize("name", ["v7", "v6", "v5.fronts"])
def test_the_web_overview_fixtures_rebuild_byte_for_byte_from_their_summary_fixtures(name):
    """web/src/overview.test.tsx reads these; they must be the builder's output for the summary fixtures beside them."""
    src = REPO / "web" / "testdata" / f"render-fixture.{name}.summary.json"
    want = (REPO / "web" / "testdata" / f"render-fixture.{name}.overview.json").read_text()
    doc = bo.build(interned.load(src), _sha(src))
    assert bo.problems(doc) == []
    assert json.dumps(doc, separators=(",", ":"), ensure_ascii=False) + "\n" == want


def test_the_run_url_is_carried_and_checked_and_optional():
    s = _tiny({("a", False): [(8, "2026-01-01", "p1", 1.0)]})
    url = "https://github.com/inference-sim/accuracy-dashboard/actions/runs/123"
    doc = bo.build(s, "0" * 64, url)
    assert doc["run"] == {"url": url} and bo.problems(doc) == [] and bo.check_against(doc, s, "0" * 64) == []
    assert "run" not in bo.build(s, "0" * 64)
    bad = copy.deepcopy(doc)
    bad["run"]["url"] = "ftp://x"
    assert bo.problems(bad)


def test_nightly_turns_red_when_overview_json_is_not_written():
    """A night that cannot build overview.json still publishes (the site opens Details, #252) but must not end green."""
    import yaml

    wf = yaml.safe_load((HERE.parent / ".github" / "workflows" / "api-nightly.yml").read_text())
    jobs = wf["jobs"]
    step = next(s for s in jobs["run-night"]["steps"] if s.get("name", "").startswith("Build the Overview data"))
    assert step["id"] == "overview"
    run = step["run"]
    ok, bad = run.split("else", 1)
    assert 'echo "written=true" >> "$GITHUB_OUTPUT"' in ok
    assert 'echo "written=false" >> "$GITHUB_OUTPUT"' in bad and "::error" in bad and "exit" not in run
    assert jobs["run-night"]["outputs"]["overview_written"] == "${{ steps.overview.outputs.written }}"
    check = jobs["overview-check"]
    # It runs after the deploy, so the night's other data is published first, and whatever those jobs did.
    assert {"run-night", "promote", "pages"} <= set(check["needs"])
    assert check["if"].startswith("${{ always() &&") and "needs.run-night.outputs.overview_written == 'false'" in check["if"]
    assert check["steps"][-1]["run"].rstrip().endswith("exit 1")


def test_throughput_is_carried_point_for_point_from_a_v7_summary():
    """Each overview row's throughput columns are its summary point's (summary v7, #251), and a v6 summary's rows carry none."""
    for name, has in (("v7", True), ("v6", False)):
        src = REPO / "web" / "testdata" / f"render-fixture.{name}.summary.json"
        s = interned.load(src)
        doc = bo.build(s, _sha(src))
        want = [p for *_, t, p in bo.leaves(s) if not t.get("is_multinode")]
        assert len(want) == len(doc["points"])
        for r, p in zip(doc["points"], want):
            assert r[C["measured_tput_per_gpu"]] == (p.get("measured") or {}).get("tput_per_gpu")
            assert r[C["predicted_tput_per_gpu"]] == (p.get("predicted") or {}).get("tput_per_gpu")
            assert r[C["error_tput_pct"]] == (p.get("error_pct") or {}).get("tput")
            assert r[C["shape_tput"]] == (p.get("shape") or {}).get("tput")
        assert any(r[C["error_tput_pct"]] is not None for r in doc["points"]) == has


def test_the_estimates_throughput_is_carried_point_for_point():
    """blis estimate's throughput per GPU, its error and its shape are each row's summary point's (#251)."""
    s = _folded(throughput=True)
    doc = bo.build(s, "0" * 64)
    want = [p for *_, t, p in bo.leaves(s) if not t.get("is_multinode")]
    assert len(want) == len(doc["points"])
    for r, p in zip(doc["points"], want):
        assert r[C["estimate_tput_per_gpu"]] == (p.get("estimate") or {}).get("tput_per_gpu")
        assert r[C["estimate_error_tput_pct"]] == (p.get("estimate_error_pct") or {}).get("tput")
        assert r[C["estimate_shape_tput"]] == (p.get("estimate_shape") or {}).get("tput")
    assert sum(r[C["estimate_error_tput_pct"]] is not None for r in doc["points"]) == len(doc["points"])
    assert any(r[C["estimate_shape_tput"]] is not None for r in doc["points"])
