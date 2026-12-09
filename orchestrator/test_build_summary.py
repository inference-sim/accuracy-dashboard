"""Unit tests for the orchestrator's arithmetic -- the glue, not the science (RFC A4/A6).

Run: python3 -m pytest orchestrator/test_build_summary.py  (or: python3 orchestrator/test_build_summary.py)
"""
import json
import math
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(__file__))
import build_summary as bs  # noqa: E402


def test_point_mape_matches_metricscore_formula():
    # (pred/meas - 1)*100
    assert math.isclose(bs.point_mape(980.0, 821.0), (980 / 821 - 1) * 100)
    assert math.isclose(bs.point_mape(149.0, 160.0), (149 / 160 - 1) * 100)


def test_a_points_estimate_is_the_same_mape_arithmetic_against_a_different_figure():
    # Two points of one sweep: p1 has an estimate for ttft only (tpot's 0.0 is the "absent"
    # convention every other column here follows); p2 has no blis estimate at all (both 0.0).
    p1 = {"scenario": "s", "label": "l", "concurrency": 1, "tier": "all",
          "meas_ttft_us": 1000.0, "pred_ttft_us": 1100.0, "estimate_ttft_us": 900.0,
          "meas_tpot_us": 500.0, "pred_tpot_us": 550.0, "estimate_tpot_us": 0.0}
    p2 = {"scenario": "s", "label": "l", "concurrency": 2, "tier": "all",
          "meas_ttft_us": 1000.0, "pred_ttft_us": 1100.0, "estimate_ttft_us": 0.0,
          "meas_tpot_us": 500.0, "pred_tpot_us": 550.0, "estimate_tpot_us": 0.0}
    bs.enrich_points([p1, p2], {})
    n1, n2 = bs.point_node(p1), bs.point_node(p2)
    # ttft: (900/1000 - 1) * 100 = -10.0; tpot absent (0.0), so no tpot mape and no tpot_ms.
    assert n1["estimate"] == {"ttft_ms": 0.9, "tpot_ms": None}
    assert n1["estimate_error_pct"] == {"ttft": -10.0, "tpot": None}
    # A point with no blis estimate figure at all carries neither key -- "not yet scored by blis
    # estimate" reads as absent, never as a pair of nulls.
    assert "estimate" not in n2 and "estimate_error_pct" not in n2
    # predicted/error_pct (blis replay's own figure) is unaffected either way.
    assert n1["predicted"] == {"ttft_ms": 1.1, "tpot_ms": 0.55} == n2["predicted"]
    assert n1["error_pct"] == {"ttft": 10.0, "tpot": 10.0} == n2["error_pct"]


def test_estimate_shape_is_the_same_reanchored_sweep_arithmetic_worked_by_hand():
    # One sweep, three concurrencies. pred == meas throughout (full-run shape is a known 0 at
    # every surviving point, so this test's own numbers stay about estimate alone). tpot's
    # estimate is absent throughout (0.0), so only ttft's estimate_shape is exercised.
    # meas ttft: 1000, 1200, 1500 (relative to c1: 1, 1.2, 1.5).
    # estimate ttft: 800, 1000, 1100 (relative to c1: 1, 1.25, 1.375).
    pts = [
        {"scenario": "s", "label": "l", "concurrency": c, "tier": "all",
         "meas_ttft_us": meas, "pred_ttft_us": meas, "estimate_ttft_us": est,
         "meas_tpot_us": 1.0, "pred_tpot_us": 1.0, "estimate_tpot_us": 0.0}
        for c, meas, est in ((1, 1000.0, 800.0), (2, 1200.0, 1000.0), (4, 1500.0, 1100.0))
    ]
    bs.enrich_points(pts, {})
    n1, n2, n4 = (bs.point_node(p) for p in pts)
    assert "estimate_shape_reason" not in n1  # 3 points qualify (>= MIN_SHAPE_POINTS), never shapeless
    assert n1["estimate_shape"] == {"ttft": None, "tpot": None}  # the anchor, excluded by construction like shape's own
    # c2: (1.25 / 1.2 - 1) * 100 = 4.1667;  c4: (1.375 / 1.5 - 1) * 100 = -8.3333
    assert n2["estimate_shape"] == {"ttft": 4.1667, "tpot": None}
    assert n4["estimate_shape"] == {"ttft": -8.3333, "tpot": None}
    # The full-run shape (pred == meas throughout) is unaffected by any of this: 0 at both
    # surviving points, None at the anchor -- proof the two shapes are computed independently.
    assert n1["shape"] == {"ttft": None, "tpot": None}
    assert n2["shape"] == {"ttft": 0.0, "tpot": 0.0} == n4["shape"]


def test_point_mape_guards_nonpositive():
    assert bs.point_mape(100.0, 0.0) is None
    assert bs.point_mape(0.0, 100.0) is None
    assert bs.point_mape(-1.0, 100.0) is None


def test_shape_reanchors_both_sides_and_excludes_anchor():
    pts = [
        {"concurrency": 1, "pred_tpot_us": 100.0, "meas_tpot_us": 100.0},
        {"concurrency": 4, "pred_tpot_us": 220.0, "meas_tpot_us": 200.0},
        {"concurrency": 16, "pred_tpot_us": 400.0, "meas_tpot_us": 400.0},
    ]
    sh = bs.sweep_shape(pts, "tpot")
    assert sh[1] is None  # anchor excluded
    # c=4: pred_rel=2.2, meas_rel=2.0 -> (2.2/2.0 - 1)*100 = 10
    assert math.isclose(sh[4], 10.0)
    # c=16: pred_rel=4.0, meas_rel=4.0 -> 0
    assert math.isclose(sh[16], 0.0, abs_tol=1e-9)


def test_shape_none_when_fewer_than_three_points():
    pts = [
        {"concurrency": 1, "pred_tpot_us": 100.0, "meas_tpot_us": 100.0},
        {"concurrency": 4, "pred_tpot_us": 220.0, "meas_tpot_us": 200.0},
    ]
    assert bs.sweep_shape(pts, "tpot") == {}


def test_mean_abs_uses_absolute_values():
    m, n = bs.mean_abs([-10.0, 10.0, None, -20.0])
    assert n == 3
    assert math.isclose(m, (10 + 10 + 20) / 3)


def test_mean_abs_all_none():
    assert bs.mean_abs([None, None]) == (None, 0)


def test_tier_map_covers_signedprobe_strings():
    assert bs.TIER_MAP["ALL (approximate)"] == "all"
    assert bs.TIER_MAP["MEASURED-OR-RESOLVED"] == "measured_or_resolved"
    assert bs.TIER_MAP["STRICT"] == "measured_or_resolved"


def test_header_contract_rejects_renamed_columns():
    bad = ",".join(["scenario", "model", "gpu", "label", "concurrency",
                    "meas_tpot_us", "pred_tpot_us", "meas_ttft_us", "pred_ttft_us", "tier"])  # renamed last col
    with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as fh:
        fh.write(bad + "\n")
        fh.write("s.yaml,m,g,l,1,1,1,1,1,ALL (approximate)\n")
        path = fh.name
    try:
        raised = False
        try:
            bs.read_signedprobe_csv(path)
        except bs.ColumnContractError as e:
            raised = True
            assert "columns changed" in str(e)
        assert raised, "expected ColumnContractError on renamed header"
    finally:
        os.unlink(path)


def test_header_contract_rejects_empty_csv():
    with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as fh:
        path = fh.name
    try:
        raised = False
        try:
            bs.read_signedprobe_csv(path)
        except bs.ColumnContractError:
            raised = True
        assert raised
    finally:
        os.unlink(path)


def test_unscorable_rows_are_held_out_of_scoring():
    # signedprobe emits mtp points with tier UNSCORABLE; they must be returned separately and
    # never scored into the metrics (RFC §4.4 — not_scored:no_acceptance_rate).
    header = ",".join(bs.EXPECTED_HEADER)
    with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as fh:
        fh.write(header + "\n")
        fh.write("ok.yaml,m,b200,1k1k,1,7000,8000,160000,150000,0.0,0.0,ALL (approximate)\n")
        fh.write("mtp.yaml,m,b200,1k1k,1,7000,8000,160000,150000,0.0,0.0,UNSCORABLE\n")
        path = fh.name
    try:
        rows, unscorable = bs.read_signedprobe_csv(path)
        assert len(rows) == 1 and rows[0]["scenario"] == "ok.yaml"
        assert len(unscorable) == 1 and unscorable[0]["scenario"] == "mtp.yaml"
        assert rows[0]["tier"] == "all"
    finally:
        os.unlink(path)


def test_vllm_version_parser_handles_real_and_future_tags():
    # The real per-run vLLM version comes from the container image tag. Must handle the shapes
    # the dump actually carries AND degrade sensibly on unseen future formats (never crash).
    f = bs._parse_vllm_version
    assert f("vllm/vllm-openai:v0.21.0") == "0.21.0"
    assert f("vllm/vllm-openai:v0.31.0") == "0.31.0"       # a future on-target-ish version
    assert f("img:v0.20.1@sha256:deadbeef") == "0.20.1"    # digest stripped
    assert f("ghcr.io/x/vllm:0.33.2") == "0.33.2"          # no leading v
    assert f("img:v1.0.0-rc1") == "1.0.0"                  # future major
    assert f("img:nightly-abc123") == "nightly"
    assert f("img:deepseekv4-cu130") == "deepseekv4-cu130"  # custom build → raw tag, not invented
    assert f("img:v0.31.0-cu130") == "0.31.0"               # platform suffix dropped
    assert f("registry.io/team/vllm:v0.40.2") == "0.40.2"   # other registry, far-future
    assert f("") is None
    assert f(None) is None


def test_read_direct_versions_degrades_without_crashing():
    # A future dump/extractor shape must never crash the build — missing image, null, list,
    # a sweep with no scenario/label, no sweeps key: all skip gracefully.
    def w(doc):
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
            json.dump(doc, fh)
            path = fh.name
        try:
            return bs._read_direct_versions(path)
        finally:
            os.unlink(path)
    assert w({"sweeps": [{"scenario": "s.yaml", "label": "1k1k", "image": "vllm:v0.31.0"}]}) == {("s.yaml", "1k1k"): "0.31.0"}
    assert w({"sweeps": [{"scenario": "s.yaml", "label": "1k1k"}]}) == {}          # image missing
    assert w({"sweeps": [{"scenario": "s.yaml", "label": "1k1k", "image": None}]}) == {}  # null
    assert w({"sweeps": [{"scenario": "s.yaml", "label": "1k1k", "image": ["vllm:v0.31.0"]}]}) == {("s.yaml", "1k1k"): "0.31.0"}  # list
    assert w({"sweeps": [{"image": "vllm:v0.31.0"}]}) == {}                        # no scenario/label → skip, no crash
    assert w({"foo": 1}) == {}                                                     # no sweeps key
    assert bs._read_direct_versions("/no/such/file.json") == {}                   # missing file


def test_self_consistency_catches_tampering():
    flat = [
        {"tier": "all", "mape_ttft": 10.0, "mape_tpot": 5.0, "shape_ttft": 2.0, "shape_tpot": 1.0},
        {"tier": "all", "mape_ttft": 20.0, "mape_tpot": 15.0, "shape_ttft": 4.0, "shape_tpot": 3.0},
    ]
    totals = bs.metric_block_pair(flat)
    bs.assert_self_consistent(flat, totals)  # should pass
    totals["all"]["mape"]["tpot"] = 999.0  # tamper
    raised = False
    try:
        bs.assert_self_consistent(flat, totals)
    except AssertionError:
        raised = True
    assert raised


if __name__ == "__main__":
    import traceback
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except Exception:
            failed += 1
            print(f"FAIL {fn.__name__}")
            traceback.print_exc()
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    sys.exit(1 if failed else 0)
