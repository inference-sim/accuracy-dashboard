"""Support levels, the stewarded band and the paired supplement (design COV-14, COV-11, COV-9, D12, LIF-9, T-V4).

testdata/support-inputs.json is what inference-sim's TestStewardshipEndToEnd writes with `ledger support-inputs`: a fictional
steward of example-npu whose release grid example-npu-vllm-1 closed with 8 prospective anchor units and 4 missing points.
"""
from __future__ import annotations

import copy
from datetime import datetime, timezone
import hashlib
import json
import socket
import socketserver
import struct
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import jsonschema
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import candidate as cd  # noqa: E402
import levels as lv  # noqa: E402
import supplement as su  # noqa: E402

SCHEMA = json.loads((HERE.parent.parent / "schemas" / "support.v1.json").read_text())
E2E = json.loads((HERE / "testdata" / "support-inputs.json").read_text())
R = {"tag": "v1.1.0", "commit": E2E["commit"]}
R0 = {"tag": "v1.0.0", "commit": "0" * 40}
R00 = {"tag": "v0.9.0", "commit": "9" * 40}


def config(i: int) -> dict:
    return {"model": "tiny-llm", "tp": 1, "pp": 1, "dp": i + 1, "expert_parallel": False, "workload": "chatbot", "concurrency": 1}


def chip(*, steward=True, calibrated=False, grids=(), changed=(), landed=(), upgraded=False, candidates=()) -> dict:
    return {"chip": "example-npu", "engine": "vllm", "priced": True, "calibrated": {"holds": calibrated, "reason": "fixture"},
            "steward": {"organization": "Example Accelerators", "team": "example-accelerators/stewards", "refresh_window_releases": 1,
                        "active": True} if steward else None,
            "stewarded_sources": ["example-npu-data"] if steward else [], "prices_changed": list(changed),
            "steward_landed": list(landed), "engine_upgraded": upgraded, "release_grids": list(grids),
            "candidate_grids": list(candidates)}


def grid(n_units: int, n_missing: int = 0, gid="example-npu-vllm-1", judges=R, since=()) -> dict:
    return {"grid": gid, "judges": judges["tag"], "drawn_at": "2027-01-04T00:00:00Z", "deadline": "2027-03-05T00:00:00Z",
            "resolved": True, "closed": True, "prices_changed_since": list(since),
            "missing": [{"role_key": f"m{i}", "configuration": config(100 + i)} for i in range(n_missing)],
            "units": [{"unit_id": f"u{i}", "role_key": f"k{i}", "configuration": config(i), "url": f"https://data.example.com/{i}.json",
                       "sha256": "0" * 64} for i in range(n_units)]}


def supplement(g: dict, release_err: float, previous_err: float | None = None, release=R, previous=R0) -> dict:
    side = lambda e, i: {"grade": "G4", "error_pct": {"ttft": e + 0.1 * i, "tpot": -(e + 0.1 * i)}}  # noqa: E731
    return {"grid": g["grid"], "release": release, "previous": previous, "missing": g["missing"],
            "units": [{**{k: u[k] for k in ("unit_id", "role_key", "configuration")}, "release": side(release_err, i),
                       "previous": side(release_err if previous_err is None else previous_err, i)} for i, u in enumerate(g["units"])]}


def summary(points: list[tuple[str, str, float, str]]) -> dict:
    """A summary of points (chip, source, |error| %, grade), each its own role key, on one model and layout."""
    rows = [{"level": "point", "identity": {"hardware": c, "framework": "vllm", "source": s, "model": "m", "precision": "fp8",
                                            "benchmark_type": "single_turn", "configuration_hash": str(i)},
             "fidelity": {"grade": g}, "error_pct": {"ttft": e, "tpot": -e}} for i, (c, s, e, g) in enumerate(points)]
    return {"provenance": {"blis": {"release": R["tag"], "commit_sha": R["commit"]}}, "matrix": [{"level": "model", "model": "tiny-llm", "rows": [{"level": "topology", "label": "dp1 · ep1 · pp1 · tp1 · fp8", "rows": rows}]}]}


def inputs(*chips) -> dict:
    return {"kind": "SupportInputs", "release": R["tag"], "commit": R["commit"], "previous": R0["tag"], "min_points": 10, "margin_pct": 0, "error_bound_pct": 20, "chips": list(chips)}


def one(c, *, points=(), sups=None, refresh=(), previous=None) -> tuple[dict, dict]:
    doc = lv.build(inputs(c), summary(list(points)), R, sups or {}, list(refresh), previous)
    jsonschema.validate(doc, SCHEMA)
    return doc["levels"][0], doc


def independent(err: float, n: int = 10, grade="G2"):
    return [("example-npu", "inferencex", err + 0.01 * i, grade) for i in range(n)]


def test_each_level_condition():
    g = grid(10)
    cases = {
        "priced": (chip(steward=False), {}),
        "calibrated": (chip(steward=False, calibrated=True), {}),
        "validated": (chip(steward=False), {"points": independent(5)}),
        "independent above the bound": (chip(steward=False, calibrated=True), {"points": independent(30)}),
        "graded G5 do not count": (chip(steward=False), {"points": independent(5, grade="G5")}),
        "steward-checked, stewarded units only": (chip(grids=[g]), {"sups": {g["grid"]: supplement(g, 5)}}),
        "stewarded above the bound": (chip(grids=[g]), {"sups": {g["grid"]: supplement(g, 30)}}),
    }
    want = {"priced": ("priced", "registry"), "calibrated": ("calibrated", "registry"), "validated": ("validated", "independent"),
            "independent above the bound": ("calibrated", "independent"), "graded G5 do not count": ("priced", "registry"),
            "steward-checked, stewarded units only": ("steward-checked", "stewarded"), "stewarded above the bound": ("priced", "stewarded")}
    for name, (c, kw) in cases.items():
        e, _ = one(c, **kw)
        assert (e["level"], e["evidence"]) == want[name], name
        assert e["judged"] == R and e["calibrated"]["reason"]


def test_independent_units_set_the_level_and_a_disagreement_opens_an_item():
    g = grid(10)
    e, doc = one(chip(grids=[g]), points=independent(40), sups={g["grid"]: supplement(g, 5)})
    assert (e["level"], e["evidence"]) == ("priced", "independent")
    assert [f["trigger"] for f in doc["findings"]] == ["disagreement"]


def test_a_missing_point_caps_the_level_and_counts_at_its_lanes_largest_error():
    g = grid(10, n_missing=1)
    g["missing"][0]["configuration"] = config(0)          # on the lane of unit 0, whose errors are 5 and 150 below
    s = supplement(g, 5)
    s["units"][0]["release"]["error_pct"] = {"ttft": 150.0, "tpot": 1.0}
    e, doc = one(chip(calibrated=True, grids=[g]), sups={g["grid"]: s})
    assert e["level"] == "calibrated" and e["band"]["missing"] == 1 and e["band"]["role_keys"] == 11
    assert e["judgments"][0]["missing"] == 1 and e["judgments"][0]["lanes"][0]["worse"]
    assert [f["trigger"] for f in doc["findings"]] == ["lane_regression"]
    by_key = {"a": [1.0], "b": [2.0]}
    assert lv.band([{"role_key": k, "lane": "L", "grade": "G1", "error_pct": {"ttft": v[0], "tpot": v[0]}} for k, v in by_key.items()],
                   [{"role_key": "m", "lane": "L"}], 3, "t")["metrics"]["ttft"]["median"] == 2.0
    assert lv.band([], [{"role_key": f"m{i}", "lane": "L"} for i in range(3)], 3, "t")["metrics"]["ttft"]["median"] == 100.0
    # A missing point on a lane whose largest error is above 100% stands at that error.
    assert lv.band([{"role_key": "k", "lane": "L", "grade": "G1", "error_pct": {"ttft": 150.0, "tpot": 150.0}}],
                   [{"role_key": "m", "lane": "L"}], 2, "t")["metrics"]["ttft"]["median"] == 150.0


def test_the_e2e_steward_publishes_its_band_and_caps_at_its_missing_points():
    c = next(c for c in E2E["chips"] if c["steward"])
    g = c["release_grids"][0]
    sups = {g["grid"]: {"grid": g["grid"], "release": R, "previous": R0, "missing": g["missing"], "units": [
        {**{k: u[k] for k in ("unit_id", "role_key", "configuration")}, "release": {"grade": "G4", "error_pct": {"ttft": 3.0, "tpot": 2.0}},
         "previous": {"grade": "G4", "error_pct": {"ttft": 3.0, "tpot": 2.0}}} for u in g["units"]]}}
    doc = lv.build(E2E, summary([]), R, sups, [], None)
    jsonschema.validate(doc, SCHEMA)
    lvl = {(e["chip"], e["engine"]): e for e in doc["levels"]}
    npu, h100 = lvl[("example-npu", "vllm")], lvl[("h100", "vllm")]
    assert npu["level"] == "priced" and npu["band"]["missing"] == 4 and npu["band"]["points"] == 8
    assert isinstance(npu["band"]["metrics"]["ttft"], dict) and npu["band"]["metrics"]["ttft"]["ci95"][1] >= 100
    assert h100["level"] == "priced" and h100["band"] is None and not h100["stewarded"]
    assert {f["trigger"] for f in doc["findings"]} == {"lane_regression"}  # the landed change is the steward's own: no prices_moved


def test_a_lane_worse_than_the_release_before_shows_a_regression():
    g = grid(10)
    e, doc = one(chip(grids=[g]), sups={g["grid"]: supplement(g, 15, previous_err=2)})
    assert e["level"] == "priced" and e["judgments"][0]["lanes"][0]["worse"]
    assert lv.lane_worse(supplement(g, 5)["units"], 0, "same") == []


def test_prices_moved_since_the_level_was_judged_cap_it_until_judged():
    prior = {"release": R0, "levels": [{"chip": "example-npu", "engine": "vllm", "level": "steward-checked", "judged": R0,
                                         "evidence": "stewarded", "prior": None}]}
    carried, _ = one(chip(), previous=prior)
    assert (carried["level"], carried["judged"]) == ("steward-checked", R0)
    again, _ = one(chip(), previous={"release": R, "levels": [carried]})          # the next night on the same release
    assert (again["level"], again["judged"]) == ("steward-checked", R0)
    moved, doc = one(chip(changed=["cost-model-example/x"]), previous=prior)
    assert (moved["level"], moved["judged"]) == ("priced", R) and [f["trigger"] for f in doc["findings"]] == ["prices_moved"]
    lowered, _ = one(chip(changed=["lowering of vllm"]), previous=prior)
    assert lowered["level"] == "priced"


def test_only_the_support_json_of_this_release_or_the_one_before_carries_a_level():
    kept = {"release": R00, "levels": [{"chip": "example-npu", "engine": "vllm", "level": "steward-checked", "judged": R00,
                                        "evidence": "stewarded", "prior": None}]}
    e, _ = one(chip(), previous=kept)          # the inputs judge v1.1.0 against v1.0.0; the kept file is v0.9.0's
    assert (e["level"], e["judged"], e["prior"]) == ("priced", R, None)


def test_a_clean_grid_too_small_to_judge_leaves_the_carry_over_and_one_that_judged_the_prices_does_not():
    prior = {"release": R0, "levels": [{"chip": "example-npu", "engine": "vllm", "level": "steward-checked", "judged": R0,
                                         "evidence": "stewarded", "prior": None}]}
    small, wide = grid(3), grid(10)
    for g in (None, small):                     # no grid, then a clean grid of 3 role keys under min_points 10
        e, _ = one(chip(grids=[g] if g else []), sups={g["grid"]: supplement(g, 5)} if g else {}, previous=prior)
        assert (e["level"], e["judged"], e["evidence"]) == ("steward-checked", R0, "stewarded")
        assert e["reason"].startswith("the release moved no price") and (g is None) == ("too few points" not in e["reason"])
    e, _ = one(chip(grids=[small]), sups={small["grid"]: supplement(small, 5)})
    assert e["level"] == "priced" and "too few points" in e["reason"]
    e, _ = one(chip(grids=[wide]), sups={wide["grid"]: supplement(wide, 30)}, previous=prior)   # judged, outside the bound
    assert (e["level"], e["judged"]) == ("priced", R) and "not within the 20% bound" in e["reason"]
    e, _ = one(chip(grids=[wide]), sups={wide["grid"]: supplement(wide, 15, previous_err=2)}, previous=prior)
    assert (e["level"], e["judged"]) == ("priced", R) and "regression" in e["reason"]


def test_a_band_whose_median_is_within_the_bound_but_whose_interval_is_not_supports_no_level():
    errs = [12.0] * 6 + [60.0] * 4     # median 12; resampled role keys put the upper end of the interval at 60
    g = grid(10)
    s = supplement(g, 0)
    for u, x in zip(s["units"], errs):
        u["release"]["error_pct"] = u["previous"]["error_pct"] = {"ttft": x, "tpot": x}
    e, _ = one(chip(grids=[g]), sups={g["grid"]: s})
    assert e["band"]["metrics"]["ttft"]["median"] <= 20 < e["band"]["metrics"]["ttft"]["ci95"][1] and e["level"] == "priced"
    pts = [("example-npu", "inferencex", x + 0.01 * i, "G2") for i, x in enumerate(errs)]
    e, _ = one(chip(steward=False), points=pts)
    assert e["independent"]["metrics"]["ttft"]["median"] <= 20 < e["independent"]["metrics"]["ttft"]["ci95"][1]
    assert e["level"] == "priced"


def test_a_lapsed_refresh_changes_the_level_and_says_so():
    g = grid(10)
    lapsed = [{"number": 1, "chip": "example-npu", "engine": "vllm", "trigger": "fit_available", "lapsed": True}]
    e, _ = one(chip(grids=[g]), sups={g["grid"]: supplement(g, 5)}, refresh=lapsed)
    assert e["level"] == "priced" and e["refresh_lapsed"]
    prior = {"release": R0, "levels": [{"chip": "example-npu", "engine": "vllm", "level": "steward-checked", "judged": R0,
                                         "evidence": "stewarded", "prior": None}]}
    e, _ = one(chip(), refresh=lapsed, previous=prior)
    assert e["level"] == "priced"
    e, _ = one(chip(), previous={"release": R, "levels": [e]})            # the item closed: the next night carries again
    assert (e["level"], e["judged"]) == ("steward-checked", R0)


def test_a_role_key_of_five_identical_points_is_no_narrower_than_one():
    one_each = {f"k{i}": [float(i)] for i in range(12)}
    five_each = {k: v * 5 for k, v in one_each.items()}
    a, b = lv.median_interval(one_each, "x")[1], lv.median_interval(five_each, "x")[1]
    assert b[1] - b[0] >= a[1] - a[0]


def test_no_stewarded_point_is_in_the_headline_and_the_band_changes_no_score():
    with pytest.raises(ValueError, match="never in the headline"):
        lv.build(inputs(chip()), summary([("example-npu", "example-npu-data", 5, "G2")]), R, {}, [], None)
    s = summary(independent(5))
    before = json.dumps(s, sort_keys=True)
    g = grid(10)
    lv.build(inputs(chip(grids=[g])), s, R, {g["grid"]: supplement(g, 5)}, [], None)
    assert json.dumps(s, sort_keys=True) == before


def test_required_lists_the_stewarded_chips_dashboard_points():
    doc = lv.build(inputs(chip()), summary(independent(5) + [("h100", "inferencex", 5, "G2")]), R, {}, [], None)
    assert doc["required"]["requirements"] == [{"chip": "example-npu", "engine": "vllm", "model": "tiny-llm",
                                                "layout": {"dp": 1, "expert_parallel": False, "pp": 1, "tp": 1}, "from": "a dashboard point"}]


def test_an_inferencex_label_names_its_catalog_chip():
    pts = lv.summary_points(summary([("gb200", "inferencex", 5, "G2"), ("h100", "inferencex", 5, "G2"), ("tpu", "inferencex", 5, "G2")]),
                            {"gb200-nvl72", "h100"})
    assert [p["chip"] for p in pts] == ["gb200-nvl72", "h100", "tpu"]


def test_the_supplement_scores_each_unit_against_both_releases_by_their_own_builds():
    g = grid(3)
    data = {"kind": "StewardshipMeasurement", "configuration": config(0), "requests": [{"input_tokens": 8, "output_tokens": 4}],
            "ttft_mean_ms": 10.0, "tpot_mean_ms": 2.0}
    raw = json.dumps(data).encode()
    g["units"][0]["sha256"] = hashlib.sha256(raw).hexdigest()
    other = json.dumps({**data, "configuration": config(9)}).encode()
    g["units"][1]["sha256"] = hashlib.sha256(other).hexdigest()
    files = {g["units"][0]["url"]: raw, g["units"][1]["url"]: other, g["units"][2]["url"]: raw}
    seen = []

    def sim(unit, d, chip_, engine, build, work):
        seen.append((unit["unit_id"], build["tag"]))
        return {"grade": "G4", "error_pct": {"ttft": 1.0, "tpot": 1.0}}
    builds = [{"tag": t["tag"], "commit": t["commit"], "blis": f"/b/{t['tag']}"} for t in (R, R0)]
    doc = su.score_grid(g, "example-npu", "vllm", *builds, Path("/nonexistent"), fetcher=files.__getitem__, sim=sim)
    assert seen == [("u0", "v1.1.0"), ("u0", "v1.0.0")]
    assert "another configuration" in doc["units"][1]["not_scored"] and "not to its pin" in doc["units"][2]["not_scored"]
    assert doc["release"] == R and doc["previous"] == R0
    with pytest.raises(ValueError, match="deadline"):
        su.score_grid({**g, "closed": False}, "example-npu", "vllm", *builds, Path("."), sim=sim)
    # A build that fails on a unit leaves that side null with the reason; the other side and the other units are scored.
    def failing(unit, d, chip_, engine, build, work):
        if build["tag"] == R0["tag"]:
            raise su.bc.CommandError("blis catalog resolve --chip example-npu reports no packaging")
        raise subprocess.TimeoutExpired("blis", 3600)
    u = su.score_grid(g, "example-npu", "vllm", *builds, Path("/nonexistent"), fetcher=files.__getitem__, sim=failing)["units"][0]
    assert u["release"] is None and "timed out" in u["release_failed"]
    assert u["previous"] is None and "no packaging" in u["previous_failed"]
    # Only https is fetched; a 4xx is not scored, and a network failure writes nothing, so the grid is tried again.
    assert "not an https URL" in su.score_units([{**g["units"][0], "url": "file:///etc/passwd"}], "example-npu", "vllm", {}, Path("."),
                                                fetcher=files.__getitem__)[0]["not_scored"]

    def http(code):
        def f(url):
            raise urllib.error.HTTPError(url, code, "x", {}, None)
        return f
    assert "HTTP 404" in su.score_units(g["units"][:1], "example-npu", "vllm", {}, Path("."), fetcher=http(404))[0]["not_scored"]
    with misbehaving_host() as host:
        # A real local host that drops the connection, resets it, or cuts the body short, read as fetch reads a file.
        real = [lambda url, m=m: urllib.request.urlopen(f"{host}/{m}", timeout=10).read() for m in ("drop", "reset", "short")]
        fetchers = [http(503), lambda url: (_ for _ in ()).throw(urllib.error.URLError("name resolution failed")),
                    lambda url: (_ for _ in ()).throw(TimeoutError("timed out")), *real]
        for fetcher in fetchers:
            _retry_cut_over(g, builds, sim, fetcher)
    text = su.scenario(config(0) | {"tp": 4}, "example-npu", "vllm", {"gpus_per_node": 8}, 4096)
    assert "hardware: example-npu" in text and "tp: 4" in text and "max_model_len: 4096" in text and "gpus_per_node" not in text


def _retry_cut_over(g, builds, sim, fetcher):
    """Within RETRY_DAYS of the deadline a host failure leaves the grid for the next night; after, its units are not scored."""
    with pytest.raises(su.Retry):
        su.score_grid(g, "example-npu", "vllm", *builds, Path("."), fetcher=fetcher, sim=sim, now=datetime(2027, 3, 11, 23, tzinfo=timezone.utc))
    # RETRY_DAYS (7) after the deadline (2027-03-05), a host that still fails leaves its units not scored, so the grid is judged.
    late = su.score_grid(g, "example-npu", "vllm", *builds, Path("."), fetcher=fetcher, sim=sim, now=datetime(2027, 3, 12, tzinfo=timezone.utc))
    assert all("not_scored" in u for u in late["units"]), late["units"]


class _Host(socketserver.BaseRequestHandler):
    """Answers a request by its path: drop closes with no response, reset aborts the connection, short sends half a body."""

    def handle(self):
        mode = self.request.recv(4096).split(b" ")[1].strip(b"/")
        if mode == b"reset":
            self.request.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        elif mode == b"short":
            self.request.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\n{\"half\":")


class misbehaving_host:
    def __enter__(self):
        self.server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), _Host)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return f"http://127.0.0.1:{self.server.server_address[1]}"

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()


def test_the_judgments_are_what_inference_sims_carry_forward_reads():
    g = grid(10, n_missing=1)
    e, _ = one(chip(grids=[g]), sups={g["grid"]: supplement(g, 5)})
    j = copy.deepcopy(e["judgments"][0])
    assert set(j) == {"kind", "grid", "release", "previous", "missing", "not_scored", "unpaired", "lanes"} and j["kind"] == "ReleaseGridJudgment"
    assert set(j["lanes"][0]) == {"lane", "worse"}


WEB_FIXTURE = HERE.parent.parent / "web" / "testdata" / "support-1.fixture.json"


def _web_doc() -> dict:
    g = grid(10)
    stewarded = chip(grids=[g])
    priced = {**chip(steward=False), "chip": "h100"}
    pts = [("h100", "inferencex", e, g_) for _, _, e, g_ in independent(5)]
    return lv.build(inputs(stewarded, priced), summary(pts), R, {g["grid"]: supplement(g, 5)}, [], None)


def test_the_web_fixture_is_what_levels_py_writes():
    want = json.loads(json.dumps(_web_doc(), sort_keys=True))
    jsonschema.validate(want, SCHEMA)
    assert json.loads(WEB_FIXTURE.read_text()) == want, f"regenerate {WEB_FIXTURE} from _web_doc()"


def test_a_unit_not_scored_or_not_replayed_is_a_missing_point_never_dropped():
    g = grid(10)
    s = supplement(g, 5)
    s["units"][0] = {k: s["units"][0][k] for k in ("unit_id", "role_key", "configuration")} | {"not_scored": "hash"}
    s["units"][1]["previous"] = None
    e, doc = one(chip(calibrated=True, grids=[g]), sups={g["grid"]: s})
    assert e["band"]["missing"] == 2 and e["band"]["points"] == 8 and e["band"]["role_keys"] == 10
    j = e["judgments"][0]
    assert e["level"] == "calibrated" and (j["missing"], j["not_scored"]) == (0, 2) and j["lanes"][0]["worse"]
    assert [f["trigger"] for f in doc["findings"]] == ["lane_regression"]


def test_a_lapse_is_keyed_by_chip_and_engine():
    g = grid(10)
    other = [{"number": 1, "chip": "example-npu", "engine": "sglang", "trigger": "fit_available", "lapsed": True}]
    e, _ = one(chip(grids=[g]), sups={g["grid"]: supplement(g, 5)}, refresh=other)
    assert e["level"] == "steward-checked" and not e["refresh_lapsed"]
    record = [{"number": 2, "chip": "example-npu", "engine": "", "trigger": "team_missing", "lapsed": True}]
    e, _ = one(chip(grids=[g]), sups={g["grid"]: supplement(g, 5)}, refresh=record)
    assert e["level"] == "priced" and e["refresh_lapsed"]   # a record-level item lapses every engine of the chip


def test_the_latest_closed_grid_with_no_price_moved_since_judges_and_names_its_release():
    old = grid(10, gid="example-npu-vllm-1", judges=R0)
    moved = grid(10, gid="example-npu-vllm-2", judges=R0, since=["cost-model-example/x"])
    sups = {old["grid"]: supplement(old, 5, release=R0, previous=R00), moved["grid"]: supplement(moved, 5, release=R0, previous=R00)}
    e, _ = one(chip(grids=[old, moved]), sups=sups)
    assert (e["level"], e["judged"]) == ("steward-checked", R0) and "example-npu-vllm-1" in e["reason"]
    assert [j["grid"] for j in e["judgments"]] == ["example-npu-vllm-1", "example-npu-vllm-2"]
    assert e["judgments"][0]["release"] == R0["tag"] and e["judgments"][0]["previous"] == R00["tag"]
    bad = supplement(moved, 40, previous_err=2, release=R0, previous=R00)
    e, _ = one(chip(grids=[old, moved]), sups={**sups, moved["grid"]: bad})
    assert e["level"] == "steward-checked"                 # a grid whose release priced the chip otherwise is no evidence
    e, _ = one(chip(grids=[old, {**moved, "prices_changed_since": []}]), sups={**sups, moved["grid"]: bad})
    assert e["level"] == "priced"                          # the latest one is


def test_the_release_must_be_the_one_the_summary_scored():
    s = summary([])
    s["provenance"]["blis"]["release"] = "v0.9.0"
    with pytest.raises(ValueError, match="not the release the summary scored"):
        lv.build(inputs(chip()), s, R, {}, [], None)
    with pytest.raises(ValueError, match="not the release the summary scored"):
        lv.build(inputs(chip()), summary([]), R0 | {"commit": R["commit"]}, {}, [], None)


def test_a_candidate_grid_publishes_its_missing_points_only_as_a_count():
    rel, cand = grid(10, n_missing=1), grid(10, gid="example-npu-vllm-2")
    cand_in = {"grid": cand["grid"], "candidate": "example-npu-fit-1", "set": "cost-model-example", "closed": True,
               "missing": 2, "units": cand["units"]}
    e, doc = one(chip(grids=[rel], candidates=[cand_in]), sups={rel["grid"]: supplement(rel, 5)})
    assert e["candidate_grids"] == [{"grid": cand["grid"], "closed": True, "missing": 2}]
    assert e["release_grids"][0]["missing"] == [rel["missing"][0]["configuration"]]
    text = json.dumps(doc)
    assert all(json.dumps(u["configuration"]) not in text for u in cand["units"][1:])   # unit 0's configuration is the release grid's too
    assert "example-npu-fit-1" not in text


def test_an_engine_upgrade_that_makes_a_lane_worse_is_its_own_trigger():
    g = grid(10)
    sups = {g["grid"]: supplement(g, 15, previous_err=2)}
    _, doc = one(chip(grids=[g], upgraded=True), sups=sups)
    assert [f["trigger"] for f in doc["findings"]] == ["engine_upgrade"]
    _, doc = one(chip(grids=[g]), sups=sups)
    assert [f["trigger"] for f in doc["findings"]] == ["lane_regression"]
    old = grid(10, judges=R0)
    _, doc = one(chip(grids=[old], upgraded=True), sups={old["grid"]: supplement(old, 15, previous_err=2, release=R0, previous=R00)})
    assert [f["trigger"] for f in doc["findings"]] == ["lane_regression"]   # the upgrade is this release's; the grid judged another


VALUES = "a" * 64


def _candidate_world(n=10, missing=0):
    g = grid(n, gid="example-npu-vllm-2")
    files = {}
    for u in g["units"]:
        raw = json.dumps({"kind": "StewardshipMeasurement", "configuration": u["configuration"],
                          "requests": [{"input_tokens": 8, "output_tokens": 4}], "ttft_mean_ms": 10.0, "tpot_mean_ms": 2.0}).encode()
        u["sha256"] = hashlib.sha256(raw).hexdigest()
        files[u["url"]] = raw
    cg = {"grid": g["grid"], "candidate": "example-npu-fit-1", "set": "cost-model-example", "values_sha256": VALUES, "deadline": g["deadline"],
          "closed": True, "missing": missing,
          "units": g["units"]}
    return inputs(chip(candidates=[cg])), cg, files


def _sim(errors):
    def sim(unit, data, chip_, engine, build, work):
        e = errors(build["tag"], int(unit["unit_id"][1:]))
        return {"failed": "replay"} if e is None else {"grade": "G4", "error_pct": {"ttft": e, "tpot": e}}
    return sim


def test_the_steward_lanes_pass_only_a_candidate_that_improves_on_its_target_lane():
    base, cand = {"tag": "v1.1.0"}, {"tag": "v1.1.0+example-npu-fit-1"}
    run = lambda ins, f, errors, values=VALUES: cd.score(ins, "example-npu-fit-1", base, cand, values, Path("/x"), f.__getitem__,  # noqa: E731
                                                         _sim(errors))
    ins, cg, files = _candidate_world()
    better = lambda tag, i: (3.0 if "+" in tag else 5.0) + 0.1 * i  # noqa: E731
    doc = run(ins, files, better)
    assert doc == {"kind": "StewardLanes", "candidate": "example-npu-fit-1", "values_sha256": VALUES,
                   "lanes": [{"lane": "chip=example-npu engine=vllm", "passed": True}]}
    assert not run(ins, files, lambda tag, i: 5.0 + 0.1 * i)["lanes"][0]["passed"]   # not worse, but no better (VAL-6 Criteria)
    assert not run(ins, files, lambda tag, i: (30.0 if "+" in tag else 2.0) + 0.1 * i)["lanes"][0]["passed"]
    assert not run(ins, files, lambda tag, i: None if ("+" in tag and i == 0) else better(tag, i))["lanes"][0]["passed"]
    assert not run(ins, files, lambda tag, i: None if ("+" not in tag and i == 0) else better(tag, i))["lanes"][0]["passed"]
    assert not run(ins, {**files, cg["units"][0]["url"]: b"{}"}, better)["lanes"][0]["passed"]
    ins2, _, files2 = _candidate_world(missing=1)
    assert not run(ins2, files2, better)["lanes"][0]["passed"]
    with pytest.raises(ValueError, match="pre-registered"):
        run(ins, files, better, values="b" * 64)
    # A failing host is retried as the supplement's is: until RETRY_DAYS after the deadline (2027-03-05) the candidate is left for a
    # later night; after it, the unit is not scored and the lane cannot pass.
    def reset(url):
        if url == cg["units"][0]["url"]:
            raise ConnectionResetError("connection reset by peer")
        return files[url]
    def at(day):
        return cd.score(ins, "example-npu-fit-1", base, cand, VALUES, Path("/x"), reset, _sim(better), now=datetime(2027, 3, day, tzinfo=timezone.utc))
    with pytest.raises(su.Retry):
        at(11)
    assert not at(12)["lanes"][0]["passed"]
    ins["chips"][0]["candidate_grids"][0]["closed"] = False
    with pytest.raises(ValueError, match="deadline"):
        run(ins, files, better)


def test_the_lane_improves_only_when_holm_rejects_every_metric_at_the_one_sided_95_level():
    noise = [0.5, -1.2, 0.8, -0.3, 1.1, -0.9, 0.2, -0.6, 0.7, -0.4]   # per-key differences vary, so the BCa interval decides

    def units(ttft, tpot):
        return [{"role_key": f"k{i}", "candidate": {"error_pct": {"ttft": 10 + ttft + x, "tpot": 10 + tpot + x}},
                 "base": {"error_pct": {"ttft": 10.0, "tpot": 10.0}}} for i, x in enumerate(noise)]
    improved = lambda u: lv.lane_improved(u, "holm", new="candidate", old="base")  # noqa: E731
    assert improved(units(-1.5, -0.4))       # p = 1e-4 and 0.038: Holm rejects both (0.025, then 0.05)
    assert not improved(units(-0.4, -0.4))   # p = 0.036 and 0.038: each below 0.05, but Holm's first bound is 0.025
    assert not improved(units(-1.5, -0.3))   # p = 0.096 on TPOT: not at the one-sided 95% level
    assert not improved(units(-1.5, 1.0))    # TTFT improves while TPOT gets worse: the lane does not improve


def test_a_unit_the_release_before_cannot_price_stays_in_the_band_and_out_of_the_comparison():
    g = grid(10)
    s = supplement(g, 5)
    for u in s["units"]:
        u["previous"], u["previous_failed"] = None, "blis: the catalog has no model tiny-llm"
    e, doc = one(chip(grids=[g]), sups={g["grid"]: s})
    j = e["judgments"][0]
    assert e["level"] == "steward-checked" and e["band"]["metrics"]["ttft"]["median"] == 5.45 and e["band"]["missing"] == 0
    assert (j["missing"], j["not_scored"], j["unpaired"], j["lanes"][0]["worse"]) == (0, 0, 10, False) and not doc["findings"]
    s["units"][0]["release"], s["units"][0]["release_failed"] = None, "replay refused"   # the release's own failure regresses
    e, _ = one(chip(grids=[g]), sups={g["grid"]: s})
    j = e["judgments"][0]
    assert (j["not_scored"], j["unpaired"], j["lanes"][0]["worse"], e["level"]) == (1, 9, True, "priced")


def test_the_e2e_driver_writes_what_the_nightly_writes(tmp_path):
    sys.path.insert(0, str(HERE / "testdata"))
    import e2e_driver
    ins, cg, files = _candidate_world()
    rel = grid(10)
    for u in rel["units"]:
        u["sha256"], u["url"] = cg["units"][int(u["unit_id"][1:])]["sha256"], cg["units"][int(u["unit_id"][1:])]["url"]
    ins["chips"][0]["release_grids"] = [rel]
    data = {}
    for url, raw in files.items():
        p = tmp_path / f"{hashlib.sha256(url.encode()).hexdigest()}.json"
        p.write_bytes(raw)
        data[url] = str(p)
    (tmp_path / "inputs.json").write_text(json.dumps(ins))
    (tmp_path / "data.json").write_text(json.dumps(data))
    out = tmp_path / "out"
    assert e2e_driver.main(["--inputs", str(tmp_path / "inputs.json"), "--data", str(tmp_path / "data.json"),
                            "--release", f"{R['tag']}={R['commit']}", "--out", str(out)]) == 0
    lanes = json.loads((out / "lanes" / "example-npu-fit-1.json").read_text())
    assert lanes["candidate"] == "example-npu-fit-1" and lanes["lanes"][0]["passed"]
    j = json.loads((out / "judgments" / f"{rel['grid']}.json").read_text())
    assert (j["release"], j["previous"], j["lanes"][0]["worse"]) == (R["tag"], R0["tag"], False)
    support = json.loads((out / "support.json").read_text())
    assert support["levels"][0]["level"] == "steward-checked" and support["levels"][0]["band"]["role_keys"] == 10
