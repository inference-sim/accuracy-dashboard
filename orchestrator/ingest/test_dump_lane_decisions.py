"""The dump lane and the decision cases: the lane's result keeps decision_cases.json with its other files, a night that reuses the
result reuses it, a result kept without it is scored again, and add_lane merges it with the API lane's.

Run: python3 -m pytest orchestrator/ingest/test_dump_lane_decisions.py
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
import contract as c  # noqa: E402
import decision_cases as dcs  # noqa: E402
import dump_lane as dl  # noqa: E402
from test_decisions_summary import cases_doc  # noqa: E402
from test_dump_lane import FIXTURE, KEY_ARGS, PIN, UNITS, FakePin, make_extract, other_units, scored_lane  # noqa: E402

DECISIONS = {**KEY_ARGS, "decisions": dcs.SCHEMA}


def write_cases(directory: Path, **row_over) -> dict:
    doc = cases_doc(directory, **row_over)
    (directory / dcs.FILE).write_text(c.canonical_dumps(doc) + "\n")
    return doc


def run_lane(tmp_path, monkeypatch, *, key_args, with_cases=True, force=False):
    FakePin(monkeypatch)
    ext = tmp_path / "ext"
    if not ext.exists():
        make_extract(ext, UNITS)
    calls = []

    def score(units_file, out):
        calls.append(1)
        shutil.copytree(other_units(FIXTURE, tmp_path / "scored"), out, dirs_exist_ok=True)
        shutil.rmtree(tmp_path / "scored")
        if with_cases:
            write_cases(out)
        return 0
    got = dl.night_lane(extract=ext, state=tmp_path / "state" / "dump", anchors=set(UNITS), key_args=key_args, force=force,
                        score=score, log=lambda m: None)
    return got, calls


def test_the_lane_keeps_its_decision_cases_and_the_next_night_reuses_them_without_scoring(tmp_path, monkeypatch):
    (state, lane, scored, _), calls = run_lane(tmp_path, monkeypatch, key_args=DECISIONS)
    assert scored and len(calls) == 1 and (state / dcs.FILE).is_file() and c.validate_dir(state) == []
    kept = (state / dcs.FILE).read_bytes()
    dl.pack(state)                                   # the nightly packs the two large files after the night, and unpacks them again
    (state2, _, scored, _), calls = run_lane(tmp_path, monkeypatch, key_args=DECISIONS)
    assert not scored and calls == [] and (state2 / dcs.FILE).read_bytes() == kept
    assert lane["key"]["decisions"] == dcs.SCHEMA


def test_a_result_kept_before_there_were_decision_cases_is_scored_again(tmp_path, monkeypatch):
    old = {k: v for k, v in DECISIONS.items() if k != "decisions"}
    (state, lane, _, _), _ = run_lane(tmp_path, monkeypatch, key_args=old, with_cases=False)
    assert lane["key"]["decisions"] == 0 and not (state / dcs.FILE).exists()
    (state, lane, scored, _), calls = run_lane(tmp_path, monkeypatch, key_args=DECISIONS)
    assert scored and len(calls) == 1 and (state / dcs.FILE).is_file() and lane["key"]["decisions"] == dcs.SCHEMA


def test_add_lane_merges_the_cases_of_the_two_lanes_and_the_summary_counts_both(tmp_path):
    lane = scored_lane(tmp_path)
    lane_doc = write_cases(lane, hardware="h200")
    base = tmp_path / "base"
    shutil.copytree(FIXTURE, base)
    base_doc = write_cases(base)
    dl.add_lane(base, lane)
    merged = json.loads((base / dcs.FILE).read_text())
    assert merged["scored"] == base_doc["scored"] + lane_doc["scored"]
    assert sum(len(g["points"]) for g in merged["groups"].values()) == 18      # two cases, nine points each
    assert c.validate_dir(base) == []
    summary = b2.build(base, generated_at="2026-11-01T00:00:00Z", evaluator_commit="t")
    counts = summary["decisions"]["counts"]
    assert counts["scored"] == summary["coverage"]["graded"] and counts["points"] == 18 and counts["cases"] == 2
    assert counts["points_from_api_lane"] == 9


def test_add_lane_gives_the_base_the_lanes_cases_when_the_api_lane_has_none(tmp_path):
    lane = scored_lane(tmp_path)
    lane_doc = write_cases(lane)
    base = tmp_path / "base"
    shutil.copytree(FIXTURE, base)
    dl.add_lane(base, lane)
    assert json.loads((base / dcs.FILE).read_text()) == lane_doc
    no_cases = tmp_path / "plain"
    shutil.copytree(FIXTURE, no_cases)
    dl.add_lane(no_cases, scored_lane(tmp_path / "again"))
    assert not (no_cases / dcs.FILE).exists()


def test_lanes_whose_cases_cannot_merge_stop_the_night(tmp_path):
    lane = scored_lane(tmp_path)
    write_cases(lane)
    base = tmp_path / "base"
    shutil.copytree(FIXTURE, base)
    bad = write_cases(base)
    bad["epsilon"] = 0.1
    (base / dcs.FILE).write_text(c.canonical_dumps(bad) + "\n")
    with pytest.raises(dl.LaneError, match="decision cases"):
        dl.add_lane(base, lane)
