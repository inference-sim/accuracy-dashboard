"""cli.py decide: decision_cases.json of a scored contract, built from its facets (no `blis front`); and the night's guard.

Run: python3 -m pytest orchestrator/ingest/test_decide_cli.py
"""
import csv
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(1, str(Path(__file__).resolve().parent.parent))
import cli  # noqa: E402
import contract as c  # noqa: E402
import decision_cases as dcs  # noqa: E402
from test_decision_cases import GRID, facets_of  # noqa: E402


def write_contract(tmp_path, facets, grade="G2"):
    d = tmp_path / "contract"
    d.mkdir()
    (d / c.FACETS_JSON).write_text(c.canonical_dumps(facets) + "\n")
    with open(d / c.POINTS_CSV, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=c.POINTS_HEADER)
        w.writeheader()
        for pid in facets:
            w.writerow({"point_id": pid, c.GRADE_COLUMN: grade})
    return d


def decide_args(d, **over):
    a = dict(contract=str(d), out=None, epsilon=0.05)
    a.update(over)
    return type("A", (), a)()


@pytest.fixture
def scored(tmp_path):
    return write_contract(tmp_path, facets_of(GRID))


def test_decide_writes_the_decision_cases_beside_the_contract(scored):
    assert cli.cmd_decide(decide_args(scored)) == 0
    doc = dcs.load(scored / dcs.FILE)
    case = doc["groups"]["qwen3.5|h100|fp8|8192x1024"]
    assert case["points"] and set(case) == {"points"}        # no `stage` key: the decision stage is gone
    assert "artifact" not in doc and doc["epsilon"] == 0.05
    assert doc["schema"] == dcs.SCHEMA
    assert dcs.document_problems(json.loads((scored / dcs.FILE).read_text())) == []


def test_decide_can_write_to_another_file(tmp_path, scored):
    assert cli.cmd_decide(decide_args(scored, out=str(tmp_path / "x.json"))) == 0
    assert (tmp_path / "x.json").is_file() and not (scored / dcs.FILE).exists()


def test_the_decide_command_and_the_score_flag_are_known_to_the_parser(scored, capsys):
    rc = cli.main(["decide", "--contract", str(scored)])
    assert rc == 0 and (scored / dcs.FILE).is_file()
    with pytest.raises(SystemExit):
        cli.main(["score", "--decisions"])          # known to the parser: it stops for the flags score requires, not for this one
    assert "--decisions" not in capsys.readouterr().err.split("required:")[-1]


def test_a_summary_with_decisions_over_api_points_is_not_a_base_for_a_merge():
    api = {"decisions": {"counts": {"points_from_api_lane": 4}}}
    dump_only = {"decisions": {"counts": {"points_from_api_lane": 0}}}
    assert cli.carries_api_decisions(api) is True
    assert cli.carries_api_decisions(dump_only) is False
    assert cli.carries_api_decisions({}) is False and cli.carries_api_decisions(None) is False
