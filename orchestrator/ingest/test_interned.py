"""A published summary stores each repeated fidelity block once (interned.py), and every reader gets the full document back."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import contract  # noqa: E402
import interned  # noqa: E402

BIG = [{"kind": "client_difference", "subject": f"s{i}", "detail": "x" * 40} for i in range(6)]


def point(n, subs):
    return {"point_id": f"p{n}", "fidelity": {"grade": "G4", "args": [{"name": "a", "match": "exact"}], "substitutions": subs,
                                              "blis_kernel_provenance": {"colocated": {"assumptions": ["y" * 300]}}}}


def summary(shared=True):
    pts = [point(i, BIG if shared else [{"kind": "k", "subject": str(i), "detail": "z" * 300}]) for i in range(5)]
    return {"schema_version": 3, "matrix": [{"level": "model", "rows": [{"rows": pts}]}], "not_scored": [{"point_id": "n"}]}


def test_a_summary_is_read_back_exactly_and_its_repeated_blocks_are_written_once():
    doc = summary()
    text = contract.published_dumps(doc)
    stored = json.loads(text)
    assert "interned" in stored and len(stored["interned"]) == 2          # one substitutions block, one provenance block
    assert len(text) < len(json.dumps(doc)) * 0.5
    assert interned.loads(text) == doc                                     # the schema's document, unchanged
    assert doc == summary()                                                # writing it did not alter the caller's copy


def test_distinct_blocks_each_keep_their_own_entry_and_short_ones_stay_in_the_point():
    doc = summary(shared=False)
    stored = json.loads(contract.published_dumps(doc))
    assert len(stored["interned"]) == 1 + 5                                # five distinct substitutions, one provenance
    assert stored["matrix"][0]["rows"][0]["rows"][0]["fidelity"]["args"] == [{"name": "a", "match": "exact"}]
    assert interned.loads(json.dumps(stored)) == doc


def test_a_file_that_is_not_a_summary_and_a_summary_written_before_the_encoding_are_left_as_they_are():
    backlog = {"top": [{"reason": "r", "points": 1}]}
    assert json.loads(contract.published_dumps(backlog)) == backlog
    old = summary()
    assert interned.expand(json.loads(json.dumps(old))) == old


def test_a_reference_the_table_lacks_is_refused_by_name():
    stored = json.loads(contract.published_dumps(summary()))
    stored["interned"].clear()
    try:
        interned.expand(stored)
    except ValueError as e:
        assert "table does not hold" in str(e)
    else:
        raise AssertionError("a dangling reference was read")
