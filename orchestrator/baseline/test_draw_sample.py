"""The fixed fast-loop sample: proportional by stratum, a minimum each, the refused as strata of their own, reproducible from the seed."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import draw_sample as ds  # noqa: E402


def recs():
    out = []
    n = 0

    def add(count, **kw):
        nonlocal n
        for _ in range(count):
            n += 1
            out.append({"point_id": f"u{n:05d}", **kw})
    add(600, graded=True, engine="vllm", chip_family="blackwell", model_group="gpt-oss", conc_band="mid")
    add(300, graded=True, engine="vllm", chip_family="hopper", model_group="llama-3.3", conc_band="low")
    add(20, graded=True, engine="sglang", chip_family="blackwell", model_group="qwen", conc_band="high")
    add(2, graded=True, engine="sglang", chip_family="hopper", model_group="glm", conc_band="high")
    add(80, graded=False, reason="field_not_modelled")
    add(5, graded=False, reason="value_conflict")
    return out


def test_the_size_is_shared_out_in_proportion_with_a_minimum_and_the_refused_are_strata_of_their_own():
    rows, info = ds.draw(recs(), 100, 3, 7)
    assert len(rows) == 100
    got = {k: v for k, v in info["allocated"].items()}
    assert got["sglang/hopper/glm/high"] == 2                      # a stratum smaller than the minimum is taken whole
    assert got["refused/value_conflict"] == 3 and got["refused/field_not_modelled"] >= 7
    assert abs(got["vllm/blackwell/gpt-oss/mid"] - 100 * 600 / 1007) <= 4
    assert {r["answered"] for r in rows} == {True, False}


def test_the_same_records_and_seed_give_the_same_ids_and_another_seed_another_sample():
    a = [r["point_id"] for r in ds.draw(recs(), 100, 3, 7)[0]]
    assert a == [r["point_id"] for r in ds.draw(recs(), 100, 3, 7)[0]]
    assert a != [r["point_id"] for r in ds.draw(recs(), 100, 3, 8)[0]]
    assert a == [r["point_id"] for r in ds.draw(list(reversed(recs())), 100, 3, 7)[0]]     # the order of the records does not matter


def test_minimums_that_exceed_the_size_are_kept_and_nothing_is_drawn_twice():
    rows, info = ds.draw(recs(), 5, 3, 1)
    assert len(rows) == sum(min(n, 3) for n in info["sizes"].values())
    assert len({r["point_id"] for r in rows}) == len(rows)
