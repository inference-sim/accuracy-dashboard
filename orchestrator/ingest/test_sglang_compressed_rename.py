"""`attention_backend: compressed`, which SGLang 1.0 removed for `dsv4`, is read as dsv4 for a run of an earlier release and the
point names the substitution. `compressed` was DeepSeek V4's own deprecated alias of dsv4 from the commit that introduced the
backend (#23882, 35870d55aca), and SGLang's own startup rewrote it, so the run served dsv4.

Run: python3 -m pytest orchestrator/ingest/test_sglang_compressed_rename.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import check_value_renames as cvr  # noqa: E402
import settings as st  # noqa: E402
import sglang_settings as ss  # noqa: E402
import test_sglang_value_renames as vr  # noqa: E402

CURRENT = "1.0.0+c4af57ff93f3"
FIELDS = ("attention_backend", "decode_attention_backend", "prefill_attention_backend", "speculative_draft_attention_backend")


def _read(field, run_release, modelled=CURRENT, value="compressed"):
    got = st.translate_renamed_values({field: st.Setting(path=field, value=value, requested=True)}, ss.VALUE_RENAMES,
                                      run_release, modelled)
    return got[field]


@pytest.mark.parametrize("field", FIELDS)
def test_a_run_of_an_earlier_release_that_stated_compressed_served_dsv4_and_the_point_names_it(field):
    s = _read(field, "0.5.12")
    assert s.value == "dsv4"
    assert f"{field} compressed -> dsv4" in s.translated and "Deprecated alias" in s.translated


@pytest.mark.parametrize("run", ["1.0.0", "1.0.0+c4af57ff93f3", "1.1.0"])
def test_a_run_of_the_release_that_removed_it_is_not_translated(run):
    assert _read("attention_backend", run).value == "compressed"


def test_a_simulator_that_still_takes_compressed_is_not_asked_for_dsv4():
    assert _read("attention_backend", "0.5.12", modelled="0.5.23").value == "compressed"


def test_another_value_and_the_other_rename_are_unchanged():
    assert _read("attention_backend", "0.5.12", value="fa3").value == "fa3"
    assert _read("attention_backend", "0.5.12", value="nsa").value == "dsa"
    assert _read("attention_backend", "0.5.12", value="tokenspeed_mla").value == "tokenspeed_mla"      # a different kernel: not a rename


def test_the_stated_value_reaches_the_decided_point_as_a_named_resolved_differs():
    flist = vr._kit(CURRENT).field_list
    from test_stated_rules import _decide
    c = _decide("python3 -m sglang.launch_server --attention-backend compressed", flist, release="0.5.12")
    assert c.mapped["engine.attention_backend"][1] == "dsv4"
    (sub,) = [s for s in c.substitutions if s["subject"] == "attention_backend"]
    assert sub["kind"] == "resolved_differs" and "compressed -> dsv4" in sub["detail"]


def test_the_table_is_what_sglangs_removal_table_says_of_it_and_tokenspeed_is_still_excluded():
    removed = cvr.removed_choices(vr.CHOICES)
    assert cvr.problems(removed) == []
    assert ("attention_backend", "tokenspeed_mla") in ss.NOT_RENAMES and ("attention_backend", "compressed") not in ss.NOT_RENAMES
    wrong = [dict(r, to="dsa") if r["from"] == "compressed" else r for r in ss.VALUE_RENAMES]
    assert any("compressed as dsa" in p for p in cvr.problems(removed, wrong))
