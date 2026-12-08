"""What the dashboard decides of a stated setting comes from the engine's field list alone (design COV-3), apart from exact
translations of how a run spells a setting: SGLang's `ep_size` equal to `tp_size` (the pool's expert parallelism) and a
variable a later release removed at its default.

Every test asserts the observable effect on a decided point (its reasons, its substitutions, where the value is written),
never the text of the source.

Run: python3 -m pytest orchestrator/ingest/test_sglang_exact_translations.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fields as fl  # noqa: E402
import settings as st  # noqa: E402
import sglang_settings as ss  # noqa: E402

PINNED = "1.0.0+c4af57ff93f3"
DECL = ss.load_declarations()


def _row(name, status, source="config"):
    ev = {"modelled": {"traces": ["config/testdata/serverargs.json"]}, "not_modelled": {"issue": "inference-sim/inference-sim#2460"}}[status]
    return {"name": name, "source": source, "status": status, "evidence": ev, "estimation": {"rule": "none"}}


def _list(engine, version, modelled=(), not_modelled=()):
    rows = [_row(n, "modelled") for n in modelled] + [_row(n, "not_modelled", "env" if n.isupper() else "config") for n in not_modelled]
    return fl.parse(json.dumps({"kind": "FieldList", "engine": {"kind": engine, "version": version},
                                "fields": sorted(rows, key=lambda r: (r["name"], r["source"]))}).encode())


def _decide(command: str, flist):
    readings = {"launch_config": ss.read_launch_command(command, DECL), "resolved_config": st.Reading()}
    merged = st.merge(readings, {}, ss.make_requested(DECL))
    return st.decide(merged, flist, "b200", None, names=ss.make_names(DECL, run_release=None, modelled_release=flist.engine["version"]))


# ---------------------------------------------------------------- the field list decides

@pytest.mark.parametrize("flags,names", [
    ("--scheduler-recv-interval 10", ["scheduler_recv_interval"]),
    ("--speculative-algorithm EAGLE --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4",
     ["speculative_algorithm", "speculative_num_steps", "speculative_eagle_topk", "speculative_num_draft_tokens"]),
])
def test_a_stated_field_the_list_marks_not_modelled_with_no_rule_refuses_the_point_whatever_the_field(flags, names):
    c = _decide(f"python3 -m sglang.launch_server --tp-size 4 {flags}", _list("sglang", PINNED, modelled=["tp_size"], not_modelled=names))
    assert sorted(c.reasons) == sorted(f"field_not_modelled:{n}" for n in names)
    assert c.substitutions == []


def test_a_stated_quantization_or_backend_the_list_covers_is_carried_as_the_run_set_it():
    flist = _list("sglang", PINNED, modelled=["attention_backend", "quantization"])
    c = _decide("python3 -m sglang.launch_server --attention-backend trtllm_mha --quantization fp8", flist)
    assert c.reasons == [] and c.substitutions == []
    assert c.mapped["engine.attention_backend"][1] == "trtllm_mha" and c.mapped["engine.quantization"][1] == "fp8"


def test_a_stated_compressed_attention_backend_is_not_rewritten_to_a_value_the_engine_refuses():
    c = _decide("python3 -m sglang.launch_server --attention-backend compressed", _list("sglang", PINNED, modelled=["attention_backend"]))
    assert c.mapped["engine.attention_backend"][1] == "compressed"


def test_a_stated_kv_offloading_size_is_refused_by_name_while_the_list_does_not_model_it():
    flist = _list("vllm", "0.33.0", not_modelled=["kv_offloading_size"])
    r = st.Reading()
    r.add("kv_offloading_size", 550.0)
    c = st.decide(st.merge({"launch_config": r}, {}), flist, "b200", None)
    assert c.reasons == ["field_not_modelled:kv_offloading_size"]
    assert not any(k.startswith("kv_transfer_config") for k in c.settings)


# ---------------------------------------------------------------- the removed spec-v2 variable

def test_the_removed_spec_v2_variable_at_its_default_is_named_and_left_out_and_a_stated_zero_is_not():
    flist = _list("sglang", PINNED, modelled=["tp_size"])
    c = _decide("export SGLANG_ENABLE_SPEC_V2=1\npython3 -m sglang.launch_server --tp-size 4", flist)
    assert c.reasons == []
    (sub,) = c.substitutions
    assert sub["kind"] == "estimated" and sub["subject"] == "env.SGLANG_ENABLE_SPEC_V2"
    assert "left out of the scenario" in sub["detail"] and "env.SGLANG_ENABLE_SPEC_V2" not in c.settings
    c0 = _decide("export SGLANG_ENABLE_SPEC_V2=0\npython3 -m sglang.launch_server --tp-size 4", flist)
    assert c0.reasons == ["field_not_in_release:env.SGLANG_ENABLE_SPEC_V2"]


# ---------------------------------------------------------------- expert parallelism is the pool's layout

def _ep(tp, ep, dp=1):
    cmd = f"python3 -m sglang.launch_server --tp-size {tp} --ep-size {ep} --dp-size {dp}"
    return _decide(cmd, _list("sglang", PINNED, modelled=["tp_size", "dp_size"], not_modelled=["ep_size"]))


def test_an_ep_size_that_spans_the_tensor_parallel_group_is_the_pools_expert_parallelism():
    c = _ep(8, 8)
    assert c.reasons == [] and c.mapped["parallel.enable_expert_parallel"][1] is True
    assert "engine.ep_size" not in c.mapped and c.substitutions == []


@pytest.mark.parametrize("tp,ep,dp", [(8, 4, 1), (4, 8, 1), (8, 8, 2)])
def test_an_ep_size_that_is_not_the_whole_tensor_parallel_group_stays_refused(tp, ep, dp):
    assert _ep(tp, ep, dp).reasons == ["field_not_modelled:ep_size"]


def test_an_ep_size_of_one_is_the_default_and_not_a_request():
    c = _ep(8, 1)
    assert c.reasons == [] and "parallel.enable_expert_parallel" not in c.mapped
