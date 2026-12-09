"""The MoE and attention backend the engine's own start-up lines name (design 11.2/11.3): stated where the field list covers
the value for the part, otherwise named as "backend not modelled", never read from a log the dump kept in part."""
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fields as fl  # noqa: E402
import settings as st  # noqa: E402
import stand_in_facts as sif  # noqa: E402

MOE = {"name": "moe_backend", "source": "config", "status": "not_modelled", "evidence": {"issue": "o/r#1"},
       "estimation": {"rule": "none", "approximates": {
           "mode": {"moe_backend": None}, "evidence": "priced by weight format", "differs": "its own ramp",
           "when": [{"value_in": ["flashinfer_trtllm", "marlin"], "compute_capability": {"gte": "10.0", "lt": "11.0"}}]}}}
ATT = {"name": "attention_backend", "source": "config", "status": "not_modelled", "evidence": {"issue": "o/r#2"},
       "estimation": {"rule": "leave_unset"}}
FIELDS = fl.parse(json.dumps({"kind": "FieldList", "engine": {"kind": "vllm", "version": "0.33.0"}, "fields": [ATT, MOE]}))

NEW = ("(Worker_TP0 pid=1) INFO 06-16 [mxfp8.py:120] Using 'DEEPGEMM' MxFp8 MoE backend.\n"
       "(Worker_TP0 pid=1) INFO 06-16 [cuda.py:378] Using FLASHINFER attention backend out of potential backends: ['FLASHINFER'].\n"
       "(Worker_TP0 pid=1) INFO 06-16 [cuda.py:433] Using backend AttentionBackendEnum.FLASH_ATTN for vit attention\n")
OLD = ("(Worker_TP0 pid=1) INFO 04-17 [fp8.py:396] Using FLASHINFER_TRTLLM Fp8 MoE backend out of potential backends: ['AITER'].\n"
       "(Worker_TP1 pid=2) INFO 04-17 [fp8.py:396] Using FLASHINFER_TRTLLM Fp8 MoE backend out of potential backends: ['AITER'].\n")


def _decide(log, capability="10.0", complete=True, passed=None):
    rd = st.read_all(log, None, complete)[0]
    for k, v in (passed or {}).items():
        rd["launch_config"].add(k, v)
    return st.decide(st.merge(rd, {}), FIELDS, "b200", sif.facts_of(8, capability))


def test_both_spellings_of_the_moe_line_and_the_attention_line_are_read():
    assert st.read_log_backends(NEW) == {"moe_backend": "deep_gemm", "attention_backend": "flashinfer"}
    assert st.read_log_backends(OLD) == {"moe_backend": "flashinfer_trtllm"}


def test_two_backends_in_one_log_name_no_single_value():
    assert st.read_log_backends(NEW + OLD) == {"attention_backend": "flashinfer"}


def test_a_backend_the_field_covers_for_the_part_is_stated_and_named_an_execution_mode():
    c = _decide(OLD)
    assert c.reasons == []
    assert c.mapped["engine.moe_backend"] == ("moe_backend", "flashinfer_trtllm")
    assert [(s["kind"], s["subject"]) for s in c.substitutions] == [("execution_mode", "moe_backend")]
    assert any(a["arg"] == "moe_backend" and a["match"] == "approximated" and a["measured"] == "flashinfer_trtllm" for a in c.args)


def test_a_backend_blis_cannot_price_is_named_not_modelled_and_does_not_refuse_the_point():
    c = _decide(NEW)
    assert c.reasons == []
    assert "engine.moe_backend" not in c.mapped
    named = [s for s in c.substitutions if s["subject"] == "moe_backend"]
    assert [s["kind"] for s in named] == ["estimated"] and "backend not modelled" in named[0]["detail"] and "deep_gemm" in named[0]["detail"]


def test_the_attention_backend_the_log_names_is_recorded_as_a_named_substitution():
    c = _decide(NEW)
    assert [s["kind"] for s in c.substitutions if s["subject"] == "attention_backend"] == ["estimated"]
    assert not any(a["arg"] == "attention_backend" and a["match"] == "resolved_not_stated" for a in c.args)


def test_the_same_covered_backend_is_not_covered_on_another_part():
    c = _decide(OLD, capability="9.0")
    assert "engine.moe_backend" not in c.mapped and c.substitutions[0]["kind"] == "estimated"


def test_a_log_kept_in_part_is_never_read_for_its_backends():
    c = _decide(NEW, complete=False)
    assert c.substitutions == [] and "engine.moe_backend" not in c.mapped
    rows = {a["arg"]: a for a in c.args}
    assert rows["moe_backend"]["match"] == rows["attention_backend"]["match"] == "resolved_not_stated"
    assert rows["moe_backend"]["measured"] is None and "partly kept" in rows["moe_backend"]["note"]


def test_a_backend_the_run_passed_is_compared_with_the_one_the_log_shows():
    same = _decide(OLD, passed={"moe_backend": "flashinfer_trtllm"})
    assert not [s for s in same.substitutions if s["kind"] == "resolved_differs"]
    other = _decide(OLD, passed={"moe_backend": "marlin"})
    diff = [s for s in other.substitutions if s["kind"] == "resolved_differs"]
    assert len(diff) == 1 and "marlin" in diff[0]["detail"] and "flashinfer_trtllm" in diff[0]["detail"]


def test_the_log_readings_are_never_a_setting_the_run_passed():
    rd = st.read_all(NEW, None)[0]
    merged = st.merge(rd, {})
    assert not any(s.requested for p, s in merged.items() if p.startswith(st.LOG_PREFIX))
    assert st.requested_values(merged).get("moe_backend") is None


# ---- the two settings L5 found the writer refusing on the MiniMax-M3 H100 agentic points

OFFLOAD = {"name": "cpu_offload_gb", "source": "config", "status": "modelled", "evidence": {"traces": ["t.go"]},
           "value_classes": {"type": "numeric", "thresholds": [{"value": 0, "closed": "below"}], "covered_classes": [1]},
           "estimation": {"rule": "none"}}
KW = {"name": "default_chat_template_kwargs", "source": "config", "status": "not_modelled", "evidence": {"issue": "o/r#3"},
      "estimation": {"rule": "none"}}
KW_FIELDS = fl.parse(json.dumps({"kind": "FieldList", "engine": {"kind": "vllm", "version": "0.33.0"},
                                 "fields": [OFFLOAD, KW]}))


def _kw_decide(**passed):
    r = st.Reading()
    for k, v in passed.items():
        r.add(k, v)
    return st.decide(st.merge({"launch_config": r}, {}), KW_FIELDS, "h100")


def test_cpu_offload_gb_is_stated_as_the_engines_own_field():
    c = _kw_decide(cpu_offload_gb=26.0)
    assert c.reasons == [] and c.mapped["engine.cpu_offload_gb"][1] == 26.0


def test_the_thinking_switch_of_the_chat_template_stays_the_engines_refusal_until_the_engine_classifies_it():
    path = "default_chat_template_kwargs.thinking_mode"
    r = st.Reading()
    r.add(path, "enabled")
    c = st.decide(st.merge({"launch_config": r}, {}), KW_FIELDS, "h100")
    assert c.reasons == [f"field_not_modelled:{path}"]          # the dashboard does not reclassify an engine field (COV-3)
    assert st.recorded_thinking(c.settings) == "on"             # the mode is still read as the workload's, for a speculative run's acceptance


def test_another_chat_template_kwarg_still_names_a_refusal():
    r = st.Reading()
    r.add("default_chat_template_kwargs.something_else", "x")
    c = st.decide(st.merge({"launch_config": r}, {}), KW_FIELDS, "h100")
    assert c.reasons and all("something_else" in x for x in c.reasons)


def test_a_run_that_passed_auto_takes_the_backend_the_log_shows_not_a_difference():
    c = _decide(OLD, passed={"moe_backend": "auto"})
    assert [s for s in c.substitutions if s["kind"] == "resolved_differs"] == []
    assert any(a["arg"] == "moe_backend" and a["measured"] == "flashinfer_trtllm" and a["match"] == "approximated" for a in c.args)


def test_a_field_gets_one_row_when_the_log_names_what_the_resolved_config_left_unstated():
    c = _decide(OLD)
    assert len([a for a in c.args if a["arg"] == "moe_backend"]) == 1
