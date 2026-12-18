"""A block key that only a modelling blis-vllm release has is written only when the field list models the field."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fields as fl  # noqa: E402
import settings as st  # noqa: E402


def fields_with(status):
    ev = {"traces": ["t"]} if status == "modelled" else {"issue": "x/y#1"}
    f = [{"name": n, "source": "config", "status": status, "evidence": ev, "estimation": {"rule": "none"}}
         for n in ("enable_chunked_prefill", "language_model_only")]
    return fl.parse(json.dumps({"kind": "FieldList", "engine": {"kind": "vllm", "version": "0.32.0"}, "fields": f}))


def decided(status, requested=False):
    s = {n: st.Setting(path=n, value=True, source="resolved_config", requested=requested)
         for n in ("enable_chunked_prefill", "language_model_only")}
    return st.decide(s, fields_with(status))


def test_a_modelled_field_is_written_to_the_engine_block():
    c = decided("modelled")
    assert c.mapped["engine.enable_chunked_prefill"][1] is True and c.mapped["engine.language_model_only"][1] is True
    assert c.reasons == []


def test_a_resolved_value_of_a_field_the_list_does_not_model_is_not_written():
    # v0.16.0's engine block has no such key and refuses the scenario that carries it.
    c = decided("not_modelled")
    assert "engine.enable_chunked_prefill" not in c.mapped and "engine.language_model_only" not in c.mapped
    assert c.reasons == []


def test_a_requested_value_of_such_a_field_is_still_the_field_lists_to_refuse():
    c = decided("not_modelled", requested=True)
    assert sorted(c.reasons) == ["field_not_modelled:enable_chunked_prefill", "field_not_modelled:language_model_only"]
    assert not any(k.startswith("engine.") for k in c.mapped)


def test_the_engine_block_takes_vllms_names_when_the_field_list_is_the_m2_one():
    eng = {"max_num_seqs": 8, "cache_dtype": "fp8", "cudagraph_mode": "FULL", "max_cudagraph_capture_size": 512,
           "speculative": {"method": "eagle3", "num_spec_tokens": 3, "draft_model": "d"}, "eplb": {"enable_eplb": True, "window_size": 5},
           "dbo": {"enable_dbo": True}, "indexer_kv_dtype": "fp8", "env": {"X": "1"}}
    out = st.to_vllm_block(eng)
    assert out == {"max_num_seqs": 8, "kv_cache_dtype": "fp8", "max_cudagraph_capture_size": 512,
                   "compilation_config": {"cudagraph_mode": "FULL"},
                   "speculative_config": {"method": "eagle3", "num_speculative_tokens": 3, "model": "d"},
                   "enable_eplb": True, "eplb_config": {"window_size": 5}, "enable_dbo": True,
                   "attention_config": {"indexer_kv_dtype": "fp8"}, "env": {"X": "1"}}
    assert "cache_dtype" in eng                                  # the argument is not changed


def test_the_m2_field_list_is_told_by_its_value_classes():
    assert st.names_are_vllms(fields_with("modelled")) is False          # no classes: the earlier block
    f = fl.parse(json.dumps({"kind": "FieldList", "engine": {"kind": "vllm", "version": "0.32.0"}, "fields": [
        {"name": "language_model_only", "source": "config", "status": "modelled", "evidence": {"traces": ["t"]},
         "value_classes": {"type": "boolean", "covered": ["true"]}, "estimation": {"rule": "none"}}]}))
    assert st.names_are_vllms(f) is True


def test_a_location_is_translated_to_vllms_name_and_the_rest_are_unchanged():
    assert st.vllm_location("engine.cache_dtype") == "engine.kv_cache_dtype"
    assert st.vllm_location("engine.cudagraph_mode") == "engine.compilation_config.cudagraph_mode"
    assert st.vllm_location("engine.speculative.num_spec_tokens") == "engine.speculative_config.num_speculative_tokens"
    assert st.vllm_location("engine.max_num_seqs") == "engine.max_num_seqs" and st.vllm_location("parallel.tp") == "parallel.tp"


Q_AND_DRAFT = ("attention_config.disable_flashinfer_q_quantization", "speculative_config.attention_backend")


def q_and_draft_decided(status):
    # status "inert_unproven" is inference-sim v0.23.0's engines/vllm/fields.json entry for both fields (leave_unset); its engine
    # block refuses either key ("field ... not found in type engineconfig.Engine / Speculative"). "modelled" is the field list of
    # inference-sim#2890 (vLLM 3b3ffc977c2a), whose engine block takes them.
    ev = {"traces": ["t"]} if status == "modelled" else {"note": "v0.23.0"}
    est = {"rule": "none"} if status == "modelled" else {"rule": "leave_unset"}
    f = [{"name": n, "source": "config", "status": status, "evidence": ev, "estimation": est} for n in Q_AND_DRAFT]
    lst = fl.parse(json.dumps({"kind": "FieldList", "engine": {"kind": "vllm", "version": "0.23.0"}, "fields": f}))
    s = {Q_AND_DRAFT[0]: st.Setting(path=Q_AND_DRAFT[0], value=True, source="config", requested=True),
         Q_AND_DRAFT[1]: st.Setting(path=Q_AND_DRAFT[1], value="FLASH_ATTN", source="config", requested=True)}
    return st.decide(s, lst)


def test_q_quantization_and_draft_backend_are_not_written_for_a_release_that_does_not_model_them():
    c = q_and_draft_decided("inert_unproven")
    assert "engine.disable_flashinfer_q_quantization" not in c.mapped
    assert "engine.speculative.attention_backend" not in c.mapped
    assert c.reasons == []


def test_q_quantization_and_draft_backend_are_written_for_a_release_that_models_them():
    c = q_and_draft_decided("modelled")
    assert c.mapped["engine.disable_flashinfer_q_quantization"][1] is True
    assert c.mapped["engine.speculative.attention_backend"][1] == "FLASH_ATTN"
    assert c.reasons == []


BACKENDS = ("attention_backend", "attention_config.backend")


def backends_decided(status):
    # "modelled" is the field list of inference-sim#2890 (vLLM 3b3ffc977c2a): its engine block has attention_backend and
    # attention_config_backend (engine.go:85,90; names.go:36 moves the second to attention_config.backend). "not_modelled",
    # leave_unset is inference-sim v0.23.0's, whose block has neither key.
    ev = {"traces": ["t"]} if status == "modelled" else {"issue": "x/y#1"}
    est = {"rule": "none"} if status == "modelled" else {"rule": "leave_unset"}
    f = [{"name": n, "source": "config", "status": status, "evidence": ev, "estimation": est} for n in BACKENDS]
    lst = fl.parse(json.dumps({"kind": "FieldList", "engine": {"kind": "vllm", "version": "0.35.0"}, "fields": f}))
    s = {n: st.Setting(path=n, value="FLASHINFER", source="resolved_config", requested=False) for n in BACKENDS}
    return st.decide(s, lst)


def test_attention_backends_are_written_for_a_release_that_models_them():
    c = backends_decided("modelled")
    assert c.mapped["engine.attention_backend"][1] == "FLASHINFER"
    assert c.mapped["engine.attention_config_backend"][1] == "FLASHINFER"
    assert c.reasons == []


def test_attention_backends_are_not_written_for_a_release_that_does_not_model_them():
    c = backends_decided("not_modelled")
    assert "engine.attention_backend" not in c.mapped and "engine.attention_config_backend" not in c.mapped
    assert c.reasons == []


# ---- the field list's write_as gives the slot when LOCATIONS has not learned the field (inference-sim#3012) ----
WRITE_AS_FIELDS = ("cudagraph_capture_sizes", "draft_kv_pool", "enable_batch_sharded_sampling",
                   "kv_cache_dtype_skip_layers", "tool_strict_level")


def _modelled_with_write_as(names):
    f = [{"name": n, "source": "config", "status": "modelled", "evidence": {"traces": ["t"]},
          "write_as": {"in": "engine", "path": n}, "estimation": {"rule": "none"}} for n in sorted(names)]
    return fl.parse(json.dumps({"kind": "FieldList", "engine": {"kind": "vllm", "version": "0.35.0"}, "fields": f}))


def test_a_modelled_field_absent_from_locations_is_written_by_its_write_as_not_lost():
    # The v0.26.2 fields are modelled with write_as {in: engine, path: <name>} but are not in the hardcoded
    # LOCATIONS map; before the fallback each was setting_differs, which failed the whole night (COV-8).
    s = {n: st.Setting(path=n, value=True, source="config", requested=True) for n in WRITE_AS_FIELDS}
    c = st.decide(s, _modelled_with_write_as(WRITE_AS_FIELDS))
    assert c.reasons == []
    for n in WRITE_AS_FIELDS:
        assert c.mapped[f"engine.{n}"][1] is True


def test_a_nested_recorded_path_keeps_its_leaf_under_the_write_as_slot():
    # override_generation_config.max_new_tokens has no exact field; lookup gives the ancestor, whose write_as
    # path is override_generation_config. The leaf must survive as engine.override_generation_config.max_new_tokens
    # (_set writes the dotted location as nested mappings, which the engine's GenerationOverride struct takes).
    lst = fl.parse(json.dumps({"kind": "FieldList", "engine": {"kind": "vllm", "version": "0.35.0"}, "fields": [
        {"name": "override_generation_config", "source": "config", "status": "modelled", "evidence": {"traces": ["t"]},
         "write_as": {"in": "engine", "path": "override_generation_config"},
         "value_classes": {"type": "enumerated", "values": ["max_new_tokens"], "covered": ["max_new_tokens"]},
         "estimation": {"rule": "none"}}]}))
    s = {"override_generation_config.max_new_tokens":
         st.Setting(path="override_generation_config.max_new_tokens", value=128, source="config", requested=True)}
    c = st.decide(s, lst)
    assert c.reasons == []
    assert c.mapped["engine.override_generation_config.max_new_tokens"][1] == 128


def test_the_write_as_fallback_is_gated_on_modelled_not_merely_write_as():
    # The fallback is gated on MODELLED. A REQUESTED proven_inert / inert_unproven field with write_as {in: engine}
    # must NOT be written to the engine block -- the matching build refuses the key. requested=True reaches the
    # fallback (a requested=False value stops earlier at resolved_not_stated whatever loc is, so it would not test
    # the gate). Fails if the `status == MODELLED` gate is removed (the field is then written as engine.draft_kv_pool).
    for status, ev in (("proven_inert", {"proof": "p"}), ("inert_unproven", {"note": "n"})):
        f = [{"name": "draft_kv_pool", "source": "config", "status": status, "evidence": ev,
              "write_as": {"in": "engine", "path": "draft_kv_pool"}, "estimation": {"rule": "none"}}]
        lst = fl.parse(json.dumps({"kind": "FieldList", "engine": {"kind": "vllm", "version": "0.35.0"}, "fields": f}))
        s = {"draft_kv_pool": st.Setting(path="draft_kv_pool", value=True, source="config", requested=True)}
        c = st.decide(s, lst)
        assert "engine.draft_kv_pool" not in c.mapped, status


def test_the_write_as_fallback_only_handles_the_engine_placement():
    # Only write_as {in: engine} is placed by the fallback. A modelled field whose write_as is pool.parallel / flag /
    # derived / none (its scenario home, if any, is a LOCATIONS entry, not engine.<path>) must land nothing in
    # engine.*. Fails if the `in == "engine"` check is removed (pool.parallel/flag are then mis-written as engine.<path>).
    for wa in ({"in": "pool.parallel", "path": "tp"}, {"in": "flag", "path": "--c"},
               {"in": "derived", "from": "pool.role"}, {"in": "none"}):
        f = [{"name": "zzz_not_in_locations", "source": "config", "status": "modelled", "evidence": {"traces": ["t"]},
              "write_as": wa, "estimation": {"rule": "none"}}]
        lst = fl.parse(json.dumps({"kind": "FieldList", "engine": {"kind": "vllm", "version": "0.35.0"}, "fields": f}))
        s = {"zzz_not_in_locations": st.Setting(path="zzz_not_in_locations", value=True, source="config", requested=True)}
        c = st.decide(s, lst)
        assert not any(k.startswith("engine.") for k in c.mapped), wa


def test_a_role_field_with_write_as_is_carried_by_its_role_not_the_engine_block():
    # speculative_config.model (the drafter) is modelled with write_as {in: engine} but is a ROLE: it is
    # carried as a served drafter, not an engine scalar. The write_as fallback must NOT place it in the
    # engine block -- doing so does not read back and faults setting_differs on every spec-decoding point.
    lst = fl.parse(json.dumps({"kind": "FieldList", "engine": {"kind": "vllm", "version": "0.35.0"}, "fields": [
        {"name": "speculative_config.model", "source": "config", "status": "modelled", "evidence": {"traces": ["t"]},
         "write_as": {"in": "engine", "path": "speculative_config.model"},
         "value_classes": {"type": "enumerated", "covered": ["d"]}, "estimation": {"rule": "leave_unset"}}]}))
    s = {"speculative_config.model": st.Setting(path="speculative_config.model", value="drafter-x", source="config", requested=True)}
    c = st.decide(s, lst)
    assert "engine.speculative_config.model" not in c.mapped          # not forced into the engine block
    assert not any(r.startswith("setting_differs") for r in c.reasons)
    assert c.roles.get("drafter") == "drafter-x"                      # carried as the drafter role
