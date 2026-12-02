"""Stated vLLM settings the engine's field list models or approximates, and the one the run states under another name:
cpu_offload_gb (inference-sim#2732), moe_backend (inference-sim#2394, an `approximates` entry), and `--kv-offloading-size`, which
vLLM itself turns into a KV transfer config (vllm/config/vllm.py:1262-1291 at 0fda86a35419).

Every test asserts the observable effect on a decided point: what the scenario is handed, the substitutions it names and the
reasons it is refused for.

Run: python3 -m pytest orchestrator/ingest/test_vllm_stated_rules.py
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
import stand_in_facts as sif  # noqa: E402

GIB = 1 << 30


def _list(*rows):
    return fl.parse(json.dumps({"kind": "FieldList", "engine": {"kind": "vllm", "version": "0.33.0"},
                                "fields": sorted(rows, key=lambda r: (r["name"], r["source"]))}).encode())


def _row(name, status, estimation=None, source="config", value_classes=None):
    ev = {"modelled": {"traces": ["core/testdata/t.json"]}, "not_modelled": {"issue": "o/r#1"}}[status]
    row = {"name": name, "source": source, "status": status, "evidence": ev, "estimation": estimation or {"rule": "none"}}
    if value_classes:
        row["value_classes"] = value_classes
    return row


def _decide(flist, caps=None, **passed):
    r = st.Reading()
    for k, v in passed.items():
        r.add(k.replace("__", "."), v)
    return st.decide(st.merge({"launch_config": r}, {}), flist, "b200", sif.facts_of(8, caps))


# ---------------------------------------------------------------- cpu_offload_gb

CPU_OFFLOAD = _row("cpu_offload_gb", "modelled", value_classes={"type": "numeric", "thresholds": [{"value": 0, "closed": "below"}],
                                                                  "covered_classes": [1]})


def test_a_stated_cpu_offload_gb_is_written_to_the_engine_block_when_the_field_list_models_it():
    c = _decide(_list(CPU_OFFLOAD), cpu_offload_gb=26.0)
    assert c.reasons == []
    assert c.mapped["engine.cpu_offload_gb"][1] == 26.0 and c.substitutions == []


def test_a_stated_cpu_offload_gb_is_refused_by_name_while_the_field_list_does_not_model_it():
    c = _decide(_list(_row("cpu_offload_gb", "not_modelled")), cpu_offload_gb=26.0)
    assert c.reasons == ["field_not_modelled:cpu_offload_gb"] and "engine.cpu_offload_gb" not in c.mapped


# ---------------------------------------------------------------- moe_backend

MOE = _row("moe_backend", "not_modelled", {"rule": "none", "approximates": {
    "mode": {"moe_backend": None}, "evidence": "the registry prices experts by weight format (inference-sim#2394)",
    "differs": "a stated backend runs its own kernel with its own ramp",
    "when": [{"value_in": ["flashinfer_trtllm", "marlin"], "compute_capability": {"gte": "10.0", "lt": "11.0"}}]}})


@pytest.mark.parametrize("value,caps,carried", [("flashinfer_trtllm", "10.0", True), ("marlin", "10.3", True),
                                                ("flashinfer_trtllm", "9.0", False), ("triton", "10.0", False)])
def test_a_stated_moe_backend_is_priced_as_the_field_left_unset_and_named_where_the_list_covers_it(value, caps, carried):
    c = _decide(_list(MOE), caps, moe_backend=value)
    if carried:
        assert c.reasons == [] and "engine.moe_backend" not in c.mapped       # the engine resolves the field itself
        (sub,) = c.substitutions
        assert sub["kind"] == "execution_mode" and sub["subject"] == "moe_backend" and "ramp" in sub["detail"]
    else:
        assert c.reasons == ["field_not_modelled:moe_backend"] and c.substitutions == []


# ---------------------------------------------------------------- --kv-offloading-size

OFFLOAD_FIELDS = _list(
    _row("kv_transfer_config.kv_connector", "modelled"), _row("kv_transfer_config.kv_connector_extra_config", "modelled"),
    _row("kv_transfer_config.kv_role", "modelled"), _row("kv_offloading_size", "not_modelled"),
    _row("kv_offloading_backend", "not_modelled", {"rule": "leave_unset"}),
    _row("VLLM_USE_SIMPLE_KV_OFFLOAD", "not_modelled", source="env"))


def test_kv_offloading_size_is_gib_and_becomes_the_connector_vllm_resolves_it_to():
    c = _decide(OFFLOAD_FIELDS, kv_offloading_size=550.0, kv_offloading_backend="native")
    assert c.reasons == []
    assert c.mapped["offload.connector"][1] == "OffloadingConnector"
    assert c.mapped["offload.tiers.cpu_dram"][1] == 550 * GIB != 550 * 10 ** 9       # GiB, not the decimal GB a metric reports
    (sub,) = c.substitutions
    assert sub["kind"] == "resolved_differs" and sub["subject"] == "kv_transfer_config.kv_connector"
    assert "kv_offloading_size=550.0" in sub["detail"] and "2**30" in sub["detail"]


def test_the_simple_offload_variable_selects_the_simple_connector():
    c = _decide(OFFLOAD_FIELDS, kv_offloading_size=512.0, env__VLLM_USE_SIMPLE_KV_OFFLOAD="1")
    assert c.mapped["offload.connector"][1] == "SimpleCPUOffloadConnector"


def test_the_runs_own_byte_count_wins_over_the_size_and_a_size_it_cannot_read_is_refused():
    c = _decide(OFFLOAD_FIELDS, kv_offloading_size=550.0, kv_transfer_config__kv_connector="SimpleCPUOffloadConnector",
                kv_transfer_config__kv_connector_extra_config__cpu_bytes_to_use=549755813888)
    assert c.mapped["offload.tiers.cpu_dram"][1] == 549755813888
    assert c.reasons == ["field_not_modelled:kv_offloading_size"] and c.substitutions == []


def test_the_lmcache_backend_states_no_bytes_so_the_size_is_not_translated():
    c = _decide(OFFLOAD_FIELDS, kv_offloading_size=550.0, kv_offloading_backend="lmcache")
    assert "offload.connector" not in c.mapped and "field_not_modelled:kv_offloading_size" in c.reasons
