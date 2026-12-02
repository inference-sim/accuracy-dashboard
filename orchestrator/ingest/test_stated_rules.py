"""A setting the run stated that the engine's field list does not model (stated_rules.py): the rules that let an SGLang point
be scored with the setting carried or named, each with the public source it rests on, and the points they leave refused.

Every test asserts the observable effect on a decided or scored point (its reasons, its substitutions, the engine block the
simulator is handed, the argv `blis replay` gets), never the text of the source.

Run: python3 -m pytest orchestrator/ingest/test_stated_rules.py
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

import pytest
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fields as fl  # noqa: E402
import score as sc  # noqa: E402
import settings as st  # noqa: E402
import sglang_settings as ss  # noqa: E402
import stated_rules as sr  # noqa: E402
import test_score_e2e as e2e  # noqa: E402
import test_sglang_scoring as t  # noqa: E402

PINNED = "1.0.0+c4af57ff93f3"
DECL = ss.load_declarations()


def _row(name, status, source="config", **extra):
    ev = {"modelled": {"traces": ["config/testdata/serverargs.json"]}, "not_modelled": {"issue": "inference-sim/inference-sim#2460"}}[status]
    return {"name": name, "source": source, "status": status, "evidence": ev, "estimation": {"rule": "none"}, **extra}


def _list(version, modelled=(), not_modelled=()):
    rows = [_row(n, "modelled") for n in modelled] + [_row(n, "not_modelled", "env" if n.isupper() else "config") for n in not_modelled]
    return fl.parse(json.dumps({"kind": "FieldList", "engine": {"kind": "sglang", "version": version},
                                "fields": sorted(rows, key=lambda r: (r["name"], r["source"]))}).encode())


def _decide(command: str, flist, release=None):
    """The decided settings of a launch command, as score.py reads an SGLang point (the log prints nothing of its own here)."""
    readings = {"launch_config": ss.read_launch_command(command, DECL), "resolved_config": st.Reading()}
    merged = st.merge(readings, {}, ss.make_requested(DECL))
    return st.decide(merged, flist, "b200", None, names=ss.make_names(DECL, run_release=release, modelled_release=flist.engine["version"]))


# ---------------------------------------------------------------- stated, not carried

def test_a_stated_scheduler_recv_interval_is_named_not_carried_and_does_not_refuse_the_point():
    c = _decide("python3 -m sglang.launch_server --scheduler-recv-interval 10", _list(PINNED, not_modelled=["scheduler_recv_interval"]))
    assert c.reasons == []
    (sub,) = c.substitutions
    assert sub["kind"] == "estimated" and sub["subject"] == "scheduler_recv_interval"
    assert sub["detail"].startswith("stated, not carried: scheduler_recv_interval=10")
    assert "engine.scheduler_recv_interval" not in c.mapped          # the engine refuses the key away from its default
    (arg,) = [a for a in c.args if a["arg"] == "scheduler_recv_interval"]
    assert arg["match"] == "approximated" and arg["measured"] == 10


def test_a_field_in_no_table_keeps_the_engines_refusal():
    c = _decide("python3 -m sglang.launch_server --enable-mixed-chunk", _list(PINNED, not_modelled=["enable_mixed_chunk"]))
    assert c.reasons == ["field_not_modelled:enable_mixed_chunk"] and c.substitutions == []


@pytest.mark.parametrize("value,named", [("1", True), ("true", True), ("0", False)])
def test_pythonunbuffered_is_named_when_set_and_refused_when_it_names_another_mode(value, named):
    c = _decide(f"export PYTHONUNBUFFERED={value}\npython3 -m sglang.launch_server --tp-size 4",
                _list(PINNED, modelled=["tp_size"], not_modelled=["PYTHONUNBUFFERED"]))
    if named:
        assert c.reasons == [] and [s["subject"] for s in c.substitutions] == ["env.PYTHONUNBUFFERED"]
        assert "env.PYTHONUNBUFFERED" not in {m[0] for m in c.mapped.values()}
    else:
        assert c.reasons == ["field_not_modelled:env.PYTHONUNBUFFERED"]


def test_the_removed_spec_v2_variable_at_its_default_is_named_and_left_out_and_a_stated_zero_is_not():
    flist = _list(PINNED, modelled=["tp_size"], not_modelled=["PYTHONUNBUFFERED"])
    c = _decide("export SGLANG_ENABLE_SPEC_V2=1\npython3 -m sglang.launch_server --tp-size 4", flist)
    assert c.reasons == []
    (sub,) = c.substitutions
    assert sub["kind"] == "estimated" and sub["subject"] == "env.SGLANG_ENABLE_SPEC_V2"
    assert "left out of the scenario" in sub["detail"] and "env.SGLANG_ENABLE_SPEC_V2" not in c.settings
    c0 = _decide("export SGLANG_ENABLE_SPEC_V2=0\npython3 -m sglang.launch_server --tp-size 4", flist)
    assert c0.reasons == ["field_not_in_release:env.SGLANG_ENABLE_SPEC_V2"]


# ---------------------------------------------------------------- values the engine's Resolve step refuses

@pytest.mark.parametrize("value", ["trtllm_mha", "trtllm_mla"])
def test_an_attention_backend_the_pinned_resolve_step_refuses_is_named_not_carried(value):
    c = _decide(f"python3 -m sglang.launch_server --attention-backend {value}", _list(PINNED, modelled=["attention_backend"]))
    assert c.reasons == [] and "engine.attention_backend" not in c.mapped
    (sub,) = c.substitutions
    assert sub["kind"] == "estimated" and sub["subject"] == "attention_backend"
    assert sub["detail"].startswith(f"stated, not carried: attention_backend='{value}'")


def test_the_same_value_is_carried_on_a_build_the_table_does_not_name_and_another_value_always_is():
    c = _decide("python3 -m sglang.launch_server --attention-backend trtllm_mha", _list("1.1.0", modelled=["attention_backend"]))
    assert c.mapped["engine.attention_backend"][1] == "trtllm_mha" and c.substitutions == []
    c = _decide("python3 -m sglang.launch_server --attention-backend fa3", _list(PINNED, modelled=["attention_backend"]))
    assert c.mapped["engine.attention_backend"][1] == "fa3" and c.substitutions == []


def test_quantization_fp8_on_a_checkpoint_named_fp4_is_not_carried_but_on_another_checkpoint_it_is():
    flist = _list(PINNED, modelled=["quantization", "model_path"])
    c = _decide("python3 -m sglang.launch_server --model-path /lustre/models/GLM-5-NVFP4 --quantization fp8", flist)
    assert "engine.quantization" not in c.mapped and [s["subject"] for s in c.substitutions] == ["quantization"]
    assert "FP4 checkpoint" in c.substitutions[0]["detail"]
    c = _decide("python3 -m sglang.launch_server --model-path /lustre/models/GLM-5-FP8 --quantization fp8", flist)
    assert c.mapped["engine.quantization"][1] == "fp8" and c.substitutions == []


# ---------------------------------------------------------------- expert parallelism is the pool's layout

def _ep(tp, ep, dp=1):
    cmd = f"python3 -m sglang.launch_server --tp-size {tp} --ep-size {ep} --dp-size {dp}"
    return _decide(cmd, _list(PINNED, modelled=["tp_size", "dp_size"], not_modelled=["ep_size"]))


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


# ---------------------------------------------------------------- SGLang speculation

SPEC_FLAGS = " --speculative-algorithm EAGLE --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4"
SPEC_LIST = _list(PINNED, modelled=["tp_size"], not_modelled=["speculative_algorithm", "speculative_num_steps", "speculative_eagle_topk",
                                         "speculative_num_draft_tokens", "speculative_draft_model_path"])


def test_the_four_speculative_settings_stated_together_are_carried_as_the_run_set_them_and_named():
    c = _decide("python3 -m sglang.launch_server --tp-size 4" + SPEC_FLAGS, SPEC_LIST)
    assert c.reasons == []
    assert {k: v[1] for k, v in c.mapped.items() if "speculative" in k} == {
        "engine.speculative_algorithm": "EAGLE", "engine.speculative_num_steps": 3,
        "engine.speculative_eagle_topk": 1, "engine.speculative_num_draft_tokens": 4}
    assert sorted(s["subject"] for s in c.substitutions) == sorted(sr.SGLANG_SPECULATION)
    assert all(s["kind"] == "estimated" and s["detail"].startswith("stated and carried") for s in c.substitutions)


@pytest.mark.parametrize("flags", [
    " --speculative-algorithm DSPARK --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4",
    " --speculative-algorithm EAGLE --speculative-num-steps 3",
    SPEC_FLAGS + " --speculative-draft-model-path org/draft",
])
def test_speculation_the_engine_does_not_resolve_stays_refused(flags):
    c = _decide("python3 -m sglang.launch_server --tp-size 4" + flags, SPEC_LIST)
    assert any(r.startswith("field_not_modelled:speculative_") for r in c.reasons)
    assert not [k for k in c.mapped if "speculative" in k] and c.substitutions == []


def test_a_drafter_the_engine_resolved_to_the_target_is_not_one_the_run_named():
    # SGLang prints speculative_draft_model_path as the target's own path when the draft is the target's MTP layer; read as
    # a drafter, an mtp row was called a conflict (spec_method_of: a draft model makes it eagle).
    readings = {"launch_config": ss.read_launch_command("python3 -m sglang.launch_server" + SPEC_FLAGS, DECL),
                "resolved_config": st.Reading()}
    readings["resolved_config"].add("speculative_draft_model_path", "/models/target")
    c = st.decide(st.merge(readings, {}, ss.make_requested(DECL)), SPEC_LIST, "b200", None, names=ss.make_names(DECL))
    assert c.roles.get("drafter") is None
    assert ss.spec_method_of(c.mapped["engine.speculative_algorithm"][1], c.roles.get("drafter")) == "mtp"


def test_the_log_s_acceptance_is_the_mean_weighted_by_the_requests_running_and_idle_lines_are_skipped():
    log = ("Decode batch, #running-req: 16, #full token: 1, accept len: 3.00, accept rate: 0.69, cuda graph: True\n"
           "Decode batch, #running-req: 1, #full token: 1, accept len: 2.00, accept rate: 0.5, cuda graph: True\n"
           "Decode batch, #running-req: 0, #full token: 0, accept len: 0.00, accept rate: 0.0, cuda graph: True\n"
           "Decode batch, #running-req: 3, #full token: 1, accept len: 0.00, accept rate: 0.0, cuda graph: True\n")
    got = st.realised_acceptance(log)
    assert got["log_lines"] == 2 and got["mean_acceptance_length"] == round((16 * 3.0 + 1 * 2.0) / 17, 3)
    assert got["drafted_tokens"] is None
    assert st.realised_acceptance("Decode batch, #running-req: 4, accept len: 1.0\n")["mean_acceptance_length"] == 1.0
    assert st.realised_acceptance("nothing speculative here\n") is None


# ---------------------------------------------------------------- end to end, with the fake blis

SPEC_FIELDS = fl.parse(json.dumps({"kind": "FieldList", "engine": {"kind": "sglang", "version": t.RELEASE}, "fields": sorted(
    [json.loads(json.dumps({"name": f.name, "source": f.source, "status": f.status, "evidence": f.evidence, "estimation": f.estimation}))
     for f in t.FIELDS.fields.values()]
    + [_row(n, "not_modelled") for n in (*sr.SGLANG_SPECULATION, "speculative_draft_model_path", "scheduler_recv_interval")]
    + [_row("PYTHONUNBUFFERED", "not_modelled", "env")],
    key=lambda f: (f["name"], f["source"]))}).encode())

ACCEPT_LOG = t.LOG + "".join(
    f"[2026-05-19 19:05:{i:02d} TP0] Decode batch, #running-req: {r}, #full token: 9, full token usage: 0.07, accept len: {a}, "
    f"accept rate: 0.5, cuda graph: True, gen throughput (token/s): 8.9, #queue-req: 0\n"
    for i, (r, a) in enumerate([(4, 2.5), (4, 3.0), (2, 2.0)]))


def _scored(command, log=ACCEPT_LOG, spec="mtp"):
    tmp = Path(tempfile.mkdtemp())
    try:
        entry, env = t._setup(tmp, log=log, command=command)
        entry["row"]["spec_method"] = spec
        env.sglang = sc.EngineKit("sglang", t.RELEASE, SPEC_FIELDS, "f" * 64, DECL)
        o, work = t._score(tmp, entry, env)
        engine, scenario, argv = None, None, None
        if o.fidelity is not None:
            docs = list(yaml.safe_load_all(next((work / "single_turn" / entry["point_id"]).glob("p-*.yaml")).read_text()))
            scenario, engine = docs[0], docs[1]["pools"][0]["engine"]
            argv = e2e._saw(env)[-1]["argv"]
        return o, engine, scenario, argv
    finally:
        shutil.rmtree(tmp)


def test_an_sglang_speculative_point_is_scored_with_its_settings_and_the_logged_acceptance_by_flag():
    o, engine, scenario, argv = _scored(t.COMMAND + SPEC_FLAGS)
    assert o.fidelity is not None, o.reasons
    assert engine["speculative_algorithm"] == "EAGLE" and engine["speculative_num_steps"] == 3
    assert engine["speculative_eagle_topk"] == 1 and engine["speculative_num_draft_tokens"] == 4
    want = round((4 * 2.5 + 4 * 3.0 + 2 * 2.0) / 10, 3)
    assert argv[argv.index("--speculative-acceptance-length") + 1] == f"{want:g}"
    assert "acceptance" not in scenario             # the engine validates a pin against another K than it resolves with
    (acc,) = [s for s in o.fidelity["substitutions"] if s["subject"] == "speculative_config.acceptance_length"]
    assert acc["kind"] == "estimated" and "weighted by the requests running" in acc["detail"] and str(want) in acc["detail"]
    named = {s["subject"] for s in o.fidelity["substitutions"] if s["detail"].startswith("stated and carried")}
    assert named == set(sr.SGLANG_SPECULATION)
    assert o.fidelity["acceptance"]["simulated"] == "log" and o.fidelity["acceptance"]["simulated_length"] == want


def test_an_sglang_speculative_point_whose_log_holds_no_acceptance_line_is_refused_for_the_workload_category():
    o, *_ = _scored(t.COMMAND + SPEC_FLAGS, log=t.LOG)
    assert o.g5 == {"code": "value_not_recorded", "subject": "workload_category_not_stated"}


def test_the_target_s_own_draft_path_in_the_printout_does_not_make_an_mtp_row_a_conflict():
    log = t.LOG.replace("stream_interval=1,", "speculative_draft_model_path='org/m', stream_interval=1,") + ACCEPT_LOG[len(t.LOG):]
    o, engine, *_ = _scored(t.COMMAND + SPEC_FLAGS, log=log)
    assert o.fidelity is not None, o.reasons
    assert "speculative_draft_model_path" not in engine


def test_a_scheduler_recv_interval_and_a_buffering_variable_no_longer_refuse_a_scored_point():
    o, engine, *_ = _scored("export PYTHONUNBUFFERED=1\n" + t.COMMAND + " --scheduler-recv-interval 10", log=t.LOG, spec="none")
    assert o.fidelity is not None, o.reasons
    assert "scheduler_recv_interval" not in engine
    named = {s["subject"]: s for s in o.fidelity["substitutions"]}
    assert named["scheduler_recv_interval"]["detail"].startswith("stated, not carried: scheduler_recv_interval=10")
    assert named["env.PYTHONUNBUFFERED"]["detail"].startswith("stated, not carried")
    assert o.fidelity["grade"] == "G2"
