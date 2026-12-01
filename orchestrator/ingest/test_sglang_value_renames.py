"""A value an earlier SGLang release spelled one way and the modelled release removed (`attention_backend: nsa`, which SGLang 1.0
removed for `dsa`, the same implementation) is read as the new value for a run of an earlier release, the point naming the
substitution; a run of the release that removed it, or a simulator that still takes the old value, passes it on unchanged.

Run: python3 -m pytest orchestrator/ingest/test_sglang_value_renames.py
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import check_value_renames as cvr  # noqa: E402
import fields as fl  # noqa: E402
import score as sc  # noqa: E402
import sglang_settings as ss  # noqa: E402
import test_sglang_scoring as t  # noqa: E402

CURRENT = "1.0.0+c4af57ff93f3"
NSA = t.COMMAND + " --attention-backend nsa"


def _kit(release: str):
    """The scoring kit of a simulator that models `release`, with attention_backend modelled as the engine's list has it."""
    doc = json.loads(json.dumps({"kind": "FieldList", "engine": {"kind": "sglang", "version": release}, "fields": []}))
    base = json.loads(json.dumps([f for f in json.loads(_fields_text())["fields"] if f["name"] != "attention_backend"]))
    base.append({"name": "attention_backend", "source": "config", "status": "modelled",
                 "evidence": {"traces": ["config/testdata/serverargs.json"]}, "estimation": {"rule": "leave_unset"}})
    doc["fields"] = sorted(base, key=lambda f: (f["name"], f["source"]))
    return sc.EngineKit("sglang", release, fl.parse(json.dumps(doc).encode()), "f" * 64, ss.load_declarations())


def _fields_text() -> str:
    return json.dumps({"fields": [{"name": f.name, "source": f.source, "status": f.status, "evidence": f.evidence,
                                   "estimation": f.estimation} for f in t.FIELDS.fields.values()]})


def _engine_block(release: str, image: str, command: str = NSA):
    tmp = Path(tempfile.mkdtemp())
    try:
        entry, env = t._setup(tmp, command=command)
        entry["build"]["image"] = entry["row"]["image"] = image
        env.sglang = _kit(release)
        o, work = t._score(tmp, entry, env)
        if o.fidelity is None:
            return o, None
        docs = list(yaml.safe_load_all(next((work / "single_turn" / entry["point_id"]).glob("p-*.yaml")).read_text()))
        return o, docs[1]["pools"][0]["engine"]
    finally:
        shutil.rmtree(tmp)


def _renames(o):
    return [s for s in o.fidelity["substitutions"] if s["subject"] == "attention_backend"]


def test_an_older_release_run_with_nsa_reaches_the_simulator_as_dsa_and_the_point_names_the_rename():
    o, engine = _engine_block(CURRENT, "lmsysorg/sglang:v0.5.12-cu130")
    assert o.fidelity is not None, o.reasons
    assert engine["attention_backend"] == "dsa"
    (sub,) = _renames(o)
    assert sub["kind"] == "resolved_differs"
    assert "attention_backend nsa -> dsa" in sub["detail"] and "the same backend" in sub["detail"]


def test_a_run_whose_build_names_no_release_and_served_with_nsa_is_an_earlier_release():
    o, engine = _engine_block(CURRENT, "lmsysorg/sglang:nightly-dev-cu13-20260605-7dc73766")
    assert o.fidelity is not None, o.reasons
    assert engine["attention_backend"] == "dsa" and len(_renames(o)) == 1


def test_a_run_of_the_release_that_removed_nsa_is_not_translated():
    o, engine = _engine_block(CURRENT, "lmsysorg/sglang:v1.0.0-cu130")
    assert o.run_release == "1.0.0"
    assert engine["attention_backend"] == "nsa" and not _renames(o)


def test_a_simulator_that_still_takes_nsa_is_not_asked_for_dsa():
    o, engine = _engine_block("0.5.23", "lmsysorg/sglang:v0.5.12-cu130")
    assert engine["attention_backend"] == "nsa" and not _renames(o)


def test_a_release_before_the_rename_is_translated_because_the_rename_changed_no_code():
    # nsa was the backend's only name before v0.5.13, and PR #25821 only renamed it (VALUE_RENAMES' why).
    o, engine = _engine_block(CURRENT, "lmsysorg/sglang:v0.5.10-cu130")
    assert engine["attention_backend"] == "dsa" and len(_renames(o)) == 1


def test_another_value_is_not_translated():
    o, engine = _engine_block(CURRENT, "lmsysorg/sglang:v0.5.12-cu130", t.COMMAND + " --attention-backend fa3")
    assert engine["attention_backend"] == "fa3" and not _renames(o)


# --- the table is held to SGLang's own removal table -------------------------------------------------------------

CHOICES = '''
_REMOVED_ATTENTION_BACKENDS = {
    "compressed": "dsv4",
    "nsa": "dsa",
    "tokenspeed_mla": "cutedsl_mla with --kv-cache-dtype fp8_e4m3 "
    "(trtllm_mla for prefill)",
}
_REMOVED_MOE_A2A_BACKENDS = {"flashinfer": "flashinfer_nvlink_one_sided"}
REMOVED_CHOICES = {
    "attention_backend": _REMOVED_ATTENTION_BACKENDS,
    "decode_attention_backend": _REMOVED_ATTENTION_BACKENDS,
    "prefill_attention_backend": _REMOVED_ATTENTION_BACKENDS,
    "speculative_draft_attention_backend": _REMOVED_ATTENTION_BACKENDS,
    "moe_a2a_backend": _REMOVED_MOE_A2A_BACKENDS,
    "speculative_moe_a2a_backend": _REMOVED_MOE_A2A_BACKENDS,
    "tool_call_parser": {"qwen25": "qwen", "glm45": "glm"},
}
'''


def test_the_table_is_what_sglangs_removal_table_says_of_it():
    assert cvr.problems(cvr.removed_choices(CHOICES)) == []


def test_a_rename_sglang_does_not_list_or_reads_differently_fails_the_check():
    removed = cvr.removed_choices(CHOICES)
    wrong_to = [dict(ss.VALUE_RENAMES[0], to="dsv4")]
    assert any("nsa as dsv4" in p for p in cvr.problems(removed, wrong_to))
    not_listed = [dict(ss.VALUE_RENAMES[0], **{"from": "nsa2"})]
    assert any("nsa2" in p for p in cvr.problems(removed, not_listed))


def test_a_removed_value_the_table_neither_renames_nor_excludes_fails_the_check():
    removed = cvr.removed_choices(CHOICES)
    removed[("attention_backend", "newly_removed")] = "other"
    assert any("newly_removed" in p for p in cvr.problems(removed))


def test_an_exclusion_sglang_no_longer_has_fails_the_check():
    removed = cvr.removed_choices(CHOICES)
    del removed[("tool_call_parser", "qwen25")]
    assert any("qwen25" in p for p in cvr.problems(removed))


# --- version precedence: a pre-release of the removing release is earlier than it, a post-release is not ------------

import pytest  # noqa: E402
import settings as st  # noqa: E402


def _translated(run_release, modelled_release=CURRENT):
    got = st.translate_renamed_values({"attention_backend": st.Setting(path="attention_backend", value="nsa", requested=True)},
                                      ss.VALUE_RENAMES, run_release, modelled_release)
    return got["attention_backend"].value


@pytest.mark.parametrize("run", ["0.5.23", "0.5.23.post1", "1.0.0.dev0", "1.0.0.dev7", "1.0.0a1", "1.0.0b2", "1.0.0rc1",
                                 "1.0.0-rc2", "v1.0.0rc1", None])
def test_a_run_that_precedes_1_0_0_is_an_earlier_release_and_gets_the_rename(run):
    assert _translated(run) == "dsa"


@pytest.mark.parametrize("run", ["1.0.0", "v1.0.0", "1.0.0+c4af57ff93f3", "1.0.0.post1", "1.0.1.dev0", "1.0.1rc1", "1.1.0"])
def test_a_run_of_1_0_0_or_later_is_not_translated(run):
    assert _translated(run) == "nsa"


def test_the_modelled_release_must_have_removed_the_value_itself_not_only_a_pre_release_of_the_removing_release():
    assert _translated("0.5.12", "1.0.0rc1") == "nsa"
    assert _translated("0.5.12", "1.0.0.dev3") == "nsa"
    assert _translated("0.5.12", "1.0.0") == "dsa"
    assert _translated("0.5.12", "1.0.0.post1") == "dsa"


def test_release_numbers_follow_pep_440_precedence():
    order = ["0.5.23", "1.0.0.dev0", "1.0.0.dev3", "1.0.0a1", "1.0.0b2", "1.0.0rc1", "1.0.0rc2", "1.0.0", "1.0.0.post1",
             "1.0.1.dev0", "1.0.1"]
    keys = [st._release_numbers(v) for v in order]
    assert keys == sorted(keys) and len(set(keys)) == len(keys)
    assert st._release_numbers("1.0.0") == st._release_numbers("v1.0.0+c4af57ff93f3") == st._release_numbers("1.0")
    assert st._release_numbers("nightly-dev-20260605") is None



# --- the table, against SGLang's source at the commit it cites -----------------------------------------------------

@pytest.mark.skipif(not __import__("os").environ.get("SGLANG_CHECKOUT"),
                    reason="set SGLANG_CHECKOUT to an SGLang checkout at the commit the table cites (run by hand: check_value_renames.py)")
def test_the_table_matches_sglangs_removal_table_at_the_commit_it_cites():
    import os
    root = Path(os.environ["SGLANG_CHECKOUT"])
    assert cvr.main(["--check", str(root)]) == 0
