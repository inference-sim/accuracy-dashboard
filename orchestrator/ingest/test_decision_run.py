"""The decision stage over decision cases, with a fake `blis front` (the real command is run in test_decision_front_sim.py).

Run: python3 -m pytest orchestrator/ingest/test_decision_run.py
"""
import json
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import decision_cases as dcs  # noqa: E402
import decision_grades as dg  # noqa: E402
import decision_run as drun  # noqa: E402
from test_decision_cases import GRID, facets_of  # noqa: E402

ART = {"dir": "the shipped artifact", "training_data_hash": "sha256:aa", "role_counts": {"fit": 3, "select": 1, "validate": 0},
       "writer_commit": "c0ffee", "features": 29}


CC = {"models": {"gptoss120b": {"m_tot": 4.76, "m_act": 1.64, "names": ["gpt-oss-120b"]}, "glm5.3": {"m_tot": None, "m_act": None, "names": ["glm-5.3"]}},
      "chips": {"h100": {"c_hbm": 80.0, "c_bw": 3.35, "c_fp8": 1.98}}}


class FakeBlis:
    """A stand-in for `blis front`: records each call, reads the Result files it is given, and reports every point simulated, the
    first two of the command line on every front (or whatever `place` says)."""

    def __init__(self, epsilon=0.05, artifact=ART, place=None, fail=None):
        self.calls, self.epsilon, self.artifact, self.place, self.fail = [], epsilon, artifact, place, fail

    def __call__(self, argv, cwd):
        files = [a for a in argv[2:] if a.endswith(".json") and Path(a).parent.name == "results"]
        names = [json.loads(Path(f).read_text())["name"] for f in files]
        self.docs = [json.loads(Path(f).read_text()) for f in files]
        ctx = argv[argv.index("--context") + 1] if "--context" in argv else None
        self.calls.append({"argv": argv, "cwd": cwd, "names": names, "files": files,
                           "context": json.loads(Path(ctx).read_text()) if ctx else None})
        if self.fail:
            raise drun.DecisionRunError(self.fail)
        on = self.place(names) if self.place else names[:2]
        fronts = lambda n: {f: {"answered": True, "on_front": n in on, "front_score": 0.9 if n in on else 0.1}  # noqa: E731
                            for f in ("XI", "XT", "IT", "XIT")}
        pairs = [{"front": f, "a": names[0], "b": names[1], "p_a_dominates_b": 0.7, "p_b_dominates_a": 0.1}
                 for f in ("XI", "XT", "IT", "XIT")]
        return json.dumps({"kind": "FrontReport", "schema_version": 2, "epsilon": self.epsilon, "artifact": {**self.artifact, "extra": 1},
                           "points": [{"name": n, "basis": "simulated", "fronts": fronts(n)} for n in names], "pairs": pairs,
                           "certification": {"available": False}})


def keep_results(work: Path, doc: dict, worker: str | None = None, model="gpt-oss-120b", chip="h100"):
    """The Results the scorer keeps for the points of `doc`, each named as the replay named it (not the unit)."""
    for g in doc["groups"].values():
        for p in g["points"]:
            d = Path(work) / (worker or ".") / "single_turn" / p["name"]
            d.mkdir(parents=True, exist_ok=True)
            (d / "result.json").write_text(json.dumps({"kind": "Result", "name": "p-" + p["name"][-6:],
                                                       "input": {"scenario": {"model": model, "cluster": {"hardware": chip}}}, "metrics": {
                "itl_p90_ms": {"value": 0, "samples": 9, "scope": "cluster"},
                "tpot_p90_ms": {"value": 12.5, "samples": 4, "scope": "cluster"},
                "interactivity_p90": {"value": 80.0, "samples": 4, "scope": "cluster"}}}))


def setup(tmp_path, facets=None, worker=None):
    doc = dcs.collect(facets or facets_of(GRID))
    work = tmp_path / "work"
    keep_results(work, doc, worker)
    return doc, work


def test_each_case_runs_once_with_its_results_named_by_unit_and_the_dashboards_epsilon(tmp_path):
    doc, work = setup(tmp_path)
    blis = FakeBlis()
    out = drun.run(doc, work, str(tmp_path / "bin" / "blis"), scratch=tmp_path / "s", runner=blis)
    assert len(blis.calls) == 1
    c = blis.calls[0]
    assert c["argv"][:2] == [str(tmp_path / "bin" / "blis"), "front"]
    assert "--all-pairs" in c["argv"] and c["argv"][c["argv"].index("--epsilon") + 1] == "0.05"
    assert sorted(c["names"]) == sorted(p["name"] for p in doc["groups"]["qwen3.5|h100|fp8|8192x1024"]["points"])   # names are unit ids
    assert c["cwd"] == str(tmp_path / "bin")
    assert not (tmp_path / "s" / "front-case").exists()          # the case's files are removed
    assert doc["groups"]["qwen3.5|h100|fp8|8192x1024"]["stage"] is None and doc["artifact"] is None    # the input is not changed
    assert out["artifact"] == {k: ART[k] for k in ART}


def test_cases_run_one_after_another_each_with_only_its_own_points(tmp_path):
    f = {**facets_of(GRID), **{k + "-b": v for k, v in facets_of(GRID, hardware="h200").items()}}
    doc, work = setup(tmp_path, f)
    blis = FakeBlis()
    out = drun.run(doc, work, "blis", scratch=tmp_path / "s", runner=blis)
    assert len(blis.calls) == 2
    for call, key in zip(blis.calls, sorted(out["groups"])):
        assert sorted(call["names"]) == sorted(p["name"] for p in out["groups"][key]["points"])


def test_a_case_below_the_rule_is_not_sent_to_the_stage(tmp_path):
    doc, work = setup(tmp_path, facets_of([g for g in GRID if g[0] != 8]))
    blis = FakeBlis()
    out = drun.run(doc, work, "blis", scratch=tmp_path / "s", runner=blis)
    assert blis.calls == [] and out["artifact"] is None


def test_the_stage_block_of_a_report_grades_through_the_decision_grades(tmp_path):
    doc, work = setup(tmp_path)
    out = drun.run(doc, work, "blis", scratch=tmp_path / "s", runner=FakeBlis())
    cases, _ = dcs.select(out)
    grade = dg.grade_case(cases[0], cases[0]["stage"])
    assert set(grade["variants"]) == {"blis", "stage"} and set(grade["variants"]["stage"]) == {"XI", "XT", "IT", "XIT"}
    assert len(grade["variants"]["stage"]["XI"]["predicted_names"]) == 2


def test_a_point_the_command_could_not_place_is_on_no_front(tmp_path):
    doc, work = setup(tmp_path)
    unplaced = []

    class Unplaced(FakeBlis):
        def __call__(self, argv, cwd):
            rep = json.loads(super().__call__(argv, cwd))
            unplaced.append(rep["points"][0]["name"])
            rep["points"][0] = {"name": unplaced[0], "basis": "not_simulated", "excluded": "refused"}
            return json.dumps(rep)
    out = drun.run(doc, work, "blis", scratch=tmp_path / "s", runner=Unplaced(place=lambda n: n))
    stage = next(iter(out["groups"].values()))["stage"]
    assert all(unplaced[0] not in names and len(names) == 8 for names in stage["on_front"].values())


def test_a_report_with_another_epsilon_is_refused(tmp_path):
    doc, work = setup(tmp_path)
    with pytest.raises(drun.DecisionRunError, match="DEC-5"):
        drun.run(doc, work, "blis", scratch=tmp_path / "s", runner=FakeBlis(epsilon=0.1))


def test_a_failed_command_a_missing_result_and_a_report_of_other_points_stop_the_run(tmp_path):
    doc, work = setup(tmp_path)
    with pytest.raises(drun.DecisionRunError, match="exploded"):
        drun.run(doc, work, "blis", scratch=tmp_path / "s", runner=FakeBlis(fail="exploded"))
    unit = doc["groups"]["qwen3.5|h100|fp8|8192x1024"]["points"][0]["name"]
    drun.find_result(work, unit).unlink()
    with pytest.raises(drun.DecisionRunError, match="no Result"):
        drun.run(doc, work, "blis", scratch=tmp_path / "s", runner=FakeBlis())
    keep_results(work, doc)

    class Wrong(FakeBlis):
        def __call__(self, argv, cwd):
            rep = json.loads(super().__call__(argv, cwd))
            rep["points"].pop()
            return json.dumps(rep)
    with pytest.raises(drun.DecisionRunError, match="names"):
        drun.run(doc, work, "blis", scratch=tmp_path / "s", runner=Wrong())
    with pytest.raises(drun.DecisionRunError, match="no report"):
        drun.run(doc, work, "blis", scratch=tmp_path / "s", runner=lambda argv, cwd: "not json")
    for text in ("[]", "3", "null"):      # a report whose top level is not an object is a refusal of the run, not a crash
        with pytest.raises(drun.DecisionRunError, match="no report"):
            drun.run(doc, work, "blis", scratch=tmp_path / "s", runner=lambda argv, cwd, text=text: text)


def test_two_cases_with_different_artifacts_are_refused(tmp_path):
    f = {**facets_of(GRID), **{k + "-b": v for k, v in facets_of(GRID, hardware="h200").items()}}
    doc, work = setup(tmp_path, f)

    class Drift(FakeBlis):
        def __call__(self, argv, cwd):
            self.artifact = {**ART, "training_data_hash": f"sha256:{len(self.calls)}"}
            return super().__call__(argv, cwd)
    with pytest.raises(drun.DecisionRunError, match="differs"):
        drun.run(doc, work, "blis", scratch=tmp_path / "s", runner=Drift())


def test_a_result_kept_by_a_pool_worker_is_found(tmp_path):
    doc, work = setup(tmp_path, worker="w1234")
    blis = FakeBlis()
    drun.run(doc, work, "blis", scratch=tmp_path / "s", runner=blis)
    assert len(blis.calls[0]["names"]) == 9


def tree(tmp_path, cc=CC, models=()):
    """A tree for the binary to sit in: the shipped artifact's case_context, and the graphs of `models` (name -> graph)."""
    sub = tmp_path / "bin" / "substrate"
    (sub / "decision" / "artifact").mkdir(parents=True, exist_ok=True)
    (sub / "decision" / "artifact" / "artifact.json").write_text(json.dumps({"case_context": cc, "training_data_hash": ART["training_data_hash"]}))
    for name, graph in models:
        d = sub / "catalog" / "models" / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "graph.yaml").write_text(graph)
    return tmp_path / "bin" / "blis", sub / "catalog"


# A dense toy model: two layers of one attention GEMM (8 x 4) and an MLP (grouped over 2 experts, top 1: 3 x 6 x 4 x 2), a
# head (16 x 4) and a 10-word embedding of 4: total = 2 * (32 + 144) + 64 + 40 = 456, active = 2 * (32 + 72) + 64 = 272.
TOY = """kind: ModelGraph
global: {hidden_size: 4, vocab_size: 10, tie_word_embeddings: false}
layer_kinds:
- id: moe
  nodes:
  - {op: GEMM, role: qkv_proj, n: 8, k: 4}
  - {op: Attention, kind: gqa}
  - {op: GroupedGEMM, role: experts, n: 6, k: 4, experts: 2, top_k: 1}
stack: {pattern: [moe], repeat: 2}
head:
- {op: Elementwise, role: final_norm}
- {op: GEMM, role: lm_head, n: 16, k: 4}
"""


def test_a_model_the_artifact_holds_and_a_chip_it_holds_need_no_figures_beyond_the_workload_lengths(tmp_path):
    blis_path, cat = tree(tmp_path)
    doc, work = setup(tmp_path)
    blis = FakeBlis()
    drun.run(doc, work, str(blis_path), scratch=tmp_path / "s", runner=blis, catalog=cat)
    ctx = blis.calls[0]["context"]
    assert set(ctx) == {"*"} and set(ctx["*"]) == {"lisl", "losl"}               # nothing of the chip or the model is passed
    assert ctx["*"]["lisl"] == pytest.approx(math.log(8192)) and ctx["*"]["losl"] == pytest.approx(math.log(1024))


def test_a_model_the_artifact_lacks_is_given_its_parameter_counts_from_the_catalog_graph_and_only_for_its_own_points(tmp_path):
    blis_path, cat = tree(tmp_path, models=[("toy", TOY)])
    doc, work = setup(tmp_path)
    keep_results(work, doc, model="toy")
    blis = FakeBlis()
    drun.run(doc, work, str(blis_path), scratch=tmp_path / "s", runner=blis, catalog=cat)
    ctx = blis.calls[0]["context"]
    unit = blis.calls[0]["names"][0]
    assert ctx[unit] == {"m_tot": pytest.approx(math.log(456 / 1e9)), "m_act": pytest.approx(math.log(272 / 1e9))}
    assert set(ctx) == {"*", *blis.calls[0]["names"]} and "c_hbm" not in json.dumps(ctx)


def test_a_model_with_a_null_size_in_the_artifact_is_not_given_one(tmp_path):
    blis_path, cat = tree(tmp_path)
    doc, work = setup(tmp_path)
    keep_results(work, doc, model="glm-5.3")
    blis = FakeBlis()
    drun.run(doc, work, str(blis_path), scratch=tmp_path / "s", runner=blis, catalog=cat)
    assert set(blis.calls[0]["context"]) == {"*"}               # the trees were fitted with it missing; it stays missing


def test_a_case_whose_chip_or_model_cannot_be_given_the_figures_is_not_sent_to_the_stage_and_is_logged(tmp_path):
    blis_path, cat = tree(tmp_path)
    doc, work = setup(tmp_path)
    for model, chip, why in (("gpt-oss-120b", "a100-sxm", "chip 'a100-sxm'"), ("unlisted", "h100", "model 'unlisted'")):
        keep_results(work, doc, model=model, chip=chip)
        blis, log = FakeBlis(), []
        out = drun.run(doc, work, str(blis_path), scratch=tmp_path / "s", runner=blis, catalog=cat, log=log.append)
        assert blis.calls == [] and why in log[0] and "not sent to the stage" in log[0]
        assert next(iter(out["groups"].values()))["stage"] is None and out["artifact"] is None


def test_the_results_are_handed_over_as_the_scorer_kept_them(tmp_path):
    blis_path, cat = tree(tmp_path)
    doc, work = setup(tmp_path)
    blis = FakeBlis()
    drun.run(doc, work, str(blis_path), scratch=tmp_path / "s", runner=blis, catalog=cat)
    for d in blis.docs:
        assert d["metrics"]["itl_p90_ms"]["value"] == 0 and d["metrics"]["tpot_p90_ms"]["value"] == 12.5   # no figure is replaced


def test_a_tree_whose_artifact_is_not_the_one_the_binary_reports_is_refused(tmp_path):
    blis_path, cat = tree(tmp_path)
    (tmp_path / "bin" / "substrate" / "decision" / "artifact" / "artifact.json").write_text(
        json.dumps({"case_context": CC, "training_data_hash": "sha256:other"}))
    doc, work = setup(tmp_path)
    with pytest.raises(drun.DecisionRunError, match="not the binary's own"):
        drun.run(doc, work, str(blis_path), scratch=tmp_path / "s", runner=FakeBlis(), catalog=cat)
