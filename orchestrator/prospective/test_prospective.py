"""The prospective harness (issue #237): each source's freeze, the pulls, the points, scoring and the classes card.

Every row here is synthetic. The simulator is test_score_e2e's fake `blis`, so what is asserted is what the harness asked of
it and what it made of the answer.

Run: python3 -m pytest orchestrator/prospective/test_prospective.py
"""
import io
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ORCH = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ORCH / "ingest"))
sys.path.insert(0, str(ORCH / "nightly"))
sys.path.insert(0, str(ORCH))
import build_classes as bc  # noqa: E402
import freeze as fz  # noqa: E402
import prospective_night as pn  # noqa: E402
import prospective_score as ps  # noqa: E402
import sglang_nightly as sgn  # noqa: E402
import test_score_e2e as e2e  # noqa: E402
import vllm_ci_perf as vcp  # noqa: E402

SHA = "b6ca270c6227ad8d94299da63bd78519c331ccaa"
SOURCES = {"sources": [
    {"id": "vllm-ci-perf", "revision": {"ref": "713ed1ab", "cutoff": "2026-11-19"}},
    {"id": "sglang-nightly", "artifacts": [{"id": "a1", "revision": {"ref": "100"}}, {"id": "a2", "revision": {"ref": "120"}}]},
    {"id": "sglang-traces", "revision": {"ref": "x"}},
]}
WORKLOAD = """name: m-b200
gpu: B200
num_gpus: 8
vllm:
  model: org/m
  serve_args: >-
    --tensor-parallel-size 1
    --max-num-seqs 16
vllm_bench:
  configs:
    - name: 1k-in-1k-out
      dataset: random
      input_len: 1024
      output_len: 1024
      num_prompts: [8, 16]
      max_concurrency: [2, 4]
      repetitions: 3
      args:
        num_warmups: 4
"""


def row(**kw):
    r = {"date": "2026-12-01 10:00:00", "model": "org/m", "device": "b200", "tp": "1", "conc": "4", "isl": "1024",
         "osl": "1024", "precision": "fp8", "image": f"public.ecr.aws/q/vllm-release-repo:{SHA}-x86_64",
         "tput_per_gpu": "200.0", "output_tput_per_gpu": "100.0", "mean_ttft": "0.2", "mean_tpot": "0.01"}
    r.update(kw)
    return r


# ------------------------------------------------------------------ freeze

def test_each_source_has_its_own_freeze_from_the_ledger():
    v = fz.freeze_of(SOURCES, fz.VLLM_CI_PERF)
    assert v.date == "2026-11-19" and "cutoff" in v.basis
    assert v.row_is_prospective("2026-11-20 00:01:00") and not v.row_is_prospective("2026-11-19 23:59:00")
    s = fz.freeze_of(SOURCES, fz.SGLANG_NIGHTLY)
    assert s.date is None and s.pinned_runs == {100, 120}
    assert s.run_is_prospective(121) and not s.run_is_prospective(120) and not s.run_is_prospective(110)
    s = fz.with_run_day(s, "2026-11-19")
    assert s.date == "2026-11-19" and "run 120" in s.basis


def test_a_dormant_source_has_no_freeze_and_a_missing_cutoff_is_an_error():
    with pytest.raises(fz.FreezeError, match="dormant"):
        fz.freeze_of(SOURCES, fz.SGLANG_TRACES)
    with pytest.raises(fz.FreezeError, match="cutoff"):
        fz.freeze_of({"sources": [{"id": "vllm-ci-perf", "revision": {}}]}, fz.VLLM_CI_PERF)


# ------------------------------------------------------------------ vllm-ci-perf

def test_image_commit_reads_the_commit_through_the_architecture_suffix():
    assert vcp.image_commit(f"r.io/x/vllm:{SHA}-x86_64") == ("r.io/x/vllm", SHA)
    assert vcp.image_commit(f"r.io/x/vllm:{SHA}") == ("r.io/x/vllm", SHA)
    assert vcp.image_commit("r.io/x/vllm:nightly") == ("r.io/x/vllm", "")


def test_serve_flags_reads_values_bare_flags_and_equals():
    flags, extra = vcp.serve_flags("--tensor-parallel-size 4 --enable-expert-parallel --speculative-config.method mtp "
                                   "--x='{\"a\": 1}'")
    assert flags == {"tensor-parallel-size": "4", "enable-expert-parallel": True, "speculative-config.method": "mtp",
                     "x": '{"a": 1}'}
    assert extra == []


def test_a_workload_pairs_each_concurrency_with_its_request_count():
    rs = vcp.parse_workload(WORKLOAD.replace("  model: org/m\n", "  model: org/m\n  env:\n    VLLM_X: \"1\"\n"), "w.yaml")
    assert [(r["max_concurrency"], r["num_prompts"]) for r in rs] == [(2, 8), (4, 16)]
    assert rs[0]["serve_args"] == "--tensor-parallel-size 1 --max-num-seqs 16"
    assert rs[0]["num_warmups"] == 4 and rs[0]["repetitions"] == 3 and rs[0]["env"] == {"VLLM_X": "1"}


def _git(repo, *args, date=None):
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@example.com"}
    if date:
        env.update(GIT_AUTHOR_DATE=date, GIT_COMMITTER_DATE=date)
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, env=env)


@pytest.fixture
def perf_eval(tmp_path):
    repo = tmp_path / "perf-eval"
    (repo / "workloads").mkdir(parents=True)
    _git(repo, "init", "-q")
    (repo / "workloads" / "m.yaml").write_text(WORKLOAD)
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "one", date="2026-11-01T00:00:00+00:00")
    (repo / "workloads" / "m.yaml").write_text(WORKLOAD.replace("--max-num-seqs 16", "--max-num-seqs 32"))
    _git(repo, "commit", "-qam", "two", date="2026-12-05T00:00:00+00:00")
    return repo


def test_a_row_joins_the_recipe_in_force_at_its_own_date(perf_eval):
    rec = vcp.Recipes(perf_eval)
    early = vcp.point_of(row(), fz.freeze_of(SOURCES, fz.VLLM_CI_PERF), rec)
    late = vcp.point_of(row(date="2026-12-06 00:00:00"), fz.freeze_of(SOURCES, fz.VLLM_CI_PERF), rec)
    assert early["launch"]["args"]["max-num-seqs"] == "16" and late["launch"]["args"]["max-num-seqs"] == "32"
    assert early["identity"]["config_sha256"] != late["identity"]["config_sha256"]
    assert early["reasons"] == [] and early["workload"]["num_prompts"] == 16
    assert early["measured"] == {"ttft_us": 200000.0, "tpot_us": 10000.0, "output_tput_per_gpu": 100.0}
    assert early["identity"]["commit"] == SHA and early["disclaimer"] == fz.DISCLAIMER


def test_a_row_on_or_before_the_freeze_is_not_a_point_and_refusals_are_named(perf_eval):
    rec, f = vcp.Recipes(perf_eval), fz.freeze_of(SOURCES, fz.VLLM_CI_PERF)
    assert vcp.point_of(row(date="2026-11-19 12:00:00"), f, rec) is None
    p = vcp.point_of(row(conc="64", image="r/vllm:nightly", mean_ttft=None, output_tput_per_gpu=None), f, rec)
    assert p["reasons"] == ["build_unparseable:image tag names no full commit",
                            "value_not_recorded:launch: no perf-eval recipe at " + rec.commit_at(p["recorded"]["date"])[:12]
                            + " matches the row",
                            "value_not_recorded:measured: the row records no mean TTFT or TPOT",
                            "value_not_recorded:measured: the row records no output throughput"]


def test_the_pull_keeps_a_row_the_api_later_drops(tmp_path):
    path = tmp_path / "rows.jsonl"
    vcp.merge_rows(path, [row(), row(conc="2")])
    rows, new = vcp.merge_rows(path, [row(conc="2"), row(conc="8")])
    assert new == 1 and sorted(r["conc"] for r in rows) == ["2", "4", "8"]


def test_a_row_the_api_reserves_corrected_is_one_point_the_newer(tmp_path, perf_eval):
    path = tmp_path / "rows.jsonl"
    vcp.merge_rows(path, [row(mean_ttft="0.3")])
    rows, _ = vcp.merge_rows(path, [row()])
    assert len(rows) == 2
    pts = vcp.points(rows, fz.freeze_of(SOURCES, fz.VLLM_CI_PERF), vcp.Recipes(perf_eval))
    assert len(pts) == 1 and pts[0]["measured"]["ttft_us"] == 200000.0


def test_a_duplicate_point_id_is_refused_before_scoring(tmp_path, perf_eval):
    p = vcp.point_of(row(), fz.freeze_of(SOURCES, fz.VLLM_CI_PERF), vcp.Recipes(perf_eval))
    out = pn.unique([p, p])
    assert out[0]["reasons"] == [] and out[1]["reasons"] == ["value_conflict:point_id: another point has this id"]


def test_an_unreadable_workload_or_row_costs_only_its_rows(tmp_path, perf_eval):
    (perf_eval / "workloads" / "nested").mkdir()
    (perf_eval / "workloads" / "nested" / "bad.yaml").write_text(
        WORKLOAD.replace("num_prompts: [8, 16]", "num_prompts: [8]").replace("name: m-b200", "name: bad"))
    (perf_eval / "workloads" / "nested" / "n.yaml").write_text(
        WORKLOAD.replace("model: org/m", "model: org/n").replace("name: m-b200", "name: n-b200"))
    _git(perf_eval, "add", ".")
    _git(perf_eval, "commit", "-qm", "three", date="2026-12-07T00:00:00+00:00")
    rec, f = vcp.Recipes(perf_eval), fz.freeze_of(SOURCES, fz.VLLM_CI_PERF)
    late = row(date="2026-12-08 00:00:00")
    pts = vcp.points([late, row(date="2026-12-08 00:00:00", model="org/n"), row(date="2026-12-08 nonsense"),
                      row(date="2026-12-08 00:00:00", model="org/x")], f, rec)
    assert len(pts) == 4
    by_model = {p["identity"]["model"]: p for p in pts if "nonsense" not in p["recorded"]["date"]}
    assert by_model["org/m"]["reasons"] == [] and by_model["org/n"]["reasons"] == []     # nested files are read (ls-tree -r)
    assert any("unreadable there: workloads/nested/bad.yaml" in r for r in by_model["org/x"]["reasons"])
    assert any(r.startswith("value_not_recorded:date:") for p in pts for r in p["reasons"])


# ------------------------------------------------------------------ sglang-nightly

def consolidated(run_id, server_args=()):
    return {"run_id": str(run_id), "run_date": "2026-12-07T18:58:17+00:00", "commit_sha": "c" * 40, "branch": "main",
            "results": [{"gpu_config": "8-gpu-b200", "partition": 1, "model": "org/ m", "variant": "TP8",
                         "server_args": list(server_args),
                         "benchmarks": [{"batch_size": 1, "input_len": 1024, "output_len": 101, "latency_ms": 1100.0,
                                         "ttft_ms": 100.0}]},
                        {"gpu_config": "4-gpu-mi355x", "partition": 2, "model": "org/m", "variant": "TP4", "server_args": [],
                         "benchmarks": [{"batch_size": 8, "input_len": 1024, "output_len": 101, "latency_ms": 2100.0,
                                         "ttft_ms": 100.0}]}]}


def test_sglang_rows_without_server_args_are_refused_by_name():
    f = fz.with_run_day(fz.freeze_of(SOURCES, fz.SGLANG_NIGHTLY), "2026-11-19")
    pts = sgn.points([("9", consolidated(130)), ("8", consolidated(120))], f,
                     part_of=lambda hw: "b200" if hw == "b200" else None)
    assert len(pts) == 2                     # run 120 is pinned: never prospective
    b200 = next(p for p in pts if p["config"]["hardware"] == "b200")
    assert b200["config"]["model"] == "org/m" and b200["measured"] == {"ttft_us": 100000.0, "tpot_us": 10000.0}
    assert b200["reasons"] == ["value_not_recorded:launch: the consolidated metrics record no server_args"]
    mi = next(p for p in pts if p["config"]["hardware"] == "mi355x")
    assert "hardware_no_coefficients:mi355x" in mi["reasons"]
    out = ps.score_point(b200, None, Path("."))
    assert out["status"] == "refused" and out["g5_reason"] == {
        "code": "value_not_recorded", "subject": "launch: the consolidated metrics record no server_args"}


class FakeGH:
    def __init__(self, arts):
        self.arts = arts

    def list(self, run_id):
        return [a for a in self.arts if a.run == run_id]

    def download(self, art):
        b = io.BytesIO()
        with zipfile.ZipFile(b, "w") as z:
            z.writestr(f"{art.name}.json", json.dumps(consolidated(art.run)))
        return b.getvalue()


class Art:
    def __init__(self, id, run, name):
        self.id, self.run, self.name, self.created_at, self.expired = id, run, name, "2026-12-07T00:00:00Z", False


def test_the_sglang_pull_reads_the_freeze_day_and_fetches_each_new_artifact_once(tmp_path):
    asked = []

    def get_json(url):
        asked.append(url)
        if url.endswith("/actions/runs/120"):
            return {"created_at": "2026-11-19T03:00:00Z"}
        assert "created=%3E%3D2026-11-19" in url
        return {"workflow_runs": [{"id": 119}, {"id": 120}, {"id": 130}]}

    gh = FakeGH([Art(1, 130, "consolidated-metrics-130"), Art(2, 130, "server-logs")])
    f, did = sgn.pull(tmp_path, fz.freeze_of(SOURCES, fz.SGLANG_NIGHTLY), get_json, gh)
    assert f.date == "2026-11-19" and did == {"runs": 1, "artifacts_fetched": 1, "artifacts": 1, "artifacts_refused": 0}
    f2, did2 = sgn.pull(tmp_path, fz.freeze_of(SOURCES, fz.SGLANG_NIGHTLY), get_json, gh)
    assert did2["artifacts_fetched"] == 0 and sum(u.endswith("/runs/120") for u in asked) == 1
    assert [aid for aid, _ in sgn.stored_docs(tmp_path)] == ["1"]


def test_the_sglang_freeze_day_is_read_again_when_the_ledger_pins_a_newer_run(tmp_path):
    days = {"/actions/runs/120": "2026-11-19T03:00:00Z", "/actions/runs/125": "2026-11-25T03:00:00Z"}

    def get_json(url):
        for k, v in days.items():
            if url.endswith(k):
                return {"created_at": v}
        return {"workflow_runs": []}

    f, _ = sgn.pull(tmp_path, fz.freeze_of(SOURCES, fz.SGLANG_NIGHTLY), get_json, FakeGH([]))
    newer = {"sources": [{"id": "sglang-nightly", "artifacts": [{"id": "a", "revision": {"ref": "120"}},
                                                                 {"id": "b", "revision": {"ref": "125"}}]}]}
    f2, _ = sgn.pull(tmp_path, fz.freeze_of(newer, fz.SGLANG_NIGHTLY), get_json, FakeGH([]))
    assert (f.date, f2.date) == ("2026-11-19", "2026-11-25") and "run 125" in f2.basis


class BadGH(FakeGH):
    def download(self, art):
        if art.id == 1:
            b = io.BytesIO()
            with zipfile.ZipFile(b, "w") as z:
                z.writestr("a.json", "{}")
                z.writestr("b.json", "{}")
            return b.getvalue()
        return super().download(art)


def test_a_malformed_sglang_artifact_is_refused_once_and_the_rest_are_kept(tmp_path):
    def get_json(url):
        return {"created_at": "2026-11-19T03:00:00Z"} if url.endswith("/runs/120") else {"workflow_runs": [{"id": 130}]}

    gh = BadGH([Art(1, 130, "consolidated-metrics-a"), Art(2, 130, "consolidated-metrics-b")])
    _, did = sgn.pull(tmp_path, fz.freeze_of(SOURCES, fz.SGLANG_NIGHTLY), get_json, gh)
    assert did == {"runs": 1, "artifacts_fetched": 1, "artifacts": 1, "artifacts_refused": 1}
    assert sgn.load_index(tmp_path)["refused"]["1"]["reason"] == "holds 2 JSON files, expected one"
    _, did2 = sgn.pull(tmp_path, fz.freeze_of(SOURCES, fz.SGLANG_NIGHTLY), get_json, gh)
    assert did2["artifacts_fetched"] == 0 and [aid for aid, _ in sgn.stored_docs(tmp_path)] == ["2"]


# ------------------------------------------------------------------ scoring

def _env(tmp_path):
    env = ps.Env(blis=e2e._fake_blis(tmp_path), catalog=tmp_path / "catalog", registry=tmp_path / "registry",
                 engine_release="0.33.0", sim_build="v0.18.0", harness_commit="c" * 40, field_list=e2e.FIELDS)
    env.catalog_obj = e2e._catalog(tmp_path, {"org/m": "m"}, {"b200": (8, None)}, {})
    env.parts = {"b200"}
    return env


def test_a_prospective_vllm_row_is_simulated_as_its_recipe_and_graded_g4(tmp_path, perf_eval):
    p = vcp.point_of(row(), fz.freeze_of(SOURCES, fz.VLLM_CI_PERF), vcp.Recipes(perf_eval))
    env = _env(tmp_path)
    o = ps.score_point(p, env, tmp_path / "work")
    assert o["status"] == "scored", (o.get("g5_reason"), o.get("g5_further"), o.get("fault"))
    assert o["grade"] == "G4"
    kinds = {(s["kind"], s["subject"]) for s in o["substitutions"]}
    assert {("nightly_or_custom", "engine build"), ("client_difference", "warm-up requests"),
            ("client_difference", "repetitions")} <= kinds
    saw = e2e._saw(env)
    assert len(saw) == 1
    # the fake simulator answers 180 ms TTFT and 9 ms TPOT; the row measured 200 ms and 10 ms
    assert o["errors"]["ttft_us"] == pytest.approx(-10.0) and o["errors"]["tpot_us"] == pytest.approx(-10.0)
    # throughput: the simulated run's own output tokens over its duration, per GPU (tp 1), against the row's 100 tokens/s
    rows = [r for r in json.loads(next((tmp_path / "work" / "prospective").glob("*/result.json")).read_text())["request_rows"]
            if r["fate"] == "completed"]
    span_s = (max(r["arrival_us"] + r["e2e_us"] for r in rows) - min(r["arrival_us"] for r in rows)) / 1e6
    tput = sum(r["output_tokens"] for r in rows) / span_s
    assert len(rows) == 16 and o["predicted"]["output_tput_per_gpu"] == pytest.approx(tput)
    assert o["errors"]["output_tput_per_gpu"] == pytest.approx((tput - 100.0) / 100.0 * 100)


def test_a_chip_whose_catalog_entry_fixes_no_node_size_is_scored_on_an_assumed_hgx_node(tmp_path, perf_eval):
    p = vcp.point_of(row(), fz.freeze_of(SOURCES, fz.VLLM_CI_PERF), vcp.Recipes(perf_eval))
    env = _env(tmp_path)
    env.catalog_obj = e2e._catalog(tmp_path, {"org/m": "m"}, {"b200": (None, None)}, {})
    text, reasons, subs, b = ps.scenario(p, env)
    assert reasons == [] and "gpus_per_node: 8" in text
    o = ps.score_point(p, env, tmp_path / "work")
    assert o["status"] == "scored", (o.get("g5_reason"), o.get("g5_further"), o.get("fault"))
    assert ("estimated", "cluster.gpus_per_node") in {(s["kind"], s["subject"]) for s in o["substitutions"]}


@pytest.mark.parametrize("tp", [None, "", "two"])
def test_a_row_without_tp_is_refused(tmp_path, perf_eval, tp):
    p = vcp.point_of(row(tp=tp), fz.freeze_of(SOURCES, fz.VLLM_CI_PERF), vcp.Recipes(perf_eval))
    assert "value_not_recorded:parallel.tp: the row records no tensor-parallel size" in p["reasons"]
    assert ps.score_point(p, _env(tmp_path), tmp_path / "work")["status"] == "refused"


def test_an_exception_scoring_one_point_fails_that_point_only(tmp_path, perf_eval, monkeypatch):
    good = vcp.point_of(row(), fz.freeze_of(SOURCES, fz.VLLM_CI_PERF), vcp.Recipes(perf_eval))
    bad = {**good, "point_id": "bad"}
    real = ps.score_point
    monkeypatch.setattr(ps, "score_point", lambda p, env, work: (_ for _ in ()).throw(TypeError("boom"))
                        if p["point_id"] == "bad" else real(p, env, work))
    out = pn.score_all([good, bad], _env(tmp_path), tmp_path / "work", 2)
    assert [o["status"] for o in out] == ["scored", "failed"] and out[1]["fault"] == "harness_error:TypeError: boom"


def test_simulated_throughput_is_output_tokens_over_the_runs_duration_per_gpu():
    rows = [{"fate": "completed", "arrival_us": 0, "e2e_us": 2_000_000, "output_tokens": 100},
            {"fate": "completed", "arrival_us": 1_000_000, "e2e_us": 3_000_000, "output_tokens": 300},
            {"fate": "dropped", "arrival_us": 0, "e2e_us": 9_000_000, "output_tokens": 999}]
    assert ps.output_tput_per_gpu(rows, 2) == pytest.approx(400 / 4.0 / 2)      # 0 s to 4 s, over 2 GPUs
    assert ps.output_tput_per_gpu(rows[2:], 1) is None


def test_a_model_the_catalog_lacks_is_refused_before_the_simulator(tmp_path, perf_eval):
    p = vcp.point_of(row(), fz.freeze_of(SOURCES, fz.VLLM_CI_PERF), vcp.Recipes(perf_eval))
    env = _env(tmp_path)
    env.catalog_obj = e2e._catalog(tmp_path, {}, {"b200": (8, None)}, {})
    o = ps.score_point(p, env, tmp_path / "work")
    assert o["status"] == "refused" and o["g5_reason"]["code"] == "not_in_catalog" and e2e._saw(env) == []
    assert o["g5_reason"]["subject"].startswith("org/m")


def scored(model, hw, isl, conc, pred_tput_scale, date="2026-12-01", meas_tput=None):
    meas_tput = 100.0 * conc if meas_tput is None else meas_tput
    return {"status": "scored", "grade": "G4", "identity": {"config_sha256": f"{model}{hw}{isl}{conc}"},
            "recorded": {"date": date, "measured_date": date},
            "config": {"model": model, "hardware": hw, "isl": isl, "osl": 100, "concurrency": conc, "gpus": 1},
            "measured": {"ttft_us": 1000.0, "tpot_us": 1000.0 * conc, "output_tput_per_gpu": meas_tput},
            "predicted": {"ttft_us": 1000.0, "tpot_us": 1000.0 * conc * pred_tput_scale,
                          "output_tput_per_gpu": meas_tput * pred_tput_scale},
            "errors": {"ttft_us": 0.0, "tpot_us": (pred_tput_scale - 1) * 100,
                       "output_tput_per_gpu": (pred_tput_scale - 1) * 100}, "substitutions": []}


def test_regret_ranks_one_point_per_configuration_and_says_when_groups_are_too_few():
    few = ps.regret([scored("m", "b200", 1024, c, 1.0) for c in (1, 2, 4)])
    assert few["groups"] == 1 and few["regret"] == "too few groups"
    many = [scored(f"m{i}", "b200", 1024, c, 1.0) for i in range(10) for c in (1, 2, 4)]
    many.append(scored("m0", "b200", 1024, 1, 1.0, date="2026-11-30"))   # an older measurement of a config: not counted twice
    r = ps.regret(many)
    assert r["groups"] == 10 and r["configs"] == 30 and r["regret"] == pytest.approx(0.0)
    assert r["value"] == "output_tput_per_gpu"


def test_regret_ranks_on_the_recorded_throughput_not_one_derived_from_the_latencies():
    # Every group's latencies say concurrency 4 is best (it has the highest conc / latency), but the benchmark recorded
    # concurrency 2 as best. BLIS predicts each recorded throughput exactly except that it puts concurrency 4 first: its
    # pick loses (300 - 270) / 300 = 10% of the best recorded throughput in every group.
    pts = []
    for i in range(10):
        pts += [scored(f"m{i}", "b200", 1024, 1, 1.0, meas_tput=100.0), scored(f"m{i}", "b200", 1024, 2, 1.0, meas_tput=300.0),
                scored(f"m{i}", "b200", 1024, 4, 1.2, meas_tput=270.0)]          # predicted 324 > 300
    r = ps.regret(pts)
    assert r["groups"] == 10 and r["regret"] == pytest.approx(0.1) and r["top1"] == 0.0


# ------------------------------------------------------------------ the card

def test_the_night_writes_a_prospective_class_with_its_disclaimer_freeze_and_regret(tmp_path):
    f = fz.freeze_of(SOURCES, fz.VLLM_CI_PERF)
    refused = {"status": "refused", "grade": "G5", "g5_reason": {"code": "not_in_catalog", "subject": "mi355x"},
               "recorded": {"date": "2026-12-02", "measured_date": "2026-12-02"}}
    outcomes = [scored("m", "b200", 1024, c, 1.1) for c in (1, 2, 4)] * 4 + [refused]
    meta = {"command": "test", "heads": {}, "pulled_at": "2026-12-09"}
    cls = pn.write_source(tmp_path, fz.VLLM_CI_PERF, f, outcomes, {"rows": 13}, meta)
    c = json.loads(cls.read_text())
    assert c["kind"] == "prospective" and c["disclaimer"] == fz.DISCLAIMER == bc.DISCLAIMER
    assert c["freeze"] == {"date": "2026-11-19", "basis": f.basis}
    assert c["counts"] == {"points": 13, "scored": 12, "refused": 1, "failed": 0, "withheld": 0}
    assert c["grades"]["G4"] == 12 and c["accuracy_by_grade"]["G4"]["tpot"]["mape"] == pytest.approx(10.0)
    assert c["accuracy_by_grade"]["G4"]["tput"]["mape"] == pytest.approx(10.0) and c["accuracy_by_grade"]["G4"]["tput"]["n"] == 12
    assert c["regret"]["regret"] == "too few groups"
    summary = json.loads((tmp_path / "vllm-ci-perf" / "summary.json").read_text())
    assert "measured" not in json.dumps(summary).replace("measured_dates", "")      # derived values only
    doc = {"format": bc.FORMAT, "generated_at": "x", "snapshot_id": None,
           "classes": [{"id": "inferencex", "label": "l", "kind": "regular", "interim": False, "note": "n",
                        "counts": {"points": 0, "scored": 0, "refused": 0, "failed": 0, "withheld": 0},
                        "grades": {g: 0 for g in bc.GRADES}, "accuracy_by_grade": {g: {s: {"n": 0, "mape": bc.TOO_FEW,
                                                                                               "signed_median": bc.TOO_FEW}
                                                                                           for s in ("ttft", "tpot")}
                                                                                       for g in bc.GRADED},
                        "refusals": [], "substitutions": [], "provenance": {"command": "c", "heads": {}, "pulled_at": "p"}},
                       c]}
    assert bc.check(doc) == []
    c["disclaimer"] = "held-out"
    assert any("disclaimer" in p for p in bc.check(doc))
