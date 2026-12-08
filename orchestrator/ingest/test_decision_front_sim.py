"""The decision stage through a real `blis front`: three configurations at three concurrencies, simulated with `blis run` on the
example scenarios of the pinned tree, then run through decision_run and graded by decision_grades.

BLIS_BIN names the blis binary. BLIS_SUBSTRATE names the substrate directory of the pinned tree (default: substrate/ beside the
binary): its catalog/ holds the chip files `--context` is derived from, and the example scenarios are in examplescenarios/ beside it
(or BLIS_EXAMPLES). Without BLIS_BIN every test here fails: a skipped test is not a passing one (X16).

Run: BLIS_BIN=/path/to/blis python3 -m pytest orchestrator/ingest/test_decision_front_sim.py
"""
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import decision_cases as dcs  # noqa: E402
import decision_grades as dg  # noqa: E402
import decision_run as drun  # noqa: E402
from test_decision_cases import METRICS, row  # noqa: E402

SCENARIOS = ("gpt-oss-120b-h100-fp4-vllm-tp2.yaml", "gpt-oss-120b-h100-fp4-vllm-tp2-2node.yaml",
             "deepseek-v4.1-flash-h100-tp8-dspark5.yaml")
CONCS = (2, 8, 32)


def _blis() -> Path:
    blis = os.environ.get("BLIS_BIN")
    if not blis:
        pytest.fail("set BLIS_BIN to a blis binary; these tests simulate and are never skipped (X16)")
    return Path(blis)


def _substrate(blis: Path) -> Path:
    return Path(os.environ.get("BLIS_SUBSTRATE") or blis.parent / "substrate")


def _simulate(blis: Path, scenario: str, conc: int, out: Path) -> dict:
    examples = Path(os.environ.get("BLIS_EXAMPLES") or _substrate(blis).parent / "examplescenarios")
    p = subprocess.run([str(blis), "run", "--scenarios", str(examples), "--scenario", scenario, "--concurrency", str(conc),
                        "--num-requests", "40", "--seed", "1", "--log", "error", "--output", str(out)],
                       capture_output=True, text=True, cwd=str(blis.parent), timeout=600)
    assert p.returncode == 0, p.stderr[-2000:]
    return json.loads(out.read_text())


@pytest.fixture(scope="module")
def case(tmp_path_factory):
    """work/single_turn/<unit>/result.json for nine units, and the decision cases built from their records."""
    blis = _blis()
    root = tmp_path_factory.mktemp("front")
    facets = {}
    for k, scenario in enumerate(SCENARIOS):
        for conc in CONCS:
            unit = f"{k}{conc:03d}".rjust(64, "0")
            d = root / "work" / "single_turn" / unit
            d.mkdir(parents=True)
            doc = _simulate(blis, scenario, conc, d / "result.json")
            figs = {m: doc["metrics"][m]["value"] for m in ("total_tokens_per_second_per_gpu", "interactivity_p90", "ttft_p90_ms")}
            measured = {"tput_per_gpu": figs["total_tokens_per_second_per_gpu"] * 1.1,
                        "p90_intvty": figs["interactivity_p90"] * 0.9, "p90_ttft": figs["ttft_p90_ms"] / 1000 * 1.2}
            rec = dcs.decision_of(row(model="gpt-oss-120b", decode_tp=2 ** (k + 1), conc=conc, isl=1024, osl=256), measured, doc,
                                  date="2026-06-01")
            assert rec["predicted"] is not None
            facets[unit] = {"identity": {"benchmark_type": "single_turn"}, "decision": rec}
    return root, dcs.collect(facets)


def test_the_stage_report_names_every_point_lists_them_on_each_front_and_grades(case):
    root, doc = case
    blis = _blis()
    substrate = _substrate(blis)
    assert dcs.select(doc)[1]["cases"] == 1
    out = drun.run(doc, root / "work", str(blis), scratch=root / "scratch", catalog=substrate / "catalog")
    assert out["artifact"]["training_data_hash"] and out["artifact"]["writer_commit"]
    (key, g), = out["groups"].items()
    on_front = g["stage"]["on_front"]
    names = {p["name"] for p in g["points"]}
    assert set(on_front) == {"XI", "XT", "IT", "XIT"}
    for front, listed in on_front.items():
        assert listed and set(listed) <= names, front
    assert sum(len(v) for v in g["stage"]["p"].values()) > 0                 # --all-pairs
    cases, _ = dcs.select(out)
    grade = dg.grade_case(cases[0], cases[0]["stage"])
    assert set(grade["variants"]) == {"blis", "stage"}
    for variant in grade["variants"].values():
        assert set(variant) == {"XI", "XT", "IT", "XIT"}
        assert all(0 <= v["f1"] <= 1 for v in variant.values())


def test_a_stage_asked_for_another_epsilon_is_refused_by_the_command_itself_or_by_the_dashboard(case):
    root, doc = case
    blis = _blis()
    with pytest.raises(drun.DecisionRunError):
        drun.run({**doc, "epsilon": 0.2}, root / "work", str(blis), scratch=root / "scratch")


def test_a_point_scored_through_the_real_simulator_carries_its_decision_record(monkeypatch, tmp_path):
    """score_single_turn writes the point's record: the row's three figures, the Result's three figures at cluster scope, and the
    configuration label of the row; the contract holding it validates."""
    import dataclasses
    import contract as c
    import score as sc
    import support as sp
    import test_score_e2e as e2e
    from test_score_real_blis import LOG
    blis = str(_blis())
    sub = _substrate(Path(blis))
    seen, real_run = [], sc.result.run

    def capture(*a, **k):
        out = real_run(*a, **k)
        seen.append(out[0])
        return out
    monkeypatch.setattr(sc.result, "run", capture)
    entry, env = e2e._setup(tmp_path, log=LOG, repo="openai/gpt-oss-120b", hardware="h100", conc=4, isl=1024, osl=128,
                            spec="none", chips={"h100": (8, 8)})
    entry["row"]["image"] = entry["build"]["image"] = "vllm/vllm-openai:v0.33.0"
    entry["build"]["ref"] = "v0.33.0"
    entry["row"]["metrics"].update(tput_per_gpu=900.0, p90_intvty=80.0, p90_ttft=0.9)
    env = dataclasses.replace(env, blis=blis, catalog=sub / "catalog", registry=sub / "registry", engine_release="0.33.0",
                              field_list=e2e._vllm_names_fields())
    env.catalog_obj = sp.Catalog(blis=blis, root=sub / "catalog")
    env.parts = {"h100"}
    o = sc._score_one(entry, tmp_path / "pull", tmp_path / "work", env)
    assert o.fidelity is not None, o.reasons
    rec = o.facets["decision"]
    (doc,) = seen
    m = doc["metrics"]
    assert rec["measured"] == {"x": 900.0, "i": 80.0, "t": 0.9} and rec["conc"] == 4
    assert rec["case"].endswith("|h100|fp8|1024x128") and rec["config"].startswith("vllm|tp1ep1")
    assert rec["predicted"] == {"x": m["total_tokens_per_second_per_gpu"]["value"], "i": m["interactivity_p90"]["value"],
                                "t": m["ttft_p90_ms"]["value"] / 1000}
    assert rec["date"] == o.identity["measured_date"] and rec["row_id"] == 1
    sc.write_contract(tmp_path / "contract", [o], {"ingest": "api", "blis": {"release": "v0.12.0", "commit_sha": "b" * 40,
                                                                             "catalog": "0.3.0", "registry": "v0.2.0",
                                                                             "extractor_version": "x"},
                                                   "simulator": env.simulator(), "harness_commit": env.harness_commit,
                                                   "experimental": False, "units": None,
                                                   "engine": {"kind": "vllm", "version": "0.33.0"}, "left_out_records": 0,
                                                   "vllm_ref": "v0.33.0", "vllm_max_distance": 2000, "fields_sha256": "d" * 64,
                                                   "pulled_at": "2026-10-23T00:00:00Z", "corpora": [], "pull_manifest_sha256": "e" * 64,
                                                   "source": {"name": "t", "url": "https://example.invalid/"}})
    assert c.validate_dir(tmp_path / "contract") == []


def _front(blis: Path, files, *extra) -> dict:
    p = subprocess.run([str(blis), "front", *map(str, files), "--all-pairs", "--epsilon", "0.05", *extra], capture_output=True, text=True,
                       cwd=str(blis.parent), timeout=300)
    assert p.returncode == 0, p.stderr[-1000:]
    return json.loads(p.stdout)


def test_the_dashboards_front_of_a_case_is_the_fronts_blis_front_answers_for_the_same_results(case, tmp_path):
    """The stage block of a case holds exactly the points `blis front` reports on each front, and the report is schema version 2
    with a front score for each point; `--context` carries only the workload lengths for a model and a chip the artifact holds."""
    root, doc = case
    blis = _blis()
    out = drun.run(doc, root / "work", str(blis), scratch=root / "scratch", catalog=_substrate(blis) / "catalog")
    (key, g), = out["groups"].items()
    files, _ = drun.write_results({"key": key, "points": g["points"]}, root / "work", tmp_path / "res")
    lengths = key.split("|")[3].split("x")
    ctx = tmp_path / "ctx.json"
    ctx.write_text(json.dumps({"*": {"lisl": math.log(int(lengths[0])), "losl": math.log(int(lengths[1]))}}))
    report = _front(blis, files, "--context", ctx)
    assert report["schema_version"] == 2
    for front in ("XI", "XT", "IT", "XIT"):
        flagged = sorted(pt["name"] for pt in report["points"] if pt["fronts"][front]["on_front"])
        assert sorted(g["stage"]["on_front"][front]) == flagged, front
        assert all(isinstance(pt["fronts"][front]["front_score"], float) for pt in report["points"])


def test_interactivity_is_one_thousand_over_the_p90_time_per_output_token_in_the_result_and_in_the_stage(case, tmp_path):
    """Design v5/v6 section 15: interactivity = 1000 / P90 per-request TPOT. The Result's interactivity_p90 is it, the dashboard's
    BLIS-alone figure reads it, and the stage places the point at the same figure whatever the Result says of the chunk gap."""
    root, doc = case
    blis = _blis()
    (key, g), = doc["groups"].items()
    for p in g["points"]:
        m = json.loads(drun.find_result(root / "work", p["name"]).read_text())["metrics"]
        assert m["interactivity_p90"]["value"] == pytest.approx(1000.0 / m["tpot_p90_ms"]["value"], rel=1e-9)
        assert p["predicted"]["i"] == pytest.approx(1000.0 / m["tpot_p90_ms"]["value"], rel=1e-9)
    files, _ = drun.write_results({"key": key, "points": g["points"][:3]}, root / "work", tmp_path / "res")
    docs = [json.loads(Path(f).read_text()) for f in files]
    lengths = key.split("|")[3].split("x")
    ctx = tmp_path / "ctx.json"
    ctx.write_text(json.dumps({"*": {"lisl": math.log(int(lengths[0])), "losl": math.log(int(lengths[1]))}}))
    report = _front(blis, files, "--context", ctx)
    for d, pt in zip(docs, report["points"]):
        assert pt["basis"] == "simulated"
        assert pt["log_interactivity"] == pytest.approx(math.log(1000.0 / d["metrics"]["tpot_p90_ms"]["value"]), rel=1e-6)
    # a chunk gap of 0 in the Result, as a replay prints it, changes nothing the stage reads
    for f, d in zip(files, docs):
        d["metrics"]["itl_p90_ms"]["value"] = 0
        Path(f).write_text(json.dumps(d))
    again = _front(blis, files, "--context", ctx)
    assert [pt["log_interactivity"] for pt in again["points"]] == [pt["log_interactivity"] for pt in report["points"]]
    assert all(pt["basis"] == "simulated" for pt in again["points"])


def test_the_graph_count_is_the_training_tables_for_every_model_of_the_shipped_artifact():
    """The count reproduces the shipped artifact's case_context for every catalog name it lists, a property of the count and not
    of a toy graph."""
    substrate = _substrate(_blis())
    cc = json.loads((substrate / "decision/artifact/artifact.json").read_text())["case_context"]
    checked = 0
    for key, entry in cc["models"].items():
        if entry["m_tot"] is None:
            continue
        for name in entry.get("names", []):
            fig = drun.model_figures(substrate / "catalog", name)
            if fig is None or name.endswith(("eagle3", "eagle3-gqa", "dspark")):      # a drafter's graph is not the model's
                continue
            assert fig["m_tot"] == pytest.approx(entry["m_tot"], abs=2e-4), name
            assert fig["m_act"] == pytest.approx(entry["m_act"], abs=2e-3), name
            checked += 1
    assert checked >= 15
