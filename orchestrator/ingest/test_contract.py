"""Tests for the extractor-to-summary contract (orchestrator/ingest/CONTRACT.md).

Run: python3 orchestrator/ingest/test_contract.py
"""
import hashlib
import json

import pytest
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import contract as c  # noqa: E402

FIXTURE = HERE / "testdata" / "contract"
REPO = HERE.parent.parent

IDENT = {"source": "inferencex", "model": "dsv41flash", "hardware": "h200", "precision": "fp4",
         "framework": "vllm", "benchmark_type": "agentic_traces", "configuration_hash": "cd" * 32,
         "recipe_fingerprint": "ab" * 32, "conc": 4, "measured_date": "2026-09-21",
         "benchmark_run": 123}


def _copy(run: str) -> Path:
    d = Path(tempfile.mkdtemp()) / run
    shutil.copytree(FIXTURE / run, d)
    return d


def _lines(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def _write_lines(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(c.canonical_dumps(r) + "\n" for r in rows))


def _as_g1(rec: dict) -> dict:
    """A G1 record, which the scorer publishes for no point until grade.UNCHECKED_KINDS are
    graded: a G2 point of the scored release with its substitutions and client differences taken away."""
    requests = {**rec["requests"], "differences": []} if "requests" in rec else None
    return {**rec, "grade": "G1", "substitutions": [], **({"requests": requests} if requests else {})}


# ------------------------------------------------------------------ identity + encoding

def test_point_id_is_sha256_of_the_canonical_identity():
    # Worked by hand: sorted keys, no spaces.
    text = ('{"benchmark_run":123,"benchmark_type":"agentic_traces","conc":4,"configuration_hash":"'
            + "cd" * 32 + '","framework":"vllm","hardware":"h200","measured_date":"2026-09-21",'
            '"model":"dsv41flash","precision":"fp4","recipe_fingerprint":"' + "ab" * 32
            + '","source":"inferencex"}')
    assert c.point_id(IDENT) == hashlib.sha256(text.encode()).hexdigest()


def test_point_id_changes_with_the_measurement_date_and_the_benchmark_run():
    # A re-measurement is a different point, and so is another run on the same day.
    assert c.point_id(IDENT) != c.point_id({**IDENT, "measured_date": "2026-09-22"})
    assert c.point_id(IDENT) != c.point_id({**IDENT, "benchmark_run": 124})


def test_point_id_takes_a_null_fingerprint_and_a_null_run():
    assert c.point_id({**IDENT, "recipe_fingerprint": None, "benchmark_run": None})
    for bad in ({**IDENT, "recipe_fingerprint": ""}, {**IDENT, "benchmark_run": "123"},
                {**IDENT, "source": "another-source"}):
        try:
            c.point_id(bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad}")


def test_point_id_rejects_missing_or_extra_fields():
    for bad in ({k: v for k, v in IDENT.items() if k != "conc"}, {**IDENT, "blis_release": "v0.12.0"}):
        try:
            c.point_id(bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted {sorted(bad)}")


def test_point_id_rejects_a_string_concurrency():
    try:
        c.point_id({**IDENT, "conc": "4"})
    except ValueError:
        return
    raise AssertionError("accepted conc as a string")


def test_ratio_str_keeps_four_significant_figures_and_trailing_zeros():
    assert c.ratio_str(9787503, 9787503) == "1.000"
    assert c.ratio_str(21002240, 20039988) == "1.048"
    assert c.ratio_str(1, 3) == "0.3333"
    assert c.ratio_str(5, 0) is None and c.ratio_str(None, 3) is None


def test_canonical_dumps_sorts_keys_without_spaces_and_keeps_utf8():
    assert c.canonical_dumps({"b": 1, "a": [1, {"d": "→", "c": None}]}) == '{"a":[1,{"c":null,"d":"→"}],"b":1}'


# ------------------------------------------------------------------ the committed fixture

def test_committed_fixture_runs_are_valid():
    for run in ("run-a", "run-b"):
        assert c.validate_dir(FIXTURE / run) == [], run


def test_committed_fixture_matches_its_generator():
    # The fixture is generated; generate into a temp dir (never over the committed files) and compare.
    tmp = Path(tempfile.mkdtemp())
    subprocess.run([sys.executable, str(FIXTURE / "build_fixture.py"), str(tmp)], check=True,
                   capture_output=True)
    for run in ("run-a", "run-b"):
        for name in c.CONTRACT_FILES:
            assert (FIXTURE / run / name).read_bytes() == (tmp / run / name).read_bytes(), f"{run}/{name}"


def test_fixture_run_b_shares_all_but_one_scored_point_with_run_a():
    def ids(run, name):
        return {json.loads(x)["point_id"] for x in (FIXTURE / run / name).read_text().splitlines() if x}
    a, b = ids("run-a", c.FIDELITY_JSONL), ids("run-b", c.FIDELITY_JSONL)
    assert len(a) == 9 and len(b) == 8 and b < a
    dropped = (a - b).pop()
    assert dropped in ids("run-b", c.FAILED_JSONL)
    assert dropped not in ids("run-b", c.NOT_SCORED_JSONL)


def test_the_fixture_holds_g2_and_g4_but_no_g1_while_four_conditions_are_not_graded():
    # Every scored point names the four G1 conditions nobody grades yet, so none is G1, and a G3
    # (another release with no changed function) needs an engine that publishes its ported list.
    recs = _lines(FIXTURE / "run-a" / c.FIDELITY_JSONL)
    assert {r["grade"] for r in recs} == {"G2", "G4"}
    unchecked = [{"kind": "unevaluated", "subject": k, "detail": f"{k} is unevaluated"}
                 for k in ("coefficient_range", "kernel_hash", "resolved_differs", "value_class")]
    for r in recs:
        assert [s for s in r["substitutions"] if s["kind"] == "unevaluated"] == unchecked, r["point_id"]
    assert {r["grade"] for r in _lines(FIXTURE / "run-a" / c.NOT_SCORED_JSONL)} == {"G5"}


# ------------------------------------------------------------------ the validator catches breakage

def test_validator_reports_a_missing_file():
    d = _copy("run-a")
    (d / c.FACETS_JSON).unlink()
    assert c.validate_dir(d) == ["missing facets.json"]


def test_validator_rejects_a_changed_csv_header():
    d = _copy("run-a")
    text = (d / c.POINTS_CSV).read_text().replace("measured_date", "date", 1)
    (d / c.POINTS_CSV).write_text(text)
    assert any("header" in p for p in c.validate_dir(d))


def test_validator_rejects_a_point_id_that_does_not_hash_from_its_identity():
    d = _copy("run-a")
    facets = json.loads((d / c.FACETS_JSON).read_text())
    pid = next(iter(facets))
    facets[pid]["identity"]["conc"] += 1
    (d / c.FACETS_JSON).write_text(c.canonical_dumps(facets) + "\n")
    assert any("hashes to a different id" in p for p in c.validate_dir(d))




def test_validator_rejects_a_scored_point_graded_g5():
    d = _copy("run-a")
    rows = _lines(d / c.FIDELITY_JSONL)
    rows[0]["grade"] = "G5"
    _write_lines(d / c.FIDELITY_JSONL, rows)
    assert any("grade" in p and "G5" in p for p in c.validate_dir(d))


def test_validator_rejects_a_g5_reason_off_the_closed_list():
    # COV-5: G5 is only for design §11.4's reasons.
    for code in ("looked_wrong", "blis_crashed", "setting_not_modelled"):
        d = _copy("run-a")
        rows = _lines(d / c.NOT_SCORED_JSONL)
        rows[0]["g5_reason"] = rows[0]["g5_reasons"][0] = {"code": code}
        _write_lines(d / c.NOT_SCORED_JSONL, rows)
        assert any(f"G5 reason {code!r}" in p for p in c.validate_dir(d)), code


def test_validator_rejects_unsorted_g5_reasons_and_a_reason_not_among_them():
    d = _copy("run-a")
    rows = _lines(d / c.NOT_SCORED_JSONL)
    two = next(r for r in rows if len(r["g5_reasons"]) == 2)
    two["g5_reasons"].reverse()
    _write_lines(d / c.NOT_SCORED_JSONL, rows)
    assert any("g5_reasons must be sorted" in p for p in c.validate_dir(d))
    d = _copy("run-a")
    rows = _lines(d / c.NOT_SCORED_JSONL)
    rows[0]["g5_reason"] = {"code": "value_conflict", "subject": "max_num_seqs"}
    _write_lines(d / c.NOT_SCORED_JSONL, rows)
    assert any("not one of its g5_reasons" in p for p in c.validate_dir(d))


def test_validator_rejects_a_fault_that_is_not_a_run_fault():
    d = _copy("run-b")
    rows = _lines(d / c.FAILED_JSONL)
    rows[0]["faults"] = ["model_not_in_catalog"]
    _write_lines(d / c.FAILED_JSONL, rows)
    assert any("failed.jsonl:1 at faults/0" in p for p in c.validate_dir(d))


def test_validator_rejects_a_point_that_is_both_not_scored_and_failed():
    d = _copy("run-b")
    ns = _lines(d / c.NOT_SCORED_JSONL)
    f = _lines(d / c.FAILED_JSONL)
    _write_lines(d / c.FAILED_JSONL, sorted(f + [{**{k: v for k, v in ns[0].items() if not k.startswith(("g5", "grade"))},
                                                  "faults": ["blis_refused"]}], key=lambda r: r["point_id"]))
    assert any("both not scored and failed" in p for p in c.validate_dir(d))


def test_validator_requires_the_counts_to_sum_to_the_points():
    # COV-1: every point is graded G1 to G4, listed as G5, or listed as failed, exactly once.
    d = _copy("run-b")
    prov = json.loads((d / c.PROVENANCE_JSON).read_text())
    prov["points"] += 1
    (d / c.PROVENANCE_JSON).write_text(c.canonical_dumps(prov) + "\n")
    assert any("(COV-1)" in p for p in c.validate_dir(d))


def test_validator_holds_each_grade_to_the_points_release():
    # COV-6: a point measured on another release is G3 or G4; one on the scored release is G1 or G2.
    # (The fixture holds no G1; a G2 point stands for the pair.)
    d = _copy("run-a")
    rows = _lines(d / c.FIDELITY_JSONL)
    g2 = next(r for r in rows if r["grade"] == "G2")
    g2["run_release"] = "0.25.0"
    _write_lines(d / c.FIDELITY_JSONL, rows)
    assert any("COV-6" in p for p in c.validate_dir(d))
    d = _copy("run-a")
    prov = json.loads((d / c.PROVENANCE_JSON).read_text())
    prov["engine"]["version"] = "0.32.0"
    (d / c.PROVENANCE_JSON).write_text(c.canonical_dumps(prov) + "\n")
    assert any("COV-6" in p for p in c.validate_dir(d))


def test_validator_requires_one_simulator_build_for_every_point():
    # COV-6: one simulator release produced every score, failed points included.
    d = _copy("run-b")
    rows = _lines(d / c.FIDELITY_JSONL)
    rows[0]["simulator"] = {**rows[0]["simulator"], "build": "v0.99.0"}
    _write_lines(d / c.FIDELITY_JSONL, rows)
    assert any("COV-6" in p for p in c.validate_dir(d))
    d = _copy("run-b")
    rows = _lines(d / c.FAILED_JSONL)
    rows[0]["simulator"] = {"build": "v0.11.0", "engine": {"kind": "vllm", "version": "0.32.0"},
                            "harness_commit": "0123456789abcdef0123456789abcdef01234567"}
    _write_lines(d / c.FAILED_JSONL, rows)
    assert any("COV-6" in p for p in c.validate_dir(d))
    d = _copy("run-b")
    prov = json.loads((d / c.PROVENANCE_JSON).read_text())
    prov["simulator"]["build"] = "v0.12.0"
    (d / c.PROVENANCE_JSON).write_text(c.canonical_dumps(prov) + "\n")
    assert any("simulator.build" in p for p in c.validate_dir(d))


def test_validator_rejects_a_graded_point_that_names_no_substitution():
    # COV-4: every substitution is named; a G2 point with none is refused by the schema.
    d = _copy("run-a")
    rows = _lines(d / c.FIDELITY_JSONL)
    g2 = next(r for r in rows if r["grade"] == "G2")
    g2["substitutions"] = []
    _write_lines(d / c.FIDELITY_JSONL, rows)
    assert any("substitution" in p for p in c.validate_dir(d))


def test_validator_rejects_a_point_that_is_both_scored_and_not_scored():
    d = _copy("run-a")
    scored = _lines(d / c.FIDELITY_JSONL)[0]["point_id"]
    rows = _lines(d / c.NOT_SCORED_JSONL)
    rows[0]["point_id"] = scored
    _write_lines(d / c.NOT_SCORED_JSONL, rows)
    assert any("is also scored" in p for p in c.validate_dir(d))


def test_validator_rejects_non_canonical_json():
    d = _copy("run-a")
    prov = json.loads((d / c.PROVENANCE_JSON).read_text())
    (d / c.PROVENANCE_JSON).write_text(json.dumps(prov, indent=2) + "\n")
    assert "provenance.json is not canonical JSON" in c.validate_dir(d)


def test_validator_reports_malformed_files_instead_of_raising():
    cases = {
        c.FIDELITY_JSONL: lambda d: (d / c.FIDELITY_JSONL).write_text("{not json\n"),
        c.FACETS_JSON: lambda d: (d / c.FACETS_JSON).write_text("[1, 2]\n"),
        c.PROVENANCE_JSON: lambda d: (d / c.PROVENANCE_JSON).write_text("{oops\n"),
        c.POINTS_CSV: lambda d: (d / c.POINTS_CSV).write_text(",".join(c.POINTS_HEADER) + "\nshort,row\n"),
        "identity": lambda d: (d / c.FACETS_JSON).write_text(c.canonical_dumps(
            {k: {**v, "identity": "x"} for k, v in json.loads((d / c.FACETS_JSON).read_text()).items()}) + "\n"),
    }
    for name, breaker in cases.items():
        d = _copy("run-a")
        breaker(d)
        problems = c.validate_dir(d)          # must not raise
        assert problems, name


def test_validator_rejects_extra_facets():
    d = _copy("run-a")
    facets = json.loads((d / c.FACETS_JSON).read_text())
    facets["0" * 64] = next(iter(facets.values()))
    (d / c.FACETS_JSON).write_text(c.canonical_dumps(facets) + "\n")
    assert "facets.json ids != points.csv ids" in c.validate_dir(d)


def test_validator_rejects_unsorted_rows_args_and_lines():
    d = _copy("run-a")
    lines = (d / c.POINTS_CSV).read_text().splitlines()
    (d / c.POINTS_CSV).write_text("\n".join([lines[0], *reversed(lines[1:])]) + "\n")
    assert any("rows are not in" in p for p in c.validate_dir(d))
    d = _copy("run-a")
    rows = _lines(d / c.FIDELITY_JSONL)
    multi = next(r for r in rows if len(r["args"]) > 1)
    multi["args"].reverse()
    _write_lines(d / c.FIDELITY_JSONL, rows)
    assert any("args are not sorted" in p for p in c.validate_dir(d))
    d = _copy("run-a")
    _write_lines(d / c.NOT_SCORED_JSONL, list(reversed(_lines(d / c.NOT_SCORED_JSONL))))
    assert any("not_scored.jsonl: lines are not sorted" in p for p in c.validate_dir(d))


def test_validator_rejects_a_csv_concurrency_or_grade_that_disagrees():
    d = _copy("run-a")
    lines = (d / c.POINTS_CSV).read_text().splitlines()
    cols = lines[1].split(",")
    conc_col, grade_col = c.POINTS_HEADER.index("concurrency"), c.POINTS_HEADER.index(c.GRADE_COLUMN)
    cols[conc_col] = str(int(cols[conc_col]) + 1)
    cols[grade_col] = "G3" if cols[grade_col] != "G3" else "G2"
    lines[1] = ",".join(cols)
    (d / c.POINTS_CSV).write_text("\n".join(lines) + "\n")
    problems = c.validate_dir(d)
    assert any("concurrency disagrees" in p for p in problems)
    assert any("its record" in p for p in problems)




def test_an_estimated_build_is_scored_and_named():
    recs = [r for r in _lines(FIXTURE / "run-a" / c.FIDELITY_JSONL) if r["build"].get("why") == "custom_build"]
    assert len(recs) == 1 and recs[0]["grade"] == "G4" and recs[0]["run_release"] is None
    assert [s["kind"] for s in recs[0]["substitutions"]] == [
        "nightly_or_custom", "unevaluated", "unevaluated", "unevaluated", "unevaluated"]


def test_validator_requires_every_provenance_key():
    for key in c.PROVENANCE_KEYS:
        d = _copy("run-a")
        prov = json.loads((d / c.PROVENANCE_JSON).read_text())
        del prov[key]
        (d / c.PROVENANCE_JSON).write_text(c.canonical_dumps(prov) + "\n")
        assert f"provenance.json: missing {key}" in c.validate_dir(d), key




def test_validator_rejects_a_facets_record_missing_a_key_the_builder_reads():
    d = _copy("run-a")
    facets = json.loads((d / c.FACETS_JSON).read_text())
    del facets[next(iter(facets))]["sweep_id"]
    (d / c.FACETS_JSON).write_text(c.canonical_dumps(facets) + "\n")
    assert any("lacks sweep_id" in p for p in c.validate_dir(d))


def _sweep(points: list[tuple[str, int, str]]):
    """facets + points.csv rows for (point id, concurrency, spec_method), all in one sweep."""
    base = {"sweep_id": "2151|deepseek-v4-pro-b200-fp4-vllm-tp8|1k1k", "scenario": "deepseek-v4-pro-b200-fp4-vllm-tp8",
            "label": "1k1k", "workload": "1024:1024", "vllm_version": "0.25.0", "precision": "fp4",
            "parallelism": {"tp": 8, "pp": 1, "dp": 1, "ep": 1}}
    facets = {pid: {**base, "spec_method": spec} for pid, _, spec in points}
    rows = [{"point_id": pid, "concurrency": str(conc)} for pid, conc, _ in points]
    return facets, rows


def test_validator_rejects_a_sweep_with_two_points_at_one_concurrency():
    # The InferenceX shape behind PR #31's review: one workflow ran a layout with and without MTP,
    # and both shared a sweep, so two points sat at c=1 and the trend's anchor got a value.
    facets, rows = _sweep([("a", 1, "none"), ("b", 2, "none"), ("c", 1, "none")])
    assert any("two points at one concurrency" in p for p in c._sweep_problems(facets, rows))
    facets, rows = _sweep([("a", 1, "none"), ("b", 2, "none"), ("c", 4, "none")])
    assert c._sweep_problems(facets, rows) == []


def test_validator_rejects_a_sweep_that_mixes_drafters():
    facets, rows = _sweep([("a", 1, "mtp"), ("b", 2, "none")])
    assert any("mixes spec_method" in p for p in c._sweep_problems(facets, rows))


def test_the_fixture_sweeps_are_one_deployment_each():
    d = FIXTURE / "run-a"
    facets = json.loads((d / c.FACETS_JSON).read_text())
    rows = [{"point_id": pid, "concurrency": str(f["identity"]["conc"])} for pid, f in facets.items()]
    assert c._sweep_problems(facets, rows) == []


def test_cli_exit_codes():
    good = subprocess.run([sys.executable, str(HERE / "contract.py"), str(FIXTURE / "run-a")],
                          capture_output=True, text=True)
    assert good.returncode == 0 and "VALID" in good.stdout
    d = _copy("run-a")
    (d / c.POINTS_CSV).unlink()
    bad = subprocess.run([sys.executable, str(HERE / "contract.py"), str(d)], capture_output=True, text=True)
    assert bad.returncode == 1 and "missing points.csv" in bad.stderr


# ------------------------------------------------------------------ the summary schemas

def _summary_validator(version: int):
    sys.path.insert(0, str(REPO / "orchestrator"))
    import validate_summary_v2 as vs
    return vs.validator(version)


FROZEN_V2 = REPO / "web" / "testdata" / "render-fixture.v2.summary.json"


def _published_v2(data: Path | None = None) -> dict:
    """The newest published v2 snapshot. `latest` is whatever the last night published, and since the M3.0 scorer that is
    a v3 snapshot; these tests are about the frozen v2 form, so they read the newest snapshot that is one.

    The nightly keeps only the newest API snapshots (KEEP_API), so the last v2 one is pruned once enough v3 nights follow
    it (the v0.20.0 night dropped 2026-10-31). Then the v2 render fixture stands in: a v2 summary whose bytes
    test_build_summary_v2.py pins, so it is as frozen as a published one."""
    root = data or REPO / "data"
    for f in sorted(root.glob("snapshots/*/summary.json"), key=lambda f: f.parent.name, reverse=True):
        doc = json.loads(f.read_text())
        if doc.get("schema_version") == 2:
            return doc
    return json.loads(FROZEN_V2.read_text())


def test_the_published_v2_snapshot_is_the_newest_v2_one_when_latest_is_v3():
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        for sid, version in (("2026-10-31_a", 2), ("2026-11-09_b", 2), ("2026-11-17_c", 3)):
            d = Path(tmp) / "snapshots" / sid
            d.mkdir(parents=True)
            (d / "summary.json").write_text(json.dumps({"schema_version": version, "snapshot_id": sid}))
        assert _published_v2(Path(tmp))["snapshot_id"] == "2026-11-09_b"
        for sid in ("2026-10-31_a", "2026-11-09_b"):     # every v2 snapshot pruned: the frozen fixture stands in
            (Path(tmp) / "snapshots" / sid / "summary.json").unlink()
        assert _published_v2(Path(tmp)) == json.loads(FROZEN_V2.read_text())
        assert _published_v2(Path(tmp))["schema_version"] == 2


def test_the_frozen_v2_form_is_still_checked_after_retention_prunes_every_v2_snapshot():
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp) / "snapshots" / "2026-11-30_d"
        d.mkdir(parents=True)
        (d / "summary.json").write_text(json.dumps({"schema_version": 3, "snapshot_id": "2026-11-30_d"}))
        doc = _published_v2(Path(tmp))
    assert doc["schema_version"] == 2
    assert list(_summary_validator(2).iter_errors(doc)) == []


def _v3() -> dict:
    sys.path.insert(0, str(REPO / "orchestrator"))
    import build_summary_v2 as b2
    # The builder now writes version 7: v3 plus an optional `decisions` block (v5), a point's optional estimate (v6) and throughput
    # per GPU as a third metric (v7, #251). With no decisions or estimate, a v3 document is the build without throughput. The v3
    # schema is frozen (COV-8), and these tests keep holding a v3 document to it.
    doc = b2.build(FIXTURE / "run-a", generated_at="2026-10-23T00:00:00Z", evaluator_commit="test")
    return {**_without_throughput(doc), "schema_version": 3, "metrics": ["ttft", "tpot"]}


def _without_throughput(x):
    """`x` with every throughput key (v7's "tput" and "tput_per_gpu") taken out, at any depth."""
    if isinstance(x, dict):
        return {k: _without_throughput(v) for k, v in x.items() if k not in ("tput", "tput_per_gpu")}
    if isinstance(x, list):
        return [_without_throughput(v) for v in x]
    return x


def _first_point(doc: dict) -> dict:
    return doc["matrix"][0]["rows"][0]["rows"][0]["rows"][0]["rows"][0]


def test_the_v2_schema_still_reads_the_published_snapshot_and_its_frozen_fidelity_record():
    # COV-8: published v2 snapshots never change; their schema and fidelity record are frozen.
    v = _summary_validator(2)
    doc = _published_v2()
    assert list(v.iter_errors(doc)) == []
    _first_point(doc)["fidelity"]["build"]["distance"] = "near"
    assert not v.is_valid(doc)
    assert not _summary_validator(2).is_valid(_v3())


def test_the_v2_fidelity_schema_is_byte_identical_to_the_one_main_published():
    # COV-8: v2 snapshots cite this schema by its $id. The digest is that of
    # orchestrator/ingest/fidelity.schema.json on origin/main before the schemas moved; every
    # change belongs in the substrate's PointRecord (SUB-19); the dashboard has no v3 fidelity schema.
    digest = hashlib.sha256((REPO / "schemas" / "fidelity.v2.json").read_bytes()).hexdigest()
    assert digest == "4a7a95e828051f7fd72148d26cc8e7b82139ec0399cfa366b510cece7cd95f46"


def test_the_v3_schema_requires_a_graded_fidelity_record_on_every_point():
    v = _summary_validator(3)
    assert list(v.iter_errors(_v3())) == []
    for field in ("fidelity", "point_id", "identity", "measured_date", "sweep_id"):
        doc = _v3()
        del _first_point(doc)[field]
        assert not v.is_valid(doc), field
    assert not v.is_valid(_published_v2())


def test_the_v3_schema_accepts_not_scored_and_failed_records_exactly_as_the_contract_writes_them():
    v = _summary_validator(3)
    doc = _v3()
    doc["not_scored"] = _lines(FIXTURE / "run-a" / c.NOT_SCORED_JSONL)
    doc["failed"] = _lines(FIXTURE / "run-b" / c.FAILED_JSONL)
    assert list(v.iter_errors(doc)) == []
    doc["not_scored"] = [{**doc["not_scored"][0], "reasons": ["model_not_in_catalog"]}]
    assert not v.is_valid(doc)


def test_the_v3_schema_requires_a_count_with_every_figure_and_too_few_points_under_the_minimum():
    v = _summary_validator(3)
    doc = _v3()
    del doc["headline"]["headline"]["ttft"]["n"]
    assert not v.is_valid(doc)
    doc = _v3()
    doc["headline"]["grades"]["G1"]["ttft"] = {"mape": 3.5, "n": 3}           # a number under the minimum
    assert not v.is_valid(doc)
    doc["headline"]["grades"]["G1"]["ttft"] = {"mape": "too few points", "n": 12}
    assert not v.is_valid(doc)
    doc["headline"]["grades"]["G1"]["ttft"] = {"mape": 3.5, "n": 12}
    assert v.is_valid(doc)


def test_v1_documents_are_neither_v2_nor_v3():
    v1 = json.loads((REPO / "web" / "testdata" / "render-fixture.summary.json").read_text())
    assert not _summary_validator(2).is_valid(v1) and not _summary_validator(3).is_valid(v1)


if __name__ == "__main__":
    import traceback
    os.chdir(REPO)
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except Exception:
            failed += 1
            print(f"FAIL {fn.__name__}")
            traceback.print_exc()
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    sys.exit(1 if failed else 0)


def test_pruning_the_legacy_map_drops_only_the_ids_no_published_snapshot_holds(tmp_path):
    # The nightly keeps the newest API snapshots only, so publishing one retires the oldest; the map must then hold no id
    # that is not published (legacy_ids check). Pruning removes those and changes nothing else.
    sys.path.insert(0, str(HERE))
    import legacy_ids as li
    keep = {"entry": {"units": ["u1"], "rows": ["1"]}}
    doc = {"kind": "LegacyPointIds", "ledger_revision": "r", "points": {"a" * 64: keep["entry"], "b" * 64: {"units": [], "reason": "no_api_row"}}}
    out = li.prune(doc, {"a" * 64})
    assert out["points"] == {"a" * 64: keep["entry"]} and out["ledger_revision"] == "r"
    assert li.check(out, {"a" * 64}) == []
    assert li.check(doc, {"a" * 64}) == ["b" * 12 + ": in the map, not published"]       # what main reported
    assert li.prune(out, {"a" * 64, "c" * 64}) == out                                 # it never adds an id

@pytest.mark.parametrize("schema", ["summary.v3.json", "summary.v4.json"])
@pytest.mark.parametrize("kind,ok", [("vllm", True), ("sglang", True), ("trtllm", False)])
def test_the_simulator_and_the_engine_of_a_run_may_be_any_registered_engine_kind(schema, kind, ok):
    # An SGLang point's record names simulator.engine {kind: sglang}; the schema pinned vllm, so no SGLang record validated.
    import jsonschema
    doc = json.loads((c.LISTS_SCHEMA.parent / schema).read_text())
    sim = {"build": "v0.11.0", "engine": {"kind": kind, "version": "0.5.23"},
           "harness_commit": "0123456789abcdef0123456789abcdef01234567"}
    problems = list(jsonschema.Draft7Validator({**doc["definitions"]["simulator"], "definitions": doc["definitions"]}).iter_errors(sim))
    assert (not problems) is ok, [p.message for p in problems]
