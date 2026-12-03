"""The decision stage over the decision cases of a run: `blis front` once per case (design v5.0.0, section 15.6).

For each decision case this writes the case's Results, the files the scorer kept at work/single_turn/<unit>/result.json, to a
directory under the name of the unit (a Result's name must be unique within the command and equal the point's name), runs

    blis front <result files> --all-pairs --epsilon <epsilon>

in the binary's directory, and turns the JSON FrontReport (schema version 2) into the case's stage block
(decision_grades.stage_from_front_report). The Results are handed over as the scorer kept them: `blis front` reads interactivity
as 1000 over the Result's `tpot_p90_ms`, the P90 over requests of each request's time per output token, which is what
InferenceX's interactivity is the reciprocal of (design v5/v6 section 15), so no figure of a Result is replaced.

Cases run one at a time. A point `blis front` could not place is on no front. The command's `artifact` block is read from every
report; the reports must agree on it, and it is recorded. The dashboard grades with the artifact's epsilon (DEC-5): a report
whose epsilon differs from the one asked for is refused, as is a command that fails or prints no report.

The stage's seven case figures are not given to `blis front`: it derives them from the catalog and the Result (inference-sim#2776, design
SIM-19), the model's and the chip's from the catalog's entries and the request lengths from the Result's workload (a replayed Result
states its trace, and `blis front` reads the lengths from the request records the Result holds, or from the trace file). There is no
--context and no case that is withheld from the stage for want of a figure: a model or chip the catalog lacks makes `blis front` fail
by name, and the case is then an error, not a silent grade of BLIS alone.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Callable

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import decision_cases as dc  # noqa: E402
import decision_grades as dg  # noqa: E402

TIMEOUT_S = 600
ARTIFACT_FIELDS = ("dir", "training_data_hash", "role_counts", "writer_commit", "features")   # what the report's artifact block says


class DecisionRunError(RuntimeError):
    pass


Runner = Callable[[list, str], str]


def run_command(argv: list, cwd: str) -> str:
    """Run the command and return its standard output, or raise DecisionRunError with the end of its standard error."""
    try:
        p = subprocess.run(argv, cwd=cwd, capture_output=True, text=True, timeout=TIMEOUT_S)
    except subprocess.TimeoutExpired as e:
        raise DecisionRunError(f"`blis front` did not finish in {TIMEOUT_S}s") from e
    if p.returncode != 0:
        raise DecisionRunError(f"`blis front` exited {p.returncode}: {p.stderr.strip()[-600:]}")
    return p.stdout


def find_result(work: Path, unit: str) -> Path | None:
    """The kept Result of a unit: work/single_turn/<unit>/result.json, or in the directory of the pool worker that scored it
    (work/w<pid>/single_turn/...). The newest if several."""
    found = [p for p in [Path(work) / "single_turn" / unit / "result.json",
                         *sorted(Path(work).glob(f"w*/single_turn/{unit}/result.json"))] if p.is_file()]
    return max(found, key=lambda p: p.stat().st_mtime) if found else None


def write_results(case: dict, work: Path, directory: Path) -> tuple[list[str], dict[str, tuple[str | None, str | None]]]:
    """Each point's Result, renamed to the point's name and otherwise as the scorer kept it, in `directory`: the file names in
    point order, and each point's (scenario model, cluster hardware). A point with no kept Result is an error: the scorer keeps
    one for every point it scored."""
    shutil.rmtree(directory, ignore_errors=True)
    directory.mkdir(parents=True)
    files, scenario = [], {}
    for p in case["points"]:
        src = find_result(work, p["name"])
        if src is None:
            raise DecisionRunError(f"case {case['key']}: no Result of unit {p['name'][:12]} under {work}")
        doc = json.loads(src.read_text())
        doc["name"] = p["name"]
        sc = (doc.get("input") or {}).get("scenario") or {}
        scenario[p["name"]] = (sc.get("model"), (sc.get("cluster") or {}).get("hardware"))
        dst = directory / f"{p['name']}.json"
        dst.write_text(json.dumps(doc))
        files.append(str(dst))
    return files, scenario


def artifact_hash(blis: str) -> str | None:
    """The `training_data_hash` of the artifact shipped with the build, read from the tree the binary sits in
    (substrate/decision/artifact/artifact.json), or None when it cannot be read. run() checks it against the hash every report names, so a
    tree that is not the binary's own is refused rather than trusted."""
    path = Path(blis).resolve().parent / "substrate" / "decision" / "artifact" / "artifact.json"
    try:
        return json.loads(path.read_text()).get("training_data_hash")
    except (OSError, ValueError):
        return None


def stage_of_case(case: dict, files: list[str], *, blis: str, runner: Runner, epsilon: float,
                  catalog: Path | None = None) -> tuple[dict, dict]:
    """Run `blis front` on one case's files. Returns (stage block, the report's artifact block)."""
    argv = [blis, "front", *files, "--all-pairs", "--epsilon", repr(epsilon)]
    if catalog is not None:
        argv += ["--catalog", str(catalog)]       # the catalog the scorer read: the model's and chip's figures are derived from it
    text = runner(argv, str(Path(blis).resolve().parent))
    try:
        report = json.loads(text)
        stage = dg.stage_from_front_report(report)
    except (ValueError, KeyError, TypeError) as e:
        raise DecisionRunError(f"case {case['key']}: `blis front` printed no report this build reads ({e})") from e
    if report.get("epsilon") != epsilon:
        raise DecisionRunError(f"case {case['key']}: the stage's artifact was fitted with epsilon {report.get('epsilon')!r}; "
                               f"the dashboard grades with {epsilon} and refuses to mix them (DEC-5)")
    names = {p["name"] for p in case["points"]}
    seen = {p.get("name") for p in report.get("points", [])}
    if seen != names:
        raise DecisionRunError(f"case {case['key']}: the report names {len(seen)} points, the case has {len(names)}")
    art = report.get("artifact")
    if not isinstance(art, dict) or not art.get("training_data_hash"):
        raise DecisionRunError(f"case {case['key']}: the report names no artifact")
    return stage, {k: art.get(k) for k in ARTIFACT_FIELDS}


def run(doc: dict, work: Path, blis: str, *, scratch: Path, runner: Runner | None = None, catalog: Path | None = None,
        log=lambda s: None) -> dict:
    """Fill the stage of every decision case of the document `doc` (decision_cases.collect) and record the artifact. Returns a
    new document; `doc` is not changed. Cases are run one after another, each in a directory of `scratch` that is removed
    after it."""
    runner = runner or run_command
    epsilon = doc["epsilon"]
    cases, _ = dc.select(doc)
    groups = {k: dict(g) for k, g in doc["groups"].items()}
    artifact = doc.get("artifact")
    file_hash = artifact_hash(blis)
    for n, case in enumerate(cases, 1):
        d = Path(scratch) / "front-case"
        files, _ = write_results(case, Path(work), d / "results")
        try:
            stage, art = stage_of_case(case, files, blis=blis, runner=runner, epsilon=epsilon, catalog=catalog)
        finally:
            shutil.rmtree(d, ignore_errors=True)
        if file_hash is not None and art["training_data_hash"] != file_hash:
            raise DecisionRunError(f"case {case['key']}: the report's artifact is {art['training_data_hash']}, the artifact.json read "
                                   f"beside the binary is {file_hash}: the tree is not the binary's own")
        if artifact is not None and artifact != art:
            raise DecisionRunError(f"case {case['key']}: the stage artifact differs from the one of the earlier cases")
        artifact = art
        groups[case["key"]]["stage"] = stage
        log(f"decide: case {n}/{len(cases)} {case['key']}: {len(case['points'])} points")
    return {**doc, "artifact": artifact, "groups": groups}
