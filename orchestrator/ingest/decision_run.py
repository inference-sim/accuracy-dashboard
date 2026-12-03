"""The decision stage over the decision cases of a run: `blis front` once per case (design v5.0.0, section 15.6).

For each decision case this writes the case's Results, the files the scorer kept at work/single_turn/<unit>/result.json, to a
directory under the name of the unit (a Result's name must be unique within the command and equal the point's name), runs

    blis front <result files> --all-pairs --epsilon <epsilon> [--context FILE]

in the binary's directory, and turns the JSON FrontReport (schema version 2) into the case's stage block
(decision_grades.stage_from_front_report). The Results are handed over as the scorer kept them: `blis front` reads interactivity
as 1000 over the Result's `tpot_p90_ms`, the P90 over requests of each request's time per output token, which is what
InferenceX's interactivity is the reciprocal of (design v5/v6 section 15), so no figure of a Result is replaced.

Cases run one at a time. A point `blis front` could not place is on no front. The command's `artifact` block is read from every
report; the reports must agree on it, and it is recorded. The dashboard grades with the artifact's epsilon (DEC-5): a report
whose epsilon differs from the one asked for is refused, as is a command that fails or prints no report.

--context carries what the stage needs and `blis front` cannot find for itself (the seven case figures the stage was trained with,
as the training table states them: m_tot and m_act, the logs of the model's total and active parameters in billions; c_hbm in GB,
c_bw in TB/s and c_fp8 in dense FP8 PFLOP/s of the chip; lisl and losl, the logs of the input and output lengths in tokens).

  * The model's and the chip's figures come from the artifact's `case_context`, by the Result's scenario model and cluster
    hardware, and need no entry. An entry is made only for a model the artifact does not hold: its m_tot and m_act are counted
    from the catalog's graph of the model the way the training table counts them (model_figures), which reproduces the table's
    figure for every model the table holds.
  * A chip the artifact does not hold cannot be given c_hbm, c_bw and c_fp8 as the table states them: the table's figures are
    datasheet figures (B200 180 GB and 8.0 TB/s), the catalog's are measured or differ (178.35 GiB, 7.7 TB/s), and none is
    derived from the other. The case is then not sent to the stage (its stage is None, the log says why), and is graded for BLIS
    alone.
  * lisl and losl are given for every case. A replayed Result states its workload as a trace, with no single length, and
    `blis front` then leaves the lengths missing, which the stage's training rows of fixed-length workloads never were. The case's
    input and output lengths are the ones of the InferenceX row (the case key's <isl>x<osl>).
"""
from __future__ import annotations

import json
import math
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


# ------------------------------------------------------------------------------------------------------ the case figures

def artifact_case_context(blis: str) -> tuple[dict | None, str | None]:
    """(the `case_context`, the `training_data_hash`) of the artifact shipped with the build, read from the tree the binary sits in
    (substrate/decision/artifact/artifact.json), or (None, None) when it cannot be read: `blis front` then says what it lacks.
    `blis` prints no such table, so this reads the file the binary embeds; run() checks the hash against the one every report
    names, so a tree that is not the binary's own is refused rather than trusted."""
    path = Path(blis).resolve().parent / "substrate" / "decision" / "artifact" / "artifact.json"
    try:
        doc = json.loads(path.read_text())
    except (OSError, ValueError):
        return None, None
    cc = doc.get("case_context")
    if not (isinstance(cc, dict) and isinstance(cc.get("models"), dict) and isinstance(cc.get("chips"), dict)):
        return None, None
    return cc, doc.get("training_data_hash")


def _entry(table: dict, name: str | None):
    """The table's entry for a catalog name, by its key or by one of its `names`, as `blis front` looks it up."""
    if name is None:
        return None
    if name in table:
        return table[name]
    for entry in table.values():
        if name in (entry.get("names") or []):
            return entry
    return None


def model_figures(catalog: Path | None, model: str) -> dict | None:
    """{"m_tot", "m_act"}, the logs of the total and active parameters in billions of a catalog model, counted from its graph
    (models/<name>/graph.yaml) the way the training table counts them, or None when the catalog holds no graph of the model.

    Total: every GEMM's n x k, three n x k matrices (gate, up and down) for each of a grouped GEMM's experts, the lm_head
    (the head's GEMM), and the embedding table once (vocab size x hidden size), over the layers of the stack (its prologue, its
    pattern repeated, its epilogue). Active: the same with a grouped GEMM's experts counted at top_k of experts and without the
    input embedding table (a lookup). The count reproduces the figure of every model the training table holds (test_decision_run
    checks it against the shipped artifact when the tree is given), for example 671.0 and 36.6 billion for DeepSeek-R1-0528."""
    if catalog is None:
        return None
    import yaml
    path = Path(catalog) / "models" / model / "graph.yaml"
    if not path.is_file():
        return None
    g = yaml.safe_load(path.read_text()) or {}
    try:
        kinds = {k["id"]: k for k in g["layer_kinds"]}
        st = g["stack"]
        seq = [*st.get("prologue", []), *list(st["pattern"]) * int(st.get("repeat", 1)), *st.get("epilogue", [])]
        total = active = 0.0
        for node in [n for kid in seq for n in kinds[kid]["nodes"]] + list(g.get("head") or []):
            if node["op"] == "GEMM":
                w = float(node["n"]) * node["k"]
                total, active = total + w, active + w
            elif node["op"] == "GroupedGEMM":
                w = 3.0 * node["n"] * node["k"] * node["experts"]
                total, active = total + w, active + w * node["top_k"] / node["experts"]
        total += float(g["global"]["vocab_size"]) * g["global"]["hidden_size"]
    except (KeyError, TypeError, ValueError):
        return None
    if total <= 0 or active <= 0:
        return None
    return {"m_tot": math.log(total / 1e9), "m_act": math.log(active / 1e9)}


def case_context(case: dict, scenario: dict, cc: dict | None, catalog: Path | None) -> tuple[dict | None, str | None]:
    """(the `--context` document of a case, or None; why the case cannot be sent to the stage, or None). See the module docstring.

    `case` holds the key (model|chip|precision|<isl>x<osl>); `scenario` each point's (scenario model, cluster hardware);
    `cc` the artifact's case_context (None when it could not be read: then no model or chip is judged outside it)."""
    ctx: dict = {}
    try:
        isl, osl = (int(x) for x in case["key"].split("|")[3].split("x"))
        ctx["*"] = {"lisl": math.log(isl), "losl": math.log(osl)}
    except (IndexError, ValueError):
        return None, f"the case key {case['key']!r} states no input and output length"
    if cc is None:
        return ctx, None
    for name, (model, chip) in scenario.items():
        if _entry(cc["chips"], chip) is None:
            return None, (f"the chip {chip!r} is not in the artifact's case context, and its figures as the training table states them "
                          f"(datasheet memory and bandwidth) are not in the catalog")
        if _entry(cc["models"], model) is None:
            fig = model_figures(catalog, model) if model else None
            if fig is None:
                return None, f"the model {model!r} is not in the artifact's case context and the catalog holds no graph to count its parameters from"
            ctx[name] = fig
    return ctx, None


def stage_of_case(case: dict, files: list[str], *, blis: str, runner: Runner, epsilon: float,
                  context: Path | None = None) -> tuple[dict, dict]:
    """Run `blis front` on one case's files. Returns (stage block, the report's artifact block)."""
    argv = [blis, "front", *files, "--all-pairs", "--epsilon", repr(epsilon)]
    if context is not None:
        argv += ["--context", str(context)]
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


def run(doc: dict, work: Path, blis: str, *, scratch: Path, runner: Runner | None = None,
        catalog: Path | None = None, log=lambda s: None) -> dict:
    """Fill the stage of every decision case of the document `doc` (decision_cases.collect) and record the artifact. Returns a
    new document; `doc` is not changed. Cases are run one after another, each in a directory of `scratch` that is removed
    after it."""
    runner = runner or run_command
    epsilon = doc["epsilon"]
    cases, _ = dc.select(doc)
    groups = {k: dict(g) for k, g in doc["groups"].items()}
    artifact = doc.get("artifact")
    cc, file_hash = artifact_case_context(blis)
    for n, case in enumerate(cases, 1):
        d = Path(scratch) / "front-case"
        files, scenario = write_results(case, Path(work), d / "results")
        ctx, why = case_context(case, scenario, cc, catalog)
        if why is not None:
            shutil.rmtree(d, ignore_errors=True)
            log(f"decide: case {n}/{len(cases)} {case['key']}: not sent to the stage: {why}")
            continue
        ctx_path = d / "context.json"
        ctx_path.write_text(json.dumps(ctx))
        try:
            stage, art = stage_of_case(case, files, blis=blis, runner=runner, epsilon=epsilon, context=ctx_path)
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
