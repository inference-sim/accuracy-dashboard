#!/usr/bin/env python3
"""The classes page's data: one entry per class of points, each with its own counts, grades and accuracy by grade.

The dashboard's summary (summary.json) is the regular InferenceX run: its headline, its coverage and its tree. An engine named in
ENGINE_CLASSES (SGLang) also gets a card of its own, built from that same summary each night: the same points as its row of the regular
card, never added to it. Two further kinds of point are scored by the same harness but are not regular runs, and are never mixed into
the summary's counts:

  reconstructed recipe   InferenceX points (benchmark_run ids are InferenceX workflow runs) whose launch the run did not record;
                         the recipe was reconstructed from the model's published configuration. Graded G4 at best, with the
                         substitutions that say so. The summary builder refuses a contract carrying the marker, by design.
  configiq               Red Hat's GuideLLM aggregates, scored by simulation (configiq_score.py), provisional and capped at G3.
  prospective            vllm-ci-perf and sglang-nightly rows published after each source's freeze (orchestrator/prospective, issue
                         #237): a development split, never the ledger's official held-out, never fed into a fit or a selection, and
                         always carrying that disclaimer, with the ranking's regret over the source's scored rows.

    build_classes.py derive-contract CONTRACT_DIR --id ID --label L --note N --meta META.json --out data/supplemental/classes/X.json
    build_classes.py derive-configiq SCORE_DIR    --id ID --label L --note N --meta META.json --out data/supplemental/classes/X.json
    build_classes.py derive-vllmci DIR            --label L --note N --meta META.json --out data/supplemental/classes/vllm-ci-perf.json
    build_classes.py derive-sglangnightly DIR     --label L --note N --meta META.json --out data/supplemental/classes/sglang-nightly.json
    build_classes.py build [--summary data/latest/summary.json] [--supplemental data/supplemental/classes] --out data/latest/classes.json
    build_classes.py check classes.json

derive-* read a census run's output once and write the small derived file that is committed under data/supplemental/ (derived values
only, with the command that produced them and the heads it ran at); build reads only the summary and those files, so the nightly and
a local run give the same classes.json. Nothing here is estimated: every number is a count or an error computed from the files.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "ingest"))
import headline as hl  # noqa: E402
import interned  # noqa: E402

FORMAT = "classes-1"
SCHEMA = HERE.parent / "docs" / "m3" / "classes" / "classes.v1.schema.json"
GRADES = ("G1", "G2", "G3", "G4", "G5")
GRADED = GRADES[:4]
KINDS = ("regular", "reconstructed", "provisional", "prospective")
TOO_FEW = hl.TOO_FEW
MIN_POINTS = hl.MIN_POINTS
STATS = ("ttft", "tpot", "itl")
# configiq's statistics (GuideLLM's) behind each figure: TTFT and ITL are the means (ITL is the per-request time per output token after
# the first, the quantity the InferenceX harness calls TPOT); GuideLLM's own TPOT counts the first token and records no mean, so its
# median stands for it.
CONFIGIQ_STAT = {"ttft": "ttft_mean", "itl": "itl_mean", "tpot": "tpot_median"}
SUPPLEMENTAL_ORDER = ("inferencex-reconstructed", "configiq", "vllm-ci-perf", "sglang-nightly")
# The prospective classes (orchestrator/prospective): their label, said on the card in these words (freeze.DISCLAIMER).
PROSPECTIVE = ("vllm-ci-perf", "sglang-nightly")
DISCLAIMER = "development split, not the ledger's official held-out"
PROSPECTIVE_STAT = {"ttft": "ttft_us", "tpot": "tpot_us", "tput": "output_tput_per_gpu"}
# Engines whose points the nightly scores and that also get a card of their own, built from the summary each night (never from a
# committed file, so the card always shows the release the nightly ran). Each is (class id, engine, label).
ENGINE_CLASSES = (("sglang", "sglang", "InferenceX, SGLang"),)
# A class id that used to be a committed supplemental file and is now built from the summary: a leftover file is refused by name.
FROM_SUMMARY = {cid for cid, _, _ in ENGINE_CLASSES}


class ClassesError(ValueError):
    pass


# A refusal reason with fewer points than this is counted under one "other settings" row of its code instead of being listed by name: the
# long tail of one-off settings says little each, and the card stays readable. The points stay in the refused count.
MIN_NAMED_POINTS = 6
OTHER_SETTINGS = "other settings"


def _refusal_rows(counter: Counter) -> list[dict]:
    folded: Counter = Counter()
    for (code, subject), n in counter.items():
        folded[(code, subject if n >= MIN_NAMED_POINTS else OTHER_SETTINGS)] += n
    return [{"code": c, "subject": sub, "points": n} for (c, sub), n in sorted(folded.items(), key=lambda kv: (-kv[1], kv[0]))]


def _figure(errors: list[float]) -> dict:
    """{n, mape, signed_median}: from MIN_POINTS points a number, else "too few points" (COV-11); n always."""
    n = len(errors)
    if n < MIN_POINTS:
        return {"n": n, "mape": TOO_FEW, "signed_median": TOO_FEW}
    return {"n": n, "mape": sum(abs(e) for e in errors) / n, "signed_median": statistics.median(errors)}


def _meta(path: str | None) -> dict:
    meta = json.loads(Path(path).read_text()) if path else {}
    for k in ("command", "heads", "pulled_at"):
        if k not in meta:
            raise ClassesError(f"--meta lacks {k!r}: a derived file names the command that made it, the heads it ran at and its data's date")
    return meta


def _lines(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.is_file() else []


# ---------------------------------------------------------------------------------------------- derive

def _itl_errors(itl_json: Path, manifest: Path, grade_of: dict) -> tuple[dict, int]:
    """Percent error of the simulator's mean ITL against the measured mean ITL, by grade. Only a point whose measured ITL is a per-token
    one counts (mean ITL within 15 percent of mean TPOT); a point that streamed several tokens per chunk is counted apart, since the
    simulator's per-token ITL does not compare with it."""
    itl = json.loads(Path(itl_json).read_text())
    by = {q["point_id"]: q for q in json.loads(Path(manifest).read_text())["points"]}
    err, left_out = {g: [] for g in GRADED}, 0
    for pid, grade in grade_of.items():
        sim = itl.get(pid)
        mt = ((by.get(pid) or {}).get("measurements") or [{}])[0].get("metrics", {})
        if not sim or not mt.get("mean_itl") or not mt.get("mean_tpot") or grade not in err:
            continue
        if abs(mt["mean_itl"] / mt["mean_tpot"] - 1) > 0.15:
            left_out += 1
            continue
        err[grade].append((sim["itl_mean_ms"] - mt["mean_itl"] * 1000) / (mt["mean_itl"] * 1000) * 100)
    return err, left_out


def derive_contract(directory: Path, *, cid: str, label: str, note: str, kind: str, meta: dict, interim: bool = False,
                    itl_json: Path | None = None, manifest: Path | None = None) -> dict:
    """A class from a scored contract directory (fidelity.jsonl, points.csv, not_scored.jsonl, failed.jsonl). With itl_json (the run's
    simulated ITL per point) and the pull's manifest (the measured ITL) the class also has an ITL figure."""
    directory = Path(directory)
    fid = {r["point_id"]: r for r in _lines(directory / "fidelity.jsonl")}
    ns, failed = _lines(directory / "not_scored.jsonl"), _lines(directory / "failed.jsonl")
    grades = Counter(r["grade"] for r in fid.values())
    grades["G5"] = len(ns)
    err = {g: {"ttft": [], "tpot": []} for g in GRADED}
    with open(directory / "points.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            g = r["grade"]
            if g not in err:
                continue
            for s in ("ttft", "tpot"):
                m, p = float(r[f"meas_{s}_us"]), float(r[f"pred_{s}_us"])
                if m > 0 and p > 0:
                    err[g][s].append((p - m) / m * 100)
    subs: dict = {}
    for r in fid.values():
        for s in r["substitutions"]:
            e = subs.setdefault((s["kind"], s["subject"], s.get("detail", "")), {"kind": s["kind"], "subject": s["subject"],
                                                                                 "detail": s.get("detail", ""), "points": 0})
            e["points"] += 1
    refusals = Counter((n["g5_reason"]["code"], n["g5_reason"].get("subject", "")) for n in ns)
    figures = {g: {s: _figure(err[g][s]) for s in ("ttft", "tpot")} for g in GRADED}
    extra = {}
    if itl_json and manifest:
        itl_err, left_out = _itl_errors(itl_json, manifest, {pid: r["grade"] for pid, r in fid.items()})
        for g in GRADED:
            figures[g]["itl"] = _figure(itl_err[g])
        extra["itl_streamed_in_chunks_left_out"] = left_out
    return {"id": cid, "label": label, "kind": kind, "interim": interim, "note": note,
            "counts": {"points": len(fid) + len(ns) + len(failed), "scored": len(fid), "refused": len(ns), "failed": len(failed),
                       "withheld": 0},
            "grades": {g: grades.get(g, 0) for g in GRADES},
            "accuracy_by_grade": figures, **extra,
            "refusals": _refusal_rows(refusals),
            "substitutions": sorted(subs.values(), key=lambda e: (-e["points"], e["kind"], e["subject"])),
            "provenance": meta}


def derive_configiq(directory: Path, *, cid: str, label: str, note: str, meta: dict, interim: bool = False,
                    withheld_figures: dict | None = None, plain_line: str | None = None, model_gaps: dict | None = None) -> dict:
    """The configiq class from a score_configiq output directory (summary.json, configiq-points.jsonl). configiq is anchor-only
    (D9): errors are by grade over every scored point, none is dropped for the split it would fall on, and the class says it is an
    anchor source (`anchor`) and, separately, that it is provisional (`kind`, COV-7: outside the headline). Points a run withheld
    on purpose (a local experiment, score_configiq --withhold-split) are not scored and so are not in any figure.

    The card shows the dataset's rows, the rows scored and the partition, and one plain line (plain_line) for the rest: no refusal is
    listed. A statistic named in withheld_figures (stat -> why) is not reported as an accuracy figure and its reason is shown instead;
    which statistics those are is a rule fixed on the data's clarity, never on an error. model_gaps (model -> text) labels a model
    whose larger error is the simulator's, not the data's. Substitutions are named by kind and subject with their point counts."""
    directory = Path(directory)
    withheld_figures = withheld_figures or {}
    model_gaps = model_gaps or {}
    stats = tuple(s for s in STATS if s not in withheld_figures)
    doc = json.loads((directory / "summary.json").read_text())
    cov, br = doc["coverage"], doc["by_source"]
    recs = _lines(directory / "configiq-points.jsonl")
    err = {g: {s: [] for s in stats} for g in GRADED}
    by_model: dict = {}
    subs: dict = {}
    for r in recs:
        if r.get("status") != "scored" or r.get("grade") not in err:
            continue
        m = by_model.setdefault(r["model"], {s: [] for s in stats})
        for s in stats:
            e = (r.get("errors_pct") or {}).get(CONFIGIQ_STAT[s])
            if e is not None:
                err[r["grade"]][s].append(e)
                m[s].append(e)
        for sub in r.get("substitutions", []):
            k = (sub["kind"], sub["subject"])
            e = subs.setdefault(k, {"kind": sub["kind"], "subject": sub["subject"], "detail": "", "points": 0})
            e["points"] += 1
    grades = {g: br["provisional_grades"].get(g, 0) for g in GRADED}
    grades["G5"] = br["grades"]["G5"]
    models = [{"model": name, "scored": len(next(iter(v.values()))), "gap": model_gaps.get(name),
               "accuracy": {s: _figure(v[s]) for s in stats}} for name, v in by_model.items()]
    models.sort(key=lambda m: (-m["scored"], m["model"]))
    held_back = (doc["provenance"]["split"].get("withheld") or [])
    out = {"id": cid, "label": label, "kind": "provisional", "anchor": True, "interim": interim, "note": note,
           "counts": {"points": cov["points"], "scored": cov["scored"], "refused": cov["refused"], "failed": cov["failed"],
                      "withheld": cov["withheld"]},
           "partition": ("anchor-only (D9): every row is an anchor row and every scorable row is simulated; none is fit, selected, "
                         "validated, held or withheld as a test split" if not held_back else
                         f"anchor-only (D9), local experiment: the {', '.join(held_back)} partition is withheld"),
           "grades": grades,
           "accuracy_by_grade": {g: {s: _figure(err[g][s]) for s in stats} for g in GRADED},
           "by_model": models,
           "figure_notes": dict(withheld_figures),
           "refusals": [],
           "substitutions": sorted(subs.values(), key=lambda e: (-e["points"], e["kind"], e["subject"])),
           "provenance": {**meta, "dataset": doc["provenance"]["dataset"]["revision"], "split": doc["provenance"]["split"]["name"]}}
    if plain_line:
        out["plain_line"] = plain_line
    return out


def derive_prospective(directory: Path, *, source: str, label: str, note: str, meta: dict) -> dict:
    """A prospective class from a prospective_night.py output directory for one source (summary.json, outcomes.jsonl): the rows the
    source published after its freeze, scored against BLIS. Errors are by grade over every scored row; refusals and substitutions
    are counted by code and subject; the freeze, the disclaimer and the ranking's regret are the summary's. Derived values only: the
    rows' own measured values stay in the store."""
    if source not in PROSPECTIVE:
        raise ClassesError(f"{source!r} is not a prospective source ({', '.join(PROSPECTIVE)})")
    directory = Path(directory)
    doc = json.loads((directory / "summary.json").read_text())
    if doc.get("source") != source:
        raise ClassesError(f"{directory}/summary.json is the summary of {doc.get('source')!r}, not {source!r}")
    if doc.get("disclaimer") != DISCLAIMER:
        raise ClassesError(f"{directory}/summary.json does not carry the prospective disclaimer")
    recs = _lines(directory / "outcomes.jsonl")
    err = {g: {s: [] for s in PROSPECTIVE_STAT} for g in GRADED}
    grades: Counter = Counter()
    refusals: Counter = Counter()
    subs: dict = {}
    for r in recs:
        if r.get("status") == "refused":
            g5 = r.get("g5_reason") or {}
            refusals[(g5.get("code", ""), g5.get("subject", ""))] += 1
            grades["G5"] += 1
        if r.get("status") != "scored" or r.get("grade") not in err:
            continue
        grades[r["grade"]] += 1
        for s, k in PROSPECTIVE_STAT.items():
            e = (r.get("errors") or {}).get(k)
            if e is not None:
                err[r["grade"]][s].append(e)
        for sub in r.get("substitutions", []):
            e = subs.setdefault((sub["kind"], sub["subject"]), {"kind": sub["kind"], "subject": sub["subject"], "detail": "", "points": 0})
            e["points"] += 1
    counts = {"points": len(recs), "scored": sum(grades[g] for g in GRADED), "refused": sum(r.get("status") == "refused" for r in recs),
              "failed": sum(r.get("status") == "failed" for r in recs), "withheld": 0}
    if counts["points"] != doc.get("points"):
        raise ClassesError(f"{directory}: outcomes.jsonl holds {counts['points']} rows, the summary {doc.get('points')}")
    return {"id": source, "label": label, "kind": "prospective", "interim": False, "note": note, "disclaimer": DISCLAIMER,
            "freeze": {"date": doc["freeze"]["date"], "basis": doc["freeze"]["basis"]},
            "counts": counts, "grades": {g: grades.get(g, 0) for g in GRADES},
            "accuracy_by_grade": {g: {s: _figure(err[g][s]) for s in PROSPECTIVE_STAT} for g in GRADED},
            "regret": doc["regret"], "measured_dates": doc.get("measured_dates") or {},
            "refusals": _refusal_rows(refusals),
            "substitutions": sorted(subs.values(), key=lambda e: (-e["points"], e["kind"], e["subject"])),
            "provenance": {**meta, "freeze_basis": doc["freeze"]["basis"]}}


def derive_vllmci(directory: Path, **kw) -> dict:
    return derive_prospective(directory, source="vllm-ci-perf", **kw)


def derive_sglangnightly(directory: Path, **kw) -> dict:
    return derive_prospective(directory, source="sglang-nightly", **kw)


# ---------------------------------------------------------------------------------------------- build

def regular_class(summary: dict) -> dict:
    """The regular InferenceX class: the summary's own counts, grade mix and headline accuracy, by framework. Read from the summary
    and nothing else, so it can never disagree with the headline."""
    cov, head = summary["coverage"], summary["headline"]
    acc = {}
    for g in GRADED:
        grade = head["grades"][g]
        acc[g] = {s: {"n": grade[s]["n"], "mape": grade[s]["mape"], "signed_median": None} for s in ("ttft", "tpot")}
    engines = [{"engine": k, "points": v["points"], "graded": v["graded"], "grades": v["grades"]}
               for k, v in sorted(cov["by_engine"].items())]
    # The same split by chip (the summary's coverage.by_chip), for the Sources tab's coverage by GPU.
    chips = [{"chip": k, "points": v["points"], "graded": v["graded"], "grades": v["grades"]}
             for k, v in sorted(cov.get("by_chip", {}).items())]
    return {"id": "inferencex", "label": "InferenceX, regular recipes", "kind": "regular", "interim": False,
            "note": "The nightly's summary: every point whose launch the run recorded, graded G1 to G4 by the harness. A framework with no "
                    "graded point is shown with its points and refusals.",
            "counts": {"points": cov["points"], "scored": cov["graded"], "refused": cov["not_scored"], "failed": cov["failed"], "withheld": 0},
            "grades": {g: cov["by_grade"][g] for g in GRADES},
            "accuracy_by_grade": acc,
            "refusals": [{"code": k, "subject": "", "points": n} for k, n in sorted(cov["g5_reasons"].items(), key=lambda kv: (-kv[1], kv[0]))],
            "engines": engines, **({"chips": chips} if chips else {}), "substitutions": [],
            "provenance": {"command": "orchestrator/build_summary_v2.py (the nightly)", "heads": {"snapshot_id": summary.get("snapshot_id")},
                           "pulled_at": summary["provenance"]["pulled_at"]}}


def _engine_points(summary: dict, engine: str):
    """The summary's scored points of one framework: the point nodes of its matrix under a topology of that framework."""
    def walk(node, framework=None):
        framework = node.get("framework", framework)
        if node.get("level") == "point":
            if framework == engine:
                yield node
            return
        for child in node.get("rows", []):
            yield from walk(child, framework)
    for model in summary.get("matrix", []):
        yield from walk(model)


def engine_class(summary: dict, cid: str, engine: str, label: str) -> dict | None:
    """One framework's points of the nightly's own run, as a card: the same points as that framework's row of the regular card, with
    their grade mix, accuracy by grade, refusal reasons and substitutions. Read from the summary and nothing else, so it shows the
    release the nightly ran and never disagrees with the regular card. None when the run holds no point of that framework."""
    cov = summary["coverage"]["by_engine"].get(engine)
    if not cov or not cov["points"]:
        return None
    nodes = list(_engine_points(summary, engine))
    refused = [n for n in summary.get("not_scored", []) if n.get("framework") == engine]
    # Failed points are not in the coverage (it is built from the graded and refused points), so they are added on top of it.
    failed = [n for n in summary.get("failed", []) if n.get("framework") == engine]
    # The coverage and the headline count runs; merge_repeats folds identical runs into one matrix point that lists every run in
    # `repeats`, each with its own measured value against the point's one prediction. Count and score each run, as the headline does.
    runs = [(p, r) for p in nodes for r in (p.get("repeats") or [None])]
    scored = len(runs)
    if cov["points"] != scored + len(refused) or scored != cov["graded"]:
        raise ClassesError(f"{engine}: the summary's points ({scored} scored runs, {len(refused)} refused) do not add up to its "
                           f"{engine} coverage ({cov['points']} points, {cov['graded']} graded)")
    counts = {"points": cov["points"] + len(failed), "scored": scored, "refused": len(refused), "failed": len(failed), "withheld": 0}
    grades = Counter(p["fidelity"]["grade"] for p, _ in runs)
    grades["G5"] = len(refused)
    err = {g: {s: [] for s in ("ttft", "tpot")} for g in GRADED}
    subs: dict = {}
    for p, run in runs:
        g = p["fidelity"]["grade"]
        for s in ("ttft", "tpot"):
            if run is None:
                e = (p.get("error_pct") or {}).get(s)
            else:
                m, pred = (run.get("measured") or {}).get(f"{s}_ms"), (p.get("predicted") or {}).get(f"{s}_ms")
                e = (pred - m) / m * 100 if m and pred is not None else None
            if g in err and e is not None:
                err[g][s].append(e)
        # By kind and subject, as the configiq card does: the nightly's points carry one detail per run (the release a value was taken
        # from, a recorded flag), which would list the same substitution hundreds of times.
        for sub in p["fidelity"].get("substitutions", []):
            k = (sub["kind"], sub["subject"])
            entry = subs.setdefault(k, {"kind": sub["kind"], "subject": sub["subject"], "detail": "", "points": 0})
            entry["points"] += 1
    reasons = Counter((n["g5_reason"]["code"], n["g5_reason"].get("subject", "")) for n in refused)
    simulator = summary["provenance"].get("simulator") or {}
    release = simulator.get("build") or "an unrecorded release"
    return {"id": cid, "label": f"{label} (nightly, BLIS {release})", "kind": "regular", "interim": False,
            "note": (f"The {label.split(', ')[-1]} points of the nightly's own run, scored by BLIS {release}: the same points as the "
                     f"{engine} row of the regular card, shown on their own. They are part of the regular card's counts, not added to them."),
            "counts": counts,
            "grades": {g: grades.get(g, 0) for g in GRADES},
            "accuracy_by_grade": {g: {s: _figure(err[g][s]) for s in ("ttft", "tpot")} for g in GRADED},
            "refusals": _refusal_rows(reasons),
            "substitutions": sorted(subs.values(), key=lambda e: (-e["points"], e["kind"], e["subject"])),
            "provenance": {"command": "orchestrator/build_classes.py build, from the nightly's summary",
                           "heads": {"snapshot_id": summary.get("snapshot_id"), "blis": release,
                                     "harness": simulator.get("harness_commit") or "unrecorded"},
                           "pulled_at": summary["provenance"]["pulled_at"]}}


def build(summary_path: Path, supplemental: Path, generated_at: str) -> dict:
    summary = interned.load(summary_path)
    classes = [regular_class(summary)]
    files = {p.stem: p for p in sorted(Path(supplemental).glob("*.json"))}
    stale = sorted(set(files) & FROM_SUMMARY)
    if stale:
        raise ClassesError(f"{files[stale[0]]}: the {stale[0]!r} class is built from the nightly's summary now; remove the committed file")
    unknown = sorted(set(files) - set(SUPPLEMENTAL_ORDER))
    if unknown:
        raise ClassesError(f"{supplemental}: no class {unknown[0]!r} is defined; the classes are {SUPPLEMENTAL_ORDER}")
    for cid, engine, label in ENGINE_CLASSES:
        card = engine_class(summary, cid, engine, label)
        if card is None:
            continue
        classes.append(card)
        for e in classes[0].get("engines", []):
            if e["engine"] == engine:
                e["note"] = "Also shown on its own in its card below: the same points, not a separate run."
    for cid in SUPPLEMENTAL_ORDER:
        if cid in files:
            classes.append(json.loads(files[cid].read_text()))
    doc = {"format": FORMAT, "generated_at": generated_at, "snapshot_id": summary.get("snapshot_id"), "classes": classes}
    problems = check(doc)
    if problems:
        raise ClassesError("classes.json would be invalid:\n  " + "\n  ".join(problems))
    return doc


# ---------------------------------------------------------------------------------------------- check

def check(doc: dict) -> list[str]:
    """What must hold of a classes document: the counts add up, the grades add up to the points, a class kind is known, a figure under
    the minimum is "too few points", the reconstructed class is never graded better than G4, and the regular class is the only one
    whose counts are the summary's."""
    out = []
    try:
        import jsonschema
        schema = json.loads(SCHEMA.read_text())
        out += [f"schema: {'/'.join(map(str, e.absolute_path)) or '(root)'}: {e.message[:160]}"
                for e in jsonschema.Draft7Validator(schema).iter_errors(doc)]
    except ImportError:  # the CI image has it (requirements-ci.txt); a bare checkout still gets the checks below
        pass
    if doc.get("format") != FORMAT:
        out.append(f"format is {doc.get('format')!r}, expected {FORMAT!r}")
    ids = [c.get("id") for c in doc.get("classes", [])]
    if len(set(ids)) != len(ids) or not ids:
        out.append(f"class ids {ids} are empty or repeated")
    if ids and ids[0] != "inferencex":
        out.append("the first class is the regular InferenceX run")
    for c in doc.get("classes", []):
        w = c.get("id")
        for k in ("id", "label", "kind", "note", "counts", "grades", "accuracy_by_grade", "refusals", "substitutions", "provenance"):
            if k not in c:
                out.append(f"{w}: lacks {k}")
        if c.get("kind") not in KINDS:
            out.append(f"{w}: kind {c.get('kind')!r} is not one of {KINDS}")
            continue
        n = c.get("counts", {})
        if n.get("points") != n.get("scored", 0) + n.get("refused", 0) + n.get("failed", 0) + n.get("withheld", 0):
            out.append(f"{w}: points {n.get('points')} != scored + refused + failed + withheld")
        g = c.get("grades", {})
        if sum(g.get(x, 0) for x in GRADED) != n.get("scored"):
            out.append(f"{w}: the graded counts {sum(g.get(x, 0) for x in GRADED)} != scored {n.get('scored')}")
        if g.get("G5", 0) > n.get("refused", 0) + n.get("withheld", 0) + n.get("failed", 0):
            out.append(f"{w}: G5 {g.get('G5')} exceeds the points not scored")
        if c["kind"] == "reconstructed" and any(g.get(x, 0) for x in ("G1", "G2", "G3")):
            out.append(f"{w}: a reconstructed-recipe point is never better than G4")
        if c["kind"] == "provisional" and any(g.get(x, 0) for x in ("G1", "G2")):
            out.append(f"{w}: a provisional point is capped at G3")
        if (c["kind"] == "prospective") != (w in PROSPECTIVE):
            out.append(f"{w}: the prospective kind is the prospective sources' ({', '.join(PROSPECTIVE)}) and only theirs")
        if c["kind"] == "prospective":
            if c.get("disclaimer") != DISCLAIMER:
                out.append(f"{w}: a prospective class always carries the disclaimer {DISCLAIMER!r}")
            if not (c.get("freeze") or {}).get("basis") or "regret" not in c:
                out.append(f"{w}: a prospective class states its freeze and its regret")
        for gr, figs in c.get("accuracy_by_grade", {}).items():
            for s, f in figs.items():
                if f["n"] < MIN_POINTS and f["mape"] != TOO_FEW:
                    out.append(f"{w}: {gr} {s} is a number over {f['n']} points (COV-11)")
                if f["n"] >= MIN_POINTS and not isinstance(f["mape"], (int, float)):
                    out.append(f"{w}: {gr} {s} is {f['mape']!r} over {f['n']} points")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("derive-contract", "derive-configiq"):
        p = sub.add_parser(name)
        p.add_argument("dir")
        p.add_argument("--id", required=True)
        p.add_argument("--label", required=True)
        p.add_argument("--note", required=True)
        p.add_argument("--meta", required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--interim", action="store_true")
        if name == "derive-configiq":
            p.add_argument("--withhold-figure", action="append", default=[], metavar="STAT=REASON",
                           help="a statistic not reported as an accuracy figure, with the sentence shown instead")
            p.add_argument("--plain-line", default=None)
            p.add_argument("--model-gap", action="append", default=[], metavar="MODEL=TEXT")
        if name == "derive-contract":
            p.add_argument("--kind", default="reconstructed", choices=KINDS)
            p.add_argument("--itl-json", default=None, help="the run's simulated ITL per point (itl.json)")
            p.add_argument("--pull-manifest", default=None, help="the pull's manifest.json (the measured ITL)")
    for name in ("derive-vllmci", "derive-sglangnightly"):
        p = sub.add_parser(name, help="a prospective class from prospective_night.py's output for the source")
        p.add_argument("dir")
        p.add_argument("--label", required=True)
        p.add_argument("--note", required=True)
        p.add_argument("--meta", required=True)
        p.add_argument("--out", required=True)
    b = sub.add_parser("build")
    b.add_argument("--summary", default="data/latest/summary.json")
    b.add_argument("--supplemental", default="data/supplemental/classes")
    b.add_argument("--out", default="data/latest/classes.json")
    b.add_argument("--generated-at", default=None)
    c = sub.add_parser("check")
    c.add_argument("file")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "derive-contract":
            doc = derive_contract(Path(a.dir), cid=a.id, label=a.label, note=a.note, kind=a.kind, meta=_meta(a.meta), interim=a.interim,
                                 itl_json=a.itl_json, manifest=a.pull_manifest)
            Path(a.out).write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
        elif a.cmd == "derive-configiq":
            doc = derive_configiq(Path(a.dir), cid=a.id, label=a.label, note=a.note, meta=_meta(a.meta), interim=a.interim,
                                  withheld_figures=dict(x.split("=", 1) for x in a.withhold_figure), plain_line=a.plain_line,
                                  model_gaps=dict(x.split("=", 1) for x in a.model_gap))
            Path(a.out).write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
        elif a.cmd in ("derive-vllmci", "derive-sglangnightly"):
            derive = derive_vllmci if a.cmd == "derive-vllmci" else derive_sglangnightly
            doc = derive(Path(a.dir), label=a.label, note=a.note, meta=_meta(a.meta))
            Path(a.out).write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
        elif a.cmd == "build":
            summary = interned.load(a.summary)
            doc = build(Path(a.summary), Path(a.supplemental), a.generated_at or summary["generated_at"])
            Path(a.out).write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
        else:
            problems = check(json.loads(Path(a.file).read_text()))
            for p in problems:
                print(p, file=sys.stderr)
            return 1 if problems else 0
    except (ClassesError, OSError, KeyError, ValueError) as e:
        print(f"build_classes: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
