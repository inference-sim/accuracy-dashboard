"""Decision cases: which scored points form the cases that decision grades are computed over (design v5.0.0, section 15.6).

A decision case is the scored points of one model, chip, precision and workload (single turn). It is a decision case when it
holds at least MIN_CONFIGS configurations, each at MIN_CONCURRENCIES or more distinct concurrencies. A configuration with fewer
concurrencies is left out of its case and counted; a case with fewer than MIN_CONFIGS configurations left is no case, and its
points are counted too. Every scored point of a run is one of: in a decision case, or counted under one reason. Nothing is
dropped without a count.

Three steps, in three places:

  decision_of()   at scoring time (score.score_single_turn): the point's decision record, written into its entry in facets.json
                  as `decision`, or `{"excluded": reason}` when the point cannot have one.
  collect()       over a contract directory: group the records by case, let a later measurement of the same case, configuration
                  and concurrency supersede an earlier one, count what is left out. Gives the document decision_cases.json holds.
  select()        apply the case rule to such a document: the case inputs of decision_grades.grade_case, with their counts.

decision_cases.json is `{"schema": 1, "epsilon", "artifact", "scored", "excluded": {reason: n}, "groups": {case key: {"points":
[...], "stage": null | {...}}}}`. `groups` holds every case key that has at least one point, whether or not it is a decision
case, so that two lanes' documents can be merged before the rule is applied (merge()). `stage` is filled by decision_run.py.
The measured side of a record is the mean over the unit's measurements, as score.measured gives it.
"""
from __future__ import annotations

import json
import math
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import decision_grades as dg  # noqa: E402

MIN_CONFIGS = 3
MIN_CONCURRENCIES = 3
MIN_GROUPS = 10          # an aggregate over fewer model-chip groups shows no figure (decision_grades.aggregate)
SCHEMA = 1
DEFAULT_EPSILON = dg.DEFAULT_EPSILON
FILE = "decision_cases.json"

# The row's figures a record is made of: (row metric, record key). p90_intvty is tokens per second, p90_ttft is seconds.
MEASURED = (("tput_per_gpu", "x"), ("p90_intvty", "i"), ("p90_ttft", "t"))

# The two statistics a decision grade can be computed on (inference-sim#2777). The P90 grade is the grade of design section 15.6: InferenceX's
# own interactivity is a P90 and so is the decision stage's. 24,434 of InferenceX's 34,247 rows carry no P90, only a median, so a second grade is
# computed on median objectives (median throughput per GPU, 1000 over the median per-request TPOT, and the median TTFT) from the cases that form
# on rows with medians. It is labelled a median grade wherever it appears and never replaces the P90 grade. Each statistic reads its own fields
# only: the median grade reads no P90 figure of a row or of a Result, and the P90 grade no median.
#   measured   (row metric, record key) per objective;  predicted   the Result's metrics for interactivity and TTFT;  facet   the facets key.
STATISTICS = {
    "p90": {"measured": MEASURED, "predicted": ("interactivity_p90", "ttft_p90_ms"), "facet": "decision", "file": "decision_cases.json"},
    "median": {"measured": (("tput_per_gpu", "x"), ("median_intvty", "i"), ("median_ttft", "t")),
               "predicted": ("interactivity_p50", "ttft_p50_ms"), "facet": "decision_median", "file": "decision_cases_median.json"},
}
MEDIAN_FILE = STATISTICS["median"]["file"]

# Reasons a scored point has no place in a decision case.
AGENTIC = "agentic"
NO_RECORD = "no_decision_record"
SUPERSEDED = "superseded_by_a_later_measurement"
THIN_CONFIGURATION = f"configuration_below_{MIN_CONCURRENCIES}_concurrencies"
THIN_CASE = f"case_below_{MIN_CONFIGS}_configurations"
NOT_GRADED = "not_graded_g1_to_g4"


class DecisionCasesError(ValueError):
    pass


# ------------------------------------------------------------------------------------------------- the point's record

def _positive(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v > 0


def _parallel(tp, ep, dpa) -> str:
    return f"tp{int(tp)}ep{int(ep or 1)}" + ("dpa" if dpa else "")


def configuration_key(row: dict) -> str:
    """The InferenceX configuration label of a row. The image and the concurrency are not in it.

    Colocated: `<framework>|tp<tp>ep<ep>[dpa]` of the decode pool, with `/<num_decode_gpu>gpu` added for a multinode run.
    Disaggregated: `<framework>|PD[<n>xP:tp..ep..[dpa]+<n>xD:tp..ep..[dpa]]` with the workers of each pool.
    Then `|<spec_method>` when it is not none, and `|offload` when offload_mode is not off. Raises ValueError for a row that
    does not state its parallelism."""
    fw = row.get("framework")
    if not fw:
        raise ValueError("the row names no framework")
    if row.get("decode_tp") is None:
        raise ValueError("the row states no decode_tp")
    decode = _parallel(row["decode_tp"], row.get("decode_ep"), row.get("decode_dp_attention"))
    if row.get("disagg"):
        if row.get("prefill_tp") is None:
            raise ValueError("a disaggregated row states no prefill_tp")
        prefill = _parallel(row["prefill_tp"], row.get("prefill_ep"), row.get("prefill_dp_attention"))
        label = (f"{fw}|PD[{int(row.get('prefill_num_workers') or 0)}xP:{prefill}"
                 f"+{int(row.get('decode_num_workers') or 0)}xD:{decode}]")
    else:
        label = f"{fw}|{decode}"
        if row.get("is_multinode"):
            label += f"/{int(row.get('num_decode_gpu') or 0)}gpu"
    spec = row.get("spec_method")
    if spec and str(spec).lower() != "none":
        label += f"|{spec}"
    off = row.get("offload_mode")
    if off and str(off).lower() not in ("off", "none"):
        label += "|offload"
    return label


def case_key(row: dict) -> str:
    """`<model>|<hardware>|<precision>|<isl>x<osl>`, the model being the row's InferenceX slug."""
    return f"{row['model']}|{row['hardware']}|{row['precision']}|{int(row['isl'])}x{int(row['osl'])}"


def _cluster_figure(doc: dict, metric: str):
    f = (doc.get("metrics") or {}).get(metric)
    if not isinstance(f, dict) or f.get("scope") != "cluster" or not _positive(f.get("value")):
        return None
    return float(f["value"])


def predicted_of(doc: dict | None, statistic: str = "p90") -> dict | None:
    """The point's three predicted objectives, at cluster scope: `total_tokens_per_second_per_gpu`, the Result's
    `interactivity_p90` (the reciprocal of the p90 time per output token, which is what InferenceX's p90_intvty is), and
    `ttft_p90_ms` in seconds. The Result's `itl_p90_ms` is not used: a replay Result carries the client's chunk gap there, 0 for
    most points. None when the Result lacks one of the three. For the statistic "median" the interactivity is the Result's
    `interactivity_p50` (1000 over the median time per output token) and the TTFT its `ttft_p50_ms`; no P90 figure is read."""
    if not doc:
        return None
    interactivity, ttft_metric = STATISTICS[statistic]["predicted"]
    x = _cluster_figure(doc, "total_tokens_per_second_per_gpu")
    i = _cluster_figure(doc, interactivity)
    ttft = _cluster_figure(doc, ttft_metric)
    if x is None or i is None or ttft is None:
        return None
    return {"x": x, "i": i, "t": ttft / 1000.0}


def decision_of(row: dict, measured: dict, doc: dict | None, *, date: str, records=(), statistic: str = "p90") -> dict:
    """The `decision` entry of a scored single-turn point's facets: the record, or `{"excluded": reason}`.

    row        the unit's API row (the manifest row of the point)
    measured   the unit's measured metrics, the mean over its measurements (score.measured)
    doc        the validated Result of the point's replay
    date       the unit's measured date, and records the API record ids behind it (the later one wins a tie of dates).
    statistic  "p90" (default) or "median": which statistic of the row and of the Result the record is made of."""
    try:
        case, config = case_key(row), configuration_key(row)
        conc = int(row["conc"])
    except (KeyError, TypeError, ValueError):
        return {"excluded": "row_lacks_configuration"}
    meas = {}
    for metric, k in STATISTICS[statistic]["measured"]:
        v = measured.get(metric)
        if not _positive(v):
            return {"excluded": f"row_lacks_{metric}"}
        meas[k] = float(v)
    ids = [int(r) for r in (*records, row.get("id")) if str(r).isdigit()]
    return {"case": case, "config": config, "conc": conc, "measured": meas, "predicted": predicted_of(doc, statistic),
            "date": date, "row_id": max(ids) if ids else 0}


# ------------------------------------------------------------------------------------------------------- validation

def record_problems(rec) -> list[str]:
    """Why a facets `decision` entry is malformed; empty when it is a record or an exclusion."""
    if not isinstance(rec, dict):
        return ["not an object"]
    if set(rec) == {"excluded"}:
        return [] if isinstance(rec["excluded"], str) and rec["excluded"] else ["excluded is not a reason"]
    out = []
    want = {"case", "config", "conc", "measured", "predicted", "date", "row_id"}
    if set(rec) != want:
        out.append(f"keys are {sorted(rec)}, expected {sorted(want)}")
        return out
    parts = rec["case"].split("|") if isinstance(rec["case"], str) else []
    if len(parts) != 4 or not all(parts) or "x" not in parts[3]:
        out.append("case is not <model>|<hardware>|<precision>|<isl>x<osl>")
    if not isinstance(rec["config"], str) or not rec["config"]:
        out.append("config is not a label")
    if not isinstance(rec["conc"], int) or isinstance(rec["conc"], bool) or rec["conc"] < 1:
        out.append("conc is not a positive integer")
    if not isinstance(rec["measured"], dict) or set(rec["measured"]) != {"x", "i", "t"} or \
            not all(_positive(v) for v in rec["measured"].values()):
        out.append("measured needs positive x, i and t")
    pred = rec["predicted"]
    if pred is not None and (not isinstance(pred, dict) or set(pred) != {"x", "i", "t"} or
                             not all(_positive(v) for v in pred.values())):
        out.append("predicted is null or has positive x, i and t")
    if not isinstance(rec["date"], str) or not rec["date"]:
        out.append("date is not a string")
    if not isinstance(rec["row_id"], int) or isinstance(rec["row_id"], bool) or rec["row_id"] < 0:
        out.append("row_id is not a non-negative integer")
    return out


def document_problems(doc) -> list[str]:
    """Why a decision_cases.json is malformed; empty when it reads."""
    if not isinstance(doc, dict):
        return ["not an object"]
    out = []
    if doc.get("schema") != SCHEMA:
        out.append(f"schema is {doc.get('schema')!r}, expected {SCHEMA}")
    if "statistic" in doc and doc["statistic"] != "median":
        out.append(f"statistic is {doc['statistic']!r}; a P90 document states none, a median document states \"median\"")
    if not _positive(doc.get("epsilon")):
        out.append("epsilon is not a positive number")
    if not isinstance(doc.get("scored"), int) or not isinstance(doc.get("excluded"), dict) or \
            not all(isinstance(n, int) and n > 0 for n in doc["excluded"].values()):
        out.append("scored or excluded is malformed")
    groups = doc.get("groups")
    if not isinstance(groups, dict):
        return out + ["groups is not an object"]
    for key, g in groups.items():
        if not isinstance(g, dict) or set(g) != {"points", "stage"} or not isinstance(g["points"], list) or not g["points"]:
            out.append(f"group {key!r} is malformed")
            continue
        for p in g["points"]:
            bad = record_problems({k: v for k, v in p.items() if k != "name"} if isinstance(p, dict) else p)
            if isinstance(p, dict) and "excluded" in p:
                bad = ["an exclusion is not a point"]
            if bad or not isinstance(p.get("name"), str) or p.get("case") != key:
                out.append(f"group {key!r}: a point is malformed ({'; '.join(bad) or 'no name, or another case'})")
                break
        if g["stage"] is not None and not (isinstance(g["stage"], dict) and set(g["stage"]) == {"on_front", "p"}):
            out.append(f"group {key!r}: stage is not {{on_front, p}}")
    return out


# ------------------------------------------------------------------------------------------------------- the document

def _order_key(p: dict):
    return (p["date"], p["row_id"], p["name"])


def supersede(points: list[dict]) -> tuple[list[dict], int]:
    """One point per configuration and concurrency: the later measurement (date, then row id, then name) supersedes an
    earlier one. Returns the kept points, sorted by name, and how many were superseded."""
    best: dict = {}
    for p in points:
        k = (p["config"], p["conc"])
        if k not in best or _order_key(p) > _order_key(best[k]):
            best[k] = p
    return sorted(best.values(), key=lambda p: p["name"]), len(points) - len(best)


def _doc(groups: dict, excluded: Counter, scored: int, epsilon: float, artifact, statistic: str = "p90") -> dict:
    doc = {"schema": SCHEMA, "epsilon": epsilon, "artifact": artifact, "scored": scored,
           "excluded": {k: n for k, n in sorted(excluded.items()) if n},
           "groups": {k: groups[k] for k in sorted(groups)}}
    if statistic != "p90":
        doc["statistic"] = statistic          # a P90 document is as it always was, with no statistic key
    return doc


def statistic_of(doc: dict) -> str:
    """The statistic a document's grades are computed on: "median" when it says so, otherwise "p90"."""
    return doc.get("statistic", "p90")


def collect(facets: dict, grades: dict | None = None, epsilon: float = DEFAULT_EPSILON, statistic: str = "p90") -> dict:
    """decision_cases.json (without stages) from a contract's facets: every scored point is in a group or counted.
    With statistic "median" the records are the facets' `decision_median` and the document is a median document, with no stage.

    facets  facets.json, by point id. grades  the points' grades by id (points.csv): a point not graded G1 to G4 is counted
    under NOT_GRADED (a scored point always is graded; the check is the case rule's own)."""
    by_case: dict[str, list[dict]] = {}
    excluded: Counter = Counter()
    for pid, f in sorted(facets.items()):
        rec = f.get(STATISTICS[statistic]["facet"])
        if grades is not None and grades.get(pid) not in ("G1", "G2", "G3", "G4"):
            excluded[NOT_GRADED] += 1
        elif (f.get("identity") or {}).get("benchmark_type") == "agentic_traces" or f.get("workload") == "agentx":
            excluded[AGENTIC] += 1
        elif rec is None:
            excluded[NO_RECORD] += 1
        elif "excluded" in rec:
            excluded[rec["excluded"]] += 1
        else:
            by_case.setdefault(rec["case"], []).append({"name": pid, **rec})
    groups, dropped = {}, 0
    for key, pts in by_case.items():
        kept, n = supersede(pts)
        dropped += n
        groups[key] = {"points": kept, "stage": None}
    excluded[SUPERSEDED] += dropped
    return _doc(groups, excluded, len(facets), epsilon, None, statistic)


def merge(a: dict, b: dict) -> dict:
    """The documents of two lanes as one. A case key in both has the points of both, a later measurement superseding an
    earlier, and no stage: the stage ran on one lane's points. Two stage artifacts that differ are refused."""
    for d in (a, b):
        if d["schema"] != SCHEMA:
            raise DecisionCasesError(f"decision_cases schema {d['schema']!r}")
    if a["epsilon"] != b["epsilon"]:
        raise DecisionCasesError(f"the lanes graded with epsilon {a['epsilon']} and {b['epsilon']}")
    if statistic_of(a) != statistic_of(b):
        raise DecisionCasesError(f"the lanes' grades are on the {statistic_of(a)} and the {statistic_of(b)}: a median grade is never merged with a P90 grade")
    arts = [d["artifact"] for d in (a, b) if d["artifact"] is not None]
    if len(arts) == 2 and arts[0] != arts[1]:
        raise DecisionCasesError("the lanes ran different decision stage artifacts")
    groups, dropped = {}, 0
    for key in sorted(set(a["groups"]) | set(b["groups"])):
        both = [d["groups"][key] for d in (a, b) if key in d["groups"]]
        if len(both) == 1:
            groups[key] = both[0]
            continue
        kept, n = supersede([p for g in both for p in g["points"]])
        dropped += n
        groups[key] = {"points": kept, "stage": None}
    excluded = Counter(a["excluded"]) + Counter(b["excluded"])
    excluded[SUPERSEDED] += dropped
    return _doc(groups, excluded, a["scored"] + b["scored"], a["epsilon"], arts[0] if arts else None, statistic_of(a))


def select(doc: dict) -> tuple[list[dict], dict]:
    """Apply the case rule. Returns (cases, counts).

    cases: [{"key", "points", "stage"}] for each decision case, in key order, the points being those of its configurations with
    MIN_CONCURRENCIES or more distinct concurrencies. counts: {"scored", "with_record", "points", "cases", "groups",
    "excluded": {reason: n}} where "excluded" holds every scored point not in a case, by reason, and the counts add up:
    scored = points + the sum of excluded."""
    excluded = Counter(doc["excluded"])
    cases, with_record = [], 0
    for key in sorted(doc["groups"]):
        g = doc["groups"][key]
        with_record += len(g["points"])
        concs: dict[str, set] = {}
        for p in g["points"]:
            concs.setdefault(p["config"], set()).add(p["conc"])
        thick = {c for c, s in concs.items() if len(s) >= MIN_CONCURRENCIES}
        if len(thick) < MIN_CONFIGS:
            excluded[THIN_CASE] += len(g["points"])
            continue
        pts = [p for p in g["points"] if p["config"] in thick]
        excluded[THIN_CONFIGURATION] += len(g["points"]) - len(pts)
        cases.append({"key": key, "points": pts, "stage": g["stage"]})
    in_cases = sum(len(c["points"]) for c in cases)
    counts = {"scored": doc["scored"], "with_record": with_record, "points": in_cases, "cases": len(cases),
              "groups": len({"|".join(c["key"].split("|")[:2]) for c in cases}),
              "excluded": {k: n for k, n in sorted(excluded.items()) if n}}
    return cases, counts


def reconcile(doc: dict, facets: dict) -> dict:
    """The document of the points a summary holds. A point of a group that the contract does not hold (it left the window) is
    dropped. A scored point the document does not account for (the contract was rebuilt from a published summary, which keeps
    no decision record) is counted under NO_RECORD, so that `scored` is the contract's count."""
    groups = {}
    for key, g in doc["groups"].items():
        pts = [p for p in g["points"] if p["name"] in facets]
        if pts:
            groups[key] = {"points": pts, "stage": g["stage"] if len(pts) == len(g["points"]) else None}
    excluded = Counter(doc["excluded"])
    left = len(facets) - sum(len(g["points"]) for g in groups.values()) - sum(excluded.values())
    if left > 0:
        excluded[NO_RECORD] += left
    return _doc(groups, excluded, len(facets), doc["epsilon"], doc["artifact"], statistic_of(doc))


def lane_of(facet: dict) -> str | None:
    """The lane that scored a point, from its facets' own stamps: "dump" (source=dump, set by dump_lane.stamp), "api" (a
    source_revision api/<pull date>, set by dump_lane.add_lane on the API lane's points), or None when neither is there. A point
    never counts as the API's for lacking a stamp."""
    if facet.get("source") == "dump":
        return "dump"
    if str(facet.get("source_revision") or "").startswith("api/"):
        return "api"
    return None


def summary_block(doc: dict, facets: dict | None = None, *, boot: int = dg.BOOT_B, seed: int = dg.BOOT_SEED) -> dict:
    """The `decisions` block of the summary (schemas/summary.v5.json): the grades of the decision cases, aggregated over cases
    and model-chip groups with their intervals (decision_grades.aggregate), the counts, and the stage artifact. Nothing of one
    point or one case is in it. `facets` (the contract's) lets it say how many case points the API lane scored: the dump lane
    stamps source=dump."""
    cases, counts = select(doc)
    graded = [dg.grade_case(c, c["stage"], eps=doc["epsilon"]) for c in cases]
    agg = dg.aggregate(graded, min_groups=MIN_GROUPS, boot=boot, seed=seed)
    pooled = dg.aggregate_pooled(graded, min_groups=MIN_GROUPS, boot=boot, seed=seed)
    counts["stage_cases"] = sum(1 for c in cases if c["stage"] is not None)
    if facets is not None:
        lanes = [lane_of(facets.get(p["name"]) or {}) for c in cases for p in c["points"]]
        if None in lanes:
            raise DecisionCasesError("a decision case point has no lane stamped on its facets (source=dump, or a source_revision "
                                     "api/<date> from dump_lane.add_lane): the lanes' points cannot be counted apart")
        counts["points_from_api_lane"] = lanes.count("api")
    block = {"schema": SCHEMA, "epsilon": doc["epsilon"], "min_groups": MIN_GROUPS,
             "case_rule": {"min_configs": MIN_CONFIGS, "min_concurrencies": MIN_CONCURRENCIES},
             "counts": counts, "artifact": doc["artifact"], "variants": agg["variants"], "pooled": pooled["variants"],
             "order_descriptive": dg.descriptive_order(graded, min_groups=MIN_GROUPS, boot=boot, seed=seed),
             "cases": [case_view(c, g) for c, g in zip(cases, graded)]}
    if statistic_of(doc) != "p90":
        block["statistic"] = statistic_of(doc)      # a median grade says so, and has no stage variant: no stage is fitted on medians
    return block


def case_view(case: dict, graded: dict) -> dict:
    """What the page draws of one decision case: its points (a position, the configuration label, the concurrency, the measured
    and the predicted objectives), and for each front the positions of the measured front and of each variant's predicted front,
    with the three grades of each variant. Points are in name order, so a rerun gives the same view; no unit id is in it.
    `graded` is decision_grades.grade_case of the case."""
    pts = sorted(case["points"], key=lambda p: p["name"])
    pos = {p["name"]: i for i, p in enumerate(pts)}
    model, chip, precision, workload = case["key"].split("|")
    isl, osl = (int(x) for x in workload.split("x"))
    fronts, grades = {}, {}
    for f in dg.FRONTS:
        fronts[f] = {"measured": sorted(pos[n] for n in graded["variants"]["blis"][f]["measured_names"])}
        for v, fr in graded["variants"].items():
            fronts[f][v] = sorted(pos[n] for n in fr[f]["predicted_names"])
            grades.setdefault(v, {})[f] = {"f1": fr[f]["f1"], "f1_all": fr[f]["f1_all"], "order": fr[f]["order"]["share"],
                                           "pairs": fr[f]["order"]["eligible"], "distance": fr[f]["distance"]}
    return {"key": case["key"], "model": model, "chip": chip, "precision": precision, "isl": isl, "osl": osl,
            "points": [{"config": p["config"], "conc": p["conc"], "measured": p["measured"], "predicted": p["predicted"]}
                       for p in pts],
            "fronts": fronts, "grades": grades}


def load(path: str | Path) -> dict:
    doc = json.loads(Path(path).read_text())
    bad = document_problems(doc)
    if bad:
        raise DecisionCasesError(f"{path}: " + "; ".join(bad[:3]))
    return doc
