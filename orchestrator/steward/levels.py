#!/usr/bin/env python3
"""Support levels and the stewarded band (design COV-14, COV-11, D12, VAL-6 Reach, LIF-9).

The level of every catalog chip and engine is computed here, in the scoring harness beside the scores it judges, and only
rendered by the site (inference-sim#3199, decision 5). Its inputs:

  support inputs  what the substrate holds for each chip and engine (`ledger support-inputs`, inference-sim
                  substrate/ledger/support.go): priced, the calibrated condition, the steward, what moved its prices
                  since the release before, and its release grids with their prospective anchor units and missing points;
  summary.json    the night's scores of the release: the independent anchor points;
  supplements     the paired supplement of each closed release grid (supplement.py): its units scored by the release it
                  judges and by the release before that one;
  refresh.json    each refresh item's window, by chip and engine (inference-sim's stewardship-nightly.yml);
  the previous support.json, whose levels a release that moved no price carries.

A level is the highest of priced, calibrated, steward-checked and validated whose condition holds. Independent anchor units
that reach min_points role keys set it whatever the stewarded band shows. Without them, the chip's latest closed release
grid whose release priced the chip as this release does sets it, naming that grid's release; one with a missing point (a
unit not scored or not replayed is one), or a lane worse than the release before it beyond d, shows a regression and caps
it at calibrated. Without either, a release that moved no price on the chip carries the level of the release before it,
with the release that level judged; one that moved them publishes no level above calibrated. A refresh item open past its
window stops the stewarded evidence counting, and the level says so.

The stewarded band is published per chip beside the headline and never in it: no stewarded point is a summary.json point
(check_headline). In every aggregate of the band a missing point counts at 100 percent error, or at its lane's largest
error if that is larger (D12).

    python3 orchestrator/steward/levels.py build --inputs F --summary F --release TAG=COMMIT [--supplements DIR]
        [--refresh F] [--previous F] --out support.json --judgments DIR
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import jsonschema
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "gate"))
sys.path.insert(0, str(HERE.parent / "ingest"))
import stats  # noqa: E402
import support as sp  # noqa: E402

FORMAT = 1
LEVELS = ("priced", "calibrated", "steward-checked", "validated")
METRICS = ("ttft", "tpot")
GRADED = ("G1", "G2", "G3", "G4")
TOO_FEW = "too few points"
RESAMPLES = 2000
SCHEMA = HERE.parent.parent / "schemas" / "support.v1.json"
# The role key of an InferenceX unit (inference-sim registry/gates/defaults.yaml role_key_fields).
IX_ROLE_KEY = ("source", "model", "hardware", "precision", "framework", "benchmark_type", "configuration_hash")


def _rng(*labels: str) -> np.random.Generator:
    h = hashlib.sha256("\0".join(("support-band", *labels)).encode()).digest()
    return np.random.default_rng(np.random.SeedSequence(int.from_bytes(h[:16], "big")))


def median_interval(errors: dict[str, list[float]], label: str) -> tuple[float, list[float]]:
    """The median of every point's error and its 95% percentile interval, resampling role keys with all their points
    (§11.8): `errors` maps each role key to its points' errors."""
    keys = sorted(errors)
    pooled = [e for k in keys for e in errors[k]]
    rng, boot = _rng(label), []
    for _ in range(RESAMPLES):
        pick = rng.integers(0, len(keys), len(keys))
        boot.append(float(np.median([e for i in pick for e in errors[keys[i]]])))
    return float(np.median(pooled)), [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))]


def band(points: list[dict], missing: list[dict], min_points: int, label: str) -> dict:
    """The band over graded points ({role_key, lane, grade, error_pct: {metric: signed %}}) and missing points ({role_key,
    lane}). A missing point stands at 100% error on every metric, or its lane's largest if that is larger. Under min_points
    role keys no figure is shown (COV-13)."""
    graded = [p for p in points if p["grade"] in GRADED]
    keys = {p["role_key"] for p in graded} | {m["role_key"] for m in missing}
    out = {"points": len(graded), "missing": len(missing), "role_keys": len(keys), "metrics": {}}
    for m in METRICS:
        by_key: dict[str, list[float]] = {}
        for p in graded:
            if p["error_pct"].get(m) is not None:
                by_key.setdefault(p["role_key"], []).append(abs(p["error_pct"][m]))
        for x in missing:
            lane = [abs(p["error_pct"][m]) for p in graded if p["lane"] == x["lane"] and p["error_pct"].get(m) is not None]
            by_key.setdefault(x["role_key"], []).append(max([100.0, *lane]))
        if len(by_key) < min_points:
            out["metrics"][m] = TOO_FEW
            continue
        med, ci = median_interval(by_key, f"{label}/{m}")
        out["metrics"][m] = {"median": round(med, 4), "ci95": [round(ci[0], 4), round(ci[1], 4)]}
    return out


def within(b: dict | None, bound: float) -> bool:
    """A band supports steward-checked or validated: every headline metric's median and the upper end of its interval are
    within the support error bound."""
    return b is not None and all(isinstance(f, dict) and f["median"] <= bound and f["ci95"][1] <= bound
                                 for f in b["metrics"].values())


def disagree(a: dict, b: dict, margin: float) -> list[str]:
    """The metrics on which two bands' intervals lie apart by more than the margin d."""
    out = []
    for m in METRICS:
        x, y = a["metrics"].get(m), b["metrics"].get(m)
        if isinstance(x, dict) and isinstance(y, dict) and (x["ci95"][0] - y["ci95"][1] > margin or y["ci95"][0] - x["ci95"][1] > margin):
            out.append(m)
    return out


def _lane_diffs(units: list[dict], new: str, old: str) -> list[tuple[str, np.ndarray]]:
    """Each metric judged on the grid's lane and its differences (new error - old error), one per role key: the key's mean
    over its units. A metric with fewer than two such keys is unjudged (VAL-6 Reach)."""
    out = []
    for m in METRICS:
        diffs: dict[str, list[float]] = {}
        for u in units:
            r, p = (u.get(new) or {}).get("error_pct", {}), (u.get(old) or {}).get("error_pct", {})
            if r.get(m) is not None and p.get(m) is not None:
                diffs.setdefault(u["role_key"], []).append(abs(r[m]) - abs(p[m]))
        if len(diffs) >= 2:
            out.append((m, np.array([np.mean(v) for _, v in sorted(diffs.items())])))
    return out


def lane_worse(units: list[dict], margin: float, label: str, new: str = "release", old: str = "previous") -> list[str]:
    """The metrics on which side `new` is worse than side `old` beyond d on the grid's lane (VAL-6): the one-sided 95% BCa
    bound over role keys of (new error - old error) lies above d, Holm-corrected over the metrics. A grid of min_points role
    keys is one lane: its lanes merge to the chip and engine (VAL-6 Lane)."""
    ds = _lane_diffs(units, new, old)
    ps = [stats.analyse(-d, -margin, stats.rng_for(label, m))["p"] for m, d in ds]
    return [m for (m, _), rejected in zip(ds, stats.holm(ps)) if rejected]


def lane_improved(units: list[dict], label: str, new: str, old: str) -> bool:
    """Whether side `new` improves on side `old` on the grid's lane, its target (VAL-6 Criteria): on every metric judged, the
    one-sided 95% BCa upper bound over role keys of (new error - old error) lies below zero, Holm-corrected over the metrics.
    A lane with no judged metric has not improved."""
    ds = _lane_diffs(units, new, old)
    ps = [stats.analyse(d, 0.0, stats.rng_for(label, m))["p"] for m, d in ds]
    return bool(ps) and all(stats.holm(ps))


def _layout(label: str) -> dict:
    v = dict(re.findall(r"\b(tp|pp|dp|ep)(\d+)\b", label))
    return {"tp": int(v.get("tp", 1)), "pp": int(v.get("pp", 1)), "dp": int(v.get("dp", 1)), "expert_parallel": int(v.get("ep", 1)) > 1}


class _Chips:
    """The catalog's chips as support.catalog_part reads them: the support inputs list every catalog chip."""

    def __init__(self, chips: set[str]):
        self.chips = chips

    def chip(self, name: str) -> str | None:
        return name if name in self.chips else None


def summary_points(summary: dict, chips: set[str] = frozenset()) -> list[dict]:
    """Every point of a summary with its chip (the catalog chip its InferenceX hardware label names, support.catalog_part, or
    the label), engine, source, catalog model, layout, role key, grade and errors."""
    out, cat = [], _Chips(set(chips))

    def walk(node, model, layout):
        if node.get("level") == "model":
            model = node["model"]
        if node.get("level") == "topology":
            layout = _layout(node["label"])
        if node.get("level") == "point":
            ident = node["identity"]
            rk = hashlib.sha256(json.dumps([ident.get(k) for k in IX_ROLE_KEY]).encode()).hexdigest()
            out.append({"chip": sp.catalog_part(cat, cat.chips, ident["hardware"]) or ident["hardware"], "engine": ident["framework"], "source": ident["source"], "model": model,
                        "layout": layout, "role_key": rk, "lane": (model, json.dumps(layout, sort_keys=True)),
                        "grade": node["fidelity"]["grade"], "error_pct": node["error_pct"]})
        for c in node.get("rows") or []:
            walk(c, model, layout)
    for n in summary["matrix"]:
        walk(n, None, None)
    return out


def check_headline(summary: dict, stewarded: set[str]) -> list[str]:
    """COV-11: no stewarded source's point is a summary point, so none is in the headline or the prospective accuracy."""
    return [f"summary point {p['role_key'][:12]} on {p['chip']} is from the stewarded source {p['source']}; a stewarded "
            f"point is published in its chip's band, never in the headline (COV-11, D9)"
            for p in summary_points(summary) if p["source"] in stewarded]


def _lane(c: dict) -> tuple:
    return (c["model"], json.dumps({k: c[k] for k in ("tp", "pp", "dp", "expert_parallel")}, sort_keys=True))


def lane(chip: str, engine: str) -> str:
    """The one lane a grid's units merge to (VAL-6 Lane)."""
    return f"chip={chip} engine={engine}"


def grid_points(units: list[dict], missing: list[dict], sides: tuple[str, str]) -> tuple[list[dict], list[dict], list[str]]:
    """A grid's points scored on side sides[0]; its missing points: the drawn configurations with no valid measured attempt,
    and every unit not scored or not replayed on side sides[0], which is never dropped (D12); and the units scored on sides[0]
    that the build of sides[1] failed on (`<sides[1]>_failed`), which are points but unpaired: they cannot compare the two."""
    scored, gone, unpaired = [], [{"role_key": m["role_key"], "lane": _lane(m["configuration"])} for m in missing], []
    for u in units:
        s = u.get(sides[0])
        if s and (u.get(sides[1]) or f"{sides[1]}_failed" in u):
            scored.append({"role_key": u["role_key"], "lane": _lane(u["configuration"]), "grade": s["grade"], "error_pct": s["error_pct"]})
            if not u.get(sides[1]):
                unpaired.append(u["unit_id"])
        else:
            gone.append({"role_key": u["role_key"], "lane": _lane(u["configuration"])})
    return scored, gone, unpaired


def _index(grid: str) -> int:
    return int(grid.rsplit("-", 1)[1])


def judge(c: dict, g: dict, sup: dict, margin: float) -> dict:
    """A closed release grid's ReleaseGridJudgment (D12): its release against the release before it on the grid's lane,
    which a missing point, or a unit not scored or not replayed by the release, makes worse. `missing` counts the drawn
    configurations with no valid measured attempt, which the intake also counts; `not_scored` the units the scoring lost; and
    `unpaired` the units the release before it cannot price, which compare nothing and make no lane worse (VAL-6 Reach)."""
    _, gone, unpaired = grid_points(sup["units"], g["missing"], ("release", "previous"))
    worse = lane_worse(sup["units"], margin, g["grid"])
    return {"kind": "ReleaseGridJudgment", "grid": g["grid"], "release": sup["release"]["tag"], "previous": sup["previous"]["tag"],
            "missing": len(g["missing"]), "not_scored": len(gone) - len(g["missing"]), "unpaired": len(unpaired),
            "lanes": [{"lane": lane(c["chip"], c["engine"]), "worse": bool(worse) or bool(gone)}]}


def entry(c: dict, *, release: dict, inputs: dict, points: list[dict], supplements: dict, lapsed: bool, prior: dict | None) -> dict:
    """One chip and engine's level, the release it judged, its evidence, and the stewarded band."""
    mp, bound, margin = inputs["min_points"], inputs["error_bound_pct"], inputs["margin_pct"]
    label = f"{c['chip']}/{c['engine']}"
    base = "calibrated" if c["priced"] and c["calibrated"]["holds"] else "priced"
    # check_headline has refused any stewarded point, so every summary point on the chip is independent.
    ind = band([p for p in points if p["chip"] == c["chip"] and p["engine"] == c["engine"]], [], mp, f"{label}/independent")
    scored = sorted((g for g in c["release_grids"] if g["closed"] and g["grid"] in supplements), key=lambda g: _index(g["grid"]))
    judgments = [judge(c, g, supplements[g["grid"]], margin) for g in scored]
    # The evidence is the latest closed grid whose release priced the chip as this release does.
    current = [(g, j) for g, j in zip(scored, judgments) if not g["prices_changed_since"]][-1:]
    stw, findings = None, []
    if current:
        g, j = current[0]
        pts, missing, _ = grid_points(supplements[g["grid"]]["units"], g["missing"], ("release", "previous"))
        stw = band(pts, missing, mp, f"{label}/stewarded")
        regressed = any(l["worse"] for l in j["lanes"])
    out = {"chip": c["chip"], "engine": c["engine"], "calibrated": c["calibrated"], "stewarded": c["steward"] is not None,
           "refresh_lapsed": lapsed, "prices_changed": c["prices_changed"], "independent": ind, "band": stw,
           "release_grids": [{"grid": g["grid"], "judges": g["judges"], "closed": g["closed"],
                              "missing": [m["configuration"] for m in g["missing"]]} for g in c["release_grids"]],
           "candidate_grids": [{"grid": g["grid"], "closed": g["closed"], "missing": g["missing"]} for g in c["candidate_grids"]]}
    if ind["role_keys"] >= mp:
        lvl, judged, evidence = ("validated" if within(ind, bound) else base), release, "independent"
        why = "independent anchor units reach min_points and set the level"
    elif stw is not None and (regressed or lapsed):  # a missing point is a regression; either one blocks the carry-over
        lvl, judged, evidence = base, release, "stewarded"
        why = ("a release grid with a missing point, or a lane worse than the release before it beyond d, shows a regression"
               if regressed else "a refresh item is open past its window")
    elif stw is not None and within(stw, bound):
        lvl, judged, evidence = "steward-checked", supplements[g["grid"]]["release"], "stewarded"
        why = f"the stewarded band of grid {g['grid']}"
    elif stw is not None and stw["role_keys"] >= mp:   # the grid judged these prices: no older level carries over it
        lvl, judged, evidence = base, release, "stewarded"
        why = f"the stewarded band of grid {g['grid']} is not within the {bound}% bound"
    elif prior and not c["prices_changed"] and LEVELS.index(prior["level"]) > LEVELS.index(base) \
            and not (lapsed and prior["evidence"] == "stewarded"):
        lvl, judged, evidence = prior["level"], prior["judged"], prior["evidence"]
        why = "the release moved no price on the chip, so it carries the level of the release before it" + (
            f"; the stewarded band of grid {g['grid']} has too few points to judge" if stw is not None else "")
    elif stw is not None:
        lvl, judged, evidence = base, release, "stewarded"
        why = f"the stewarded band of grid {g['grid']} has too few points to judge"
    else:
        lvl, judged, evidence = base, release, "registry"
        why = ("the release moved the chip's prices, and no grid or independent source has judged them yet"
               if c["prices_changed"] else "no anchor unit judges the release's prices")
    out.update(level=lvl, judged=judged, evidence=evidence, reason=why, judgments=judgments)
    if c["steward"]:
        if current and regressed:
            upgrade = c["engine_upgraded"] and g["judges"] == release["tag"]
            findings.append({"chip": c["chip"], "engine": c["engine"], "trigger": "engine_upgrade" if upgrade else "lane_regression",
                             "detail": f"release grid {j['grid']} ({j['release']} against {j['previous']}): {j['missing']} missing "
                                       f"point(s); worse lanes: {[l['lane'] for l in j['lanes'] if l['worse']]}"})
        if stw is not None and ind["role_keys"] >= mp and (ms := disagree(ind, stw, margin)):
            findings.append({"chip": c["chip"], "engine": c["engine"], "trigger": "disagreement",
                             "detail": f"independent and stewarded bands lie apart beyond the margin on {', '.join(ms)}"})
        if moved := [n for n in c["prices_changed"] if n not in c["steward_landed"]]:
            findings.append({"chip": c["chip"], "engine": c["engine"], "trigger": "prices_moved",
                             "detail": f"release {release['tag']} moved: {', '.join(moved)}"})
    return out, findings


def required(inputs: dict, points: list[dict]) -> dict:
    """The RequiredConfigurations of the stewarded chips: every model and layout among each one's dashboard points (D12).
    inference-sim defines no conformance scenario yet, so none is listed."""
    steward = {(c["chip"], c["engine"]) for c in inputs["chips"] if c["steward"]}
    seen = {(p["chip"], p["engine"], p["model"], json.dumps(p["layout"], sort_keys=True)) for p in points
            if (p["chip"], p["engine"]) in steward and p["model"] and p["layout"]}
    return {"kind": "RequiredConfigurations", "requirements": [
        {"chip": ch, "engine": e, "model": m, "layout": json.loads(lay), "from": "a dashboard point"} for ch, e, m, lay in sorted(seen)]}


def build(inputs: dict, summary: dict, release: dict, supplements: dict, refresh: list[dict], previous: dict | None) -> dict:
    scored = (summary.get("provenance") or {}).get("blis") or {}
    if (inputs["release"], inputs["commit"]) != (release["tag"], release["commit"]) or scored.get("release") != release["tag"] \
            or scored.get("commit_sha", release["commit"]) != release["commit"]:
        raise ValueError(f"release {release['tag']}={release['commit']} is not the release the summary scored "
                         f"({scored.get('release')}={scored.get('commit_sha')}) and the support inputs name "
                         f"({inputs['release']}={inputs['commit']})")
    stewarded = {s for c in inputs["chips"] for s in c["stewarded_sources"]}
    problems = check_headline(summary, stewarded)
    if problems:
        raise ValueError("; ".join(problems))
    points = summary_points(summary, {c["chip"] for c in inputs["chips"]})
    lapsed = {(i["chip"], i["engine"]) for i in refresh if i["lapsed"]}   # engine "": a record-level item, every engine's
    prev = {(e["chip"], e["engine"]): e for e in (previous or {}).get("levels", [])}
    levels, findings = [], []
    for c in inputs["chips"]:
        p = prev.get((c["chip"], c["engine"]))
        prior = None   # a kept support.json of another release than this one or the one before it carries nothing
        if p is not None and previous["release"] == release:
            prior = p.get("prior")
        elif p is not None and previous["release"]["tag"] == inputs["previous"]:
            prior = {k: p[k] for k in ("level", "judged", "evidence")}
        e, f = entry(c, release=release, inputs=inputs, points=points, supplements=supplements, lapsed=bool({(c["chip"], c["engine"]), (c["chip"], "")} & lapsed), prior=prior)
        e["prior"] = prior
        levels.append(e)
        findings += f
    return {"format": FORMAT, "release": release, "min_points": inputs["min_points"], "error_bound_pct": inputs["error_bound_pct"],
            "margin_pct": inputs["margin_pct"], "levels": levels, "findings": findings, "required": required(inputs, points)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--inputs", required=True)
    b.add_argument("--summary", required=True)
    b.add_argument("--release", required=True, help="TAG=COMMIT: the release the summary scored")
    b.add_argument("--supplements", help="the directory of the paired supplements, <grid>.json")
    b.add_argument("--refresh", help="the refresh items' windows (refresh.json)")
    b.add_argument("--previous", help="the support.json of the night before")
    b.add_argument("--out", required=True)
    b.add_argument("--judgments", required=True, help="where to write each release grid's ReleaseGridJudgment")
    a = ap.parse_args(argv)
    tag, _, commit = a.release.partition("=")
    load = lambda p: json.loads(Path(p).read_text())  # noqa: E731
    sup = {f.stem: load(f) for f in sorted(Path(a.supplements).glob("*.json"))} if a.supplements else {}
    prev = load(a.previous) if a.previous and Path(a.previous).is_file() else None
    doc = build(load(a.inputs), load(a.summary), {"tag": tag, "commit": commit}, sup, load(a.refresh) if a.refresh else [], prev)
    jsonschema.validate(doc, json.loads(SCHEMA.read_text()))
    Path(a.out).write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    out = Path(a.judgments)
    out.mkdir(parents=True, exist_ok=True)
    for e in doc["levels"]:
        for j in e["judgments"]:
            (out / f"{j['grid']}.json").write_text(json.dumps(j, indent=1, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
