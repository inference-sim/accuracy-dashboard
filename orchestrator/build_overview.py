#!/usr/bin/env python3
"""The Overview page's data (overview.json): every point the Overview draws, in one small file, derived from the night's summary.

    build_overview.py build [--summary data/latest/summary.json] --out data/latest/overview.json
    build_overview.py check overview.json [--summary data/latest/summary.json]

summary.json is the score store and stays the source of every figure; it is about 60 MB, too large for a page to load to draw a
headline. overview.json carries, for the points of the page's default view, exactly the per-point values the page aggregates (the
measured and predicted mean TTFT and TPOT, the signed errors, the shapes, and the same for blis estimate where it was computed),
the dimensions it groups them by, and the summary's decisions block unchanged. It holds no aggregate of its own: the page computes
every figure from the visible points, so a filter can never show a stale number (RFC section 4.4).

The points are every graded point of the summary's matrix (G1 to G4; the refused ones are under not_scored), multi-node
deployments left out as the page hides them by default: the point set of the summary's own headline. A configuration measured on
several days is several points; each carries `latest`, true for the newest measurement of its configuration (its sweep key and
concurrency, ties broken by point id: aggregate.ts latestPerConfig), so a view that wants one measurement per configuration can keep
those. Values are copied, never recomputed, so a page that aggregates them gets the summary's numbers.

`check` validates the document against schemas/overview.v1.json and its own consistency (every reference in range, the counts),
and, given the summary, that the document is that summary's: the same snapshot, the same sha256 and the same points.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "ingest"))
import interned  # noqa: E402

FORMAT = "overview-1"
SCHEMA = HERE.parent / "schemas" / "overview.v1.json"
GRADED = ("G1", "G2", "G3", "G4")
COLUMNS = ("model", "workload", "gpu", "topology", "sweep", "concurrency", "measured_date", "latest", "grade", "tier",
           "measured_ttft_ms", "measured_tpot_ms",
           "predicted_ttft_ms", "predicted_tpot_ms", "error_ttft_pct", "error_tpot_pct", "shape_ttft", "shape_tpot",
           "estimate_ttft_ms", "estimate_tpot_ms", "estimate_error_ttft_pct", "estimate_error_tpot_pct",
           "estimate_shape_ttft", "estimate_shape_tpot")
TOPOLOGY_FIELDS = ("label", "framework", "engine_version", "precision", "parallelism", "serving", "spec_method")


class OverviewError(Exception):
    pass


def _pair(block, key: str):
    return (block or {}).get(key)


def leaves(summary: dict):
    """(model, workload, gpu, topology, point) for every point of the summary's matrix, in its order."""
    for m in summary.get("matrix", []):
        for w in m.get("rows", []):
            for g in w.get("rows", []):
                for t in g.get("rows", []):
                    for p in t.get("rows", []):
                        yield m, w, g, t, p


def sweep_key(m: dict, w: dict, g: dict, t: dict) -> str:
    """The page's sweep key (aggregate.ts flattenPoints): model | workload label | GPU label | topology label."""
    return f"{m['model']}|{w['label']}|{g['label']}|{t['label']}"


def default_view(summary: dict) -> tuple[list[tuple], set[int], dict]:
    """The leaves the overview carries (every graded point, multi-node deployments left out), the positions of those that are
    the newest measurement of their configuration (latestPerConfig: newest measured date, then point id; a point with no date
    counts as its own), and the counts of what was left out or superseded."""
    kept, multinode = [], 0
    for leaf in leaves(summary):
        m, w, g, t, p = leaf
        if t.get("is_multinode"):
            multinode += 1
            continue
        if p.get("fidelity", {}).get("grade") not in GRADED:
            raise OverviewError(f"point {p.get('point_id')} of the matrix is not graded G1 to G4")
        kept.append(leaf)
    newest: dict[str, int] = {}
    latest: set[int] = set()
    for i, (m, w, g, t, p) in enumerate(kept):
        if not p.get("measured_date"):
            latest.add(i)
            continue
        key = f"{sweep_key(m, w, g, t)}|{p['concurrency']}"
        j = newest.get(key)
        if j is None or (p["measured_date"], p.get("point_id") or "") > (kept[j][4]["measured_date"], kept[j][4].get("point_id") or ""):
            newest[key] = i
    latest |= set(newest.values())
    return kept, latest, {"multinode": multinode, "superseded": len(kept) - len(latest)}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(summary: dict, summary_sha256: str) -> dict:
    view, latest, left_out = default_view(summary)
    tables: dict[str, list] = {"models": [], "workloads": [], "gpus": [], "topologies": [], "sweeps": []}
    index: dict[str, dict] = {k: {} for k in tables}

    def ref(table: str, key, value) -> int:
        i = index[table].get(key)
        if i is None:
            i = index[table][key] = len(tables[table])
            tables[table].append(value)
        return i

    rows = []
    for n, (m, w, g, t, p) in enumerate(view):
        mi = ref("models", m["model"], {"model": m["model"], "vllm_version": m.get("vllm_version")})
        wi = ref("workloads", w["label"], {"label": w["label"], "isl": w.get("isl"), "osl": w.get("osl")})
        gi = ref("gpus", g["label"], {"label": g["label"]})
        tk = json.dumps([t.get(f) for f in TOPOLOGY_FIELDS], sort_keys=True)
        ti = ref("topologies", tk, {f: t.get(f) for f in TOPOLOGY_FIELDS})
        si = ref("sweeps", p.get("sweep_id"), p.get("sweep_id"))
        rows.append([mi, wi, gi, ti, si, p["concurrency"], p.get("measured_date"), n in latest, p["fidelity"]["grade"], p.get("tier"),
                     _pair(p.get("measured"), "ttft_ms"), _pair(p.get("measured"), "tpot_ms"),
                     _pair(p.get("predicted"), "ttft_ms"), _pair(p.get("predicted"), "tpot_ms"),
                     _pair(p.get("error_pct"), "ttft"), _pair(p.get("error_pct"), "tpot"),
                     _pair(p.get("shape"), "ttft"), _pair(p.get("shape"), "tpot"),
                     _pair(p.get("estimate"), "ttft_ms"), _pair(p.get("estimate"), "tpot_ms"),
                     _pair(p.get("estimate_error_pct"), "ttft"), _pair(p.get("estimate_error_pct"), "tpot"),
                     _pair(p.get("estimate_shape"), "ttft"), _pair(p.get("estimate_shape"), "tpot")])
    cov = summary.get("coverage", {})
    doc = {
        "format": FORMAT,
        "summary": {"snapshot_id": summary.get("snapshot_id"), "generated_at": summary.get("generated_at"),
                    "schema_version": summary.get("schema_version"), "sha256": summary_sha256},
        "provenance": summary.get("provenance"),
        "min_points": summary.get("min_points"),
        "coverage": {"points": cov.get("points"), "graded": cov.get("graded"), "not_scored": cov.get("not_scored")},
        "point_set": {"rule": "every graded point (G1 to G4), multi-node deployments left out: the summary headline's point set; "
                              "`latest` marks the newest measurement of each configuration (sweep key and concurrency, ties by "
                              "point id)",
                      "points": len(rows), "multinode_left_out": left_out["multinode"], "superseded": left_out["superseded"]},
        **tables,
        "columns": list(COLUMNS),
        "points": rows,
    }
    if "decisions" in summary:
        doc["decisions"] = summary["decisions"]
    return doc


def problems(doc: dict) -> list[str]:
    """Schema and consistency problems of an overview document; [] when it is sound."""
    import jsonschema
    out = [f"at {'/'.join(map(str, e.path)) or '(root)'}: {e.message[:200]}"
           for e in jsonschema.Draft7Validator(json.loads(SCHEMA.read_text())).iter_errors(doc)]
    if out:
        return out
    if doc["columns"] != list(COLUMNS):
        out.append("columns are not the format's columns")
    sizes = {c: len(doc[t]) for c, t in (("model", "models"), ("workload", "workloads"), ("gpu", "gpus"),
                                         ("topology", "topologies"), ("sweep", "sweeps"))}
    for n, row in enumerate(doc["points"]):
        if len(row) != len(COLUMNS):
            out.append(f"points[{n}] has {len(row)} values, not {len(COLUMNS)}")
            continue
        for c, size in sizes.items():
            if not 0 <= row[COLUMNS.index(c)] < size:
                out.append(f"points[{n}].{c} names no entry of its table")
    if doc["point_set"]["points"] != len(doc["points"]):
        out.append("point_set.points is not the number of points")
    if doc["coverage"]["graded"] is not None and len(doc["points"]) + doc["point_set"]["multinode_left_out"] != doc["coverage"]["graded"]:
        out.append("the points and the multi-node points do not add up to coverage.graded")
    if sum(1 for r in doc["points"] if r[COLUMNS.index("latest")] is False) != doc["point_set"]["superseded"]:
        out.append("point_set.superseded is not the number of points that are not the latest measurement")
    return out


def check_against(doc: dict, summary: dict, summary_sha256: str) -> list[str]:
    """Whether `doc` is `summary`'s overview: the same snapshot and bytes, and the same points (the build is deterministic)."""
    out = []
    if doc["summary"]["sha256"] != summary_sha256:
        out.append("overview.json was built from another summary.json (sha256 differs)")
    if doc["summary"]["snapshot_id"] != summary.get("snapshot_id"):
        out.append("overview.json names another snapshot than summary.json")
    if not out and build(summary, summary_sha256) != doc:
        out.append("overview.json is not the overview of this summary.json")
    return out


def load_summary(path: Path) -> dict:
    return interned.load(path)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--summary", type=Path, default=Path("data/latest/summary.json"))
    b.add_argument("--out", type=Path, default=Path("data/latest/overview.json"))
    c = sub.add_parser("check")
    c.add_argument("overview", type=Path)
    c.add_argument("--summary", type=Path)
    a = ap.parse_args(argv)
    if a.cmd == "build":
        doc = build(load_summary(a.summary), _sha256(a.summary))
        bad = problems(doc)
        if bad:
            print("overview.json would be invalid:\n  " + "\n  ".join(bad), file=sys.stderr)
            return 1
        a.out.parent.mkdir(parents=True, exist_ok=True)
        tmp = a.out.with_suffix(".tmp")
        tmp.write_text(json.dumps(doc, separators=(",", ":"), ensure_ascii=False) + "\n")
        tmp.replace(a.out)
        print(f"{a.out}: {len(doc['points'])} points, {a.out.stat().st_size // 1024} KB")
        return 0
    doc = json.loads(a.overview.read_text())
    bad = problems(doc)
    if not bad and a.summary is not None:
        bad = check_against(doc, load_summary(a.summary), _sha256(a.summary))
    for p in bad:
        print(p, file=sys.stderr)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
