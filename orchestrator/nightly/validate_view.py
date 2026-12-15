#!/usr/bin/env python3
"""Refuse a published view the dashboard must not serve: the checks the publish job runs on a night's data, in one place.

    validate_view.py VIEW [--dumps-from DIR]

VIEW is a data directory as the site reads it (index.json, latest/, snapshots/). The checks, any of which refuses it:
  * index.json and latest/summary.json are well-formed JSON (a truncated upload);
  * latest/summary.json passes validate_summary_v2.py;
  * COV-7: the summary publishes its coverage and is schema v3 or v5, and latest/backlog.json is the backlog of that summary;
  * the summary is not experimental (design 11.7, X8);
  * with --dumps-from, every database-dump snapshot under DIR/snapshots is byte-identical in VIEW (a night never touches
    one, so its absence or change means a bad night). `promote` compares against the store's current view (discussion
    #207, 4.2 item 8); git holds no snapshots (issue #214), so the publish job runs without it.
Exits 1 and names every problem, never a silent pass.
"""
from __future__ import annotations

import argparse
import filecmp
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent
COVERAGE_KEYS = ("points", "graded", "by_engine", "by_engine_release", "by_chip", "by_grade")


def _load(path: Path):
    try:
        return json.loads(path.read_text()), None
    except (OSError, ValueError) as e:
        return None, f"{path.name} is missing or unreadable ({e})"


def schema_problems(summary: Path) -> list[str]:
    r = subprocess.run([sys.executable, str(REPO / "orchestrator" / "validate_summary_v2.py"), str(summary)],
                       capture_output=True, text=True)
    sys.stderr.write(r.stdout + r.stderr)
    return [] if r.returncode == 0 else [f"latest/summary.json fails validate_summary_v2.py (exit {r.returncode})"]


def same_file(a: Path, b: Path) -> bool:
    return filecmp.cmp(a, b, shallow=False)


def same_tree(a: Path, b: Path) -> bool:
    if not b.is_dir():
        return False
    c = filecmp.dircmp(a, b, ignore=[])
    if c.left_only or c.right_only or c.funny_files or c.common_funny:
        return False
    if filecmp.cmpfiles(a, b, c.common_files, shallow=False)[1:] != ([], []):
        return False
    return all(same_tree(a / d, b / d) for d in c.common_dirs)


def dump_problems(view: Path, dumps_from: Path) -> list[str]:
    snaps = dumps_from / "snapshots"
    names = sorted(p.name for p in snaps.iterdir() if p.is_dir()) if snaps.is_dir() else []
    return [f"dump snapshot {n} is missing or changed" for n in names
            if "_ix-api-" not in n and not same_tree(snaps / n, view / "snapshots" / n)]


def problems(view: Path, dumps_from: Path | None = None) -> list[str]:
    out = []
    _, err = _load(view / "index.json")
    out += [err] if err else []
    s, err = _load(view / "latest" / "summary.json")
    if err:
        return out + [err]
    out += schema_problems(view / "latest" / "summary.json")
    missing = [k for k in COVERAGE_KEYS if k not in (s.get("coverage") or {})]
    if s.get("schema_version") not in (3, 5, 6, 7, 8) or missing:
        out.append(f"the summary publishes no coverage {missing or ''} (schema_version {s.get('schema_version')}) (COV-7)")
    b, err = _load(view / "latest" / "backlog.json")
    if err:
        out.append(f"latest/{err} (COV-7)")
    elif b.get("kind") != "Backlog" or b.get("snapshot_id") != s.get("snapshot_id") or not isinstance(b.get("engines"), dict):
        out.append("latest/backlog.json is not the backlog of the published summary (COV-7)")
    if (s.get("provenance") or {}).get("experimental") is not False:
        out.append("the summary is experimental (an overlay, an experiment flag, or a build or data not exactly pinned); "
                   "it is never published as BLIS's accuracy (design 11.7, X8)")
    if dumps_from is not None:
        out += dump_problems(view, dumps_from)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("view", type=Path)
    ap.add_argument("--dumps-from", type=Path, help="a data directory whose dump snapshots VIEW must hold byte for byte")
    args = ap.parse_args(argv)
    found = problems(args.view, args.dumps_from)
    for p in found:
        print(f"FATAL: {p}; refusing to publish")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
