#!/usr/bin/env python3
"""The paired supplement (design COV-9, COV-2, D12): once a release grid's deadline has passed, its prospective anchor units
are scored against the release it judges and against the release before it, each by its own build, catalog and registry.
Each grid is scored once, into <out>/<grid>.json, and nothing else of either release is scored again or changed.

A unit's data is the steward's measurement file, hosted by the steward and pinned by SHA-256 in its attempt record
(schemas/steward-measurement.v1.json). The file is fetched over https and its hash checked; a file that differs from its pin,
that measured another configuration, or that the host refuses (4xx), is not scored. A network failure (no answer, a timeout,
a 5xx) writes nothing, so the grid is scored again the next night. A build that fails on a unit (a refused or timed-out
replay, a catalog without the chip) leaves that unit's side null with the reason, as `<side>_failed`. Each unit is replayed as a closed loop of its recorded requests at its
concurrency, and compared on the client's mean TTFT and mean TPOT, as an InferenceX point is. Its grade is grade.grade's,
with the engine build G4 nightly_or_custom: an attempt records the image digest it ran, which names no release.

    python3 orchestrator/steward/supplement.py score --inputs F --grid ID --release TAG=COMMIT --previous TAG=COMMIT \
        --blis BIN --catalog DIR --registry DIR --previous-blis BIN --previous-catalog DIR --previous-registry DIR \
        --engine-release V --previous-engine-release V --out DIR --work DIR
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import subprocess
import sys
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import jsonschema
import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(HERE.parent / "ingest"))
import blis_commands as bc  # noqa: E402
import configiq_score as cqs  # noqa: E402
import grade as gr  # noqa: E402
import inferencex_client as ix  # noqa: E402
import result  # noqa: E402
import settings as st  # noqa: E402
import support as sp  # noqa: E402

SCHEMA = json.loads((REPO / "schemas" / "steward-measurement.v1.json").read_text())
SEED = 42
# A unit's file is fetched again on later nights for this many days after its grid's deadline; after that a file that still
# cannot be fetched is not scored, as a 4xx is, so a host that stays down cannot hold a release grid without its judgment.
RETRY_DAYS = 7


class Retry(RuntimeError):
    """A network failure fetching a unit's file: within RETRY_DAYS of the deadline, the grid is left for the next night."""


def retrying(deadline: str, now: datetime | None = None) -> bool:
    """Whether a host failure on a grid with this deadline is retried on a later night: until RETRY_DAYS after it."""
    return (now or datetime.now(timezone.utc)) < datetime.fromisoformat(deadline.replace("Z", "+00:00")) + timedelta(days=RETRY_DAYS)


def fetch(url: str, sha256: str, fetcher=None) -> dict:
    """The steward's measurement file at url, refused unless it is an https URL, the host serves it, and it hashes to its pin
    and meets the schema; Retry on a network failure, in the request or the read."""
    if not url.startswith("https://"):
        raise ValueError(f"{url} is not an https URL")
    try:
        raw = fetcher(url) if fetcher else urllib.request.urlopen(url, timeout=60).read()
    except urllib.error.HTTPError as e:
        if e.code < 500:
            raise ValueError(f"{url}: HTTP {e.code}") from e
        raise Retry(f"{url}: HTTP {e.code}") from e
    except (OSError, http.client.HTTPException) as e:  # a refused, dropped, reset or timed-out connection, or a cut-short body
        raise Retry(f"{url}: {type(e).__name__}: {e}") from e
    got = hashlib.sha256(raw).hexdigest()
    if got != sha256:
        raise ValueError(f"{url} hashes to {got}, not to its pin {sha256}")
    doc = json.loads(raw)
    jsonschema.validate(doc, SCHEMA)
    return doc


def scenario(config: dict, chip: str, engine: str, packaging: dict, context: int | None) -> str:
    """The scenario and deployment of one configuration: the catalog model on the chip at the layout, nothing else stated."""
    gpus = config["tp"] * config["pp"] * config["dp"]
    per_node = packaging.get("gpus_per_node") or cqs.ASSUMED_GPUS_PER_NODE
    cluster = {"hardware": chip, "nodes": max(1, -(-gpus // per_node))}
    if not packaging.get("gpus_per_node"):
        cluster["gpus_per_node"] = per_node
    eng = {"max_model_len": context} if context else {}
    name = "steward"
    s = {"kind": "Scenario", "name": name, "engine": {"kind": engine}, "model": config["model"],
         "coefficients": list(st.COEFFICIENTS), "cluster": cluster}
    d = {"kind": "Deployment", "name": name, "pools": [{"role": "colocated", "nodes": cluster["nodes"], "engine": eng, "parallel": {
        "tp": config["tp"], "pp": config["pp"], "dp": config["dp"], "enable_expert_parallel": config["expert_parallel"]}}]}
    return yaml.safe_dump(s, sort_keys=False) + "---\n" + yaml.safe_dump(d, sort_keys=False)


def simulate(unit: dict, data: dict, chip: str, engine: str, build: dict, work: Path) -> dict:
    """One unit scored by one build: its grade, predicted means and signed percentage errors. A failed build raises."""
    c = unit["configuration"]
    ins, outs = [r["input_tokens"] for r in data["requests"]], [r["output_tokens"] for r in data["requests"]]
    d = work / build["tag"] / unit["unit_id"]
    d.mkdir(parents=True, exist_ok=True)
    cat = sp.Catalog(blis=build["blis"], root=Path(build["catalog"]))
    (d / "steward.yaml").write_text(scenario(c, chip, engine, cat.packaging(chip), cqs.catalog_context(build["catalog"], c["model"])))
    replay = ix.main_phase(ins, outs, c["concurrency"])
    header, rows_csv = ix.write_trace(replay, d)
    argv = ix.replay_argv(build["blis"], "steward.yaml", d, header, rows_csv, replay.sessions, replay.pool, SEED)
    argv += ["--catalog", build["catalog"], "--registry", build["registry"]]
    doc, _, _ = result.run(argv, blis=build["blis"], cwd=str(d), timeout=3600)
    pred = ix.summarize(result.rows(doc), ins, outs)
    subs = result.coefficient_substitutions(doc)
    g = gr.grade(engine_version=build["engine_release"], substitutions=[s for s in subs if s["kind"] in gr.G2_KINDS] + gr.unchecked(),
                 release=gr.Release(version=None, nightly_or_custom=True, why="the attempt records an image digest, which names no release"))
    meas = {"ttft": data["ttft_mean_ms"], "tpot": data["tpot_mean_ms"]}
    p = {"ttft": pred["mean_ttft_us"] / 1000, "tpot": pred["mean_tpot_us"] / 1000 if pred["mean_tpot_us"] is not None else None}
    return {"grade": g.grade, "predicted_ms": p, "measured_ms": meas,
            "error_pct": {m: None if p[m] is None else round((p[m] - meas[m]) / meas[m] * 100, 4) for m in meas}}


def score_units(units: list[dict], chip: str, engine: str, sides: dict[str, dict], work: Path, fetcher=None, sim=simulate,
                retry: bool = True) -> list[dict]:
    """Every unit scored by each named build. A unit whose file differs from its pin or measured another configuration is
    not scored, as is one whose host fails when retry is False (with it True, Retry), and a build that fails on it leaves its
    side null with `<side>_failed`."""
    out = []
    for u in units:
        row = {k: u[k] for k in ("unit_id", "role_key", "configuration")}
        try:
            data = fetch(u["url"], u["sha256"], fetcher)
            if data["configuration"] != u["configuration"]:
                raise ValueError("the file measured another configuration than its attempt's")
        except (OSError, ValueError, jsonschema.ValidationError, Retry) as e:
            if isinstance(e, Retry) and retry:
                raise
            row["not_scored"] = str(e).splitlines()[0][:300]
            out.append(row)
            continue
        for side, build in sides.items():
            try:
                s = sim(u, data, chip, engine, build, work)
            except (bc.CommandError, subprocess.TimeoutExpired, result.ResultError, ValueError, OSError) as e:
                s = {"failed": str(e).splitlines()[0][:300] if str(e) else type(e).__name__}
            row[side] = None if "failed" in s else s
            if "failed" in s:
                row[f"{side}_failed"] = s["failed"]
        out.append(row)
    return out


def score_grid(grid: dict, chip: str, engine: str, release: dict, previous: dict, work: Path, fetcher=None, sim=simulate,
               now: datetime | None = None) -> dict:
    """The supplement of one closed release grid: every prospective anchor unit scored by the release it judges and by the
    release before it. A host failure is retried on later nights until RETRY_DAYS after the deadline."""
    if not grid["closed"]:
        raise ValueError(f"grid {grid['grid']}: its deadline has not passed; the supplement scores it after (COV-9)")
    if release["tag"] != grid["judges"]:
        raise ValueError(f"grid {grid['grid']} judges {grid['judges']}, not {release['tag']}")
    units = score_units(grid["units"], chip, engine, {"release": release, "previous": previous}, work, fetcher, sim,
                        retrying(grid["deadline"], now))
    side = lambda b: {k: b[k] for k in ("tag", "commit")}  # noqa: E731
    return {"format": 1, "grid": grid["grid"], "chip": chip, "engine": engine, "release": side(release), "previous": side(previous),
            "units": units, "missing": grid["missing"]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    for f in ("inputs", "grid", "release", "previous", "blis", "catalog", "registry", "previous-blis", "previous-catalog",
              "previous-registry", "engine-release", "previous-engine-release", "out", "work"):
        s.add_argument(f"--{f}", required=True)
    a = ap.parse_args(argv)
    inputs = json.loads(Path(a.inputs).read_text())
    hit = [(c, g) for c in inputs["chips"] for g in c["release_grids"] if g["grid"] == a.grid]
    if len(hit) != 1:
        raise SystemExit(f"the support inputs hold no release grid {a.grid}")
    c, g = hit[0]
    out = Path(a.out) / f"{a.grid}.json"
    if out.exists():
        raise SystemExit(f"{out} exists: a release grid is scored once (COV-9)")
    build = lambda tc, blis, cat, reg, eng: dict(zip(("tag", "commit"), tc.split("=", 1)), blis=blis, catalog=cat, registry=reg,  # noqa: E731
                                              engine_release=eng)
    try:
        doc = score_grid(g, c["chip"], c["engine"], build(a.release, a.blis, a.catalog, a.registry, a.engine_release),
                         build(a.previous, a.previous_blis, a.previous_catalog, a.previous_registry, a.previous_engine_release), Path(a.work))
    except Retry as e:
        raise SystemExit(f"grid {a.grid}: {e}; nothing is written, so the next night scores it again")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
