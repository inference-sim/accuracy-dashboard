"""sglang-nightly: pull the consolidated metrics of every SGLang nightly run newer than the ledger's pins (issue #237).

  pull(store, freeze, token)   list the runs of sgl-project/sglang's "Nightly Test (Nvidia)" workflow created on or after
                               the freeze day, keep those GitHub numbered after every pinned run, and download each one's
                               consolidated-metrics-* artifact into STORE/prospective/sglang-nightly/ (a run already pulled
                               is not fetched again). Also reads, once, the creation day of the newest pinned run: the
                               freeze date the card shows (freeze.with_run_day).
  points(docs, freeze, ...)    one point per (artifact, result, benchmark), with the reasons it cannot be scored.

A row of the consolidated metrics is one `bench_one_batch_server` measurement: batch_size requests of input_len tokens sent
at once, each generating output_len tokens. TTFT is its ttft_ms and TPOT (latency_ms - ttft_ms) / (output_len - 1).

Every recent artifact records an empty server_args list, so no row says how its server was launched, and each point is G5
value_not_recorded until the nightly records them (the harness is otherwise ready: a row that records them is refused only
because scoring an SGLang launch from a consolidated-metrics row is not wired yet, engine_unsupported, named).

The values are the upstream's: rows stay in the store, never in this repository.
"""
from __future__ import annotations

import hashlib
import io
import json
import re
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "ingest"))
import freeze as fz  # noqa: E402

REPO = "sgl-project/sglang"
WORKFLOW = 206785642           # .github/workflows/nightly-test-nvidia.yml, "Nightly Test (Nvidia)"
ARTIFACT_PREFIX = "consolidated-metrics-"
SOURCE = fz.SGLANG_NIGHTLY
API = "https://api.github.com"
_GPU_CONFIG = re.compile(r"^(\d+)-gpu-([a-z0-9]+)$")


class PullError(RuntimeError):
    pass


def _canonical(v) -> str:
    return json.dumps(v, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _get(get_json, path: str) -> dict:
    return get_json(API + path)


def run_day(get_json, run_id: int) -> str:
    """The UTC day GitHub created a workflow run."""
    doc = _get(get_json, f"/repos/{REPO}/actions/runs/{run_id}")
    day = str(doc.get("created_at") or "")[:10]
    if not re.match(r"^\d{4}-\d{2}-\d{2}$", day):
        raise PullError(f"run {run_id}: no created_at")
    return day


def new_runs(get_json, freeze: fz.Freeze) -> list[dict]:
    """The completed runs of the nightly workflow created on or after the freeze day that are prospective."""
    out, page = [], 1
    while True:
        doc = _get(get_json, f"/repos/{REPO}/actions/workflows/{WORKFLOW}/runs?created=%3E%3D{freeze.date}"
                             f"&status=completed&per_page=100&page={page}")
        runs = doc.get("workflow_runs") or []
        out += [{"id": int(r["id"]), "created_at": r.get("created_at"), "head_sha": r.get("head_sha"),
                 "attempt": r.get("run_attempt")} for r in runs if freeze.run_is_prospective(r["id"])]
        if len(runs) < 100:
            break
        page += 1
    return sorted(out, key=lambda r: r["id"])


def _store(store: Path) -> Path:
    return Path(store) / "prospective" / SOURCE


def load_index(store: Path) -> dict:
    p = _store(store) / "index.json"
    return json.loads(p.read_text()) if p.is_file() else {"freeze_day": None, "artifacts": {}}


def _save_index(store: Path, idx: dict) -> None:
    p = _store(store) / "index.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(idx, indent=1, sort_keys=True) + "\n")
    tmp.replace(p)


def extract(zip_bytes: bytes) -> list[tuple[str, bytes]]:
    """The JSON members of a consolidated-metrics zip, by name."""
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as z:
        return [(n, z.read(n)) for n in sorted(z.namelist()) if n.endswith(".json") and "/" not in n.strip("/")]


def pull(store: Path, freeze: fz.Freeze, get_json, gh) -> tuple[fz.Freeze, dict]:
    """One night's pull. get_json(url) -> dict reads the GitHub API; gh is an artifacts.GitHubArtifacts for REPO (its
    list and download). Returns the freeze, completed with its day, and what the pull did."""
    idx = load_index(store)
    if freeze.date is None:
        idx["freeze_day"] = idx.get("freeze_day") or run_day(get_json, max(freeze.pinned_runs))
        freeze = fz.with_run_day(freeze, idx["freeze_day"])
    runs, fetched = new_runs(get_json, freeze), 0
    d = _store(store) / "runs"
    for r in runs:
        for art in gh.list(r["id"]):
            if not art.name.startswith(ARTIFACT_PREFIX) or art.expired or str(art.id) in idx["artifacts"]:
                continue
            members = extract(gh.download(art))
            if len(members) != 1:
                raise PullError(f"run {r['id']}: artifact {art.name} holds {len(members)} JSON files, expected one")
            name, data = members[0]
            out = d / f"{r['id']}-{art.id}.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(data)
            idx["artifacts"][str(art.id)] = {"run_id": r["id"], "name": art.name, "created_at": art.created_at,
                                             "file": str(out.relative_to(_store(store))),
                                             "sha256": hashlib.sha256(data).hexdigest()}
            fetched += 1
    _save_index(store, idx)
    return freeze, {"runs": len(runs), "artifacts_fetched": fetched, "artifacts": len(idx["artifacts"])}


def stored_docs(store: Path) -> list[tuple[str, dict]]:
    """(artifact id, parsed document) of every artifact the store holds."""
    root, out = _store(store), []
    for aid, a in sorted(load_index(store)["artifacts"].items()):
        out.append((aid, json.loads((root / a["file"]).read_text())))
    return out


# ------------------------------------------------------------------ points

def hardware_of(gpu_config: str) -> tuple[int | None, str | None]:
    m = _GPU_CONFIG.match(str(gpu_config or "").strip().lower())
    return (int(m.group(1)), m.group(2)) if m else (None, None)


def _benchmarks(res: dict) -> list[dict]:
    if res.get("benchmarks"):
        return list(res["benchmarks"])
    out = []
    for grp in (res.get("benchmarks_by_io_len") or {}).values():
        for b in grp.get("benchmarks") or []:
            out.append({"input_len": grp.get("input_len"), "output_len": grp.get("output_len"), **b})
    return out


def points(docs: list[tuple[str, dict]], freeze: fz.Freeze, known_hardware=None) -> list[dict]:
    """One point per benchmark row of every prospective artifact. known_hardware, when given, is the set of chips the
    catalog models; a row on another is refused not_in_catalog."""
    out = []
    for aid, doc in docs:
        rid = doc.get("run_id")
        if rid is None or not freeze.run_is_prospective(rid):
            continue
        for res in doc.get("results") or []:
            gpus, hw = hardware_of(res.get("gpu_config"))
            model = "".join(str(res.get("model") or "").split())
            server_args = res.get("server_args") or []
            base = []
            if hw is None:
                base.append(f"value_not_recorded:hardware: gpu_config {res.get('gpu_config')!r} names no chip")
            elif known_hardware is not None and hw not in known_hardware:
                base.append(f"hardware_no_coefficients:{hw}")
            if not server_args:
                base.append("value_not_recorded:launch: the consolidated metrics record no server_args")
            else:
                base.append("engine_unsupported:SGLang launch from consolidated metrics is not wired yet")
            for b in _benchmarks(res):
                isl, osl, bs = b.get("input_len"), b.get("output_len"), b.get("batch_size")
                ttft, lat = b.get("ttft_ms"), b.get("latency_ms")
                reasons = list(base)
                tpot = None
                if not isinstance(ttft, (int, float)) or not isinstance(lat, (int, float)) or not isinstance(osl, int):
                    reasons.append("value_not_recorded:measured: the row records no ttft_ms or latency_ms")
                elif osl > 1:
                    tpot = (lat - ttft) / (osl - 1) * 1e3
                ident = {"source": SOURCE, "run_id": str(rid), "artifact": aid, "commit": doc.get("commit_sha"),
                         "model": model, "gpu_config": res.get("gpu_config"), "partition": res.get("partition"),
                         "variant": res.get("variant"), "server_args_sha256": hashlib.sha256(
                             _canonical(server_args).encode()).hexdigest(),
                         "batch_size": bs, "input_len": isl, "output_len": osl}
                out.append({"source": SOURCE, "split": "prospective", "disclaimer": fz.DISCLAIMER, "identity": ident,
                            "point_id": hashlib.sha256(_canonical(ident).encode()).hexdigest(),
                            "recorded": {"date": doc.get("run_date"), "measured_date": str(doc.get("run_date") or "")[:10],
                                         "branch": doc.get("branch")},
                            "measured": {"ttft_us": ttft * 1e3 if isinstance(ttft, (int, float)) else None, "tpot_us": tpot},
                            "config": {"model": model, "hardware": hw, "gpus": gpus, "isl": isl, "osl": osl,
                                       "concurrency": bs, "variant": res.get("variant")},
                            "reasons": sorted(set(reasons))})
    out.sort(key=lambda p: p["point_id"])
    return out

