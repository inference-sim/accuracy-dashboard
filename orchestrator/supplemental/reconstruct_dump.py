#!/usr/bin/env python3
"""Reconstruct the launch of each single-node vLLM (gpt-oss-120b, Llama-3.3-70B) or SGLang (DeepSeek-R1) unit whose server log the
database dump does not hold, from the InferenceX benchmark script of its day (plan DA-L22-1; design D10: a value no record holds
is a named substitution). The units are ordinary points of the night's run and of summary.json, each naming the reconstruction; they
are not the separate reconstructed-recipe class of ingest/supplemental.py (docs/m3/classes/README.md). The text below describes the
vLLM path; SGLang's (`reconstruct_sglang_unit`) runs the same script with `python3 -m sglang.launch_server` recorded.

The probe (`dump_extract.py probe`) lists the units and, for each, the kept record's model, chip, precision, concurrency,
lengths and parallelism. The GitHub run of those units is gone (every lookup answers 404), so the commit is not recorded; it is
the last commit of the unit's measured day. At that commit:

  image, model   the master config entry of the unit's model, precision, chip and framework (`.github/configs/*-master.yaml`)
  script         benchmarks/{gptoss_fp4,70b_<precision>}_<chip>_{docker,slurm}.sh (not the TensorRT-LLM scripts), or
                 benchmarks/single_node/gptoss_fp4_<chip>.sh in the later layout
  launch         the script run by reconstruct.run_script with the workflow's environment (MODEL, TP, CONC, MAX_MODEL_LEN, ...)

Every unit ends in one status: ok (a launch was recorded), no_master_entry, no_script, several_scripts_differ (two candidate scripts
that launch differently), or vllm_never_started. `validate` runs the same reconstruction for the gpt-oss units whose log the dump
holds and compares each argument the log records as passed.

    INFERENCEX_GIT=<clone> MATCHED_PULL=/nonexistent reconstruct_dump.py run --units recoverable.jsonl --out DIR [--limit N]
    INFERENCEX_GIT=<clone> MATCHED_PULL=/nonexistent reconstruct_dump.py validate --facets state/dump/facets.json \
        --fidelity state/dump/fidelity.jsonl --out DIR
"""
import argparse
import collections
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reconstruct as rc  # noqa: E402

MODELS = {"gptoss120b": ("gptoss", "openai/gpt-oss-120b"), "llama70b": ("70b", None)}
SGLANG_MODELS = {"dsr1": ("dsr1", "deepseek-ai/DeepSeek-R1-0528")}
TRT = re.compile(r"trt|dynamo|atom")


def commit_for(date: str) -> str:
    return rc.commit_at(date, True)


def blob(commit: str, path: str) -> str | None:
    try:
        return rc.git("show", f"{commit}:{path}")
    except subprocess.CalledProcessError:
        return None


def master_entry(commit: str, prefix: str, precision: str, chip: str, framework: str = "vllm") -> dict | None:
    """The vLLM entry of the master config for (model prefix, precision, chip): its image, model and runner."""
    text = (blob(commit, ".github/configs/nvidia-master.yaml") or "") + "\n" + (blob(commit, ".github/configs/amd-master.yaml") or "")
    for m in re.finditer(r"^([a-z0-9]+)-([a-z0-9]+)-([a-z0-9]+)(?:-([a-z0-9]+))?:\s*\n((?:[ \t#].*\n|\n)*)", text, re.M):
        name_prefix, prec, hw, fw, body = m.groups()
        if name_prefix != prefix or prec != precision or hw != chip or (fw or "vllm") != framework or f"framework: {framework}" not in body:
            continue
        g = lambda k: (re.search(rf"^  {k}:\s*(\S+)", body, re.M) or [None, None])[1]  # noqa: E731
        return {"image": (g("image") or "").replace("#", "/"), "model": g("model"), "entry": m.group(0).split(":")[0]}
    return None


def template_entry(commit: str, prefix: str, precision: str, chip: str, framework: str = "vllm") -> dict | None:
    """Before the master config (2025-10), the image and model are in the model's workflow template, job bmk-<chip>-<precision>."""
    text = blob(commit, f".github/workflows/{prefix}-tmpl.yml")
    for b in re.split(r"\n  (?=bmk-)", text or ""):
        m = re.match(r"(bmk-[a-z0-9-]+):", b)
        # gpt-oss runs one precision, so its jobs are bmk-<chip>; the other models' are bmk-<chip>-<precision>
        if m and m.group(1) in (f"bmk-{chip}-{precision}", f"bmk-{chip}" if prefix == "gptoss" else None):
            g = lambda k: (re.search(rf"\n\s+{k}: '?([^'\n]+)'?", b) or [None, None])[1]  # noqa: E731
            fw = g("framework")
            if fw and fw != framework:
                continue
            return {"image": g("image"), "model": g("model"), "entry": m.group(1), "template": True}
    return None


def candidates(commit: str, prefix: str, precision: str, chip: str) -> list[str]:  # noqa: C901
    stems = [f"benchmarks/{prefix if prefix != '70b' else '70b'}_{precision}_{chip}_docker.sh",
             f"benchmarks/{prefix if prefix != '70b' else '70b'}_{precision}_{chip}_slurm.sh",
             f"benchmarks/single_node/{prefix}_{precision}_{chip}.sh"]
    return [s for s in stems if blob(commit, s) is not None and not TRT.search(os.path.basename(s))]


def reconstruct_unit(u: dict, commit: str | None = None) -> dict:
    """The launch of one unit at `commit`, the run's own head commit when the dump records it (workflow_runs.head_sha), else the
    last commit of the unit's measured day. `commit_source` says which."""
    prefix, default_model = MODELS[u["model"]]
    source = "run_head_sha" if commit else "measured_day"
    commit = commit or commit_for(u["measured_date"])
    out = {"unit_id": u["unit_id"], "commit": commit, "commit_source": source, "date": u["measured_date"], "model": u["model"], "hardware": u["hardware"],
           "precision": u["precision"]}
    entry = master_entry(commit, prefix, u["precision"], u["hardware"]) or template_entry(commit, prefix, u["precision"], u["hardware"])
    if entry is None:
        return {**out, "status": "no_master_entry"}
    out["image"], out["entry"], out["from_template"] = entry["image"], entry["entry"], bool(entry.get("template"))
    scripts = candidates(commit, prefix, u["precision"], u["hardware"])
    if not scripts:
        return {**out, "status": "no_script"}
    isl, osl = int(u["isl"]), int(u["osl"])
    env = {"MODEL": entry["model"] or default_model or "", "TP": int(u["decode_tp"]), "CONC": int(u["conc"]), "ISL": isl, "OSL": osl,
           "MAX_MODEL_LEN": (2048 if (isl, osl) == (1024, 1024) else 9216) if entry.get("template") else isl + osl + 200, "RANDOM_RANGE_RATIO": "0.8", "RESULT_FILENAME": "x", "PORT": "8888",
           "PORT_OFFSET": "0", "SLURM_JOB_ID": "1", "SLURMD_NODENAME": "n"}
    got = [(s, rc.run_script(commit, s, env)) for s in scripts]
    ok = [(s, g) for s, g in got if "error" not in g]
    if not ok:
        return {**out, "status": "vllm_never_started", "scripts": scripts}
    args = [rc.normalise(rc.final_args(g)) for _, g in ok]
    if any(a != args[0] for a in args):
        return {**out, "status": "several_scripts_differ", "scripts": [s for s, _ in ok]}
    return {**out, "status": "ok", "script": ok[0][0], "args": args[0], "env": ok[0][1]["env"], "config_yaml": ok[0][1]["config_yaml"]}


VALIDATION = {"gptoss120b": "validated against the logs of the same model that the dump holds (2026-02 to 2026-05, a later layout of the scripts)",
              "llama70b": "not validated: no log of this model survives to compare with"}
SUBSTITUTION = ("recipe reconstructed from the InferenceX benchmark script {script} at commit {commit} ({commit_source}) with the workflow's "
                "environment (image {image}, max-model-len {mml}); the run's server log is not in the database dump; {validation}")


def supplemental_unit(rec: dict, isl: int, osl: int) -> dict:
    """A reconstruction (status ok) as the unit dict ingest/supplemental.entry_for reads: the launch in the srt launch-config
    form settings.read_launch_config reads, the image, the commit and script, and the substitution the point names."""
    import supplement as sup
    args = rec["args"]
    env = dict(rec.get("env") or {})
    launch = {"roles": {"aggregated": {"args": sup.launch_flags(args, rec), "env": env}}, "model": {"path": args["model"]},
              "resources": {"gpus_per_node": 8}}
    return {"launch": launch, "commit": rec["commit"], "script": rec["script"], "image": rec["image"],
            "alternative_scripts": [], "defaults_stated": ["pipeline-parallel-size=1", "data-parallel-size=1"],
            "runner_env_omitted": sup.OMITTED_RUNNER_ENV.get(rec["hardware"], []),
            "substitution": SUBSTITUTION.format(script=rec["script"], commit=rec["commit"][:12], commit_source=rec["commit_source"],
                                                image=rec["image"], mml=args.get("max_model_len"), validation=VALIDATION[rec["model"]])}


def sglang_command(rec: dict) -> str:
    """The launch of a recorded SGLang run as the text sglang_settings.read_launch_command reads: an `export` line per
    environment variable the script set, then the command."""
    import shlex
    lines = [f"export {k}={shlex.quote(str(v))}" for k, v in sorted((rec.get("env") or {}).items()) if k != "PYTHONNOUSERSITE"]
    env_prefix = "PYTHONNOUSERSITE=1 " if "PYTHONNOUSERSITE" in (rec.get("env") or {}) else ""
    return "\n".join(lines + [env_prefix + "python3 " + " ".join(shlex.quote(a) for a in rec["argv"])])


def reconstruct_sglang_unit(u: dict, commit: str | None = None) -> dict:
    """The launch of one single-node SGLang unit at `commit` (the run's head commit, else the measured day's last), by running its
    benchmark script with `python3 -m sglang.launch_server` recorded. The workflow's EP_SIZE and DP_ATTENTION come from the
    row's decode parallelism."""
    prefix, default_model = SGLANG_MODELS[u["model"]]
    source = "run_head_sha" if commit else "measured_day"
    commit = commit or commit_for(u["measured_date"])
    out = {"unit_id": u["unit_id"], "commit": commit, "commit_source": source, "model": u["model"], "hardware": u["hardware"],
           "precision": u["precision"], "engine": "sglang"}
    entry = master_entry(commit, prefix, u["precision"], u["hardware"], "sglang") or template_entry(
        commit, prefix, u["precision"], u["hardware"], "sglang")
    if entry is None:
        return {**out, "status": "no_master_entry"}
    out["image"], out["entry"], out["from_template"] = entry["image"], entry["entry"], bool(entry.get("template"))
    scripts = candidates(commit, prefix, u["precision"], u["hardware"])
    if not scripts:
        return {**out, "status": "no_script"}
    isl, osl = int(u["isl"]), int(u["osl"])
    ep = int(u.get("decode_ep") or 1)
    env = {"MODEL": entry["model"] or default_model, "TP": int(u["decode_tp"]), "CONC": int(u["conc"]), "ISL": isl, "OSL": osl,
           "MAX_MODEL_LEN": (2048 if (isl, osl) == (1024, 1024) else 9216) if entry.get("template") else isl + osl + 200,
           "EP_SIZE": ep, "DP_ATTENTION": "true" if u.get("decode_dp_attention") in ("t", True, "true") else "false",
           "RANDOM_RANGE_RATIO": "0.8", "RESULT_FILENAME": "x", "PORT": "8888", "PORT_OFFSET": "0", "SLURM_JOB_ID": "1",
           "SLURMD_NODENAME": "n"}
    got = [(s_, rc.run_script(commit, s_, env, engine="sglang")) for s_ in scripts]
    ok = [(s_, g) for s_, g in got if "error" not in g]
    if not ok:
        return {**out, "status": "sglang_never_started", "scripts": scripts}
    cmds = [sglang_command(g) for _, g in ok]
    if any(c != cmds[0] for c in cmds):
        return {**out, "status": "several_scripts_differ", "scripts": [s_ for s_, _ in ok]}
    return {**out, "status": "ok", "script": ok[0][0], "env": ok[0][1]["env"], "argv": ok[0][1]["argv"], "command": cmds[0]}


SGLANG_VALIDATION = "not validated: no server log of this model on SGLang from the same period survives to compare with"
SGLANG_SUBSTITUTION = ("launch rebuilt from the InferenceX benchmark script {script} at commit {commit} ({commit_source}) with the "
                       "workflow's environment (image {image}, max-model-len {mml}, EP_SIZE {ep}); the run's server log is not in "
                       "the database dump, so the values SGLang resolved for fields the script leaves unset are not recorded; "
                       "{validation}")


def run(a) -> int:
    rows = [json.loads(x) for x in Path(a.units).read_text().splitlines() if x.strip()]
    units = [r for r in rows if r["detail"] == "dump_server_log_absent" and r["framework"] == "vllm" and r["model"] in MODELS
             and r["disagg"] == "f" and r["is_multinode"] == "f" and r["spec_method"] == "none"]
    units = units[:a.limit] if a.limit else units
    with ThreadPoolExecutor(a.workers) as pool:
        res = list(pool.map(reconstruct_unit, units))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "reconstructed.jsonl").write_text("".join(json.dumps(r, sort_keys=True, default=str) + "\n" for r in res))
    c = collections.Counter((r["model"], r["hardware"], r["status"]) for r in res)
    for k, v in sorted(c.items()):
        print(v, k)
    print(len(res), "units;", collections.Counter(r["status"] for r in res))
    return 0


IGNORED = {"host", "port", "model", "model_tag", "api_server_count", "served_model_name"}
ALIAS = {"cuda_graph_sizes": "max_cudagraph_capture_size"}


# vLLM prints only non-default values, so a reconstructed value equal to the default is absent from the log
DEFAULTS = {"gpu_memory_utilization": 0.9, "tensor_parallel_size": 1, "compilation_config.pass_config.eliminate_noops": True}


def comparable(args: dict) -> dict:
    """Scalar arguments by name; a dict-valued argument (compilation_config) is flattened by dotted name."""
    out = {}
    for k, v in args.items():
        k = ALIAS.get(k, k)
        if k in IGNORED:
            continue
        if isinstance(v, str) and re.fullmatch(r"-?\d+(\.\d+)?", v):
            v = float(v) if "." in v else int(v)
        if isinstance(v, str) and v[:1] in ("{", "["):
            try:
                v = json.loads(v)
            except ValueError:
                pass
        if isinstance(v, dict):
            def walk(prefix, d):
                for kk, vv in d.items():
                    if isinstance(vv, dict):
                        walk(f"{prefix}.{kk}", vv)
                    else:
                        out[f"{prefix}.{kk}"] = vv
            walk(k, v)
        else:
            out[k] = v
    return out


def compare_args(args: dict, recorded: dict) -> dict:
    """The arguments of a reconstruction and of a log's passed arguments that differ, by name (reconstructed, recorded)."""
    got, rec = comparable(args), comparable(recorded)
    for k, dv in DEFAULTS.items():
        if got.get(k) == dv and k not in rec:
            got.pop(k)
    return {k: (got.get(k), rec.get(k)) for k in sorted(set(got) | set(rec))
            if got.get(k) != rec.get(k) and not (k not in got and k.startswith("compilation_config."))}


def validate(a) -> int:
    """Reconstruct the gpt-oss units whose server log the dump holds, as a no-log unit is reconstructed, and compare each
    argument the log records as passed. Equal: every passed argument the log records is the reconstruction's, and the
    reconstruction states nothing the log lacks (vLLM prints only non-default arguments, so a reconstructed default is
    not a difference)."""
    facets = json.loads(Path(a.facets).read_text())
    units = []
    recorded = {}
    for line in Path(a.fidelity).read_text().splitlines():
        r = json.loads(line)
        f = facets.get(r["point_id"])
        if not f or f["model"] != "gpt-oss-120b" or f["framework"] != "vllm" or f["serving"] != "aggregated":
            continue
        isl, osl = f["workload"].split(":")
        units.append({"unit_id": r["point_id"], "model": "gptoss120b", "hardware": f["gpu"], "precision": f["precision"],
                      "measured_date": f["identity"]["measured_date"], "isl": isl, "osl": osl, "conc": f["identity"]["conc"],
                      "decode_tp": f["parallelism"]["tp"]})
        recorded[r["point_id"]] = {x["arg"]: x["measured"] for x in r["args"] if x["source"] == "args"}
    with ThreadPoolExecutor(a.workers) as pool:
        res = list(pool.map(reconstruct_unit, units))
    # vLLM prints only non-default values, so a reconstructed value equal to the default is absent from the log
    rows, argdiff = [], collections.Counter()
    for r in res:
        row = {"unit_id": r["unit_id"], "date": r["date"], "hardware": r["hardware"], "status": r["status"]}
        if r["status"] == "ok":
            diffs = compare_args(r["args"], recorded[r["unit_id"]])
            row.update(equal=not diffs, differences=diffs)
            argdiff.update(diffs.keys())
        rows.append(row)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "validation.json").write_text(json.dumps(rows, indent=1, default=str))
    n_ok = sum(r["status"] == "ok" for r in rows)
    n_eq = sum(bool(r.get("equal")) for r in rows)
    print(f"gpt-oss: {len(rows)} units with a log; reconstructed {n_ok}; every passed argument equal {n_eq}")
    print("by status", dict(collections.Counter(r["status"] for r in rows)))
    print("argument differences", dict(argdiff.most_common(15)))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--units", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--workers", type=int, default=2)
    p = sub.add_parser("validate")
    p.add_argument("--facets", required=True)
    p.add_argument("--fidelity", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=2)
    a = ap.parse_args(argv)
    return validate(a) if a.cmd == "validate" else run(a)


if __name__ == "__main__":
    sys.exit(main())
