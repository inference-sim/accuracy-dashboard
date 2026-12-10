"""vllm-ci-perf: pull the vLLM CI perf API each night and turn its prospective rows into points (issue #237).

  pull(store, opener)          re-export https://ci.vllm.ai/api/perf: merge every row it serves into the store's rows.jsonl
                               (a union, so a row the API later drops is kept), and fetch the perf-eval clone the recipes are
                               read from.
  points(rows, freeze, recipes) the rows measured after the freeze, each joined to the perf-eval recipe in force at the row's
                               own date, with the ledger's identity and the reasons a row cannot be scored.

The ledger (inference-sim substrate/ledger/vllmperf) joins a row to a recipe by model, GPU (case-insensitive), input and
output lengths and concurrency, and identifies it by commit, model, hardware, benchmark and config_sha256 over
{tp, conc, isl, osl, precision, image_repository, serve_args}; this module does the same, so a prospective row keys the
way a ledger unit would. The one difference: the ledger reads the recipes at its pinned perf-eval commit, and a
prospective row is joined to the recipe at its own date (the last perf-eval commit at or before the post time), because
recipes change after the pin (recipe_revision.py counts how often).

The API's values are NOASSERTION-licensed: rows stay in the store ($NIGHTLY_STORE), never in this repository. Only
derived figures (errors, counts, the ranking's regret) are published.
"""
from __future__ import annotations

import bisect
import datetime as dt
import hashlib
import json
import re
import shlex
import subprocess
import sys
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "ingest"))
import freeze as fz  # noqa: E402

API = "https://ci.vllm.ai/api/perf"
PERF_EVAL = "https://github.com/vllm-project/perf-eval"
SOURCE = fz.VLLM_CI_PERF
_COMMIT = re.compile(r"^[0-9a-f]{40}$")


class PullError(RuntimeError):
    pass


def canonical(v) -> str:
    """Sorted keys, no spaces: the encoding the ledger hashes (ledger.Canonical) for the string-valued maps used here."""
    return json.dumps(v, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256(v) -> str:
    return hashlib.sha256(canonical(v).encode()).hexdigest()


def image_commit(image: str) -> tuple[str, str]:
    """(repository, commit) of an image whose tag is a full commit, else (repository, ""). As vllmperf.ImageCommit, with
    the architecture suffix vLLM's release images carry (`<sha>-x86_64`) read off."""
    i = image.rfind(":")
    if i < 0 or "/" in image[i + 1:]:
        return image, ""
    tag = image[i + 1:]
    head = tag.split("-", 1)[0]
    return image[:i], head if _COMMIT.match(head) else ""


# ------------------------------------------------------------------ the pull

def fetch_rows(opener=urllib.request.urlopen, url: str = API, timeout: int = 120) -> list[dict]:
    with opener(url, timeout=timeout) as r:
        doc = json.loads(r.read())
    rows = doc.get("rows") if isinstance(doc, dict) else None
    if not isinstance(rows, list):
        raise PullError(f"{url}: the body has no rows list")
    return rows


def merge_rows(path: Path, rows: list[dict]) -> tuple[list[dict], int]:
    """The union of the stored rows and `rows` (one canonical JSON per line), in the order the store first saw them: a row
    new tonight goes after every stored one, so of two versions of a row the later line is the newer (points keeps it).
    Returns it and the count of rows the API served that the store did not hold."""
    path = Path(path)
    have = [x for x in path.read_text().splitlines() if x] if path.is_file() else []
    seen = set(have)
    new = [x for x in dict.fromkeys(canonical(r) for r in rows) if x not in seen]
    lines = have + new
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(x + "\n" for x in lines))
    tmp.replace(path)
    return [json.loads(x) for x in lines], len(new)


def _git(repo: Path, *args) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True).stdout


def sync_perf_eval(dest: Path, url: str = PERF_EVAL) -> str:
    """A full clone of perf-eval (the history is needed for the recipe at a row's date), fetched to its default branch's
    head. Returns that head."""
    dest = Path(dest)
    if not (dest / ".git").is_dir():
        dest.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--quiet", url, str(dest)], check=True)
    else:
        _git(dest, "fetch", "--quiet", "origin")
        _git(dest, "reset", "--quiet", "--hard", "origin/HEAD")
    return _git(dest, "rev-parse", "HEAD").strip()


def pull(store: Path, opener=urllib.request.urlopen, perf_eval_url: str = PERF_EVAL) -> dict:
    """One night's pull into STORE/prospective/vllm-ci-perf/. Returns what it did."""
    d = Path(store) / "prospective" / SOURCE
    rows, new = merge_rows(d / "rows.jsonl", fetch_rows(opener))
    head = sync_perf_eval(d / "perf-eval", perf_eval_url)
    return {"rows": len(rows), "new_rows": new, "perf_eval_head": head}


# ------------------------------------------------------------------ recipes at a date

def _norm(s) -> str:
    return " ".join(str(s or "").split())


def parse_workload(text: str, path: str = "") -> list[dict]:
    """Every benchmark of one perf-eval workload file, one recipe per concurrency (as the ledger's export.py), with what
    scoring needs besides the join key: the run's GPUs, env, request count, warm-ups, repetitions and dataset."""
    import yaml
    w = yaml.safe_load(text) or {}
    v = w.get("vllm") or {}
    out = []
    for c in (w.get("vllm_bench") or {}).get("configs") or []:
        conc, prompts = c.get("max_concurrency"), c.get("num_prompts")
        concs = conc if isinstance(conc, list) else [conc]
        if isinstance(prompts, list):
            if len(prompts) != len(concs):
                raise PullError(f"{path}: {c.get('name')}: num_prompts has {len(prompts)} entries, max_concurrency {len(concs)}")
        else:
            prompts = [prompts] * len(concs)
        for n, p in zip(concs, prompts):
            out.append({
                "workload": w.get("name"), "path": path, "gpu": str(w.get("gpu")), "num_gpus": w.get("num_gpus"),
                "model": str(v.get("model")), "serve_args": _norm(v.get("serve_args")),
                "env": {str(k): str(x) for k, x in (v.get("env") or {}).items()},
                "benchmark": c.get("name"), "dataset": c.get("dataset"), "backend": c.get("backend"),
                "input_len": c.get("input_len"), "output_len": c.get("output_len"), "max_concurrency": n,
                "num_prompts": p, "repetitions": c.get("repetitions") or 1,
                "num_warmups": ((c.get("args") or {}).get("num_warmups")) or 0,
            })
    return out


def _post_time(date: str) -> dt.datetime:
    """A row's date is the UTC time its result was posted (perf-eval lib/ingest_perf.py)."""
    s = str(date).strip().replace(" ", "T")
    t = dt.datetime.fromisoformat(s)
    return t if t.tzinfo else t.replace(tzinfo=dt.timezone.utc)


@dataclass
class Recipes:
    """perf-eval's recipes, read from a git clone at the commit in force at any time."""
    repo: Path
    _times: list = field(default_factory=list)
    _commits: list = field(default_factory=list)
    _at: dict = field(default_factory=dict)
    unreadable: dict = field(default_factory=dict)   # commit -> the workload files there that could not be read, with why

    def __post_init__(self):
        hist = []
        for line in _git(self.repo, "log", "--format=%H %cI", "HEAD").splitlines():
            h, t = line.split()
            hist.append((dt.datetime.fromisoformat(t), h))
        hist.sort()
        self._times = [t for t, _ in hist]
        self._commits = [h for _, h in hist]

    def commit_at(self, date: str) -> str | None:
        """The last perf-eval commit at or before the row's post time, or None before the first."""
        i = bisect.bisect_right(self._times, _post_time(date))
        return self._commits[i - 1] if i else None

    def at(self, commit: str) -> list[dict]:
        """The recipes at `commit`. A workload file that cannot be read is left out and named in unreadable[commit], so
        it costs only the rows that would have joined it."""
        if commit not in self._at:
            import yaml
            names = [n for n in _git(self.repo, "ls-tree", "-r", "--name-only", commit, "workloads/").splitlines()
                     if n.endswith((".yaml", ".yml"))]
            out, bad = [], {}
            for n in sorted(names):
                try:
                    out += parse_workload(_git(self.repo, "show", f"{commit}:{n}"), n)
                except (PullError, yaml.YAMLError, AttributeError, TypeError) as e:
                    bad[n] = f"{type(e).__name__}: {e}"
            self._at[commit], self.unreadable[commit] = out, bad
        return self._at[commit]


def recipe_for(row: dict, recipes: list[dict]) -> tuple[dict | None, str]:
    """As vllmperf.recipeFor: the one recipe the row joins, or (None, why)."""
    found = [c for c in recipes
             if c["model"] == str(row.get("model")) and c["gpu"].lower() == str(row.get("device")).lower()
             and str(c["input_len"]) == str(row.get("isl")) and str(c["output_len"]) == str(row.get("osl"))
             and str(c["max_concurrency"]) == str(row.get("conc"))]
    if not found:
        return None, "no_matching_recipe"
    key = lambda c: (c["workload"], c["gpu"], c["model"], c["serve_args"], c["benchmark"],  # noqa: E731
                     c["input_len"], c["output_len"], c["max_concurrency"])
    if any(key(c) != key(found[0]) for c in found[1:]):
        return None, "ambiguous_recipe"
    return found[0], ""


# ------------------------------------------------------------------ points

def serve_flags(serve_args: str) -> tuple[dict, list[str]]:
    """The serve arguments as {flag: value} in CLI spelling (no leading dashes), a bare flag as True, and the tokens that
    are not flags (a positional model, say). A flag given twice keeps its last value, as argparse does."""
    flags, extra = {}, []
    toks = shlex.split(serve_args or "")
    i = 0
    while i < len(toks):
        t = toks[i]
        if not t.startswith("--"):
            extra.append(t)
            i += 1
            continue
        name, eq, val = t[2:].partition("=")
        if eq:
            flags[name] = val
        elif i + 1 < len(toks) and not toks[i + 1].startswith("--"):
            flags[name] = toks[i + 1]
            i += 1
        else:
            flags[name] = True
        i += 1
    return flags, extra


def _float(v) -> float | None:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if x == x else None


def point_of(row: dict, freeze: fz.Freeze, recipes: Recipes | None) -> dict | None:
    """The prospective point of one API row, or None when the row is not prospective (measured on or before the freeze).

    Every point carries its scorer reasons (assess.G5_FOR_REASON codes): a point with any is not scored."""
    if not freeze.row_is_prospective(row.get("date")):
        return None
    repo, commit = image_commit(str(row.get("image") or ""))
    reasons, rc, pe_commit = [], None, None
    if not commit:
        reasons.append("build_unparseable:image tag names no full commit")
    # perf-eval's lib/ingest_perf.py: output_tput_per_gpu is vllm bench serve's output_throughput (output tokens over the
    # benchmark's duration) divided by tp; tput_per_gpu adds the input tokens. At fixed lengths their errors are the same.
    tput = _float(row.get("output_tput_per_gpu"))
    if tput is None:
        reasons.append("value_not_recorded:measured: the row records no output throughput")
    ttft, tpot = _float(row.get("mean_ttft")), _float(row.get("mean_tpot"))
    if ttft is None or tpot is None:
        reasons.append("value_not_recorded:measured: the row records no mean TTFT or TPOT")
    try:
        when = _post_time(row.get("date"))
    except ValueError:
        when = None
        reasons.append(f"value_not_recorded:date: the row's date {row.get('date')!r} is not a time")
    if recipes is not None and when is not None:
        pe_commit = recipes.commit_at(row.get("date"))
        rc, why = recipe_for(row, recipes.at(pe_commit)) if pe_commit else (None, "no_matching_recipe")
        if why == "no_matching_recipe":
            bad = sorted(recipes.unreadable.get(pe_commit) or {})
            reasons.append(f"value_not_recorded:launch: no perf-eval recipe at {str(pe_commit)[:12]} matches the row"
                           + (f" (unreadable there: {', '.join(bad)})" if bad else ""))
        elif why == "ambiguous_recipe":
            reasons.append(f"value_conflict:launch: several perf-eval recipes at {pe_commit[:12]} match the row")
    if rc is not None and rc.get("dataset") != "random":
        reasons.append(f"value_not_recorded:workload: dataset {rc.get('dataset')!r} (only the random dataset's fixed "
                       f"lengths are replayed)")
    serve = rc["serve_args"] if rc else None
    ident = {"source": SOURCE, "commit": commit, "model": str(row.get("model")), "hardware": str(row.get("device")),
             "benchmark": rc["benchmark"] if rc else None,
             "config_sha256": sha256({"tp": str(row.get("tp")), "conc": str(row.get("conc")), "isl": str(row.get("isl")),
                                      "osl": str(row.get("osl")), "precision": str(row.get("precision")),
                                      "image_repository": repo, "serve_args": serve}) if rc else None}
    p = {"source": SOURCE, "split": "prospective", "disclaimer": fz.DISCLAIMER, "identity": ident,
         "point_id": sha256({**ident, "date": str(row.get("date"))}),
         "recorded": {"date": str(row.get("date")), "measured_date": str(row.get("date"))[:10], "image": row.get("image"),
                      "precision": row.get("precision"), "perf_eval_commit": pe_commit,
                      "workload": rc["workload"] if rc else None},
         "measured": {"ttft_us": ttft * 1e6 if ttft is not None else None, "tpot_us": tpot * 1e6 if tpot is not None else None,
                      "output_tput_per_gpu": tput},
         "reasons": sorted(set(reasons))}
    tp = _int(row.get("tp"))
    if tp is None:
        p["reasons"] = sorted(set(p["reasons"]) | {"value_not_recorded:parallel.tp: the row records no tensor-parallel size"})
    p["config"] = {"model": ident["model"], "hardware": ident["hardware"], "gpus": tp, "isl": _int(row.get("isl")),
                   "osl": _int(row.get("osl")), "concurrency": _int(row.get("conc"))}
    if rc is not None:
        flags, extra = serve_flags(rc["serve_args"])
        p["launch"] = {"engine_kind": "vllm", "model": rc["model"], "args": flags, "positional": extra, "env": rc["env"],
                       "num_gpus": rc["num_gpus"]}
        p["workload"] = {"num_prompts": rc["num_prompts"], "num_warmups": rc["num_warmups"],
                         "repetitions": rc["repetitions"], "dataset": rc["dataset"], "backend": rc["backend"]}
    return p


def _int(v) -> int | None:
    try:
        return int(str(v))
    except ValueError:
        return None


def unreadable_point(row: dict, e: Exception) -> dict:
    """A row point_of could not read, refused by name so it costs only itself."""
    date = str(row.get("date"))
    return {"source": SOURCE, "split": "prospective", "disclaimer": fz.DISCLAIMER, "identity": {"source": SOURCE},
            "point_id": sha256({"source": SOURCE, "row": canonical(row)}),
            "recorded": {"date": date, "measured_date": date[:10], "image": row.get("image")}, "measured": {},
            "config": {}, "reasons": [f"value_not_recorded:row: unreadable ({type(e).__name__}: {e})"]}


def points(rows: list[dict], freeze: fz.Freeze, recipes: Recipes | None) -> list[dict]:
    """The prospective points of the stored rows, one per point_id: of rows sharing one (a row the API re-served
    corrected), the later in the store, the newer, is kept."""
    by_id: dict[str, dict] = {}
    for r in rows:
        try:
            p = point_of(r, freeze, recipes)
        except Exception as e:  # noqa: BLE001  one unreadable row never stops the rest
            p = unreadable_point(r, e)
        if p is not None:
            by_id[p["point_id"]] = p
    return sorted(by_id.values(), key=lambda p: p["point_id"])
