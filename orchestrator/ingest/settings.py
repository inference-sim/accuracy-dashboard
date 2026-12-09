"""Read every setting a run recorded, decide each by the engine's field list, and build the
deployment BLIS is handed (design §11.2; COV-3).

Sources, in order; for each setting the first that states it wins:

  1. launch_config    the srt launch config's role args + env (artifact), when the run has one;
  2. args             the server log's `non-default args: {...}`;
  3. resolved_config  the server log's `Initializing a V1 LLM engine (v…) with config: …`;
  4. engine_line      lines vLLM prints even for a setting it wasn't passed (ENGINE_LINES);
  5. api_row          the InferenceX row (the router a run was measured behind).

The first two record the values passed, the next two the values resolved. Two sources of the
same stage that disagree are a conflict (G5 value_conflict). A resolved value that differs from
a passed one is not a conflict: the engine resolves its settings, and blis-vllm reproduces that.

Which fields are modelled, and each field's estimation rule, come only from the engine's field
list (fields.py, VLM-3). The dashboard holds no settings table of its own (§11.1). Engine
outcomes (the KV pool) are compared after the replay and never written here.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field, replace
from pathlib import Path

import inferencex_runners as ir
import pyrepr

VLLM_DEFAULTS_PATH = Path(__file__).resolve().parent.parent / "vllm_defaults.json"


def load_vllm_defaults(path: Path = VLLM_DEFAULTS_PATH) -> tuple[dict, str]:
    raw = path.read_bytes()
    return json.loads(raw)["defaults"], hashlib.sha256(raw).hexdigest()


def vllm_defaults_release(path: Path = VLLM_DEFAULTS_PATH) -> str:
    """The vLLM release the defaults table was read at, e.g. "0.32.0"."""
    return json.loads(path.read_bytes())["vllm_ref"].lstrip("v")


def defaults_for(run_release: str | None, table: dict, table_release: str) -> dict:
    """The defaults of the run's OWN release: the table when the run's banner names exactly the
    release the table was read at, else none. A table of another release says nothing about what
    the run's vLLM printed."""
    return table if run_release is not None and run_release.lstrip("v") == table_release else {}
SOURCES = ("launch_config", "args", "resolved_config", "engine_line", "api_row")

# Lines vLLM prints with what it resolved, whether or not the flag was passed. Each pattern's
# groups become (path, value). A line printed once per rank must agree across ranks.
ENGINE_LINES = (
    (re.compile(r"Setting kv cache block size to (\d+) for"), ("block_size", int)),
    (re.compile(r"Desired GPU memory utilization is \(([0-9.]+), [0-9.]+ GiB\)"), ("gpu_memory_utilization", pyrepr.Float)),
    # Builds that print no "Desired …" line (e.g. v0.25) state it in the CUDA-graph profiling
    # note: "The current --gpu-memory-utilization=0.9200 is equivalent to …".
    (re.compile(r"The current --gpu-memory-utilization=([0-9.]+) is equivalent to"), ("gpu_memory_utilization", pyrepr.Float)),
    (re.compile(r"Chunked prefill is enabled with max_num_batched_tokens=(\d+)"), ("max_num_batched_tokens", int)),
)
# What the engine's own start-up lines say it chose for the two backends BLIS does not take as settings. vLLM prints the
# MoE backend once per rank ("Using 'DEEPGEMM' MxFp8 MoE backend", "(user-requested)" when the run named it; older
# builds print the name unquoted and add "out of potential backends") and the attention backend once ("Using
# FLASHINFER attention backend out of potential backends"). They are readings of the log, kept under `log_resolved.`
# so that no merge treats them as a setting the run passed (see decide's _log_resolved).
LOG_PREFIX = "log_resolved."
LOG_BACKENDS = ("moe_backend", "attention_backend")
LOG_INCOMPLETE = LOG_PREFIX + "incomplete"
_MOE_LINE = re.compile(r"\bUsing '?([A-Z][A-Z0-9_]+)'? (?:[A-Za-z0-9]+ )?MoE backend")
_ATTENTION_LINE = re.compile(r"\bUsing ([A-Z][A-Z0-9_]+) attention backend")
# vLLM's MoE backend names as the `moe_backend` argument spells them (vllm/config/kernel.py MoEBackend); every other
# name is the enum member's lower-case form.
_MOE_NAMES = {"DEEPGEMM": "deep_gemm"}
_RUST_FRONTEND = re.compile(r"Launching Rust frontend")
# vLLM warns about a deprecated environment variable only when it is set (envs.py deprecated_env:
# "FutureWarning: <NAME> is deprecated and will be removed ..."), so the warning is the run
# saying it set the variable, even with no launch config to show it.
_DEPRECATED_ENV = re.compile(r"FutureWarning: ([A-Z][A-Z0-9_]+) is deprecated")
_SIMPLE_OFFLOAD = re.compile(r"SimpleCPUOffloadConnector: role=\w+, per_rank=([0-9.]+) GB, world_size=(\d+)")
_ARGS = "non-default args: {"
_RESOLVED = re.compile(r"Initializing a V1 LLM engine \(v[^)]*\) with config: (.*)")


# ------------------------------------------------------------------ reading each source

def flatten(value, prefix: str = "") -> dict:
    """{'a': {'b': 1}} -> {'a.b': 1}. Lists stay whole; an empty dict is no setting."""
    out = {}
    if isinstance(value, dict):
        for k, v in value.items():
            out.update(flatten(v, f"{prefix}.{k}" if prefix else str(k)))
    else:
        out[prefix] = value
    return out


def _balanced(text: str, start: int) -> str | None:
    depth, quote, escaped = 0, None, False
    for i in range(start, len(text)):
        ch = text[i]
        if quote:
            # Inside a string literal, a backslash escapes the next character (\' doesn't close).
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == quote:
                quote = None
        elif ch in "'\"":
            quote = ch
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return None


@dataclass
class Reading:
    """One source's settings: path -> list of values found (several when lines repeat)."""
    values: dict = field(default_factory=dict)
    problems: list = field(default_factory=list)

    def add(self, path, value):
        self.values.setdefault(path, []).append(value)


def read_args(log: str) -> Reading:
    r = Reading()
    i = log.find(_ARGS)
    seen = set()
    while i >= 0:
        body = _balanced(log, i + len(_ARGS) - 1)
        if body is None:
            r.problems.append("args: unterminated non-default args")
            break
        if body not in seen:
            seen.add(body)
            try:
                for k, v in flatten(pyrepr.parse(body)).items():
                    r.add(k, v)
            except pyrepr.ReprError as e:
                r.problems.append(f"args: {e}")
        i = log.find(_ARGS, i + 1)
    return r


def read_resolved(log: str) -> Reading:
    r = Reading()
    for line in sorted(set(_RESOLVED.findall(log))):
        try:
            parsed = pyrepr.parse_kwargs(line)
        except pyrepr.ReprError as e:
            r.problems.append(f"resolved_config: {e}")
            continue
        for k, v in flatten(parsed).items():
            r.add(k, v)
    # Paths whose name differs between args and the resolved line.
    if "max_seq_len" in r.values:
        r.values.setdefault("max_model_len", r.values["max_seq_len"])
    if "speculative_config.num_spec_tokens" in r.values:
        r.values.setdefault("speculative_config.num_speculative_tokens", r.values["speculative_config.num_spec_tokens"])
    return r


def read_log_backends(log: str) -> dict:
    """{field: value} the engine's start-up lines name for the MoE and the attention backend. A field whose lines name
    two different backends (a log of two engines, or two layer kinds) is left out: no single value says what ran."""
    found = {"moe_backend": set(), "attention_backend": set()}
    for line in log.splitlines():
        if "backend" not in line:
            continue
        if "MoE backend" in line:
            m = _MOE_LINE.search(line)
            if m:
                found["moe_backend"].add(_MOE_NAMES.get(m.group(1), m.group(1).lower()))
        elif "attention backend" in line:
            m = _ATTENTION_LINE.search(line)
            if m:
                found["attention_backend"].add(m.group(1).lower())
    return {k: next(iter(v)) for k, v in found.items() if len(v) == 1}


def read_engine_lines(log: str, complete: bool = True) -> Reading:
    """The values the engine's own lines state. `complete` is whether the dump kept every file of the run's log
    (server_logs.files_complete; True when the pull does not say). A log kept in part is never read for what it does
    not print: the backends are not taken from it and the point says so (LOG_INCOMPLETE)."""
    r = Reading()
    if not complete:
        r.add(LOG_INCOMPLETE, True)
    else:
        for name, value in read_log_backends(log).items():
            r.add(LOG_PREFIX + name, value)
    for pattern, (path, cast) in ENGINE_LINES:
        for m in pattern.finditer(log):
            r.add(path, cast(m.group(1)))
    if _RUST_FRONTEND.search(log):
        r.add("env.VLLM_USE_RUST_FRONTEND", True)
    for name in sorted(set(_DEPRECATED_ENV.findall(log))):
        # The value isn't printed, only that it was set (decide refuses to copy it).
        r.add(f"env.{name}", True)
    for m in _SIMPLE_OFFLOAD.finditer(log):
        # vLLM prints GiB under the "GB" label (bytes / 1024**3); kept as the per-rank figure.
        r.add("offload.per_rank_gib", pyrepr.Float(m.group(1)))
        r.add("offload.world_size", int(m.group(2)))
    return r


def _arg_value(v):
    """A launch-config arg value as vLLM would parse it: JSON strings become objects."""
    if isinstance(v, str) and v[:1] in "{[":
        try:
            return json.loads(v)
        except json.JSONDecodeError:
            return v
    if isinstance(v, float):
        return pyrepr.Float(repr(v))
    return v


def read_launch_config(cfg: dict | None) -> Reading:
    """The srt launch config's role args (CLI flag spelling) and env, for a single-role
    (aggregated) run. A multi-role config is recorded as a problem: this extractor scores
    colocated engines only."""
    r = Reading()
    if not cfg:
        return r
    roles = (cfg.get("roles") or {}) if isinstance(cfg, dict) else {}
    if len(roles) != 1:
        r.problems.append(f"launch_config: {len(roles)} roles ({sorted(roles)}); only one colocated role is read")
        return r
    role = next(iter(roles.values())) or {}
    for flag, v in (role.get("args") or {}).items():
        key = str(flag).replace("-", "_")
        if key.startswith("no_") and v is True:
            key, v = key[3:], False
        for k, x in flatten(_arg_value(v), key).items():
            r.add(k, _arg_value(x) if not isinstance(x, (dict, list)) else x)
    for k, v in (role.get("env") or {}).items():
        r.add(f"env.{k}", str(v))
    fe = cfg.get("frontend") or {}
    if isinstance(fe, dict) and fe.get("type") and fe.get("type") != "vllm":
        policy = (fe.get("args") or {}).get("policy")
        r.add("frontend.router", f"{fe['type']}/{policy}" if policy else str(fe["type"]))
    return r


# ------------------------------------------------------------------ merging

def _norm(v):
    """A value as compared across sources: numbers by value (26 == 26.0 == '26.0' as printed),
    Opaque by text, lists and dicts whole."""
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, pyrepr.Float):
        try:
            return float(v)
        except ValueError:
            return str(v)
    if isinstance(v, list):
        return [_norm(x) for x in v]
    if isinstance(v, dict):
        return {k: _norm(x) for k, x in sorted(v.items())}
    return v


def _canon(v) -> str:
    return json.dumps(_norm(v), sort_keys=True, default=str)


def _record_value(v):
    """The value as written into the fidelity record: floats as the printed decimal string."""
    if isinstance(v, (pyrepr.Float, pyrepr.Opaque)):
        return str(v)
    if isinstance(v, float):
        return repr(v)
    if isinstance(v, list):
        return json.dumps(_norm(v))
    if isinstance(v, dict):
        return json.dumps(_norm(v), sort_keys=True)
    return v


@dataclass
class Setting:
    path: str
    value: object = None
    source: str | None = None
    occurrences: int = 1
    conflict: list | None = None    # every distinct value, when sources or repeats disagree
    requested: bool = False         # the run asked for it (vs. the build's own resolution)
    translated: str | None = None   # the run's setting under an earlier release's name, stated in this release's


def _one(values: list):
    """(value, occurrences, conflict) from one source's repeats."""
    distinct = {}
    for v in values:
        distinct.setdefault(_canon(v), v)
    if len(distinct) > 1:
        return None, len(values), [distinct[k] for k in sorted(distinct)]
    return values[0], len(values), None


def merge(readings: dict[str, Reading], vllm_defaults: dict, requested=None) -> dict[str, Setting]:
    """One Setting per path: the first source in SOURCES order that states a value.

    A source that states a path as None ("let the engine decide") doesn't hide a later
    source's value for it: the first non-None value wins. Repeats within one source that
    disagree, and the two passed sources (launch_config, args) disagreeing, are conflicts
    (design §11.2, value_conflict). A resolved value that differs from a passed one is the
    engine's resolution, never a conflict.

    `requested(path, readings, defaults)` decides whether the run set a path (_requested, vLLM's rule, when
    omitted); another engine passes its own (sglang_settings.requested)."""
    requested = requested or _requested
    paths = set()
    for r in readings.values():
        paths |= set(r.values)
    out = {}
    for path in sorted(paths):
        found = [(s, readings[s].values[path]) for s in SOURCES if s in readings and path in readings[s].values]
        stated = [(s, v) for s, v in found if any(x is not None for x in v)]
        s, vals = (stated or found)[0]
        value, occ, conflict = _one([x for x in vals if x is not None] or vals)
        st = Setting(path=path, value=value, source=s, occurrences=occ, conflict=conflict,
                     requested=requested(path, readings, vllm_defaults))
        if conflict is None and s in PASSED:
            for s2, vals2 in stated[1:]:
                if s2 not in PASSED:
                    continue
                v2, _, c2 = _one([x for x in vals2 if x is not None])
                if c2 is not None or not _same(v2, value, path):
                    st.conflict = sorted({_canon(value): value, **{_canon(x): x for x in (c2 or [v2])}}.values(), key=_canon)
                    break
        out[path] = st
    _translate_releases(out)
    return out


def _translate_releases(settings: dict[str, Setting]) -> None:
    """A setting an earlier vLLM release stated under another field, written as the field this engine release
    reads, and named on the point (a release difference). TEMPORARY until the engine's field list states the
    earlier names.

      attention_config.use_fp4_indexer_cache=True (vLLM before #52550, e.g. v0.25) is
      attention_config.indexer_kv_dtype=mxfp4: such a run logs 'Using MXFP4 indexer cache for Lightning Indexer',
      and its indexer_kv_dtype ('bf16') is that release's default, which DeepSeek-V4 does not read. #52550 folded
      the flag into indexer_kv_dtype, so the run's own setting, in this release's field, is mxfp4."""
    fp4 = settings.get("attention_config.use_fp4_indexer_cache")
    if fp4 is None or fp4.conflict is not None or not _flag(fp4.value):
        return
    kv = settings.get("attention_config.indexer_kv_dtype")
    if kv is not None and kv.source in PASSED and kv.value not in (None, "auto", "bf16", "mxfp4"):
        return          # the run passed another index cache itself: that setting stands
    settings["attention_config.indexer_kv_dtype"] = Setting(
        path="attention_config.indexer_kv_dtype", value="mxfp4", source=fp4.source, requested=True,
        translated="the run's use_fp4_indexer_cache=True is indexer_kv_dtype=mxfp4 since vLLM #52550; its "
                   f"indexer_kv_dtype {kv.value if kv is not None else None!r} was its release's unread default")


# The sources that record the values passed, and those that record the values resolved.
PASSED = ("launch_config", "args")
RESOLVED_SOURCES = ("resolved_config", "engine_line")


def _at_default(path: str, value, vllm_defaults: dict) -> bool:
    """Whether a value inside a config object is vLLM's own default for that field."""
    d = vllm_defaults.get(path)
    return path in vllm_defaults and not (isinstance(d, dict) and "unliteral" in d) and _canon(value) == _canon(d)


# The config objects vLLM prints WHOLE in `non-default args`, each field with its default
# (vllm/engine/arg_utils.py: an EngineArgs field typed as the config class). speculative_config
# and additional_config are plain dicts there and are printed as the run passed them.
WHOLE_PRINTED = ("aux_output_config", "attention_config", "compilation_config", "engram_config",
                 "eplb_config", "kernel_config", "kv_transfer_config", "observability_config",
                 "structured_outputs_config")


def _requested(path: str, readings: dict, vllm_defaults: dict) -> bool:
    """Whether the run set this setting, rather than the build resolving it (design §11.4: "the
    run sets a field the release does not have"; a field at its default is not set).

    vLLM prints only the top-level arguments that differ from their defaults, so a top-level
    field in the args line is set. A config object passed as an argument is printed whole, every
    field with its default (WHOLE_PRINTED), so a field inside one is judged by:

      1. the launch config, where the run has one: it states exactly the fields the run passed,
         so a field it states is set, and one it does not state is not, whatever the args line
         prints;
      2. otherwise the defaults of the run's own release (vllm_defaults, chosen by
         defaults_for): a field at the table's value is not set, one elsewhere is set;
      3. a field the release's defaults have no entry for, or any field when no table exists
         for the run's release, is judged unset: nothing says the run set it.

    An environment variable the engine prints as set is set. A resolved-line or engine-line value
    alone is the engine's resolution, never a request."""
    if path.startswith("env."):
        return True
    lc = readings.get("launch_config")
    has_lc = lc is not None and bool(lc.values)
    if has_lc and path in lc.values:
        return True
    a = readings.get("args")
    if a is None or path not in a.values:
        return False
    value = _one(a.values[path])[0]
    if value is None:
        return False
    if path.split(".")[0] not in WHOLE_PRINTED:
        return True
    if has_lc:
        return False
    return path in vllm_defaults and not _at_default(path, value, vllm_defaults)


# vLLM v0.32.0 parses CompilationConfig.mode from the IntEnum's value or its member name
# (vllm/config/compilation.py:37-50 CompilationMode, :852-870 validate_mode_before), and the
# server log prints the member name. The two passed sources may each use either spelling.
COMPILATION_MODES = {0: "NONE", 1: "STOCK_TORCH_COMPILE", 2: "DYNAMO_TRACE_ONCE", 3: "VLLM_COMPILE"}


def _parsed(path: str, v):
    """A passed value as the engine's argument parser reads it, for comparing two sources."""
    if path == "compilation_config.mode" and isinstance(v, int) and not isinstance(v, bool):
        return COMPILATION_MODES.get(v, v)
    if path == "compilation_config.mode" and isinstance(v, str):
        return v.upper()
    return v


def _same(a, b, path: str = "") -> bool:
    """Equal as settings, each read as the engine's parser reads it. A CLI flag that takes
    several values (served_model_name) is a scalar in the launch config and a one-element list
    in the args line."""
    if isinstance(a, list) and len(a) == 1 and not isinstance(b, list):
        a = a[0]
    if isinstance(b, list) and len(b) == 1 and not isinstance(a, list):
        b = b[0]
    return _canon(_parsed(path, a)) == _canon(_parsed(path, b))


def read_all(server_log: str, launch_config: dict | None, log_complete: bool = True) -> tuple[dict[str, Reading], list[str]]:
    readings = {
        "launch_config": read_launch_config(launch_config),
        "args": read_args(server_log),
        "resolved_config": read_resolved(server_log),
        "engine_line": read_engine_lines(server_log, log_complete),
    }
    problems = [p for r in readings.values() for p in r.problems]
    # A vLLM engine log always prints both lines. A log missing either has changed shape (or
    # isn't a whole log), and its settings can't be trusted to be complete.
    if not readings["args"].values and _ARGS not in server_log:
        problems.append("server log has no `non-default args` line")
    if not readings["resolved_config"].values:
        problems.append("server log has no resolved engine-config line")
    return readings, problems


# ------------------------------------------------------------------ the engine's argument mapping

# Where each recorded field goes in the scenario, by its upstream name. This is the engine's own
# argument mapping, not a classification: every name is the upstream's, as blis-vllm's engine
# block takes it (blis-vllm rules/engineconfig/fieldnames_test.go at origin/m1/vllm), except the
# renames that file and blis-substrate's Deployment (contracts/spec/deployment/deployment.go)
# require: kv_cache_dtype is the block's cache_dtype; the compilation, attention and kernel
# config fields are the block's top-level ones; speculative_config is its speculative block
# (num_speculative_tokens is num_spec_tokens); the
# parallel sizes are the Deployment's parallel layout. kv_transfer_config's connector and CPU
# bytes are the Deployment's offload block (_write_offload). Every other environment variable is
# copied into the block's env as the launch gave it. The connector's own options go under the
# Deployment's offload.connector_options, as blis-vllm rules/engineconfig/connector.go names them.
# These are the scorer's internal names; an M2-or-later block is renamed to vLLM's by to_vllm_block.
_SAME_NAME = (
    "all2all_backend", "async_scheduling", "block_size", "cpu_offload_gb", "cp_kv_cache_interleave_size", "dcp_comm_backend",
    "dcp_q_replicate", "disable_cascade_attn", "disable_custom_all_reduce", "disable_hybrid_kv_cache_manager",
    "enable_chunked_prefill", "enable_prefix_caching", "language_model_only", "gpu_memory_utilization", "kv_cache_memory_bytes", "long_prefill_token_threshold",
    "long_prefill_token_threshold_adaptive", "mamba_cache_dtype", "mamba_cache_mode", "mamba_ssm_cache_dtype",
    "max_cpu_loras", "max_cudagraph_capture_size", "max_loras", "max_model_len", "max_num_active_seqs",
    "max_num_batched_tokens", "max_num_scheduled_tokens", "max_num_seqs", "moe_backend",
    "prefill_schedule_interval", "prefix_cache_retention_interval", "prefix_match_unit", "quantization",
    "scheduling_policy", "stream_interval", "swa_bounded_replay", "watermark",
)
# Block keys that only a release which models the field has: M2 added the first two, inference-sim#2890
# (vLLM 3b3ffc977c2a) the rest. The value is written only when the engine's field list calls the field
# modelled; an older engine's block refuses the key, and its field list does not model the field.
MODELLED_ONLY = ("engine.enable_chunked_prefill", "engine.language_model_only",
                 "engine.disable_flashinfer_q_quantization", "engine.speculative.attention_backend",
                 "engine.attention_backend", "engine.attention_config_backend")
# blis-vllm's engine block takes vLLM's own setting names from the M2 classification on (rules/
# engineconfig/names.go "moves"): a nested config object under its class's name, the rest flat. The
# scorer builds the block in the earlier names and translates it once, when the field list is the
# M2 one (it carries value_classes, which arrive with the rename). TEMPORARY copy of the table.
VLLM_BLOCK_MOVES = (
    ("cudagraph_mode", "compilation_config.cudagraph_mode"),
    ("decoder_replay_cudagraph_capture_sizes", "compilation_config.decoder_replay_cudagraph_capture_sizes"),
    ("custom_ops", "compilation_config.custom_ops"),
    ("use_trtllm_attention", "attention_config.use_trtllm_attention"),
    ("attention_config_backend", "attention_config.backend"),
    ("disable_flashinfer_q_quantization", "attention_config.disable_flashinfer_q_quantization"),
    ("mla_prefill_backend", "attention_config.mla_prefill_backend"),
    ("indexer_kv_dtype", "attention_config.indexer_kv_dtype"),
    ("cache_dtype", "kv_cache_dtype"),
    ("dbo.enable_dbo", "enable_dbo"),
    ("dbo.dbo_decode_token_threshold", "dbo_decode_token_threshold"),
    ("dbo.dbo_prefill_token_threshold", "dbo_prefill_token_threshold"),
    ("eplb.enable_eplb", "enable_eplb"),
    ("eplb.num_redundant_experts", "eplb_config.num_redundant_experts"),
    ("eplb.window_size", "eplb_config.window_size"),
    ("eplb.step_interval", "eplb_config.step_interval"),
    ("kv_events.enable_kv_cache_events", "kv_events_config.enable_kv_cache_events"),
    ("kv_events.publisher", "kv_events_config.publisher"),
    ("kv_events.topic", "kv_events_config.topic"),
    ("speculative.method", "speculative_config.method"),
    ("speculative.num_spec_tokens", "speculative_config.num_speculative_tokens"),
    ("speculative.draft_model", "speculative_config.model"),
    ("speculative.kv_cache_dtype", "speculative_config.kv_cache_dtype"),
    ("speculative.draft_sample_method", "speculative_config.draft_sample_method"),
    ("speculative.rejection_sample_method", "speculative_config.rejection_sample_method"),
    ("speculative.attention_backend", "speculative_config.attention_backend"),
    ("speculative.synthetic_acceptance_length", "speculative_config.synthetic_acceptance_length"),
    ("speculative.enable_adaptive_verification", "speculative_config.enable_adaptive_verification"),
)


def speculative_block(engine: dict) -> tuple[dict | None, str]:
    """The engine block's speculation settings and the key that holds the draft length, whichever
    names the block takes: `speculative` / `num_spec_tokens` (the earlier block) or vLLM's
    `speculative_config` / `num_speculative_tokens` (the M2 field list, to_vllm_block)."""
    for key, tokens in (("speculative_config", "num_speculative_tokens"), ("speculative", "num_spec_tokens")):
        if isinstance(engine.get(key), dict):
            return engine[key], tokens
    return None, "num_spec_tokens"


def names_are_vllms(field_list) -> bool:
    """Whether the engine block takes vLLM's own names: the field list is the M2 one."""
    return any(f.value_classes is not None for f in field_list.fields.values())


def vllm_location(loc: str) -> str:
    """A scenario location in the earlier engine-block names, in vLLM's (engine.cache_dtype is
    engine.kv_cache_dtype); any other location unchanged."""
    if loc.startswith("engine."):
        for internal, external in VLLM_BLOCK_MOVES:
            if loc[len("engine."):] == internal:
                return "engine." + external
    return loc


def to_vllm_block(eng: dict) -> dict:
    """The engine block with its keys in vLLM's names (VLLM_BLOCK_MOVES); a copy."""
    out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in eng.items()}
    for internal, external in VLLM_BLOCK_MOVES:
        grp, _, leaf = internal.partition(".")
        src = out.get(grp) if leaf else out
        key = leaf or grp
        if not isinstance(src, dict) or key not in src:
            continue
        value = src.pop(key)
        if leaf and not src:
            out.pop(grp, None)
        dgrp, _, dleaf = external.partition(".")
        if dleaf:
            out.setdefault(dgrp, {})[dleaf] = value
        else:
            out[dgrp] = value
    return out
LOCATIONS = {
    **{f: f"engine.{f}" for f in _SAME_NAME},
    "kv_cache_dtype": "engine.cache_dtype",
    "compilation_config.cudagraph_mode": "engine.cudagraph_mode",
    "enforce_eager": "engine.enforce_eager",
    "compilation_config.max_cudagraph_capture_size": "engine.max_cudagraph_capture_size",
    "compilation_config.cudagraph_capture_sizes": "engine.cudagraph_capture_sizes",
    "compilation_config.decoder_replay_cudagraph_capture_sizes": "engine.decoder_replay_cudagraph_capture_sizes",
    "compilation_config.custom_ops": "engine.custom_ops",
    "attention_config.use_trtllm_attention": "engine.use_trtllm_attention",
    "attention_backend": "engine.attention_backend",
    "attention_config.backend": "engine.attention_config_backend",
    "attention_config.disable_flashinfer_q_quantization": "engine.disable_flashinfer_q_quantization",
    "attention_config.mla_prefill_backend": "engine.mla_prefill_backend",
    "attention_config.indexer_kv_dtype": "engine.indexer_kv_dtype",
    "kernel_config.linear_backend": "engine.linear_backend",
    "kernel_config.moe_backend": "engine.moe_backend",
    "enable_dbo": "engine.dbo.enable_dbo",
    "dbo_decode_token_threshold": "engine.dbo.dbo_decode_token_threshold",
    "dbo_prefill_token_threshold": "engine.dbo.dbo_prefill_token_threshold",
    "enable_eplb": "engine.eplb.enable_eplb",
    "eplb_config.num_redundant_experts": "engine.eplb.num_redundant_experts",
    "eplb_config.window_size": "engine.eplb.window_size",
    "eplb_config.step_interval": "engine.eplb.step_interval",
    "kv_events_config.enable_kv_cache_events": "engine.kv_events.enable_kv_cache_events",
    "kv_events_config.publisher": "engine.kv_events.publisher",
    "kv_events_config.topic": "engine.kv_events.topic",
    "speculative_config.method": "engine.speculative.method",
    "speculative_config.num_speculative_tokens": "engine.speculative.num_spec_tokens",
    "speculative_config.kv_cache_dtype": "engine.speculative.kv_cache_dtype",
    "speculative_config.draft_sample_method": "engine.speculative.draft_sample_method",
    "speculative_config.rejection_sample_method": "engine.speculative.rejection_sample_method",
    "speculative_config.attention_backend": "engine.speculative.attention_backend",
    "speculative_config.enable_adaptive_verification": "engine.speculative.enable_adaptive_verification",
    "engram_config.cpu_offload": "engine.engram_config.cpu_offload",
    "engram_config.dp_shared_memory": "engine.engram_config.dp_shared_memory",
    "engram_config.use_thp": "engine.engram_config.use_thp",
    "tensor_parallel_size": "parallel.tp",
    "pipeline_parallel_size": "parallel.pp",
    "data_parallel_size": "parallel.dp",
    "data_parallel_size_local": "parallel.dp_local",
    # vLLM's three data-parallel launch flags are one choice in the Deployment, parallel.data_parallel_load_balancing
    # (internal, hybrid, external): build() folds them into it. The "dp_lb." places are not scenario keys.
    "data_parallel_hybrid_lb": "dp_lb.hybrid",
    "data_parallel_external_lb": "dp_lb.external",
    "data_parallel_multi_port_external_lb": "dp_lb.multi_port_external",
    "enable_expert_parallel": "parallel.enable_expert_parallel",
    "prefill_context_parallel_size": "parallel.pcp",
    "decode_context_parallel_size": "parallel.dcp",
    "kv_transfer_config.kv_connector": "offload.connector",
    "kv_transfer_config.kv_connector_extra_config.cpu_bytes_to_use": "offload.tiers.cpu_dram",
    "kv_transfer_config.kv_connector_extra_config.cpu_bytes_to_use_per_rank": "offload.tiers.cpu_dram",
    "kv_transfer_config.kv_connector_extra_config.lazy_offload": "offload.spec",
    # The connector's own options, as blis-vllm reads them (rules/engineconfig/connector.go
    # ConnectorOptions), under the Deployment's offload.connector_options.
    "kv_transfer_config.kv_connector_extra_config.load_async": "offload.connector_options.load_async",
    "kv_transfer_config.kv_connector_extra_config.lookup_async": "offload.connector_options.lookup_async",
    "kv_transfer_config.kv_connector_extra_config.enable_offload": "offload.connector_options.enable_offload",
    "kv_transfer_config.kv_connector_extra_config.enable_cross_layers_blocks":
        "offload.connector_options.enable_cross_layers_blocks",
    "kv_transfer_config.kv_connector_extra_config.blocks_per_chunk": "offload.connector_options.blocks_per_chunk",
    "kv_transfer_config.kv_load_failure_policy": "offload.connector_options.kv_load_failure_policy",
    "speculative_config.synthetic_acceptance_length": "replay.acceptance_length",
    # The API-server count has no key in the Scenario (blis-schemas states none); `blis replay` takes it as --api-server-count.
    "api_server_count": "replay.api_server_count",
}


def location(path: str) -> str | None:
    """Where a recorded field goes in the scenario; None when the scenario has no place for it."""
    if path in LOCATIONS:
        return LOCATIONS[path]
    if path.startswith("env."):
        return f"engine.env.{path[4:]}"
    return None


# Readings the harness derives that are not engine fields: the router a run was measured behind
# (assess.router_reason grades it) and the per-rank offload figure vLLM prints (_write_offload
# checks the written bytes against it).
DERIVED = ("frontend.router", "offload.per_rank_gib", "offload.world_size")

# The settings the support checks read to find the served checkpoint (support.check), by role.
ROLES = {"model": "model", "model_tag": "model", "served_model_name": "served_model",
         "speculative_config.model": "drafter"}

# A recorded field the Deployment states by the pool's shape rather than by a field: a
# colocated pool both stores and loads KV, which is kv_role kv_both (vllm/config/kv_transfer.py).
POOL_ROLE = {"kv_transfer_config.kv_role": {"kv_both": "colocated"}}

def _yaml_value(v):
    """A recorded value as the scenario states it: a printed float as a float, a bare token as
    its text, everything else as recorded."""
    if isinstance(v, pyrepr.Float):
        return float(v)
    if isinstance(v, pyrepr.Opaque):
        return str(v)
    if isinstance(v, list):
        return [_yaml_value(x) for x in v]
    if isinstance(v, dict):
        return {k: _yaml_value(x) for k, x in v.items()}
    return v


def _flag(v) -> bool:
    """An environment variable's value as vLLM's envs.py reads a boolean one."""
    if isinstance(v, bool):
        return v
    t = str(v).strip().lower()
    if t in ("1", "true"):
        return True
    if t in ("0", "false"):
        return False
    raise ValueError(f"{v!r} is not a boolean")


@dataclass(frozen=True)
class Names:
    """What decide() takes from an engine's naming: the roles its settings play, the readings it derives,
    the pool role a field states, the front-end variable, and where a recorded field goes in the scenario."""
    roles: dict
    pool_role: dict
    derived: tuple
    frontend_env: str | None
    location: object
    translations: dict | None = None        # removed name -> successor (RELEASE_TRANSLATIONS where None)
    value_renames: tuple = ()               # a value an earlier release spelled differently (translate_renamed_values)
    run_release: str | None = None          # the release the run measured, None when its build names none (nightly, custom)
    modelled_release: str | None = None     # the release the scoring simulator models
    layout: dict | None = None              # path -> f(setting, settings) -> (scenario location, value) | None: a field the pool's shape states


@dataclass
class Decided:
    """One point's recorded settings, decided by the engine's field list."""
    settings: dict = field(default_factory=dict)       # path -> Setting
    args: list = field(default_factory=list)           # fidelity args entries (blis filled later)
    reasons: list = field(default_factory=list)
    substitutions: list = field(default_factory=list)  # G2 substitutions named on the point
    mapped: dict = field(default_factory=dict)         # location -> (path, value)
    roles: dict = field(default_factory=dict)          # role -> value (model, served_model)


VLLM_NAMES = Names(ROLES, POOL_ROLE, DERIVED, "env.VLLM_USE_RUST_FRONTEND", location)


def _stated_by_resolution(field_list, path: str) -> bool:
    """Whether a value the engine only resolved may still be written to the scenario: the engine
    models the field, or proves it has no effect. Any other field (not modelled, inert but
    unproven, or unknown to the release) takes only what the run set."""
    import fields as fl
    f = field_list.lookup(path)
    return f is not None and f.status in (fl.MODELLED, fl.PROVEN_INERT)


# A setting the simulated release removed, written as the setting that replaced it: the run ran an earlier vLLM, and the
# name it used is not a field of the release BLIS models. Each entry is (successor field, successor value, the release
# fact it rests on). The point names it a resolved_differs substitution; the successor is then decided like any other.
def _is_true(v) -> bool:
    try:
        return _flag(v) is True
    except ValueError:
        return False


SAME_VALUE = object()      # a translation that renames a field: the successor takes the run's value

_PASS_RENAMED = ("vllm/config/compilation.py PassConfig at v0.10.2 (lines 80-88) and at v0.33.0 (lines 130-140): the field kept its meaning "
                 "(its docstring) and took a new name")
_NOT_A_VLLM_SETTING = "vLLM v0.33.0 never reads it while serving (grep of vllm/ at v0.33.0: only vllm/collect_env.py, a diagnostic)"
_LOG_FLAG = ("--disable-log-requests is not an argument of v0.33.0 (vllm/entrypoints/openai/cli_args.py, vllm/engine/arg_utils.py at "
             "v0.33.0 have no such field); it only switched per-request log lines off, which no price depends on")

RELEASE_TRANSLATIONS = {
    "compilation_config.pass_config.enable_attn_fusion": (
        "compilation_config.pass_config.fuse_attn_quant", SAME_VALUE, lambda v: True,
        "PassConfig.enable_attn_fusion (the attention+quant fusion pass) is fuse_attn_quant; " + _PASS_RENAMED),
    "compilation_config.pass_config.enable_fi_allreduce_fusion": (
        "compilation_config.pass_config.fuse_allreduce_rms", SAME_VALUE, lambda v: True,
        "PassConfig.enable_fi_allreduce_fusion (the FlashInfer allreduce fusion) is fuse_allreduce_rms; " + _PASS_RENAMED),
    "compilation_config.pass_config.enable_noop": (
        "compilation_config.pass_config.eliminate_noops", SAME_VALUE, lambda v: True,
        "PassConfig.enable_noop (no-op elimination) is eliminate_noops, whose default is true; " + _PASS_RENAMED),
    "env.TORCH_CUDA_ARCH_LIST": (None, None, lambda v: True, _NOT_A_VLLM_SETTING),
    "env.VLLM_FLASHINFER_ALLREDUCE_FUSION_THRESHOLDS_MB": (
        None, None, lambda v: True,
        "vLLM v0.33.0 has no such environment variable (vllm/envs.py): the per-world-size thresholds became "
        "PassConfig.fi_allreduce_fusion_max_size_mb (vllm/config/compilation.py:162), a float whose per-capability defaults are "
        "FI_ALLREDUCE_FUSION_MAX_SIZE_MB (vllm/compilation/passes/fusion/allreduce_rms_fusion.py:104-120: capability 100 gives "
        "2 ranks 64 MB, 4 ranks 32, 8 ranks 1; the run's thresholds were 32, 32 and 8 MB). The engine's field list classes the "
        "successor as inert (leave_unset), so the scenario states neither the variable nor the field"),
    "disable_log_requests": (None, None, lambda v: True, _LOG_FLAG),
    "cuda_graph_sizes": (
        "max_cudagraph_capture_size", SAME_VALUE, lambda v: _is_size(v),
        "--cuda-graph-sizes (SchedulerConfig.cuda_graph_sizes, vllm/config/scheduler.py:72-76 at v0.11.0) was removed by v0.11.1 (the "
        "file has no such field at v0.11.1, v0.11.2 or v0.12.0); a single value N meant the capture sizes [1, 2, 4] + range(8, N + 1, 8). "
        "Its successor is the largest capture size, max_cudagraph_capture_size (vllm/config/compilation.py:591-602 at v0.12.0), whose "
        "sizes are the same up to 256 and step by 16 above it, so a value above 256 gives fewer, coarser capture sizes than the run's. "
        "A list of several sizes has no single successor value and is not translated"),
    "attention_config.use_trtllm_ragged_deepseek_prefill": (
        "attention_config.mla_prefill_backend", "TRTLLM_RAGGED", lambda v: _is_true(v),
        "vLLM #42555 (9898f94abe00, 2026-05-14) removed the flag; before it AttentionConfig.__post_init__ migrated a stated "
        "true to mla_prefill_backend TRTLLM_RAGGED when that was unset (vllm/config/attention.py at 9898f94abe00^)"),
    "env.VLLM_USE_FLASHINFER_MOE_FP4": (
        "moe_backend", "flashinfer_trtllm", lambda v: _is_true(v),
        "vLLM #44992 (03878d1c2, deprecations for v0.23 and v0.24) removed the variable; before it a true value on a NVFP4 MoE chose "
        "get_flashinfer_moe_backend(), which maps VLLM_FLASHINFER_MOE_BACKEND latency, the default, to the TRT-LLM kernels on "
        "SM100 (fused_moe/oracle/nvfp4.py:90-102 and quantization/utils/flashinfer_utils.py:233-252 at 42135d689^); "
        "VLLM_FLASHINFER_MOE_BACKEND is not stated by these recipes"),
}


def _is_size(v) -> bool:
    """A single graph size: an integer, or the digits of one (a list of several sizes is not one)."""
    return (isinstance(v, int) and not isinstance(v, bool)) or (isinstance(v, str) and v.strip().isdigit())


def translate_removed(settings: dict, field_list, table: dict | None = None) -> tuple:
    """The settings with each removed name replaced by its successor, and the substitutions that say so. A name is translated
    only when the release's field list lacks it and the successor is not already requested by the run (a successor the engine only resolved, which a log of the later release prints, is replaced by the value the run requested under the old name). An entry whose value is SAME_VALUE
    renames the field: the successor takes the value the run set."""
    out, subs = dict(settings), []
    for path, (new, value, applies, why) in (RELEASE_TRANSLATIONS if table is None else table).items():
        st = settings.get(path)
        if st is None or field_list.lookup(path) is not None or st.conflict is not None:
            continue
        if new is None:
            # A setting no release of the engine reads, named and left out: the successor is nothing (see the entry's why).
            if applies(st.value):
                del out[path]
                subs.append({"kind": "estimated", "subject": path,
                             "detail": f"the run set {path}={st.value!r}; the modelled release has no such setting, and it is "
                                       f"left out of the scenario: {why}"})
            continue
        renames = value is SAME_VALUE or callable(value)
        if not applies(st.value) or (new in settings and settings[new].requested) or (renames and not st.requested):
            continue            # a renamed field the engine only resolved is not a request, so it is not carried over
        del out[path]
        # SAME_VALUE: the run's value. A function: the successor's value for the run's, where the earlier release's
        # values were read differently (mamba_scheduler_strategy "auto" resolved to no_buffer there).
        value = st.value if value is SAME_VALUE else value(st.value) if callable(value) else value
        out[new] = Setting(path=new, value=value, source=st.source, requested=True)
        subs.append({"kind": "resolved_differs", "subject": path,
                     "detail": f"the run's engine release has {path}={st.value!r}; the modelled release removed it and states "
                               f"{new}={value} for it: {why}"})
    return out, subs


_VERSION = re.compile(
    r"v?(?P<nums>\d+(?:\.\d+)*)"
    r"(?:[._-]?(?P<pre>a|alpha|b|beta|rc|c|pre|preview)[._-]?(?P<pren>\d*))?"
    r"(?:(?:[._-]?(?P<postl>post|rev|r)[._-]?(?P<postn>\d*))|-(?P<postd>\d+))?"
    r"(?:[._-]?(?P<dev>dev)[._-]?(?P<devn>\d*))?"
    r"(?:\+.*)?$", re.I)
_PRE_RANK = {"a": 0, "alpha": 0, "b": 1, "beta": 1, "rc": 2, "c": 2, "pre": 2, "preview": 2}


def _release_numbers(v) -> tuple | None:
    """A sort key for a release string such as "0.5.23", "v1.0.0", "1.0.0rc1", "1.0.0.dev0", "1.0.0.post1" or
    "1.0.0+c4af57ff93f3", in PEP 440 precedence: 1.0.0.dev0 < 1.0.0a1 < 1.0.0b1 < 1.0.0rc1 < 1.0.0 < 1.0.0.post1 < 1.0.1.dev0.
    A local label (+...) does not order. None when the string is not a version.

    The rule translate_renamed_values reads from it: a value removed in release R is still accepted by every build that sorts
    before R, so a `.devN` or `rcN` of R (which sorts before R) is an earlier build and gets the rename, and R itself, its
    post-releases and later releases do not. This is SGLang's own order: it publishes no tag between v0.5.23 and v1.0.0, a
    build of main between tags reads as the next version after the highest tag (scripts/release/get_version_tag.py, PEP 440
    ordering of rc and post), and its removal message names the release, not a build ("nsa was removed in SGLang 1.0",
    arg_groups/choices.py removed_choice_message). It is also the only reading the record supports: a run that states the old
    value and served ran on code that accepted it, since code that had removed it refuses it at startup."""
    m = _VERSION.match((v or "").strip())
    if not m:
        return None
    nums = [int(x) for x in m["nums"].split(".")]
    while len(nums) < 3:
        nums.append(0)
    while len(nums) > 3 and nums[-1] == 0:
        nums.pop()
    pre = m["pre"].lower() if m["pre"] else None
    post = m["postl"] is not None or m["postd"] is not None
    inf, ninf = float("inf"), float("-inf")
    if pre is None and not post and m["dev"]:
        pre_key = (ninf, 0)             # PEP 440: a dev build of a release with no pre or post part precedes its pre-releases
    elif pre is None:
        pre_key = (inf, 0)
    else:
        pre_key = (_PRE_RANK[pre], int(m["pren"] or 0))
    post_key = int(m["postn"] or m["postd"] or 0) if post else ninf
    dev_key = int(m["devn"] or 0) if m["dev"] else inf
    return (tuple(nums), pre_key, post_key, dev_key)


def translate_renamed_values(settings: dict, renames, run_release: str | None, modelled_release: str | None) -> dict:
    """The settings with each value the modelled release removed (the same implementation under a new name) replaced by its
    successor, the run's setting carrying the sentence that says so (Setting.translated, which decide() names on the point as
    resolved_differs). A rename row applies only where the modelled release has removed the old value, and not to a run whose own
    release is that release or later: such a run states a value its release would have refused, so it is passed on unchanged and
    the simulator refuses it. A run whose build names no release (a nightly or custom image) did serve with the old value, and a
    release that removed it could not have, so it is an earlier one."""
    out = dict(settings)
    modelled, run = _release_numbers(modelled_release), _release_numbers(run_release)
    for r in renames:
        removed = _release_numbers(r["removed_in"])
        if modelled is None or modelled < removed or (run is not None and run >= removed):
            continue
        for path in r["fields"]:
            st = settings.get(path)
            if st is None or st.conflict is not None or st.value != r["from"]:
                continue
            out[path] = replace(st, value=r["to"], translated=(
                f"{path} {r['from']} -> {r['to']} (renamed in SGLang {r['renamed_in']}, removed in {r['removed_in']}; "
                f"the same backend): {r['why']}"))
    return out


_TOKEN = re.compile(r"[A-Za-z0-9_.+:/\-]+")


def mode_value_fits(field_list, name: str, value) -> bool:
    """Whether an approximation's mode value can be written as the setting `name`: a value the field list's own value classes
    cover where it states them; else (a field the engine does not model has none) a plain value, a boolean, a number or a
    token such as `auto` or `flashinfer_nvlink_one_sided`, never a sentence."""
    import fields as fl
    f = field_list.lookup(name)
    if f is not None and f.value_classes is not None:
        return fl.covers(value, f.value_classes)
    if isinstance(value, (bool, int, float)):
        return True
    return isinstance(value, str) and _TOKEN.fullmatch(value) is not None


def decide(settings: dict[str, Setting], field_list, part: str | None = None, facts_of=None,
           names: "Names | None" = None) -> Decided:
    """Decide every recorded setting by the engine's fields.json (design §11.2, State and Decide).

    A setting two same-stage sources disagree on is a conflict (value_conflict). Every recorded
    value the scenario has a place for is copied there unchanged: the passed value where the run
    passed one, else the resolved one. Each field the run set is decided by fields.decide: a field
    the release lacks is field_not_in_release, a not-modelled field with no estimation rule is
    field_not_modelled, one with a rule takes it (left unset, or the stated substitute) and is
    named on the point, and an inert-unproven one is named as an interim status. A field the run
    set that the field list calls modelled, but the scenario has no place for, is a setting the
    written scenario lost (setting_differs): the harness cannot state what the run did."""
    import fields as fl
    nm = names or VLLM_NAMES
    ROLES, POOL_ROLE, DERIVED, FRONTEND_ENV, location = nm.roles, nm.pool_role, nm.derived, nm.frontend_env, nm.location
    settings, translated = translate_removed(settings, field_list, nm.translations)
    if nm.value_renames:
        settings = translate_renamed_values(settings, nm.value_renames, nm.run_release, nm.modelled_release)
    d = Decided(settings=settings)
    d.substitutions.extend(translated)
    for path, st in sorted(settings.items()):
        if path in DERIVED or path.startswith(LOG_PREFIX):
            continue
        if path in ROLES:
            d.roles[ROLES[path]] = st.value
        if path in POOL_ROLE:
            if st.value is not None and POOL_ROLE[path].get(st.value) != "colocated":
                d.reasons.append(f"setting_differs:{path}")
            continue
        rec = {"arg": path, "measured": _record_value(st.value), "source": st.source}
        if st.occurrences > 1:
            rec["occurrences"] = st.occurrences
        if st.conflict is not None:
            d.reasons.append(f"conflict:{path}")
            d.args.append({"arg": path, "measured": None, "source": st.source, "blis": None, "match": "conflict",
                           "values": [_record_value(v) for v in st.conflict]})
            continue
        estimated = None
        if st.translated:
            # A setting the run made under an earlier release's name is the run's own setting in this release's field: a
            # resolved_differs (G2). other_release is the grade's own band for the ENGINE release (grade.grade names it).
            d.substitutions.append({"kind": "resolved_differs", "subject": path, "detail": st.translated})
        if st.requested and st.value is not None and nm.layout and path in nm.layout:
            placed = nm.layout[path](st, settings)
            if placed is not None:
                # The field is stated by the pool's layout, not as an engine key (SGLang's ep_size is the pool's expert parallelism).
                d.mapped[placed[0]] = (path, placed[1])
                d.args.append({**rec, "blis_field": placed[0], "_value": placed[1]})
                continue
        if st.requested:
            dec = fl.decide(field_list, path, set_by_run=True)
            if dec.g5:
                # A field with no exact stand-in may name the execution mode it is priced as, for named values and parts
                # (estimation.approximates): the point is priced with that mode and names the substitution.
                f_ = field_list.lookup(path)
                appr = None
                if dec.g5["code"] == "field_not_modelled" and f_ is not None and f_.estimation.get("approximates"):
                    facts = facts_of(st.value, settings) if facts_of else {"value": st.value}
                    appr = fl.approximate(f_.estimation, facts)
                if appr is None:
                    d.reasons.append(f"{dec.g5['code']}:{path}")
                    continue
                unfit = [f2 for f2, v2 in sorted(appr["mode"].items()) if v2 is not None and not mode_value_fits(field_list, f2, v2)]
                if unfit:
                    # A mode value the field list's own value classes do not accept (or, for a field with none, that is not a value
                    # at all, such as a sentence) is not written into the engine block.
                    d.reasons += [f"field_unclassified:{f2}" for f2 in unfit]
                    continue
                mode = json.dumps(appr["mode"], sort_keys=True)
                d.substitutions.append({"kind": "execution_mode", "subject": path,
                                        "detail": f"priced as {mode}: {appr['differs']} ({appr['evidence']})"})
                d.args.append({**rec, "blis": None, "match": "approximated", "note": d.substitutions[-1]["detail"]})
                for f2, v2 in sorted(appr["mode"].items()):
                    if v2 is None:
                        continue    # the mode is the field left unset, as the engine's own choice
                    sub = location(f2)
                    if sub is None:
                        d.reasons.append(f"setting_differs:{f2}")
                    else:
                        d.mapped[sub] = (f2, v2)
                continue
            if dec.substitution and dec.substitution["kind"] == "estimated":
                est = field_list.lookup(path).estimation
                if "valid_when" in est:
                    # The engine states when its stand-in is exact; the dashboard supplies the facts and asks the evaluator.
                    facts = facts_of(st.value, settings) if facts_of else {"value": st.value}
                    if not fl.exact(est, facts):
                        d.reasons.append(f"field_not_modelled:{path}")
                        continue
            if dec.substitution:
                d.substitutions.append(dec.substitution)
                if dec.substitution["kind"] == "estimated":
                    estimated = field_list.lookup(path).estimation
        loc = location(path)
        if loc in MODELLED_ONLY and not ((field_list.lookup(path) or fl.Field("", "", "", {}, {})).status == fl.MODELLED):
            loc = None      # the engine block of an older release has no such key
        if estimated is not None:
            # The field's estimation rule decides what the scenario states for it, not the run.
            d.args.append({**rec, "blis": None, "match": "approximated",
                           "note": d.substitutions[-1]["detail"]})
            if estimated["rule"] == fl.SUBSTITUTE:
                for f, v in sorted(estimated["setting"].items()):
                    sub = location(f)
                    succ = field_list.lookup(f)
                    if sub is not None:
                        d.mapped[sub] = (f, v)
                    elif succ is not None and succ.status in (fl.PROVEN_INERT, fl.INERT_UNPROVEN):
                        # A successor the engine calls inert has no place in the scenario because it changes nothing
                        # the simulation prices; the substitution's detail names it, so it is not a lost setting.
                        d.args.append({"arg": f, "measured": None, "source": st.source, "blis": None, "match": "inert"})
                    else:
                        d.reasons.append(f"setting_differs:{f}")
            continue
        if st.value is None:
            continue    # None is "let the engine decide": nothing to copy
        if loc is None:
            f = field_list.lookup(path)
            if (st.requested or _stated_by_resolution(field_list, path)) and f is not None \
                    and f.status == fl.MODELLED and path not in ROLES:
                # The engine models it, so the scenario must state it, whether the run passed it or
                # the engine only resolved it (design 11.2): a scenario with no place for it lost a setting.
                d.reasons.append(f"setting_differs:{path}")
            elif st.requested or _stated_by_resolution(field_list, path):
                d.args.append({**rec, "blis": None, "match": "inert"})
            else:
                d.args.append({**rec, "blis": None, "match": "resolved_not_stated"})
            continue
        if not st.requested and not _stated_by_resolution(field_list, path):
            # The engine printed this value as its own resolution (a default, an architecture's
            # choice), and the run did not set it. The scenario states only what the run set for a
            # field the engine does not model: copying the printed default would hand the kernel a
            # stated value it must refuse or price (design 11.2). The point records the value.
            d.args.append({**rec, "blis": None, "match": "resolved_not_stated"})
            continue
        if loc.startswith("engine.env."):
            f = field_list.lookup(path)
            if f is not None and f.status in (fl.PROVEN_INERT, fl.INERT_UNPROVEN):
                # The engine reads only the environment variables it models and refuses any other key
                # of the block (blis-vllm: "is not read by this engine"), so a variable the field list
                # calls inert is recorded on the point and not stated in the scenario.
                d.args.append({**rec, "blis": None, "match": "inert"})
                continue
        if loc.startswith("engine.env.") and isinstance(st.value, bool) and path != FRONTEND_ENV:
            # vLLM's deprecation warning shows the variable was set, not its value.
            d.reasons.append(f"required_setting_missing:{path}")
            continue
        value = _yaml_value(st.value)
        if path == FRONTEND_ENV:
            # The engine block states the front end as the variable itself, "1" or "0", as vLLM reads
            # it (the engine refuses the key `frontend` and asks for this form). The server log's
            # "Launching Rust frontend" line is the evidence it was 1.
            try:
                value = ENV_FLAG[_flag(value)]
            except ValueError:
                d.reasons.append(f"conflict:{path}")
                continue
        prior = d.mapped.get(loc)
        if prior is not None and _canon(prior[1]) != _canon(value):
            # Two spellings of one setting (max_cudagraph_capture_size and compilation_config's)
            # that record different values.
            d.reasons.append(f"conflict:{path}")
            continue
        d.mapped[loc] = (path, value)
        d.args.append({**rec, "blis_field": loc, "_value": value})
    _log_resolved(d, settings, field_list, facts_of, location)
    d.args.sort(key=lambda a: a["arg"])
    d.reasons = sorted(set(d.reasons))
    return d


# The backend the engine's own start-up lines name, set against what the scenario can say (design 11.2, 11.3).
# A value the run passed is decided by the loop above and is compared here with what the engine ran. A value the run did not
# pass is the engine's choice for the part and the quantisation; the point records it in one of three ways, never silently:
#   stated         the field's estimation lists the value for this part (`approximates.when`), so the scenario states it
#                  (moe_backend only: the engine block has no attention backend) and the point names the execution mode;
#   named          the field takes no such value, or the engine does not model the field: the scenario is left unset and
#                  the point names an `estimated` substitution that says which backend the run used and that BLIS does not
#                  price it ("backend not modelled"), so a score against another backend is visible on the point;
#   not read       the log is only partly kept (files_complete false): nothing is inferred from it, and the arg says so.
STATE_COVERED_BACKENDS = True


def _backend_word(v) -> str:
    return str(v).strip().lower().replace("-", "_")


def _log_resolved(d: "Decided", settings: dict, field_list, facts_of, location) -> None:
    import fields as fl
    if LOG_INCOMPLETE in settings:
        for name in LOG_BACKENDS:
            if field_list.lookup(name) is not None and not (name in settings and settings[name].requested):
                d.args.append({"arg": name, "measured": None, "source": "engine_line", "blis": None, "match": "resolved_not_stated",
                               "note": "the server log is only partly kept (files_complete false): not read"})
        return
    for name in LOG_BACKENDS:
        got = settings.get(LOG_PREFIX + name)
        f = field_list.lookup(name)
        if got is None or got.value is None or f is None:
            continue
        value = _backend_word(got.value)
        passed = settings.get(name)
        if passed is not None and passed.requested and passed.value is not None and _backend_word(passed.value) != "auto":
            # "auto" asks the engine to pick: the log's backend is the answer, not a difference from the request.
            if _backend_word(passed.value) != value:
                d.substitutions.append({"kind": "resolved_differs", "subject": name,
                                        "detail": f"the run passed {passed.value}; its server log shows the engine ran {value}"})
            continue
        rec = {"arg": name, "measured": value, "source": "engine_line"}
        # One row per field: the log's reading replaces a loop row that left the same field unstated.
        d.args[:] = [a for a in d.args if not (a.get("arg") == name and a.get("match") == "resolved_not_stated")]
        est = f.estimation
        if est.get("approximates") and f.status != fl.MODELLED:
            facts = facts_of(value, settings) if facts_of else {"value": value}
            appr = fl.approximate(est, facts)
            sub = location(name)
            if appr is not None and STATE_COVERED_BACKENDS and sub is not None and mode_value_fits(field_list, name, value):
                d.substitutions.append({"kind": "execution_mode", "subject": name,
                                        "detail": f"the run's log shows {value}; priced as {json.dumps(appr['mode'], sort_keys=True)}: "
                                                  f"{appr['differs']} ({appr['evidence']})"})
                d.args.append({**rec, "blis_field": sub, "blis": None, "match": "approximated",
                               "note": d.substitutions[-1]["detail"]})
                d.mapped[sub] = (name, value)
                continue
        d.substitutions.append({"kind": "estimated", "subject": name,
                                "detail": f"backend not modelled: the run's log shows {value}, which BLIS does not price "
                                          f"({name} is {f.status} in the engine's field list); the experts or attention are "
                                          "priced as the engine resolves the field when it is unset"})
        d.args.append({**rec, "blis": None, "match": "approximated", "note": d.substitutions[-1]["detail"]})


# ------------------------------------------------------------------ the scenario BLIS is handed

# A scenario of more than one node needs a fabric class (the cluster states it) and the registry's
# fabric efficiency: without cost-model-fabric the kernel prices a handoff or cross-node collective at
# the catalog's nominal rate, 23% fast on ib-400g. The class belongs to the user's scenario (design 2.2,
# SUB-3). No launch configuration, recipe or runners.yaml of InferenceX names it (runners.yaml lists RDMA
# devices, ports and the GID index of a cluster, not InfiniBand against Ethernet nor a line rate; the
# srt-slurm recipes set UCX_TLS and NCCL_SOCKET_IFNAME). A class a record states is used as recorded. Otherwise
# the point carries an `estimated` substitution naming how the class was chosen, from this order:
#   1. the fabric InferenceX publishes for the chip SKU (DOCUMENTED_FABRIC), cited on the point;
#   2. the default class, for a chip nothing documents.
# THE SWITCH. FABRIC_WHEN_UNRECORDED = "refuse" makes the point G5 value_not_recorded:cluster.fabric instead.
FABRIC_COEFFICIENT = "cost-model-fabric"
FABRIC_WHEN_UNRECORDED = "assume"          # "assume" (labelled, cited) or "refuse" (G5 value_not_recorded:cluster.fabric)
FABRIC_SUBJECT = "cluster.fabric"
DEFAULT_ASSUMED_FABRIC = "ib-400g"
# What InferenceX documents about its scale-out network per chip SKU: the "Chip Specifications & Comparison" page, columns
# "Scale-out BW per chip", "Scale-out tech" and "NIC". Fetched 2026-11-12 (sha256 of the HTML below); the page carries no revision.
DOCUMENTATION = ("https://inferencex.semianalysis.com/gpu-specs (fetched 2026-11-12, sha256 "
                 "f9ca3c284ebe0c7c8489611996f22ffcedd8fba562b55106f61f1e29a7ab25d8)")
# chip -> (the documented technology, the documented line rate per chip in Gb/s, the NIC). The page lists the MI300X class
# too; the catalog names none of them, so they are here only so a later catalog part finds its entry.
DOCUMENTED_FABRIC = {
    "h100": ("RoCEv2 Ethernet", 400, "ConnectX-7 2x200GbE"),
    "h200": ("InfiniBand NDR", 400, "ConnectX-7 400G"),
    "b200": ("gIB RoCEv2 Ethernet", 400, "ConnectX-7 400GbE"),
    "b300": ("RoCEv2 Ethernet", 800, "ConnectX-8 2x400GbE"),
    "gb200-nvl72": ("InfiniBand NDR", 400, "ConnectX-7 400G"),
    "gb300": ("InfiniBand XDR", 800, "ConnectX-8 800G"),
    "mi300x": ("RoCEv2 Ethernet", 400, "Pollara 400GbE"),
    "mi325x": ("RoCEv2 Ethernet", 400, "Pollara 400GbE"),
    "mi355x": ("RoCEv2 Ethernet", 400, "Pollara 400GbE"),
}
# The catalog's fabric classes by (technology family, line rate Gb/s): networks/ib-400g, ib-800g (InfiniBand). A documented
# fabric of another family at the same line rate (RoCE 400G, 800G) has no class of its own yet (blis-substrate#50/#51).
CATALOG_FABRIC = {("InfiniBand", 400): "ib-400g", ("InfiniBand", 800): "ib-800g"}
_EFFICIENCY_NOTE = ("the registry's fabric efficiency for the class is the ib-400g value carried over (assumed, not measured)")


def assumed_fabric(hardware: str | None) -> tuple[str, dict]:
    """The fabric class a chip gets when no record states one, and the `estimated` substitution that names it. The fabric
    InferenceX documents for the chip is cited; a chip it does not document gets the default class."""
    doc = DOCUMENTED_FABRIC.get(hardware or "")
    if doc is None:
        cls = DEFAULT_ASSUMED_FABRIC
        why = (f"no source documents the fabric of a {hardware or 'unnamed'} cluster, so the default class {cls} is assumed; the "
               f"real fabric may be slower or faster, and the class sets the nominal cross-node rate")
    else:
        tech, gbps, nic = doc
        family = "InfiniBand" if tech.startswith("InfiniBand") else "RoCE"
        exact = CATALOG_FABRIC.get((family, gbps))
        cls = exact or CATALOG_FABRIC[("InfiniBand", gbps)]
        if family == "InfiniBand":
            why = (f"documented by InferenceX: {tech}, {gbps} Gb/s per chip, {nic} ({DOCUMENTATION}); the catalog class {cls} is that "
                   f"fabric{'; ' + _EFFICIENCY_NOTE if cls == 'ib-800g' else ''}")
        else:
            why = (f"documented by InferenceX: {tech}, {gbps} Gb/s per chip, {nic} ({DOCUMENTATION}); the catalog has no RoCE class "
                   f"of that rate, so {cls}, the class of the same line rate, stands in (assumed, labelled): the nominal rate is the "
                   f"documented one, and the RoCE efficiency is not measured, so the registry's {cls} value is carried over")
    return cls, {
        "kind": "estimated", "subject": FABRIC_SUBJECT,
        "detail": f"the run's inter-node fabric class is recorded by no launch configuration or recipe; {cls} is assumed ({why}), "
                  f"so a cross-node transfer is priced at that class's nominal rate times the registry's fabric efficiency"}


def fabric_for(recorded: str | None, hardware: str | None) -> tuple[str | None, list[dict], list[str]]:
    """The fabric class of a multi-node cluster, the substitutions that name how it was found, and the G5 reasons.
    A recorded class is used as recorded. Otherwise FABRIC_WHEN_UNRECORDED decides: assume (the documented or default class and
    its named substitution) or refuse (no class, the reason value_not_recorded:cluster.fabric)."""
    if recorded:
        return recorded, [], []
    if FABRIC_WHEN_UNRECORDED == "assume":
        cls, sub = assumed_fabric(hardware)
        return cls, [sub], []
    return None, [], [f"value_not_recorded:{FABRIC_SUBJECT}"]


def recorded_fabric(launch: dict | None) -> str | None:
    """The fabric class a run's launch configuration records (resources.fabric), or None. No
    InferenceX launch configuration records one today; the reader is here so that a record, when
    one exists, is used and not overwritten by the assumed class."""
    f = ((launch or {}).get("resources") or {}).get("fabric") if isinstance(launch, dict) else None
    return f if isinstance(f, str) and f else None


COEFFICIENTS = ["cost-model-primitives", "cost-model-collectives", "cost-model-host-overheads",
                "cost-model-attention", "cost-model-recurrent", "cost-model-memory"]


@dataclass
class Part:
    """A catalog hardware part (catalog/hardware/<name>.yaml)."""
    name: str


def _set(d: dict, dotted: str, value):
    keys = dotted.split(".")
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = value


@dataclass
class Built:
    scenario: dict = field(default_factory=dict)      # the Scenario document
    deployment: dict = field(default_factory=dict)    # the Deployment document
    acceptance_length: str | None = None              # --speculative-acceptance-length
    api_server_count: str | None = None               # --api-server-count: the count the run stated
    gpus: int = 0
    reasons: list = field(default_factory=list)
    substitutions: list = field(default_factory=list)  # estimates of values the run did not record
    node_source: str | None = None                    # where the scenario's gpus_per_node came from
    vllm_names: bool = False                          # the engine block is written in vLLM's own names
    thinking: str | None = None                       # the workload's thinking mode where the run recorded it
    fallback_category: str | None = None              # the acceptance profile's category taken in place of the workload's
    acceptance_from_log: bool = False                 # acceptance_length is the server log's realised mean, not a run setting


FRONTEND_ENV = "env.VLLM_USE_RUST_FRONTEND"
ENV_FLAG = {True: "1", False: "0"}   # a boolean environment variable as the engine block writes it


def requested_values(settings: dict) -> dict:
    """The values the run set, by path, as the G1 value-class check reads them. A boolean environment
    variable the run wrote as text ("1") is read as vLLM's envs.py reads it, so the check compares the
    class "true" and not the text."""
    out = {}
    for p, s in settings.items():
        if not s.requested or s.value is None:
            continue
        v = s.value
        if p == FRONTEND_ENV:
            try:
                v = _flag(v)
            except ValueError:
                pass
        out[p] = v
    return out


def recorded_node_size(launch: dict | None) -> int | None:
    """The GPUs in one node as the run's launch configuration recorded them
    (resources.gpus_per_node), or None. Never a rank count: the GPUs a run used are not the GPUs
    of its node (tp=2 on an 8-GPU server)."""
    gpn = ((launch or {}).get("resources") or {}).get("gpus_per_node") if isinstance(launch, dict) else None
    return gpn if isinstance(gpn, int) and not isinstance(gpn, bool) and gpn > 0 else None


def build(d: Decided, *, name: str, model: str, part: Part, field_list,
          catalog_node_size: int | None, node: ir.NodeSize, draft_model: str | None = None,
          launch_config: dict | None = None, engine_kind: str = "vllm") -> Built:
    """The Scenario + Deployment for one point, from the decided settings.

    Only what the run recorded is written, under the engine's own names (LOCATIONS), and the
    substitute an estimation rule states. The scenario names the engine kind and no release or
    commit: the scoring build fixes them (stack.json) and its Result records them (LIF-6, SIM-1,
    design §11.2). A setting no source recorded is left
    unset, so the engine resolves it (X19); the dashboard holds no list of the settings an
    engine needs (design §11.1). If the engine refuses the scenario for want of one, score.py
    maps its refusal to value_not_recorded, naming the field. The cluster holds the run's own
    GPUs (one engine replica).

    Node size (design §2.2, SUB-3). A chip whose catalog entry fixes GPUs per node
    (`catalog_node_size`) has it taken from the entry, so the scenario states none. For another
    chip the scenario states `node.gpus_per_node`, decided by inferencex_runners.resolve: the
    launch configuration's, else InferenceX's runner table. If it is unknown the point is G5
    value_not_recorded, or value_conflict where the two sources differ, and no size is invented.
    A later record the table supplied is named as a G2 substitution.

    engine_kind is the engine the run executed, written as engine: {kind}. The ranks of an SGLang run are tp x pp (x dp when attention is not
    data-parallel): with enable_dp_attention the data-parallel groups divide the tensor-parallel ranks."""
    import fields as fl
    b = Built()
    acc = d.mapped.get("replay.acceptance_length")
    if acc is not None:
        b.acceptance_length = str(d.settings[acc[0]].value)
    asc = d.mapped.get("replay.api_server_count")
    if asc is not None:
        b.api_server_count = str(d.settings[asc[0]].value)
    pool = {"role": "colocated", "nodes": 1, "parallel": {}, "engine": {}}
    dep = {"kind": "Deployment", "name": name, "pools": [pool]}
    offload = {}
    lb_flags = []
    for loc, (path, value) in sorted(d.mapped.items()):
        top = loc.split(".")[0]
        if loc in ("replay.acceptance_length", "replay.api_server_count"):
            continue
        if top == "dp_lb":
            if value is True:
                lb_flags.append(path)
            continue
        if top == "offload":
            offload[loc] = (path, value)
            continue
        if loc.startswith("engine.env."):
            pool["engine"].setdefault("env", {})[loc[len("engine.env."):]] = str(value)
            continue
        _set(pool, loc, value)
    par = pool["parallel"]
    if len(lb_flags) > 1:
        # vLLM refuses two launch modes at once (the run could not have started), so the record disagrees with itself.
        b.reasons.append(f"conflict:{lb_flags[0]}")
    elif lb_flags:
        # A flag the run left false is the default, internal, which the Deployment states by omitting the key.
        par["data_parallel_load_balancing"] = "hybrid" if lb_flags[0] == "data_parallel_hybrid_lb" else "external"
    # Parallelism from the run: the resolved engine config always states tp/pp/dp, so a
    # missing one means the log couldn't be read, not a default.
    for k in ("tp", "pp", "dp"):
        if k not in par:
            b.reasons.append(f"required_setting_missing:parallel.{k}")
            par[k] = 1
    # enable_expert_parallel is written only when the run recorded it (X19): vLLM prints it only
    # when it differs from the default, so an unrecorded one is left to the engine.
    eng = pool["engine"]
    spec = eng.get("speculative")
    if spec is not None and draft_model is not None:
        # The run named a draft checkpoint (speculative_config.model); the engine block names it by
        # its catalog entry (blis-vllm testdata/scenarios/muse-h100-pp2tp8-dspark.yaml: draft_model).
        spec["draft_model"] = draft_model
    if spec is not None and spec.get("rejection_sample_method") == "synthetic":
        # vLLM takes the acceptance of synthetic rejection sampling from synthetic_acceptance_length
        # and refuses the method without one (vllm/config/speculative.py:575). The run's length is the
        # replay's acceptance (LOCATIONS); the engine block states it too, which is the form the engine
        # accepts the method in.
        if b.acceptance_length is None:
            b.reasons.append("required_setting_missing:speculative_config.synthetic_acceptance_length")
        else:
            spec["synthetic_acceptance_length"] = float(b.acceptance_length)
    if spec is not None and set(spec) >= {"method"} and "num_spec_tokens" not in spec:
        b.reasons.append("required_setting_missing:speculative_config.num_speculative_tokens")
    if offload:
        b.reasons += _write_offload(dep, offload, d, par)
    ranks = par["tp"] * par["pp"] * par["dp"] * par.get("pcp", 1)
    if engine_kind == "sglang" and eng.get("enable_dp_attention") is True:
        ranks = par["tp"] * par["pp"]
    b.gpus = ranks
    cluster = {"hardware": part.name}
    per_node = catalog_node_size
    if per_node is None:
        per_node = node.gpus_per_node
        if node.reason is not None:
            b.reasons.append(f"{node.reason['code']}:{node.reason['subject']}")
            per_node = ranks      # only to size the placeholder; the point is already not scored
        else:
            cluster["gpus_per_node"] = per_node
            b.node_source = node.provenance
            if node.substitution is not None:
                b.substitutions.append(node.substitution)
    cluster["nodes"] = max(1, -(-ranks // per_node))
    pool["nodes"] = cluster["nodes"]
    coefficients = list(COEFFICIENTS)
    if cluster["nodes"] > 1:
        fabric, fabric_subs, fabric_reasons = fabric_for(recorded_fabric(launch_config), cluster["hardware"])
        b.substitutions.extend(fabric_subs)
        b.reasons.extend(fabric_reasons)
        if fabric is not None:
            cluster["fabric"] = fabric
            coefficients.append(FABRIC_COEFFICIENT)
    # The engine kind alone: the build fixes the release and commit, and a version field is refused (SIM-1).
    b.scenario = {"kind": "Scenario", "name": name, "engine": {"kind": engine_kind},
                  "model": model, "coefficients": coefficients, "cluster": cluster}
    if engine_kind == "vllm" and names_are_vllms(field_list):
        pool["engine"] = to_vllm_block(pool["engine"])
        b.vllm_names = True
    b.deployment = dep
    return b


def _write_offload(dep: dict, offload: dict, c: Decided, par: dict) -> list[str]:
    """The Deployment offload block from the run's kv_transfer_config. BLIS's tier bytes are
    per engine (one data-parallel rank's engine); vLLM's cpu_bytes_to_use is server-wide and
    divided by the engine's world size, unless cpu_bytes_to_use_per_rank states it per rank.
    The engine line vLLM prints (per_rank=…, world_size=…) is the resolved figure, so it is
    preferred when present."""
    conn = offload.get("offload.connector", (None, None))[1]
    if conn is None:
        return ["required_setting_missing:kv_transfer_config.kv_connector"]
    world = par["tp"] * par["pp"] * par.get("pcp", 1)
    per_rank = None
    pr = c.settings.get("kv_transfer_config.kv_connector_extra_config.cpu_bytes_to_use_per_rank")
    total = c.settings.get("kv_transfer_config.kv_connector_extra_config.cpu_bytes_to_use")
    try:
        if pr is not None and pr.conflict is None:
            per_rank = _bytes(pr.value)
        elif total is not None and total.conflict is None:
            per_rank = _bytes(total.value) // world
    except ValueError:
        return ["conflict:kv_transfer_config.kv_connector_extra_config.cpu_bytes_to_use"]
    if per_rank is None:
        return ["required_setting_missing:kv_transfer_config.kv_connector_extra_config.cpu_bytes_to_use"]
    logged = c.settings.get("offload.per_rank_gib")
    if logged is not None:
        if logged.conflict is not None:
            return ["conflict:offload.per_rank_gib"]
        # vLLM prints the per-rank figure to two decimals of GiB.
        if abs(float(logged.value) - per_rank / 1024 ** 3) > 0.005:
            return ["conflict:kv_transfer_config.kv_connector_extra_config.cpu_bytes_to_use"]
    # BLIS's tier is the engine's: the world-size ranks of one engine share it.
    block = {"connector": conn, "tiers": [{"tier": "cpu_dram", "bytes": per_rank * world}]}
    lazy = offload.get("offload.spec", (None, None))[1]
    if lazy is not None and conn == "SimpleCPUOffloadConnector":
        block["spec"] = "lazy" if lazy else "eager"
    opts = {loc.rsplit(".", 1)[1]: v for loc, (_, v) in sorted(offload.items())
            if loc.startswith("offload.connector_options.")}
    if opts:
        block["connector_options"] = opts
    dep["offload"] = block
    return []


def _bytes(v) -> int:
    """A byte count as printed: an int, or a float with no fractional part."""
    f = float(v)
    if f != int(f) or f <= 0:
        raise ValueError(f"{v!r} is not a whole number of bytes")
    return int(f)


def to_yaml(b: Built, header: list[str]) -> str:
    """The scenario file: header comments, then the Scenario and Deployment documents."""
    import yaml
    lines = [f"# {h}" if h else "#" for h in header]
    body = yaml.safe_dump(b.scenario, sort_keys=False, default_flow_style=None, width=1000)
    body += "---\n" + yaml.safe_dump(b.deployment, sort_keys=False, default_flow_style=None, width=1000)
    return "\n".join(lines) + ("\n" if lines else "") + body


# The fields a disaggregated or multi-node run's recorded settings state its topology by (design
# §11.4): the KV transfer config (role, connector) and the parallel sizes. They go through the
# same Decide step as every other field; the dashboard does not classify them.
TOPOLOGY_PREFIXES = ("kv_transfer_config.",)
TOPOLOGY_FIELDS = tuple(f for f, loc in LOCATIONS.items() if loc.startswith("parallel."))
KV_ROLE = "kv_transfer_config.kv_role"


def topology_paths(launch_config: dict | None, args: "Reading") -> list[str]:
    """The topology fields the run records, in any role of the launch config or in the logged
    arguments."""
    paths = set()
    for role in ((launch_config or {}).get("roles") or {}).values():
        for flag, v in ((role or {}).get("args") or {}).items():
            key = str(flag).replace("-", "_")
            for k in flatten(_arg_value(v), key):
                paths.add(k)
    paths |= set(args.values)
    return sorted(p for p in paths if p.startswith(TOPOLOGY_PREFIXES) or p in TOPOLOGY_FIELDS)


def topology_reasons(launch_config: dict | None, args: "Reading", field_list) -> list[str]:
    """Why a disaggregated or multi-node run is not scored as one colocated engine.

    Its recorded topology fields are decided by the engine's fields.json: a field the engine
    classifies not_modelled (with no rule) is `field_not_modelled:<field>`, one the release lacks
    `field_not_in_release`. A run that records no kv_transfer_config field is
    `value_not_recorded` for kv_transfer_config.kv_role. A run whose topology fields are all modelled cannot be written as
    the colocated pool this harness builds: the list is returned empty and the caller names
    `topology_unsupported` (score.py)."""
    import fields as fl
    paths = topology_paths(launch_config, args)
    out = []
    if not any(p.startswith(TOPOLOGY_PREFIXES) for p in paths):
        # Parallel sizes alone do not say how the engines are split: the role is still needed.
        out.append(f"required_setting_missing:{KV_ROLE}")
    for p in paths:
        dec = fl.decide(field_list, p, set_by_run=True)
        if dec.g5:
            out.append(f"{dec.g5['code']}:{p}")
    return sorted(out)


# ------------------------------------------------------------------ the acceptance a run realised

_SPEC_LINE = re.compile(r"SpecDecoding metrics: Mean acceptance length: ([0-9.]+).*?Drafted: ([0-9]+) tokens")


def realised_acceptance(log: str) -> dict | None:
    """The mean acceptance length the vLLM server logged while it served (its periodic
    "SpecDecoding metrics: Mean acceptance length: X, ... Drafted: D tokens" lines), or None when
    the log has none. The figure is the mean of the lines' lengths weighted by the tokens each
    interval drafted, which is the length over all drafts when the draft length is fixed. The log
    covers the server's whole life, warm-up and any other client included, so it is the run's
    realised acceptance only to that extent; `lines` and `drafted_tokens` say how much it rests on.
    Idle intervals (nothing drafted) are skipped."""
    total = weighted = 0.0
    lines = 0
    for m in _SPEC_LINE.finditer(log):
        drafted = int(m.group(2))
        if drafted <= 0:
            continue
        lines += 1
        total += drafted
        weighted += float(m.group(1)) * drafted
    if not lines:
        return None
    return {"mean_acceptance_length": round(weighted / total, 3), "log_lines": lines, "drafted_tokens": int(total)}


ACCEPTANCE_FIELD = "speculative_config.synthetic_acceptance_length"
_THINKING_PATHS = ("default_chat_template_kwargs.thinking_mode", "default_chat_template_kwargs.enable_thinking",
                   "default_chat_template_kwargs.thinking")
_THINKING_ON = {"enabled", "enable", "on", "true", "high", "medium", "low"}
_THINKING_OFF = {"disabled", "disable", "off", "false", "none"}


def engine_takes_acceptance(field_list) -> bool:
    """Whether the engine models the field that states a speculative run's acceptance length, so the
    log's realised mean may be pinned in its place (dashboard #59). A list that does not model it
    leaves the acceptance to the registry's profile, and the log's figure is only recorded."""
    import fields as fl
    f = field_list.lookup(ACCEPTANCE_FIELD)
    return f is not None and f.status == fl.MODELLED


_REASONING_PARSER_PATHS = ("reasoning_parser", "structured_outputs_config.reasoning_parser")


def recorded_reasoning_parser(settings: dict) -> str | None:
    """The reasoning parser the run's server was started with, or None. Only a value the run passed
    counts: the resolved configuration prints an empty one for a server that runs none."""
    for path in _REASONING_PARSER_PATHS:
        st = settings.get(path)
        if st is not None and st.requested and st.conflict is None and isinstance(st.value, str) and st.value:
            return st.value
    return None


def recorded_thinking(settings: dict) -> str | None:
    """"on" or "off" when the run's server recorded the workload's thinking mode (the chat template
    kwargs it was started with), else None. Never inferred from a reasoning parser or a model name."""
    for path in _THINKING_PATHS:
        st = settings.get(path)
        if st is None or st.value is None or st.conflict is not None:
            continue
        v = str(st.value).strip().lower()
        if v in _THINKING_ON:
            return "on"
        if v in _THINKING_OFF:
            return "off"
    return None
