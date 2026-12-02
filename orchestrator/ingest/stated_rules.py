"""Rules for a setting the run stated and the engine's field list does not model (design §11.2).

`settings.decide` refuses a stated, not-modelled field that has no estimation rule (G5 field_not_modelled). Three small
tables, each row with the public source it rests on, say which of those the point may still be scored with. Nothing here is
a blanket switch: a field that is in no table keeps the engine's classification, and field_unclassified and
field_not_in_release behave as before.

    CARRIED      the engine's Resolve reads and prices the field when it is stated, although its field list still
                 marks it not_modelled. The value is written to the engine block as the run set it, and the point
                 names that it was.
    NOT_CARRIED  the engine does not read or price the field. The value is not written (the engine refuses a key
                 outside what it models), and the point names it: `stated, not carried: <name>=<value>`, with the
                 reason the run's price may differ.
    REFUSED_VALUES  a value of a modelled field that the engine's Resolve step refuses on a named build (the field list
                 covers it, the step does not). Carrying it would turn a point the simulator can answer into a
                 refusal; it is named, not carried.

Each is a substitution of kind `estimated`, so the point is graded as any named substitution is (G2 at best).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

NOT_CARRIED_PREFIX = "stated, not carried"


@dataclass(frozen=True)
class Rule:
    applies: Callable          # applies(value, settings) -> bool: whether the rule covers this stated value
    why: str                   # what the rule rests on, with the public source


def _any(value, settings) -> bool:
    return value is not None


def _is_true(value, settings) -> bool:
    return str(value).strip().lower() in ("1", "true", "yes")


# ---------------------------------------------------------------- SGLang speculation (EAGLE family, top-k 1)

# SGLang's resolution models speculative decoding with these four settings stated together, for EAGLE, NEXTN (renamed EAGLE
# first) and EAGLE3 (engines/sglang/config/accepted.go at the pinned build: the allowed values of speculative_algorithm, and
# the refusal "speculative_num_steps, speculative_eagle_topk and speculative_num_draft_tokens all stated"), and the host takes
# the run's acceptance with `--speculative-acceptance-length` or the scenario's acceptance pin
# (cmd/sglang_speculative_acceptance_test.go: TestSGLangSpeculationRunsAndRecordsItsAcceptance). The field list's own status
# of the four is not_modelled (inference-sim#2456, "Stage 8: Speculation and parallelism"), which is why the rule is here and
# not in the field list: it says that the engine reads and prices them when they are stated.
SGLANG_SPECULATION = ("speculative_algorithm", "speculative_num_steps", "speculative_eagle_topk", "speculative_num_draft_tokens")
SGLANG_ALGORITHMS = ("EAGLE", "NEXTN", "EAGLE3")


def _speculation_stated_whole(value, settings) -> bool:
    """The four settings are stated together, the algorithm is one the engine resolves, and no separate draft checkpoint is
    named (the engine models only a draft that ships in the target's own checkpoint: accepted.go, "a separate draft
    checkpoint ... is not modelled")."""
    got = {n: settings.get(n) for n in SGLANG_SPECULATION}
    if any(s is None or s.value is None or s.conflict is not None for s in got.values()):
        return False
    if str(got["speculative_algorithm"].value).upper() not in SGLANG_ALGORITHMS:
        return False
    draft = settings.get("speculative_draft_model_path")
    return draft is None or draft.value in (None, "") or not draft.requested


_SPECULATION_WHY = (
    "the engine's field list marks it not_modelled (inference-sim#2456), and its Resolve step prices speculative decoding from "
    "speculative_algorithm, speculative_num_steps, speculative_eagle_topk and speculative_num_draft_tokens stated together "
    "(engines/sglang/config/accepted.go at inference-sim f2fbfdbd12434f4fbdb040602b0c6ff62bf4d1b6); the four are carried as the "
    "run set them, and the acceptance is the run's own")

CARRIED = {
    "sglang": {name: Rule(_speculation_stated_whole, _SPECULATION_WHY) for name in SGLANG_SPECULATION},
    "vllm": {},
}


# ---------------------------------------------------------------- stated, not carried

NOT_CARRIED = {
    "sglang": {
        "scheduler_recv_interval": Rule(
            _any,
            "the scheduler polls for new requests only every scheduler_recv_interval-th loop (SchedulerRecvSkipper, "
            "python/sglang/srt/managers/scheduler_components/recv_skipper.py; field and default 1 in "
            "python/sglang/srt/arg_groups/fields/schedule.py, sglang 77c3bcbe2c2); the engine's field list marks it not_modelled "
            "(inference-sim#2460) and its Resolve step refuses the key away from its default, so BLIS admits a request when it "
            "arrives and a run with the interval above 1 admits it at its next poll: the point's TTFT can be understated by up to "
            "that many scheduler iterations"),
        "env.PYTHONUNBUFFERED": Rule(
            _is_true,
            "Python writes standard output and error unbuffered (docs.python.org/3/using/cmdline.html#envvar-PYTHONUNBUFFERED); "
            "it changes when log lines are flushed, not what the server schedules or computes (SGLang's own tests set it the same "
            "way, python/sglang/test/kernels/multigpu.py:145 at 77c3bcbe2c2); the engine's field list marks it not_modelled "
            "(inference-sim#2460)"),
    },
    "vllm": {},
}


# ---------------------------------------------------------------- values the engine's Resolve step refuses

# A value of a modelled field that a build's Resolve step refuses for the model, though its field list covers the value
# (the list and the step disagree). Observed on the build the row names: engines/sglang/config/accepted.go at inference-sim
# f2fbfdbd12434f4fbdb040602b0c6ff62bf4d1b6 accepts attention_backend only as unset, flashinfer, fa3 or dsa
# ("Resolve models only [<nil> flashinfer fa3 dsa] for this field", inference-sim#2344, "T1 resolution: the ServerArgs
# inputs, models and chips S08 leaves refused"), while the list covers trtllm_mha and trtllm_mla. The row holds for the
# engine versions it names and no other: a build that answers the value is not in `builds`, and the value is carried.
SGLANG_REFUSING_BUILDS = ("1.0.0+c4af57ff93f3",)
_RESOLVE_REFUSES = ("the engine's Resolve step refuses it for this build (accepted.go: attention_backend is accepted only as unset, "
                    "flashinfer, fa3 or dsa; inference-sim#2344), so carrying it would turn a point the simulator can answer into "
                    "a refusal")


def _names_an_fp4_checkpoint(value, settings) -> bool:
    for p in ("served_model_name", "model_path"):
        st = settings.get(p)
        if st is not None and isinstance(st.value, str) and "fp4" in st.value.lower().rsplit("/", 1)[-1]:
            return True
    return False


_FP8_ON_FP4 = ("the run named an FP4 checkpoint and also passed --quantization fp8; the engine's lowering serves a checkpoint in "
               "the format it was quantized in and refuses a method that quantizes at load on another weight format "
               "(\"quantization=fp8 on a bf16 checkpoint is not lowered\", engines/sglang/lower/pool.go:171-190 at inference-sim "
               "f2fbfdbd12434f4fbdb040602b0c6ff62bf4d1b6; inference-sim#2344), so the point is priced with the checkpoint's own format")
_ALWAYS = lambda value, settings: True   # noqa: E731
REFUSED_VALUES = {
    "sglang": {
        "attention_backend": {"trtllm_mha": (SGLANG_REFUSING_BUILDS, _ALWAYS, _RESOLVE_REFUSES),
                              "trtllm_mla": (SGLANG_REFUSING_BUILDS, _ALWAYS, _RESOLVE_REFUSES)},
        "quantization": {"fp8": (SGLANG_REFUSING_BUILDS, _names_an_fp4_checkpoint, _FP8_ON_FP4)},
    },
    "vllm": {},
}


def refused_value(engine: str, path: str, value, settings: dict, field_list) -> str | None:
    """Why the engine refuses `value` of the modelled field `path` on this build, or None."""
    row = (REFUSED_VALUES.get(engine) or {}).get(path, {}).get(str(value))
    if row is None or field_list.engine.get("version") not in row[0] or not row[1](value, settings):
        return None
    return row[2]


CARRIED_KIND, NOT_CARRIED_KIND = "carried", "not_carried"


def classify(engine: str, path: str, value, settings: dict):
    """(CARRIED_KIND or NOT_CARRIED_KIND, the rule) for a stated field the engine's list marks not_modelled with no
    estimation rule, or None when no table covers it (the point is then G5 field_not_modelled, as before)."""
    for kind, table in ((CARRIED_KIND, CARRIED), (NOT_CARRIED_KIND, NOT_CARRIED)):
        rule = table.get(engine, {}).get(path)
        if rule is not None and rule.applies(value, settings):
            return kind, rule
    return None


def not_carried_detail(path: str, value, why: str) -> str:
    return f"{NOT_CARRIED_PREFIX}: {path}={value!r}: {why}"
