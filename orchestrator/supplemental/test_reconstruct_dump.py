"""reconstruct_dump: which workflow job gives a unit's image and model, and what a reconstruction compares equal."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reconstruct_dump as rd  # noqa: E402

GPTOSS_TMPL = """name: gptoss
jobs:
  bmk-h100:
    uses: ./.github/workflows/benchmark-tmpl.yml
    with:
      runner: h100
      image: 'vllm/vllm-openai:v0.10.2'
      model: 'openai/gpt-oss-120b'
      framework: 'vllm'
  bmk-b200-trt:
    uses: ./.github/workflows/benchmark-tmpl.yml
    with:
      runner: b200-trt
      image: 'nvcr.io#nvidia/tensorrt-llm/release:1.0'
      model: 'openai/gpt-oss-120b'
      framework: 'trt'
"""


def test_gpt_oss_jobs_before_the_master_config_are_named_by_chip_alone_and_a_trt_job_is_never_a_vllm_launch(monkeypatch):
    monkeypatch.setattr(rd, "blob", lambda commit, path: GPTOSS_TMPL if path.endswith("gptoss-tmpl.yml") else None)
    got = rd.template_entry("c", "gptoss", "fp4", "h100")
    assert got["image"] == "vllm/vllm-openai:v0.10.2" and got["model"] == "openai/gpt-oss-120b" and got["template"]
    assert rd.template_entry("c", "gptoss", "fp4", "b200") is None          # only the TensorRT-LLM job names that chip
    assert rd.template_entry("c", "70b", "fp8", "h100") is None             # another model's templates are not guessed


def test_arguments_equal_when_the_script_states_a_subset_of_the_logged_config_and_a_default_the_log_omits():
    recorded = {"max_model_len": 10240, "tensor_parallel_size": 8,
                "compilation_config": {"mode": 3, "pass_config": {"eliminate_noops": True, "fuse_norm_quant": False}}}
    ok = {"max_model_len": 10240, "tensor_parallel_size": 8, "gpu_memory_utilization": 0.9,
          "compilation_config": '{"pass_config": {"eliminate_noops": true}}', "port": 8888, "model": "x"}
    assert rd.compare_args(ok, recorded) == {}
    bad = {**ok, "max_model_len": 2248, "gpu_memory_utilization": 0.95}
    assert set(rd.compare_args(bad, recorded)) == {"max_model_len", "gpu_memory_utilization"}
