"""The local runner of docs/m3/decision-run: its grouping helpers (the families, concurrency bands and chip families the per-group
aggregates are over), and that it starts from a clean checkout with nothing but this repository.

Run: python3 -m pytest orchestrator/ingest/test_local_score.py
"""
import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent.parent
SCRIPT = REPO / "docs" / "m3" / "decision-run" / "local_score.py"


@pytest.fixture(scope="module")
def ls():
    spec = importlib.util.spec_from_file_location("local_score_under_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("name,group", [
    ("gpt-oss-120b", "gpt-oss"), ("llama-3.3-70b-instruct-fp8", "llama-3.3"), ("deepseek-r1-0528-fp4-v2", "deepseek"),
    ("Kimi-K2.5", "kimi"), ("minimax-m3-nvfp4", "minimax"), ("glm-5.3-flash", "glm"), ("qwen3.5-397b-a17b", "qwen"),
    ("some-new-model", "some-new-model")])
def test_a_catalog_model_belongs_to_its_family_and_an_unknown_one_to_itself(ls, name, group):
    assert ls.model_group(name) == group


def test_concurrency_bands_change_after_4_and_after_32(ls):
    assert [ls.conc_band(c) for c in (1, 4, 5, 32, 33, 1024)] == ["low", "low", "mid", "mid", "high", "high"]


def test_chips_are_grouped_by_generation_and_an_unlisted_chip_is_its_own_family(ls):
    assert [ls.chip_family(c) for c in ("h100", "h200", "b200", "b300", "gb200", "gb300", "a100-sxm")] == \
        ["hopper", "hopper", "blackwell", "blackwell", "blackwell", "blackwell", "a100-sxm"]


def test_the_runner_starts_from_a_directory_with_nothing_else_on_the_path(tmp_path):
    """-I drops the current directory and the environment from the import path: whatever the script imports must be the
    standard library or this repository."""
    p = subprocess.run([sys.executable, "-I", str(SCRIPT), "--help"], capture_output=True, text=True, cwd=tmp_path, timeout=60)
    assert p.returncode == 0, p.stderr[-500:]
    assert "--pull" in p.stdout and "--blis" in p.stdout


def test_the_runner_holds_no_machine_local_path():
    text = SCRIPT.read_text()
    # machine-local paths: a home directory, a temporary directory of one machine, a tilde path. Written in pieces so that this file
    # does not hold them either.
    for local in ("/Us" + "ers/", "/ho" + "me/", "~/Doc" + "uments", "/priv" + "ate/tmp", "/t" + "mp/", "C:" + "\\Users"):
        assert local not in text, local
