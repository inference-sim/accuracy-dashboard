"""engine_fields.sh, the one way a workflow takes an engine's field list out of an inference-sim checkout: the plain
fields.json of a tag before inference-sim#3218, the fields.json.gz of one after it, and a loud failure when neither is there.
docs/m3/decision-run/local_score.py does the same in Python.

Run: python3 -m pytest orchestrator/test_engine_fields.py
"""
import gzip
import importlib.util
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
SCRIPT = REPO / "orchestrator" / "engine_fields.sh"
LOCAL_SCORE = REPO / "docs" / "m3" / "decision-run" / "local_score.py"
LIST = b'{"engine": {"name": "vllm", "version": "0.33.0"}, "fields": []}\n'


def checkout(tmp: Path, engine: str, form: str | None) -> Path:
    d = tmp / "sim" / "engines" / engine
    d.mkdir(parents=True)
    if form == "plain":
        (d / "fields.json").write_bytes(LIST)
    elif form == "gz":
        (d / "fields.json.gz").write_bytes(gzip.compress(LIST))
    return tmp / "sim"


def run(sim: Path, engine: str, dest: Path):
    return subprocess.run(["bash", str(SCRIPT), str(sim), engine, str(dest)], capture_output=True, text=True)


@pytest.mark.parametrize("form", ["plain", "gz"])
@pytest.mark.parametrize("engine", ["vllm", "sglang"])
def test_either_stored_form_writes_the_same_bytes(tmp_path, form, engine):
    dest = tmp_path / "out.json"
    r = run(checkout(tmp_path, engine, form), engine, dest)
    assert r.returncode == 0, r.stderr
    assert dest.read_bytes() == LIST


def test_a_checkout_with_neither_form_fails_naming_both(tmp_path):
    dest = tmp_path / "out.json"
    r = run(checkout(tmp_path, "vllm", None), "vllm", dest)
    assert r.returncode != 0
    assert "fields.json " in r.stderr and "fields.json.gz" in r.stderr
    assert not dest.exists()


def test_a_corrupt_gz_fails_even_beside_a_valid_plain_file(tmp_path):
    sim = checkout(tmp_path, "vllm", "plain")
    (sim / "engines" / "vllm" / "fields.json.gz").write_bytes(LIST)
    dest = tmp_path / "out.json"
    r = run(sim, "vllm", dest)
    assert r.returncode != 0
    assert "gzip" in r.stderr
    assert not dest.exists() or dest.read_bytes() != LIST


@pytest.mark.parametrize("form", ["plain", "gz"])
def test_the_local_runner_reads_either_form_and_none_for_neither(tmp_path, form):
    spec = importlib.util.spec_from_file_location("local_score_under_test", LOCAL_SCORE)
    ls = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ls)
    sim = checkout(tmp_path, "vllm", form)
    assert ls.engine_fields(sim, "vllm", tmp_path / "out.json").read_bytes() == LIST
    assert ls.engine_fields(sim, "sglang", tmp_path / "sg.json") is None


def test_the_local_runner_fails_on_a_corrupt_gz_beside_a_valid_plain_file(tmp_path):
    spec = importlib.util.spec_from_file_location("local_score_under_test", LOCAL_SCORE)
    ls = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ls)
    sim = checkout(tmp_path, "vllm", "plain")
    (sim / "engines" / "vllm" / "fields.json.gz").write_bytes(LIST)
    dest = tmp_path / "out.json"
    with pytest.raises(gzip.BadGzipFile):
        ls.engine_fields(sim, "vllm", dest)
    assert not dest.exists()
