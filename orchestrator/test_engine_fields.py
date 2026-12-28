"""engine_fields.sh, the one way a workflow takes an engine's field list out of an inference-sim checkout: the plain
fields.json of a tag before inference-sim#3218, the fields.json.gz of one after it, and a loud failure when neither is there.
docs/m3/decision-run/local_score.py does the same in Python. A text check holds every workflow and script to the helper.

Run: python3 -m pytest orchestrator/test_engine_fields.py
"""
import gzip
import importlib.util
import re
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


# A checkout's plain list, engines/<engine>/fields.json (not .gz): the curl of blis-vllm's root fields.json does not match.
PLAIN = re.compile(r"engines/[\w${}-]+/fields\.json(?!\.gz)")
ALIAS = re.compile(r'^\s*(\w+)="[^"]*engines/[\w${}-]+/fields\.json"\s*$')
BOTH = re.compile(r'\[ -f "([^"]+)" \] \|\| \[ -f "\1\.gz" \]')


def plain_reads(text: str) -> list[str]:
    """Lines that touch a checkout's plain field list other than through engine_fields.sh. Allowed: comments, a variable set
    to the path, and an existence test of the plain file together with its .gz, `[ -f "X" ] || [ -f "X.gz" ]`."""
    aliases, bad = [], []
    for line in text.splitlines():
        if line.lstrip().startswith("#"):
            continue
        if m := ALIAS.match(line):
            aliases.append(m[1])
            continue
        rest = BOTH.sub("", line)
        if PLAIN.search(rest) or any(re.search(rf"\${{?{a}\b}}?(?!\.gz)", rest) for a in aliases):
            bad.append(line.strip())
    return bad


def test_no_script_or_workflow_reads_a_checkout_s_field_list_but_through_engine_fields_sh():
    files = subprocess.run(["git", "ls-files", "*.yml", "*.yaml", "*.sh"], cwd=REPO, capture_output=True, text=True,
                           check=True).stdout.split()
    assert ".github/workflows/api-nightly.yml" in files and "orchestrator/gate/resolve_data.sh" in files
    bad = {f: b for f in files if f != "orchestrator/engine_fields.sh" and (b := plain_reads((REPO / f).read_text()))}
    assert not bad, f"read engines/<engine>/fields.json with orchestrator/engine_fields.sh (it also takes the .gz): {bad}"


def test_the_call_sites_use_engine_fields_sh():
    def text(f):
        return (REPO / f).read_text()
    nightly = text(".github/workflows/api-nightly.yml")
    assert 'engine_fields.sh "$SIM" vllm' in nightly and 'engine_fields.sh "$SIM" sglang' in nightly
    assert 'engine_fields.sh "$SIM" vllm' in text(".github/workflows/score-configiq.yml")
    assert 'engine_fields.sh" "$sim" vllm' in text("orchestrator/gate/resolve_data.sh")


@pytest.mark.parametrize("line", [
    'cp "$SIM/engines/vllm/fields.json" "$FIELDS"',
    'if [ "${substrate_embedded:-}" = true ] && [ -f "$SIM/engines/sglang/fields.json" ]; then',
    'SGLANG_ARGS=(--sglang-fields "$SIM/engines/sglang/fields.json")',
    'SG_FIELDS="$SIM/engines/sglang/fields.json"\nSGLANG_ARGS=(--sglang-fields "$SG_FIELDS")',
])
def test_the_text_check_catches_a_plain_read(line):
    assert plain_reads(line)


@pytest.mark.parametrize("line", [
    '# engines/sglang/fields.json (or .gz) of the checkout',
    'SG_FIELDS="$SIM/engines/sglang/fields.json"\nif [ -f "$SG_FIELDS" ] || [ -f "$SG_FIELDS.gz" ]; then',
    'curl -fsSL -o "$FIELDS" "https://raw.githubusercontent.com/inference-sim/blis-vllm/${ref}/fields.json"',
    'python3 gen.py "$SIM/engines/sglang/fields/declarations.json"',
])
def test_the_text_check_allows_what_is_not_a_plain_read(line):
    assert not plain_reads(line)
