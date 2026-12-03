"""An agentic run's server stops each request at its own end of sequence, so it generates less than the client asked for
(max_tokens = the corpus's recorded length). The row records both means; the replay is told their ratio."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score  # noqa: E402


@pytest.mark.parametrize("metrics,want", [
    ({"mean_output_tokens_actual": 1059.0, "mean_output_tokens_expected": 2204.0}, 1059.0 / 2204.0),
    ({"mean_output_tokens_actual": 100, "mean_output_tokens_expected": 100}, None),          # nothing was cut short
    ({"mean_output_tokens_actual": 120, "mean_output_tokens_expected": 100}, None),          # never scale up
    ({"mean_output_tokens_actual": 0, "mean_output_tokens_expected": 100}, None),
    ({"mean_output_tokens_expected": 100}, None),                                             # not recorded
    ({}, None),
])
def test_the_ratio_is_the_recorded_actual_over_expected_only_when_the_server_generated_less(metrics, want):
    got = score.output_length_ratio({"metrics": metrics})
    assert got == (pytest.approx(want) if want is not None else None)
