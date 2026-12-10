"""Each non-InferenceX source's freeze: the date after which its rows are prospective (issue #237).

inference-sim's ledger (substrate/catalog/ledger/sources.yaml) is the pin-and-hash authority for every source. It pins one
revision of each, and that revision is the last data a fit could have read. A row the source published after it is
PROSPECTIVE on this dashboard's development split (baseline/split.py): never fed into a fit or a selection, reported apart,
and always labeled DISCLAIMER. The ledger's units of the source keep their training roles (baseline/sources.py); nothing here
reads or changes them.

  vllm-ci-perf     revision.cutoff, the day the ledger's export stopped reading rows (export.py --cutoff). A row dated on a
                   later day is prospective.
  sglang-nightly   the ledger pins workflow runs (artifacts[].revision.ref), not a day. A run whose id is pinned is never
                   prospective. Another run is prospective when GitHub numbered it after every pinned run (run ids only
                   grow), and its freeze date, shown on the card, is the creation day of the newest pinned run, which the
                   pull reads from GitHub once. A cutoff in the entry, if the ledger adds one, wins over the derived day.
  sglang-traces    dormant upstream: no pull runs, and the harness reports it as such (DORMANT) until a fast-follow wires it.

`freeze_of(doc, source)` reads a parsed sources.yaml; nothing is fetched.
"""
from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "baseline"))
import split as dev_split  # noqa: E402

VLLM_CI_PERF, SGLANG_NIGHTLY, SGLANG_TRACES = "vllm-ci-perf", "sglang-nightly", "sglang-traces"
SOURCES = (VLLM_CI_PERF, SGLANG_NIGHTLY)       # pulled and scored each night
DORMANT = {SGLANG_TRACES: "dormant upstream (sgl-project/ci-data publishes no new traces); a fast-follow wires it"}
DISCLAIMER = "development split, not the ledger's official held-out"
_DAY = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class FreezeError(ValueError):
    pass


@dataclass
class Freeze:
    """A source's freeze: the day after which its rows are prospective, and how that day was found."""
    source: str
    date: str | None                       # YYYY-MM-DD; None until a sglang-nightly pull has read the newest pinned run's day
    basis: str                             # the sentence the card shows
    pinned_runs: frozenset = field(default_factory=frozenset)   # sglang-nightly: the run ids the ledger pins

    def run_is_prospective(self, run_id) -> bool:
        """sglang-nightly: a run GitHub numbered after every pinned one. A pinned run never is."""
        rid = int(run_id)
        return rid not in self.pinned_runs and bool(self.pinned_runs) and rid > max(self.pinned_runs)

    def row_is_prospective(self, measured_date: str | None) -> bool:
        """vllm-ci-perf: a row measured on a day after the freeze."""
        if self.date is None:
            raise FreezeError(f"{self.source}: no freeze date yet")
        return dev_split.is_prospective(measured_date, self.date)


def _entry(doc: dict, source: str) -> dict:
    rows = [s for s in (doc or {}).get("sources") or [] if s.get("id") == source]
    if len(rows) != 1:
        raise FreezeError(f"sources.yaml: expected one {source} source, found {len(rows)}")
    return rows[0]


def freeze_of(doc: dict, source: str) -> Freeze:
    """The freeze of `source` from a parsed sources.yaml."""
    if source in DORMANT:
        raise FreezeError(f"{source} is {DORMANT[source]}")
    e = _entry(doc, source)
    cutoff = str((e.get("revision") or {}).get("cutoff") or "")
    if source == VLLM_CI_PERF:
        if not _DAY.match(cutoff):
            raise FreezeError(f"sources.yaml: {source} has no revision.cutoff day (got {cutoff!r})")
        return Freeze(source, cutoff, f"rows dated after the ledger's last-fit cutoff, revision.cutoff {cutoff} in sources.yaml")
    if source == SGLANG_NIGHTLY:
        runs = set()
        for a in e.get("artifacts") or []:
            ref = str((a.get("revision") or {}).get("ref") or "")
            if not ref.isdigit():
                raise FreezeError(f"sources.yaml: {source} artifact {a.get('id')!r} names no workflow run id")
            runs.add(int(ref))
        if not runs:
            raise FreezeError(f"sources.yaml: {source} pins no workflow run")
        if cutoff:
            if not _DAY.match(cutoff):
                raise FreezeError(f"sources.yaml: {source} revision.cutoff is not a day (got {cutoff!r})")
            return Freeze(source, cutoff, f"rows of workflow runs after run {max(runs)}, the newest sources.yaml pins "
                                          f"(revision.cutoff {cutoff})", frozenset(runs))
        return Freeze(source, None, f"rows of workflow runs after run {max(runs)}, the newest of the {len(runs)} sources.yaml "
                                    f"pins", frozenset(runs))
    raise FreezeError(f"no freeze rule for source {source!r}; the sources are {SOURCES}")


def with_run_day(f: Freeze, day: str) -> Freeze:
    """A sglang-nightly freeze completed with the creation day of its newest pinned run (read by the pull)."""
    if f.date is not None:
        return f
    if not _DAY.match(str(day)):
        raise FreezeError(f"run {max(f.pinned_runs)}: creation day {day!r} is not YYYY-MM-DD")
    return Freeze(f.source, str(day), f"{f.basis}, created {day}", f.pinned_runs)


def load(path) -> dict:
    import yaml
    return yaml.safe_load(Path(path).read_text())
