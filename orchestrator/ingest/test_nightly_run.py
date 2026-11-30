"""Fabricated IX and BLIS releases, driven through run_night, verifying the goal's done-criterion
3 end to end (orchestration only -- no network, no BLIS). A tiny in-memory "world" stands in for
the API and the scorer:

  * a FakePull writes a store from a list of (point_id, measured_date) rows, incrementally
    (reusing a prior store, dropping aged-out points), exactly as cli.py pull does;
  * a FakeScorer builds a minimal v2-shaped summary from the store and counts a cache hit for any
    point it scored before with the same BLIS tag, so "cache honored" and "byte-identical rescore"
    are observable.

Each test fabricates a sequence of nights and asserts what #15's table says should happen.
"""
import json
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nightly as nt  # noqa: E402
import nightly_run as nr  # noqa: E402
import pull as pl  # noqa: E402
import contract as c  # noqa: E402
import interned  # noqa: E402
import stack as sk  # noqa: E402


# ---------------------------------------------------------------- fakes

def _ident(model, conc, measured_date):
    return {"source": "inferencex", "model": model, "hardware": "h100", "precision": "fp8", "framework": "vllm",
            "benchmark_type": "agentic_traces", "configuration_hash": "cd" * 32, "recipe_fingerprint": f"r-{model}-{conc}",
            "conc": conc, "measured_date": measured_date, "benchmark_run": None}


def pid_of(model, conc, measured_date):
    return c.point_id(_ident(model, conc, measured_date))


class World:
    """The fabricated universe: the current window's rows, and a scorer that records what it
    scored so a rescore can be checked for a cache hit."""
    def __init__(self):
        self.rows = []                  # list of (model, conc, measured_date)
        self.fetched_log = []           # frozenset(point_ids) fetched per pull (delta vs window)
        self.scored_log = []            # (blis_tag, frozenset(point_ids)) real work per score call
        self.score_cache = {}           # (blis_tag, point_id) -> stable fake metric

    # -- pull_fn (no-storage): list the whole window (cheap) into window_ids, and FETCH inputs only
    # for the points that will be scored -- the delta on an IX-only night, the whole window on a
    # BLIS release. Nothing persists between runs; work_dir is this run's ephemeral pull.
    def pull(self, work_dir: Path, today: date, last_ids: set, blis_changed: bool):
        work_dir = Path(work_dir)
        want = {pid_of(*r): r for r in self.rows}
        window_ids = set(want)
        to_fetch = set(window_ids) if blis_changed else (window_ids - set(last_ids))
        self.fetched_log.append(frozenset(to_fetch))
        points = []
        for pid in sorted(to_fetch):
            model, conc, md = want[pid]
            (work_dir / "points" / pid).mkdir(parents=True, exist_ok=True)
            points.append({"point_id": pid, "identity": _ident(model, conc, md),
                           "row": {"model": model, "conc": conc, "date": md}, "files": {}})
        pull_date = today.isoformat()
        pl.write_manifest(work_dir, {"window": ["", pull_date], "pulled_at": pull_date + "T00:00:00Z"}, points)
        return pull_date, window_ids

    # -- score_build_fn: score exactly what the pull fetched (the delta or the window); count cache
    # hits so "cache honored" is observable. Returns a minimal v2 summary skeleton.
    def score(self, work_dir: Path, blis_tag: str, score_ids: set, pull_date: str, window_ids: set):
        m = pl.load_prior_manifest(Path(work_dir))
        entries = m["points"]
        real_work = set()
        for e in entries:
            key = (blis_tag, e["point_id"])
            if key not in self.score_cache:
                self.score_cache[key] = {"ttft_ms": 1.0, "tpot_ms": 1.0}
                real_work.add(e["point_id"])
        self.scored_log.append((blis_tag, frozenset(real_work)))
        summary = _fake_summary(entries, blis_tag, pull_date)
        return summary, len(entries)


def _fake_summary(entries, blis_tag, pull_date):
    """A v2-shaped summary skeleton -- enough for run_night and update_index, not the full schema."""
    return {"schema_version": 2,
            "snapshot_id": nr.snapshot_id(pull_date, blis_tag, pull_date),
            "generated_at": pull_date + "T00:00:00Z",
            "provenance": {"ingest": "api", "blis": {"release": blis_tag},
                           "ground_truth": {"release_tag": f"api-{pull_date}"}},
            "coverage": {"scored": len(entries), "not_scored": 0},
            "totals": {}, "matrix": [], "not_scored": [],
            "point_ids": sorted(e["point_id"] for e in entries)}


def _run(world, tmp, today, blis_tag, keep_api=5, force_publish=False):
    scored = tmp / "scored-releases.json"
    if not scored.exists():
        scored.write_text(json.dumps({"kind": "ScoredReleases", "releases": []}))
    return nr.run_night(date.fromisoformat(today), blis_tag,
                        work_dir=tmp / "work", data_dir=tmp / "data",
                        state_path=tmp / "state.json", scored_path=tmp / "scored-releases.json",
                        pull_fn=world.pull, score_build_fn=world.score,
                        backlog_fn=lambda s: {"kind": "Backlog", "snapshot_id": s["snapshot_id"], "engines": {}},
                        snapshot_date=today, keep_api=keep_api, force_publish=force_publish)


def _index(tmp):
    return json.loads((tmp / "data" / "index.json").read_text())


# ---------------------------------------------------------------- the four combinations

def test_seed_then_no_no_is_a_noop(tmp_path):
    w = World()
    w.rows = [("m", 1, "2026-10-01"), ("m", 2, "2026-10-01")]
    seed = _run(w, tmp_path, "2026-10-02", "v0.11.0")
    assert seed.action == nt.SEED and seed.snapshot_id and seed.published
    # Night 2: nothing changed -> no-op, no new snapshot, index unchanged.
    before = _index(tmp_path)
    r = _run(w, tmp_path, "2026-10-03", "v0.11.0")
    assert r.decision.is_noop
    assert _index(tmp_path)["runs"] == before["runs"]


def test_a_night_that_changed_nothing_but_scored_the_dump_lane_again_republishes_the_live_view(tmp_path):
    w = World()
    w.rows = [("m", 1, "2026-10-01")]
    _run(w, tmp_path, "2026-10-02", "v0.11.0")
    before = _index(tmp_path)
    marks = []
    inner = w.score
    w.score = lambda *a: marks.append(a[1]) or inner(*a)
    r = _run(w, tmp_path, "2026-10-03", "v0.11.0", force_publish=True)
    assert r.published and not r.decision.is_noop and r.snapshot_id is None
    assert marks == ["v0.11.0"] and _index(tmp_path)["runs"] == before["runs"]      # rebuilt, no snapshot
    marks.clear()
    assert _run(w, tmp_path, "2026-10-04", "v0.11.0").decision.is_noop and marks == []


def test_ix_only_scores_new_points_keeps_cache_no_snapshot(tmp_path):
    w = World()
    w.rows = [("m", 1, "2026-10-01")]
    _run(w, tmp_path, "2026-10-02", "v0.11.0")           # seed: scores p1
    snaps_before = sorted((tmp_path / "data" / "snapshots").iterdir())
    # Night 2: a new point arrives, same BLIS.
    w.rows = [("m", 1, "2026-10-01"), ("m", 2, "2026-10-02")]
    r = _run(w, tmp_path, "2026-10-03", "v0.11.0")
    assert r.action == nt.IX_ONLY
    assert r.decision.score_ids == {pid_of("m", 2, "2026-10-02")}   # only the new point
    assert r.published and r.snapshot_id is None                    # live view updated, no snapshot
    # The cache was honoured: the second score call did real work only for the new point.
    assert w.scored_log[-1][1] == {pid_of("m", 2, "2026-10-02")}
    assert sorted((tmp_path / "data" / "snapshots").iterdir()) == snaps_before   # no new snapshot


def test_blis_only_rescns_whole_window_freezes_snapshot(tmp_path):
    w = World()
    w.rows = [("m", 1, "2026-10-01"), ("m", 2, "2026-10-01")]
    _run(w, tmp_path, "2026-10-02", "v0.11.0")           # seed with v0.11.0
    # Night 2: a new BLIS release, same data.
    r = _run(w, tmp_path, "2026-10-03", "v0.12.0")
    assert r.action == nt.BLIS_ONLY
    assert r.decision.score_ids == {pid_of("m", 1, "2026-10-01"), pid_of("m", 2, "2026-10-01")}
    assert r.snapshot_id and "v0.12.0" in r.snapshot_id and r.published
    # Two snapshots now exist (v0.11.0 seed + v0.12.0), both diffable.
    ids = [e["snapshot_id"] for e in _index(tmp_path)["runs"]]
    assert any("v0.11.0" in i for i in ids) and any("v0.12.0" in i for i in ids)
    # The whole window did real work under the new tag (nothing cached under v0.12.0 yet).
    assert len(w.scored_log[-1][1]) == 2


def test_both_rescns_whole_window_including_new(tmp_path):
    w = World()
    w.rows = [("m", 1, "2026-10-01")]
    _run(w, tmp_path, "2026-10-02", "v0.11.0")           # seed
    # Night 2: new BLIS AND a new point.
    w.rows = [("m", 1, "2026-10-01"), ("m", 2, "2026-10-02")]
    r = _run(w, tmp_path, "2026-10-03", "v0.12.0")
    assert r.action == nt.BOTH
    assert r.decision.score_ids == {pid_of("m", 1, "2026-10-01"), pid_of("m", 2, "2026-10-02")}
    assert r.snapshot_id and "v0.12.0" in r.snapshot_id


# ---------------------------------------------------------------- the extra cases

def test_re_measurement_is_a_new_point_and_both_stay_in_the_window(tmp_path):
    w = World()
    w.rows = [("m", 1, "2026-09-01")]
    _run(w, tmp_path, "2026-09-02", "v0.11.0")
    # A re-measurement of the same config on a new day: a new point id, same BLIS -> IX release.
    w.rows = [("m", 1, "2026-09-01"), ("m", 1, "2026-10-01")]
    r = _run(w, tmp_path, "2026-10-02", "v0.11.0")
    assert r.action == nt.IX_ONLY
    assert r.decision.score_ids == {pid_of("m", 1, "2026-10-01")}
    # Only the new measurement was fetched+scored; the old one carried over from the published view.
    assert w.fetched_log[-1] == {pid_of("m", 1, "2026-10-01")}
    # Both measurements are still in the window (a measurement is immutable): state records both.
    state = json.loads((tmp_path / "state.json").read_text())
    assert set(state["point_ids"]) == {pid_of("m", 1, "2026-09-01"), pid_of("m", 1, "2026-10-01")}


def test_age_out_drops_today_minus_180_keeps_today_minus_179_updates_live_view(tmp_path):
    import api
    from datetime import timedelta
    today = date(2026, 10, 23)
    start, _ = api.window_bounds(today, 180)                 # today-179
    keep = start.isoformat()                                 # today-179, stays
    drop = (start - timedelta(days=1)).isoformat()           # today-180, ages out
    w = World()
    w.rows = [("m", 1, keep), ("m", 2, drop)]
    _run(w, tmp_path, "2026-10-22", "v0.11.0")               # both present the night before
    # Tonight the old one ages out of the 180-day window (the fake pull is told only the kept row).
    w.rows = [("m", 1, keep)]
    r = _run(w, tmp_path, today.isoformat(), "v0.11.0")
    assert r.action == nt.AGE_OUT
    assert r.published and r.snapshot_id is None             # live view rebuilt, no snapshot/diff
    # The aged-out point is gone from the window: state records only the kept one, and the aged-out
    # point was not even fetched (nothing to re-fetch for a point leaving the window).
    state = json.loads((tmp_path / "state.json").read_text())
    assert set(state["point_ids"]) == {pid_of("m", 1, keep)}
    assert pid_of("m", 2, drop) not in w.fetched_log[-1]


def test_zero_scored_run_is_a_noop_and_keeps_last_good_view(tmp_path):
    # A scorer that scores nothing (e.g. a model BLIS can't handle) must not blank the dashboard.
    w = World()
    w.rows = [("m", 1, "2026-10-01")]
    seed = _run(w, tmp_path, "2026-10-02", "v0.11.0")
    good = (tmp_path / "data" / "latest" / "summary.json").read_text()
    # Night 2: a BLIS release, but the scorer returns zero scored.
    w.score = lambda work_dir, blis_tag, score_ids, pull_date, window_ids: (_fake_summary([], blis_tag, pull_date), 0)
    r = _run(w, tmp_path, "2026-10-03", "v0.12.0")
    assert r.decision.is_noop
    assert (tmp_path / "data" / "latest" / "summary.json").read_text() == good   # last good view stands
    assert seed.snapshot_id   # the seed snapshot is untouched


def test_sixth_api_release_prunes_oldest_api_never_a_dump(tmp_path):
    # Seed a legacy dump snapshot by hand (CI never creates these; the picker keeps them forever).
    dump_id = "2026-01-01_blis-v0.10.0_ix-2026-09-28"
    dd = tmp_path / "data" / "snapshots" / dump_id
    dd.mkdir(parents=True)
    (dd / "summary.json").write_text(json.dumps(
        {"snapshot_id": dump_id, "schema_version": 1,
         "provenance": {"blis": {"release": "v0.10.0"}, "ground_truth": {"release_tag": "db-dump/2026-09-28"}}}))
    w = World()
    w.rows = [("m", 1, "2026-10-01")]
    # Six BLIS releases -> six API snapshots; keep_api=5 prunes the oldest API one.
    tags = ["v0.11.0", "v0.12.0", "v0.13.0", "v0.14.0", "v0.15.0", "v0.16.0"]
    for i, tag in enumerate(tags):
        _run(w, tmp_path, f"2026-10-0{i+2}", tag)
    ids = [e["snapshot_id"] for e in _index(tmp_path)["runs"]]
    api_ids = [i for i in ids if "ix-api" in i]
    assert len(api_ids) == 5                               # last 5 API snapshots
    assert not any("v0.11.0" in i for i in api_ids)        # the oldest API snapshot was pruned
    assert dump_id in ids                                  # the dump snapshot survived
    assert (tmp_path / "data" / "snapshots" / dump_id).exists()


def test_a_pruned_release_stays_scored_and_a_release_is_appended_exactly_once(tmp_path):
    # COV-9, design 11.5: six releases with keep_api=5 prune the oldest snapshot, but the list of
    # scored releases keeps all six, so no night scores the pruned one again.
    w = World()
    w.rows = [("m", 1, "2026-10-01")]
    tags = ["v0.11.0", "v0.12.0", "v0.13.0", "v0.14.0", "v0.15.0", "v0.16.0"]
    for i, tag in enumerate(tags):
        _run(w, tmp_path, f"2026-10-0{i+2}", tag, keep_api=5)
    assert not any("v0.11.0" in e["snapshot_id"] for e in _index(tmp_path)["runs"])   # pruned
    scored = tmp_path / "scored-releases.json"
    assert sk.read_scored(scored) == tags
    assert sk.unscored_releases(tags, set(sk.read_scored(scored)), "v0.11.0") == []
    # An IX-only night and a no-op night under the same release append nothing.
    w.rows = [("m", 1, "2026-10-01"), ("m", 2, "2026-10-09")]
    assert _run(w, tmp_path, "2026-10-10", "v0.16.0").action == nt.IX_ONLY
    assert _run(w, tmp_path, "2026-10-11", "v0.16.0").decision.is_noop
    assert sk.read_scored(scored) == tags


def test_a_release_whose_scores_are_not_published_is_not_listed(tmp_path):
    w = World()
    w.rows = [("m", 1, "2026-10-01")]
    _run(w, tmp_path, "2026-10-02", "v0.11.0")
    def failing(*a, **k):
        raise RuntimeError("score failed")
    w.score = failing
    try:
        _run(w, tmp_path, "2026-10-03", "v0.12.0")
    except RuntimeError:
        pass
    assert sk.read_scored(tmp_path / "scored-releases.json") == ["v0.11.0"]


def test_seed_rescore_is_byte_identical(tmp_path):
    # Re-running the same night (same window, same BLIS) is a no-op and leaves the published view
    # byte-identical -- nothing changed, so nothing is re-fetched, re-scored or re-published.
    w = World()
    w.rows = [("m", 1, "2026-10-01"), ("m", 2, "2026-10-01")]
    _run(w, tmp_path, "2026-10-02", "v0.11.0")
    first = (tmp_path / "data" / "latest" / "summary.json").read_text()
    scored_before = len(w.scored_log)
    r = _run(w, tmp_path, "2026-10-02", "v0.11.0")
    assert r.decision.is_noop
    assert (tmp_path / "data" / "latest" / "summary.json").read_text() == first
    assert len(w.scored_log) == scored_before     # a no-op didn't even call the scorer


def test_every_published_summary_has_its_backlog_beside_it(tmp_path):
    # COV-7: the backlog is published with the live view every night the live view changes.
    w = World()
    w.rows = [("m", 1, "2026-10-01")]
    _run(w, tmp_path, "2026-10-23", "v0.12.0")
    latest = tmp_path / "data" / "latest"
    backlog = json.loads((latest / "backlog.json").read_text())
    assert backlog["kind"] == "Backlog"
    assert backlog["snapshot_id"] == json.loads((latest / "summary.json").read_text())["snapshot_id"]


def test_every_published_json_file_is_written_compact_by_the_nights_own_writer(tmp_path):
    # GitHub refuses a file over 100 MB: the 2026-11-22 night's summary was 105 MB written with indent=2 by this writer
    # (not by build_summary_v2.dumps). The night's files are the one compact encoding, whatever writes them.
    w = World()
    w.rows = [("m", 1, "2026-10-01")]
    r = _run(w, tmp_path, "2026-10-23", "v0.12.0")
    published = [tmp_path / "data" / "latest" / "summary.json", tmp_path / "data" / "latest" / "backlog.json",
                 tmp_path / "data" / "snapshots" / r.snapshot_id / "summary.json"]
    for f in published:
        text = f.read_text()
        assert text == c.published_dumps(json.loads(text)), f"{f.name} is not the compact encoding"
        assert "\n" not in text[:-1]


def test_a_summary_of_realistic_points_is_written_at_half_its_indented_size(tmp_path):
    # A scored point carries a fidelity record of about 33 KB (106 args, a kernel provenance, substitutions): 1000 of them
    # were 105 MB indented. The size is asserted on points of that weight, through the night's writer.
    arg = {"arg": "attention_config.block_size", "blis": None, "match": "resolved_not_stated", "measured": 32, "source": "args"}
    point = {"level": "point", "point_id": "0" * 64, "fidelity": {"args": [dict(arg, arg=f"a{i}") for i in range(110)],
             "blis_kernel_provenance": {"colocated": {"assumptions": [{"Name": f"n{i}", "Scope": "x" * 60} for i in range(70)]}},
             "substitutions": [{"kind": "client_difference", "subject": "s", "detail": "d" * 150} for _ in range(25)]}}
    summary = {"schema_version": 3, "matrix": [{"rows": [dict(point, point_id=f"{i:064x}") for i in range(200)]}]}
    out = tmp_path / "summary.json"
    nr._write_summary(out, summary)
    indented = len(json.dumps(summary, indent=2, ensure_ascii=False).encode())
    assert out.read_text() == c.published_dumps(summary)
    assert out.stat().st_size < indented * 0.55
    # these 200 points share their blocks, so they are stored once (interned.py); read back, the summary is what was written
    assert "interned" in json.loads(out.read_text()) and out.stat().st_size < 100_000
    assert interned.loads(out.read_text()) == summary


def test_a_pre_release_build_named_by_its_commit_is_published_but_never_listed_as_a_scored_release(tmp_path):
    commit = "6" * 40
    w = World()
    w.rows = [("m", 1, "2026-10-01")]
    r = _run(w, tmp_path, "2026-10-02", commit)
    assert r.published and r.snapshot_id == f"2026-10-02_blis-{commit}_ix-api-2026-10-02"
    assert json.loads((tmp_path / "scored-releases.json").read_text())["releases"] == []
    w.rows = [("m", 1, "2026-10-01")]
    _run(w, tmp_path, "2026-10-03", "v0.11.0")                     # a stable release is still listed
    assert json.loads((tmp_path / "scored-releases.json").read_text())["releases"] == ["v0.11.0"]
