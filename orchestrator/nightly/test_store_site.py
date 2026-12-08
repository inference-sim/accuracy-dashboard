"""The store's site: a night only ever writes staging, promote is the one way a view is published, and a killed promote is
finished by the next night (discussion #207, 4.2 item 8 and 4.3)."""
import json
import os
import shutil
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import atomic_write  # noqa: E402
import store_site as ss  # noqa: E402
import update_index  # noqa: E402
import validate_view as vv  # noqa: E402

REPO = HERE.parent.parent
API = "2026-11-26_blis-v0.19.1_ix-api-2026-11-26"
DUMP = "2026-10-19_blis-v0.10.0_ix-2026-09-28"


def summary(sid: str, **over) -> dict:
    doc = {"schema_version": 3, "snapshot_id": sid, "provenance": {"ingest": "api", "experimental": False},
           "coverage": {k: {} for k in vv.COVERAGE_KEYS}}
    return {**doc, **over}


def write_view(root: Path, latest: str = API, snaps=(API, DUMP)) -> Path:
    """A minimal data directory as the site reads it."""
    w = lambda p, doc: (root / p).parent.mkdir(parents=True, exist_ok=True) or (root / p).write_text(json.dumps(doc))  # noqa: E731
    w("index.json", {"schema_version": 1, "latest": latest,
                     "runs": [{"snapshot_id": sid, "path": f"snapshots/{sid}/summary.json"} for sid in snaps]})
    w("latest/summary.json", summary(latest))
    w("latest/backlog.json", {"kind": "Backlog", "snapshot_id": latest, "engines": {}})
    w("supplemental/classes/configiq.json", {"c": 1})
    w("legacy/point-ids.json", {"p": 1})
    for sid in snaps:
        w(f"snapshots/{sid}/summary.json", summary(sid, provenance={"ingest": "api" if "_ix-api-" in sid else None}))
    return root


@pytest.fixture(autouse=True)
def no_schema_run(monkeypatch):
    """validate_summary_v2.py is tested on the real data below; the fixtures here are not full summaries."""
    monkeypatch.setattr(vv, "schema_problems", lambda path: [])


@pytest.fixture
def site(tmp_path):
    """A store whose archive holds a git-like data directory's snapshots, with the first view promoted from it (issue #214)."""
    data = write_view(tmp_path / "data")
    shutil.copytree(data / "snapshots", tmp_path / "store" / ss.ARCHIVE)  # the one-time copy by hand (issue #214)
    s = ss.Site(tmp_path / "store")
    s.seed("100", data)
    s.promote("100")
    s.mark_uploaded("100")
    return s


def night(s: ss.Site, run_id: str, new_snapshot: str | None = None) -> Path:
    """What run-night does: seed staging, rewrite latest/ atomically, maybe add a snapshot, rebuild the index."""
    stage = s.seed(run_id)
    sid = new_snapshot or API
    atomic_write.write_text(stage / "latest" / "summary.json", json.dumps(summary(sid)))
    atomic_write.write_text(stage / "latest" / "backlog.json", json.dumps({"kind": "Backlog", "snapshot_id": sid, "engines": {}}))
    if new_snapshot:
        atomic_write.write_text(stage / "snapshots" / sid / "summary.json", json.dumps(summary(sid)))
    update_index.main(["--data-dir", str(stage), "--keep-api", "5"])
    return stage


def tree_bytes(root: Path) -> dict[str, bytes]:
    return {k: v.read_bytes() for k, v in ss.tree(root).items()}


def test_the_first_view_is_built_from_git_data_with_its_snapshots_linked_to_the_archive(site, tmp_path):
    cur = site.current_view()
    assert cur == site.views / "100" and site.pending() is None
    assert tree_bytes(cur) == tree_bytes(tmp_path / "data")
    a, v = site.archive / API / "summary.json", cur / "snapshots" / API / "summary.json"
    assert os.stat(a).st_ino == os.stat(v).st_ino  # shared, not copied
    assert os.stat(cur / "index.json").st_ino != os.stat(tmp_path / "data" / "index.json").st_ino


def test_the_first_view_is_refused_until_the_archive_holds_its_snapshots(tmp_path):
    data = write_view(tmp_path / "data")
    (tmp_path / "store").mkdir()
    with pytest.raises(SystemExit, match="seed the archive first"):
        ss.Site(tmp_path / "store").seed("1", data)
    assert not list((tmp_path / "store" / "site" / "staging").iterdir())


def test_a_night_publishes_its_new_snapshot_through_promote(site):
    new = "2026-12-02_blis-v0.20.0_ix-api-2026-12-02"
    night(site, "200", new)
    assert site.current_view().name == "100"  # nothing changes before promote
    site.promote("200")
    cur = site.current_view()
    assert cur.name == "200" and (site.archive / new / "summary.json").exists()
    assert os.stat(site.archive / new / "summary.json").st_ino == os.stat(cur / "snapshots" / new / "summary.json").st_ino
    assert json.loads((cur / "index.json").read_text())["latest"] == new
    assert not (site.staging / "200").exists()
    assert site.pending() == "200"  # promoted, not yet uploaded
    site.mark_uploaded("200")
    assert site.pending() is None


def test_a_seed_with_git_takes_the_hand_maintained_files_from_git_not_the_store(site, tmp_path):
    git = tmp_path / "git-data"
    (git / "supplemental" / "classes").mkdir(parents=True)
    (git / "supplemental" / "classes" / "configiq.json").write_text('{"c": 2}')  # a by-hand commit (score-configiq.yml)
    (git / "README.md").write_text("git's readme")
    stage = site.seed("200", git=git)
    assert (stage / "supplemental" / "classes" / "configiq.json").read_text() == '{"c": 2}'
    assert (stage / "README.md").read_text() == "git's readme"
    assert not (stage / "legacy").exists()  # git dropped it, so the store's copy is not kept either
    assert (stage / "index.json").read_bytes() == (site.current_view() / "index.json").read_bytes()
    assert json.loads((site.current_view() / "supplemental" / "classes" / "configiq.json").read_text()) == {"c": 1}


def test_a_seed_is_refused_while_git_lists_a_pushed_night_that_was_never_promoted(site, tmp_path):
    new = "2026-12-02_blis-v0.20.0_ix-api-2026-12-02"
    stage = night(site, "200", new)  # publish pushed this night's data/, then promote never ran
    git = tmp_path / "git-data"
    shutil.copytree(stage, git, ignore=shutil.ignore_patterns("snapshots"))  # .gitignore keeps snapshots out of git
    before = tree_bytes(stage)
    with pytest.raises(SystemExit, match=f"git's index lists {new}, which the current view lacks"):
        site.seed("300", git=git)
    assert [p.name for p in site.staging.iterdir()] == ["200"] and tree_bytes(stage) == before
    site.promote("200")  # the rerun the refusal asks for
    assert site.seed("300", git=git).name == "300"


def test_an_index_that_does_not_list_exactly_the_held_snapshots_is_refused(site):
    stage = night(site, "200")
    doc = json.loads((stage / "index.json").read_text())
    doc["runs"] = [r for r in doc["runs"] if r["snapshot_id"] != DUMP] + [{"path": "snapshots/gone/summary.json"}]
    (stage / "index.json").write_text(json.dumps(doc))
    assert ss.index_problems(stage) == ["index.json lists snapshots/gone/summary.json, which the view does not hold",
                                        f"snapshots/{DUMP}/summary.json is not listed in index.json"]
    with pytest.raises(SystemExit, match="not listed in index.json"):
        site.promote("200")
    assert site.current_view().name == "100"


def test_a_rerun_of_a_promoted_night_is_refused_before_it_seeds(site):
    with pytest.raises(SystemExit, match="already promoted"):
        site.seed("100")


def test_a_dump_snapshot_differing_only_by_a_name_filecmp_ignores_by_default_is_refused(tmp_path):
    write_view(tmp_path / "a")
    shutil.copytree(tmp_path / "a", tmp_path / "b")
    assert vv.dump_problems(tmp_path / "b", tmp_path / "a") == []
    (tmp_path / "b" / "snapshots" / DUMP / "tags").write_text("x")
    assert vv.dump_problems(tmp_path / "b", tmp_path / "a") == [f"dump snapshot {DUMP} is missing or changed"]


def test_a_difference_is_a_missing_an_extra_or_a_changed_file(tmp_path):
    write_view(tmp_path / "a")
    shutil.copytree(tmp_path / "a", tmp_path / "b")
    assert ss.differences(tmp_path / "a", tmp_path / "b") == []
    (tmp_path / "b" / "index.json").unlink()
    (tmp_path / "b" / "extra.json").write_text("x")
    (tmp_path / "b" / "latest" / "summary.json").write_text("x")
    assert ss.differences(tmp_path / "a", tmp_path / "b") == [
        "missing index.json", "extra extra.json", "differs latest/summary.json"]


def test_rewrites_and_pruning_in_staging_leave_the_current_view_and_the_archive_intact(site):
    before, archived = tree_bytes(site.current_view()), tree_bytes(site.archive)
    stage = night(site, "200")
    shutil.rmtree(stage / "snapshots" / API)  # what update_index's prune does
    (stage / "latest" / "summary.json").write_text("rewritten")
    assert tree_bytes(site.current_view()) == before and tree_bytes(site.archive) == archived


def test_a_night_killed_before_promote_changes_nothing_and_the_next_night_clears_its_staging(site):
    before = tree_bytes(site.current_view())
    night(site, "200")
    night(site, "300")
    assert [p.name for p in site.staging.iterdir()] == ["300"]
    assert site.current_view().name == "100" and tree_bytes(site.current_view()) == before


def test_staging_that_fails_validation_is_not_promoted(site):
    stage = night(site, "200")
    (stage / "latest" / "backlog.json").unlink()
    with pytest.raises(SystemExit, match="backlog.json"):
        site.promote("200")
    assert site.current_view().name == "100" and (site.staging / "200").is_dir() and not (site.views / "200").exists()


def test_a_changed_dump_snapshot_is_refused(site):
    stage = night(site, "200")
    p = stage / "snapshots" / DUMP / "summary.json"
    p.unlink()  # break the link, then write other bytes
    p.write_text("{}")
    with pytest.raises(SystemExit, match=f"dump snapshot {DUMP}"):
        site.promote("200")


def test_an_archived_snapshot_is_never_overwritten(site):
    stage = night(site, "200")
    p = stage / "snapshots" / API / "summary.json"
    p.unlink()
    p.write_text(json.dumps(summary(API, generated_at="other")))
    with pytest.raises(SystemExit, match="write-once"):
        site.promote("200")
    assert json.loads((site.archive / API / "summary.json").read_text()).get("generated_at") is None
    assert site.current_view().name == "100"


def test_promote_is_idempotent(site):
    night(site, "200")
    site.promote("200")
    view = tree_bytes(site.current_view())
    site.promote("200")
    assert site.current_view().name == "200" and tree_bytes(site.current_view()) == view


def test_a_promote_killed_before_the_flip_is_found_and_finished(site):
    night(site, "200")
    os.rename(site.staging / "200", site.views / "200")  # renamed into views/, killed before the flip
    assert site.current_view().name == "100" and site.pending() == "200"
    site.promote("200")
    assert site.current_view().name == "200"


def test_a_promote_killed_before_the_upload_is_found(site):
    night(site, "200")
    site.promote("200")
    assert site.pending() == "200"


def test_a_hold_stops_promote_and_pending(site):
    night(site, "200")
    site.hold.write_text("rollback")
    assert site.promote("200") is None and site.pending() is None
    assert site.current_view().name == "100" and (site.staging / "200").is_dir()


def push(stage: Path, git: Path) -> None:
    """What publish (or rollback.yml's revert-git) commits: the view's data/ without snapshots (.gitignore)."""
    shutil.rmtree(git, ignore_errors=True)
    shutil.copytree(stage, git, ignore=shutil.ignore_patterns("snapshots"))


def test_a_rollback_restores_a_kept_view_holds_publishing_and_its_release_drops_the_rolled_back_nights(site, tmp_path):
    git = tmp_path / "git-data"
    bad = "2026-12-02_blis-v0.20.0_ix-api-2026-12-02"
    push(night(site, "200", bad), git)
    site.promote("200")
    site.mark_uploaded("200")
    archived = tree_bytes(site.archive)
    assert site.restore("100", "a scoring bug in 200", "someone") == site.views / "100"
    assert site.current_view().name == "100"
    assert json.loads(site.hold.read_text())["view"] == "100" and json.loads(site.hold.read_text())["actor"] == "someone"
    assert tree_bytes(site.archive) == archived  # history is never touched
    assert site.pending() is None  # the newer view 200 is not finished while held
    push(site.current_view(), git)  # revert-git
    held = night(site, "300")  # nights still run under the hold, and are never promoted
    assert site.promote("300") is None and site.current_view().name == "100" and held.is_dir()
    assert site.release() == ["200"]
    assert not site.hold.exists() and site.view_ids() == ["100"] and not (site.uploaded / "200").exists()
    assert (site.archive / bad).is_dir() and site.pending() is None  # 200 is never promoted again
    assert site.seed("400", git=git).name == "400"


def test_under_a_hold_a_seed_is_refused_while_git_still_holds_the_rolled_back_night(site, tmp_path):
    git = tmp_path / "git-data"
    push(night(site, "200", "2026-12-02_blis-v0.20.0_ix-api-2026-12-02"), git)
    site.promote("200")
    site.restore("100", "bad night", "someone")  # revert-git then failed: git still lists 200's snapshot
    with pytest.raises(SystemExit, match="rerun rollback.yml"):
        site.seed("300", git=git)


def test_a_restore_is_refused_for_a_missing_or_invalid_view_and_changes_nothing(site):
    night(site, "200")
    site.promote("200")
    with pytest.raises(SystemExit, match="no view 999 to restore"):
        site.restore("999", "r", "a")
    (site.views / "100" / "latest" / "summary.json").write_text("{trunc")
    with pytest.raises(SystemExit, match="fails validation"):
        site.restore("100", "r", "a")
    assert not site.hold.exists() and site.current_view().name == "200"


def test_views_sort_by_run_then_attempt_so_release_drops_only_the_newer_runs(site):
    for run_id in ("47657966850-10", "47657966851-1", "47657966850-9"):
        (site.views / run_id).mkdir()
    assert site.view_ids() == ["100", "47657966850-9", "47657966850-10", "47657966851-1"]
    site._flip("47657966850-10")
    site.hold.write_text("rollback")
    assert site.release() == ["47657966851-1"]


def test_a_restore_to_the_current_view_is_a_rehearsal_and_its_release_drops_nothing(site):
    site.restore("100", "rehearsal", "someone")
    assert site.current_view().name == "100" and site.hold.exists()
    assert site.release() == [] and site.view_ids() == ["100"]
    with pytest.raises(SystemExit, match="no rollback to release"):
        site.release()


def test_only_the_newest_seven_views_are_kept_and_history_is_not(site):
    for i in range(2, 11):
        sid = f"2026-12-{i:02d}_blis-v0.20.{i}_ix-api-2026-12-{i:02d}"
        night(site, str(i * 100), sid)
        site.promote(str(i * 100))
    assert site.view_ids() == [str(i * 100) for i in range(4, 11)]
    assert not (site.uploaded / "100").exists()
    assert len(list(site.archive.iterdir())) == 2 + 9  # every snapshot ever promoted
    assert len(list((site.current_view() / "snapshots").iterdir())) == 5 + 1  # keep_api API ones plus the dump one


def test_the_committed_data_passes_the_publish_validations(monkeypatch):
    monkeypatch.undo()  # run the real validate_summary_v2.py
    assert vv.problems(REPO / "data") == []  # git holds no snapshots (issue #214); promote checks the dump ones


def test_each_validation_names_its_problem(tmp_path):
    v = write_view(tmp_path / "v")
    assert vv.problems(v) == []
    (v / "latest" / "summary.json").write_text(json.dumps(summary(API, schema_version=2)))
    assert any("COV-7" in p for p in vv.problems(v))
    (v / "latest" / "summary.json").write_text(json.dumps(summary(API, provenance={"experimental": True})))
    assert any("experimental" in p for p in vv.problems(v))
    (v / "latest" / "summary.json").write_text(json.dumps(summary("other")))
    assert any("not the backlog" in p for p in vv.problems(v))
    (v / "index.json").write_text("{trunc")
    assert any("index.json" in p for p in vv.problems(v))


def test_the_cli_runs_each_subcommand_the_workflow_calls(tmp_path, capsys):
    """api-nightly.yml shells out to these exact arguments; a renamed flag fails here, not on a night."""
    data = write_view(tmp_path / "data")
    shutil.copytree(data / "snapshots", tmp_path / "store" / ss.ARCHIVE)
    store = ["--store", str(tmp_path / "store")]
    assert ss.main(["seed", *store, "--run-id", "100", "--from", str(data), "--git", str(data)]) == 0
    assert ss.main(["check", *store, "--run-id", "100"]) == 0
    assert ss.main(["promote", *store, "--run-id", "100"]) == 0
    capsys.readouterr()
    assert ss.main(["pending", *store]) == 0 and capsys.readouterr().out == "100\n"
    assert ss.main(["mark-uploaded", *store, "--run-id", "100"]) == 0
    assert ss.main(["pending", *store]) == 0 and capsys.readouterr().out == ""
    assert ss.main(["restore", *store, "--run-id", "100", "--reason", "rehearsal", "--actor", "someone"]) == 0
    assert capsys.readouterr().out.strip().endswith("site/views/100")
    assert ss.main(["release", *store]) == 0 and capsys.readouterr().out == ""  # a rehearsal drops nothing


def test_check_finds_an_archive_collision_and_changes_nothing(site, capsys):
    stage = night(site, "200")
    p = stage / "snapshots" / API / "summary.json"
    p.unlink()
    p.write_text(json.dumps(summary(API, generated_at="other")))
    before = [tree_bytes(d) for d in (site.archive, site.views, stage)]
    assert ss.main(["check", "--store", str(site.store), "--run-id", "200"]) == 1
    assert "write-once" in capsys.readouterr().err
    assert [tree_bytes(d) for d in (site.archive, site.views, stage)] == before and site.current_view().name == "100"


def test_a_rollback_holds_the_nightly_and_deploys_exactly_the_restored_view():
    """rollback.yml and api-nightly.yml share the store, so they share a concurrency group; under the hold nothing publishes."""
    import yaml
    wf = lambda name: yaml.safe_load((REPO / ".github" / "workflows" / name).read_text())  # noqa: E731
    rb, night_, pages = wf("rollback.yml"), wf("api-nightly.yml"), wf("pages.yml")
    assert rb["concurrency"] == night_["concurrency"] == {"group": "api-nightly", "cancel-in-progress": False}
    jobs = rb["jobs"]
    assert "store_site.py restore" in jobs["restore"]["steps"][-2]["run"]
    assert jobs["restore"]["steps"][-1]["with"]["name"] == "site-view"
    assert "orchestrator/nightly/publish.sh" in jobs["revert-git"]["steps"][-1]["run"]
    assert "site_view_run=\"$GITHUB_RUN_ID\"" in jobs["pages"]["steps"][0]["run"]
    assert "store_site.py release" in jobs["release"]["steps"][-1]["run"]
    assert jobs["rescore"]["if"] == "${{ needs.release.outputs.rescore == 'true' }}"
    assert "rescore_window=true" in jobs["rescore"]["steps"][0]["run"]
    assert "site_view_run" in pages[True]["workflow_dispatch"]["inputs"]
    assert "rescore_window" in night_[True]["workflow_dispatch"]["inputs"]
    # The rescore night (or any night whose state is the rolled-back night's) drops the state and rescores configiq with the
    # newest release: resolve_blis.sh decides both, and run-night reads them from resolve.
    resolve = night_["jobs"]["resolve"]
    assert resolve["outputs"]["rescore"] == "${{ steps.r.outputs.rescore }}"
    assert resolve["steps"][-1]["env"]["RESCORE_WINDOW"] == "${{ inputs.rescore_window && 'true' || 'false' }}"
    steps = {s.get("name"): s for s in night_["jobs"]["run-night"]["steps"]}
    assert steps["Score the release"]["env"]["RESCORE_WINDOW"] == "${{ needs.resolve.outputs.rescore }}"
    assert "rm -f state/last-run-api.json" in steps["Score the release"]["run"]
    assert steps["Score configiq with the night's build"]["if"] == "${{ needs.resolve.outputs.configiq == 'true' }}"
    for job in ("restore", "release"):  # never from another branch: Pages deploys only main's site-view
        assert 'if [ "$GITHUB_REF" != refs/heads/main ]' in jobs[job]["steps"][-2 if job == "restore" else -1]["run"]
    assert "needs.validate.outputs.held != 'true'" in night_["jobs"]["publish"]["if"]
    assert night_["jobs"]["validate"]["outputs"]["held"] == "${{ steps.hold.outputs.held }}"
