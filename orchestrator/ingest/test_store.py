"""The persistent store (discussion #207): what GitHub and the API expire is kept and served back, and
the published files are replaced atomically, so a rewrite never reaches another tree that hardlinks them."""
import io
import json
import os
import sys
import urllib.error
import zipfile
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import api  # noqa: E402
import artifacts as art  # noqa: E402
import atomic_write  # noqa: E402
import clients  # noqa: E402
import nightly_run as nr  # noqa: E402
import update_index as ui  # noqa: E402


def _gone(code=404):
    return urllib.error.HTTPError("u", code, "gone", {}, io.BytesIO(b""))


def _art(i, expired=False):
    return art.Artifact(id=i, name=f"bmk_{i}", created_at="2026-11-01T00:00:00Z", expired=expired, size=1)


class Listing(art.GitHubArtifacts):
    """A client whose live listing is whatever the test sets: a list, or an HTTPError to raise."""
    live = None

    def list(self, run_id):
        if isinstance(self.live, Exception):
            raise self.live
        return list(self.live)


def _client(tmp_path, live, store=True):
    g = Listing("o/r", None, tmp_path / "artifacts", store=tmp_path if store else None)
    g.live = live
    return g


# ---------------------------------------------------------------- artifact listings

def test_a_run_github_has_deleted_is_listed_as_last_seen(tmp_path):
    _client(tmp_path, [_art(1), _art(2)]).list_cached("7")
    later = _client(tmp_path, _gone(410))
    assert [a.id for a in later.list_cached("7")] == [1, 2]


def test_an_artifact_dropped_from_a_live_listing_stays_listed(tmp_path):
    _client(tmp_path, [_art(1), _art(2)]).list_cached("7")
    got = _client(tmp_path, [_art(2), _art(3)]).list_cached("7")
    assert [a.id for a in got] == [2, 3, 1]          # live order first, then the kept-only ones
    kept = json.loads((tmp_path / "listings" / "7.json").read_text())
    assert [d["id"] for d in kept] == [1, 2, 3]


def test_an_expired_artifact_whose_zip_is_kept_is_live_to_the_join(tmp_path):
    (tmp_path / "artifacts").mkdir()
    (tmp_path / "artifacts" / "1.zip").write_bytes(b"zip")
    got = {a.id: a.expired for a in _client(tmp_path, [_art(1, expired=True), _art(2, expired=True)]).list_cached("7")}
    assert got == {1: False, 2: True}                 # 2 was never downloaded: still expired
    kept = {d["id"]: d["expired"] for d in json.loads((tmp_path / "listings" / "7.json").read_text())}
    assert kept == {1: True, 2: True}                 # the kept listing records what GitHub said


def test_a_gone_run_never_listed_is_still_gone(tmp_path):
    with pytest.raises(urllib.error.HTTPError):
        _client(tmp_path, _gone()).list_cached("7")


def test_a_listing_error_other_than_gone_is_raised_even_with_a_kept_listing(tmp_path):
    _client(tmp_path, [_art(1)]).list_cached("7")
    with pytest.raises(urllib.error.HTTPError) as e:
        _client(tmp_path, _gone(500)).list_cached("7")
    assert e.value.code == 500


def test_without_a_store_nothing_is_kept(tmp_path):
    g = _client(tmp_path, [_art(1)], store=False)
    assert [a.id for a in g.list_cached("7")] == [1]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["artifacts"]


# ---------------------------------------------------------------- run commits and job logs

def _job_archive():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("1_bench a.txt", "python3 benchmark_serving.py --result-filename res_a.json\n")
    return buf.getvalue()


@pytest.fixture
def github(monkeypatch):
    """GitHub's REST API, as a dict the test edits: the run's status, and whether the log archive still exists."""
    world = {"status": "completed", "archive": _job_archive(), "calls": 0}

    def get_json(url, *a, **k):
        world["calls"] += 1
        if url.endswith("/actions/runs/7"):
            if world.get("run_gone"):
                raise _gone()
            return {"head_sha": "ab" * 20, "head_commit": {"timestamp": "2026-11-01T00:00:00Z"},
                    "status": world["status"]}
        if "/jobs?" in url:
            return {"total_count": 1, "jobs": [{"id": 99, "name": "bench a"}]}
        if "/actions/runs/7/attempts/" in url:
            return {"status": world.get("attempt_status", {}).get(url.rsplit("/", 1)[1], world["status"])}
        raise AssertionError(url)

    def get_bytes(url, *a, **k):
        world["calls"] += 1
        if world["archive"] is None:
            raise _gone(410)
        return world["archive"]

    monkeypatch.setattr(clients, "_get_json", get_json)
    monkeypatch.setattr(clients, "_get_bytes", get_bytes)
    return world


def test_a_completed_runs_commit_is_read_from_the_store_after(tmp_path, github):
    assert art.GitHubArtifacts("o/r", None, tmp_path / "a", store=tmp_path).run("7")["sha"] == "ab" * 20
    github["run_gone"] = True
    assert art.GitHubArtifacts("o/r", None, tmp_path / "a", store=tmp_path).run("7")["sha"] == "ab" * 20


def test_an_expired_log_archive_is_read_from_the_store(tmp_path, github):
    index, expired = art.GitHubArtifacts("o/r", None, tmp_path / "a", store=tmp_path).job_logs_cached("7", 1)
    assert (expired, index["res_a"][0]) == (0, 99)
    github["archive"] = None
    index, expired = art.GitHubArtifacts("o/r", None, tmp_path / "a", store=tmp_path).job_logs_cached("7", 1)
    assert (expired, index["res_a"][0]) == (0, 99)


def test_a_running_runs_log_archive_is_not_kept(tmp_path, github):
    # Its archive is still growing: keeping it would freeze a partial log set forever.
    github["status"] = "in_progress"
    art.GitHubArtifacts("o/r", None, tmp_path / "a", store=tmp_path).job_logs_cached("7", 1)
    assert not (tmp_path / "joblogs").exists() and not (tmp_path / "runs").exists()
    github["archive"] = None
    assert art.GitHubArtifacts("o/r", None, tmp_path / "a", store=tmp_path).job_logs_cached("7", 1) == ({}, 1)


def test_a_rerun_attempt_in_progress_is_not_kept(tmp_path, github):
    # The run's doc is kept as completed; a later re-run's attempt 2 is still running and must not be frozen.
    art.GitHubArtifacts("o/r", None, tmp_path / "a", store=tmp_path).run("7")
    github["attempt_status"] = {"2": "in_progress"}
    art.GitHubArtifacts("o/r", None, tmp_path / "a", store=tmp_path).job_logs_cached("7", 2)
    assert (tmp_path / "runs" / "7.json").is_file() and not (tmp_path / "joblogs" / "7" / "2.zip").exists()


def test_an_attempt_that_finishes_during_the_download_is_not_kept(tmp_path, github, monkeypatch):
    # The status is read before the archive: one still in progress then is partial, even if done by the time it lands.
    github["status"] = "in_progress"
    get_bytes = clients._get_bytes

    def finish_during_download(*a, **k):
        github["status"] = "completed"
        return get_bytes(*a, **k)

    monkeypatch.setattr(clients, "_get_bytes", finish_during_download)
    art.GitHubArtifacts("o/r", None, tmp_path / "a", store=tmp_path).job_logs_cached("7", 1)
    assert not (tmp_path / "joblogs" / "7" / "1.zip").exists()


def test_without_a_store_an_expired_archive_is_expired(tmp_path, github):
    art.GitHubArtifacts("o/r", None, tmp_path / "a").job_logs_cached("7", 1)
    github["archive"] = None
    assert art.GitHubArtifacts("o/r", None, tmp_path / "a").job_logs_cached("7", 1) == ({}, 1)


# ---------------------------------------------------------------- API server logs

def test_a_server_log_the_api_drops_is_served_from_the_store(tmp_path):
    answers = {"n": 0}

    def fetch(url, *a, **k):
        answers["n"] += 1
        if answers["n"] > 1:
            raise _gone(413)
        return json.dumps({"serverLog": "non-default args: {}"}).encode()

    kept = api.KeptServerLogs(fetch, tmp_path)
    assert api.server_log(kept, 42) == "non-default args: {}"
    assert api.server_log(kept, 42) == "non-default args: {}"
    assert answers["n"] == 1


def test_an_empty_server_log_is_asked_again(tmp_path):
    answers = {"n": 0}

    def fetch(url, *a, **k):
        answers["n"] += 1
        return json.dumps({"serverLog": None}).encode()

    kept = api.KeptServerLogs(fetch, tmp_path)
    assert api.server_log(kept, 42) is None and api.server_log(kept, 42) is None
    assert answers["n"] == 2 and not list(tmp_path.iterdir())


def test_other_urls_pass_through(tmp_path):
    kept = api.KeptServerLogs(lambda url, *a, **k: url.encode(), tmp_path)
    assert kept(f"{api.API}/rows") == f"{api.API}/rows".encode()
    assert not list(tmp_path.iterdir())


# ---------------------------------------------------------------- atomic, link-safe writes

def test_atomic_write_gives_a_hardlinked_file_a_new_inode(tmp_path):
    shared = tmp_path / "archive.json"
    shared.write_text("old")
    view = tmp_path / "view.json"
    os.link(shared, view)
    atomic_write.write_text(view, "new")
    assert (shared.read_text(), view.read_text()) == ("old", "new")
    assert not [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")]


def test_a_summary_rewritten_in_staging_leaves_the_linked_view_intact(tmp_path):
    current = tmp_path / "current" / "latest" / "summary.json"
    current.parent.mkdir(parents=True)
    current.write_text('{"night": 1}')
    staged = tmp_path / "staging" / "latest" / "summary.json"
    staged.parent.mkdir(parents=True)
    os.link(current, staged)
    nr._write_summary(staged, {"night": 2})
    assert json.loads(current.read_text()) == {"night": 1}
    assert json.loads(staged.read_text()) == {"night": 2}


def test_the_index_rewritten_in_staging_leaves_the_linked_view_intact(tmp_path):
    current = tmp_path / "current"
    current.mkdir()
    (current / "index.json").write_text("{}\n")
    staging = tmp_path / "staging"
    staging.mkdir()
    os.link(current / "index.json", staging / "index.json")
    assert ui.main(["--data-dir", str(staging)]) == 0
    assert (current / "index.json").read_text() == "{}\n"
    assert json.loads((staging / "index.json").read_text())["runs"] == []
