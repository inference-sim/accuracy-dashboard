"""The committed snapshots are copied into the store's archive byte for byte, once, and never overwritten."""
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import seed_archive as sa  # noqa: E402


def snapshots(root: Path, **ids: dict[str, bytes]) -> Path:
    for sid, files in ids.items():
        for rel, data in files.items():
            (root / sid / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / sid / rel).write_bytes(data)
    return root


@pytest.fixture
def src(tmp_path):
    return snapshots(tmp_path / "snapshots", a={"summary.json": b'{"a":1}\n'}, b={"summary.json": b"b", "x/y.json": b"y"})


@pytest.fixture
def store(tmp_path):
    (tmp_path / "store").mkdir()
    return tmp_path / "store"


def archived(store: Path) -> dict[str, bytes]:
    root = store / sa.ARCHIVE
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def test_every_snapshot_is_copied_byte_for_byte_and_a_second_run_changes_nothing(src, store, capsys):
    assert sa.seed(src, store) == 0
    want = {"a/summary.json": b'{"a":1}\n', "b/summary.json": b"b", "b/x/y.json": b"y"}
    assert archived(store) == want
    assert sa.seed(src, store) == 0 and sa.seed(src, store, check=True) == 0
    assert archived(store) == want
    assert "kept    a" in capsys.readouterr().out
    assert not [p for p in (store / sa.ARCHIVE).iterdir() if p.name.startswith(".")]  # no temp directory left behind


def test_check_writes_nothing_and_fails_while_a_snapshot_is_missing(src, store, capsys):
    assert sa.seed(src, store, check=True) == 1
    assert not (store / "site").exists()
    assert "missing a" in capsys.readouterr().out


def test_an_archived_snapshot_with_different_bytes_is_refused_and_left_as_it_was(src, store, capsys):
    snapshots(store / sa.ARCHIVE, a={"summary.json": b"other"})
    assert sa.seed(src, store) == 1
    assert (store / sa.ARCHIVE / "a" / "summary.json").read_bytes() == b"other"
    assert archived(store)["b/x/y.json"] == b"y"  # the others are still copied
    assert "REFUSED a" in capsys.readouterr().out


def test_an_extra_file_in_the_archive_is_a_difference_too(src, store):
    snapshots(store / sa.ARCHIVE, a={"summary.json": b'{"a":1}\n', "more.json": b"m"})
    assert sa.seed(src, store, check=True) == 1


def test_an_id_only_the_store_holds_is_listed_and_left_alone(src, store, capsys):
    snapshots(store / sa.ARCHIVE, z={"summary.json": b"z"})
    assert sa.seed(src, store) == 0
    assert archived(store)["z/summary.json"] == b"z"
    assert "store only z" in capsys.readouterr().out


def test_a_failed_copy_leaves_no_partial_snapshot(src, store, monkeypatch):
    monkeypatch.setattr(sa, "differences", lambda a, b: ["differs summary.json"])
    with pytest.raises(SystemExit, match="does not match"):
        sa.copy_verified(src / "a", store / "a")
    assert list(store.iterdir()) == []


def test_an_unmounted_store_stops_before_anything(src, tmp_path):
    with pytest.raises(SystemExit, match="not mounted"):
        sa.seed(src, tmp_path / "nowhere")


def test_the_committed_snapshots_seed_cleanly(store):
    snaps = HERE.parent.parent / "data" / "snapshots"
    assert sa.seed(snaps, store) == 0
    assert sorted(p.name for p in (store / sa.ARCHIVE).iterdir()) == sorted(p.name for p in snaps.iterdir() if p.is_dir())
