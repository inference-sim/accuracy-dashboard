#!/usr/bin/env python3
"""Copy the snapshots committed to git into the store's write-once archive, once (issue #214, step 1).

    seed_archive.py SNAPSHOTS STORE [--check]

SNAPSHOTS is the committed `data/snapshots/`; STORE is the store's mount path (`/store`). Each `SNAPSHOTS/<id>/` is copied to
`STORE/site/archive/snapshots/<id>/` (discussion #207, 4.1). A snapshot is copied into a temp directory beside the archive,
checked byte for byte against the source, and only then renamed into place, so the archive never holds a partial snapshot.
The archive is write-once: an id already there with the same bytes is left alone, and one with different bytes is refused,
never overwritten. Running it again is safe and copies only what is missing.

With --check it writes nothing and only reports. Either way it exits 1 unless every committed snapshot is in the archive
byte for byte. Ids in the archive that git does not hold are listed and left alone. Git stays the source of truth: nothing
here reads the archive yet, and nothing is removed from git (that is step 2, after `promote` lands).
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

ARCHIVE = Path("site/archive/snapshots")


def tree(root: Path) -> dict[str, Path]:
    """Every regular file under ROOT by its relative path. A symlink or other special file is refused."""
    files = {}
    for p in sorted(root.rglob("*")):
        if p.is_symlink() or not (p.is_file() or p.is_dir()):
            raise SystemExit(f"seed_archive: {p} is not a regular file or directory")
        if p.is_file():
            files[p.relative_to(root).as_posix()] = p
    return files


def same_bytes(a: Path, b: Path, chunk: int = 1 << 20) -> bool:
    if a.stat().st_size != b.stat().st_size:
        return False
    with open(a, "rb") as fa, open(b, "rb") as fb:
        while True:
            x, y = fa.read(chunk), fb.read(chunk)
            if x != y:
                return False
            if not x:
                return True


def differences(src: Path, dst: Path) -> list[str]:
    """What keeps DST from being a byte-identical copy of SRC; empty when it is one."""
    a, b = tree(src), tree(dst)
    out = [f"missing {k}" for k in sorted(a.keys() - b.keys())]
    out += [f"extra {k}" for k in sorted(b.keys() - a.keys())]
    out += [f"differs {k}" for k in sorted(a.keys() & b.keys()) if not same_bytes(a[k], b[k])]
    return out


def copy_verified(src: Path, dst: Path) -> None:
    """Copy SRC to DST through a temp directory in DST's parent; rename only once the copy is fsynced and checked."""
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    try:
        for rel, f in tree(src).items():
            out = tmp / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, out)
            with open(out, "rb") as fh:
                os.fsync(fh.fileno())
        tmp.mkdir(parents=True, exist_ok=True)  # an empty snapshot still gets its directory
        if diff := differences(src, tmp):
            raise SystemExit(f"seed_archive: the copy of {src.name} does not match its source: {', '.join(diff)}")
        os.rename(tmp, dst)  # fails rather than replace if DST appeared meanwhile
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def seed(snapshots: Path, store: Path, *, check: bool = False) -> int:
    if not snapshots.is_dir():
        raise SystemExit(f"seed_archive: {snapshots} is not a directory")
    if not store.is_dir():
        raise SystemExit(f"seed_archive: the store {store} is not mounted")
    archive = store / ARCHIVE
    if not check:
        archive.mkdir(parents=True, exist_ok=True)
    ids = sorted(p.name for p in snapshots.iterdir() if p.is_dir() and not p.is_symlink())
    bad = 0
    for sid in ids:
        src, dst = snapshots / sid, archive / sid
        if dst.exists():
            if diff := differences(src, dst):
                print(f"REFUSED {sid}: the archive already holds different bytes ({', '.join(diff)})")
                bad += 1
            else:
                print(f"kept    {sid}")
        elif check:
            print(f"missing {sid}")
            bad += 1
        else:
            copy_verified(src, dst)
            print(f"copied  {sid}")
    others = sorted(p.name for p in archive.iterdir() if not p.name.startswith(".")) if archive.is_dir() else []
    for sid in sorted(set(others) - set(ids)):
        print(f"store only {sid} (not in git; left alone)")
    print(f"{len(ids) - bad} of {len(ids)} committed snapshots are in {archive} byte for byte")
    return 1 if bad else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("snapshots", type=Path)
    ap.add_argument("store", type=Path)
    ap.add_argument("--check", action="store_true", help="write nothing; only report what is missing or different")
    args = ap.parse_args(argv)
    return seed(args.snapshots, args.store, check=args.check)


if __name__ == "__main__":
    sys.exit(main())
