#!/usr/bin/env python3
"""The published site in the cluster store: seed a night's staging view, promote it, find a promote left unfinished, and roll
back to a kept view.

    store_site.py seed --store /store --run-id ID [--from DATA_DIR] [--git DATA_DIR]
    store_site.py promote --store /store --run-id ID
    store_site.py check --store /store --run-id ID
    store_site.py mark-uploaded --store /store --run-id ID
    store_site.py pending --store /store
    store_site.py restore --store /store --run-id ID --reason TEXT --actor LOGIN
    store_site.py release --store /store

Discussion #207, 4.1 to 4.3 and 4.5. The layout under STORE/site/:

    archive/snapshots/<id>/   every snapshot ever promoted; write-once, never pruned
    views/<run_id>/           a complete published view: index.json, latest/, supplemental/, legacy/, snapshots/
    current -> views/<id>     the only thing readers resolve; flipped by one rename(2)
    staging/<run_id>/         the view a night is building
    uploaded/<run_id>         this view's site-view artifact was uploaded
    hold                      present while a rollback is in effect (JSON: view, reason, actor, at): promote does
                              nothing, pending finds nothing, and the nightly's publish is skipped

seed     deletes every other staging directory (there is one writer, so none is in progress), then builds staging/<run_id>
         from the current view, or with --from from a data directory (the first view, built from git's data/; its
         snapshots were copied into archive/ by hand once, issue #214). index.json, latest/, supplemental/ and legacy/ are real copies, since a night rewrites them;
         every snapshot is a hardlink to archive/, and a snapshot the archive does not hold byte for byte is refused.
         With --git, README.md, supplemental/ and legacy/ are then replaced by git's (they change by hand between nights,
         e.g. the configiq pair score-configiq.yml writes), so the store's older copies never revert them. Before any
         staging is deleted, a seed with --git is refused when git's index.json lists a snapshot the source view lacks
         (a night publish pushed but promote never flipped), so that staging survives for its promote to be rerun. Under
         a hold nothing is published, so git matches the restored view; when it does not (rollback.yml's revert-git never
         pushed), seed refuses and names the rollback to rerun.
promote  checks staging with the publish job's validations (validate_view.py, dump snapshots against the current view,
         index.json listing exactly the snapshots staging holds),
         links each new snapshot into archive/ (an archived id with other bytes is refused), renames staging into views/,
         flips current, and keeps the newest 7 views. Run again on a promoted run id, it finishes the flip and does nothing
         else. It prints the view's path, for the workflow to upload as the site-view artifact.
check    runs promote's checks on staging/<run_id> (the validations and the archive's write-once rule) and changes
         nothing; a dry run's promote.
mark-uploaded  writes uploaded/<run_id> once that upload succeeded.
pending  prints the newest view's run id when current does not point at it or it was never uploaded (a promote killed
         before the flip or the upload), so the next night finishes it first; prints nothing otherwise.
restore  rolls back to views/<run_id> (rollback.yml): checks it with promote's validations and its snapshots against the
         archive, writes hold, and flips current to it. It prints the view's path, for the workflow to upload as a new
         site-view. Run again under a hold, it moves the hold to the new view.
release  ends a rollback: deletes the views newer than current (the nights rolled back; their snapshots stay in archive/,
         so pending never promotes one again), then deletes hold. It prints the run ids it deleted, one per line; none
         after a rehearsal (a restore of the current view), so the workflow knows whether the window needs a rescore.

Every command but pending and check holds an exclusive flock on STORE/.lock. Nothing writes inside views/ or archive/ after promote.
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import atomic_write  # noqa: E402
import validate_view  # noqa: E402

KEEP_VIEWS = 7
COPIED = ("index.json", "latest", "supplemental", "legacy")  # rewritten by a night: never shared with another tree
GIT_OWNED = ("README.md", "supplemental", "legacy")  # maintained in git; seed --git takes them from there
ARCHIVE = Path("site/archive/snapshots")


def run_key(run_id: str) -> tuple[int, int]:
    """A <run>-<attempt> id's sort key: by run, then attempt, as numbers (so 1-10 sorts after 1-9 and before 2-1)."""
    run, _, attempt = run_id.partition("-")
    return int(run), int(attempt or 0)


def tree(root: Path) -> dict[str, Path]:
    """Every regular file under ROOT by its relative path. A symlink or other special file is refused."""
    files = {}
    for p in sorted(root.rglob("*")):
        if p.is_symlink() or not (p.is_file() or p.is_dir()):
            raise SystemExit(f"site: {p} is not a regular file or directory")
        if p.is_file():
            files[p.relative_to(root).as_posix()] = p
    return files


def differences(src: Path, dst: Path) -> list[str]:
    """What keeps DST from being a byte-identical copy of SRC; empty when it is one."""
    a, b = tree(src), tree(dst)
    out = [f"missing {k}" for k in sorted(a.keys() - b.keys())]
    out += [f"extra {k}" for k in sorted(b.keys() - a.keys())]
    out += [f"differs {k}" for k in sorted(a.keys() & b.keys()) if not validate_view.same_file(a[k], b[k])]
    return out


def index_problems(view: Path) -> list[str]:
    """What keeps VIEW's index.json from listing exactly the snapshots it holds (git cross-checked this until issue #214)."""
    index, err = validate_view._load(view / "index.json")
    if err:
        return []  # validate_view names it
    listed = {r.get("path") for r in index.get("runs") or []}
    held = {f"snapshots/{p.parent.name}/summary.json" for p in (view / "snapshots").glob("*/summary.json")}
    return ([f"index.json lists {p}, which the view does not hold" for p in sorted(listed - held, key=str)]
            + [f"{p} is not listed in index.json" for p in sorted(held - listed)])


def unpromoted(git: Path, view: Path) -> list[str]:
    """Snapshot ids git's index.json lists that VIEW does not hold: a night publish pushed but promote never flipped."""
    if not (git / "index.json").is_file():
        return []
    index, err = validate_view._load(git / "index.json")
    if err:
        raise SystemExit(f"site: git's index.json: {err}")
    paths = {r.get("path") for r in index.get("runs") or []}  # keyed like index_problems; snapshot_id can differ from the dir
    return sorted(Path(p).parent.name for p in paths if p and not (view / p).is_file())


def view_problems(view: Path, current: Path | None) -> list[str]:
    """promote's checks: the publish job's validations, the dump snapshots against CURRENT, and the index against snapshots/."""
    return validate_view.problems(view, current) + index_problems(view)


class Site:
    def __init__(self, store: Path):
        if not Path(store).is_dir():
            raise SystemExit(f"site: the store {store} is not mounted")
        self.store = Path(store)
        self.root = self.store / "site"
        self.archive = self.store / ARCHIVE
        self.views, self.staging, self.uploaded = self.root / "views", self.root / "staging", self.root / "uploaded"
        self.current, self.hold = self.root / "current", self.root / "hold"

    @contextlib.contextmanager
    def lock(self):
        with open(self.store / ".lock", "a") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fh, fcntl.LOCK_UN)

    def current_view(self) -> Path | None:
        return self.root / os.readlink(self.current) if self.current.is_symlink() else None

    def view_ids(self) -> list[str]:
        """Run ids of the views, oldest first (GitHub run ids grow)."""
        ids = [p.name for p in self.views.iterdir() if p.is_dir()] if self.views.is_dir() else []
        return sorted(ids, key=run_key)

    # ---------------------------------------------------------------- seed
    def seed(self, run_id: str, source: Path | None = None, git: Path | None = None) -> Path:
        with self.lock():
            src = source or self.current_view()
            if src is None:
                raise SystemExit("site: there is no current view to seed from; build the first one with --from")
            if (self.views / run_id).exists():
                raise SystemExit(f"site: view {run_id} is already promoted; run promote to finish it instead of a new night")
            if git and (ahead := unpromoted(git, src)):
                if self.hold.exists():
                    raise SystemExit(f"site: under the hold git's index lists {', '.join(ahead)}, which the restored view "
                                     "lacks (rollback.yml's revert-git never pushed); rerun rollback.yml with the same view")
                pushed = self._pushed_staging(git)
                rerun = f"rerun promote --run-id {pushed.name}" if pushed else "rerun its promote"
                raise SystemExit(f"site: git's index lists {', '.join(ahead)}, which the current view lacks (a pushed "
                                 f"night was never promoted); {rerun}. Staging is kept for it.")
            if self.staging.is_dir():
                for old in self.staging.iterdir():
                    shutil.rmtree(old)
            stage = self.staging / run_id
            stage.mkdir(parents=True)
            for name in COPIED:
                if (src / name).is_dir():
                    shutil.copytree(src / name, stage / name, symlinks=False)
                elif (src / name).is_file():
                    shutil.copyfile(src / name, stage / name)
            snaps = sorted(p.name for p in (src / "snapshots").iterdir() if p.is_dir()) if (src / "snapshots").is_dir() else []
            for sid in snaps:
                archived = self.archive / sid
                if not archived.is_dir() or differences(src / "snapshots" / sid, archived):
                    shutil.rmtree(stage)
                    raise SystemExit(f"site: snapshot {sid} is not in {self.archive} byte for byte; seed the archive first")
                self._link_tree(archived, stage / "snapshots" / sid)
            for name in GIT_OWNED if git else ():
                if (stage / name).is_dir():
                    shutil.rmtree(stage / name)
                (stage / name).unlink(missing_ok=True)
                if (git / name).is_dir():
                    shutil.copytree(git / name, stage / name, symlinks=False)
                elif (git / name).is_file():
                    shutil.copyfile(git / name, stage / name)
            print(f"seeded {stage} from {src}: {len(snaps)} snapshots linked from the archive")
            return stage

    def _pushed_staging(self, git: Path) -> Path | None:
        """The newest staging directory whose index.json is git's byte for byte: the night publish pushed."""
        dirs = sorted((p for p in self.staging.iterdir() if p.is_dir()), key=lambda p: run_key(p.name)) \
            if self.staging.is_dir() else []
        return next((d for d in reversed(dirs) if (d / "index.json").is_file()
                     and validate_view.same_file(d / "index.json", git / "index.json")), None)

    @staticmethod
    def _link_tree(src: Path, dst: Path) -> None:
        for rel, f in tree(src).items():
            (dst / rel).parent.mkdir(parents=True, exist_ok=True)
            os.link(f, dst / rel)
        dst.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------- promote
    def promote(self, run_id: str, check=view_problems) -> Path | None:
        with self.lock():
            if self.hold.exists():
                print(f"site: {self.hold} is present (a rollback is in effect); promote does nothing")
                return None
            stage, view = self.staging / run_id, self.views / run_id
            if stage.is_dir():
                if view.exists():
                    raise SystemExit(f"site: both {stage} and {view} exist; refusing to guess which is the night's")
                if found := check(stage, self.current_view()):
                    raise SystemExit("site: staging fails validation; nothing was promoted:\n  " + "\n  ".join(found))
                snaps = stage / "snapshots"
                for d in sorted(snaps.iterdir()) if snaps.is_dir() else []:
                    self._archive(d)
                self.views.mkdir(parents=True, exist_ok=True)
                os.rename(stage, view)
            elif not view.is_dir():
                raise SystemExit(f"site: neither {stage} nor {view} exists")
            self._flip(run_id)
            self._prune()
            print(view)
            return view

    def check(self, run_id: str, check=view_problems) -> list[str]:
        """What would make promote refuse staging/RUN_ID: its validations, then each snapshot archived with other bytes."""
        stage = self.staging / run_id
        if not stage.is_dir():
            raise SystemExit(f"site: {stage} does not exist")
        found = check(stage, self.current_view())
        snaps = stage / "snapshots"
        for d in sorted(snaps.iterdir()) if snaps.is_dir() else []:
            if (self.archive / d.name).is_dir() and (diff := differences(d, self.archive / d.name)):
                found.append(f"snapshot {d.name} is archived with other bytes ({', '.join(diff)}); archived snapshots are write-once")
        return found

    def _archive(self, snap: Path) -> None:
        dst = self.archive / snap.name
        if dst.is_dir():
            if diff := differences(snap, dst):
                raise SystemExit(f"site: snapshot {snap.name} is archived with other bytes ({', '.join(diff)}); "
                                 "archived snapshots are write-once")
            return
        tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        self._link_tree(snap, tmp)
        os.rename(tmp, dst)

    def _flip(self, run_id: str) -> None:
        target = f"views/{run_id}"
        if self.current.is_symlink() and os.readlink(self.current) == target:
            return
        tmp = self.root / f".current.{os.getpid()}.tmp"
        tmp.unlink(missing_ok=True)
        os.symlink(target, tmp)
        os.replace(tmp, self.current)

    def _prune(self) -> None:
        cur = self.current_view()
        ids = self.view_ids()
        for old in ids[:-KEEP_VIEWS]:
            if cur is not None and cur.name == old:
                continue
            shutil.rmtree(self.views / old)
            (self.uploaded / old).unlink(missing_ok=True)

    # ---------------------------------------------------------------- after the upload
    def mark_uploaded(self, run_id: str) -> None:
        with self.lock():
            if not (self.views / run_id).is_dir():
                raise SystemExit(f"site: there is no view {run_id} to mark uploaded")
            atomic_write.write_text(self.uploaded / run_id, "")

    def pending(self) -> str | None:
        if self.hold.exists() or not (ids := self.view_ids()):
            return None
        newest, cur = ids[-1], self.current_view()
        done = cur is not None and cur.name == newest and (self.uploaded / newest).exists()
        return None if done else newest

    # ---------------------------------------------------------------- rollback (discussion #207, 4.5)
    def restore(self, run_id: str, reason: str, actor: str, check=view_problems) -> Path:
        with self.lock():
            view = self.views / run_id
            if not view.is_dir():
                kept = ", ".join(self.view_ids()) or "none"
                raise SystemExit(f"site: there is no view {run_id} to restore (kept: {kept})")
            found = check(view, None)  # not against current: current is the view being rolled back
            snaps = view / "snapshots"
            for d in sorted(snaps.iterdir()) if snaps.is_dir() else []:
                if not (self.archive / d.name).is_dir() or differences(d, self.archive / d.name):
                    found.append(f"snapshot {d.name} is not in the archive byte for byte")
            if found:
                raise SystemExit(f"site: view {run_id} fails validation; nothing was changed:\n  " + "\n  ".join(found))
            atomic_write.write_text(self.hold, json.dumps({"view": run_id, "reason": reason, "actor": actor,
                                                          "at": datetime.now(timezone.utc).isoformat(timespec="seconds")}))
            self._flip(run_id)
            print(view)
            return view

    def release(self) -> list[str]:
        with self.lock():
            if not self.hold.exists():
                raise SystemExit(f"site: {self.hold} is not present; there is no rollback to release")
            cur = self.current_view()
            if cur is None:
                raise SystemExit("site: there is no current view; refusing to release the hold")
            ids = self.view_ids()
            dropped = ids[ids.index(cur.name) + 1:]  # view ids sort by age, so these are the nights rolled back
            for old in dropped:
                shutil.rmtree(self.views / old)
                (self.uploaded / old).unlink(missing_ok=True)
            self.hold.unlink()
            print(f"site: released the hold on {cur.name}; dropped the rolled-back views: {', '.join(dropped) or 'none'}",
                  file=sys.stderr)
            return dropped


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("seed", "promote", "check", "mark-uploaded", "pending", "restore", "release"):
        p = sub.add_parser(name)
        p.add_argument("--store", type=Path, required=True)
        if name not in ("pending", "release"):
            p.add_argument("--run-id", required=True)
        if name == "restore":
            p.add_argument("--reason", required=True)
            p.add_argument("--actor", required=True)
        if name == "seed":
            p.add_argument("--from", dest="source", type=Path, help="a data directory to build the view from instead of current")
            p.add_argument("--git", type=Path, help="git's data directory: its README.md, supplemental/ and legacy/ replace the view's")
    args = ap.parse_args(argv)
    site = Site(args.store)
    if args.cmd == "seed":
        site.seed(args.run_id, args.source, args.git)
    elif args.cmd == "promote":
        site.promote(args.run_id)
    elif args.cmd == "check":
        if found := site.check(args.run_id):
            print("site: staging fails promote's checks:\n  " + "\n  ".join(found), file=sys.stderr)
            return 1
        print(f"staging/{args.run_id} passes promote's checks")
    elif args.cmd == "mark-uploaded":
        site.mark_uploaded(args.run_id)
    elif args.cmd == "pending":
        if run_id := site.pending():
            print(run_id)
    elif args.cmd == "restore":
        site.restore(args.run_id, args.reason, args.actor)
    elif args.cmd == "release":
        for run_id in site.release():
            print(run_id)
    return 0


if __name__ == "__main__":
    sys.exit(main())
