"""Replace a file atomically: write a temp file in the same directory, fsync it, then os.replace it over the target.

A reader (or a crash) sees the old file or the new one, never a truncated one. It also never writes through an existing
inode, so a file that is hardlinked into another tree (a published view sharing a snapshot with the archive in the
cluster nightly design, discussion #207) gets a new inode here, and the other tree keeps its bytes.
"""
from __future__ import annotations

import os
import threading
from pathlib import Path


def write_bytes(path, data: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Unique per process and thread, so concurrent writers of one path never share a temp file; the last replace wins.
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with open(tmp, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def write_text(path, text: str) -> None:
    write_bytes(path, text.encode("utf-8"))
