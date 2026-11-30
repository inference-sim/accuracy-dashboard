"""Store a published summary's repeated per-point blocks once.

Each scored point of a published summary carries its whole fidelity record, and three blocks of it (`args`, `substitutions`
and `blis_kernel_provenance`) are the same for many points: 4,799 scored points held 584, 1,590 and 178 distinct values of them.
Written in full, that is 115 MB of 143 MB, and GitHub refuses a file over 100 MB. Written with each distinct value once, in a
table `interned` at the top of the document and a reference in each point, the same night is about 47 MB.

This is an encoding, not a change of content: `expand(intern(doc)) == doc`, the schemas describe the expanded document, and
every reader of a published summary (the site's loader, the nightly's merge, the validators) expands it first (`load`, `loads`).
A summary written before this encoding has no table and is read as it is.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

TABLE = "interned"
REF = "$interned"
BLOCKS = ("args", "substitutions", "blis_kernel_provenance")
MIN_BYTES = 200      # a block shorter than this is left in the point: the reference would not be smaller


def _canonical(v) -> str:
    return json.dumps(v, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _fidelities(node):
    """Every fidelity dict of a point (a dict that holds a `point_id` and a `fidelity` dict), wherever it sits."""
    if isinstance(node, dict):
        f = node.get("fidelity")
        if "point_id" in node and isinstance(f, dict):
            yield f
        for k, v in node.items():
            if k != TABLE:
                yield from _fidelities(v)
    elif isinstance(node, list):
        for v in node:
            yield from _fidelities(v)


def intern(doc: dict) -> dict:
    """A copy of the summary with each large repeated block of a point's fidelity replaced by a reference to the table."""
    if not isinstance(doc, dict) or TABLE in doc:
        return doc
    out = copy.deepcopy(doc)
    table: dict[str, object] = {}
    for f in _fidelities(out):
        for name in BLOCKS:
            if name not in f or (isinstance(f[name], dict) and REF in f[name]):
                continue
            text = _canonical(f[name])
            if len(text) < MIN_BYTES:
                continue
            key = hashlib.sha256(text.encode("utf-8")).hexdigest()[:20]
            if key in table and _canonical(table[key]) != text:
                raise ValueError(f"two different {name} blocks share the reference {key}")
            table.setdefault(key, f[name])
            f[name] = {REF: key}
    if table:
        out[TABLE] = table
    return out


def expand(doc: dict) -> dict:
    """The summary as it was before `intern`: every reference replaced by its block, the table removed. In place; returns doc."""
    if not isinstance(doc, dict) or TABLE not in doc:
        return doc
    table = doc.pop(TABLE)
    for f in _fidelities(doc):
        for name in BLOCKS:
            v = f.get(name)
            if isinstance(v, dict) and set(v) == {REF}:
                if v[REF] not in table:
                    raise ValueError(f"fidelity.{name} refers to {v[REF]}, which the summary's table does not hold")
                f[name] = copy.deepcopy(table[v[REF]])
    return doc


def loads(text: str):
    return expand(json.loads(text))


def load(path) -> object:
    return loads(Path(path).read_text())


def main(argv=None) -> int:
    """interned.py expand IN OUT: write a published summary as the full document, in the encoding published_dumps uses
    (compact, key order kept, one trailing newline), so a file built now can be compared with one committed in full."""
    import sys
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 3 or args[0] != "expand":
        print(__doc__ and "usage: interned.py expand IN OUT", file=sys.stderr)
        return 2
    Path(args[2]).write_text(json.dumps(load(args[1]), separators=(",", ":"), sort_keys=False, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
