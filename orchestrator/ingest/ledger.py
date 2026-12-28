"""The ledger's InferenceX units, as the scoring harness reads them (design §10.2, §11.7).

A point is one ledger unit. Its point_id is the unit_id, taken from the ledger's unit list
(blis-substrate catalog/ledger/units/inferencex.jsonl.gz) by the record's row id, so records the
ledger joins into one unit (duplicates, merged records and several measurements) are one point.
The harness also recomputes each record's identity with contract.unit_identity and requires it
to give the unit_id the list names (or, for a merged record, the unit_id the list says its own
identity has), so an API row that differs from the pinned source revision is refused, not
scored under a stale id.

The ingest report (catalog/ledger/reports/inferencex.yaml) lists every record the ledger left
out, with its reason; those are counted in coverage and never scored (COV-7).

Every reader here is strict: an unknown key is refused (SUB-12).
"""
from __future__ import annotations

import gzip
import json
from dataclasses import dataclass, field
from pathlib import Path

import contract

UNIT_KEYS = {"unit_id", "role_key", "identity", "measurements"}
MEASUREMENT_KEYS = {"record", "measured", "duplicates", "merged", "recorded"}
REPORT_KEYS = {"kind", "source", "revision", "input", "records", "units", "role_keys", "duplicates",
               "merged", "joined_units", "joined_records", "left_out", "units_by_framework"}
# A report names the supplements (records published after the pinned dump) when the source pins any.
REPORT_OPTIONAL = frozenset({"supplements"})
PUBLISHED_KEYS = {"kind", "role", "partition_version", "seed_sha256", "units"}
STEWARDED_KEYS = {"kind", "partition_version", "seed_sha256", "sources"}

KEPT, DUPLICATE, MERGED = "kept", "duplicate", "merged"


class LedgerError(ValueError):
    """The ledger files, or a record checked against them, are not what the harness requires."""


class RowDiffers(LedgerError):
    """A row whose identity is not the one the unit list gives its id; `record` is the row id."""

    def __init__(self, record: str, message: str):
        super().__init__(message)
        self.record = record


@dataclass
class Unit:
    unit_id: str
    role_key: str
    identity: dict
    measurements: list

    @property
    def kept_record(self) -> str:
        """The record whose fields the unit carries: the smallest row id among its kept records."""
        return min((m["record"] for m in self.measurements), key=int)

    def records(self) -> list[str]:
        """Every record of the unit, kept, duplicate and merged, in row-id order."""
        out = []
        for m in self.measurements:
            out.append(m["record"])
            out += m["duplicates"]
            out += [x["record"] for x in m["merged"]]
        return sorted(out, key=int)


@dataclass
class Placement:
    """Where the ledger puts one record."""
    unit: Unit
    how: str                      # kept, duplicate or merged
    own_unit_id: str              # the unit_id the record's own identity has


@dataclass
class Ledger:
    units: dict = field(default_factory=dict)        # unit_id -> Unit
    by_record: dict = field(default_factory=dict)    # row id (str) -> Placement
    left_out: dict = field(default_factory=dict)     # row id (str) -> reason
    revision: str = ""

    def place(self, row: dict, dates: dict) -> Placement | None:
        """The record's unit, or None when the ledger's source revision does not hold the
        record. Raises LedgerError when the row's recomputed identity disagrees with the unit
        list."""
        rid = str(row["id"])
        p = self.by_record.get(rid)
        if p is None:
            return None
        got = contract.point_id(contract.unit_identity(row, dates))
        if got != p.own_unit_id:
            raise RowDiffers(rid,
                f"row {rid}: its identity hashes to {got}, but the ledger's unit list ({self.revision}) "
                f"gives {p.own_unit_id}; the row differs from the pinned source revision")
        return p


def _strict(obj, keys: set, where: str, optional: frozenset = frozenset()) -> dict:
    if not isinstance(obj, dict):
        raise LedgerError(f"{where}: not an object")
    extra = set(obj) - keys - optional
    missing = keys - set(obj)
    if extra or missing:
        raise LedgerError(f"{where}: unexpected keys {sorted(extra)}, missing {sorted(missing)}")
    return obj


def read_unit_ids(path: Path) -> set[str]:
    """Just the unit ids in a source's units file, without the identity check read_units does
    (contract.point_id is inferencex-only). For cross-source use: the published anchor list spans
    sources, so reconciling it against the ledger reads every source's units, not only this one's."""
    raw = Path(path).read_bytes()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    return {json.loads(line)["unit_id"] for line in raw.decode("utf-8").splitlines() if line.strip()}


def read_all_source_unit_ids(ledger_dir: Path) -> dict[str, set[str]]:
    """Each source's unit ids, keyed by source, from a checkout of catalog/ledger (every
    units/<source>.jsonl.gz). Used to reconcile the multi-source published anchor list against the
    ledger -- the list spans sources, so this reads all of them, not only InferenceX (ledger.load).
    A stewarded source's units are its attempts at drawn grids, in no unit file: the release lists the ones its
    published lists hold in published/stewarded.yaml (D12), and they are units of their sources here."""
    import yaml
    d = Path(ledger_dir)
    out = {p.name[: -len(".jsonl.gz")]: read_unit_ids(p) for p in sorted((d / "units").glob("*.jsonl.gz"))}
    path = d / "published" / "stewarded.yaml"
    if path.is_file():
        doc = _strict(yaml.safe_load(path.read_text()), STEWARDED_KEYS, str(path))
        if doc["kind"] != "PublishedStewardedUnits":
            raise LedgerError(f"{path}: kind {doc['kind']!r}, want PublishedStewardedUnits")
        for source, ids in (doc["sources"] or {}).items():
            out.setdefault(source, set()).update(ids)
    return out


def inferencex_anchors(anchors: set[str], ledger_dir: Path) -> set[str]:
    """The InferenceX anchors of a multi-source published anchor list (design §10.2, §11.7).

    The published list (published/anchor.yaml) spans sources -- InferenceX plus configiq and the
    prospective sources -- but a lane that scores only InferenceX (the nightly API and dump lanes,
    the InferenceX funnel) holds the InferenceX ledger alone (ledger.load), whose units are checked
    against contract.point_id and so are InferenceX-only. Reconcile the whole list against every
    source's unit files first: an anchor in no source's units is a genuine release mismatch (the
    list and the ledger are not one release's) and raises; the rest keeps the InferenceX anchors,
    leaving each other source's anchors to its own lane, which reads the ledger directly. The caller
    decides what an empty result means (the nightly refuses it, COV-2; a funnel scores nothing)."""
    by_source = read_all_source_unit_ids(Path(ledger_dir))
    all_units: set = set().union(*by_source.values()) if by_source else set()
    dangling = sorted(anchors - all_units)
    if dangling:
        raise LedgerError(f"{len(dangling)} anchor units are not units of the ledger "
                          f"(first: {dangling[0]}); the anchor list and the ledger are not one release's")
    return anchors & by_source.get(contract.SOURCE, set())


def read_units(path: Path) -> list[Unit]:
    raw = Path(path).read_bytes()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    out = []
    for n, line in enumerate(raw.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        u = _strict(json.loads(line), UNIT_KEYS, f"{path}:{n}")
        for i, m in enumerate(u["measurements"]):
            _strict(m, MEASUREMENT_KEYS, f"{path}:{n}: measurements[{i}]")
        unit = Unit(u["unit_id"], u["role_key"], u["identity"], u["measurements"])
        if contract.point_id(unit.identity) != unit.unit_id:
            raise LedgerError(f"{path}:{n}: unit {unit.unit_id}: its identity hashes to another id")
        out.append(unit)
    return out


def load(ledger_dir: Path, source: str = contract.SOURCE) -> Ledger:
    """The units and the left-out records of one source, from a checkout of catalog/ledger."""
    import yaml
    d = Path(ledger_dir)
    lg = Ledger()
    for u in read_units(d / "units" / f"{source}.jsonl.gz"):
        if u.unit_id in lg.units:
            raise LedgerError(f"unit {u.unit_id} is listed twice")
        lg.units[u.unit_id] = u
        for m in u.measurements:
            for rid, how, own in ([(m["record"], KEPT, u.unit_id)]
                                  + [(x, DUPLICATE, u.unit_id) for x in m["duplicates"]]
                                  + [(x["record"], MERGED, x["unit_id"]) for x in m["merged"]]):
                if rid in lg.by_record:
                    raise LedgerError(f"record {rid} is in two units")
                lg.by_record[rid] = Placement(u, how, own)
    rep = _strict(yaml.safe_load((d / "reports" / f"{source}.yaml").read_text()), REPORT_KEYS,
                  f"reports/{source}.yaml", REPORT_OPTIONAL)
    lg.revision = str(rep["revision"])
    for reason, ids in sorted((rep["left_out"] or {}).items()):
        for rid in ids:
            lg.left_out[str(rid)] = reason
    return lg


def read_unit_set(path: Path, role: str | None = None) -> set[str]:
    """A set of ledger units to score (design §11.7): a published list (kind PublishedUnits, as
    YAML or JSON) or a plain file of unit ids, one per line. With `role`, the file must be the
    published list of that role."""
    text = Path(path).read_text()
    first = next((ln for ln in text.splitlines() if ln.strip() and not ln.startswith("#")), "")
    if first.startswith("kind:") or first.startswith("{"):
        import yaml
        doc = _strict(yaml.safe_load(text), PUBLISHED_KEYS, str(path))
        if doc["kind"] != "PublishedUnits":
            raise LedgerError(f"{path}: kind {doc['kind']!r}, want PublishedUnits")
        if role is not None and doc["role"] != role:
            raise LedgerError(f"{path}: the published list of role {doc['role']!r}, want {role!r}")
        ids = doc["units"]
    elif role is not None:
        raise LedgerError(f"{path}: not a published list (kind PublishedUnits) of role {role!r}")
    else:
        ids = [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.startswith("#")]
    bad = [i for i in ids if not (isinstance(i, str) and len(i) == 64 and all(c in "0123456789abcdef" for c in i))]
    if bad:
        raise LedgerError(f"{path}: {bad[0]!r} is not a unit_id")
    return set(ids)
