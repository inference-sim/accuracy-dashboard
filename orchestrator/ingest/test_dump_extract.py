"""dump_extract: the archive reader, the COPY text, the pin and the extract hash check -- on small archives built here, no
network and no dump. (Its end-to-end equality with the frozen anchor extract is shown by running it on the real parts.)"""
import gzip
import hashlib
import http.server
import io
import json
import shutil
import subprocess
import sys
import types
import threading
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dump_extract as dx  # noqa: E402

HAVE_ZSTD = shutil.which("zstd") is not None


# ---------------------------------------------------------------- a pg_dump -Fc archive, written the way pg_dump does
def w_int(v):
    return bytes([1 if v < 0 else 0]) + abs(v).to_bytes(4, "little")


def w_str(s):
    if s is None:
        return w_int(-1)
    b = s.encode()
    return w_int(len(b)) + b


def toc_entry(dump_id, tag, copy):
    out = w_int(dump_id) + w_int(1)
    for s in ("0", "0", tag, "TABLE DATA"):
        out += w_str(s)
    out += w_int(3)                                           # section: data
    for s in ("", "", copy, "public", None, None):            # defn, drop, copy, namespace, tablespace, tableam
        out += w_str(s)
    out += w_int(ord("r")) + w_str("owner") + w_str("false")  # relkind, owner, withOids
    out += w_str(None)                                        # no dependencies
    return out + bytes([2]) + (0).to_bytes(8, "little")       # the data offset, unknown on a pipe


def archive(tables, chunk=7, tail=b"\n\n"):
    """tables: [(tag, columns, [row text, ...])]; the data is cut into chunks of `chunk` bytes whatever the rows are."""
    out = b"PGDMP" + bytes([1, 16, 0, 4, 8, 1, 0])
    out += b"".join(w_int(0) for _ in range(7)) + w_str("db") + w_str("17.11") + w_str("18.4")
    out += w_int(len(tables))
    for i, (tag, cols, _) in enumerate(tables, 1):
        out += toc_entry(i, tag, f'COPY public.{tag} ({", ".join(cols)}) FROM stdin;\n')
    for i, (_, _, rows) in enumerate(tables, 1):
        data = "".join(r + "\n" for r in rows).encode() + tail
        out += bytes([1]) + w_int(i)
        for k in range(0, len(data), chunk):
            piece = data[k:k + chunk]
            out += w_int(len(piece)) + piece
        out += w_int(0)
    return out


TABLES = [
    ("t1", ["id", "v"], ["1\talpha", "22\tbe\\tta\\nline", "333\t\\N", "4\tdelta"]),
    ("other", ["id"], ["9"]),
]


def read_all(a):
    got = {}
    for e in a.blocks():
        got[e["tag"]] = [r for r in dx.rows(a)]
    return got


def test_reader_reads_header_toc_and_rows_whatever_the_chunking():
    for chunk in (1, 3, 7, 4096):
        a = dx.Archive(io.BytesIO(archive(TABLES, chunk)))
        assert a.version == (1, 16, 0) and a.dbname == "db" and a.server_version == "17.11"
        assert [e["tag"] for e in a.toc.values()] == ["t1", "other"]
        assert dx.columns(a.toc[1]["copy"]) == ["id", "v"]
        got = read_all(a)
        assert got["t1"] == [b"1\talpha", b"22\tbe\\tta\\nline", b"333\t\\N", b"4\tdelta"], chunk
        assert got["other"] == [b"9"]


def test_row_filter_drops_rejected_rows_without_holding_them_and_keeps_the_rest():
    for chunk in (1, 5, 4096):
        a = dx.Archive(io.BytesIO(archive(TABLES, chunk)))
        next(a.blocks())
        assert list(dx.rows(a, keep=lambda first: first in (b"22", b"4"))) == [b"22\tbe\\tta\\nline", b"4\tdelta"]


def test_a_chunk_larger_than_a_piece_is_read_in_pieces(monkeypatch):
    monkeypatch.setattr(dx, "PIECE", 4)
    a = dx.Archive(io.BytesIO(archive(TABLES, 4096)))
    assert read_all(a)["t1"][1] == b"22\tbe\\tta\\nline"


def test_skip_block_moves_to_the_next_table():
    a = dx.Archive(io.BytesIO(archive(TABLES, 5)))
    next(a.blocks())
    dx.skip_block(a)
    e = next(a.blocks())
    assert e["tag"] == "other" and list(dx.rows(a)) == [b"9"]


def test_reader_refuses_what_it_does_not_read():
    good = archive(TABLES)
    with pytest.raises(dx.DumpError, match="not a pg_dump"):
        dx.Archive(io.BytesIO(b"NOTADUMP" + good[5:]))
    with pytest.raises(dx.DumpError, match="version"):
        dx.Archive(io.BytesIO(good[:5] + bytes([1, 17, 0]) + good[8:]))
    with pytest.raises(dx.DumpError, match="compressed"):
        dx.Archive(io.BytesIO(good[:11] + bytes([2]) + good[12:]))
    with pytest.raises(dx.DumpError, match="short"):
        a = dx.Archive(io.BytesIO(good[:-3]))
        read_all(a)


def test_a_block_that_ends_inside_a_row_stops_the_read():
    torn = archive([("t1", ["id", "v"], ["1\talpha"])], 4, tail=b"2\tbe")
    a = dx.Archive(io.BytesIO(torn))
    next(a.blocks())
    with pytest.raises(dx.DumpError, match="inside a row"):
        list(dx.rows(a))


def test_copy_values():
    assert dx.copy_value(b"\\N") is None
    assert dx.copy_value(b"plain") == "plain"
    assert dx.copy_value(b"a\\tb\\nc\\rd\\\\e") == "a\tb\nc\rd\\e"
    assert dx.copy_value("é".encode()) == "é"
    assert dx.copy_value(b"\\101\\x42") == "AB"
    with pytest.raises(dx.DumpError):
        dx.record(["a", "b"], b"only-one")


@pytest.mark.parametrize("ts,want", [
    ("2026-04-17 13:00:12+00", "2026-04-17 13:00:12+00"),
    ("2026-04-17 13:00:12.123456+00", "2026-04-17 13:00:12+00"),
    ("2026-04-17 15:00:12+02", "2026-04-17 13:00:12+00"),
    ("2026-04-17 08:30:12-04:30", "2026-04-17 13:00:12+00"),
    ("2026-04-17 00:10:00+01", "2026-04-16 23:10:00+00"),
    (None, None),
])
def test_run_start_is_printed_in_utc(ts, want):
    assert dx.utc_text(ts) == want


# ---------------------------------------------------------------- the pin
def pin_doc():
    parts = [{"name": f"p{i}", "sha256": hashlib.sha256(bytes([i])).hexdigest()} for i in range(3)]
    listing = "".join(f"{p['sha256']}  {p['name']}\n" for p in parts)
    return {"ref": "db-dump/2026-09-28", "base_url": "http://x", "parts": parts, "extract_sha256": "a" * 64,
            "sha256sums": hashlib.sha256(listing.encode()).hexdigest()}


def test_committed_pin_is_consistent_and_names_the_cache_key():
    pin = dx.load_pin()
    assert len(pin["parts"]) == 17 and pin["ref"] == "db-dump/2026-09-28"
    assert dx.cache_key(pin) == f"dump-extract-2026-09-28-{pin['extract_sha256']}"


def test_pin_refuses_a_part_hash_that_is_not_the_pinned_sums(tmp_path):
    doc = pin_doc()
    (tmp_path / "ok.json").write_text(json.dumps(doc))
    assert dx.load_pin(tmp_path / "ok.json")["ref"] == doc["ref"]
    doc["parts"][1]["sha256"] = "0" * 64
    (tmp_path / "bad.json").write_text(json.dumps(doc))
    with pytest.raises(dx.DumpError, match="SHA256SUMS"):
        dx.load_pin(tmp_path / "bad.json")
    doc = pin_doc()
    doc["ref"] = "latest"
    (tmp_path / "ref.json").write_text(json.dumps(doc))
    with pytest.raises(dx.DumpError, match="db-dump/"):
        dx.load_pin(tmp_path / "ref.json")


# ---------------------------------------------------------------- the extract hash
def make_extract(root, logs=("log one\r\n", "log two\n"), pulled_at="2026-11-01T00:00:00Z"):
    points = []
    for i, text in enumerate(logs):
        pid = f"{i:064x}"
        raw = text.encode()
        d = root / "points" / pid
        d.mkdir(parents=True)
        (d / "server_log.gz").write_bytes(gzip.compress(raw, mtime=0))
        points.append({"point_id": pid, "files": {"server_log": {"path": "server_log.gz", "sha256": hashlib.sha256(raw).hexdigest()}}})
    m = {"pulled_at": pulled_at, "base_models": {"org/m": None}, "source": "x", "window": ["2026-01-01", "2026-02-01"],
         "ledger": {"revision": "db-dump/2026-09-28", "unlisted": []}, "points": points}
    (root / "manifest.json").write_text(json.dumps(m, sort_keys=True) + "\n")
    return root


def pin_for(root):
    return {"extract_sha256": dx.content_sha256(root)}


def test_content_hash_ignores_when_and_how_the_extract_was_cut_and_nothing_else(tmp_path):
    a, b = make_extract(tmp_path / "a"), make_extract(tmp_path / "b", pulled_at="2027-01-01T00:00:00Z")
    assert dx.content_sha256(a) == dx.content_sha256(b)
    m = json.loads((b / "manifest.json").read_text())
    m["source"] = "elsewhere"
    (b / "manifest.json").write_text(json.dumps(m))
    assert dx.content_sha256(a) == dx.content_sha256(b)
    m["window"] = ["2026-01-01", "2026-02-02"]
    (b / "manifest.json").write_text(json.dumps(m))
    assert dx.content_sha256(a) != dx.content_sha256(b)
    c = make_extract(tmp_path / "c", logs=("log one\n", "log two\n"))
    assert dx.content_sha256(a) != dx.content_sha256(c)         # a log that differs only by a CR is another extract


def test_content_hash_covers_base_models_because_scoring_reads_them(tmp_path):
    """A lookup_failed (or an edited base_model) turns a point into a G5 refusal, so two extracts that differ only there
    must not both match one pin."""
    a, b = make_extract(tmp_path / "a"), make_extract(tmp_path / "b")
    m = json.loads((b / "manifest.json").read_text())
    for changed in ({"org/m": "org/base"}, {"org/m": {"lookup_failed": "HTTP 429"}}):
        m["base_models"] = changed
        (b / "manifest.json").write_text(json.dumps(m))
        assert dx.content_sha256(a) != dx.content_sha256(b)
    assert not dx.verify(a, pin_for(a))
    assert dx.verify(b, pin_for(a))


def test_verify_passes_an_intact_extract(tmp_path):
    root = make_extract(tmp_path / "e")
    assert dx.verify(root, pin_for(root)) == []


def test_verify_refuses_each_way_an_extract_can_differ(tmp_path):
    root = make_extract(tmp_path / "e")
    pin = pin_for(root)
    pid = f"{0:064x}"
    assert any("not the pinned" in p for p in dx.verify(root, {"extract_sha256": "f" * 64}))
    f = root / "points" / pid / "server_log.gz"
    good = f.read_bytes()
    f.write_bytes(gzip.compress(b"tampered", mtime=0))
    assert any("not the bytes the manifest hashes" in p for p in dx.verify(root, pin))
    f.unlink()
    assert any("is missing" in p for p in dx.verify(root, pin))
    f.write_bytes(good)
    (root / "points" / pid / "extra.gz").write_bytes(b"x")
    assert any("not in the manifest" in p for p in dx.verify(root, pin))
    (root / "points" / pid / "extra.gz").unlink()
    (root / "manifest.json").unlink()
    assert dx.verify(root, pin) == ["no manifest.json"]


def test_cli_verify_exits_nonzero_on_a_mismatch(tmp_path):
    root = make_extract(tmp_path / "e")
    pin = pin_doc() | pin_for(root)
    (tmp_path / "pin.json").write_text(json.dumps(pin))
    assert dx.main(["--pin", str(tmp_path / "pin.json"), "verify", "--extract", str(root)]) == 0
    (root / "points" / f"{0:064x}" / "server_log.gz").write_bytes(gzip.compress(b"tampered", mtime=0))
    assert dx.main(["--pin", str(tmp_path / "pin.json"), "verify", "--extract", str(root)]) == 1
    assert dx.main(["--pin", str(tmp_path / "pin.json"), "verify", "--extract", str(tmp_path / "none")]) == 1


# ---------------------------------------------------------------- the parts
def parts_of(payload: bytes, n=3):
    cut = [len(payload) * i // n for i in range(n + 1)]
    out = []
    for i in range(n):
        blob = subprocess.run(["zstd", "-q", "-c"], input=payload[cut[i]:cut[i + 1]], capture_output=True, check=True).stdout
        out.append((f"part{i:02d}", blob))
    return out


def pin_of(parts, base_url="http://x"):
    ps = [{"name": n, "sha256": hashlib.sha256(b).hexdigest()} for n, b in parts]
    listing = "".join(f"{p['sha256']}  {p['name']}\n" for p in ps)
    return {"ref": "db-dump/2026-09-28", "base_url": base_url, "parts": ps, "extract_sha256": "a" * 64,
            "sha256sums": hashlib.sha256(listing.encode()).hexdigest()}


@pytest.mark.skipif(not HAVE_ZSTD, reason="zstd not installed")
def test_part_stream_yields_the_archive_and_checks_every_part(tmp_path):
    payload = archive(TABLES, 5)
    parts = parts_of(payload)
    for n, b in parts:
        (tmp_path / n).write_bytes(b)
    ps = dx.PartStream(pin_of(parts), tmp_path)
    a = dx.Archive(ps.out)
    assert read_all(a)["t1"][0] == b"1\talpha"
    ps.close()
    # one flipped byte in the last part: the archive is read to its end, then the run stops
    last = tmp_path / parts[-1][0]
    blob = bytearray(last.read_bytes())
    blob[-1] ^= 1
    last.write_bytes(bytes(blob))
    ps = dx.PartStream(pin_of(parts), tmp_path)
    with pytest.raises(dx.DumpError):
        try:
            read_all(dx.Archive(ps.out))
        finally:
            ps.close()


@pytest.mark.skipif(not HAVE_ZSTD, reason="zstd not installed")
def test_part_stream_refuses_a_part_whose_hash_is_not_the_pin(tmp_path):
    parts = parts_of(archive(TABLES, 5))
    for n, b in parts:
        (tmp_path / n).write_bytes(b)
    pin = pin_of(parts)
    pin["parts"][1]["sha256"] = "0" * 64
    ps = dx.PartStream(pin, tmp_path)
    with pytest.raises(dx.DumpError, match="part01.*not the pinned"):
        try:
            while ps.out.read(1 << 16):
                pass
        finally:
            ps.close()


class RangeHandler(http.server.BaseHTTPRequestHandler):
    blobs: dict = {}
    cut_once: set = set()

    def log_message(self, *a):
        pass

    def do_GET(self):
        blob = self.blobs.get(self.path.rsplit("/", 1)[-1])
        if blob is None:
            self.send_error(404)
            return
        start = 0
        rng = self.headers.get("Range")
        if rng:
            start = int(rng.split("=")[1].rstrip("-"))
        self.send_response(206 if rng else 200)
        self.send_header("Content-Length", str(len(blob) - start))
        self.end_headers()
        body = blob[start:]
        name = self.path.rsplit("/", 1)[-1]
        if name in self.cut_once and not rng:
            self.cut_once.discard(name)
            self.wfile.write(body[: len(body) // 2])
            self.wfile.flush()
            self.connection.close()
            return
        self.wfile.write(body)


@pytest.fixture
def server():
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), RangeHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


def test_download_resumes_a_broken_transfer_where_it_stopped(server, monkeypatch):
    monkeypatch.setattr(dx.time, "sleep", lambda s: None)
    blob = bytes(range(256)) * 4000
    RangeHandler.blobs, RangeHandler.cut_once = {"p": blob}, {"p"}
    assert b"".join(dx._read_url(f"{server}/p")) == blob


def test_download_of_a_missing_part_stops(server):
    RangeHandler.blobs, RangeHandler.cut_once = {}, set()
    with pytest.raises(dx.DumpError, match="404"):
        list(dx._read_url(f"{server}/gone"))


@pytest.mark.skipif(not HAVE_ZSTD, reason="zstd not installed")
def test_part_stream_over_http(server, monkeypatch):
    monkeypatch.setattr(dx.time, "sleep", lambda s: None)
    parts = parts_of(archive(TABLES, 5))
    RangeHandler.blobs, RangeHandler.cut_once = dict(parts), {parts[1][0]}
    ps = dx.PartStream(pin_of(parts, server), None)
    got = read_all(dx.Archive(ps.out))
    ps.close()
    assert got["other"] == [b"9"]


def test_a_night_names_its_own_engine_ref_on_the_extracts_unresolved_builds():
    # Run 45072844801: the dump lane's 1011 points recorded v0.32.0, the extract's ref, in a night whose engine is a
    # commit, and the snapshot's validation refused every one. The extract never resolved a build, so it takes the
    # night's ref; a build it did resolve, and an API-lane point, keep theirs.
    def pt(source, why, match, ref="v0.32.0"):
        return {"source": source, "build": {"ref": ref, "match": match, "why": why, "distance": None}}
    manifest = {"vllm_ref": "v0.32.0", "source": "db-dump/2026-09-28 via dump_extract.py (offline adapter)",
                "points": [pt(dx.SOURCE_LABEL, "commit_unresolvable", "estimated"),
                           pt(dx.SOURCE_LABEL, None, "exact"),
                           pt("api", "commit_unresolvable", "estimated")]}
    ref = "0fda86a35419c9c70dbfada224c838c10fbb62ad"
    assert dx.anchor_to_ref(manifest, ref) == 1
    assert [p["build"]["ref"] for p in manifest["points"]] == [ref, "v0.32.0", "v0.32.0"]
    assert manifest["vllm_ref"] == ref
    assert dx.anchor_to_ref(manifest, ref) == 0
    api_manifest = {"vllm_ref": "v0.32.0", "source": "SemiAnalysis InferenceX API", "points": []}
    dx.anchor_to_ref(api_manifest, ref)
    assert api_manifest["vllm_ref"] == "v0.32.0"


# ---------------------------------------------------------------- the probe (plan row 12): units placed by the dump's own records
class FakeUnit:
    def __init__(self, *records):
        self._r = list(records)

    def records(self):
        return self._r


class FakeLedger:
    revision = "test"

    def __init__(self, units):
        self.units = units


BR_COLS = ["id", "workflow_run_id", "date", "server_log_id", "metrics", "config_id", "benchmark_type", "isl", "osl", "conc", "image",
           "offload_mode", "recipe_fingerprint"]
CFG_COLS = ["id", "framework", "hardware", "model", "precision", "spec_method", "disagg", "decode_tp", "decode_ep",
            "decode_dp_attention", "num_decode_gpu", "is_multinode"]


def probe_archive(*, bulk=0):
    br = ["1\t10\t2026-01-01\t7\t{}\tc1\tsingle_turn\t1024\t1024\t4\timg\toff\t\\N",        # vLLM, log kept
          "2\t10\t2026-01-02\t\\N\t{}\tc1\tsingle_turn\t1024\t1024\t4\timg\toff\t\\N",      # vLLM, the dump holds no log
          "3\t10\t2026-01-03\t8\t{}\tc2\tsingle_turn\t1024\t1024\t4\timg\toff\t\\N",        # SGLang on AMD
          "4\t10\t2026-01-04\t9\t{}\tc3\tsingle_turn\t1024\t1024\t4\timg\toff\t\\N",        # TensorRT-LLM
          "5\t10\t2026-01-05\t6\t{}\tc1\tagentic_traces\t1024\t1024\t4\timg\toff\t\\N",     # an agentic export
          "6\t10\t2026-01-06\t5\t{}\tc4\tsingle_turn\t1024\t1024\t4\timg\toff\t\\N"]        # a Dynamo-fronted vLLM: an engine BLIS runs, outside the lane
    cfg = ["c1\tvllm\th200\tm\tfp8\tnone\tf\t4\t1\tf\t4\tf", "c2\tsglang\tmi355x\tm\tfp8\tnone\tf\t4\t1\tf\t4\tf", "c3\ttrt\th200\tm\tfp8\tnone\tf\t4\t1\tf\t4\tf", "c4\tdynamo-vllm\th200\tm\tfp8\tnone\tf\t4\t1\tf\t4\tf"]
    tables = [("benchmark_results", BR_COLS, br), ("configs", CFG_COLS, cfg)]
    tables.append(("server_logs", ["id", "server_log"], ["7\tlog"] + [f"{100 + i}\t{'x' * 60}" for i in range(bulk)]))
    return archive(tables)


def test_the_probe_places_each_unit_by_whether_the_dump_holds_its_log_and_never_reads_past_configs():
    units = {f"u{i}": FakeUnit(str(i)) for i in range(1, 7)}
    units["api"] = FakeUnit("999")                              # a record above the dump's cutoff: the API's unit
    sl = dx.Slice(FakeLedger(units), set(units))
    sl.probe_only = True
    sl.stream(dx.Archive(io.BytesIO(probe_archive())), Path("unused"))
    got = {u: (s, d) for u, (s, d, _) in sl.unit_status.items()}
    assert got == {"u1": ("recoverable", "dump_server_log"),
                   "u2": ("not_recovered", "dump_server_log_absent"),
                   "u3": ("excluded", "amd_or_tpu"),
                   "u4": ("excluded", "engine_unsupported:trt"),
                   "u5": ("not_recovered", "no_probe:agentic_traces"),
                   "u6": ("not_recovered", "no_probe:framework_outside_lane:dynamo-vllm"),
                   "api": ("not_probed", "not_in_dump")}
    assert sl.logs == {} and sl.bytes_logs == 0                  # the server_logs table was not touched
    doc = dx.probe_doc(sl.unit_status, ledger_revision="r", anchor_sha256="a" * 64, pin={"ref": "db-dump/x"}, checked_on="2026-11-29")
    facts = sl.unit_status["u2"][2]
    assert facts["workflow_run_id"] == "10" and facts["model"] == "m" and facts["precision"] == "fp8"   # what a script lookup needs
    assert doc["anchor_units"] == 6 and doc["recoverable"] == {"dump_server_log": 1} and doc["not_probed"] == {"not_in_dump": 1}
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "baseline"))
    import recoverable as rcv
    assert rcv.check(doc) is doc                                 # one document format for both probes


@pytest.mark.skipif(not HAVE_ZSTD, reason="zstd not installed")
def test_a_probe_over_the_parts_stops_when_it_has_what_it_needs_and_holds_no_unread_part_against_it(tmp_path):
    payload = probe_archive(bulk=4000)
    parts = parts_of(payload, 4)
    for n, b in parts:
        (tmp_path / n).write_bytes(b)
    # the last part is damaged: a full extraction would refuse the dump, a probe that stopped before it has no quarrel with it
    last = tmp_path / parts[-1][0]
    blob = bytearray(last.read_bytes())
    blob[-1] ^= 1
    last.write_bytes(bytes(blob))
    units = {"u1": FakeUnit("1"), "u2": FakeUnit("2")}
    sl = dx.Slice(FakeLedger(units), set(units))
    sl.probe_only = True
    ps = dx.PartStream(pin_of(parts), tmp_path)
    try:
        sl.stream(dx.Archive(ps.out), tmp_path / "logs")
    finally:
        ps.abort()
    assert {u: v[1] for u, v in sl.unit_status.items()} == {"u1": "dump_server_log", "u2": "dump_server_log_absent"}


def test_a_probe_is_placed_again_only_when_the_dump_the_ledger_or_the_anchor_list_changed(tmp_path):
    pin = {"ref": "db-dump/x"}
    d = tmp_path / "p"
    d.mkdir()
    assert not dx.probe_is_current(d, pin, "r1", "a" * 64)                      # nothing yet
    doc = dx.probe_doc({"u": ("recoverable", "dump_server_log", {})}, ledger_revision="r1", anchor_sha256="a" * 64, pin=pin,
                       checked_on="2026-11-29")
    (d / dx.PROBE_JSON).write_text(json.dumps(doc))
    assert not dx.probe_is_current(d, pin, "r1", "a" * 64)                      # the per-unit file is missing
    (d / dx.PROBE_UNITS).write_text("{}\n")
    assert dx.probe_is_current(d, pin, "r1", "a" * 64)
    assert not dx.probe_is_current(d, pin, "r2", "a" * 64)
    assert not dx.probe_is_current(d, pin, "r1", "b" * 64)
    assert not dx.probe_is_current(d, {"ref": "db-dump/y"}, "r1", "a" * 64)


# ---------------------------------------------------------------- resolving the extract's builds from the run's own records
class StubResolver:
    """Answers as build.Resolver does: a commit for an image whose records name one, commit_unresolvable for one that does not."""
    def __init__(self):
        self.seen = []

    def resolve(self, image, server_log=None):
        self.seen.append((image, server_log))
        b = dx.build.Build(image=image, ref="r")
        if "v0.21.0" in image or "BANNER" in (server_log or ""):
            b.commit, b.source, b.distance = "c" * 40, "release_tag" if "v0.21.0" in image else "server_log_banner", -5
        else:
            b.why = dx.build.COMMIT_UNRESOLVABLE
        return b


def _dump_point(tmp_path, pid, image, framework="vllm", log=None, source=None, why="commit_unresolvable"):
    import gzip
    d = tmp_path / "points" / pid
    d.mkdir(parents=True)
    files = {}
    if log is not None:
        (d / "server_log.gz").write_bytes(gzip.compress(log.encode(), mtime=0))
        files["server_log"] = {"path": "server_log.gz", "sha256": "0" * 64}
    return {"point_id": pid, "source": source or dx.SOURCE_LABEL, "row": {"framework": framework}, "files": files,
            "build": {"image": image, "commit": None, "source": None, "ref": "r", "distance": None, "match": "estimated", "why": why}}


def test_the_dumps_builds_are_resolved_from_their_own_records_and_the_rest_stay_unresolved(tmp_path):
    pts = [_dump_point(tmp_path, "a", "vllm/vllm-openai:v0.21.0"),                         # a release tag
           _dump_point(tmp_path, "b", "vllm/vllm-openai:nightly-x", log="the BANNER names it"),   # the log's banner
           _dump_point(tmp_path, "c", "vllm/vllm-openai:minimax-m3"),                      # no record names a commit
           _dump_point(tmp_path, "d", "lmsysorg/sglang:v0.5.12", framework="sglang"),      # not vLLM's resolver
           _dump_point(tmp_path, "e", "vllm/vllm-openai:v0.21.0", source="api")]           # the API lane resolved its own
    manifest = {"points": pts}
    r = StubResolver()
    assert dx.resolve_builds(manifest, tmp_path, r) == 2
    got = {p["point_id"]: p["build"] for p in pts}
    assert got["a"]["commit"] == "c" * 40 and got["a"]["match"] == "exact"
    assert got["b"]["source"] == "server_log_banner" and "BANNER" in r.seen[1][1]
    assert got["c"]["why"] == "commit_unresolvable" and got["c"]["commit"] is None
    assert got["d"]["why"] == "commit_unresolvable" and got["e"]["why"] == "commit_unresolvable"
    assert [s[0] for s in r.seen] == ["vllm/vllm-openai:v0.21.0", "vllm/vllm-openai:nightly-x", "vllm/vllm-openai:minimax-m3"]


# ---------------------------------------------------------------- units whose server log the dump lacks: a reconstructed launch
def recon_archive():
    br = ["1\t10\t2026-01-01\t7\t{}\tc1\tsingle_turn\t1024\t1024\t4\timg\toff\t\\N",       # gpt-oss, log kept
          "2\t10\t2025-11-02\t\\N\t{}\tc1\tsingle_turn\t1024\t1024\t4\timg\toff\t\\N",     # gpt-oss, no log: reconstructible
          "3\t10\t2025-11-03\t\\N\t{}\tc2\tsingle_turn\t1024\t1024\t4\timg\toff\t\\N",     # a model no script is read for
          "4\t10\t2025-11-04\t\\N\t{}\tc3\tsingle_turn\t1024\t1024\t4\timg\toff\t\\N",     # speculative decoding
          "5\t10\t2025-11-05\t\\N\t{}\tc4\tsingle_turn\t1024\t1024\t4\timg\toff\t\\N"]     # an AMD chip
    cfg = ["c1\tvllm\th200\tgptoss120b\tfp4\tnone\tf\t4\t1\tf\t4\tf", "c2\tvllm\th200\tkimik3\tfp4\tnone\tf\t4\t1\tf\t4\tf",
           "c3\tvllm\th200\tgptoss120b\tfp4\tmtp\tf\t4\t1\tf\t4\tf", "c4\tvllm\tmi355x\tgptoss120b\tfp4\tnone\tf\t4\t1\tf\t4\tf"]
    return archive([("benchmark_results", BR_COLS, br), ("configs", CFG_COLS, cfg),
                    ("server_logs", ["id", "server_log"], ["7\tlog"])])


def test_with_reconstruction_on_only_the_single_node_vllm_units_of_a_scripted_model_without_a_log_are_taken():
    units = {f"u{i}": FakeUnit(str(i)) for i in range(1, 6)}
    for reconstruct, want in ((False, {}), (True, {"u2": "2"})):
        sl = dx.Slice(FakeLedger(units), set(units))
        sl.probe_only, sl.reconstruct = True, reconstruct
        sl.stream(dx.Archive(io.BytesIO(recon_archive())), Path("unused"))
        assert sl.recon == want and set(sl.selected) == {"u1"}
        assert sl.unit_status["u2"][1] == "dump_server_log_absent"      # the probe's account of the unit is not changed by taking it


def test_a_reconstructed_unit_is_a_point_with_the_launch_of_its_scripts_commit_and_a_failed_one_is_a_point_without_a_log(
        tmp_path, monkeypatch):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "supplemental"))
    import reconstruct_dump as rd
    sha = "a" * 40
    kept = {"config_id": "c1", "workflow_run_id": "10"}
    sl = types.SimpleNamespace(full={"2": kept}, configs={"c1": {"framework": "vllm", "model": "gptoss120b", "hardware": "h200", "precision": "fp4",
                                                                   "decode_tp": "4"}},
                               runs={"10": {"head_sha": sha}})
    pt = types.SimpleNamespace(point_id="u2", row={"date": "2025-11-02", "isl": 1024, "osl": 1024, "conc": 4}, records=["2"],
                               measurements=[{"record": "2"}], unit=types.SimpleNamespace(identity={"model": "gptoss120b"}))
    git = types.SimpleNamespace(ensure=lambda s: s == sha)
    seen = []

    def fake(unit, commit=None):
        seen.append(commit)
        base = {"unit_id": "u2", "commit": commit or "b" * 40, "commit_source": "run_head_sha" if commit else "measured_day",
                "model": "gptoss120b", "hardware": "h200", "precision": "fp4", "image": "vllm/vllm-openai:v0.11.0"}
        if unit["unit_id"] == "bad":
            return {**base, "status": "vllm_never_started"}
        return {**base, "status": "ok", "script": "benchmarks/gptoss_fp4_h200_slurm.sh", "env": {"PYTHONNOUSERSITE": "1"},
                "args": {"model": "openai/gpt-oss-120b", "tensor_parallel_size": 4, "max_model_len": 2248}}
    monkeypatch.setattr(rd, "reconstruct_unit", fake)
    e = dx.reconstructed_point(pt, sl, git, tmp_path)
    assert seen == [sha] and e["client_commit"] == sha and e["reasons"] == [] and e["files"] == {}
    supp = e["supplemental_recipe"]
    assert supp["release"] == "0.11.0" and supp["commit"] == sha[:0] + "a" * 40 and "benchmarks/gptoss_fp4_h200_slurm.sh" in supp["text"]
    assert supp["launch"]["roles"]["aggregated"]["args"]["tensor-parallel-size"] == 4
    assert "not validated" not in supp["text"] and "validated against" in supp["text"]
    pt.point_id = "bad"
    pt.unit.identity = {"model": "gptoss120b"}
    sl.runs = {}                                                       # no recorded commit: the unit's day stands in, and a failure is a plain point
    e = dx.reconstructed_point(pt, sl, git, tmp_path)
    assert e["reasons"] == ["server_log_missing"] and "supplemental_recipe" not in e and seen[-1] is None


def test_an_sglang_unit_without_a_log_is_taken_and_its_script_command_is_frozen_as_the_launch_command(tmp_path, monkeypatch):
    import gzip
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "supplemental"))
    import reconstruct_dump as rd
    cfg_sg = {"framework": "sglang", "model": "dsr1", "hardware": "b200", "disagg": "f", "is_multinode": "f", "spec_method": "none"}
    kept = {"benchmark_type": "single_turn"}
    assert dx.reconstructible(cfg_sg, kept) and not dx.reconstructible({**cfg_sg, "model": "glm5"}, kept)
    assert not dx.reconstructible({**cfg_sg, "hardware": "mi355x"}, kept) and not dx.reconstructible({**cfg_sg, "spec_method": "mtp"}, kept)
    seen = {}

    def fake(unit, commit=None):
        seen.update(unit=unit, commit=commit)
        return {"status": "ok", "commit": "c" * 40, "commit_source": "run_head_sha", "script": "benchmarks/dsr1_fp8_b200_docker.sh",
                "image": "lmsysorg/sglang:v0.5.5-cu129-amd64", "env": {"MAX_MODEL_LEN": 2248}, "command": "python3 -m sglang.launch_server --tp 8"}
    monkeypatch.setattr(rd, "reconstruct_sglang_unit", fake)
    pt = types.SimpleNamespace(point_id="u9", row={}, records=["9"], measurements=[], unit=types.SimpleNamespace(identity={}))
    unit = {"unit_id": "u9", "model": "dsr1", "hardware": "b200", "precision": "fp8", "measured_date": "2025-11-02", "isl": 1024, "osl": 1024,
            "conc": 4, "decode_tp": "8"}
    e = dx.reconstructed_sglang_point(pt, {**cfg_sg, "decode_ep": "1", "decode_dp_attention": "f"}, unit, "c" * 40, tmp_path)
    assert seen["unit"]["decode_ep"] == "1" and e["reasons"] == [] and e["launch_command"]["from"] == "reconstructed"
    f = e["files"]["launch_command"]
    assert gzip.decompress((tmp_path / "points" / "u9" / f["path"]).read_bytes()) == b"python3 -m sglang.launch_server --tp 8"
    assert "not validated" in e["launch_command"]["text"] and "run_head_sha" in e["launch_command"]["text"]
    monkeypatch.setattr(rd, "reconstruct_sglang_unit", lambda u, c=None: {"status": "sglang_never_started"})
    e = dx.reconstructed_sglang_point(pt, {**cfg_sg, "decode_ep": "1", "decode_dp_attention": "f"}, unit, None, tmp_path)
    assert e["reasons"] == ["server_log_missing"] and e["files"] == {}


def test_a_log_that_prints_the_launchers_staging_directory_of_the_repository_the_script_names_is_the_same_value():
    # b200 runners pass /lustre/fsw/models/dsr1-0528-nvfp4-v2 where the script says nvidia/DeepSeek-R1-0528-FP4-V2 (launch_b200-dgxc.sh)
    assert dx.same_value("model_path", "nvidia/DeepSeek-R1-0528-FP4-V2", "/lustre/fsw/models/dsr1-0528-nvfp4-v2")
    assert dx.same_value("model_path", "deepseek-ai/DeepSeek-R1-0528", "/lustre/fsw/models/dsr1-0528-fp8/")
    # another quantisation, another model, a directory the launcher does not name, or another flag is a difference
    assert not dx.same_value("model_path", "deepseek-ai/DeepSeek-R1-0528", "/lustre/fsw/models/dsr1-0528-nvfp4-v2")
    assert not dx.same_value("model_path", "nvidia/DeepSeek-R1-0528-FP4-V2", "/lustre/fsw/models/some-other-dir")
    assert not dx.same_value("tp_size", 8, 4) and dx.same_value("tp_size", 8, 8)


# ---------------------------------------------------------------- the CLI commands scope the multi-source anchor list
def _dump_row(conc=1, md="2026-10-01"):
    return {"model": "m", "hardware": "h100", "precision": "fp8", "framework": "vllm",
            "benchmark_type": "single_turn", "recipe_fingerprint": f"rf-{conc}-{md}", "conc": conc, "date": md,
            "id": str(conc * 100000 + int(md.replace("-", "")[2:])),
            "run_url": f"https://github.com/o/r/actions/runs/{conc}{md.replace('-', '')}/attempts/1"}


def _dump_ledger_and_anchor(tmp_path, *, extra_anchors):
    """An InferenceX ledger (one unit), a configiq source holding one unit, and a published anchor list
    naming the InferenceX unit plus `extra_anchors`. Returns (ledger_dir, anchor_file, inferencex_id)."""
    import ledger_fake
    row = _dump_row()
    d = tmp_path / "ledger"
    ledger_fake.write(d, [row])
    ix = ledger_fake.point_id(row)
    (d / "units" / "configiq.jsonl.gz").write_bytes(gzip.compress(
        (json.dumps({"unit_id": "c" * 64}) + "\n").encode(), mtime=0))
    anchor = tmp_path / "anchor.json"
    anchor.write_text(json.dumps({"kind": "PublishedUnits", "role": "anchor", "partition_version": 1,
                                  "seed_sha256": "0" * 64, "units": sorted({ix, *extra_anchors})}))
    return d, anchor, ix


class _StubSlice:
    """Stands in for dx.Slice in the probe: records its anchors and places each as recoverable, no stream."""
    def __init__(self, lg, anchors):
        self.anchors = set(anchors)
        self.probe_only = False
        self.unit_status = {u: ("recoverable", "dump_server_log", {}) for u in anchors}

    def stream(self, archive, tmp):
        pass


class _StubParts:
    out = io.BytesIO(b"")

    def __init__(self, *a, **k):
        pass

    def abort(self):
        pass

    def close(self):
        pass


def _stub_stream(monkeypatch):
    monkeypatch.setattr(dx, "load_pin", lambda p: {"ref": "db-dump/x"})
    monkeypatch.setattr(dx, "Slice", _StubSlice)
    monkeypatch.setattr(dx, "PartStream", _StubParts)
    monkeypatch.setattr(dx, "Archive", lambda out: out)


def test_the_probe_scopes_the_multi_source_anchor_list_to_the_dumps_source(tmp_path, monkeypatch):
    # The published list names a configiq anchor as well; the dump holds InferenceX runs, so the
    # probe scores its anchor and leaves the configiq one to its lane -- it does not refuse the list.
    d, anchor, ix = _dump_ledger_and_anchor(tmp_path, extra_anchors={"c" * 64})
    _stub_stream(monkeypatch)
    out = tmp_path / "probe"
    a = types.SimpleNamespace(pin="pin", ledger=str(d), anchor=str(anchor), out=str(out), force=False,
                              parts_dir=str(tmp_path), tmp=None, checked_on="2026-11-29", download=False)
    assert dx.cmd_probe(a) == 0
    placed = {json.loads(x)["unit_id"] for x in (out / dx.PROBE_UNITS).read_text().splitlines() if x.strip()}
    assert placed == {ix}                       # only the InferenceX anchor; the configiq one was left to its lane


def test_the_probe_refuses_an_anchor_in_no_source(tmp_path, monkeypatch):
    # An anchor in neither source's units is a release mismatch -- the list and the ledger are not one
    # release's -- and stops the command (rc 2 through main's handler), configiq present or not.
    d, anchor, _ = _dump_ledger_and_anchor(tmp_path, extra_anchors={"c" * 64, "f" * 64})
    _stub_stream(monkeypatch)
    rc = dx.main(["probe", "--ledger", str(d), "--anchor", str(anchor), "--out", str(tmp_path / "p"),
                  "--checked-on", "2026-11-29", "--parts-dir", str(tmp_path)])
    assert rc == 2
