"""A night publishes the Sources tab's data (funnel.json, format funnel-2) when its contract is the whole of the summary, and
publishes none, removing another snapshot's, when it is not. Offline: the ledger, contract and summary are canned."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "baseline"))
import funnel as fn  # noqa: E402
import funnel_night as fnn  # noqa: E402

SNAP = "2026-11-23_blis-abc_ix-api-2026-11-23"
FW = ["vllm", "sglang", "vllm", "dynamo-sglang", "trt", "vllm"]


def _night(tmp_path, scored_ids):
    ids = [f"{i:064x}" for i in range(1, 7)]
    lg = SimpleNamespace(units={u: SimpleNamespace(unit_id=u, identity={"framework": FW[k]}) for k, u in enumerate(ids)},
                         by_record={str(k): 1 for k in range(8)}, left_out={})
    contract = tmp_path / "contract"
    contract.mkdir()
    lines = {"fidelity.jsonl": [{"point_id": ids[0], "grade": "G4"}, {"point_id": ids[1], "grade": "G4"}],
             "not_scored.jsonl": [{"point_id": u, "g5_reason": {"code": "value_not_recorded"}} for u in ids[2:5]],
             "failed.jsonl": [{"point_id": ids[5], "faults": ["scorer_error:boom"]}]}
    for name, rows in lines.items():
        keep = [r for r in rows if r["point_id"] in scored_ids]
        (contract / name).write_text("".join(json.dumps(r) + "\n" for r in keep))
    summary = tmp_path / "summary.json"
    summary.write_text(json.dumps({"snapshot_id": SNAP, "coverage": {"points": 6}}))
    return lg, set(ids), contract, summary, ids


def test_a_whole_night_writes_a_funnel_2_file_and_a_delta_night_writes_none_and_drops_another_snapshots(tmp_path):
    lg, anchor, contract, summary, ids = _night(tmp_path, scored_ids=set(_ids_of(6)))
    out = tmp_path / "funnel.json"
    assert fnn.write(out, summary, lambda s: fnn.build(lg, anchor, contract, s)) is None
    doc = fn.validate(json.loads(out.read_text()))
    f = doc["funnels"]["inferencex"]
    assert doc["snapshot_id"] == SNAP and doc["problems"] == []
    assert f["stages"]["in_scope"] == 6 and f["stages"]["scored"] == 2
    assert f["g5"] == {"value_not_recorded": 3} and f["failed"] == {"scorer_error": 1}

    # The contract of a night that merged a delta holds two of the six points: nothing is written, a funnel of an older snapshot
    # is removed, and the reason is returned for the workflow warning.
    (tmp_path / "delta").mkdir()
    lg, anchor, contract, summary, ids = _night(tmp_path / "delta", scored_ids=set(_ids_of(2)))
    out.write_text(json.dumps({**doc, "snapshot_id": "an-older-snapshot"}))
    reason = fnn.write(out, summary, lambda s: fnn.build(lg, anchor, contract, s))
    assert reason and "not the whole" in reason and not out.exists()


def test_a_failure_while_scrubbing_or_writing_is_a_warning_and_a_funnel_of_another_snapshot_is_dropped(tmp_path, monkeypatch):
    lg, anchor, contract, summary, ids = _night(tmp_path, scored_ids=set(_ids_of(6)))
    out = tmp_path / "funnel.json"
    out.write_text(json.dumps({"snapshot_id": "an-older-snapshot"}))

    def broken(_doc):
        raise ValueError("a key that cannot be scrubbed")

    monkeypatch.setattr(fnn.pt, "scrub", broken)
    reason = fnn.write(out, summary, lambda s: fnn.build(lg, anchor, contract, s))
    assert reason == "ValueError: a key that cannot be scrubbed" and not out.exists()

    monkeypatch.undo()
    (tmp_path / "as_dir").mkdir()
    reason = fnn.write(tmp_path / "as_dir", summary, lambda s: fnn.build(lg, anchor, contract, s))
    assert reason and "Error" in reason


def _ids_of(n):
    return [f"{i:064x}" for i in range(1, n + 1)]


def _configiq_file(tmp_path, source="configiq", dataset=None):
    units = [{"unit_id": f"c{i}", "excluded": None, "recoverable": None, "blocked": None, "grade": "G4" if i < 2 else None,
              "provisional": False, "failed": None, "g5": None if i < 2 else "field_not_modelled", "withheld": None, "lane": "vllm"}
             for i in range(5)]
    path = tmp_path / "configiq.json"
    path.write_text(json.dumps({**fn.combine([fn.tally(source, 5, units)]), **({"dataset": dataset} if dataset else {})}))
    return path


def test_the_committed_configiq_funnel_is_the_second_source_and_an_absent_or_wrong_one_is_no_row(tmp_path):
    lg, anchor, contract, summary, ids = _night(tmp_path, scored_ids=set(_ids_of(6)))
    s = json.loads(summary.read_text())
    both = fn.validate(fnn.build(lg, anchor, contract, s, fnn.read_configiq(_configiq_file(tmp_path))))
    assert sorted(both["funnels"]) == ["configiq", "inferencex"]
    assert both["funnels"]["configiq"]["stages"]["scored"] == 2 and both["funnels"]["inferencex"]["stages"]["scored"] == 2

    assert fnn.read_configiq(None) is None and fnn.read_configiq(tmp_path / "absent.json") is None
    assert sorted(fnn.build(lg, anchor, contract, s)["funnels"]) == ["inferencex"]
    # a file that is some other source is refused, never shown as configiq
    import pytest
    with pytest.raises(fn.FunnelError):
        fnn.read_configiq(_configiq_file(tmp_path, source="inferencex"))


def test_a_configiq_funnel_or_class_file_from_another_dataset_revision_is_left_out_not_shown_as_current(tmp_path):
    """After a configiq version bump (the ledger pins a new dataset revision) the committed files are stale until score-configiq
    is re-run: the funnel row is refused, naming how to refresh, and a stale class file is reported."""
    import pytest
    old, new = "a" * 40, "b" * 40
    assert fnn.read_configiq(_configiq_file(tmp_path, dataset=old), old)["stages"]["scored"] == 2
    for stale in (_configiq_file(tmp_path, dataset=old), _configiq_file(tmp_path)):
        with pytest.raises(fn.FunnelError, match="score-configiq"):
            fnn.read_configiq(stale, new)
    cls = tmp_path / "class.json"
    cls.write_text(json.dumps({"provenance": {"dataset": old}}))
    assert fnn.class_file_stale(cls, old) is None and fnn.class_file_stale(None, old) is None
    assert "score-configiq" in fnn.class_file_stale(cls, new)


def test_main_warns_and_drops_the_configiq_row_when_the_pin_moved(tmp_path, capsys):
    led = tmp_path / "led"
    led.mkdir()
    (led / "sources.yaml").write_text("sources:\n  - id: configiq\n    revision:\n      ref: " + "b" * 40 + "\n      assets:\n"
                                      "        - {name: m.json, sha256: \"" + "0" * 64 + "\"}\n")
    lg, anchor, contract, summary, ids = _night(tmp_path, scored_ids=set(_ids_of(6)))
    stale = _configiq_file(tmp_path, dataset="a" * 40)
    rc = fnn.main(["--ledger", str(led), "--anchor", str(tmp_path / "none.yaml"), "--contract", str(contract),
                   "--summary", str(summary), "--out", str(tmp_path / "f.json"), "--configiq", str(stale),
                   "--configiq-sources", str(led / "sources.yaml")])
    out = capsys.readouterr().out
    assert rc == 0 and "configiq funnel left out" in out and "pins " + "b" * 40 in out


def test_the_funnel_a_night_publishes_names_no_outside_tool(tmp_path):
    """The cut-point discrepancies quote the ledger's own source names; the published funnel is written through public_text.scrub
    like every other published file (RFC C1). The name is built in pieces so this file passes the guard."""
    tool = "AI" + "Simulate"
    summary = tmp_path / "summary.json"
    summary.write_text(json.dumps({"snapshot_id": SNAP}))
    out = tmp_path / "funnel.json"
    doc = {"cut_points": {"checked": True, "discrepancies": [{"source": tool.lower(), "code": "held_outside_inferencex",
                                                              "text": f"{tool.lower()} has a held cut-point; only InferenceX may (D9)"}]}}
    assert fnn.write(out, summary, lambda s: doc) is None
    assert tool.lower() not in out.read_text().lower() and "an external simulator" in out.read_text()


def _probe_dir(tmp_path, anchor_sha, ids):
    d = tmp_path / "probe"
    d.mkdir()
    (d / "recoverable.json").write_text(json.dumps({"source": {"anchor_list_sha256": anchor_sha}}))
    lines = [{"unit_id": ids[0], "status": "recoverable", "detail": "dump_server_log"},
             {"unit_id": ids[1], "status": "recoverable", "detail": "dump_server_log"},
             {"unit_id": ids[2], "status": "not_recovered", "detail": "dump_server_log_absent"},
             {"unit_id": ids[3], "status": "not_probed", "detail": "not_in_dump"},
             {"unit_id": ids[4], "status": "excluded", "detail": "engine_unsupported:trt"}]
    (d / "recoverable.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    return d


def test_the_recoverable_stage_is_the_dump_probes_count_and_a_probe_of_another_anchor_list_publishes_none(tmp_path, capsys):
    import hashlib
    lg, anchor, contract, summary, ids = _night(tmp_path, scored_ids=set(_ids_of(6)))
    s = json.loads(summary.read_text())
    listed = tmp_path / "anchor.yaml"
    listed.write_text("units: []\n")
    sha = hashlib.sha256(listed.read_bytes()).hexdigest()
    # without a probe the stage is null, as it was
    assert fnn.build(lg, anchor, contract, s)["funnels"]["inferencex"]["stages"]["recoverable"] is None
    rec = fnn.read_recoverable(_probe_dir(tmp_path, sha, ids), listed)
    f = fn.validate(fnn.build(lg, anchor, contract, s, None, rec))["funnels"]["inferencex"]
    # two units are recoverable; the unit the dump does not hold is neither recoverable nor not recovered (it is the API's)
    assert f["stages"]["recoverable"] == 2
    assert f["not_recovered"] == {"dump_server_log_absent": 1}
    # a probe placed for another anchor list is not used, and says why
    (tmp_path / "other").mkdir()
    assert fnn.read_recoverable(_probe_dir(tmp_path / "other", "0" * 64, ids), listed) is None
    assert "places another anchor list" in capsys.readouterr().out
    assert fnn.read_recoverable(None, listed) is None and fnn.read_recoverable(tmp_path / "absent", listed) is None


def test_main_scopes_a_multi_source_anchor_list_and_still_writes_the_sources_tab(tmp_path):
    # api-nightly runs funnel_night.py with the published anchor.yaml, which is multi-source. A configiq
    # anchor must not stop the InferenceX funnel -- on v0.26.2 it raised FunnelError, so write() turned it
    # into the "funnel.json not written" warning and the Sources tab stayed unpublished. It is scoped out
    # (left to the configiq row) and funnel.json is written with the InferenceX source alone.
    import gzip
    sys.path.insert(0, str(HERE.parent / "ingest"))
    import ledger_fake
    row = {"model": "m", "hardware": "h100", "precision": "fp8", "framework": "vllm", "benchmark_type": "single_turn",
           "recipe_fingerprint": "rf-1", "conc": 1, "date": "2026-10-01", "id": "100001",
           "run_url": "https://github.com/o/r/actions/runs/1/attempts/1"}
    led = tmp_path / "led"
    ledger_fake.write(led, [row])
    ix = ledger_fake.point_id(row)
    (led / "units" / "configiq.jsonl.gz").write_bytes(gzip.compress(
        (json.dumps({"unit_id": "c" * 64}) + "\n").encode(), mtime=0))
    anchor = tmp_path / "anchor.yaml"
    anchor.write_text(json.dumps({"kind": "PublishedUnits", "role": "anchor", "partition_version": 1,
                                  "seed_sha256": "0" * 64, "units": sorted([ix, "c" * 64])}))
    contract = tmp_path / "contract"
    contract.mkdir()
    (contract / "fidelity.jsonl").write_text(json.dumps({"point_id": ix, "grade": "G4"}) + "\n")
    summary = tmp_path / "summary.json"
    summary.write_text(json.dumps({"snapshot_id": SNAP, "coverage": {"points": 1}}))
    out = tmp_path / "funnel.json"
    rc = fnn.main(["--ledger", str(led), "--anchor", str(anchor), "--contract", str(contract),
                   "--summary", str(summary), "--out", str(out)])
    assert rc == 0 and out.exists(), "funnel.json must be written; the configiq anchor must not stop the InferenceX funnel"
    doc = fn.validate(json.loads(out.read_text()))
    assert list(doc["funnels"]) == ["inferencex"]
    assert doc["funnels"]["inferencex"]["stages"]["units"] == 1   # only the InferenceX anchor, not the configiq one
