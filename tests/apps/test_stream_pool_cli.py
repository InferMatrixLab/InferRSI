"""Synthetic contract data, not a hardware result."""

import io
import json
import os
from pathlib import Path

import pytest

from inferrsi.apps.integrations.stream_pool.local import run_fixture
from inferrsi.harness.records.artifact_primitives import file_lock
from inferrsi.harness.records.service_io import no_fingerprints
from inferrsi.harness.records.stream_pool import receipts
from tests.apps.test_cli_startup import _dispatch

NOTICE = "Synthetic contract data, not a hardware result"


@pytest.fixture
def script(tmp_path):
    for root in ("a7", "b3", "a8"):
        (tmp_path / root).mkdir()
        (tmp_path / root / "sentinel").write_bytes(b"unchanged")
    return {
        "notice": NOTICE,
        "pool_id": "example",
        "slots": [
            {"slot_id": "A", "slot_generation": 7, "root": "a7"},
            {"slot_id": "B", "slot_generation": 3, "root": "b3"},
        ],
        "events": [
            {
                "slot_id": name, "slot_generation": generation, "event_kind": "reserve",
                "operation_id": name, "attempt_id": "try-" + name, "source_revision": "shared",
            }
            for name, generation in [("A", 7), ("B", 3)]
        ],
    }


def write_script(tmp_path, script):
    path = tmp_path / "fixture.json"
    path.write_text(json.dumps(script), encoding="utf-8")
    return path


@pytest.mark.parametrize("args", [["--help"], ["session", "--help"], ["stream-pool", "--help"]])
def test_help_never_loads_the_pool(args):
    result = _dispatch(args)
    assert result["code"] == 0 and not result["stderr"]
    assert not any("stream_pool" in name for name in result["modules"])
    assert ("stream-pool" in result["stdout"]) == (args[0] == "stream-pool")


def test_opt_in_cli_replays_in_order_and_owns_only_control(tmp_path, script):
    pool = tmp_path / "pool"
    fixture = write_script(tmp_path, script)
    args = ["stream-pool", "--pool-root", str(pool), "--fixture", str(fixture)]
    first = _dispatch(args)
    assert first["code"] == 0 and not first["stderr"]
    assert "inferrsi.apps.integrations.stream_pool.local" in first["modules"]
    assert json.loads(first["stdout"])["outcomes"] == ["reserved", "reserved"]
    a, b = script["events"]
    quality = {
        **a, "event_kind": "quality", "event_id": "q", "stage_seq": 1,
        "assessment": {"verdict": "PASS", "eligible": True},
    }
    cleanup = {**a, "event_kind": "cleanup", "event_id": "c", "stage_seq": 1,
               "cleanup_verified": True}
    script["events"].extend([
        quality, cleanup,
        {"event_kind": "select_final", "slot_id": "A", "slot_generation": 7,
         "selection_id": "pick", "final_protocol": "p1"},
        {"event_kind": "final", "slot_id": "A", "slot_generation": 7,
         "selection_id": "pick", "final_protocol": "p1", "candidate_revision": "other",
         "event_id": "actual", "attempt_id": "actual-final"},
        {"event_kind": "release", "slot_id": "A", "slot_generation": 7},
        {"event_kind": "bind", "slot_id": "A", "slot_generation": 8, "root": "a8"},
        {**a, "slot_generation": 8, "operation_id": "d", "attempt_id": "try-d"},
        {**quality, "event_id": "late", "stage_seq": 2},
    ])
    write_script(tmp_path, script)
    second = _dispatch(args)
    assert second["code"] == 0 and not second["stderr"]
    report = json.loads(second["stdout"])
    assert report["notice"] == NOTICE
    assert report["outcomes"][2:] == [
        "recorded", "settled", "selected", "reselect", "released", "bound", "reserved", "archived",
    ]
    assert report["slots"]["B"]["pending"]["attempt_id"] == b["attempt_id"]
    assert report["slots"]["A"]["pending"]["attempt_id"] == "try-d"
    assert report["settled"] == ["A"]
    path = pool / "control/replay.json"
    original = path.read_bytes()
    saved = json.loads(original)
    no_fingerprints(saved)
    assert saved["report"] == report
    assert saved["script"]["events"][5]["attempt_id"] == "actual-final"
    assert saved["script"]["events"][-1]["slot_generation"] == 7
    assert run_fixture(pool, fixture) == report
    assert path.read_bytes() == original
    assert set(pool.iterdir()) == {pool / "control"}
    for name in ("a7", "b3", "a8"):
        sentinel = tmp_path / name / "sentinel"
        assert list(sentinel.parent.iterdir()) == [sentinel]
        assert sentinel.read_bytes() == b"unchanged"


def test_replay_rejects_rewrites_and_simultaneous_writers(tmp_path, script):
    pool = tmp_path / "pool"
    fixture = write_script(tmp_path, script)
    run_fixture(pool, fixture)
    saved = pool / "control/replay.json"
    original = saved.read_bytes()
    with file_lock(pool / "control/replay.lock"), pytest.raises(OSError):
        run_fixture(pool, fixture)
    script["events"][0]["attempt_id"] = "replacement"
    with pytest.raises(ValueError, match="history"):
        run_fixture(pool, write_script(tmp_path, script))
    script["events"].clear()
    with pytest.raises(ValueError, match="history"):
        run_fixture(pool, write_script(tmp_path, script))
    assert saved.read_bytes() == original


def test_writer_cannot_replace_history_advanced_during_admission(tmp_path, script, monkeypatch):
    pool = tmp_path / "pool"
    fixture = write_script(tmp_path, script)
    run_fixture(pool, fixture)
    a, b = script["events"]
    script["events"].append(a)
    write_script(tmp_path, script)

    def advance_before_lock(path):
        monkeypatch.setattr(receipts, "file_lock", file_lock)
        script["events"][-1] = b
        run_fixture(pool, write_script(tmp_path, script))
        return file_lock(path)

    monkeypatch.setattr(receipts, "file_lock", advance_before_lock)
    with pytest.raises(BlockingIOError, match="history changed"):
        run_fixture(pool, fixture)
    saved = json.loads((pool / "control/replay.json").read_bytes())
    assert saved["script"]["events"][-1] == b


def test_extension_does_not_overwrite_a_corrupt_projection(tmp_path, script):
    pool = tmp_path / "pool"
    run_fixture(pool, write_script(tmp_path, script))
    path = pool / "control/replay.json"
    record = json.loads(path.read_bytes())
    record["report"]["settled"] = ["A"]
    path.write_text(json.dumps(record), encoding="utf-8")
    script["events"].append(script["events"][0])
    with pytest.raises(ValueError, match="projection"):
        run_fixture(pool, write_script(tmp_path, script))
    assert json.loads(path.read_bytes()) == record


def test_unbound_stages_and_cleanup_order_survive_restart(tmp_path, script):
    pool = tmp_path / "pool"
    a = script["events"][0]
    q = {**a, "event_kind": "quality", "event_id": "q", "stage_seq": 1,
         "assessment": {"verdict": "PASS", "eligible": True}}
    c = {**a, "event_kind": "cleanup", "event_id": "c", "stage_seq": 1,
         "cleanup_verified": True}
    script["events"] = [q, a, {**c, "stage_seq": 2, "cleanup_verified": False}]
    run_fixture(pool, write_script(tmp_path, script))
    script["events"].extend([{**q, "event_id": "retry"}, {**c, "event_id": "stale"}])
    report = run_fixture(pool, write_script(tmp_path, script))
    assert report["outcomes"][-2:] == ["duplicate", "archived"]
    assert report["settled"] == []
    script["events"].extend([{**q, "event_id": "q2", "stage_seq": 2},
                             {**c, "event_id": "c3", "stage_seq": 3}])
    assert run_fixture(pool, write_script(tmp_path, script))["settled"] == ["A"]


def test_original_fixture_with_inline_selection_can_be_extended(tmp_path, script):
    pool = tmp_path / "pool"
    a = script["events"][0]
    script["events"].extend([
        {**a, "event_kind": "quality", "event_id": "q", "stage_seq": 1,
         "assessment": {"verdict": "PASS", "eligible": True}},
        {**a, "event_kind": "cleanup", "event_id": "c", "stage_seq": 1, "cleanup_verified": True},
        {"event_kind": "select_final", "slot_id": "A", "slot_generation": 7,
         "selection_id": "pick", "final_protocol": "p1"},
    ])
    fixture = write_script(tmp_path, script)
    run_fixture(pool, fixture)
    path = pool / "control/replay.json"
    original = json.loads(path.read_bytes())
    del original["root_identities"]
    report = original["report"]
    for slot in report["slots"].values():
        del slot["cleanup_seq"]
    report["selections"]["pick"]["source"] = report["slots"]["A"]["best"]
    path.write_text(json.dumps(original), encoding="utf-8")
    previous = path.read_bytes()
    run_fixture(pool, fixture)
    assert path.read_bytes() == previous
    script["events"].append({"event_kind": "release", "slot_id": "A", "slot_generation": 7})
    assert run_fixture(pool, write_script(tmp_path, script))["outcomes"][-1] == "released"
    assert len(json.loads(path.read_bytes())["root_identities"]) == 2


@pytest.mark.parametrize("bad", [[], [[], []], [[[True, 1]], [[1, 2]]]])
def test_invalid_saved_root_identities_block_extension(tmp_path, script, bad):
    pool = tmp_path / "pool"
    run_fixture(pool, write_script(tmp_path, script))
    path = pool / "control/replay.json"
    saved = json.loads(path.read_bytes())
    saved["root_identities"] = bad
    path.write_text(json.dumps(saved), encoding="utf-8")
    script["events"].append(script["events"][0])
    with pytest.raises(ValueError, match="root identit"):
        run_fixture(pool, write_script(tmp_path, script))
    assert json.loads(path.read_bytes()) == saved


def test_malformed_event_aborts_the_whole_batch(tmp_path, script):
    pool = tmp_path / "pool"
    script["events"].append({**script["events"][0], "event_kind": "unknown"})
    fixture = write_script(tmp_path, script)
    result = _dispatch(["stream-pool", "--pool-root", str(pool), "--fixture", str(fixture)])
    assert result["code"] == 2 and not result["stdout"]
    assert "Unknown stream pool event kind" in result["stderr"]
    assert not pool.exists()


@pytest.mark.parametrize("key", ["raw_sha256", "Fingerprint", "payload_digest"])
def test_cross_slot_records_reject_nested_fingerprints(tmp_path, script, key):
    script["events"][1]["source"] = [{"artifact": {key: "forbidden"}}]
    with pytest.raises(ValueError, match="fingerprints"):
        run_fixture(tmp_path / "pool", write_script(tmp_path, script))
    assert not (tmp_path / "pool").exists()


@pytest.mark.parametrize("root", ["a7", "a7/nested", "missing", "pool/control", "alias"])
def test_fixture_roots_must_be_independent(tmp_path, script, root):
    pool = tmp_path / "pool"
    (tmp_path / "a7/nested").mkdir()
    (pool / "control").mkdir(parents=True)
    if root == "alias":
        (tmp_path / root).symlink_to(tmp_path / "a7", target_is_directory=True)
    script["slots"][1]["root"] = root
    with pytest.raises(ValueError, match="fixture root"):
        run_fixture(pool, write_script(tmp_path, script))
    assert not list((pool / "control").iterdir())


def test_rebinding_cannot_reuse_a_retired_root(tmp_path, script):
    script["events"] = [
        {"event_kind": "release", "slot_id": "A", "slot_generation": 7},
        {"event_kind": "bind", "slot_id": "A", "slot_generation": 8, "root": "a7"},
    ]
    with pytest.raises(ValueError, match="independent"):
        run_fixture(tmp_path / "pool", write_script(tmp_path, script))


def test_rejected_rebind_does_not_consume_the_next_root(tmp_path, script):
    bind = {"event_kind": "bind", "slot_id": "A", "slot_generation": 8, "root": "a8"}
    script["events"] = [
        bind, {"event_kind": "release", "slot_id": "A", "slot_generation": 7},
        {**bind, "slot_generation": 7}, bind,
    ]
    report = run_fixture(tmp_path / "pool", write_script(tmp_path, script))
    assert report["outcomes"] == ["busy", "released", "stale", "bound"]


def test_rejected_directory_can_disappear_before_the_current_attempt_finishes(tmp_path, script):
    pool = tmp_path / "pool"
    a = script["events"][0]
    bind = {"event_kind": "bind", "slot_id": "A", "slot_generation": 8, "root": "a8"}
    script["events"].append(bind)
    first = run_fixture(pool, write_script(tmp_path, script))
    assert first["outcomes"][-1] == "busy"
    (tmp_path / "a8").rename(tmp_path / "removed")
    script["events"].extend([
        {**a, "event_kind": "quality", "event_id": "q", "stage_seq": 1,
         "assessment": {"verdict": "PASS", "eligible": True}},
        {**a, "event_kind": "cleanup", "event_id": "c", "stage_seq": 1, "cleanup_verified": True},
    ])
    assert run_fixture(pool, write_script(tmp_path, script))["settled"] == ["A"]
    previous = (pool / "control/replay.json").read_bytes()
    script["events"].extend([{"event_kind": "release", "slot_id": "A", "slot_generation": 7},
                             bind])
    with pytest.raises(ValueError, match="fixture root"):
        run_fixture(pool, write_script(tmp_path, script))
    assert (pool / "control/replay.json").read_bytes() == previous


def test_replay_keeps_ownership_after_a_retired_directory_is_moved(tmp_path, script):
    pool = tmp_path / "pool"
    script["events"] = [{"event_kind": "release", "slot_id": "A", "slot_generation": 7}]
    fixture = write_script(tmp_path, script)
    previous = run_fixture(pool, fixture)
    (tmp_path / "a7").rename(tmp_path / "moved")
    assert run_fixture(pool, fixture) == previous
    bind = {"event_kind": "bind", "slot_id": "A", "slot_generation": 8, "root": "moved"}
    script["events"].append(bind)
    with pytest.raises(ValueError, match="independent"):
        run_fixture(pool, write_script(tmp_path, script))
    bind["root"] = "a8"
    assert run_fixture(pool, write_script(tmp_path, script))["outcomes"][-1] == "bound"


@pytest.mark.parametrize("alias", ["b3", "pool/control", "pool"])
def test_physical_aliases_are_rejected_even_if_paths_are_disjoint(
    tmp_path, script, monkeypatch, alias,
):
    # Simulate a bind mount with a second pathname for the same filesystem object.
    pool = tmp_path / "pool"
    (pool / "control").mkdir(parents=True)
    original_stat = Path.stat
    shared = (tmp_path / "a7").stat()

    def stat(path, **kwargs):
        if path == tmp_path / alias:
            return shared
        return original_stat(path, **kwargs)

    monkeypatch.setattr(Path, "stat", stat)
    with pytest.raises(ValueError, match="fixture root"):
        run_fixture(pool, write_script(tmp_path, script))
    assert not list((pool / "control").iterdir())


def test_existing_control_alias_is_rejected_before_opening_the_lock(tmp_path, script, monkeypatch):
    pool = tmp_path / "pool"
    fixture = write_script(tmp_path, script)
    run_fixture(pool, fixture)
    control = pool / "control"
    (control / "replay.lock").unlink()
    shared = (tmp_path / "a7").stat()
    original_stat = Path.stat

    def stat(path, **kwargs):
        return shared if path == control else original_stat(path, **kwargs)

    monkeypatch.setattr(Path, "stat", stat)
    with pytest.raises(ValueError, match="fixture root"):
        run_fixture(pool, fixture)
    assert not (control / "replay.lock").exists()


def test_size_guard_stops_before_serializing_an_oversized_report(tmp_path, script, monkeypatch):
    script["events"] *= 100
    fixture = write_script(tmp_path, script)
    original = json.dumps

    def prohibit_full_encoding(value, **kwargs):
        if isinstance(value, dict) and "report" in value:
            pytest.fail("The full record was serialized before the size check")
        return original(value, **kwargs)

    monkeypatch.setattr(receipts, "JSON_SIZE_LIMIT", 4096)
    monkeypatch.setattr(json, "dumps", prohibit_full_encoding)
    with pytest.raises(ValueError, match="JSON size limit"):
        run_fixture(tmp_path / "pool", fixture)
    assert not (tmp_path / "pool").exists()


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_replay_limit_counts_the_writer_bytes_including_line_endings(
    tmp_path, script, monkeypatch, newline,
):
    script["pool_id"] = "δοκιμή"
    fixture = write_script(tmp_path, script)
    run_fixture(tmp_path / "sample", fixture)
    record = json.loads((tmp_path / "sample/control/replay.json").read_bytes())
    raw = io.BytesIO()
    with io.TextIOWrapper(raw, encoding="utf-8", newline=newline) as stream:
        stream.write(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        stream.flush()
        size = len(raw.getvalue())
    monkeypatch.setattr(os, "linesep", newline)
    monkeypatch.setattr(receipts, "JSON_SIZE_LIMIT", size)
    assert run_fixture(tmp_path / "exact", fixture) == record["report"]
    monkeypatch.setattr(receipts, "JSON_SIZE_LIMIT", size - 1)
    with pytest.raises(ValueError, match="JSON size limit"):
        run_fixture(tmp_path / "large", fixture)
    assert not (tmp_path / "large/control/replay.json").exists()


@pytest.mark.parametrize("relative", ["control", "control/replay.lock", "control/replay.json"])
def test_control_symlinks_cannot_redirect_writes(tmp_path, script, relative):
    pool = tmp_path / "pool"
    target = tmp_path / "a7"
    path = pool / relative
    path.parent.mkdir(parents=True)
    if relative == "control":
        path.symlink_to(target, target_is_directory=True)
    else:
        path.symlink_to(target / "sentinel")
    with pytest.raises(ValueError, match="Symbolic"):
        run_fixture(pool, write_script(tmp_path, script))
    assert list(target.iterdir()) == [target / "sentinel"]
    assert (target / "sentinel").read_bytes() == b"unchanged"
