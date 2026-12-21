"""Verify offline CLI isolation. Synthetic contract data, not a hardware result."""

import json
from pathlib import Path

import pytest

from inferrsi.apps import cli
from inferrsi.harness.manager import _state
from tests.apps.test_cli_startup import _dispatch

SAMPLES = Path(__file__).parents[1] / "fixtures/stream_pool"
PREFIX = ["stream-pool", "archive"]


def test_help_imports_no_pool_implementation():
    result = _dispatch([*PREFIX, "--help"])
    assert result["code"] == 0
    assert "--report" in result["stdout"] and "--synthetic" in result["stdout"]
    assert not any("stream_pool" in name for name in result["modules"])


def test_frozen_example_and_expected_archive():
    args = [*PREFIX, "--synthetic", str(SAMPLES / "archive-log.json")]
    result = _dispatch(args)
    assert result["code"] == 0 and not result["stderr"]
    assert "inferrsi.benchmark.stream_pool.archive" in result["modules"]
    assert not any(name.startswith("inferrsi.harness.manager") for name in result["modules"])
    expected = json.loads((SAMPLES / "archive-result.json").read_bytes())
    assert json.dumps(json.loads(result["stdout"]), sort_keys=True) == json.dumps(
        expected, sort_keys=True)
    assert _dispatch(args)["stdout"] == result["stdout"]


@pytest.mark.parametrize(("flag", "name"), [
    ("--report", "v1-report.json"), ("--synthetic", "archive-log.json"),
])
def test_no_native_reads_writes_locks_recovery_or_dispatch(
    monkeypatch, tmp_path, capsys, flag, name,
):
    def forbidden(*args, **kwargs):
        pytest.fail("Offline archive reached native session machinery")

    for entry in ("atomic_write_json", "durable_write_json", "_locked", "_reacquire_session",
                  "_service_execute", "recover", "_dispatch_downstream_after_precheck",
                  "observe_service_records"):
        monkeypatch.setattr(_state, entry, forbidden)
    path = tmp_path / name
    original = (SAMPLES / name).read_bytes()
    path.write_bytes(original)
    monkeypatch.chdir(tmp_path)
    assert cli.main([*PREFIX, flag, name]) == 0
    result = json.loads(capsys.readouterr().out)
    assert path.read_bytes() == original and list(tmp_path.iterdir()) == [path]
    if flag == "--report":
        assert not result["archives"]
        assert [s["status"] for s in result["index"]] == ["observed", "pending", "quarantined"]
    else:
        assert len(result["archives"]) == 1


@pytest.mark.parametrize("bad", [
    '{"version":true,"sessions":[]}', '{"version":2,"sessions":[]}',
    '{"version":2,"version":1,"sessions":[]}', '{"version":1,"sessions":[],"value":NaN}',
    '{"version":1,"sessions":[],"raw_sha256":"invalid"}',
])
def test_invalid_history_cannot_publish(tmp_path, bad):
    path = tmp_path / "bad.json"
    path.write_text(bad)
    result = _dispatch([*PREFIX, "--report", str(path)])
    assert result["code"] == 2 and not result["stdout"]


def test_inputs_are_disjoint_and_conflicts_do_not_publish_partial_results(tmp_path):
    history = str(SAMPLES / "v1-report.json")
    synthetic = str(SAMPLES / "archive-log.json")
    log = json.loads(Path(synthetic).read_bytes())
    log["events"].append(dict(log["events"][0], committed=1))
    path = tmp_path / "ambiguous.json"
    path.write_text(json.dumps(log))
    for args in [
        ["--report", synthetic], ["--synthetic", history],
        ["--synthetic", synthetic, "--report", history], ["--synthetic", str(path)],
    ]:
        result = _dispatch([*PREFIX, *args])
        assert result["code"] == 2 and not result["stdout"]
    assert "conflicting event_id" in result["stderr"]


def test_documented_withdrawal_and_settlement_conflict(tmp_path):
    guide = Path(__file__).parents[2] / "docs/guides/operations.md"
    section = guide.read_text(encoding="utf-8").split("### Replay an offline archive", 1)[1]
    control = json.loads(section.split("```json", 1)[1].split("```", 1)[0])
    log = json.loads((SAMPLES / "archive-log.json").read_bytes())
    log["events"].append(control)
    path = tmp_path / "replay.json"
    args = [*PREFIX, "--synthetic", str(path)]
    path.write_text(json.dumps(log))
    result = _dispatch(args)
    assert result["code"] == 0 and not result["stderr"]
    archive, = json.loads(result["stdout"])["archives"]
    assert not archive["cells"] and not archive["accepted_event_ids"]
    assert [r["event_id"] for r in archive["revocations"]] == ["a"]

    # A conflicting copy must invalidate the log even after the original was withdrawn.
    log["events"].append(dict(log["events"][0], event_id="copy", commit_seq=3, revision="other"))
    path.write_text(json.dumps(log))
    result = _dispatch(args)
    assert result["code"] == 2 and not result["stdout"]
    assert "conflicting settlement" in result["stderr"]
