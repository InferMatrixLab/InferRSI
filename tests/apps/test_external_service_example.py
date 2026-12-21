"""CPU integration of the relocatable external-service walkthrough."""

import json
import sys
from pathlib import Path

import pytest

from inferrsi.harness.executor import service_revision
from tests.fixtures.target_review import service_review
from tests.repository import check_external_service_example as checker


def functional_calibration(root, protocol):
    config = json.loads((root / "evaluation.json").read_text(encoding="utf-8"))
    revision = service_revision(root / "project", ["config.json"])
    return Path(service_review(
        root / "session", config["conditions"], revision, config, protocol,
        python=getattr(sys, "_base_executable", sys.executable), evaluation_prefix=[],
        attainable_value=25,
    ))


@pytest.mark.parametrize("fixed_requests", [False, True], ids=["v1", "fixed-requests-v2"])
def test_external_service_walkthrough(tmp_path, fixed_requests):
    example = Path(__file__).resolve().parents[2] / "trace/external_service_cpu"
    result = checker.verify(tmp_path, example, calibrate=functional_calibration,
                            fixed_requests=fixed_requests)
    assert result["cancelled_owned_cleanup_verified"] is True


def test_precheck_crash_does_not_pass_as_functional_rejection(tmp_path, monkeypatch):
    original_commit = checker.commit

    def break_precheck(project, **changes):
        original_commit(project, **changes)
        if changes.get("allow") is False:
            protocol = project.parent / "protocol/protocol.py"
            source = protocol.read_text(encoding="utf-8")
            original = '    if phase == "precheck":'
            assert source.count(original) == 1
            failure = "\n        raise RuntimeError('synthetic precheck failure')"
            protocol.write_text(
                source.replace(original, original + failure),
                encoding="utf-8",
            )

    monkeypatch.setattr(checker, "commit", break_precheck)
    example = Path(__file__).resolve().parents[2] / "trace/external_service_cpu"
    with pytest.raises(AssertionError):
        checker.verify(tmp_path, example, calibrate=functional_calibration)
    session = tmp_path / "rejected/session"
    (execution,) = session.rglob("execution/execution.json")
    record = json.loads(execution.read_text(encoding="utf-8"))
    assert record["assessment"]["reason"] != "functional_check_rejected"
    assert record["steps"][0]["id"] == "precheck"
    assert record["steps"][0]["status"] == "failed"
    assert record["assessment"]["verdict"] == "INCONCLUSIVE"
    assert record["cleanup_verified"] is None
    assert not list(session.rglob("service.json"))


def test_other_prelaunch_failure_with_cleanup_is_not_functional_rejection(tmp_path):
    execution = tmp_path / "execution/execution.json"
    execution.parent.mkdir()
    execution.write_text(json.dumps({
        "cleanup_verified": True,
        "assessment": {"verdict": "FAIL", "reason": "source_binding_failed"},
        "steps": [{"id": "service", "status": "skipped", "reason": "precheck_rejected"}],
    }), encoding="utf-8")
    assert not list(tmp_path.rglob("service.json"))
    with pytest.raises(AssertionError):
        checker.assert_precheck_rejection(tmp_path)
