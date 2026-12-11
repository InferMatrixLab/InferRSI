"""One real owner across cache/output paths, explicit recovery after interruption."""

import json
import os
import subprocess
import sys
import time

import pytest

from inferrsi.apps.workflows import quality_jobs as jobs


@pytest.fixture
def registry(tmp_path, monkeypatch):
    monkeypatch.setenv("INFERRSI_QUALITY_STATE_DIR", str(tmp_path / "registry"))
    return {"frozen_protocol": str(tmp_path)}, tmp_path


def test_different_outputs_and_caches_do_not_create_a_second_owner(registry):
    plan, root = registry
    worker = root / "owner.py"
    worker.write_text('''import json,sys,time
from pathlib import Path
from inferrsi.apps.workflows.quality_jobs import claim
root=Path(sys.argv[1]);plan=json.loads(sys.argv[2])
with claim(plan,root/'first/result.json',[root/'first',root/'first-cache']) as job:
    (root/'entered.json').write_text(json.dumps(job))
    while not (root/'release').exists():time.sleep(.02)
''')
    process = subprocess.Popen([sys.executable, str(worker), str(root), json.dumps(plan)],
                               env=dict(os.environ))
    try:
        deadline = time.monotonic() + 10
        while not (root / "entered.json").exists() and time.monotonic() < deadline:
            assert process.poll() is None
            time.sleep(.02)
        original = json.loads((root / "entered.json").read_text())
        with pytest.raises(jobs.QualityJobBusy) as caught:
            with jobs.claim(plan, root / "supplement/result.json", [root / "other-cache"]):
                pytest.fail("duplicate quality computation started")
        assert caught.value.record["job_id"] == original["job_id"]
        state = jobs.status(plan)
        assert state["state"] == "running" and not state["can_recover"]
        with pytest.raises(jobs.QualityJobBusy):
            jobs.recover(plan)
    finally:
        (root / "release").touch()
        assert process.wait(timeout=10) == 0
    assert jobs.status(plan)["can_start"]
    # A serial independent final is fresh work, never a reused old candidate score.
    with jobs.claim(plan, root / "final/result.json", [root / "final"]) as final:
        assert final["job_id"] != original["job_id"]


def test_interrupted_owner_requires_explicit_recovery(registry):
    plan, root = registry
    with pytest.raises(RuntimeError):
        with jobs.claim(plan, root / "result.json", [root]):
            raise RuntimeError("pre-dispatch interruption")
    state = jobs.status(plan)
    assert state["state"] == "interrupted" and state["can_recover"]
    with pytest.raises(jobs.QualityJobBusy):
        with jobs.claim(plan, root / "retry.json", [root]):
            pytest.fail("unresolved owner silently restarted")
    assert jobs.recover(plan)["can_start"]
    with jobs.claim(plan, root / "retry.json", [root]):
        pass


def test_unknown_launch_intent_cannot_be_recovered_as_empty(registry):
    plan, root = registry
    with pytest.raises(RuntimeError):
        with jobs.claim(plan, root / "result.json", [root]):
            (root / "launch-score.json").write_text(json.dumps({
                "schema_version": 1, "stage": "launch-score", "state": "intent"}))
            raise RuntimeError("launch interrupted before receipt")
    assert not jobs.status(plan)["can_recover"]
    with pytest.raises(jobs.QualityJobBusy):
        jobs.recover(plan)


def test_status_is_read_only_before_first_execution(registry):
    plan, root = registry
    assert not (root / "registry").exists()
    assert jobs.status(plan) == {"state": "idle", "can_start": True}
    assert not (root / "registry").exists()


def test_changing_registry_environment_cannot_split_a_frozen_execution(registry, monkeypatch):
    plan, root = registry
    plan["execution_state_dir"] = str(root / "registry")
    with jobs.claim(plan, root / "result.json", [root]):
        monkeypatch.setenv("INFERRSI_QUALITY_STATE_DIR", str(root / "other-registry"))
        with pytest.raises(ValueError, match="differs from the frozen protocol"):
            with jobs.claim(plan, root / "other.json", [root]):
                pytest.fail("frozen coordination directory was bypassed")
        assert not (root / "other-registry").exists()
