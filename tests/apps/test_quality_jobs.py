"""One real owner across cache/output paths, explicit recovery after interruption."""

import json
import os
import subprocess
import sys
import time

import pytest

from inferrsi.benchmark.validators.vbench import digest
from inferrsi.harness.executor import quality_jobs as jobs


@pytest.fixture
def registry(tmp_path, monkeypatch):
    monkeypatch.setenv("INFERRSI_QUALITY_STATE_DIR", str(tmp_path / "registry"))
    return {"frozen_protocol": str(tmp_path)}, tmp_path


def test_different_outputs_and_caches_do_not_create_a_second_owner(registry):
    plan, root = registry
    worker = root / "owner.py"
    worker.write_text('''import json,sys,time
from pathlib import Path
from inferrsi.harness.executor.quality_jobs import claim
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
        state = jobs.status(plan, target_sha256=digest(plan))
        assert state["state"] == "running" and not state["can_recover"]
        with pytest.raises(jobs.QualityJobBusy):
            jobs.recover(plan, target_sha256=digest(plan))
    finally:
        (root / "release").touch()
        assert process.wait(timeout=10) == 0
    assert jobs.status(plan, target_sha256=digest(plan))["can_start"]
    # A serial independent final is fresh work, never a reused old candidate score.
    with jobs.claim(plan, root / "final/result.json", [root / "final"]) as final:
        assert final["job_id"] != original["job_id"]


def test_interrupted_owner_requires_explicit_recovery(registry):
    plan, root = registry
    with pytest.raises(RuntimeError):
        with jobs.claim(plan, root / "result.json", [root]):
            raise RuntimeError("pre-dispatch interruption")
    state = jobs.status(plan, target_sha256=digest(plan))
    assert state["state"] == "interrupted" and state["can_recover"]
    with pytest.raises(jobs.QualityJobBusy):
        with jobs.claim(plan, root / "retry.json", [root]):
            pytest.fail("unresolved owner silently restarted")
    assert jobs.recover(plan, target_sha256=digest(plan))["can_start"]
    with jobs.claim(plan, root / "retry.json", [root]):
        pass


def test_unknown_launch_intent_cannot_be_recovered_as_empty(registry):
    plan, root = registry
    with pytest.raises(RuntimeError):
        with jobs.claim(plan, root / "result.json", [root]):
            (root / "launch-score.json").write_text(json.dumps({
                "schema_version": 1, "stage": "launch-score", "state": "intent"}))
            raise RuntimeError("launch interrupted before receipt")
    assert not jobs.status(plan, target_sha256=digest(plan))["can_recover"]
    with pytest.raises(jobs.QualityJobBusy):
        jobs.recover(plan, target_sha256=digest(plan))


def test_status_is_read_only_before_first_execution(registry):
    plan, root = registry
    assert not (root / "registry").exists()
    assert jobs.status(plan, target_sha256=digest(plan)) == {"state": "idle", "can_start": True}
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



@pytest.mark.parametrize("missing", ["receipt", "inventory"])
def test_lost_launch_evidence_cannot_release_an_interrupted_job(registry, missing):
    from pathlib import Path

    from inferrsi.harness.executor.trials.external import execute_trial

    plan, root = registry
    work = root / "work"
    work.mkdir()
    receipt = work / "launch-score.json"
    with pytest.raises(RuntimeError):
        with jobs.claim(plan, root / "result.json", [work]) as job:
            record = jobs.launch(execute_trial, job)(
                (sys.executable, "-c", "pass"), work, work / "score", time.monotonic() + 10,
                None, include_cleanup=True, launch_path=receipt)
            assert record["cleanup_verified"]
            raise RuntimeError("owner interrupted after supervised work")
    assert jobs.status(plan, target_sha256=digest(plan))["can_recover"]
    lost = receipt if missing == "receipt" else Path(job["launch_inventory"])
    lost.rename(root / "lost-evidence.json")
    assert not jobs.status(plan, target_sha256=digest(plan))["can_recover"]
    with pytest.raises(jobs.QualityJobBusy):
        jobs.recover(plan, target_sha256=digest(plan))


@pytest.mark.parametrize("interrupt_recovery", [False, True])
def test_recovery_archives_failed_baseline_and_allows_fresh_work(
    registry, monkeypatch, interrupt_recovery,
):
    from inferrsi.benchmark.video_quality import identity, run_stage
    from inferrsi.harness.executor.trials.external import execute_trial

    plan, root = registry
    source, cache = root / "source", root / "cache"
    source.mkdir()
    cache.mkdir()
    (source / "config.json").write_text("{}")
    binding = identity(plan, source, phase="baseline_cache", attempt="immutable_baseline")
    baseline = cache / ("a" * 64)
    with pytest.raises(ValueError, match="confirmed cleanup"):
        with jobs.claim(plan, root / "result.json", [cache], cache=cache,
                        baseline_cache=baseline) as job:
            run_stage(source, binding, baseline, "score",
                      (sys.executable, "-c", "import time;time.sleep(30)"), protocol=source,
                      launch=jobs.launch(execute_trial, job, cleanup_seconds=1),
                      deadline=time.monotonic() + .3, environment=dict(os.environ))
    failed = (baseline / "steps/score/execution.json").read_bytes()
    if interrupt_recovery:
        original = jobs._write

        def crash(root, record):
            if record["state"] == "recovered":
                raise RuntimeError("after archive, before final state write")
            return original(root, record)

        with monkeypatch.context() as patch:
            patch.setattr(jobs, "_write", crash)
            with pytest.raises(RuntimeError, match="after archive"):
                jobs.recover(plan, target_sha256=digest(plan))
    recovered = jobs.recover(plan, target_sha256=digest(plan))
    assert recovered["can_start"] and not baseline.exists()
    from pathlib import Path

    archived = Path(recovered["archived_caches"][0])
    assert (archived / "steps/score/execution.json").read_bytes() == failed
    with jobs.claim(plan, root / "fresh.json", [cache], cache=cache,
                    baseline_cache=baseline) as fresh:
        run_stage(source, binding, baseline, "score", (sys.executable, "-c", "pass"),
                  protocol=source, launch=jobs.launch(execute_trial, fresh),
                  deadline=time.monotonic() + 10, environment=dict(os.environ))
    completed = json.loads((baseline / "steps/score/execution.json").read_bytes())
    assert completed["status"] == "completed"



def test_completed_launch_without_execution_receipt_is_archived(registry):
    from pathlib import Path

    from inferrsi.harness.executor.trials.external import execute_trial

    plan, root = registry
    cache = root / "cache"
    baseline = cache / ("b" * 64)
    baseline.mkdir(parents=True)
    (baseline / "media-completed.json").write_text("{}")
    with pytest.raises(RuntimeError):
        with jobs.claim(plan, root / "result.json", [cache], cache=cache,
                        baseline_cache=baseline) as job:
            jobs.launch(execute_trial, job)((sys.executable, "-c", "pass"), root,
                baseline / "steps/score", time.monotonic() + 10, None, include_cleanup=True,
                launch_path=baseline / "launch-score.json")
            # The supervisor can finish before the execution receipt is persisted.
            (baseline / "steps/score/execution.json").unlink()
            raise RuntimeError("execution persistence interrupted")
    result = jobs.recover(plan, target_sha256=digest(plan))
    assert result["can_start"] and not baseline.exists()
    archive = Path(result["archived_caches"][0])
    assert json.loads((archive / "launch-score.json").read_text())["status"] == "completed"



@pytest.mark.parametrize("prior_run", [False, True])
def test_shared_cache_contention_allows_retry_without_recovery(registry, prior_run):
    plan, root = registry
    plan["validation_budget"] = {}
    other = {**plan, "frozen_protocol": "other"}
    cache = root / "cache"
    cache.mkdir()
    result = root / "second/result.json"
    baseline = cache / ("b" * 64)
    if prior_run:
        with jobs.cached_execution(plan, root / "prior/result.json", cache, baseline):
            pass
    before = jobs.status(plan, target_sha256=digest(plan))
    with jobs.cached_execution(other, root / "first/result.json", cache, cache / ("a" * 64)):
        with pytest.raises(BlockingIOError):
            with jobs.cached_execution(plan, result, cache, baseline):
                pytest.fail("worker started while another protocol held the shared cache")
    assert jobs.status(plan, target_sha256=digest(plan)) == before
    with jobs.cached_execution(plan, result, cache, baseline) as retry:
        assert retry["state"] == "running"
    assert jobs.status(plan, target_sha256=digest(plan))["state"] == "completed"


def test_recovery_is_blocked_while_another_protocol_uses_the_shared_cache(registry):
    from inferrsi.harness.records.artifact_primitives import file_lock

    plan, root = registry
    cache = root / "cache"
    baseline = cache / ("c" * 64)
    baseline.mkdir(parents=True)
    with pytest.raises(RuntimeError):
        with jobs.claim(plan, root / "result.json", [cache], cache=cache, baseline_cache=baseline):
            raise RuntimeError("before dispatch")
    with file_lock(cache / ".quality.lock"):
        with pytest.raises(jobs.QualityJobBusy):
            jobs.recover(plan, target_sha256=digest(plan))
        assert baseline.exists()
    assert jobs.recover(plan, target_sha256=digest(plan))["can_start"]
    assert not baseline.exists()



@pytest.mark.parametrize("mode,stage", [
    ("per_request", "score"), ("per_request", "generate-0002"),
    ("per_side", "score"), ("per_side", "screen-0002"),
])
def test_stage_created_before_launch_is_archived_on_recovery(registry, mode, stage):
    from inferrsi.harness.executor.trials.external import execute_trial

    plan, root = registry
    plan["generation_mode"] = mode
    cache = root / "cache"
    baseline = cache / ("d" * 64)
    baseline.mkdir(parents=True)
    (baseline / "media-completed.json").write_text("{}")
    previous = "generation" if mode == "per_side" else "generate-0001"
    with pytest.raises(RuntimeError):
        with jobs.claim(plan, root / "result.json", [cache], cache=cache,
                        baseline_cache=baseline) as job:
            jobs.launch(execute_trial, job)((sys.executable, "-c", "pass"), root,
                baseline / "steps" / previous, time.monotonic() + 10, None, include_cleanup=True,
                launch_path=baseline / ("launch-" + previous + ".json"))
            (baseline / "steps" / stage).mkdir()
            raise RuntimeError("stage exists before launch record creation")
    result = jobs.recover(plan, target_sha256=digest(plan))
    assert result["can_start"] and not baseline.exists()
    assert result["archived_caches"]


def test_shared_per_request_results_keep_a_complete_baseline_reusable(registry):
    from inferrsi.harness.executor.trials.external import execute_trial

    plan, root = registry
    plan["generation_mode"] = "per_side"
    cache = root / "cache"
    baseline = cache / ("e" * 64)
    baseline.mkdir(parents=True)
    (baseline / "media-completed.json").write_text("{}")
    with pytest.raises(RuntimeError):
        with jobs.claim(plan, root / "result.json", [cache], cache=cache,
                        baseline_cache=baseline) as job:
            jobs.launch(execute_trial, job)((sys.executable, "-c", "pass"), root,
                baseline / "steps/generation", time.monotonic() + 10, None, include_cleanup=True,
                launch_path=baseline / "launch-generation.json")
            synthetic = baseline / "steps/generate-0001"
            synthetic.mkdir()
            (synthetic / "result.json").write_text("{}")
            raise RuntimeError("before candidate work")
    assert jobs.recover(plan, target_sha256=digest(plan))["archived_caches"] == []
    assert baseline.exists()



def test_legacy_job_uses_frozen_protocol_mode_to_preserve_shared_baseline(registry):
    from inferrsi.harness.executor.trials.external import execute_trial

    plan, root = registry
    plan["generation_mode"] = "per_side"
    cache = root / "cache"
    baseline = cache / ("a" * 64)
    baseline.mkdir(parents=True)
    (baseline / "identity.json").write_text(json.dumps({"protocol_sha256": digest(plan)}))
    (baseline / "media-completed.json").write_text("{}")
    with pytest.raises(RuntimeError):
        with jobs.claim(plan, root / "result.json", [cache], cache=cache) as job:
            jobs.launch(execute_trial, job)((sys.executable, "-c", "pass"), root,
                baseline / "steps/generation", time.monotonic() + 10, None, include_cleanup=True,
                launch_path=baseline / "launch-generation.json")
            synthetic = baseline / "steps/generate-0001"
            synthetic.mkdir()
            (synthetic / "result.json").write_text("{}")
            raise RuntimeError("before candidate work")
    state_root = jobs._paths(plan)
    record = jobs._read(state_root)
    record.pop("generation_mode")
    record.pop("baseline_cache")
    jobs._write(state_root, record)
    assert jobs.recover(plan, target_sha256=digest(plan))["archived_caches"] == []
    assert baseline.exists()


@pytest.mark.parametrize("foreign_interrupted", [False, True])
def test_recovery_preserves_complete_baseline_from_another_protocol(registry, foreign_interrupted):
    from inferrsi.harness.executor.trials.external import execute_trial

    plan, root = registry
    plan["generation_mode"] = "per_request"
    other = {**plan, "generation_mode": "per_side"}
    cache = root / "cache"
    foreign = cache / ("f" * 64)
    foreign.mkdir(parents=True)
    (foreign / "identity.json").write_text(json.dumps({"protocol_sha256": digest(other)}))
    (foreign / "media-completed.json").write_text("{}")
    with jobs.claim(other, root / "other.json", [cache], cache=cache) as job:
        jobs.launch(execute_trial, job)((sys.executable, "-c", "pass"), root,
            foreign / "steps/generation", time.monotonic() + 10, None, include_cleanup=True,
            launch_path=foreign / "launch-generation.json")
        synthetic = foreign / "steps/generate-0001"
        synthetic.mkdir()
        (synthetic / "result.json").write_text("{}")
    if foreign_interrupted:
        with pytest.raises(RuntimeError):
            with jobs.claim(other, root / "other-retry.json", [cache], cache=cache):
                (foreign / "launch-score.json").write_text(json.dumps({
                    "schema_version": 1, "stage": "launch-score", "state": "intent"}))
                raise RuntimeError("other protocol has an unresolved launch")
    before = {p: p.read_bytes() for p in foreign.rglob("*") if p.is_file()}
    baseline = cache / ("b" * 64)
    baseline.mkdir()
    with pytest.raises(RuntimeError):
        with jobs.claim(plan, root / "result.json", [root, cache], cache=cache,
                        baseline_cache=baseline):
            raise RuntimeError("before dispatch")
    jobs.recover(plan, target_sha256=digest(plan))
    assert not baseline.exists()
    assert foreign.exists() and all(p.read_bytes() == value for p, value in before.items())
