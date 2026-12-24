"""CPU coverage for the L1 worker's retained-input acceptance boundary."""

import pytest

from inferrsi.harness.executor import candidates
from inferrsi.harness.manager import _l1_worker as worker
from inferrsi.harness.manager import _state


@pytest.mark.parametrize("changed", [
    "candidate", "baseline", "removed_candidate", "invalid_manifest_json", "manifest_digest",
])
@pytest.mark.parametrize("checked_at", [90, 100])
def test_changed_inputs_finish_without_acceptance_even_on_recovery(
    tmp_path, monkeypatch, changed, checked_at,
):
    directory = tmp_path / "attempt"
    directory.mkdir()
    candidate = directory / "candidate.py"
    baseline = tmp_path / "baseline.py"
    candidate.write_text("scale = 2\n")
    baseline.write_text("scale = 1\n")
    snapshot_id = candidates.identity(candidate)
    pending = {
        "path": "attempt", "attempt_id": "first",
        "pre_check": {
            "phase": "l0_committed", "snapshot_id": snapshot_id,
            "baseline_id": candidates.identity(baseline), "l1_deadline": 100,
            "evaluation_deadline": 120, "search_deadline": 130,
        },
    }
    plan = {"candidate_name": candidate.name, "baseline_path": baseline.name}
    monkeypatch.setattr(_state, "_control", lambda _: (plan, {"pending": pending}))
    monkeypatch.setattr(worker.static_round, "committed_probe_plan",
                        lambda *_: {"required_probes": ["L1_A"]})
    monkeypatch.setattr(worker, "run_default_probes", lambda *_: pytest.fail("L1 probe started"))
    if changed in ("invalid_manifest_json", "manifest_digest"):
        plan["candidate_static_check"] = {"l1_manifest_id": "0" * 64}
        header = tmp_path / ".private/l1-probes/manifest.json"
        header.parent.mkdir(parents=True)
        header.write_bytes(b"{" if changed == "invalid_manifest_json" else b"{}")
    elif changed == "removed_candidate":
        candidate.unlink()
    else:
        (candidate if changed == "candidate" else baseline).write_text("scale = 3\n")

    # A drift detected while hashing still wins when the L1 deadline has just elapsed.
    monkeypatch.setattr(worker.time, "time", lambda: checked_at)
    worker.accept(tmp_path, directory, pending["path"])
    assert not (directory / worker.ACCEPTED).exists()
    status, receipt = worker.probe_state(directory, "first", 100, 120,
                                         snapshot_id=snapshot_id, root=tmp_path)
    assert status == worker.INPUT_CHANGED and receipt["cleanup_verified"] is True

    assert (receipt["evidence"].get("reason") == "invalid_frozen_manifest") == (
        changed in ("invalid_manifest_json", "manifest_digest")
    )

    # Rechecking after both cutoffs cannot reopen a rejected attempt.
    candidate.write_text("scale = 2\n")
    baseline.write_text("scale = 1\n")
    monkeypatch.setattr(worker.time, "time", lambda: 150)
    worker.accept(tmp_path, directory, pending["path"])
    assert not (directory / worker.ACCEPTED).exists()
    assert worker.probe_state(directory, "first", 100, 120,
                              snapshot_id=snapshot_id, root=tmp_path) == (status, receipt)
