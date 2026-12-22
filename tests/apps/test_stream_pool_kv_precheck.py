"""Exercise the command boundary without granting ordinary CI access to engine resources."""

import json
import os
import shutil
import sys
import time
from pathlib import Path

import pytest
from stream_pool_cpu import kv_precheck as kv
from stream_pool_cpu import task

from inferrsi.harness.executor.trials.external import execute_trial
from inferrsi.harness.manager.stream_pool import admission
from inferrsi.harness.records.artifact_primitives import sha256

INPUTS = os.environ.get("INFERRSI_KV_CPU_INPUTS")
live = pytest.mark.skipif(not INPUTS, reason="opt-in isolated vLLM CPU environment")


def test_only_exact_host_edits_can_enter_the_worker(tmp_path):
    source = tmp_path / "source"
    candidate = tmp_path / "candidate"
    for root in (source, candidate):
        (root / kv.SOURCE).parent.mkdir(parents=True)
        (root / kv.SOURCE).write_bytes(b"baseline")
    admit = admission.admit_host_snapshot
    assert admit(source, candidate, kv.SOURCE, set())["candidate"] == sha256(source / kv.SOURCE)
    (candidate / kv.SOURCE).write_bytes(b"edit")
    approved = {sha256(candidate / kv.SOURCE)}
    with pytest.raises(admission.MissingEvidence, match="unclassified"):
        admit(source, candidate, kv.SOURCE, set())
    (candidate / "setup.py").write_bytes(b"extra")
    with pytest.raises(admission.MissingEvidence, match="outside"):
        admit(source, candidate, kv.SOURCE, approved)
    assert (source / kv.SOURCE).read_bytes() == b"baseline"
    (candidate / "setup.py").unlink()
    assert admit(source, candidate, kv.SOURCE, approved)["candidate"] in approved
    assert (source / kv.SOURCE).read_bytes() == b"edit"


def test_overlay_is_explicit_and_must_be_the_entire_candidate(tmp_path):
    source, candidate = tmp_path / "source", tmp_path / "candidate"
    target, overlay = source / kv.SOURCE, candidate / kv.OVERLAY
    target.parent.mkdir(parents=True)
    overlay.parent.mkdir(parents=True)
    target.write_bytes(b"baseline")
    overlay.write_bytes(b"enrolled")
    approved = {sha256(overlay)}
    admit = admission.admit_host_snapshot
    with pytest.raises(admission.MissingEvidence, match="outside"):
        admit(source, candidate, kv.SOURCE, approved)
    extra = candidate / "build.py"
    extra.touch()
    with pytest.raises(admission.MissingEvidence, match="outside"):
        admit(source, candidate, kv.SOURCE, approved, overlay=kv.OVERLAY)
    extra.unlink()
    with pytest.raises(admission.MissingEvidence, match="unclassified"):
        admit(source, candidate, kv.SOURCE, set(), overlay=kv.OVERLAY)
    assert target.read_bytes() == b"baseline"
    admit(source, candidate, kv.SOURCE, approved, overlay=kv.OVERLAY)
    assert target.read_bytes() == b"enrolled"


@pytest.mark.parametrize("verdict,reason,expected", [
    ("PASS", "covered", True), ("FAIL", "shared_prefix_write", False),
    ("INCONCLUSIVE", "trigger not exercised", None), (None, "TimeoutError", None),
])
def test_ambiguity_is_never_a_boolean_rejection(tmp_path, monkeypatch, verdict, reason, expected):
    def evaluate(*args):
        if verdict is None:
            raise TimeoutError()
        return verdict, reason

    monkeypatch.setattr(kv, "evaluate", evaluate)
    result = tmp_path / "result.json"
    assert kv.precheck(tmp_path, tmp_path, result) == (2 if expected is None else 0)
    raw = json.loads((tmp_path / "kv-observations.json").read_text())
    assert (raw["S2"], raw["reason"]) == (verdict or "INCONCLUSIVE", reason)
    if expected is None:
        assert not result.exists()
    else:
        assert json.loads(result.read_text()) == {"status": "completed", "passed": expected}


def test_unenrolled_tree_does_not_start_a_worker(tmp_path):
    result = tmp_path / "result.json"
    assert kv.precheck(tmp_path, tmp_path, result) == 2
    raw = json.loads((tmp_path / "kv-observations.json").read_text())
    assert raw["S2"] == "INCONCLUSIVE" and "controls" not in raw and not result.exists()


@pytest.fixture
def runtime(tmp_path, request):
    inputs = Path(INPUTS).resolve()
    profile = task.load(task.HERE / "profile.json", tmp_path / "frozen")
    source = tmp_path / "source"
    task.unpack(inputs / "vllm.tar.gz", source, profile)
    path = source / kv.SOURCE
    variant = getattr(request, "param", "conditional")
    if variant != "reference":
        edit = (b"return [*cow_blocks, *new_blocks]" if variant == "unpack" else
                b"return cow_blocks + new_blocks if cow_blocks else new_blocks")
        path.write_bytes(path.read_bytes().replace(b"return cow_blocks + new_blocks", edit))
        assert sha256(path) in kv.APPROVED
    return inputs, source, profile


@live
@pytest.mark.parametrize("runtime,overlay", [
    ("reference", False), ("conditional", False), ("unpack", False), ("conditional", True),
], indirect=["runtime"])
def test_real_precheck_command(tmp_path, runtime, overlay):
    inputs, candidate, _ = runtime
    retained = kv.SOURCE
    if overlay:
        project = tmp_path / "project"
        retained = kv.OVERLAY
        (project / retained).parent.mkdir(parents=True)
        shutil.copyfile(candidate / kv.SOURCE, project / retained)
        candidate = project
    stage = tmp_path / "precheck"
    record = execute_trial(
        (sys.executable, "-I", "-B", str(task.HERE / "kv_precheck.py"),
         str(candidate), str(inputs), "{result}", *(["--kv-overlay"] if overlay else [])),
        candidate, stage, time.monotonic() + 600, None, include_cleanup=True,
    )
    assert record["status"] == "completed" and record["cleanup_verified"], record
    result = stage / "result.json"
    assert json.loads(result.read_text()) == {"status": "completed", "passed": True}
    raw = json.loads((stage / "kv-observations.json").read_text())
    assert raw["S0"]["retained_file"] == retained
    assert raw["S0"]["candidate"] == sha256(candidate / retained)
    assert raw["run"]["audit"]["events"] == {"devices": 0, "leases": 0, "session_writes": 0}
    shared, release = raw["run"]["observations"]["cases"]
    assert "shared_prefix" in shared["coverage"] and "shared_release" in release["coverage"]


@live
@pytest.mark.parametrize("fault,reason", [
    ("alias", "block_alias"), ("overwrite", "shared_prefix_write"),
    ("release", "active_block_reclaimed"), ("missing", "trigger not exercised"),
])
def test_single_fault_on_a_disposable_copy(tmp_path, runtime, fault, reason):
    inputs, candidate, profile = runtime
    source = tmp_path / "fault"
    shutil.copytree(candidate, source)
    (tmp_path / "session").mkdir()
    scenarios = kv.cases(json.loads((tmp_path / "frozen/scenarios.json").read_bytes()))
    case = scenarios[int(fault == "release")]
    path = source / kv.SOURCE
    if fault == "missing":
        case["slots"] = 1
    else:
        if fault == "release":
            site = ("        self.block_pool.free_blocks(reversed("
                    "self.pop_blocks_for_free(request_id)))")
            edit = ('        if request_id == "A" and self.req_to_blocks.get("B"):\n'
                    '            self.block_pool.free_blocks([self.req_to_blocks["B"][0]])')
        else:
            site = "            req_blocks.extend(new_blocks)"
            wrong = 'self.req_to_blocks["A"][1]' if fault == "alias" else "req_blocks[0]"
            edit = '            if request_id == "B":\n                req_blocks[-1] = ' + wrong
        body = path.read_text()
        anchor = "\n" + site + "\n"
        assert body.count(anchor) == 1
        path.write_text(body.replace(anchor, anchor + edit + "\n"))
    run = kv.observe(inputs, tmp_path, source, profile, [case], sha256(path))
    row, = run["observations"]["cases"]
    assert row["verdict"] == ("INCONCLUSIVE" if fault == "missing" else "FAIL"), row
    assert row["reason"] == reason
    assert sha256(candidate / kv.SOURCE) in kv.APPROVED
