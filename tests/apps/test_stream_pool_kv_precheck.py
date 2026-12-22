import io
import json
import os
import shutil
import sys
import tarfile
import time
from pathlib import Path

import pytest
from stream_pool_cpu import kv_precheck as kv
from stream_pool_cpu import kv_scope, prepare_kv, task

from inferrsi.harness.evaluator import service_precheck_passed
from inferrsi.harness.executor.trials.external import execute_trial
from inferrsi.harness.manager.stream_pool import admission
from inferrsi.harness.records.artifact_primitives import sha256
from tests.fixtures.service_reuse import begin, settings, submit
from tests.fixtures.service_reuse import campaign as campaign

INPUTS = os.environ.get("INFERRSI_KV_CPU_INPUTS")
live = pytest.mark.skipif(not INPUTS, reason="opt-in isolated vLLM CPU environment")


BASELINE = b"""class SingleTypeKVCacheManager:
    def allocate_new_blocks(self, blocks):
        return blocks

    def free(self, request_id):
        self.block_pool.free_blocks(self.req_to_blocks.pop(request_id))

    def other(self):
        return 1
"""
EDIT = BASELINE.replace(
    b"return blocks", b"out = []\n        out.extend(blocks)\n        return out"
)


@pytest.mark.parametrize("edit", [
    EDIT, BASELINE + b"#\n",
    EDIT.replace(b"return out", b"return [block for block in out]"),
    EDIT.replace(b"return out", b"return [out[i] for i in range(len(out))]"),
    EDIT.replace(b"self.block_pool.free_blocks(",
                 b"pool = self.block_pool\n        pool.free_blocks("),
    EDIT.replace(b"self.block_pool.free_blocks(self.req_to_blocks.pop(request_id))",
                 b"requests = self.req_to_blocks\n"
                 b"        self.block_pool.free_blocks(requests.pop(request_id))"),
    EDIT.replace(b"self.block_pool.free_blocks(self.req_to_blocks.pop(request_id))",
                 b"live = self.req_to_blocks.pop(request_id)\n"
                 b"        self.block_pool.free_blocks(live)"),
])
def test_host_implementations_do_not_need_enrollment(tmp_path, edit):
    source = tmp_path / "source"
    candidate = tmp_path / "candidate"
    for root in (source, candidate):
        (root / kv.SOURCE).parent.mkdir(parents=True)
        (root / kv.SOURCE).write_bytes(BASELINE)
    admit = admission.admit_host_snapshot
    before = sha256(source / kv.SOURCE)
    assert admit(source, candidate, kv.SOURCE, kv_scope.validate)["candidate"] == before
    (candidate / kv.SOURCE).write_bytes(edit)
    (candidate / "setup.py").write_bytes(b"extra")
    with pytest.raises(admission.MissingEvidence, match="outside"):
        admit(source, candidate, kv.SOURCE, kv_scope.validate)
    assert (source / kv.SOURCE).read_bytes() == BASELINE
    (candidate / "setup.py").unlink()
    evidence = admit(source, candidate, kv.SOURCE, kv_scope.validate)
    assert evidence["candidate"] == sha256(candidate / kv.SOURCE) != before
    assert (source / kv.SOURCE).read_bytes() == edit


@pytest.mark.parametrize("invalid", [
    EDIT + b"import torch\n", EDIT.replace(b"return 1", b"return 2"),
    EDIT.replace(b"self, blocks", b"self, blocks, other=None"),
    EDIT.replace(b"def free", b"@staticmethod\n    def free"),
    EDIT.replace(b"return out", b"import torch"),
    EDIT.replace(b"return out", b"return self.block_pool.cuda()"),
    EDIT.replace(b"return out", b"return self.__dict__"),
    EDIT.replace(b"return out", b"return globals()"),
    EDIT.replace(b"return out", b"return blocks[0]()"),
    EDIT.replace(b"return out", b"return [torch for torch in out], torch"),
    EDIT.replace(b"return out", b"self.block_pool = out"),
])
def test_unclassified_edits_do_not_enter_replay(invalid):
    with pytest.raises(admission.MissingEvidence):
        kv_scope.validate(BASELINE, invalid)


def test_parameter_cannot_authorize_a_builtin_call():
    original = BASELINE.replace(b"blocks):", b"len):").replace(b"return blocks", b"return len")
    with pytest.raises(admission.MissingEvidence, match="unclassified KV call"):
        kv_scope.validate(original, original.replace(b"return len", b"return len()"))


def test_reference_pool_alias_preserves_only_pool_operations():
    original = BASELINE.replace(b"self.block_pool.free_blocks(",
                                b"pool = self.block_pool\n        pool.free_blocks(")
    kv_scope.validate(original, BASELINE)
    with pytest.raises(admission.MissingEvidence, match="unclassified KV call"):
        kv_scope.validate(original, BASELINE.replace(b"self.block_pool.", b"self.req_to_blocks."))


def test_overlay_is_explicit_and_must_be_the_entire_candidate(tmp_path):
    source, candidate = tmp_path / "source", tmp_path / "candidate"
    target, overlay = source / kv.SOURCE, candidate / kv.OVERLAY
    target.parent.mkdir(parents=True)
    overlay.parent.mkdir(parents=True)
    target.write_bytes(BASELINE)
    overlay.write_bytes(EDIT)
    admit = admission.admit_host_snapshot
    with pytest.raises(admission.MissingEvidence, match="outside"):
        admit(source, candidate, kv.SOURCE, kv_scope.validate)
    extra = candidate / "build.py"
    extra.touch()
    with pytest.raises(admission.MissingEvidence, match="outside"):
        admit(source, candidate, kv.SOURCE, kv_scope.validate, overlay=kv.OVERLAY)
    extra.unlink()
    overlay.write_bytes(EDIT + b"import torch\n")
    with pytest.raises(admission.MissingEvidence, match="outside"):
        admit(source, candidate, kv.SOURCE, kv_scope.validate, overlay=kv.OVERLAY)
    assert target.read_bytes() == BASELINE
    overlay.write_bytes(EDIT)
    admit(source, candidate, kv.SOURCE, kv_scope.validate, overlay=kv.OVERLAY)
    assert target.read_bytes() == EDIT


@pytest.fixture
def project(tmp_path, monkeypatch):
    archive = tmp_path / "vllm.tar.gz"
    with tarfile.open(archive, "w:gz") as files:
        for filename in task.load(task.HERE / "profile.json")["sources"]:
            item = tarfile.TarInfo("vllm-example/" + filename)
            item.size = len(BASELINE)
            files.addfile(item, io.BytesIO(BASELINE))
    work = tmp_path / "new"
    prepare_kv.prepare(work, archive, "example")
    monkeypatch.setattr(task, "HERE", work / "protocol")
    return work / "project"


def test_kv_baseline_belongs_to_the_task(tmp_path, project):
    archive = tmp_path / "vllm.tar.gz"
    profile = task.load(task.HERE / "profile.json")
    assert profile["revision"] == "example" and not profile["edits"]
    assert (project / kv.OVERLAY).read_bytes() == BASELINE
    task.unpack(archive, tmp_path / "source", profile)
    archive.write_bytes(b"replaced")
    with pytest.raises(admission.MissingEvidence, match="archive mismatch"):
        task.unpack(archive, tmp_path / "other", profile)


@pytest.mark.parametrize("verdict,reason,expected", [
    ("PASS", "covered", True), ("FAIL", "shared_prefix_write", False),
    ("INCONCLUSIVE", "trigger not exercised", None), (None, "TimeoutError", None),
    ("UNKNOWN", "unknown KV verdict", None),
])
def test_kv_receipt_controls_dispatch(tmp_path, monkeypatch, verdict, reason, expected):
    def evaluate(*args):
        if verdict is None:
            raise TimeoutError()
        return verdict, reason

    monkeypatch.setattr(kv, "evaluate", evaluate)
    result = tmp_path / "result.json"
    assert kv.precheck(tmp_path, tmp_path, result) == (2 if expected is None else 0)
    raw = json.loads((tmp_path / "kv-observations.json").read_text())
    assert raw["S2"] == ("INCONCLUSIVE" if expected is None else verdict)
    assert raw["reason"] == reason
    if expected is None:
        assert not result.exists()
    else:
        receipt = json.loads(result.read_text())
        assert receipt == {"status": "completed", "passed": expected}
        assert service_precheck_passed(receipt) is expected


@pytest.mark.parametrize("changes,reason", [
    ({}, "incomplete KV replay"),
    ({"drained": False}, "incomplete KV case"),
    ({"coverage": []}, "trigger not exercised"),
    ({"case": "release"}, "unexpected case"),
])
def test_pass_requires_the_full_kv_replay(tmp_path, monkeypatch, changes, reason):
    scenarios = [{"id": "shared", "trigger": "shared_prefix"},
                 {"id": "release", "trigger": "shared_release"}]
    row = dict(case="shared", verdict="PASS", drained=True, coverage=["shared_prefix"])
    run = {"observations": {"cases": [row | changes]}}
    monkeypatch.setattr(kv, "collect", lambda *_: (scenarios, run))
    result = tmp_path / "result.json"
    assert kv.precheck(tmp_path, tmp_path, result) == 2
    raw = json.loads((tmp_path / "kv-observations.json").read_text())
    assert (raw["S2"], raw["reason"]) == ("INCONCLUSIVE", reason)
    assert not result.exists()


@pytest.mark.parametrize("target,fault,quality,s2,reason", [
    ("release", "none", 1, "PASS", "all KV checks observed"),
    ("release", "none", 0, "PASS", "all KV checks observed"),
    ("shared", "alias", 1, "FAIL", "block_alias"),
    ("shared", "overwrite", 1, "FAIL", "shared_prefix_write"),
    ("shared", "rows", 1, "INCONCLUSIVE", "missing runner rows"),
    ("release", "rows", 1, "INCONCLUSIVE", "missing runner rows"),
    ("shared", "computed", 1, "INCONCLUSIVE", "missing computed count"),
    ("release", "computed", 1, "INCONCLUSIVE", "missing computed count"),
    ("shared", "untriggered", 1, "INCONCLUSIVE", "incomplete KV replay"),
    ("release", "untriggered", 1, "INCONCLUSIVE", "trigger not exercised"),
    ("shared", "timeout", 1, "INCONCLUSIVE", "TimeoutError"),
])
def test_managed_kv_round(tmp_path, campaign, project, target, fault, quality, s2, reason):
    protocol = tmp_path / "protocol"
    shutil.copytree(project.parent / "protocol", protocol, dirs_exist_ok=True)
    shutil.copy(Path(__file__).parents[1] / "fixtures/stream_pool/kv_case.py", protocol)
    config = settings()
    config["commands"]["precheck"] = [
        "{python}", "-I", "-B", "{protocol}/kv_case.py",
        "{candidate}", "{baseline}", "{result}", target, fault,
    ]
    campaign["config"].write_text(json.dumps(config))
    begin(campaign)
    interrupted = s2 == "INCONCLUSIVE"
    result = submit(campaign, version="candidate", a=80, b=80, quality=quality,
                    expected=2 if interrupted else 0)
    attempt = result["latest_observation"]
    assert attempt["assessment"]["verdict"] == (s2 if quality else "FAIL")
    assert result["allocated_rounds"] == attempt["round_number"] == 1
    assert result["completed_rounds"] == (0 if interrupted else 1)
    directory = campaign["root"] / attempt["path"]
    raw = json.loads((directory / "execution/precheck/kv-observations.json").read_bytes())
    assert (raw["S2"], raw["reason"]) == (s2, reason)
    if fault != "timeout":
        rows = raw["run"]["observations"]["cases"]
        expected = [("shared", "PASS")] if target == "release" else []
        assert [(row["case"], row["verdict"]) for row in rows] == [*expected, (target, s2)]
        if fault == "untriggered":
            assert rows[-1]["reason"] == "trigger not exercised"
            assert all(row["drained"] for row in rows)
        if fault in ("rows", "computed"):
            assert rows[-1]["trace"][0][fault] == {} and "drained" not in rows[-1]
    execution = attempt["execution"]
    precheck, = (step for step in execution["steps"] if step["id"] == "precheck")
    if interrupted:
        assert precheck["returncode"] == 2 and "result" not in precheck
        assert not (directory / "execution/precheck/result.json").exists()
    else:
        assert precheck["result"] == {"status": "completed", "passed": s2 == "PASS"}
    if s2 == "PASS":
        stages = [step["id"] for step in execution["steps"] if step["status"] == "completed"]
        assert stages.count("service") == 1 and "measure-001" in stages and "quality" in stages
        assert execution["measurements"] is not None
        assert attempt["assessment"]["quality_passed"] is bool(quality)
    else:
        assert all(step["id"] == "precheck" or step["status"] == "skipped"
                   for step in execution["steps"])
        assert execution["measurements"] is None
        assert not (directory / "service/owner.json").exists()
        assert not (directory / "events.jsonl").exists()


@pytest.mark.parametrize("body,reason", [
    (b"import torch", "unclassified KV operation"),
    (b"len = blocks[0]\n        return len()", "unclassified KV call"),
    (b"return [len() for len in blocks], len(blocks)", "unclassified KV call"),
    (b"return (cdiv() for cdiv in blocks)", "unclassified KV call"),
    (b"str = blocks[0]\n        return str", "shadowed KV global"),
    (b"KVCacheBlock = blocks[0]\n        return KVCacheBlock", "shadowed KV global"),
    (b"blocks[0].free_blocks(blocks)", "unclassified KV call"),
    (b"pool = blocks[0]\n        pool.free_blocks(blocks)", "unclassified KV call"),
    (b"self.req_to_blocks.free_blocks(blocks)", "unclassified KV call"),
    (b"blocks[0].extend(blocks)", "unclassified KV call"),
    (b"self = blocks[0]\n        self.block_pool.free_blocks(blocks)", "unclassified KV call"),
    (b"pool = self.block_pool\n        pool = blocks[0]\n        pool.free_blocks(blocks)",
     "unclassified KV call"),
    (b"pool = self.block_pool\n        return [pool.free_blocks([]) for pool in blocks]",
     "unclassified KV call"),
])
def test_out_of_scope_change_does_not_start_a_worker(tmp_path, project, monkeypatch, body, reason):
    def unexpected_worker(*args, **kwargs):
        pytest.fail("S0 must reject the candidate before isolation checks or replay")

    monkeypatch.setattr(kv.replay, "inventory", lambda *_: {})
    monkeypatch.setattr(kv.host, "verify_isolation", unexpected_worker)
    monkeypatch.setattr(kv.host, "replay", unexpected_worker)
    (project / kv.OVERLAY).write_bytes(BASELINE.replace(b"return blocks", body))
    result = tmp_path / "result.json"
    assert kv.precheck(project, tmp_path, result, overlay=True) == 2
    raw = json.loads((tmp_path / "kv-observations.json").read_text())
    assert raw["reason"] == reason
    assert raw["S2"] == "INCONCLUSIVE" and "S0" not in raw and "controls" not in raw
    assert not result.exists()


@pytest.fixture
def runtime(tmp_path, request):
    inputs = Path(INPUTS).resolve()
    profile = task.load(task.HERE / "profile.json", tmp_path / "frozen")
    source = tmp_path / "source"
    task.unpack(inputs / "vllm.tar.gz", source, profile)
    path = source / kv.SOURCE
    variant = getattr(request, "param", "extend")
    if variant != "reference":
        edit = {
            "unpack": b"return [*cow_blocks, *new_blocks]",
            "conditional": b"return cow_blocks + new_blocks if cow_blocks else new_blocks",
            "extend": b"cow_blocks.extend(new_blocks)\n            return cow_blocks",
        }[variant]
        path.write_bytes(path.read_bytes().replace(b"return cow_blocks + new_blocks", edit))
        assert sha256(path) != profile["sources"][kv.SOURCE]
    return inputs, source, profile


@live
@pytest.mark.parametrize("runtime,overlay", [
    ("reference", False), ("conditional", False), ("unpack", False), ("extend", True),
], indirect=["runtime"])
def test_real_precheck_command(tmp_path, runtime, overlay):
    inputs, candidate, profile = runtime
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
    assert raw["S0"]["revision"] == profile["revision"]
    assert raw["S0"]["candidate"] == sha256(candidate / retained)
    assert raw["run"]["audit"]["events"] == {"devices": 0, "leases": 0, "session_writes": 0}
    shared, release = raw["run"]["observations"]["cases"]
    assert "shared_prefix" in shared["coverage"] and "shared_release" in release["coverage"]


@live
@pytest.mark.parametrize("fault,reason", [
    ("alias", "block_alias"), ("overwrite", "shared_prefix_write"),
    ("release", "active_block_reclaimed"), ("missing", "trigger not exercised"),
])
def test_single_fault_on_a_disposable_copy(tmp_path, runtime, fault, reason, monkeypatch):
    inputs, candidate, _ = runtime
    scenarios = kv.cases(json.loads((tmp_path / "frozen/scenarios.json").read_bytes()))
    path = candidate / kv.SOURCE
    if fault == "missing":
        scenarios[1]["slots"] = 1
        monkeypatch.setattr(kv, "cases", lambda spec: scenarios)
    else:
        if fault == "release":
            monkeypatch.setattr(kv, "cases", lambda spec: scenarios[1:])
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
    result = tmp_path / "result.json"
    assert kv.precheck(candidate, inputs, result) == (2 if fault == "missing" else 0)
    raw = json.loads((tmp_path / "kv-observations.json").read_bytes())
    rows = raw["run"]["observations"]["cases"]
    if fault == "missing":
        shared, row = rows
        assert shared["case"] == "shared" and shared["verdict"] == "PASS"
        assert row["case"] == "release"
    else:
        row, = rows
        assert row["case"] == ("release" if fault == "release" else "shared")
    assert row["verdict"] == raw["S2"] == ("INCONCLUSIVE" if fault == "missing" else "FAIL")
    assert row["reason"] == raw["reason"] == reason
    assert sha256(path) == raw["S0"]["candidate"]
    if fault == "missing":
        assert row["drained"] and not result.exists()
    else:
        assert json.loads(result.read_bytes()) == {"status": "completed", "passed": False}
