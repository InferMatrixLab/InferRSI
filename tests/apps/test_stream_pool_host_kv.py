import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from stream_pool_cpu import host_kv as kv
from stream_pool_cpu import prepare_kv, task

from inferrsi.harness.manager.stream_pool import admission
from tests.fixtures.service_reuse import begin, settings, submit
from tests.fixtures.service_reuse import campaign as campaign

INPUTS = os.environ.get("INFERRSI_KV_CPU_INPUTS")


def edit(project, file, before, after):
    target = project / "kv_cache" / (file + ".py")
    text = target.read_text()
    assert text.count(before) == 1
    target.write_text(text.replace(before, after))


def optimize(project):
    edit(project, "scheduler", "        blocks, num_local, shared_prefix_boundary = (\n"
         "            self.kv_cache_manager.get_computed_blocks(request)",
         "        cache = self.kv_cache_manager\n"
         "        blocks, num_local, shared_prefix_boundary = (\n"
         "            cache.get_computed_blocks(request)")
    edit(project, "kv_cache_manager",
         "return self.enable_caching and not request.skip_reading_prefix_cache",
         "return not request.skip_reading_prefix_cache and self.enable_caching")
    edit(project, "single_type_kv_cache_manager", "return cow_blocks + new_blocks",
         "cow_blocks.extend(new_blocks)\n            return cow_blocks")
    edit(project, "block_pool",
         "ret: list[KVCacheBlock] = self.free_block_queue.popleft_n(num_blocks)",
         "queue = self.free_block_queue\n        ret = queue.popleft_n(num_blocks)")
    edit(project, "kv_cache_utils", "if n == 0:", "if not n:")


def inject(project, fault):
    manager = "single_type_kv_cache_manager"
    if fault == "resume_mapping":
        cursor = "req.num_output_tokens + req.num_output_placeholders"
        edit(project, "scheduler", cursor, "0 if idx >= num_running_reqs else " + cursor)
    elif fault == "active_block_reclaimed":
        free = "self.block_pool.free_blocks(reversed(self.pop_blocks_for_free(request_id)))"
        edit(project, manager, free,
             free + '\n        if request_id == "A" and self.req_to_blocks.get("B"):\n'
             '            self.block_pool.free_blocks([self.req_to_blocks["B"][0]])')
    elif fault in {"block_alias", "shared_prefix_write"}:
        wrong = 'self.req_to_blocks["A"][1]' if fault == "block_alias" else "req_blocks[0]"
        site = "\n            req_blocks.extend(new_blocks)\n"
        edit(project, manager, site, site + '            if request_id == "B":\n'
             '                req_blocks[-1] = ' + wrong + "\n")


@pytest.fixture
def trees(tmp_path):
    source, project = tmp_path / "original", tmp_path / "project"
    overlay = project / "kv_cache"
    overlay.mkdir(parents=True)
    for path, (owner, methods, _) in kv.SCOPE.items():
        method = sorted(methods)[0]
        text = f"class {owner}:\n    def {method}(self, blocks):\n        return blocks\n"
        if owner == "Scheduler":
            text += ("    def _make_cached_request_data(self, req):\n"
                     "        return req.all_token_ids.copy()\n")
        target = source / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)
        shutil.copyfile(target, overlay / target.name)
    return source, project


def test_multi_admission_freezes_all_changed_bytes(trees):
    source, project = trees
    assert not kv.admit(source, project)
    for filename in ("kv_cache_manager", "block_pool"):
        edit(project, filename, "return blocks", "return list(blocks)")
    changed = kv.admit(source, project)
    assert set(changed) == {"vllm/v1/core/block_pool.py", "vllm/v1/core/kv_cache_manager.py"}
    edit(project, "block_pool", "list(blocks)", "blocks")
    assert all(b"list(blocks)" in data for data in changed.values())
    assert all(b"list(blocks)" not in (source / name).read_bytes() for name in changed)


@pytest.mark.parametrize("bad", [
    "extra", "missing", "link", "hardlink", "import torch", "blocks[0].free_blocks(blocks)",
    "self.kv_cache_manager.allocate_slots(blocks)", "itertools()",
    "sorted(blocks, key=self.connector)", "sorted(blocks, **{'key': self.connector})",
    "req = self.connector\n        req.all_token_ids.copy()", "len = blocks[0]\n        len()",
])
def test_mixed_or_unverified_edit_stops_before_replay(trees, tmp_path, monkeypatch, bad):
    source, project = trees
    edit(project, "kv_cache_manager", "return blocks", "return list(blocks)")
    path = project / "kv_cache/scheduler.py"
    if bad == "extra":
        (project / "kernel.cu").touch()
    elif bad in {"link", "hardlink", "missing"}:
        path.unlink()
        original = source / "vllm/v1/core/sched/scheduler.py"
        if bad == "link":
            path.symlink_to(original)
        elif bad == "hardlink":
            path.hardlink_to(original)
    else:
        edit(project, "scheduler", "return blocks", bad + "\n        return blocks")
    monkeypatch.setattr(task, "unpack", lambda _, dest, __: shutil.copytree(source, dest))
    monkeypatch.setattr(kv.replay, "inventory", lambda *_: pytest.fail("unexpected worker setup"))
    result = tmp_path / "result.json"
    assert kv.precheck(project, tmp_path, result, continue_on_coverage=True) == 2
    raw = json.loads((tmp_path / "kv-observations.json").read_bytes())
    assert (raw["S2"], raw["dispatch"]) == ("INCONCLUSIVE", "stop")
    assert "S0" not in raw and not result.exists()


def test_runner_receiver_cannot_be_rebound(trees):
    source, project = trees
    edit(project, "scheduler", "return req.all_token_ids.copy()",
         "req = self.connector\n        return req.all_token_ids.copy()")
    with pytest.raises(admission.MissingEvidence, match="runner bindings"):
        kv.admit(source, project)


@pytest.mark.parametrize("reason", ["missing runner rows", "missing computed count",
                                    "stage_timeout", "untriggered", "missing block evidence"])
@pytest.mark.parametrize("enabled", [False, True])
def test_dispatch_requires_verified_coverage_gap(tmp_path, monkeypatch, reason, enabled):
    cases = [{"id": key, "trigger": "order"} for key in ("serial", "pressure")]
    rows = [dict(case=case["id"], drained=True, coverage=["order"], verdict="PASS",
                 trace=[{"outputs": {"A": [1]}}]) for case in cases]
    if reason == "untriggered":
        rows[0].update(verdict="INCONCLUSIVE", coverage=[], reason="trigger not exercised")
    else:
        rows[-1] = dict(case="pressure", verdict="INCONCLUSIVE", reason=reason)
    monkeypatch.setattr(kv, "evaluate", lambda *_: kv.assess(cases, rows))
    result = tmp_path / "result.json"
    proceed = enabled and reason != "missing block evidence"
    assert kv.precheck(tmp_path, tmp_path, result, continue_on_coverage=enabled) == (
        0 if proceed else 2
    )
    raw = json.loads((tmp_path / "kv-observations.json").read_bytes())
    assert raw["S2"] == "INCONCLUSIVE"
    assert raw["dispatch"] == ("continue" if proceed else "stop")
    if proceed:
        assert json.loads(result.read_text()) == dict(
            status="completed", screening="INCONCLUSIVE", dispatch="continue",
            reason="insufficient_coverage" if reason.startswith("missing") else reason,
        )
    else:
        assert not result.exists()


@pytest.mark.parametrize("mapping,gap,reason", [
    ("alias", "rows", "block_alias"),
    ("alias", "computed", "block_alias"),
    ("alias", "rows,computed", "block_alias"),
    ("distinct", "rows,computed", "unverified write extent"),
    ("distinct", "rows", "insufficient_coverage"),
    ("distinct", "computed", "insufficient_coverage"),
])
def test_managed_gap_checks_logical_ownership(tmp_path, campaign, mapping, gap, reason):
    protocol = tmp_path / "protocol"
    for name in ("host_kv", "kv_scope", "kv_precheck", "pressure", "replay", "task"):
        shutil.copy(task.HERE / f"{name}.py", protocol)
    shutil.copy(Path(__file__).parents[1] / "fixtures/stream_pool/host_ownership.py", protocol)
    config = settings()
    config["commands"]["precheck"] = [
        "{python}", "-I", "-B", "{protocol}/host_ownership.py", "{candidate}", "{baseline}",
        "{result}", mapping, gap, "--continue-on-coverage",
    ]
    campaign["config"].write_text(json.dumps(config))
    begin(campaign)
    proceed = reason == "insufficient_coverage"
    pending = reason == "unverified write extent"
    result = submit(campaign, version="candidate", a=82, expected=2 if pending else 0)
    attempt = result["latest_observation"]
    directory = campaign["root"] / attempt["path"]
    evidence = json.loads((directory / "execution/precheck/kv-observations.json").read_bytes())
    assert evidence["reason"] == reason
    assert evidence["S2"] == ("FAIL" if mapping == "alias" else "INCONCLUSIVE")
    assert result["allocated_rounds"] == 1 and result["completed_rounds"] == int(not pending)
    assert attempt["assessment"]["verdict"] == ("PASS" if proceed else evidence["S2"])
    assert (directory / "coverage-dispatch.json").exists() == proceed
    assert (directory / "service/owner.json").exists() == proceed
    assert (attempt["execution"]["measurements"] is not None) == proceed


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    root = tmp_path_factory.mktemp("multi") / "task"
    profile = task.load(task.HERE / "profile.json")
    prepare_kv.prepare(root, Path(INPUTS) / "vllm.tar.gz", profile["revision"], multi=True)
    return root


@pytest.mark.skipif(not INPUTS, reason="opt-in isolated vLLM CPU environment")
@pytest.mark.parametrize("fault", [
    None, "block_alias", "shared_prefix_write", "active_block_reclaimed", "resume_mapping",
    "stage_timeout",
])
def test_real_host_project(tmp_path, prepared, fault):
    project = shutil.copytree(prepared / "project", tmp_path / "candidate")
    optimize(project)
    inject(project, fault)
    result = tmp_path / "result.json"
    args = [sys.executable, "-I", "-B", prepared / "protocol/host_kv.py", project, INPUTS, result]
    if fault == "stage_timeout":
        args += ["--seconds", "1"]
    run = subprocess.run([*args, "--continue-on-coverage"], timeout=600)
    raw = json.loads((tmp_path / "kv-observations.json").read_text())
    assert run.returncode == 0, raw["reason"]
    assert raw["S0"]["changed"] == sorted(kv.SCOPE)
    for role in ("reference", "candidate"):
        audit = raw[role]["audit"]
        assert audit["complete"] and audit["unchanged"] and audit["returncode"] == 0
        assert audit["events"] == dict(devices=0, leases=0, session_writes=0)
    receipt = json.loads(result.read_text())
    assert raw["reason"] == (fault or "all host KV checks observed")
    if fault == "stage_timeout":
        assert receipt == dict(status="completed", screening="INCONCLUSIVE",
                               dispatch="continue", reason=fault)
    else:
        assert raw["S2"] == ("PASS" if fault is None else "FAIL")
        assert receipt == dict(status="completed", passed=fault is None)
    if fault is None:
        for role in ("reference", "candidate"):
            rows = raw[role]["observations"]["cases"]
            assert [row["case"] for row in rows] == [
                "chunk", "release", "shared", "serial", "pressure",
            ]
            assert "resume" in rows[-1]["coverage"]
            assert rows[-2]["trace"][-1]["outputs"] == rows[-1]["trace"][-1]["outputs"]
