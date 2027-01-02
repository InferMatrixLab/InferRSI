import gzip
import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

from inferrsi.harness import manager
from inferrsi.harness.evaluator import _l1_gate, _s0_worker, _s2_policy, _screening
from inferrsi.harness.evaluator.project_replay import replay_project_attempt_evidence
from inferrsi.harness.evaluator.screening_replay import (
    replay_multistage_project_attempt_evidence as replay_project,
)
from inferrsi.harness.evaluator.screening_replay import replay_screening_attempt_evidence as replay
from inferrsi.harness.manager.stream_pool.settlement import (
    collect_settlement,
    multistage_candidates,
)
from tests.harness.test_l1_pre_check import _inspect_handoff
from tests.harness.test_screening_replay import _make_harness


def test_static_worker_does_not_load_replay_or_device_probes():
    subprocess.run([sys.executable, "-B", "-c", """
import sys
from inferrsi.harness.evaluator import _static_check
for module in ("screening_replay", "_token_check", "_device_probes"):
    assert f"inferrsi.harness.evaluator.{module}" not in sys.modules
"""], check=True)


def admit(tmp_path, paths, *, mode="device", edit=None, **policy):
    handoff, baseline, candidate, version = _inspect_handoff(
        tmp_path, {p: "x = 1\n" for p in paths}, {p: "x = 2\n" for p in paths},
    )
    _s0_worker._extend(tmp_path / "scan.git", handoff, {"version": 1, "allow": []})
    if edit:
        edit(handoff)
    return _screening.admit(
        {"level": "multistage", "s2": mode, **policy}, handoff, attempt_id="att-1",
        baseline_id=baseline, snapshot_id=candidate, workload_id="wl-1", rules_version=version,
        now=10.0, deadline=9999999999.0,
    )


@pytest.mark.parametrize("path, probes", [
    ("kernels/op.py", ["L1_A"]), ("vllm/v1/worker/runner.py", ["L1_B"]),
])
def test_multistage_mixed_route(tmp_path, path, probes):
    result = admit(tmp_path, ["scheduler/policy.py", path])
    assert result["action"] == "run_probes"
    assert result["l1_plan"]["required_probes"] == probes
    assert result["l1_plan"]["task_files"] == ["scheduler/policy.py"]
    assert "L0_offline_sim" in result["l1_plan"]["downstream_todos"]


def test_s2_mixed_route_keeps_supported_checks(tmp_path):
    op, layer = "kernels/op.py", "vllm/v1/worker/runner.py"
    policy = _s2_policy.freeze()
    policy["checks"]["L1_B"] = "required"
    plan = admit(tmp_path, [op, layer], s2_policy=policy)["l1_plan"]
    assert plan["host_files"] == [op, layer] and plan["task_files"] == [op]
    assert plan["base_probes"] == plan["required_probes"] == ["L1_B"]
    proof = {"host": "passed", "device_executed": True, "status": "completed",
             "executed_probes": ["L1_B"], "probe_results": {"L1_B": {"status": "passed"}}}

    def verdict(**changes):
        result = _screening.evaluate(plan, {**proof, **changes}, candidate_files={op, layer})
        return result["verdict"]

    assert _s2_policy.unperformed(plan["s2_policy"], {"evidence": proof}) == [
        {"rule_version": "s2-capability-v2", "check": "L1_A",
         "status": "not_performed", "reason": "no_adapter"},
    ]
    assert verdict() == "PASS"
    assert verdict(host=None) == "INCONCLUSIVE"
    assert verdict(device_executed=False) == "INCONCLUSIVE"
    assert verdict(status="timeout") == "timeout"
    assert verdict(precision_ok=False) == "FAIL"

    started = {"device_executed": True, "workloads": {"L1_B": {"cases": []}}}
    missing = _s2_policy.unperformed(plan["s2_policy"], {"evidence": started})
    assert missing[1]["check"] == "L1_B" and missing[1]["reason"] == "missing_required_evidence"


def test_s2_refuses_specialized_probe_without_frozen_device_capability(tmp_path):
    """Mixed routes must stop before measurement when no adapter can run the probe."""
    policy = _s2_policy.freeze()

    def suggest(handoff):
        handoff["suggested_checks"].append("immediate_stream_consumer")
        handoff["warn_count"] = 1
        handoff["findings"] = [{
            "severity": "WARN", "rule_id": "PY_STREAM_MISSING_JOIN",
            "file": "scheduler/policy.py",
        }]

    result = admit(
        tmp_path, ["kernels/op.py", "scheduler/policy.py", "models/layer.py"],
        edit=suggest, s2_policy=policy,
    )
    assert result["action"] == "settle"
    assert result["verdict"] == "INCONCLUSIVE"
    assert result["private_reason"] == "missing_s2_device"
    assert result["allow_downstream"] is False
    assert result["device_executed"] is False
    assert result["missing_probes"] == ["multistream_fork_join"]
    assert result["l1_plan"]["required_probes"] == ["multistream_fork_join"]


def test_s2_legacy_policy_remains_replayable():
    policy = _s2_policy.freeze()
    policy["rule_version"] = "s2-capability-v1"
    attempt = _s2_policy.for_attempt(policy, ["L1_A"])
    assert attempt["rule_version"] == "s2-capability-v1"


@pytest.mark.parametrize("source", ["kernels/op.py", "scheduler/policy.py", None])
@pytest.mark.parametrize("active", [False, True])
def test_s2_only_skips_probes_bound_to_a_frozen_gap(tmp_path, source, active):
    op, scheduler, layer = "kernels/op.py", "scheduler/policy.py", "models/layer.py"
    policy = _s2_policy.freeze()
    paths = [op, scheduler]
    if active:
        paths.append(layer)
        policy["checks"]["L1_B"] = "required"

    def warn(handoff):
        handoff["suggested_checks"].append("cache_content")
        if source:
            handoff["warn_count"] = 1
            handoff["findings"] = [
                {"severity": "WARN", "rule_id": "PY_HOTPATH_MEMOIZATION", "file": source}
            ]

    plan = admit(tmp_path, paths, edit=warn, s2_policy=policy)["l1_plan"]
    probe = "cache_content_aliasing"
    assert (probe in plan["required_probes"]) == (source != op)
    retained = [f["file"] for f in plan["finding_probe_map"]]
    assert retained == ([scheduler] if source == scheduler else [])
    proof = {"host": "passed", "device_executed": active, "status": "completed",
             "executed_probes": ["L1_B"] if active else [],
             "probe_results": {"L1_B": {"status": "passed"}} if active else {}}
    result = _screening.evaluate(plan, proof, candidate_files=set(paths))
    expected = "task_checks_pending" if source == op else "incomplete_probe_coverage"
    assert result["basis"] == expected
    records = _s2_policy.unperformed(plan["s2_policy"], {"evidence": proof})
    assert records[-1] == {"rule_version": "s2-capability-v2", "check": probe,
                           "status": "not_performed",
                           "reason": "no_adapter" if source == op else "missing_required_evidence"}


@pytest.mark.parametrize("case", [
    "kernel", "graph", "both", "shared_file", "partial", "unknown", "unmapped", "unfrozen", "bad",
])
def test_s2_specialized_probe_scope(tmp_path, case):
    op, layer = "kernels/op.py", "models/layer.py"
    paths = {"kernel": [op], "graph": [layer]}.get(case, [op, layer])
    policy = _s2_policy.freeze()
    if case in ("partial", "unknown"):
        policy["checks"]["L1_B"] = "required" if case == "partial" else "applicability_unknown"
    if case == "unfrozen":
        policy.pop("workload_probes")
    if case == "bad":
        policy["workload_probes"] = "multistream_fork_join"

    def suggest(handoff):
        handoff["suggested_checks"].append("immediate_stream_consumer")
        if case == "shared_file":
            handoff["route"]["file_buckets"][op] = handoff["route"]["matched_buckets"]
            handoff["warn_count"] = 1
            handoff["findings"] = [
                {"severity": "WARN", "rule_id": "PY_STREAM_MISSING_JOIN", "file": op}
            ]
        if case == "unmapped":
            handoff["suggested_checks"].append("unknown_check")

    plan = admit(tmp_path, paths, edit=suggest, s2_policy=policy)["l1_plan"]
    result = _screening.evaluate(plan, {"host": "passed", "status": "completed",
                                        "device_executed": False}, candidate_files=set(paths))
    skipped = case not in ("partial", "unknown", "unfrozen", "bad")
    assert ("multistream_fork_join" not in plan["required_probes"]) == skipped
    assert (result["verdict"] == "PASS") == (skipped and case != "unmapped")


@pytest.mark.parametrize("missing", [
    "file_buckets", "candidate_files", "changed_files", "roles", "device",
])
def test_s2_incomplete_route_settles_without_dispatch(tmp_path, missing):
    policy = _s2_policy.freeze()
    policy["checks"]["L1_B"] = "required"

    def omit(handoff):
        if missing == "file_buckets":
            del handoff["route"][missing]
        elif missing in ("candidate_files", "changed_files"):
            del handoff[missing]
        elif missing == "roles":
            handoff["route"]["file_buckets"]["kernels/op.py"] = []

    result = admit(tmp_path, ["kernels/op.py", "models/layer.py"], edit=omit, s2_policy=policy,
                   mode="task" if missing == "device" else "device")
    assert result["action"] == "settle" and result["verdict"] == "INCONCLUSIVE"
    assert not result["allow_downstream"]


def test_only_the_frozen_policy_can_release_a_device_check(tmp_path):
    def forge(handoff):
        handoff["s2_policy"] = _s2_policy.freeze()

    policy = _s2_policy.freeze()
    policy["checks"]["L1_A"] = "required"
    result = admit(tmp_path, ["kernels/op.py"], edit=forge, s2_policy=policy)
    assert result["l1_plan"]["required_probes"] == ["L1_A"]
    with pytest.raises(ValueError, match="Unsupported S2"):
        _s2_policy.for_attempt({**policy, "rule_version": "unknown"}, ["L1_A"])


@pytest.mark.parametrize("conditions, reason", [
    ({"effective_config": {"model_type": "qwen3"}}, "unsupported_model"),
    ({"model": "Qwen/Qwen3-8B"}, "unsupported_model"),
    ({"precision": "W4A8"}, "unsupported_quantization"),
    ({"effective_config": {"quantization": "w8a8"}}, "unsupported_quantization"),
    ({"topology": {"parallelism": {"tp": 2}}}, "unsupported_topology"),
    ({"effective_config": {"data_parallel_size": 2}}, "unsupported_topology"),
    ({"effective_config": {"hardware_profile": {"devices": 2}}}, "unsupported_topology"),
    ({"effective_config": {"enable_expert_parallel": True}}, "unsupported_topology"),
    ({"effective_config": {"enable_expert_parallel": "false"}}, "applicability_unknown"),
    ({"effective_config": {"tensor_parallel_size": 0}}, "applicability_unknown"),
    ({"topology": "one-cpu-process"}, "required"),
])
def test_s2_uses_frozen_deployment_for_device_coverage(conditions, reason):
    adapter = {"schema_version": 1, "model": "qwen2", "graph_required": False,
               "entries": {"L1_A": "kernels/op.py", "L1_B": "models/layer.py"}}
    policy = _s2_policy.freeze({"conditions": conditions}, adapter, ["L1_A", "L1_B"])
    assert policy["rule_version"] == "s2-capability-v2"
    assert policy["checks"] == {"L1_A": reason, "L1_B": reason}
    assert "multistream_fork_join" in policy["workload_probes"]


def test_sequential_multistage_rejects_async_before_admission(tmp_path):
    campaign = _make_harness(tmp_path, sequential=True)
    campaign.start(multistage=True)
    campaign.run(manager.BaselineSession)
    campaign.diagnose()
    state = campaign.root / "state.json"
    before = state.read_bytes()
    with pytest.raises(ValueError, match="--async requires"):
        campaign.submit("Change schedule", async_round=True)
    assert state.read_bytes() == before


def test_cold_operator_uses_only_native_check(tmp_path):
    result = admit(tmp_path, ["hotspot.cpp"], mode="cold_operator")
    assert result["action"] == "settle" and result["allow_downstream"]
    assert result["l1_plan"]["matched_buckets"] == ["R1_kernel"]
    assert not result["device_executed"]


@pytest.mark.parametrize("path, skipped", [
    ("kernels/op.py", {"L1_A": "no_adapter"}), ("scheduler/policy.py", {}),
])
def test_sequential_screen_once_replay_and_settle(tmp_path, path, skipped):
    c = _make_harness(tmp_path, sequential=True)
    c.start(multistage=True)
    c.run(manager.BaselineSession)
    c.diagnose()
    c.write(path, "def kernel(x):\n    return x + 1\n")
    c.submit("Try changing a single operation")
    record = c.latest_attempt()
    state = json.loads((c.root / "state.json").read_bytes())
    assert record["execution"] and record["pre_check"]["verdict"] == "PASS"
    assert record["assessment"]["verdict"] == "PASS"
    assert record["pre_check"]["candidate_pre_check"] == "multistage"
    assert not list(c.root.rglob("pre_check_report.json"))
    assert state["accepted_attempt_ids"] == [record["attempt_id"]]
    proof, = (c.root / ".private").glob("l1-device-*/result.json")
    evidence = json.loads(proof.read_bytes())["evidence"]
    assert evidence["host"] == "passed" and not evidence["device_executed"]
    assert not (proof.parent / "started.json").exists()
    recovered = replay(c.root, record["path"])
    assert recovered["status"] == "verified", recovered
    assert recovered["public_report"] is None and recovered["verdict"] == "PASS"
    assert recovered["device_checks"] == [
        {"rule_version": "s2-capability-v2", "check": key, "status": "not_performed",
         "reason": skipped.get(key, "not_applicable")} for key in ("L1_A", "L1_B")
    ]
    assert replay_project(c.root, record["path"])["status"] == "verified"
    assert replay_project_attempt_evidence(c.root, record["path"])["status"] == "refused"
    original = proof.read_bytes()
    measurement = json.loads(original)
    del measurement["evidence"]["host"]
    proof.write_text(json.dumps(measurement))
    assert replay(c.root, record["path"])["status"] == "refused"
    proof.write_bytes(original)
    (c.root / record["path"] / "pre_check_report.json").write_text('{"passed":true}')
    assert replay(c.root, record["path"])["status"] == "refused"
    assert replay_project(c.root, record["path"])["status"] == "refused"


@pytest.mark.parametrize("legacy", [False, True])
def test_service_missing_adapter_follows_frozen_policy(tmp_path, capsys, monkeypatch, legacy):
    from inferrsi.harness.manager import _session
    from tests.fixtures.service_reuse import begin, call
    from tests.harness.test_screening_replay import _make_service_campaign

    if legacy:
        configure = _session.configuration

        def old_configuration(*args, **kwargs):
            config = configure(*args, **kwargs)
            config.pop("s2_policy", None)
            return config

        monkeypatch.setattr(_session, "configuration", old_configuration)
    campaign = _make_service_campaign(tmp_path, capsys, "svc", multistage=True)
    config = json.loads(campaign["config"].read_bytes())
    config["conditions"]["effective_config"].update(tensor_parallel_size=8, quantization="w4a8")
    campaign["config"].write_text(json.dumps(config))
    begin(campaign)
    root = campaign["root"]
    before = json.loads((root / "state.json").read_bytes())
    (campaign["repo"] / "models/layer.py").write_text(
        "def move(x):\n    return x.to('npu', non_blocking=True)\n"
        "CONFIG = {'version': 'candidate', 'a': 60, 'b': 60, 'quality': 1}\n"
    )
    result = call(campaign, "round", "--candidate", campaign["repo"], "--hypothesis",
                  "Try changing one layer", expected=2 if legacy else 0)
    after = json.loads((root / "state.json").read_bytes())
    projected = list(multistage_candidates(root, collect_settlement(root)))
    if not legacy:
        assert [row["attempt_id"] for row in projected] == [after["attempts"][-1]["attempt_id"]]
        assert result["completed_rounds"] == result["allocated_rounds"] == 1
        attempt = after["attempts"][-1]
        assert attempt["selected"] and attempt["assessment"]["verdict"] == "PASS"
        assert [s["id"] for s in attempt["execution"]["steps"]].count("precheck") == 1
        checked = replay(root, attempt["path"])
        assert checked["status"] == "verified" and not checked["device_executed"]
        assert checked["device_checks"][1]["reason"] == "no_adapter"
        assert checked["device_checks"][2] == {
            "rule_version": "s2-capability-v2", "check": "multistream_fork_join",
            "status": "not_performed", "reason": "no_adapter",
        }
        settlement = root / ".private" / f"precheck-settlement-{attempt['attempt_id']}.json"
        facts = json.loads(settlement.read_bytes())
        facts["device_checks"][1]["passed"] = True
        settlement.write_text(json.dumps(facts))
        assert replay(root, attempt["path"])["status"] == "refused"
        assert not list(multistage_candidates(root, collect_settlement(root)))
        return
    assert not projected
    assert result["completed_rounds"] == 0 and result["allocated_rounds"] == 1
    assert after["comparison_parent"] == before["comparison_parent"]
    assert after["best"] == before["best"]
    attempt = after["attempts"][-1]
    assert attempt["assessment"]["reason"] == "incomplete_screening"
    assert [step["id"] for step in attempt["execution"]["steps"]].count("service") == 1
    assert replay(root, attempt["path"])["status"] == "verified"
    retry = call(campaign, "round", "--candidate", campaign["repo"],
                 "--hypothesis", "Retry after checking the setup", "--retry-of",
                 attempt["attempt_id"], "--repair-reason", "Checked the adapter", expected=2)
    assert retry["completed_rounds"] == 0 and retry["allocated_rounds"] == 1
    retried = json.loads((root / "state.json").read_bytes())["attempts"][-1]
    assert retried["round_number"] == attempt["round_number"]
    assert retried["attempt_id"] != attempt["attempt_id"]
    for row in (attempt, retried):
        assert (root / ".private" / f"precheck-l0-{row['attempt_id']}.json").is_file()


@pytest.mark.parametrize("complete", [False, True])
def test_service_mixed_checks_require_bound_quality_receipt(tmp_path, capsys, complete):
    from tests.fixtures.service_reuse import begin, call
    from tests.harness.test_screening_replay import _make_service_campaign

    campaign = _make_service_campaign(tmp_path, capsys, "svc", multistage=True)
    repo = campaign["repo"]
    (repo / "scheduler/loader").mkdir(parents=True)
    paths = [repo / "scheduler/policy.py", repo / "scheduler/loader/weights.py"]
    for path in paths:
        path.write_text("value = 1\n")
    subprocess.run(["git", "add", "scheduler"], cwd=repo, check=True)
    subprocess.run(["git", "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
                    "-c", "commit.gpgsign=false", "commit", "-qm", "Add scheduler and loader"],
                   cwd=repo, check=True)
    checks = {"L0_offline_sim": True, "cold_load_acceptance": True}
    if complete:
        checks["cold_load_allocation_recovery"] = True
    protocol = repo.parent / "protocol/protocol.py"
    protocol.write_text(protocol.read_text().replace(
        "def write(path, data):",
        "if 'value = 2' in (candidate / 'scheduler/policy.py').read_text():\n"
        "    config.update(a=60, b=60)\n"
        "def write(path, data):\n"
        f"    if phase == 'quality': data['screening_checks'] = {checks!r}",
    ))
    campaign["start"].extend(["--include", "scheduler"])
    begin(campaign)
    for path in paths:
        path.write_text("value = 2\n")
    with (repo / "models/layer.py").open("a") as layer:
        layer.write("value = 2\n")
    call(campaign, "round", "--candidate", repo, "--hypothesis", "Optimize loading and scheduling",
         expected=0 if complete else 2)
    root = campaign["root"]
    record = json.loads((root / "state.json").read_bytes())["attempts"][-1]
    assert record["assessment"]["verdict"] == ("PASS" if complete else "INCONCLUSIVE")
    assert record["selected"] is complete
    verified = replay(root, record["path"])
    assert verified["status"] == "verified" and verified["basis"] == "task_checks_pending"
    assert verified["device_checks"][1]["reason"] == "no_adapter"
    index = collect_settlement(root)
    assert bool(list(multistage_candidates(root, index))) is complete
    if complete:
        path = root / record["path"] / "execution/quality/result.json"
        quality = json.loads(path.read_bytes())
        quality["binding"]["attempt_id"] = "another-attempt"
        path.write_text(json.dumps(quality))
        assert replay(root, record["path"])["status"] == "refused"
        assert not list(multistage_candidates(root, index))


@pytest.mark.parametrize("deployment, metadata, reason", [
    ({"tensor_parallel_size": 8}, {}, "unsupported_topology"),
    ({"quantization": "w4a8"}, {}, "unsupported_quantization"),
    ({"quantization": "w8a8", "tensor_parallel_size": 8}, {}, "unsupported_quantization"),
    ({"model_type": "qwen3"}, {}, "unsupported_model"),
    ({}, {"model": "qwen3"}, "unsupported_model"),
    ({}, {"model": "qwen3", "schema_version": 99}, "applicability_unknown"),
    ({}, {"model": "qwen3", "graph_required": None}, "applicability_unknown"),
    ({}, {"model": "qwen3", "entries": None}, "applicability_unknown"),
    ({"tensor_parallel_size": 0}, {"model": "qwen3"}, "applicability_unknown"),
    ({}, {}, None),
])
def test_s2_requests_device_only_for_matching_deployment(
    tmp_path, capsys, deployment, metadata, reason,
):
    from tests.fixtures.service_reuse import begin, call
    from tests.harness.test_screening_replay import _make_manifest, _make_service_campaign

    campaign = _make_service_campaign(tmp_path, capsys, "svc", multistage=True)
    config = json.loads(campaign["config"].read_bytes())
    config["conditions"]["model"] = "Qwen/Qwen2-7B"
    config["conditions"]["effective_config"].update(deployment)
    campaign["config"].write_text(json.dumps(config))
    manifest = _make_manifest(tmp_path)
    adapter = {"model": "qwen2", "schema_version": 1, "graph_required": False,
               "entries": {"L1_B": "models/layer.py"}, **metadata}
    manifest.with_name("inputs.json").write_text(json.dumps(
        {key: value for key, value in adapter.items() if value is not None}
    ))
    marker = tmp_path / "scheduled"
    spec = json.loads(manifest.read_bytes())
    spec["scheduler_prefix"] = [
        sys.executable, "-c", "import pathlib,sys; pathlib.Path(sys.argv[1]).touch(); sys.exit(1)",
        str(marker),
    ]
    manifest.write_text(json.dumps(spec))
    campaign["start"].extend(["--l1-probe-manifest", str(manifest)])
    begin(campaign)
    (campaign["repo"] / "models/layer.py").write_text(
        "from functools import lru_cache\n@lru_cache()\ndef build(x):\n    return x + 1\n"
        "CONFIG = {'version': 'candidate', 'a': 60, 'b': 60, 'quality': 1}\n"
    )
    eligible = reason not in (None, "applicability_unknown")
    result = call(campaign, "round", "--candidate", campaign["repo"], "--hypothesis",
                  "Verify the registered device scope", expected=0 if eligible else 2)
    attempt = result["latest_observation"]
    assert marker.exists() is (reason is None)
    root = campaign["root"]
    assert bool(list(multistage_candidates(root, collect_settlement(root)))) is eligible
    assert attempt["assessment"]["verdict"] == ("PASS" if eligible else "INCONCLUSIVE")
    assert attempt["selected"] is eligible
    if not eligible:
        assert attempt["execution"]["assessment"]["verdict"] == "PASS"
    checked = replay(campaign["root"], attempt["path"])
    assert checked["status"] == "verified"
    assert checked["device_checks"][1] == {
        "rule_version": "s2-capability-v2", "check": "L1_B", "status": "not_performed",
        "reason": reason or "missing_required_evidence",
    }
    assert checked["device_checks"][2] == {
        "rule_version": "s2-capability-v2", "check": "cache_content_aliasing",
        "status": "not_performed", "reason": reason if eligible else "missing_required_evidence",
    }


def test_service_s2_manifest_and_frozen_precheck_both_required(tmp_path, capsys, monkeypatch):
    from tests.fixtures.service_reuse import begin, call
    from tests.harness.test_screening_replay import (
        _install_device_probe_dispatch,
        _make_manifest,
        _make_service_campaign,
    )

    campaign = _make_service_campaign(tmp_path, capsys, "svc", multistage=True)
    config = json.loads(campaign["config"].read_bytes())
    config["conditions"]["model"] = "qwen2"
    campaign["config"].write_text(json.dumps(config))
    manifest = _make_manifest(tmp_path)
    manifest.with_name("inputs.json").write_text(json.dumps({
        "model": "qwen2", "schema_version": 1, "graph_required": False,
        "entries": {"L1_B": "models/layer.py"},
    }))
    campaign["start"].extend(["--l1-probe-manifest", str(manifest)])
    begin(campaign)
    _install_device_probe_dispatch(monkeypatch, {
        "stage": "S2", "status": "completed", "device_executed": True, "host": "passed",
        "executed_probes": ["L1_B"], "probe_results": {"L1_B": {"status": "passed"}},
    })
    for rejected in (False, True):
        config = {"version": "candidate", "a": 60, "b": 60, "quality": 1,
                  "functional_failure": rejected}
        (campaign["repo"] / "models/layer.py").write_text(f"CONFIG = {config!r}\n")
        call(campaign, "round", "--candidate", campaign["repo"], "--hypothesis",
             "Change a model layer and verify the task independently")
        root = campaign["root"]
        attempt = json.loads((root / "state.json").read_bytes())["attempts"][-1]
        assert attempt["pre_check"]["verdict"] == "PASS"
        assert attempt["assessment"]["verdict"] == ("FAIL" if rejected else "PASS")
        assert attempt["selected"] is not rejected
        assert [s["id"] for s in attempt["execution"]["steps"]].count("precheck") == 1
        checked = replay(root, attempt["path"])
        assert checked["status"] == "verified" and checked["device_executed"]


@pytest.mark.parametrize("fault", [
    "none", "center", "domain", "trace", "compact", "mixed_complete", "mixed_gap", "precision",
])
def test_s2_checks_frozen_assets_online_and_in_replay(tmp_path, monkeypatch, fault):
    from tests.harness.test_screening_replay import _install_device_probe_dispatch, _make_manifest
    from tests.harness.test_token_check import PROFILE, corpus, run

    c = _make_harness(tmp_path, sequential=True)
    manifest = _make_manifest(c.base)
    profile = dict(PROFILE, centers=[30]) if fault == "center" else PROFILE
    adapter = {"config": {"hidden_size": 64}, "token_check": profile,
               "model": "qwen2", "schema_version": 1, "graph_required": False,
               "entries": {"L1_A": "kernels/op.py"},
               "expected_kernels": {"L1_A": ["norm"]}}
    data = corpus()
    if fault == "domain":
        for row in data["real"] + data["non_aligned"]:
            row["dtype"] = "float32"
    spec = json.loads(manifest.read_bytes())
    spec["assets"]["op_shape_corpus"] = "rows.json"
    manifest.write_text(json.dumps(spec))
    manifest.with_name("inputs.json").write_text(json.dumps(adapter))
    manifest.with_name("rows.json").write_text(json.dumps(data))
    if fault.startswith("mixed_"):
        script = c.base / "protocol/evaluate.py"
        script.write_text(script.read_text().replace(
            "'correct': True", "'correct': True, 'screening_checks': {'L0_offline_sim': True}",
        ))
    c.start(multistage=True, l1_probe_manifest=manifest)
    c.run(manager.BaselineSession)
    c.diagnose()
    source = "def kernel(x):\n    return x + 1\n"
    if fault == "precision":
        source += "quantization = choose()\n"
    c.write("kernels/op.py", source)
    _, proof = run(PROFILE, {38: 10, 39: 10, 40: 10})
    proof.update(stage="S2", trace_attribution_ok=True, host="passed")
    if fault.startswith("mixed_"):
        c.write("scheduler/policy.py", "def choose(n):\n    return n + 1\n")
    if fault not in ("trace", "mixed_gap"):
        proof["workloads"]["L1_A"]["cases"][0]["trace_path"] = "baseline"
    _install_device_probe_dispatch(monkeypatch, proof, force_details_split=fault == "compact")
    c.submit("Verify controls against the frozen operator corpus")
    record = c.latest_attempt()
    expected = "PASS" if fault in ("none", "compact") else "INCONCLUSIVE"
    assert record["execution"] and record["pre_check"]["verdict"] == expected
    verdict = "PASS" if fault == "mixed_complete" else expected
    assert record["assessment"]["verdict"] == verdict
    assert replay(c.root, record["path"])["verdict"] == expected
    assert replay_project(c.root, record["path"])["status"] == "verified"
    if fault == "precision":
        checked = replay(c.root, record["path"])
        assert checked["device_executed"] and checked["allow_downstream"]
        assert checked["l1_plan"]["required_probes"] == ["L1_A"]
        audit = c.root / ".private" / f"precheck-{record['attempt_id']}.json"
        assert json.loads(audit.read_bytes())["coverage_gaps"] == ["s0_precision_unresolved"]
        assert not json.loads((c.root / "state.json").read_bytes())["accepted_attempt_ids"]
    if fault == "trace":
        path = c.root / ".private" / f"precheck-{record['attempt_id']}.json"
        audit = json.loads(path.read_bytes())
        assert audit.pop("coverage_gaps") == ["unverified_execution_path"]
        path.write_text(json.dumps(audit))
        assert replay_project(c.root, record["path"])["status"] == "refused"


@pytest.mark.parametrize("bundle, reason", [
    ("model", "unsupported_model"), ("quantized", "unsupported_quantization"),
    ("partial", "no_adapter"), ("absent", "no_adapter"), ("corpus", None), ("malformed", None),
])
def test_unsupported_bundle_never_requests_a_device(tmp_path, bundle, reason):
    from tests.harness.test_screening_replay import _make_manifest

    c = _make_harness(tmp_path, sequential=True)
    manifest = _make_manifest(c.base)
    adapter = {"schema_version": 1, "model": "qwen2", "graph_required": False,
               "config": {"hidden_size": 64}, "entries": {"L1_A": "kernels/op.py"}}
    if bundle == "quantized":
        adapter["config"]["quantization_config"] = {"quant_method": "w8a8"}
    elif bundle == "partial":
        adapter["entries"] = {"L1_B": "models/layer.py"}
    elif bundle == "absent":
        spec = json.loads(manifest.read_bytes())
        del spec["assets"]["adapter"]
        manifest.write_text(json.dumps(spec))
    elif bundle == "malformed":
        adapter = {}
    elif bundle == "model":
        adapter["model"] = "qwen3"
    manifest.with_name("inputs.json").write_text(json.dumps(adapter))
    c.start(multistage=True, l1_probe_manifest=manifest)
    c.run(manager.BaselineSession)
    c.diagnose()
    c.write("kernels/op.py", "def kernel(x):\n    return x + 1\n")
    c.submit("Check unusable frozen inputs before requesting an allocation")
    attempt = c.latest_attempt()
    measurement, = (c.root / ".private").glob("l1-device-*/result.json")
    evidence = json.loads(measurement.read_bytes())["evidence"]
    assert not evidence["device_executed"] and evidence["queue_seconds"] == 0
    assert not (measurement.parent / "started.json").exists()
    checked = replay(c.root, attempt["path"])
    assert checked["status"] == "verified"
    assert checked["device_checks"][0]["reason"] == (reason or (
        "applicability_unknown" if bundle == "malformed" else "missing_required_evidence"
    ))
    if reason:
        assert evidence["host"] == "passed"
        assert attempt["assessment"]["verdict"] == "PASS"
    else:
        assert attempt["assessment"]["verdict"] == "INCONCLUSIVE"


def test_frozen_required_adapter_cannot_disappear_into_a_skip(tmp_path):
    from tests.harness.test_screening_replay import _make_manifest

    c = _make_harness(tmp_path, sequential=True)
    manifest = _make_manifest(c.base)
    manifest.with_name("inputs.json").write_text(json.dumps({
        "schema_version": 1, "model": "qwen2", "graph_required": False,
        "entries": {"L1_A": "kernels/op.py"},
    }))
    c.start(multistage=True, l1_probe_manifest=manifest)
    c.run(manager.BaselineSession)
    c.diagnose()
    c.write("kernels/op.py", "def kernel(x):\n    return x + 1\n")
    (c.root / ".private/l1-probes/assets/adapter").unlink()
    c.submit("Keep the original operator obligation after losing the adapter")
    record = c.latest_attempt()
    checked = replay(c.root, record["path"])
    assert checked["status"] == "verified" and checked["verdict"] == "INCONCLUSIVE"
    assert checked["basis"] == "input_changed" and not checked["allow_downstream"]
    assert checked["device_checks"][0]["reason"] == "missing_required_evidence"
    assert not list(c.root.glob(".private/l1-device-*/started.json"))


@pytest.mark.parametrize("omit", [None, "candidate", "route"])
def test_s2_rejects_invalid_python_scope_without_device_adapter(tmp_path, monkeypatch, omit):
    from inferrsi.harness.manager import _static_round

    c = _make_harness(tmp_path, sequential=True)
    c.start(multistage=True)
    c.run(manager.BaselineSession)
    c.diagnose()
    c.write("kernels/op.py", "return 42\n")
    c.write("kernels/other.py", "x = 1\n")
    if omit:
        scan = _static_round.scan_handoff

        def incomplete(*args, **kwargs):
            handoff = scan(*args, **kwargs)
            if omit == "candidate":
                handoff["candidate_files"].remove("kernels/op.py")
            else:
                del handoff["route"]["file_buckets"]["kernels/op.py"]
            return handoff

        monkeypatch.setattr(_static_round, "scan_handoff", incomplete)
    c.submit("Try an invalid module-level return")
    record = c.latest_attempt()
    assert record["execution"] is None and not record.get("selected")
    expected = "INCONCLUSIVE" if omit else "FAIL"
    assert record["pre_check"]["verdict"] == expected
    if omit:
        assert record["assessment"]["status"] == "not_started"
        assert not json.loads((c.root / "state.json").read_bytes())["accepted_attempt_ids"]
    else:
        assert record["assessment"]["verdict"] == "FAIL"
    checked = replay(c.root, record["path"])
    assert checked["status"] == "verified" and checked["verdict"] == expected
    assert checked["basis"] == ("untrusted_handoff" if omit else "s2_host")


@pytest.mark.parametrize("rename", [False, True])
def test_s2_allows_a_real_deletion_without_device_adapter(tmp_path, monkeypatch, rename):
    from inferrsi.harness.evaluator import screening_replay

    c = _make_harness(tmp_path, sequential=True)
    c.write("kernels/old.py", "x = 1\n")
    c.start(multistage=True)
    c.run(manager.BaselineSession)
    c.diagnose()
    old = c.repo / "kernels/old.py"
    if rename:
        old.rename(c.repo / "kernels/new.py")
    else:
        old.unlink()
    c.submit("Retire the old module path")
    record = c.latest_attempt()
    assert record["assessment"]["verdict"] == "PASS"
    checked = replay(c.root, record["path"])
    assert checked["status"] == "verified" and checked["basis"] == "s2_host"
    audit = c.root / ".private" / f"precheck-{record['attempt_id']}.json"
    plan = json.loads(audit.read_bytes())["l1_plan"]
    assert plan["host_files"] == (["kernels/new.py"] if rename else [])

    inventory = screening_replay._candidate_files_for
    monkeypatch.setattr(screening_replay, "_candidate_files_for",
                        lambda *a, **kw: inventory(*a, **kw) | {"kernels/old.py"})
    assert replay(c.root, record["path"])["reason"] == "invalid_l1_admission"


def test_static_block_still_rejects_before_execution(tmp_path):
    c = _make_harness(tmp_path, sequential=True)
    c.start(multistage=True)
    c.run(manager.BaselineSession)
    c.diagnose()
    c.write("kernels/op.py", "def kernel(:\n")
    c.submit("Invalid syntax")
    record = c.latest_attempt()
    assert record["execution"] is None and record["assessment"]["verdict"] == "FAIL"
    assert replay(c.root, record["path"])["verdict"] == "FAIL"
    assert replay_project(c.root, record["path"])["verdict"] == "FAIL"


def test_completed_scan_with_coverage_gap_does_not_wait_out_cutoff(tmp_path, monkeypatch):
    from inferrsi.harness.manager import _state, _static_round

    c = _make_harness(tmp_path, sequential=True)
    c.start(multistage=True)
    c.run(manager.BaselineSession)
    c.diagnose()
    c.write("scheduler/policy.py", "def choose(x):\n    return x + 1\n")
    scan = _static_round.scan_handoff

    def partial(*args, **kwargs):
        result = scan(*args, **kwargs)
        return {**result, "raw_status": "INCOMPLETE", "passed": False,
                "coverage_errors": ["incomplete static coverage"]}

    monkeypatch.setattr(_static_round, "scan_handoff", partial)
    monkeypatch.setattr(_state, "_wait_for_l1_static_deadline",
                        lambda *_: pytest.fail("scanner already finished"))
    c.submit("Check incomplete scan")
    attempt = c.latest_attempt()
    assert attempt["execution"] and attempt["assessment"]["verdict"] == "INCONCLUSIVE"
    assert replay(c.root, attempt["path"])["basis"] == "s0_coverage"


@pytest.mark.parametrize("provide", ["none", "partial", "all"])
def test_mixed_task_needs_frozen_quality_checks_before_selection(tmp_path, provide):
    c = _make_harness(tmp_path, sequential=True)
    (c.repo / "scheduler/loader").mkdir()
    c.write("scheduler/loader/weights.py", "def load():\n    return 1\n")
    checks = {}
    if provide != "none":
        checks.update(L0_offline_sim=True, cold_load_acceptance=True)
    if provide == "all":
        checks["cold_load_allocation_recovery"] = True
    script = c.base / "protocol/evaluate.py"
    script.write_text(script.read_text().replace(
        "'correct': True", f"'correct': True, 'screening_checks': {checks!r}",
    ))
    c.start(multistage=True)
    c.run(manager.BaselineSession)
    c.diagnose()
    c.write("scheduler/loader/weights.py", "def load():\n    return 2\n")
    c.write("scheduler/policy.py", "def choose(n):\n    return n + 1\n")
    c.submit("Change loader and scheduler together")
    record = c.latest_attempt()
    assert record["pre_check"]["verdict"] == "INCONCLUSIVE"
    assert [step["id"] for step in record["execution"]["steps"]] == [
        "quality-candidate", "measurement-001-candidate",
    ]
    assert record["assessment"]["verdict"] == ("PASS" if provide == "all" else "INCONCLUSIVE")
    state = json.loads((c.root / "state.json").read_bytes())
    assert bool(state["accepted_attempt_ids"]) == (provide == "all")
    assert replay(c.root, record["path"])["status"] == "verified"
    assert replay_project(c.root, record["path"])["status"] == "verified"


@pytest.mark.parametrize("verified", [True, False])
def test_recover_s0_exit_requires_durable_cleanup(tmp_path, monkeypatch, verified):
    from inferrsi.harness.manager import _static_round as sr

    c = _make_harness(tmp_path, sequential=True)
    c.start(multistage=True, static_check_timeout_seconds=0.75)
    c.run(manager.BaselineSession)
    c.diagnose()
    c.write("kernels/op.py", "def kernel(x):\n    return x+1\n")
    original = sr.persist_l0_handoff

    def interrupt(*args):
        assert original(*args) is verified
        raise InterruptedError("Stopped before reacquiring session lock")

    with monkeypatch.context() as patch:
        patch.setattr(sr, "persist_l0_handoff", interrupt)
        patch.setattr(sr._git_worker, "run", lambda *a, **kw: {
            "status": "timeout", "pid": 123, "domain_empty": verified,
        })
        with pytest.raises(InterruptedError):
            c.submit("Test supervisor interruption")
    pending = json.loads((c.root / "state.json").read_bytes())["pending"]
    time.sleep(max(0, pending["pre_check"]["deadline"] - time.time()) + 0.01)
    c.run(manager.RecoverSession)
    row = c.latest_attempt()
    assert bool(row["execution"]) is verified
    assert row["pre_check"]["verdict"] == ("timeout" if verified else "INCONCLUSIVE")
    assert not json.loads((c.root / "state.json").read_bytes())["accepted_attempt_ids"]
    assert replay(c.root, row["path"])["status"] == "verified"


@pytest.mark.parametrize("gap", ["missing_entry", "missing_corpus", "unrelated_edit"])
def test_s2_partial_bundle_preserves_snapshot_boundary(tmp_path, monkeypatch, gap):
    from inferrsi.harness.evaluator import _device_probes as probes
    from inferrsi.harness.evaluator import _s2_device as s2
    from inferrsi.harness.executor import candidates

    op, layer = "kernels/op.py", "vllm/v1/worker/runner.py"
    plan = admit(tmp_path, [op, layer])["l1_plan"]
    roots = (tmp_path / "original", tmp_path / "edited")
    for i, root in enumerate(roots):
        for path in (op, layer):
            (root / path).parent.mkdir(parents=True, exist_ok=True)
            (root / path).write_text(f"def forward(op, x):\n    return op(x) + {i}\n")
    if gap == "unrelated_edit":
        (roots[1] / "other.py").write_text("other = 1\n")
    adapter = {"schema_version": 1, "model": "qwen2", "graph_required": False,
               "entries": {"L1_B": layer, "L1_A": op}}
    if gap != "missing_corpus":
        del adapter["entries"]["L1_A"]
    source = tmp_path / "adapter.json"
    source.write_text(json.dumps(adapter))
    assets = {"adapter": source}
    if gap != "missing_corpus":
        assets["op_shape_corpus"] = "present"
    manifest = {"assets": assets, "probes": ["L1_A", "L1_B"], "thresholds": {}, "backend": "cuda"}
    assert s2.replay_paths(adapter, manifest, plan, roots, None) == {"L1_B": layer}
    def stop_before_allocation(*args):
        raise TimeoutError

    monkeypatch.setattr(probes, "_allocation", stop_before_allocation)
    proof = s2.run(manifest, plan, *roots, time.time() + 5,
                   snapshot_ids=tuple(map(candidates.identity, roots)))
    if gap == "unrelated_edit":
        assert proof["isolation_unverified"]
        assert "loaded_entry_sha256" not in proof
    else:
        assert proof["coverage_gaps"] == ["L1_A"]
        assert list(proof["loaded_entry_sha256"]["candidate"]) == ["L1_B"]


@pytest.mark.parametrize("filename,count", [
    ("cuda-trials.jsonl", 12), ("review-cuda-trials.jsonl", 3),
    ("gate-review-retest.jsonl.gz", 5), ("managed-identity.json", 1),
    ("managed-precision_failure.json", 1),
])
def test_archived_l1_decisions_against_s2(filename, count):
    root = Path(__file__).resolve().parents[2] / "trace/evidence/l1-precheck-qwen2-cuda/results"
    reader = gzip.open if filename.endswith(".gz") else open
    with reader(root / filename, "rt", encoding="utf-8") as stream:
        records = ([json.load(stream)] if filename.endswith(".json")
                   else [json.loads(line) for line in stream])
    assert len(records) == count
    for index, record in enumerate(records, 1):
        probe = record["probe"]
        required = [probe]
        if record["path"] != "managed_python":
            required.extend(["multistream_fork_join", "stream_resource_50x"])
        plan = {"base_probes": [probe], "required_probes": required}
        proof = record["evidence"]
        old = _l1_gate.evaluate_probe_evidence(plan, proof, candidate_files=set())
        assert old["verdict"] == (record.get("decision") or record["public_report"])["verdict"]
        plan["stage"] = "S2"
        new = _screening.evaluate(plan, proof, candidate_files=set())
        untimed = {k: v for k, v in proof.items() if k != "timing"}
        assert new == _screening.evaluate(plan, untimed, candidate_files=set())
        if filename == "cuda-trials.jsonl" and index in (1, 7):
            assert old["private_reason"] == "single_shape_degradation"
            assert new["verdict"] == "INCONCLUSIVE" and new["allow_downstream"]
        elif probe == "L1_A" and old["verdict"] == "PASS":
            assert new["verdict"] == "INCONCLUSIVE" and new["allow_downstream"]
        else:
            assert new["verdict"] == old["verdict"]
            assert new["allow_downstream"] == old["allow_downstream"]
        for control in record.get("stale_graph_controls", {}).values():
            assert _screening.evaluate(plan, control, candidate_files=set())["verdict"] == "FAIL"
