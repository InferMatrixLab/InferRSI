"""The optional predictors may consume private data only within their frozen scope."""

import json
import os
import sys
import time
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from mindie_screening import account, prepare

from inferrsi.harness.executor import artifact_sandbox
from inferrsi.harness.executor.serving import _mindie as screening
from inferrsi.harness.executor.serving import _mindie_ops, _mindie_sim, _mindie_sources, _plan
from inferrsi.harness.executor.serving.s1_common import analysis


@pytest.fixture
def task(tmp_path, monkeypatch):
    conditions = {"runtime": "CANN", "model": "example", "precision": "bf16", "effective_config": {
        "soc": "Ascend910_9362", "lease": "0", "trace": "capture://test",
        "operator": "rmsnorm", "driver": "fixture", "cann": "9.2.1",
    }}
    settings = {"protocol_id": "ascend-hotspot-cold-v2", "conditions": conditions,
                "verify_cold_operator": True, "cold_device_lease": "0"}
    case = {"model": "example", "sku": "Ascend910_9362", "tp": 1,
            "steps": [{"phase": "decode", "lengths": [16]},
                      {"phase": "decode", "lengths": [16, 16]}],
            "history": {"cold": [100]}, "reuse": 10, "noise": 0.05,
            "window": {"phase": "decode", "entry": "scheduler.py",
                       "requests": [{"length": 16}, {"length": 16, "arrival_ms": 1}],
                       "parent_batches": [[0], [1]]}}
    monkeypatch.setattr(prepare, "version", lambda package: "fixture")
    monkeypatch.setattr(prepare, "predict", lambda case: (
        dict(s, ms=4 + len(s["lengths"]), prefix=0) for s in case["steps"]
    ))
    policy = settings["mindie_screening"] = prepare.prepare(settings, case)
    _plan.validate_mindie(settings)
    parent = {"kind": "baseline", "attempt_id": "base", "conditions": conditions,
              "reference_epoch": 0,
              "measurements": {"values": {"compute": 0.5}}}
    pending = {"attempt_id": "first", "path": "attempt", "parent": parent, "reference_epoch": 0,
               "pre_check": {"snapshot_id": "snapshot"}, "conditions": conditions,
               "evaluation_deadline": time.time() + 30}
    plan = {"candidate_name": "candidate", "evaluation_settings": settings,
            "mindie_history_by_epoch": True, "mindie_source_comparison": True}
    candidate = tmp_path / "attempt/candidate"
    candidate.mkdir(parents=True)
    (candidate / "scheduler.py").write_text(
        "def evaluate(requests, table):\n    return [list(range(len(requests)))]\n"
    )
    return plan, pending, policy, case


def _admit(root, pending, paths, checks=None):
    from inferrsi.harness.evaluator import _l1_timing

    aid = pending["attempt_id"]
    parent = pending["parent"]
    (root / parent.setdefault("path", "baseline/candidate")).mkdir(parents=True, exist_ok=True)
    keys = dict(attempt_id=aid, snapshot_id=pending["pre_check"]["snapshot_id"])
    handoff = dict(keys, baseline_id="initial", route={"file_buckets": paths})
    buckets = sorted({bucket for values in paths.values() for bucket in values})
    admission = dict(keys, l1_plan={"matched_buckets": buckets, "task_checks": checks})
    (root / ".private").mkdir(exist_ok=True)
    _l1_timing.evidence_path(root, aid, "l0").write_text(json.dumps({"handoff": handoff}))
    _l1_timing.evidence_path(root, aid, "admission").write_text(json.dumps(admission))


def read(root, name):
    return json.loads((root / f".private/mindie/first/{name}.json").read_bytes())


@pytest.mark.parametrize("changed", ["mindie-agent", "inferrsi"])
def test_reuse_only_matching_costs(task, monkeypatch, changed):
    plan, _, policy, case = task
    settings = plan["evaluation_settings"]
    seen = []

    def predict(case):
        seen.append(case["steps"])
        for step in case["steps"]:
            yield dict(step, ms=10)

    monkeypatch.setattr(prepare, "predict", predict)
    extra = {"phase": "prefill", "lengths": [32], "prefix": 8}
    case["steps"] += [extra, extra]
    full = prepare.prepare(settings, case, cached=policy)
    assert seen == [[extra]] and len(full["table"]) == 3
    assert prepare.prepare(settings, case, cached=full)["table"] == full["table"]
    assert seen == [[extra]]

    def version(package):
        return "changed" if package == changed else "fixture"

    monkeypatch.setattr(prepare, "version", version)
    monkeypatch.setattr(_mindie_sim, "version", version)
    with pytest.raises(ValueError, match="changed"):
        list(_mindie_sim.predict(full))
    case["estimate_seconds"] = 101
    with pytest.raises(ValueError, match="budget"):
        prepare.prepare(settings, case, cached=full)
    assert seen == [[extra]]


@pytest.mark.parametrize("tp,dp,expert", [
    (2, 1, False), (1, 2, False), (2, 2, False), (2, 1, True), (1, 2, True), (2, 2, True),
])
def test_parallel_s1_uses_the_frozen_deployment(task, tmp_path, tp, dp, expert):
    plan, pending, _, case = task
    settings = plan["evaluation_settings"]
    config = settings["conditions"]["effective_config"]
    parallel = {"tp": tp, "dp": dp, "expert_parallel": expert}
    args = ["-tp", str(tp), f"--data-parallel-size={dp}"]
    if expert:
        args.append("--enable-expert-parallel")
    config["hardware_profile"] = {"devices": tp * dp, "parallelism": parallel, "serve_args": args}
    case.update(tp=tp)
    policy = settings["mindie_screening"] = prepare.prepare(settings, case)
    _plan.validate_mindie(settings)
    identity = policy["identity"]
    assert parallel.items() <= identity.items()
    ep = tp * dp if expert else 1
    sim = Mock()
    scenario = sim.resolve_scenario.return_value
    scenario.model_spec.name = identity["model"]
    scenario.hardware = SimpleNamespace(sku=identity["sku"], num_devices=tp * dp)
    scenario.parallel = SimpleNamespace(tp=tp, dp=dp, ep=ep, pp=1, world_size=tp * dp)
    scenario.spec.env.cann_version = config["cann"]
    scenario.quant = SimpleNamespace(quant_method="bf16", weight_dtype="bf16",
                                     activation_dtype="bf16", kv_cache_dtype="bf16")
    assert _mindie_sim.resolve(sim, identity) is scenario
    sim.HardwareTarget.assert_called_once_with(sku=identity["sku"], num_devices=tp * dp)
    sim.ParallelSpec.assert_called_once_with(tp=tp, dp=dp, ep=ep, pp=1)
    for obj, field in [(scenario.hardware, "num_devices"), (scenario.parallel, "world_size"),
                       (scenario.parallel, "tp"), (scenario.parallel, "dp"),
                       (scenario.parallel, "ep")]:
        value = getattr(obj, field)
        setattr(obj, field, value + 1)
        with pytest.raises(ValueError, match="different deployment"):
            _mindie_sim.resolve(sim, identity)
        setattr(obj, field, value)
    screening.begin(tmp_path, plan, pending, ["R1_kernel"])
    observation = read(tmp_path, "s1")["s1"]
    assert not observation["comparable"] and "step" not in observation
    assert observation["reason"] == "kernel_implementation_unmodeled"
    with pytest.raises(ValueError, match="single-device"):
        prepare.prepare(settings, case, report={})
    policy.update(short_measurement=True, hotspot={})
    with pytest.raises(ValueError, match="Incompatible"):
        _plan.validate_mindie(settings)


def test_launch_mapping_cache_and_frozen_profile(task, tmp_path):
    plan, pending, _, case = task
    settings = plan["evaluation_settings"]
    conditions = settings["conditions"]
    conditions["runtime"] = "vllm-ascend"
    config = conditions["effective_config"]
    config.update(quantization="w4a8", engram_cpu_offload=True)
    profile = config["hardware_profile"] = {
        "parallelism": {"tp": 2, "expert_parallel": True},
        "env": {"TASK_QUEUE_ENABLE": "1", "HCCL_BUFFSIZE": "1024", "OTHER": "ignored"},
        "serve_args": [
            "-tp", "2", "-ep", "--quantization", "ascend", "--no-enable-prefix-caching",
            "--max-model-len", "524288", "--max-num-seqs=32", "--max-num-batched-tokens", "4096",
            "--speculative-config", '{"method":"mtp","num_speculative_tokens":3}',
            "--compilation-config", '{"cudagraph_mode":"FULL_DECODE_ONLY"}',
            "--engram-config", '{"cpu_offload":true}',
            "--additional-config", '{"enable_shared_expert_dp":true,'
                                   '"multistream_overlap_shared_expert":true}',
        ],
    }
    case["tp"] = 2
    policy = settings["mindie_screening"] = prepare.prepare(settings, case)
    _plan.validate_mindie(settings)
    identity = policy["identity"]
    launch = identity["launch"]
    assert launch["env"] == {"CANN_VERSION": config["cann"], "TASK_QUEUE_ENABLE": "1",
                             "HCCL_BUFFSIZE": "1024"}
    assert launch["options"]["max_model_len"] == 524288
    assert launch["options"]["max_num_seqs"] == 32
    assert launch["options"]["max_num_batched_tokens"] == 4096
    sim = Mock()

    @dataclass
    class Options:
        quant: object = sim.UNSET
        kv_cache_dtype: object = sim.UNSET
        engram_cpu_offload: object = sim.UNSET

    @dataclass
    class Spec:
        opt: Options

    sim.from_launch.return_value = (Spec(Options()), SimpleNamespace(unconsumed_flags=[]))
    spec = _mindie_sim._launch_spec(sim, identity, "hardware", {
        "quant": "w4a8", "kv_cache_dtype": "bf16", "engram_cpu_offload": True,
    })
    assert spec.opt == Options("w4a8", "bf16", True)
    argv, = sim.from_launch.call_args.args
    assert "--no-enable-prefix-caching" in argv and "--enable-expert-parallel" in argv
    for flag in ("speculative_config", "additional_config", "compilation_config"):
        value, = [x.split("=", 1)[1] for x in argv if x.startswith("--" + flag.replace("_", "-"))]
        assert json.loads(value) == launch["options"][flag]
    case.pop("history")
    assert prepare.prepare(settings, case, cached=policy)["table"] == policy["table"]
    legacy = dict(policy, identity=dict(identity, schema=2))
    legacy["identity"].pop("launch")
    assert not prepare.prepare(settings, case, cached=legacy)["table"]
    identity["launch"] = {"options": {}}
    with pytest.raises(ValueError, match="launch"):
        _plan.validate_mindie(settings)
    identity["launch"] = launch
    profile["serve_args"][profile["serve_args"].index("4096")] = "2048"
    assert not prepare.prepare(settings, case, cached=policy)["table"]
    with pytest.raises(ValueError, match="deployment"):
        _plan.validate_mindie(settings)
    screening.begin(tmp_path, plan, pending, ["R3_model_graph"])
    assert read(tmp_path, "s1")["s1"] == {"status": "skipped", "reason": "deployment_changed"}


def test_source_receipt_fits_s3_reader(task, tmp_path):
    plan, pending, policy, _ = task
    policy.pop("window")
    policy["table"] = [
        dict(phase="prefill", lengths=[i * 16], prefix=0, ms=20 + i) for i in range(1, 33)
    ]
    _plan.validate_mindie(plan["evaluation_settings"])
    paths = {f"layers_{i}.py": ["R3_model_graph"] for i in range(12)}
    checks = ["L0_offline_sim", "cold_load_acceptance", "cold_load_allocation_recovery"]
    _admit(tmp_path, pending, paths, checks)
    calls = "".join(f"        fn_{j}(x)\n" for j in range(28))
    body = "".join(f"def block_{i}(x):\n    if x.shape[0] >= 128:\n{calls}" for i in range(10))
    for name in paths:
        (tmp_path / "attempt/candidate" / name).write_text(body)
    screening.predict(tmp_path, plan, pending)
    result = screening.io.read(screening._path(tmp_path, pending, "s1"))["s1"]
    assert result["status"] == "completed" and result["advice"] == "unknown"
    assert result["required_task_checks"] == checks and "partial_source" in result["gaps"]
    assert "operator_receipt_limit" in result["gaps"] and "operator_steps" not in result
    assert "relative_change" not in result
    files = result["source_diff"]
    assert {row["file"] for row in files} == set(paths)
    assert files[0]["symbols"] and files[-1]["truncated"]
    screening.after_precheck(tmp_path, plan, pending, True, leased=False,
                             deadline=time.monotonic() + 1, environment={}, cancellation=None)
    assert read(tmp_path, "s3") == {
        "attempt_id": pending["attempt_id"], "status": "skipped",
        "reason": "short_measurement_not_authorized",
    }


def test_dotted_launch_fields_match_json_settings():
    flags = [
        "--compilation-config.cudagraph_mode=FULL_DECODE_ONLY",
        "--speculative-config.method", "mtp", "--speculative-config.num_speculative_tokens=3",
        "--additional-config.enable_shared_expert_dp", "true", "--additional-config.tag=demo",
    ]
    assert _mindie_sim._options(flags) == _mindie_sim._options([
        "--compilation-config", '{"cudagraph_mode":"FULL_DECODE_ONLY"}',
        "--speculative-config", '{"method":"mtp","num_speculative_tokens":3}',
        "--additional-config", '{"enable_shared_expert_dp":true}',
    ])


def _operator_step(*ops, layers=1, rows=4096, role="", rank=0, stream=0):
    kernels, costs, nodes = [], [], []
    for layer in range(layers):
        prefix = f"{role}s0.l{layer}."
        for op in ops:
            symbol = {"rope": "split_qkv_rmsnorm_mrope_kernel"}.get(op, "aclnnMatmul")
            inputs = [SimpleNamespace(physical_shape=(rows, 128), dtype="bf16")]
            ports = [SimpleNamespace(producer_op_id=prefix + "norm", port_name="out")]
            outputs = []
            if op.endswith("_quant"):
                symbol = "torch_npu.npu_dynamic_quant"
                outputs = [SimpleNamespace(dtype=SimpleNamespace(value="int8"))]
            if op in ("qkv", "index_wq"):
                ports = [SimpleNamespace(producer_op_id=prefix + op + "_quant",
                                         port_name="payload")]
            key = (rank, 0, 0, prefix + op)
            kernels.append(SimpleNamespace(
                occurrence_key=key, inputs=inputs, outputs=outputs, input_ports=ports,
                stream_id=stream, source_logical_ids=(key[-1],),
                abi_binding=SimpleNamespace(aclnn_symbol=symbol),
            ))
            costs.append(SimpleNamespace(occurrence_key=key, duration_us=100, exposed_us=90,
                                         link_bytes=0, compute_ops=512, hbm_total_bytes=256))
            nodes.append(SimpleNamespace(
                stage="physical_kernel", node_id=f"r{rank}:s0:i0:{key[-1]}",
                duration_ns=70000, kernel_symbol=symbol,
            ))
    return SimpleNamespace(physical_plan=SimpleNamespace(kernels_by_rank=[(rank, kernels)]),
                           evaluated_origin=SimpleNamespace(kernels=costs),
                           explain_map=SimpleNamespace(nodes=nodes))


def test_operator_summary_joins_physical_instances_and_bounds_size(monkeypatch):
    step = _operator_step("o_proj", "other_o_proj", layers=2)
    kernels = step.physical_plan.kernels_by_rank[0][1]
    kernels.append(kernels[0])
    step.evaluated_origin.kernels.pop(2)
    row = dict(phase="prefill", lengths=[8192], prefix=4096, ms=7)
    info = _mindie_ops.summarize(step, row)
    group, = info["groups"]
    assert group["op"] == "o_proj" and group["shape"] == [4096, 128]
    first, second = group["instances"].values()
    assert first["duration_us"] == 100 and first["hbm_total_bytes"] == 256
    assert second == {"duration_us": 70, "source": "explain_map"}
    _mindie_ops.validate(dict(table=[row], operator_table=[info]))
    monkeypatch.setattr(_mindie_ops, "_MAX_BYTES", 400)
    summaries = []
    _mindie_ops.retain(summaries, info)
    assert summaries[0]["reason"] == "operator_summary_limit" and not summaries[0]["groups"]
    assert _mindie_ops.summarize(SimpleNamespace(), row)["reason"] == "missing_physical_plan"


def _operator_case(task, root, source="new(x)"):
    plan, pending, policy, _ = task
    del policy["window"]
    _admit(root, pending, {"model.py": ["R3_model_graph"]})
    before = root / "baseline/candidate/model.py"
    after = root / "attempt/candidate/model.py"
    before.write_text("def forward(x): return old(x)")
    after.write_text("def forward(x): return " + source)
    row = dict(phase="prefill", lengths=[4096], prefix=0)
    policy["table"] = [dict(row, ms=5)]
    info = _mindie_ops.summarize(_operator_step("o_proj", layers=4), row)
    policy["operator_table"] = [info]
    pair = dict(row, file="model.py", symbol="forward", serial=True, source="reviewed pair",
                costs_us={"old": "sdk", "new": 80},
                occurrences=list(info["groups"][0]["instances"]))
    policy["operator_pairs"] = [pair, pair.copy()]
    return plan, pending, policy, pair


def test_local_operator_costs_are_counted_once_and_never_become_service_gain(
    task, tmp_path, monkeypatch,
):
    plan, pending, policy, pair = _operator_case(task, tmp_path)
    _plan.validate_mindie(plan["evaluation_settings"])
    monkeypatch.setattr(_mindie_sim, "predict", lambda *_: pytest.fail("SDK during round"))
    screening.predict(tmp_path, plan, pending)
    receipt = read(tmp_path, "s1")["s1"]
    change, = receipt["operator_steps"][0]["local_changes"]
    assert receipt["status"] == "completed" and not receipt["comparable"]
    assert change["count"] == 4 and change["parent_us"] == 400
    assert change["candidate_us"] == 320 and change["saved_us"] == 80
    assert change["relative_change"] == pytest.approx(-0.2)
    assert "relative_change" not in receipt and receipt["advice"] == "unknown"
    assert receipt["metric_coverage"]["ttft"]["priced_steps"] == 1
    assert receipt["metric_coverage"]["tpot"]["reason"] == "missing_decode"
    screening.predict(tmp_path, plan, pending)
    report, = account.costs(tmp_path)
    assert report["s1_operator_steps"] == receipt["operator_steps"]
    assert not report["s1_comparable"] and report["s1_local_comparable"]
    assert report["consumers"] == 1


@pytest.mark.parametrize("mode", [
    "conflict", "unbound", "unknown_guard", "promoted", "no_price", "reversed", "changed_args",
])
def test_operator_evidence_cannot_be_transferred_to_other_work(task, tmp_path, mode):
    expression = "new(x) if dynamic else x" if mode == "unknown_guard" else "new(x)"
    plan, pending, policy, pair = _operator_case(task, tmp_path, expression)
    if mode == "conflict":
        policy["operator_pairs"][1]["costs_us"] = {"old": "sdk", "new": 50}
    if mode == "unbound":
        for p in policy["operator_pairs"]:
            p["occurrences"] = ["r1:s0:i0:s0.l0.o_proj"]
    if mode == "promoted":
        pending["parent"]["kind"] = "candidate"
    if mode == "no_price":
        policy.pop("operator_pairs")
    if mode == "reversed":
        for p in policy["operator_pairs"]:
            p["costs_us"] = {"old": 80, "new": "sdk"}
    if mode == "changed_args":
        (tmp_path / "attempt/candidate/model.py").write_text("def forward(x): return new(x, 8)")
    screening.predict(tmp_path, plan, pending)
    result = read(tmp_path, "s1")["s1"]
    assert not result["operator_steps"][0].get("local_changes")
    assert not result["comparable"] and "relative_change" not in result


def test_operator_pairs_with_unconfirmed_overlap_only_price_each_occurrence(task, tmp_path):
    plan, pending, policy, pair = _operator_case(task, tmp_path)
    policy["operator_pairs"] = [dict(pair, serial=False)]
    screening.predict(tmp_path, plan, pending)
    row, = read(tmp_path, "s1")["s1"]["operator_steps"]
    assert len(row["local_changes"]) == 4
    assert all(c["count"] == 1 and c["saved_us"] == 20 for c in row["local_changes"])


def test_physical_shape_role_and_redundant_quant_work_are_distinct(task, tmp_path):
    plan, pending, policy, _ = task
    del policy["window"]
    _admit(tmp_path, pending, {"model.py": ["R3_model_graph"]})
    (tmp_path / "attempt/candidate/model.py").write_text("""
def forward(residual, x):
    if 0 < residual.shape[0] <= 256:
        _textgr_decomposed_mix(residual)
    _overlap_replicated_mlp(x)
    torch_npu.npu_mm_all_reduce_base(x)
    split_qkv_rmsnorm_mrope(x)
    ascend_qsa_shared_dynamic_quant(x)
""")
    ops = ("attention.hc_up", "qkv_quant", "index_wq_quant", "qkv", "index_wq", "rope",
           "shared.down", "o_proj", "sp_post_attn_reduce_scatter")
    policy["operator_table"] = []
    for row, rows in zip(policy["table"], (4096, 4)):
        info = _mindie_ops.summarize(_operator_step(*ops, rows=rows), row)
        info["groups"].extend(_mindie_ops.summarize(
            _operator_step("rope", role="draft_prefill."), row)["groups"])
        if rows == 4:
            next(g for g in info["groups"] if g["op"] == "qkv_quant")["producer"][0] = "other"
        policy["operator_table"].append(info)
    screening.predict(tmp_path, plan, pending)
    result = read(tmp_path, "s1")["s1"]
    first, second = [{(e["change"], e["role"]): e for e in s["effects"]}
                     for s in result["operator_steps"]]
    assert first["textgr_nz", "main"]["status"] == "excluded"
    assert second["textgr_nz", "main"]["rows"] == [4]
    assert first["attention_projection", "main"]["reason"] == "requires_tp2"
    assert first["shared_expert", "main"]["status"] == "scope"
    assert first["qsa_norm_rope", "main"]["reason"] == "already_fused"
    assert first["qsa_norm_rope", "draft_prefill"]["instances"] == 1
    assert first["qsa_quant", "main"]["bounds"][0]["upper_bound_us"] == 90
    assert "bounds" not in second["qsa_quant", "main"]
    assert result["metric_coverage"]["tpot"]["upper_bound_steps"] == 1
    assert not result["comparable"]


@pytest.mark.parametrize("corrupt", [False, True])
def test_operator_cache_and_deferred_rows_share_step_keys(task, tmp_path, monkeypatch, corrupt):
    plan, pending, policy, pair = _operator_case(task, tmp_path)
    settings, case = plan["evaluation_settings"], task[3]
    case.pop("window")
    case["steps"].append(dict(phase="prefill", lengths=[4096]))
    case["operator_pairs"] = [pair]
    calls = []

    def predict(job):
        calls.append(job["steps"])
        for step in job["steps"]:
            row = dict(step, prefix=0, ms=5, bottleneck="compute", calibration="uncalibrated")
            job["operator_table"].append(_mindie_ops.summarize(_operator_step("rope"), row))
            yield row

    monkeypatch.setattr(prepare, "predict", predict)
    eager = prepare.prepare(settings, case, cached=policy)
    assert calls == [case["steps"][:2]]
    assert eager["operator_table"][-1] == policy["operator_table"][0]
    assert eager["operator_pairs"] == [pair] and eager["operator_pairs"][0] is not pair
    reordered = prepare.prepare(settings, dict(case, steps=case["steps"][::-1]), cached=eager)
    assert reordered["operator_table"] == eager["operator_table"][::-1] and len(calls) == 1
    legacy = dict(eager)
    del legacy["operator_table"]
    assert not prepare.prepare(settings, case, cached=legacy)["operator_table"]
    assert len(calls) == 1

    case.pop("history")
    settings["mindie_screening"] = deferred = prepare.prepare(settings, case)
    _plan.validate_mindie(settings)
    assert not deferred["operator_table"]
    returned = dict(table=eager["table"], operator_table=eager["operator_table"])
    if corrupt:
        returned["operator_table"][0]["prefix"] = 8
    worker = Mock(return_value=returned)
    monkeypatch.setattr(screening, "_prepare_missing", worker)
    screening.record_full_run(tmp_path, plan, pending["parent"], "cold", 50, 10,
                              deadline=time.time() + 30)
    screening.predict(tmp_path, plan, pending)
    worker.assert_called_once()
    result = read(tmp_path, "s1")["s1"]
    assert len(result["operator_steps"]) == 3
    last = result["operator_steps"][-1]
    if corrupt:
        assert last["reason"] == "invalid_operator_summary" and not last["local_changes"]
    else:
        assert last["local_changes"][0]["saved_us"] == 80
        assert result["operator_steps"][0]["calibration"] == "uncalibrated"
    assert not deferred["operator_table"] and not deferred["table"]


@pytest.mark.parametrize("bad", ["cost", "step", "duplicate", "pair"])
def test_invalid_operator_evidence_is_rejected_at_preparation(task, tmp_path, bad):
    plan, _, policy, pair = _operator_case(task, tmp_path)
    summary, = policy["operator_table"]
    group, = summary["groups"]
    if bad == "cost":
        next(iter(group["instances"].values()))["duration_us"] = float("nan")
    if bad == "step":
        summary["prefix"] = 2048
    if bad == "duplicate":
        summary["groups"].append(group)
    if bad == "pair":
        pair["costs_us"]["new"] = 0
    with pytest.raises(ValueError):
        _plan.validate_mindie(plan["evaluation_settings"])


def test_mixed_change_keeps_operator_hotspot_and_private_window_separate(
    task, tmp_path, monkeypatch,
):
    window, decode = task[2]["window"], task[2]["table"]
    plan, pending, policy, _ = _operator_case(task, tmp_path)
    policy.update(window=window, hotspot={"operator": "rmsnorm"})
    policy["table"].extend(decode)
    checks = ["L0_offline_sim", "cold_load_acceptance"]
    _admit(tmp_path, pending, {"model.py": ["R1_kernel", "R3_model_graph"],
                               "scheduler.py": ["R2_scheduler"]}, checks)
    batches = Mock(return_value=[[[0, 1]]])
    monkeypatch.setattr(artifact_sandbox, "replay", batches)
    screening.predict(tmp_path, plan, pending)
    result = read(tmp_path, "s1")["s1"]
    assert result["required_task_checks"] == checks and result["hotspot"] == policy["hotspot"]
    assert result["window_advice"] == "improvement" and result["advice"] == "unknown"
    assert result["operator_steps"][0]["local_changes"][0]["saved_us"] == 80
    assert result["metric_coverage"]["tpot"]["priced_steps"] == 0
    assert batches.call_args.args[1] == [[window["requests"], policy["table"]]]
    assert "instances" not in json.dumps(batches.call_args.args[1])


def test_operator_pricing_keeps_ranks_streams_and_roles_separate(task, tmp_path):
    plan, pending, policy, pair = _operator_case(task, tmp_path)
    for rank, stream, role in [(1, 0, ""), (0, 1, "mtp.")]:
        step = _operator_step("o_proj", role=role, rank=rank, stream=stream)
        group, = _mindie_ops.summarize(step, pair)["groups"]
        policy["operator_table"][0]["groups"].append(group)
        pair["occurrences"].extend(group["instances"])
    screening.predict(tmp_path, plan, pending)
    changes = read(tmp_path, "s1")["s1"]["operator_steps"][0]["local_changes"]
    assert {(c["rank"], c["stream"], c["role"], c["saved_us"]) for c in changes} == {
        (0, 0, "main", 80), (0, 1, "mtp", 20), (1, 0, "main", 20),
    }


def test_operator_projection_only_includes_collectives_for_the_affected_layers(task, tmp_path):
    plan, pending, _, case = task
    settings = plan["evaluation_settings"]
    settings["conditions"]["effective_config"]["hardware_profile"] = {
        "devices": 2, "parallelism": {"tp": 2, "dp": 1, "expert_parallel": False},
        "serve_args": ["-tp", "2"],
    }
    case.pop("window")
    policy = settings["mindie_screening"] = prepare.prepare(settings, dict(case, tp=2))
    _admit(tmp_path, pending, {"attention.py": ["R3_model_graph"]})
    (tmp_path / "attempt/candidate/attention.py").write_text("""
def projection(x):
    if x.ndim == 2 and x.shape[0] >= 2048 and x.dtype == torch.bfloat16:
        return torch_npu.npu_mm_all_reduce_base(x)
""")
    for row in policy["table"]:
        info = _mindie_ops.summarize(_operator_step("o_proj"), row)
        step = _operator_step("attn_allreduce.sum", layers=2)
        for cost in step.evaluated_origin.kernels:
            cost.link_bytes = 512
        group, = _mindie_ops.summarize(step, row)["groups"]
        info["groups"].append(group)
        policy["operator_table"].append(info)
    policy["operator_table"][1]["groups"][0]["dtype"] = "fp16"
    _plan.validate_mindie(settings)
    screening.predict(tmp_path, plan, pending)
    first, second = read(tmp_path, "s1")["s1"]["operator_steps"]
    effect, = first["effects"]
    assert effect["instances"] == 2 and effect["reference_link_bytes"] == 512
    assert second["effects"][0]["status"] == "excluded"


def test_graph_coverage_and_legacy_step(task, tmp_path):
    plan, pending, policy, _ = task
    buckets = ["R2_scheduler", "R3_model_graph", "R4_loader_infra"]
    policy.pop("window")
    checks = ["L0_offline_sim", "cold_load_acceptance", "cold_load_allocation_recovery"]
    screening.begin(tmp_path, plan, pending, buckets, task_checks=checks)
    result = read(tmp_path, "s1")["s1"]
    assert result["gaps"] == [
        "missing_scheduler_window", "model_graph_unmodeled", "loader_unmodeled",
    ]
    assert result["required_task_checks"] == checks
    assert "step" not in result and not result["comparable"] and result["advice"] == "unknown"
    assert account.costs(tmp_path)[0]["s1_comparable"] is False
    policy["identity"]["schema"] = 2
    policy["identity"].pop("launch")
    legacy = screening._prediction(tmp_path, plan, pending, policy, buckets, time.monotonic() + 1)
    assert legacy["step"] == policy["table"][0] and legacy["reason"] == "no_comparable_change"


@pytest.mark.parametrize("name", ['"fast"', "fast"])
def test_transitive_scheduler_keeps_checks_without_replay(task, tmp_path, monkeypatch, name):
    plan, pending, policy, _ = task
    policy["table"].insert(0, dict(phase="prefill", lengths=[4096], prefix=0, ms=20))
    checks = ["L0_offline_sim", "cold_load_acceptance", "cold_load_allocation_recovery"]
    labels = ["R2_scheduler", "R3_model_graph", "R4_loader_infra"]
    _admit(tmp_path, pending, {"model.py": labels}, checks)
    scheduler = (tmp_path / "attempt/candidate/scheduler.py").read_bytes()
    (tmp_path / "baseline/candidate/scheduler.py").write_bytes(scheduler)
    (tmp_path / "attempt/candidate/model.py").write_text(
        f"direct_register_custom_op(op_name={name}, op_func=_fast)\n"
        "def forward(x):\n"
        "    if x.shape[0] >= 2048 and x.dtype == torch.bfloat16:\n"
        "        return torch.ops.vllm.fast(x)\n"
        "    return x\n"
    )
    monkeypatch.setattr(artifact_sandbox, "replay", lambda *a, **k: pytest.fail("unrelated R2"))
    screening.predict(tmp_path, plan, pending)
    result = read(tmp_path, "s1")["s1"]
    assert result["buckets"] == labels and result["required_task_checks"] == checks
    assert "scheduler_entry_unchanged" in result["gaps"] and not result["comparable"]
    row, = result["source_diff"]
    assert row["change"] == "added"
    call, = row["symbols"][-1]["candidate"]
    assert call.get("implementation") == ("_fast" if name == '"fast"' else None)
    assert call["step_guards"] == ["unknown", "excluded", "excluded"]
    assert account.costs(tmp_path)[0]["s1_changed_files"] == 1


@pytest.mark.parametrize("assignment, expected", [
    ("rows = x.shape[0]", ["excluded", "possible"]),
    ("rows, other = 4096, 0", ["possible", "possible"]),
    ("for rows in [4096]: pass", ["unknown", "unknown"]),
    ("rows, (a, b) = x.shape[0], (1, 2)", ["excluded", "possible"]),
    ("rows, width = x.shape", ["excluded", "possible"]),
    ("rows, *_ = x.shape", ["excluded", "possible"]),
    ("rows, width = 4096, 32; width, rows = rows, width", ["excluded", "excluded"]),
    ("rows = x.shape[0]; rows, *_ = shape()", ["unknown", "unknown"]),
    ("rows = x.shape[0]; (rows := 4096)", ["possible", "possible"]),
    ("rows = x.shape[0]; import local as rows", ["unknown", "unknown"]),
    ("rows = x.shape[0]\n    with context() as rows: pass", ["unknown", "unknown"]),
    ("rows = x.shape[0]\n    for _, rows in items: pass", ["unknown", "unknown"]),
    ("rows = x.shape[0] * 2", ["unknown", "unknown"]),
    ("rows: int = get_rows(x)", ["unknown", "unknown"]),
    ("rows = x.shape[0]; rows //= 2", ["unknown", "unknown"]),
    ("if shard: rows = 256", ["unknown", "unknown"]),
    ("if shard: rows = 4096\n    else: rows = 4096", ["possible", "possible"]),
    ("if shard: rows = 4096\n    else: rows = 256", ["unknown", "unknown"]),
])
def test_local_assignment_shadows_the_step_shape(task, tmp_path, assignment, expected):
    plan, pending, policy, _ = task
    policy["table"] = [dict(phase="prefill", lengths=[n], prefix=0, ms=8) for n in (1536, 3072)]
    _admit(tmp_path, pending, {"model.py": ["R3_model_graph"]})
    (tmp_path / "attempt/candidate/model.py").write_text(
        f"def f(x, shard):\n    {assignment}\n    if rows >= 2048: return fast(x)"
    )
    screening.predict(tmp_path, plan, pending)
    row, = read(tmp_path, "s1")["s1"]["source_diff"]
    call = row["symbols"][-1]["candidate"][-1]
    assert call["call"] == "fast" and call["step_guards"] == expected


def _step_guards(source):
    facts = analysis.diff("", source, deadline=time.monotonic() + 4)
    inputs = [_mindie_sources._inputs({"tp": 2}, dict(phase="prefill", lengths=[n]))
              for n in (1536, 3072)]
    _mindie_sources._annotate(facts["symbols"], inputs)
    return {c["call"]: c["step_guards"] for c in facts["symbols"][0]["candidate"]
            if "call" in c and "step_guards" in c}


def test_guard_bindings_follow_python_scopes():
    guards = _step_guards("""
def forward(x, rows, tp_size, proj):
    if rows >= 2048: parameter(x)
    if tp_size == 4: scalar(x)
    if num_tokens >= 2048: unbound(x)
    if proj.tp_size == 4: configured(x)
    rows = x.shape[0]
    [inside(x) if rows >= 2048 else None for rows in items]
    if rows >= 2048: outside(x)
    match item:
        case [rows]:
            if rows >= 2048: captured(x)
    rows = x.shape[0]
    try:
        run()
    except Failure as rows:
        if rows >= 2048: handler(x)
""" + "\n" * 4096)
    for name in ("parameter", "scalar", "unbound", "inside", "captured", "handler"):
        assert guards[name] == ["unknown", "unknown"], name
    assert guards["configured"] == ["excluded", "excluded"]
    assert guards["outside"] == ["excluded", "possible"]


def test_branch_rebinding_keeps_entry_guard_and_sibling_alias():
    guards = _step_guards("""
def forward(x):
    rows = x.shape[0]
    if rows >= 2048:
        rows, _ = split(x)
        return first(x)
    if rows < 2048:
        return second(x)
""")
    assert guards["first"] == ["excluded", "possible"]
    assert guards["second"] == ["possible", "excluded"]


def test_exception_can_observe_an_intermediate_binding():
    guards = _step_guards("""
def forward(x):
    rows = stable = x.shape[0]
    try:
        rows = padded_rows(x)
        fused(x, rows)
        rows = stable
    except RuntimeError:
        if rows >= 2048: fast(x)
        if stable >= 2048: unchanged(x)
        rows = stable
    else:
        stable = 4096
    if rows >= 2048: restored(x)
""")
    assert guards["fast"] == ["unknown", "unknown"]
    assert guards["unchanged"] == ["excluded", "unknown"]
    assert guards["restored"] == ["excluded", "possible"]


def test_exception_tracks_nested_writes_but_not_inner_locals():
    guards = _step_guards("""
def forward(x, flag):
    rows = stable = x.shape[0]
    try:
        def helper():
            stable = 4096
        [stable for stable in values]
        if False: stable = 4096
        if flag:
            rows, _ = 4096, 0
            raise RuntimeError
    except RuntimeError:
        if rows >= 2048: fast(x)
        if stable >= 2048: unchanged(x)
""")
    assert guards["fast"] == ["unknown", "unknown"]
    assert guards["unchanged"] == ["excluded", "unknown"]


@pytest.mark.skipif(sys.version_info < (3, 11), reason="except* requires Python 3.11")
def test_exception_group_handlers_can_run_in_sequence():
    guards = _step_guards("""
def forward(x):
    rows = x.shape[0]
    try:
        run(x)
    except* ValueError:
        rows = 4096
    except* RuntimeError:
        if rows >= 2048: fast(x)
""")
    assert guards["fast"] == ["unknown", "unknown"]


def test_finally_sees_exiting_paths_without_losing_normal_continuation():
    guards = _step_guards("""
def forward(x, flag):
    rows = x.shape[0]
    try:
        if flag:
            rows = 4096
            return x
    finally:
        if rows >= 2048: cleanup(x)
    if rows >= 2048: after(x)
""")
    assert guards["cleanup"] == ["unknown", "unknown"]
    assert guards["after"] == ["excluded", "unknown"]


def test_loop_body_can_see_values_from_an_earlier_iteration():
    guards = _step_guards("""
def forward(x):
    rows = stable = x.shape[0]
    for _ in range(2):
        if rows >= 2048: fast(x)
        if stable >= 2048: unchanged(x)
        rows = 4096
""")
    assert guards["fast"] == ["unknown", "unknown"]
    assert guards["unchanged"] == ["excluded", "unknown"]


def test_match_uses_ordered_patterns_instead_of_subject_truth():
    guards = _step_guards("""
def forward(x, proj):
    match x.shape[0]:
        case 512: small(x)
        case 1536: fast(x)
        case 1536 | 3072 if proj.tp_size == 4: other_tp(x)
        case 1536 | 3072: large(x)
        case _: fallback(x)
    match 0:
        case 0: zero(x)
""")
    assert guards["small"] == guards["other_tp"] == guards["fallback"] == ["excluded"] * 2
    assert guards["fast"] == ["possible", "excluded"]
    assert guards["large"] == ["excluded", "possible"]
    assert guards["zero"] == ["possible", "possible"]


def test_failed_match_guard_can_leave_captures_bound():
    guards = _step_guards("""
def forward(x, item):
    rows = x.shape[0]
    match item:
        case [rows] if check(rows): matched(x)
        case _:
            if rows >= 2048: fallback(x)
""")
    for name in ("check", "matched", "fallback"):
        assert guards[name] == ["unknown", "unknown"]


def test_match_guard_runs_after_pattern_and_before_body():
    guards = _step_guards("""
def forward(x, proj):
    match x.shape[0]:
        case 1536 if probe(x) and proj.tp_size == 4: gated(x)
        case rows if rows >= 2048: large(x)
        case _: small(x)
    match x.shape[0]:
        case _ if (rows := 1) and rows >= 2048: unreachable(x)
        case _: fallback(x)
""" + "\n" * 4096)
    assert guards["probe"] == guards["small"] == ["possible", "excluded"]
    assert guards["large"] == ["excluded", "possible"]
    assert guards["gated"] == guards["unreachable"] == ["excluded", "excluded"]
    assert guards["fallback"] == ["possible", "possible"]


@pytest.mark.parametrize("mode, expected", [
    ("inherited", "impl"), ("rebound", "other"), ("unused", None),
    ("conditional", None), ("duplicate", None), ("overload", "impl"),
])
def test_custom_op_resolves_only_direct_module_bindings(task, tmp_path, mode, expected):
    plan, pending, _, _ = task
    _admit(tmp_path, pending, {"model.py": ["R3_model_graph"]})
    register = 'direct_register_custom_op("fast", impl)\n'
    call = "def f(x): return torch.ops.vllm.fast(x)"
    before = register if mode in ("inherited", "rebound") else ""
    after = register
    if mode == "rebound":
        before += call
        after = register.replace("impl", "other")
    elif mode == "unused":
        after = "def unused(): " + register
    elif mode == "conditional":
        after = "if enabled: " + register
    elif mode == "duplicate":
        after += register
    elif mode == "overload":
        call = call.replace("fast(x)", "fast.default(x)")
    (tmp_path / "baseline/candidate/model.py").write_text(before)
    (tmp_path / "attempt/candidate/model.py").write_text(after + call + "\n" * 4096)
    screening.predict(tmp_path, plan, pending)
    row, = read(tmp_path, "s1")["s1"]["source_diff"]
    symbol = next(s for s in row["symbols"] if s["symbol"] == "f")
    assert symbol["candidate"][0].get("implementation") == expected
    if mode == "rebound":
        assert symbol["parent"][0]["implementation"] == "impl"


@pytest.mark.parametrize("mode", ["fresh", "frozen", "legacy", "other_epoch"])
def test_promoted_scheduler_replay_and_frozen_windows(task, tmp_path, monkeypatch, mode):
    plan, pending, policy, _ = task
    if mode == "frozen":
        del plan["mindie_source_comparison"]
    if mode == "legacy":
        policy["identity"]["schema"] = 2
        policy["identity"].pop("launch")
    parent = pending["parent"]
    parent.update(kind="round", path="kept/candidate", attempt_id="kept")
    if mode == "other_epoch":
        parent["reference_epoch"] = 1
    _admit(tmp_path, pending, {"scheduler.py": ["R2_scheduler"]})
    (tmp_path / parent["path"] / "scheduler.py").write_text("prior_policy")
    screening._write(tmp_path, parent, "s1", {"s1": {"window_ms": 99}})
    replay = Mock(side_effect=[[[[0, 1]]], [[[0], [1]]]])
    monkeypatch.setattr(artifact_sandbox, "replay", replay)
    screening.predict(tmp_path, plan, pending)
    result = read(tmp_path, "s1")["s1"]
    if mode == "other_epoch":
        assert result["reason"] == "parent_scope_changed" and "relative_change" not in result
        replay.assert_not_called()
    elif mode == "fresh":
        assert replay.call_count == 2 and replay.call_args.args[0] == b"prior_policy"
        assert result["comparison"]["path_source"] == "scan"
        assert result["parent_ms"] == 10 and result["window_ms"] == 7
    else:
        replay.assert_called_once()
        assert result["parent_ms"] == 99


@pytest.mark.parametrize("legacy_schema", [True, False])
def test_frozen_window_recovers_after_a_missing_parent(task, tmp_path, monkeypatch, legacy_schema):
    plan, pending, policy, _ = task
    del plan["mindie_source_comparison"]
    if legacy_schema:
        policy["identity"]["schema"] = 2
        policy["identity"].pop("launch")
    pending["parent"].update(kind="round", attempt_id="no_window")
    batches = Mock(side_effect=[[[[0], [1]]], [[[0, 1]]]])
    monkeypatch.setattr(artifact_sandbox, "replay", batches)
    screening.begin(tmp_path, plan, pending, ["R2_scheduler"])
    first = read(tmp_path, "s1")["s1"]
    assert first["reason"] == "uncovered_window" and "relative_change" not in first
    assert first["window_ms"] == 10 and first["advice"] == "unknown"
    promoted = dict(pending, kind="round")
    second = dict(pending, attempt_id="second", parent=promoted)
    screening.begin(tmp_path, plan, second, ["R2_scheduler"])
    result = json.loads(screening._path(tmp_path, second, "s1").read_text())["s1"]
    assert result["parent_ms"] == 10 and result["window_ms"] == 7
    assert result["relative_change"] == pytest.approx(-0.3) and batches.call_count == 2


def test_changed_window_is_replayed_alongside_a_hotspot(task, tmp_path, monkeypatch):
    plan, pending, policy, _ = task
    policy["hotspot"] = {"operator": "rmsnorm"}
    pending["parent"].update(kind="candidate", path="kept", attempt_id="promoted")
    _admit(tmp_path, pending, {"kernel.py": ["R1_kernel"], "scheduler.py": ["R2_scheduler"]})
    for folder in ("kept", "attempt/candidate"):
        (tmp_path / folder / "kernel.py").write_text("def kernel(x): return x")
    (tmp_path / "kept/scheduler.py").write_text("prior_policy")
    batches = Mock(side_effect=[[[[0, 1]]], [[[0], [1]]]])
    monkeypatch.setattr(artifact_sandbox, "replay", batches)
    screening.predict(tmp_path, plan, pending)
    result = read(tmp_path, "s1")["s1"]
    assert batches.call_count == 2 and result["hotspot"] == policy["hotspot"]
    assert result["window_advice"] == "improvement" and result["advice"] == "unknown"
    assert result["buckets"] == ["R1_kernel", "R2_scheduler"]


def test_mixed_change_only_prices_the_scheduler_window(task, tmp_path, monkeypatch):
    plan, pending, _, _ = task
    monkeypatch.setattr(artifact_sandbox, "replay", lambda *a, **kw: [[[0, 1]]])
    screening.begin(tmp_path, plan, pending, ["R2_scheduler", "R3_model_graph"])
    result = read(tmp_path, "s1")["s1"]
    assert result["comparable"] and result["scope"] == "scheduler_window"
    assert result["advice"] == "unknown" and result["window_advice"] == "improvement"
    assert result["gaps"] == ["model_graph_unmodeled"]
    assert account.costs(tmp_path)[0]["s1_window_advice"] == "improvement"


def test_native_launch_controls_participate_in_table_reuse(task, tmp_path):
    plan, pending, _, case = task
    settings = plan["evaluation_settings"]
    settings["conditions"]["runtime"] = "vllm_ascend"
    native = {"engine_args": {"max_num_seqs": 8, "enable_prefix_caching": False,
                              "compilation_config": {"cudagraph_mode": "FULL_DECODE_ONLY"}},
              "env": {"HCCL_BUFFSIZE": "1024", "UNRELATED": "ignored"},
              "serve_args": ["--max-num-seqs", "16", "--max-model-len=8192"]}
    adapter = settings["box_adapter"] = {"native_serve": native}
    plan["box_round"] = {"adapter": adapter, "native_tensor_parallel_size": 1}
    policy = settings["mindie_screening"] = prepare.prepare(settings, case)
    options = policy["identity"]["launch"]["options"]
    assert options == {"max_num_seqs": 16, "enable_prefix_caching": False,
                       "compilation_config": {"cudagraph_mode": "NONE"},
                       "max_model_len": 8192, "enforce_eager": True}
    assert policy["identity"]["launch"]["env"] == {"HCCL_BUFFSIZE": "1024",
                                                   "CANN_VERSION": "9.2.1"}
    case.pop("history")
    native["env"]["HCCL_BUFFSIZE"] = "512"
    assert not prepare.prepare(settings, case, cached=policy)["table"]
    native["env"]["HCCL_BUFFSIZE"] = "1024"
    native["serve_args"][1] = "32"
    assert not prepare.prepare(settings, case, cached=policy)["table"]
    screening.begin(tmp_path, plan, pending, ["R2_scheduler"], box=True)
    assert read(tmp_path, "s1")["s1"] == {"status": "skipped", "reason": "deployment_changed"}


def test_native_launch_requires_profile_options(task, tmp_path):
    plan, pending, _, case = task
    settings = plan["evaluation_settings"]
    settings["conditions"]["runtime"] = "vllm-ascend"
    config = settings["conditions"]["effective_config"]
    config["hardware_profile"] = {"serve_args": ["--max-model-len=8192"]}
    engine = {"max_model_len": 8192}
    adapter = settings["box_adapter"] = {"native_serve": {"engine_args": engine}}
    plan["box_round"] = {"adapter": adapter, "native_tensor_parallel_size": 1}
    policy = settings["mindie_screening"] = prepare.prepare(settings, case)
    del engine["max_model_len"]
    for cached in (None, policy):
        with pytest.raises(ValueError, match="max_model_len"):
            prepare.prepare(settings, case, cached=cached)
    screening.begin(tmp_path, plan, pending, ["R2_scheduler"], box=True)
    assert read(tmp_path, "s1")["s1"] == {"status": "skipped", "reason": "deployment_changed"}


def test_launch_drift_rejects_conflicting_sources(task):
    plan, _, _, case = task
    settings = plan["evaluation_settings"]
    settings["conditions"]["runtime"] = "vllm-ascend"
    config = settings["conditions"]["effective_config"]
    config["hardware_profile"] = {"serve_args": ["--max-model-len=8192"]}
    settings["box_adapter"] = {"native_serve": {"engine_args": {"max_model_len": 4096}}}
    with pytest.raises(ValueError, match="max_model_len"):
        prepare.prepare(settings, case)
    config["hardware_profile"]["serve_args"] = []
    config["enable_prefix_caching"] = False
    with pytest.raises(ValueError, match="enable_prefix_caching"):
        prepare.prepare(settings, case)
    config.pop("enable_prefix_caching")
    config["hardware_profile"]["env"] = {"CANN_VERSION": "other"}
    with pytest.raises(ValueError, match="CANN_VERSION"):
        prepare.prepare(settings, case)


@pytest.mark.parametrize("path", ["example", "/models/example-W4A8"])
def test_native_checkpoint_drift_rejects_table_and_round(task, tmp_path, path):
    plan, pending, _, case = task
    settings = plan["evaluation_settings"]
    settings["conditions"]["runtime"] = "vllm-ascend"
    if path != "example":
        settings["conditions"]["effective_config"]["model_path"] = path
    native = {"model": path}
    adapter = settings["box_adapter"] = {"native_serve": native}
    plan["box_round"] = {"adapter": adapter, "native_tensor_parallel_size": 1}
    policy = settings["mindie_screening"] = prepare.prepare(settings, case)
    native["model"] = "/other/" + path.split("/")[-1]
    for cached in (None, policy):
        with pytest.raises(ValueError, match="model"):
            prepare.prepare(settings, case, cached=cached)
    screening.begin(tmp_path, plan, pending, ["R2_scheduler"], box=True)
    assert read(tmp_path, "s1")["s1"]["reason"] == "deployment_changed"


@pytest.mark.parametrize("flag", ["async_scheduling", "enable_chunked_prefill"])
def test_native_omitted_switch_is_distinct_from_explicit_off(task, flag):
    plan, _, _, case = task
    settings = plan["evaluation_settings"]
    settings["conditions"]["runtime"] = "vllm-ascend"
    native = {"engine_args": {flag: False}}
    settings["box_adapter"] = {"native_serve": native}
    policy = prepare.prepare(settings, case)
    assert flag not in policy["identity"]["launch"]["options"]
    native["serve_args"] = ["--no-" + flag.replace("_", "-")]
    case.pop("history")
    explicit = prepare.prepare(settings, case, cached=policy)
    assert not explicit["table"] and explicit["identity"]["launch"]["options"][flag] is False


@pytest.mark.parametrize("box", [True, False])
def test_automatic_eager_adapter_matches_cold_deployment(task, tmp_path, monkeypatch, box):
    from inferrsi.harness.executor.serving import _local_box

    plan, pending, original, case = task
    settings = plan["evaluation_settings"]
    settings["conditions"].update(runtime="vllm-ascend", topology="single-service")
    settings["conditions"]["effective_config"]["serve_args"] = [
        "--enforce-eager", "--enable-prefix-caching", "--tensor-parallel-size", "1",
    ]
    plan.update(baseline_path="baseline", evaluation_prefix=[])
    (tmp_path / "baseline").mkdir()
    monkeypatch.setattr(_local_box, "native_device_assignment", lambda _: (["0"], ["0"]))
    adapter = _local_box.derive_round_adapter(tmp_path, plan)
    case.pop("history")
    if not box:
        settings["box_adapter"] = adapter
    settings["mindie_screening"] = policy = prepare.prepare(settings, case)
    plan["box_round"] = {"adapter": adapter, "native_tensor_parallel_size": 1}
    worker = Mock(return_value={"table": original["table"]})
    monkeypatch.setattr(screening, "_prepare_missing", worker)
    screening.record_full_run(tmp_path, plan, pending["parent"], "cold", 20, 10,
                              deadline=time.time() + 30)
    worker.assert_called_once()
    screening.begin(tmp_path, plan, pending, ["R3_model_graph"], box=box)
    assert read(tmp_path, "s1")["s1"]["status"] == "completed"
    adapter["native_serve"]["engine_args"]["enable_prefix_caching"] = False
    assert not _mindie_sim.compatible(settings["conditions"], policy["identity"], adapter=adapter)


def test_sequence_parallel_is_frozen_and_checked(task):
    plan, _, _, case = task
    settings = plan["evaluation_settings"]
    settings["conditions"]["runtime"] = "vllm-ascend"
    native = {"serve_args": []}
    adapter = settings["box_adapter"] = {"native_serve": native}
    policy = prepare.prepare(settings, case)
    case.pop("history")
    for flag in (True, False):
        additional = {"enable_sequence_parallel": flag}
        native["serve_args"] = ["--additional-config.enable_sequence_parallel", json.dumps(flag)]
        updated = prepare.prepare(settings, case, cached=policy)
        assert not updated["table"]
        previous = policy["identity"]
        assert not _mindie_sim.compatible(settings["conditions"], previous, adapter=adapter)
        identity = updated["identity"]
        assert identity["launch"]["options"]["additional_config"] == additional
        native["serve_args"] = ["--additional-config", json.dumps(additional)]
        assert _mindie_sim.compatible(settings["conditions"], identity, adapter=adapter)
        policy = dict(updated, table=policy["table"])


@pytest.mark.parametrize("length,expected", [("128K", "128K"), ("128k", "128k"), ("512", 512)])
def test_model_length_preserves_sdk_units(task, length, expected):
    plan, _, _, case = task
    settings = plan["evaluation_settings"]
    settings["conditions"]["runtime"] = "vllm-ascend"
    config = settings["conditions"]["effective_config"]
    config["serve_args"] = ["--max-model-len", length]
    policy = prepare.prepare(settings, case)
    assert policy["identity"]["launch"]["options"]["max_model_len"] == expected
    config["serve_args"] = ["--max-model-len=invalid"]
    with pytest.raises(ValueError):
        prepare.prepare(settings, case)


def test_gaps_follow_requested_steps_across_partial_reuse(task, tmp_path, monkeypatch):
    plan, pending, policy, case = task
    settings = plan["evaluation_settings"]
    first, second = policy["table"]
    gap = {**case["steps"][1], "prefix": 0, "reason": "vector_native_abi_unavailable",
           "operator": "aclnnArgMax"}
    cached = dict(policy, table=[first], gaps=[gap, dict(gap, prefix=8)])

    def unsupported(job):
        job.update(gaps=[gap], unavailable="unsupported_steps")
        return []

    monkeypatch.setattr(prepare, "predict", unsupported)
    partial = prepare.prepare(settings, case, cached=cached)
    assert partial["table"] == [first] and partial["gaps"] == [gap]
    assert "unavailable" not in partial
    skipped = prepare.prepare(settings, dict(case, estimate_seconds=1000), cached=cached)
    assert skipped["gaps"] == [gap]
    missing = dict(case, steps=case["steps"][1:])
    empty = prepare.prepare(settings, missing, cached=cached)
    assert empty["unavailable"] == "unsupported_steps" and not empty["table"]
    no_retry = prepare.prepare(settings, dict(missing, estimate_seconds=1000), cached=empty)
    assert no_retry["unavailable"] == "unsupported_steps" and no_retry["gaps"] == [gap]
    monkeypatch.setattr(prepare, "predict", lambda job: [second])
    full = prepare.prepare(settings, case, cached=cached)
    assert full["table"] == [first, second] and not full.get("gaps")

    case.pop("history")
    settings["mindie_screening"] = deferred = prepare.prepare(settings, case, cached=cached)
    assert deferred["gaps"] == [gap] and deferred["deferred"]["steps"] == case["steps"][1:]
    monkeypatch.setattr(screening, "_prepare_missing", lambda *args: {"table": [second]})
    screening.record_full_run(tmp_path, plan, pending["parent"], "cold", 20, 10)
    screening.begin(tmp_path, plan, pending, ["R3_model_graph"])
    assert "unmodeled_steps" not in read(tmp_path, "s1")["s1"]


def test_missing_abi_only_excludes_that_step(task, monkeypatch):
    _, _, policy, _ = task
    sim = Mock(ModelingError=ValueError)
    monkeypatch.setitem(sys.modules, "mindie_agent", SimpleNamespace(sim=sim))
    monkeypatch.setattr(_mindie_sim, "resolve", lambda *_: SimpleNamespace(
        parallel=SimpleNamespace(dp=1)))
    monkeypatch.setattr(_mindie_sim, "version", lambda _: "fixture")
    job = {"identity": policy["identity"], "steps": [
        {"phase": "prefill", "lengths": [16]}, {"phase": "decode", "lengths": [16]},
    ]}
    sim.predict.side_effect = [Mock(span_ms=7), ValueError(
        "vector_native_abi_unavailable:aclnnArgMax:rejected_unprobed")]
    row, = _mindie_sim.predict(job)
    assert row["phase"] == "prefill" and row["ms"] == 7
    assert job["gaps"] == [{"phase": "decode", "lengths": [16], "prefix": 0,
                            "reason": "vector_native_abi_unavailable", "operator": "aclnnArgMax"}]
    sim.predict.side_effect = ValueError("invalid deployment")
    with pytest.raises(ValueError, match="invalid deployment"):
        list(_mindie_sim.predict(job))


def test_parallel_cache_and_legacy_dp(task):
    plan, _, policy, case = task
    settings = plan["evaluation_settings"]
    policy["identity"].pop("dp", None)
    policy["identity"].pop("expert_parallel", None)
    case.pop("history")
    assert prepare.prepare(settings, case, cached=policy)["table"] == policy["table"]
    settings["conditions"]["effective_config"]["data_parallel_size"] = 2
    result = prepare.prepare(settings, dict(case, dp=2), cached=policy)
    assert not result["table"] and result["deferred"]["steps"] == case["steps"]
    assert _mindie_sim.compatible(settings["conditions"], result["identity"])
    assert not _mindie_sim.compatible(settings["conditions"], policy["identity"])
    config = settings["conditions"]["effective_config"]
    config["enable_expert_parallel"] = True
    assert not _mindie_sim.compatible(settings["conditions"], result["identity"])
    updated = prepare.prepare(settings, case, cached=dict(result, table=policy["table"]))
    assert updated["identity"]["expert_parallel"] and not updated["table"]


@pytest.mark.parametrize("change", [
    {"hardware_profile": "two-devices"},
    {"hardware_profile": {"parallelism": []}},
    {"hardware_profile": {"devices": 3, "parallelism": {"tp": 2}}},
    {"hardware_profile": {"parallelism": {"pp": 2}}},
    {"hardware_profile": {"parallelism": {"pp": True}}},
    {"pipeline_parallel_size": 1.0},
    {"hardware_profile": {"prefill": {}, "decode": {}}},
    {"hardware_profile": {"parallelism": {"dp": 2}}, "data_parallel_size": 1},
    {"hardware_profile": {"parallelism": {"expert_parallel": True}},
     "enable_expert_parallel": False},
    {"enable_expert_parallel": 1},
])
def test_invalid_parallel_deployment_is_not_simulated(task, change):
    plan, _, policy, case = task
    settings = plan["evaluation_settings"]
    settings["conditions"]["effective_config"].update(change)
    assert not _mindie_sim.compatible(settings["conditions"], policy["identity"])
    with pytest.raises(ValueError, match="parallel"):
        prepare.prepare(settings, case)


@pytest.mark.parametrize("args", [
    ["--data-parallel-size", "1"], [], ["-dp", "2", "-tp", "2"],
    ["-dp", "2", "--enable-expert-parallel"], ["-dp", "2", "--pipeline-parallel-size=2"],
    ["-dp", "invalid"], ["-dp", 2], None,
])
def test_unnamed_profile_rejects_conflicting_launch(task, tmp_path, args):
    plan, pending, _, case = task
    settings = plan["evaluation_settings"]
    conditions = settings["conditions"]
    conditions.update(topology="single-service", id="task", workload="decode", timing_scope="e2e")
    profile = conditions["effective_config"]["hardware_profile"] = {
        "devices": 2, "parallelism": {"tp": 1, "dp": 2, "pp": 1, "expert_parallel": False},
        "serve_args": ["--data-parallel-size", "2"],
    }
    settings["mindie_screening"] = prepare.prepare(settings, case)
    profile["serve_args"] = args
    _plan.validate_service_conditions(conditions)
    for cached in (None, settings["mindie_screening"]):
        with pytest.raises(ValueError, match="parallel"):
            prepare.prepare(settings, case, cached=cached)
    screening.begin(tmp_path, plan, pending, ["R1_kernel"])
    assert read(tmp_path, "s1")["s1"] == {"status": "skipped", "reason": "deployment_changed"}


@pytest.mark.parametrize("tp,dp,expert,engine,args,matches", [
    (1, 2, False, {"tensor_parallel_size": 2, "data_parallel_size": 1}, [], False),
    (2, 1, False, {"tensor_parallel_size": 2, "data_parallel_size": 1}, [], True),
    (2, 1, True, {"tensor_parallel_size": 2}, [], False),
    (2, 1, True, {"tensor_parallel_size": 2, "enable_expert_parallel": True}, [], True),
    (1, 1, False, {}, ["-ep"], False),
    (1, 1, False, {"enable_expert_parallel": True}, ["--no-enable-expert-parallel"], True),
    (1, 1, False, {}, [], True),
    (1, 2, False, {}, [], False),
    (1, 1, False, {"enable-expert-parallel": True}, [], False),
    (1, 1, False, {"enable-expert-parallel": True, "enable_expert_parallel": False}, [], False),
    (1, 1, True, {"enable_expert_parallel": True, "no-enable-expert-parallel": True}, [], False),
    (2, 1, False, {"tensor-parallel-size": 1, "tensor_parallel_size": 2}, [], False),
    (1, 1, False, {"data_parallel_size": 1, "data-parallel-size": 2}, [], False),
    (1, 1, False, {"pipeline_parallel-size": 2}, [], False),
    (1, 1, True, {"max-model-len": 4096}, ["-ep"], True),
    (1, 1, False, {"served_model_name": ["example", "--enable-expert-parallel"]}, [], False),
    (1, 1, False, {"served_model_name": ("example", "-ep")}, [], False),
    (1, 1, False, {"disable_log_stats": "--enable-expert-parallel"}, [], False),
    (1, 1, False, {"served_model_name=example": "--enable_expert_parallel"}, [], False),
    (1, 1, False, {"served_model_name": ["example", "-tp", "2"]}, [], False),
    (1, 1, False, {"served_model_name": ["example", "--data_parallel_size=2"]}, [], False),
    (1, 1, False, {"served_model_name": ["example", "-pp=2"]}, [], False),
    (1, 1, True, {"enable_expert_parallel": True,
                  "served_model_name": ["example", "--no-enable-expert-parallel"]}, [], False),
    (1, 1, False, {"served_model_name": ["example", "example-v2"]}, [], True),
    (1, 1, False, {"served_model_name": ("example", "alias--enable-expert-parallel"),
                   "seed": -1, "additional_config": {"name": "-ep"}}, [], True),
    (1, 1, False, {"served_model_name": "example --enable-expert-parallel"}, [], True),
    (1, 1, True, {"served_model_name": ["example", "alias"]}, ["--enable_expert_parallel"], True),
    (1, 1, False, {"enable_expert_parallel": True, "served_model_name": ["example", "alias"]},
     ["--no-enable-expert-parallel"], True),
])
def test_native_box_s1_launch(task, tmp_path, monkeypatch, tp, dp, expert, engine, args, matches):
    from inferrsi.box.repos.vllm_ascend.config import VllmAscendConfig
    from inferrsi.box.repos.vllm_common import NativeHttpVllmLab
    from inferrsi.harness.executor.serving.hardware import launch_parallelism

    lab = NativeHttpVllmLab(VllmAscendConfig("example", engine_args=engine), "fixture", None,
                            serve_args=tuple(args))
    launch = launch_parallelism(lab._argv(tmp_path / "env", tmp_path / "uds"))
    actual = (launch["tensor_parallel_size"], launch["data_parallel_size"],
              launch["pipeline_parallel_size"], launch.get("enable_expert_parallel", False))
    assert (actual == (tp, dp, 1, expert)) is matches

    plan, pending, _, case = task
    settings = plan["evaluation_settings"]
    conditions = settings["conditions"]
    conditions.update(topology="single-service", id="task", workload="decode", timing_scope="e2e")
    conditions["effective_config"]["hardware_profile"] = {
        "devices": tp * dp, "parallelism": {"tp": tp, "dp": dp, "pp": 1, "expert_parallel": expert},
        "serve_args": ["-tp", str(tp), "-dp", str(dp)] + (["-ep"] if expert else []),
    }
    case["tp"] = tp
    policy = settings["mindie_screening"] = json.loads(json.dumps(prepare.prepare(settings, case)))
    adapter = settings["box_adapter"] = {"native_serve": {
        "backend": "vllm_ascend", "engine_args": engine, "serve_args": args,
    }}
    _plan.validate_service_conditions(conditions, adapter=adapter)
    _plan.validate_mindie(settings)
    predict = Mock(wraps=prepare.predict)
    monkeypatch.setattr(prepare, "predict", predict)
    for cached in (None, policy):
        if matches:
            assert prepare.prepare(settings, case, cached=cached)["table"] == policy["table"]
        else:
            with pytest.raises(ValueError, match="parallel"):
                prepare.prepare(settings, case, cached=cached)
    assert predict.call_count == (1 if matches else 0)

    plan["box_round"] = {
        "adapter": adapter, "native_tensor_parallel_size": engine.get("tensor_parallel_size", 1),
    }
    settings["box_adapter"] = {"native_serve": {"engine_args": {"data_parallel_size": dp}}}
    pending["kind"] = "round"
    _admit(tmp_path, pending, {"scheduler.py": ["R2_scheduler"]})
    replay = Mock(return_value=[[[0, 1]]])
    monkeypatch.setattr(artifact_sandbox, "replay", replay)
    screening.Attempt(tmp_path, plan, pending, SimpleNamespace(reused=False))
    result = read(tmp_path, "s1")["s1"]
    if matches:
        assert result["status"] == "completed" and result["advice"] == "improvement"
        replay.assert_called_once()
    else:
        assert result == {"status": "skipped", "reason": "deployment_changed"}
        replay.assert_not_called()


@pytest.mark.parametrize("native", [
    {"engine_args": {"pipeline_parallel_size": 2}},
    {"engine_args": {"data_parallel_size": True}},
    {"engine_args": {"enable_expert_parallel": 0}},
    {"engine_args": {"tensor_parallel_size": 1, "tensor-parallel-size": 1}},
    {"engine_args": {"data_parallel_size=2": True}},
    {"engine_args": {"no_enable_expert_parallel": True}},
    {"engine_args": {"served_model_name": "--enable-expert-parallel"}},
    {"engine_args": {"served_model_name": ["example", "--enable-expert-paral"]}},
    {"engine_args": {"served_model_name": ["example", "--config", "extra.yaml"]}},
    {"engine_args": {"served_model_name": ["example", "--enable-expert-parallel"]},
     "serve_args": ["--no-enable-expert-parallel"]},
    {"engine_args": {"enable_expert_paral": True}},
    {"engine_args": {"disable_expert_parallel": True}},
    {"serve_args": ["--enable-expert-paral"]},
    {"engine_args": []}, {"serve_args": ["-tp", "bad"]}, {"pd": {}},
])
def test_invalid_native_box_s1_launch(task, native):
    plan, _, policy, case = task
    settings = plan["evaluation_settings"]
    settings["box_adapter"] = {"native_serve": native}
    with pytest.raises(ValueError, match="parallel"):
        prepare.prepare(settings, case, cached=policy)


@pytest.mark.parametrize("flags,expert", [
    (["-ep", "--disable-expert-parallel"], False),
    (["--disable_expert_parallel", "-ep"], True),
    (["--additional-config.threshold", "-0.5", "-ep"], True),
    (["--served-model-name", "_ep", "__enable_expert_parallel"], False),
])
def test_native_box_s1_trailing_args(task, flags, expert):
    plan, _, _, case = task
    settings = plan["evaluation_settings"]
    settings["box_adapter"] = {"native_serve": {"serve_args": flags}}
    settings["conditions"]["effective_config"]["enable_expert_parallel"] = expert
    assert prepare.prepare(settings, case)["identity"]["expert_parallel"] is expert


@pytest.mark.parametrize("native", [True, False, "split"])
@pytest.mark.parametrize("tag, matches", [("--additional-config.tag", False),
                                          ("--additional-config.tag=demo", True)])
def test_dotted_option_before_ep_override(task, tmp_path, monkeypatch, native, tag, matches):
    plan, pending, _, case = task
    settings = plan["evaluation_settings"]
    settings["conditions"]["runtime"] = "vllm-ascend"
    profile = settings["conditions"]["effective_config"]["hardware_profile"] = {
        "devices": 2, "parallelism": {"tp": 2}, "serve_args": ["-tp", "2"],
    }
    case["tp"] = 2
    args = profile["serve_args"]
    if native:
        adapter = settings["box_adapter"] = {"native_serve": {
            "engine_args": {"tensor_parallel_size": 2}, "serve_args": [],
        }}
        args = adapter["native_serve"]["serve_args"]
        plan["box_round"] = {"adapter": adapter, "native_tensor_parallel_size": 2}
    if native == "split":
        names = ["example", "--additional-config.tag=demo"]
        adapter["native_serve"]["engine_args"].update(
            enable_expert_parallel=True, compilation_config={}, additional_config={},
            served_model_name=names,
        )
        args.append("--no-enable-expert-parallel")
    else:
        args.extend(["-ep", "--additional-config.tag=demo", "--no-enable-expert-parallel"])
    policy = settings["mindie_screening"] = prepare.prepare(settings, case)
    if native == "split":
        names[-1] = tag
    else:
        args[-2] = tag
    replay = Mock(return_value=[[[0, 1]]])
    monkeypatch.setattr(artifact_sandbox, "replay", replay)
    for cached in (None, policy):
        if matches:
            assert prepare.prepare(settings, case, cached=cached)["table"] == policy["table"]
        else:
            with pytest.raises(ValueError, match="parallel"):
                prepare.prepare(settings, case, cached=cached)
    screening.begin(tmp_path, plan, pending, ["R2_scheduler"], box=bool(native))
    result = read(tmp_path, "s1")["s1"]
    if matches:
        assert result["status"] == "completed" and result["advice"] == "improvement"
        replay.assert_called_once()
    else:
        assert result == {"status": "skipped", "reason": "deployment_changed"}
        replay.assert_not_called()


@pytest.mark.parametrize("engine,changed,matches", [
    ({"enable_expert_parallel": False}, False, True),
    ({"enable_expert_parallel": True}, False, False),
    ({"enable_expert_parallel": True}, True, False),
    ({"served_model_name": ["example", "--enable-expert-parallel"]}, False, False),
    ({"served_model_name": ["example", "alias"]}, False, True),
])
def test_native_box_s1_registered_profile(task, tmp_path, monkeypatch, engine, changed, matches):
    from inferrsi.harness.records import service_io

    plan, pending, policy, case = task
    settings = plan["evaluation_settings"]
    case.pop("history")
    settings["mindie_screening"] = prepare.prepare(settings, case)
    profile = {"round_qualification": "fixture", "native_serve": {"engine_args": engine}}
    plan["box_round"] = {
        "registration": service_io.box_profile_registration(profile),
        "native_tensor_parallel_size": 1,
    }
    if changed:
        engine.clear()
    path = tmp_path / service_io.ROUND_PROFILE_PATH
    path.parent.mkdir()
    path.write_text(json.dumps(profile))
    worker = Mock(return_value={"table": policy["table"]})
    monkeypatch.setattr(screening, "_prepare_missing", worker)
    screening.record_full_run(tmp_path, plan, pending["parent"], "cold", 100, 20)
    screening.begin(tmp_path, plan, pending, ["R1_kernel"], box=True)
    result = read(tmp_path, "s1")["s1"]
    if not matches:
        worker.assert_not_called()
        assert result == {"status": "skipped", "reason": "deployment_changed"}
    else:
        worker.assert_called_once()
        assert result["status"] == "completed"


def test_non_box_fallback_ignores_inactive_adapter(task, tmp_path):
    plan, pending, _, _ = task
    adapter = {"native_serve": {"engine_args": {"tensor_parallel_size": 2}}}
    plan["evaluation_settings"]["box_adapter"] = adapter
    plan["box_round"] = {"adapter": adapter, "native_tensor_parallel_size": 2}
    screening.begin(tmp_path, plan, pending, ["R1_kernel"], box=False)
    assert read(tmp_path, "s1")["s1"]["status"] == "completed"


@pytest.mark.parametrize("field,value", [("tp", 1.0), ("dp", True), ("expert_parallel", 0)])
def test_parallel_identity_requires_exact_types(task, field, value):
    plan, _, policy, case = task
    settings = plan["evaluation_settings"]
    identity = {**policy["identity"], field: value}
    assert not _mindie_sim.compatible(settings["conditions"], identity)
    case.pop("history")
    assert not prepare.prepare(settings, case, cached=dict(policy, identity=identity))["table"]


@pytest.mark.parametrize("phase", ["prefill", "decode"])
@pytest.mark.parametrize("lengths", [(128, 96, 64), (128,)])
def test_dp_predicts_one_global_batch(monkeypatch, phase, lengths):
    @dataclass
    class Request:
        request_views: tuple = ()

    sim = Mock()
    sim.PrefillRequest.return_value = sim.DecodeRequest.return_value = Request()
    distributed = SimpleNamespace(requests_by_replica=((0, lengths[::2]), (1, lengths[1::2])))
    implicit = SimpleNamespace(request_views=lengths,
                               requests_by_replica=((0, lengths), (1, lengths)))
    duplicated = SimpleNamespace(request_views=lengths * 2)
    sim.resolve_step.side_effect = [implicit, distributed, implicit, implicit, duplicated]
    sim.predict.return_value.span_ms = 7
    scenario = SimpleNamespace(parallel=SimpleNamespace(dp=2))
    monkeypatch.setitem(sys.modules, "mindie_agent", SimpleNamespace(sim=sim))
    monkeypatch.setattr(_mindie_sim, "resolve", lambda *_: scenario)
    monkeypatch.setattr(_mindie_sim, "version", lambda _: "fixture")
    job = {"identity": {"version": "fixture"},
           "steps": [{"phase": phase, "lengths": list(lengths), "prefix": 4}]}
    row, = _mindie_sim.predict(job)
    assert row["ms"] == 7 and row["lengths"] == list(lengths) and row["prefix"] == 4
    sim.resolve_step.assert_called_with(scenario, Request(lengths))
    sim.predict.assert_called_once_with(distributed)
    with pytest.raises(ValueError, match="batch placement"):
        list(_mindie_sim.predict(job))
    with pytest.raises(ValueError, match="batch size"):
        list(_mindie_sim.predict(job))
    sim.predict.assert_called_once()


@pytest.mark.parametrize("dp", [True, 0, -1, 1.5])
def test_invalid_dp_never_reaches_sdk(task, dp):
    plan, _, policy, case = task
    settings = plan["evaluation_settings"]
    with pytest.raises(ValueError, match="parallel"):
        prepare.prepare(settings, dict(case, dp=dp))
    policy["identity"]["dp"] = dp
    with pytest.raises(ValueError, match="Invalid MindIE"):
        _plan.validate_mindie(settings)


def test_profiler_requires_a_unique_compatible_capture(task):
    plan, _, _, case = task
    settings = plan["evaluation_settings"]
    row = {"family": "rmsnorm", "obs_kernel_name": None, "match_status": "matched",
           "occurrence_key": [0, 1, 0, "rmsnorm"], "obs_duration_us": 9, "pred_duration_us": 7}
    report = {"outcome": "succeeded", "payload": {
        "sku_id": case["sku"], "capture_uri": "capture://test", "layer1_ops": [row],
        "driver_version": "fixture",
        "schema_version": "mindie-profiler.reconciliation-report/3",
        "disjoint_from_fit_lineage": True}}
    policy = prepare.prepare(settings, case, report=report)
    assert policy["hotspot"]["observed_us"] == 9
    assert not policy.get("short_measurement")
    settings["mindie_screening"] = dict(policy, short_measurement=True)
    _plan.validate_mindie(settings)
    del report["payload"]["driver_version"]
    with pytest.raises(ValueError, match="Profiler"):
        prepare.prepare(settings, case, report=report)
    report["payload"]["driver_version"] = "fixture"
    report["payload"]["layer1_ops"].append(row)
    with pytest.raises(ValueError, match="single selected"):
        prepare.prepare(settings, case, report=report)
    key = [0, 0, 0, "s0.l5.norm"]
    report["payload"]["layer1_ops"][1] = dict(row, occurrence_key=key, obs_duration_us=12)
    settings["conditions"]["effective_config"]["occurrence_key"] = key
    selected = prepare.prepare(settings, case, report=report)
    assert selected["hotspot"]["observed_us"] == 12
    settings["mindie_screening"] = dict(selected, short_measurement=True)
    _plan.validate_mindie(settings)
    selected["hotspot"]["occurrence"] = row["occurrence_key"]
    with pytest.raises(ValueError, match="Incompatible"):
        _plan.validate_mindie(settings)
    report["payload"]["layer1_ops"].append(report["payload"]["layer1_ops"][1])
    with pytest.raises(ValueError, match="single selected"):
        prepare.prepare(settings, case, report=report)
    report["payload"]["capture_uri"] = "another"
    with pytest.raises(ValueError, match="Profiler"):
        prepare.prepare(settings, case, report=report)


@pytest.mark.parametrize("parallel", [False, True])
def test_cpu_replay_and_recovery(task, tmp_path, parallel):
    plan, pending, _, case = task
    if parallel:
        settings = plan["evaluation_settings"]
        settings["conditions"]["effective_config"].update(
            tensor_parallel_size=2, data_parallel_size=2, enable_expert_parallel=True,
        )
        del case["tp"]
        settings["mindie_screening"] = prepare.prepare(settings, case)
    screening.begin(tmp_path, plan, pending, ["R2_scheduler"])
    result = read(tmp_path, "s1")["s1"]
    if result.get("reason") == "cpu_isolation_unavailable":
        pytest.skip("This host does not support the bubblewrap boundary")
    assert result["window_ms"] == 7 and result["parent_ms"] == 10
    assert result["advice"] == "improvement"
    screening.begin(tmp_path, plan, pending, ["R1_kernel"])
    assert read(tmp_path, "s1")["s1"] == result


def test_s1_expired_budget_starts_no_sandbox(monkeypatch, tmp_path):
    start = Mock()
    monkeypatch.setattr(artifact_sandbox.subprocess, "Popen", start)
    deadline = time.monotonic()
    assert artifact_sandbox._invoke(tmp_path, probe=True, deadline=deadline) is None
    assert artifact_sandbox._invoke(tmp_path, [], deadline=deadline) is None
    start.assert_not_called()


@pytest.mark.parametrize("expired,reason", [
    (True, "deadline"), (False, "cpu_isolation_unavailable"),
])
def test_s1_preflight_failure_reason(task, tmp_path, monkeypatch, expired, reason):
    plan, pending, _, _ = task
    clock = Mock(return_value=time.monotonic())
    monkeypatch.setattr(screening, "time", SimpleNamespace(monotonic=clock, time=time.time))

    def fail_preflight(work, *, probe, deadline):
        assert probe
        if expired:
            clock.return_value = deadline
        return None

    monkeypatch.setattr(artifact_sandbox, "_invoke", fail_preflight)
    screening.begin(tmp_path, plan, pending, ["R2_scheduler"])
    result = read(tmp_path, "s1")["s1"]
    assert result["status"] == "inconclusive" and result["advice"] == "unknown"
    assert result["reason"] == reason


@pytest.mark.parametrize("batches,reason", [
    ([[0, 0]], "unavailable_input"), ([[0]], "unavailable_input"),
    (None, "missing_decisions"), ([[1, 0]], "uncovered_window"),
])
def test_no_advice_on_unverified_work(task, tmp_path, monkeypatch, batches, reason):
    plan, pending, policy, _ = task
    if reason == "uncovered_window":
        policy["table"].pop()
    monkeypatch.setattr(artifact_sandbox, "replay", lambda *args, **kwargs: [batches])
    screening.begin(tmp_path, plan, pending, ["R2_scheduler"])
    result = read(tmp_path, "s1")["s1"]
    assert result["reason"] == reason and result["advice"] == "unknown"


@pytest.mark.parametrize("condition,reason", [
    ("hot", "hot_switch"), ("gpu", "deployment_changed"),
    ("parallel", "deployment_changed"), ("model", "deployment_changed"),
    ("unknown-input", "deployment_changed"), ("missing_soc", "deployment_changed"),
    ("quantization", "deployment_changed"), ("kv_cache_dtype", "deployment_changed"),
    ("no_history", "insufficient_budget"), ("over_budget", "insufficient_budget"),
])
def test_skip_before_dispatch(task, tmp_path, monkeypatch, condition, reason):
    plan, pending, policy, _ = task
    if condition == "gpu":
        pending["conditions"]["runtime"] = "CUDA"
    if condition == "unknown-input":
        pending["conditions"]["runtime"] = condition
    if condition == "missing_soc":
        del pending["conditions"]["effective_config"]["soc"]
    if condition in ("quantization", "kv_cache_dtype"):
        pending["conditions"]["effective_config"][condition] = "int8"
    if condition == "parallel":
        pending["conditions"]["effective_config"]["hardware_profile"] = {"parallelism": {"tp": 2}}
    if condition == "model":
        pending["conditions"]["model"] = "unrelated"
    if condition == "no_history":
        policy["history"] = {}
    if condition == "over_budget":
        policy["preparation_seconds"] = 101
    monkeypatch.setattr(screening, "_prediction", lambda *args: pytest.fail("dispatched"))
    screening.begin(tmp_path, plan, pending, ["R2_scheduler"], hot=condition == "hot")
    assert read(tmp_path, "s1")["s1"] == {"status": "skipped", "reason": reason}
    assert not screening.short_measurement(tmp_path, plan, pending, leased=True,
                                           deadline=time.monotonic() + 10)
    assert read(tmp_path, "s3")["reason"] == reason


def test_reference_without_parent_skips_prediction(task, tmp_path):
    plan, pending, _, _ = task
    screening.begin(tmp_path, plan, dict(pending, parent=None), ["R1_kernel"])
    assert not (tmp_path / ".private/mindie/first/s1.json").exists()


def test_startup_budget_uses_only_comparable_time(task, tmp_path):
    plan, pending, policy, _ = task
    policy.update(history={}, preparation_seconds=10)
    screening.record_full_run(tmp_path, plan, pending["parent"], "cold", 100, 20)
    _, _, group = screening._series(tmp_path, plan, pending)
    assert screening._budget(group, policy, "cold") == 9
    assert screening._budget(group, policy, "warm") == 1
    policy["history"]["warm"] = [30]
    assert screening._budget(group, policy, "warm") == 2


def test_early_exit_reports_actual_preparation_cost(task, tmp_path):
    plan, pending, policy, _ = task
    policy["preparation_seconds"] = 15
    screening.begin(tmp_path, plan, pending, ["R1_kernel"])
    screening.begin(tmp_path, plan, dict(pending, attempt_id="switch"), [], hot=True)
    row, = account.costs(tmp_path)
    assert row["over_budget"] and row["actual_share_seconds"] == 15
    screening.begin(tmp_path, plan, dict(pending, attempt_id="second"), ["R1_kernel"])
    assert all(row["actual_share_seconds"] == 7.5 for row in account.costs(tmp_path))


@pytest.mark.parametrize("name,field,value", [
    ("reference", "attempt_id", None), ("reference", "compute_s", -1),
    ("s3", "parent_id", None), ("s3", "snapshot_id", "other"),
    ("s3", "parent_s", None), ("s3", "parent_s", 0), ("s3", "parent_s", "unknown"),
])
def test_incomplete_comparison_preserves_report(task, tmp_path, name, field, value):
    plan, pending, _, _ = task
    screening.begin(tmp_path, plan, pending, ["R1_kernel"])
    screening.record_full_run(tmp_path, plan, pending, "cold", 20, 10, compute_s=0.4)
    directory = tmp_path / ".private/mindie/first"
    measurement = dict(status="completed", attempt_id="first", parent_id="base",
                       snapshot_id="snapshot", parent_s=0.5)
    (directory / "s3.json").write_text(json.dumps(measurement))
    record = read(tmp_path, name)
    if value is None:
        del record[field]
    else:
        record[field] = value
    (directory / f"{name}.json").write_text(json.dumps(record))
    row, = account.costs(tmp_path)
    assert row["s3"] == "completed" and row["s4_compute_relative_change"] is None


def test_full_history_includes_unselected_and_separates_deployments(task, tmp_path):
    plan, pending, policy, _ = task
    policy.update(history={}, preparation_seconds=0)
    screening.record_full_run(tmp_path, plan, pending["parent"], "cold", 100, 40)
    for i in range(3):
        run = dict(pending, attempt_id=str(i))
        screening.record_full_run(tmp_path, plan, run, "cold", 20, 10)
    screening.record_full_run(tmp_path, plan, dict(pending, attempt_id="warm"), "warm", 5, 2)
    _, _, group = screening._series(tmp_path, plan, pending)
    assert screening._budget(group, policy, "cold") == 2
    assert screening._budget(group, policy, "warm") == 0.5
    changed = dict(pending, conditions=dict(pending["conditions"], model="other"))
    _, _, group = screening._series(tmp_path, plan, changed)
    assert screening._budget(group, policy, "cold") == 0


def test_no_history_defers_missing_costs_and_keeps_zero_use_bill(task, tmp_path, monkeypatch):
    plan, pending, policy, case = task
    monkeypatch.setattr(prepare, "predict", lambda *_: pytest.fail("unbounded setup"))
    case.pop("history")
    deferred = prepare.prepare(plan["evaluation_settings"], case)
    assert deferred["table"] == [] and deferred["deferred"]["steps"] == case["steps"]
    assert prepare.prepare(plan["evaluation_settings"], case, cached=policy)["table"]
    policy.update(history={"cold": [0.3]}, preparation_seconds=2)
    screening.begin(tmp_path, plan, pending, ["R1_kernel"])
    row, = account.costs(tmp_path)
    assert row["consumers"] == 0 and row["unamortized_seconds"] == 2
    assert row["over_budget"]


@pytest.mark.parametrize("level", [None, "l0", "l1", "multistage", "legacy"])
def test_baseline_only_creates_advisory_in_multistage(task, tmp_path, monkeypatch, level):
    from inferrsi.harness.manager import _service_stages as stages

    plan, pending, _, _ = task
    plan["candidate_pre_check"] = level
    if level == "legacy":
        plan["candidate_pre_check"] = "multistage"
        del plan["mindie_history_by_epoch"]
    execute = Mock()
    monkeypatch.setattr(stages.executor, "execute_service_attempt", execute)
    monkeypatch.setattr(stages, "resolve_box_lease_dir", lambda: tmp_path)
    for kind, ref in (("baseline", None), ("final", "final_baseline"), ("refresh", "initial"),
                      ("refresh", "stage_baseline"), ("refresh", "parent"),
                      ("refresh", "stage_parent")):
        job = dict(pending, kind=kind, reference_kind=ref)
        stages.execute_attempt(tmp_path, tmp_path, plan, job, time.time() + 5)
        expected = (
            kind == "baseline" and level in ("multistage", "legacy")
            or level == "multistage" and ref in ("initial", "stage_baseline")
        )
        assert ("advisory" in execute.call_args.kwargs) == expected


def test_only_baseline_prepares_deferred_table(task, tmp_path, monkeypatch):
    plan, pending, policy, case = task
    settings = plan["evaluation_settings"]
    case.pop("history")
    settings["mindie_screening"] = deferred = prepare.prepare(settings, case)
    _plan.validate_mindie(settings)
    worker = Mock(return_value={"table": policy["table"]})
    monkeypatch.setattr(screening, "_prepare_missing", worker)
    for attempt in (pending["parent"], pending["parent"], dict(pending, kind="round")):
        screening.record_full_run(tmp_path, plan, attempt, "cold", 20, 10,
                                  deadline=time.time() + 30)
    worker.assert_called_once()
    screening.begin(tmp_path, plan, pending, ["R1_kernel"])
    assert screening._series(tmp_path, plan, pending)[2]["prepared"]["table"] == policy["table"]
    assert not read(tmp_path, "s1")["s1"]["comparable"]
    refreshed = dict(pending, attempt_id="next", reference_epoch=1)
    _, _, group = screening._series(tmp_path, plan, refreshed)
    assert screening._budget(group, deferred, "cold") == 0
    baseline = dict(pending["parent"], attempt_id="refresh-baseline", reference_epoch=1,
                    kind="refresh", reference_kind="initial")
    screening.record_full_run(tmp_path, plan, baseline, "cold", 20, 10,
                              deadline=time.time() + 30)
    assert worker.call_count == 2
    screening.begin(tmp_path, plan, dict(refreshed, parent=baseline), ["R1_kernel"])
    bills = account.costs(tmp_path)
    assert {row["reference_epoch"] for row in bills} == {0, 1}
    assert all(row["consumers"] == 1 for row in bills)


@pytest.mark.parametrize("cleanup", [False, None, True])
def test_offline_preparation_requires_verified_cleanup(monkeypatch, cleanup):
    from inferrsi.harness.executor import local_process

    worker = Mock(return_value={"status": "timeout", "cleanup_verified": cleanup})
    monkeypatch.setattr(local_process, "execute_command", worker)
    case = {"identity": {}, "steps": [], "budget_seconds": 1}
    if cleanup:
        assert prepare.predict(case) == [] and case["unavailable"] == "preparation_timeout"
        assert worker.call_args.args[0][3] == _mindie_sim.__file__
    else:
        with pytest.raises(RuntimeError, match="cleanup"):
            prepare.predict(case)


@pytest.mark.parametrize("cleanup", [False, None])
@pytest.mark.parametrize("refresh", [False, True])
def test_unverified_cpu_cleanup_preserves_baseline(task, tmp_path, monkeypatch, cleanup, refresh):
    from inferrsi.harness.executor import local_process
    from inferrsi.harness.manager import _service_stages

    plan, pending, _, case = task
    settings = plan["evaluation_settings"]
    case.pop("history")
    settings["mindie_screening"] = prepare.prepare(settings, case)
    worker = Mock(return_value={"status": "completed", "cleanup_verified": cleanup})
    monkeypatch.setattr(local_process, "execute_command", worker)
    owner = job = pending["parent"]
    if refresh:
        owner = {"kind": "refresh", "attempt_id": "refresh", "reference_epoch": 1}
        job = dict(owner, reference_kind="initial", attempt_id="refresh-baseline",
                   conditions=pending["conditions"])
    baseline = screening.Attempt(tmp_path, plan, job, None)
    baseline.service, baseline.ready, baseline.cleaned = 10, 20, 30
    record = {"cleanup_verified": True, "measurements": pending["parent"]["measurements"]}
    deadline = time.time() + 30
    baseline.finish(record, deadline)
    baseline.finish(record, deadline)
    assert _service_stages.preparation_pending(tmp_path, owner)
    worker.assert_called_once()
    assert record["cleanup_verified"] is True
    history = json.loads((tmp_path / ".private/mindie/history.json").read_bytes())
    group, = history["groups"]
    assert group["cold"] == [20] and group["steady"] == [10]
    assert group["prepared"] == {"unavailable": "preparation_cleanup_unverified"}


@pytest.mark.parametrize("recipe,method,weight,kv", [
    ("W4A8", "w4a8", "int4", "bf16"),
    ("w8a8", "w8a8", "int8", "bf16"),
    ("w4a8c8", "w4a8", "int4", "int8"),
    ("W8A8C8", "w8a8", "int8", "int8"),
    ("w4a8_dynamic", "w4a8_dynamic", "int4", "bf16"),
    ("w8a8_static", "w8a8_static", "int8", "bf16"),
    ("w8a8_dynamic", "w8a8_dynamic", "int8", "bf16"),
])
def test_quantized_deployment(task, recipe, method, weight, kv):
    _, _, policy, _ = task
    identity = policy["identity"]
    conditions = identity["conditions"]
    conditions.update(model=f"models/Example-{recipe}", precision="bfloat16")
    conditions["effective_config"].update(quantization=recipe, kv_cache_dtype="auto",
                                           engram_cpu_offload=True)
    sim = Mock()
    scenario = sim.resolve_scenario.return_value
    scenario.hardware = SimpleNamespace(sku=identity["sku"], num_devices=1)
    scenario.model_spec.name = identity["model"]
    scenario.parallel = SimpleNamespace(tp=1, world_size=1, dp=1, ep=1, pp=1)
    scenario.spec.env.cann_version = "9.2.1"
    scenario.spec.opt.engram_cpu_offload = True
    scenario.quant = SimpleNamespace(quant_method=method, weight_dtype=weight,
                                     expert_weight_dtype=weight, activation_dtype="bf16",
                                     quant_activation_dtype="int8", kv_cache_dtype=kv)
    assert _mindie_sim.resolve(sim, identity) is scenario
    sim.OptimizationSpec.assert_called_once_with(quant=method, kv_cache_dtype=kv,
                                                  engram_cpu_offload=True)
    for field, value in vars(scenario.quant).copy().items():
        setattr(scenario.quant, field, "other")
        with pytest.raises(ValueError, match="different deployment"):
            _mindie_sim.resolve(sim, identity)
        setattr(scenario.quant, field, value)
    conditions["effective_config"]["engram_cpu_offload"] = False
    with pytest.raises(ValueError, match="different deployment"):
        _mindie_sim.resolve(sim, identity)


def test_quantized_identity_and_cache(task):
    plan, _, policy, case = task
    settings = json.loads(json.dumps(plan["evaluation_settings"]))
    conditions = settings["conditions"]
    config = conditions["effective_config"]
    conditions["precision"] = "W4A8"
    config["kv_cache_dtype"] = "int8"
    assert _mindie_sim.compatible(conditions, policy["identity"])
    case.pop("history")
    assert prepare.prepare(settings, case, cached=policy)["table"] == []
    for recipe, kv in [("w8a8", "auto"), ("none", "auto"), ("w4a8", "fp8")]:
        config.update(quantization=recipe, kv_cache_dtype=kv)
        assert not _mindie_sim.compatible(conditions, policy["identity"])
    conditions["precision"] = "bf16"
    config.update(quantization="w4a8c8", kv_cache_dtype="bf16")
    assert not _mindie_sim.compatible(conditions, policy["identity"])
    conditions["model"] = "example-w4a8"
    config["kv_cache_dtype"] = "auto"
    assert not _mindie_sim.compatible(conditions, policy["identity"])
    config.update(quantization="w4a8", kv_cache_dtype="int8")
    assert _mindie_sim.compatible(conditions, policy["identity"])
    conditions["model"] = "example-w8a8"
    assert not _mindie_sim.compatible(conditions, policy["identity"])


def test_resolved_precision_must_match_the_requested_deployment(task):
    plan, _, _, case = task
    plan["evaluation_settings"]["conditions"]["precision"] = "fp32"
    policy = prepare.prepare(plan["evaluation_settings"], case)
    sim = Mock()
    sim.resolve_scenario.return_value = SimpleNamespace(
        hardware=SimpleNamespace(sku="Ascend910_9362", num_devices=1),
        model_spec=SimpleNamespace(name="example"),
        parallel=SimpleNamespace(tp=1, world_size=1, dp=1, ep=1, pp=1),
        quant=SimpleNamespace(quant_method="bf16", weight_dtype="bf16",
                              activation_dtype="bf16", kv_cache_dtype="bf16"),
    )
    with pytest.raises(ValueError, match="different deployment"):
        _mindie_sim.resolve(sim, policy["identity"])
    sim.OptimizationSpec.assert_called_once_with(quant="fp32", kv_cache_dtype="fp32")
    sim.RuntimeEnv.assert_called_once_with(cann_version="9.2.1")


@pytest.mark.parametrize("active", [True, False])
def test_s3_supervisor_interrupts_slow_child_and_requires_release(task, tmp_path, active):
    plan, pending, _, _ = task
    plan["python"] = sys.executable
    protocol = tmp_path / "frozen/protocol"
    protocol.mkdir(parents=True)
    (protocol / "kernel.py").write_text(
        "import os, pathlib, time\n"
        "root = pathlib.Path(os.environ['INFERRSI_RESULT_PATH']).parent\n"
        f"if {active}: (root / 'device-active').touch()\n"
        "(root / 'started').touch()\ntime.sleep(10)\n(root / 'finished').touch()\n"
    )
    job = {"parent_s": 0.001}

    def run():
        return screening._dispatch(tmp_path, plan, pending, job, time.monotonic() + 0.6,
                                   os.environ.copy(), None)

    if active:
        with pytest.raises(screening.UnverifiedDevice):
            run()
        with pytest.raises(screening.UnverifiedDevice):
            screening.short_measurement(tmp_path, plan, pending, leased=True,
                                        deadline=time.monotonic() + 5)
    else:
        assert run()["reason"] == "timeout"
    worker = tmp_path / ".private/mindie/first/worker"
    assert (worker / "started").exists() and not (worker / "finished").exists()


@pytest.mark.parametrize("fault", ["previous_worker", "interrupted", "missing_cleanup"])
def test_s3_supervisor_loss_is_not_a_prediction_gap(task, tmp_path, monkeypatch, fault):
    from inferrsi.harness.executor import local_process

    plan, pending, policy, _ = task
    plan["python"] = sys.executable
    policy.update(short_measurement=True, hotspot={"operator": "rmsnorm"})
    pending["kind"] = "round"
    screening.begin(tmp_path, plan, pending, ["R1_kernel"])

    def interrupted(command, directory, trial, deadline, **kwargs):
        if fault == "missing_cleanup":
            return {"status": "completed", "returncode": 0}
        trial.mkdir()
        raise OSError("Lost supervisor")

    if fault == "previous_worker":
        (tmp_path / ".private/mindie/first/worker").mkdir()
    monkeypatch.setattr(local_process, "execute_command", interrupted)
    record = {}
    attempt = screening.Attempt(tmp_path, plan, pending, None)
    with pytest.raises(screening.UnverifiedDevice):
        attempt.prechecked(True, True, time.monotonic() + 10, {}, None, record)
    assert record == {"failed_stage": "s3", "cleanup_verified": False}


def test_s3_advisory_storage_fault_preserves_s2(task, tmp_path, monkeypatch):
    plan, pending, policy, _ = task
    policy.update(short_measurement=True, hotspot={"operator": "rmsnorm"})
    pending["kind"] = "round"
    screening.begin(tmp_path, plan, pending, ["R1_kernel"])
    call = Mock(return_value={"status": "completed"})
    monkeypatch.setattr(screening, "_dispatch", call)
    monkeypatch.setattr(screening, "durable_write_json", Mock(side_effect=OSError("storage")))
    record = {"steps": [{"id": "precheck", "status": "completed"}]}
    attempt = screening.Attempt(tmp_path, plan, pending, None)
    attempt.prechecked(True, True, time.monotonic() + 10, {}, None, record)
    call.assert_called_once()
    assert record == {"steps": [{"id": "precheck", "status": "completed"}]}


@pytest.mark.parametrize("missing", ["lease", "parent", "time", "scope", "epoch", "old_s1"])
def test_s3_requires_live_device_parent_and_budget(task, tmp_path, missing):
    plan, pending, policy, _ = task
    policy.update(short_measurement=True, hotspot={"operator": "rmsnorm"})
    screening.begin(tmp_path, plan, pending, ["R1_kernel"])
    if missing == "parent":
        pending["parent"]["measurements"]["values"].clear()
    if missing == "scope":
        pending["pre_check"]["snapshot_id"] = "different"
    if missing == "epoch":
        pending["reference_epoch"] = 1
    if missing == "old_s1":
        info = read(tmp_path, "s1")
        del info["reference_epoch"]
        (tmp_path / ".private/mindie/first/s1.json").write_text(json.dumps(info))
    assert not screening.short_measurement(
        tmp_path, plan, pending, leased=missing != "lease",
        deadline=time.monotonic() + (1 if missing == "time" else 10),
    )
    assert read(tmp_path, "s3")["status"] == "skipped"
