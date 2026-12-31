import json
import subprocess
import sys
import time
from copy import deepcopy
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from mindie_screening import account, prepare

from inferrsi.harness.executor import artifact_sandbox
from inferrsi.harness.executor.serving import _mindie as screening
from inferrsi.harness.executor.serving import _mindie_effects, _mindie_ops, _mindie_sim, _plan
from inferrsi.harness.records import service_io
from inferrsi.harness.records.atomic_json import durable_write_json
from tests.harness.test_mindie_screening import _admit, read
from tests.harness.test_mindie_screening import task as task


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
            key = (0, 0, rank, prefix + op)
            kernels.append(SimpleNamespace(
                occurrence_key=key, inputs=inputs, outputs=outputs, input_ports=ports,
                stream_id=stream, source_logical_ids=(key[-1],),
                abi_binding=SimpleNamespace(aclnn_symbol=symbol),
            ))
            costs.append(SimpleNamespace(occurrence_key=key, duration_us=100, exposed_us=90,
                                         link_bytes=0, compute_ops=512, hbm_total_bytes=256))
            nodes.append(SimpleNamespace(
                stage="physical_kernel", node_id=f"r0:s0:i{rank}:{key[-1]}",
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
    _mindie_ops.validate(dict(identity={"tp": 1}, table=[row], operator_table=[info]))
    monkeypatch.setattr(_mindie_ops, "_MAX_BYTES", 400)
    summaries = []
    _mindie_ops.retain(summaries, info, 0)
    assert summaries[0]["reason"] == "operator_summary_limit" and not summaries[0]["groups"]
    assert _mindie_ops.summarize(SimpleNamespace(), row)["reason"] == "missing_physical_plan"


def test_retaining_operator_rows_only_serializes_the_new_row(monkeypatch, tmp_path):
    size = service_io.receipt_bytes
    measured = Mock(wraps=size)
    monkeypatch.setattr(service_io, "receipt_bytes", measured)
    table, used = [], 0
    for i in range(_mindie_ops.STEP_LIMIT + 1):
        used = _mindie_ops.retain(table, dict(lengths=[i + 1], groups=[], reason="缺失"), used)
    assert len(table) == _mindie_ops.STEP_LIMIT
    path = tmp_path / "operators.json"
    durable_write_json(path, table)
    assert path.stat().st_size == size(table) <= used <= _mindie_ops._MAX_BYTES
    assert all(len(call.args[0]) == 1 for call in measured.call_args_list)


def test_unsupported_sdk_metadata_preserves_step_cost(task, monkeypatch):
    _, _, policy, _ = task
    step = _operator_step("o_proj")
    step.span_ms, step.dominant_bottleneck = 7, "compute"
    step.calibration = SimpleNamespace(status="uncalibrated")
    step.physical_plan.kernels_by_rank[0][1][0].source_logical_ids = (Mock(),)
    sim = Mock()
    sim.predict.return_value = step
    monkeypatch.setitem(sys.modules, "mindie_agent", SimpleNamespace(sim=sim))
    monkeypatch.setattr(_mindie_sim, "resolve", lambda *_: SimpleNamespace(
        parallel=SimpleNamespace(dp=1)))
    monkeypatch.setattr(_mindie_sim, "version", lambda _: "fixture")
    job = dict(identity=policy["identity"], steps=policy["table"][:1], operator_table=[])
    row, = _mindie_sim.predict(job)
    assert row["ms"] == 7 and job["operator_table"][0]["reason"] == "unsupported_plan"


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


def _tp2(task):
    plan, _, _, case = task
    settings = plan["evaluation_settings"]
    settings["conditions"]["effective_config"]["hardware_profile"] = {
        "devices": 2, "parallelism": {"tp": 2, "dp": 1, "expert_parallel": False},
        "serve_args": ["-tp", "2"],
    }
    policy = settings["mindie_screening"] = prepare.prepare(settings, dict(case, tp=2))
    return plan, task[1], policy, case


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
    split_qkv_rmsnorm_mrope(x)
    ascend_qsa_shared_dynamic_quant(x)

def _attention_mm_ar(x):
    torch_npu.npu_mm_all_reduce_base(x)
""")
    ops = ("attention.hc_up", "rope", "shared.down", "o_proj", "sp_post_attn_reduce_scatter")
    policy["operator_table"] = []
    for row, rows in zip(policy["table"], (4096, 4)):
        step = _operator_step(*_QUANT_OPS, *ops, rows=rows)
        if rows == 4:
            _, other, qkv_quant, *_ = step.physical_plan.kernels_by_rank[0][1]
            qkv_quant.input_ports[0].producer_op_id = other.occurrence_key[-1]
        draft = _operator_step("rope", role="draft_prefill.")
        policy["operator_table"].append(_quant_summary(row, step, draft))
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


@pytest.mark.parametrize("corrupt", [False, True, "rank"])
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
    if corrupt == "rank":
        returned["operator_table"][0] = _mindie_ops.summarize(
            _operator_step("rope", rank=1), eager["table"][0])
    elif corrupt:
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
    approved = deepcopy(policy["table"] + decode)
    decode[0]["isolated_samples"] = ["private"]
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
    assert batches.call_args.args[1] == [[window["requests"], approved]]
    assert "instances" not in json.dumps(batches.call_args.args[1])


def test_operator_pricing_keeps_ranks_streams_and_roles_separate(task, tmp_path):
    plan, pending, policy, pair = _operator_case(_tp2(task), tmp_path)
    for rank, stream, role in [(1, 0, ""), (0, 1, "mtp.")]:
        step = _operator_step("o_proj", role=role, rank=rank, stream=stream)
        group, = _mindie_ops.summarize(step, pair)["groups"]
        policy["operator_table"][0]["groups"].append(group)
        pair["occurrences"].extend(group["instances"])
    _plan.validate_mindie(plan["evaluation_settings"])
    screening.predict(tmp_path, plan, pending)
    changes = read(tmp_path, "s1")["s1"]["operator_steps"][0]["local_changes"]
    assert {(c["rank"], c["stream"], c["role"], c["saved_us"]) for c in changes} == {
        (0, 0, "main", 80), (0, 1, "mtp", 20), (1, 0, "main", 20),
    }


@pytest.mark.parametrize(("file", "definition"), [
    ("attention.py", "def projection(x):"),
    ("model.py", "class QwenAttention:\n def o_proj(self, x):"),
])
def test_operator_projection_only_includes_collectives_for_the_affected_layers(
    task, tmp_path, file, definition,
):
    plan, pending, policy, _ = _tp2(task)
    settings = plan["evaluation_settings"]
    policy.pop("window")
    _admit(tmp_path, pending, {file: ["R3_model_graph"]})
    (tmp_path / "attempt/candidate" / file).write_text(definition + """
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


@pytest.mark.parametrize("layer", [0, 1, 2])
def test_projection_dispatch_filters_layers_before_joining_communication(task, tmp_path, layer):
    plan, pending, policy, _ = _tp2(task)
    policy.pop("window")
    _admit(tmp_path, pending, {"attention.py": ["R3_model_graph"]})
    (tmp_path / "attempt/candidate/attention.py").write_text(
        f"def projection(self, x):\n    if self.layer_id == {layer}:\n"
        "        return torch_npu.npu_mm_all_reduce_base(x)")
    collective = _operator_step("attn_allreduce.sum")
    collective.evaluated_origin.kernels[0].link_bytes = 512
    for row in policy["table"]:
        info = _mindie_ops.summarize(_operator_step("o_proj", layers=2), row)
        info["groups"].extend(_mindie_ops.summarize(collective, row)["groups"])
        policy["operator_table"].append(info)
    screening.predict(tmp_path, plan, pending)
    effect, = read(tmp_path, "s1")["s1"]["operator_steps"][0]["effects"]
    if layer == 0:
        assert effect["instances"] == 2 and effect["reference_link_bytes"] == 512
    elif layer == 1:
        assert effect["instances"] == 1 and effect["operations"] == ["o_proj"]
        assert effect["reason"] == "missing_allreduce" and "reference_link_bytes" not in effect
    else:
        assert effect["status"] == "excluded" and "reference_link_bytes" not in effect


def test_overlapping_operator_sources_price_only_unique_occurrences(task, tmp_path):
    plan, pending, policy, pair = _operator_case(task, tmp_path)
    ids = pair["occurrences"]
    policy["operator_pairs"] = [dict(pair, occurrences=ids[:3]),
                                dict(pair, source="other", occurrences=ids[1:])]
    screening.predict(tmp_path, plan, pending)
    change, = read(tmp_path, "s1")["s1"]["operator_steps"][0]["local_changes"]
    assert change["occurrences"] == ids and change["saved_us"] == 80


@pytest.mark.parametrize(("before", "after", "priced"), [
    ("(x, residual): return old(x)", "(residual, x): return new(x)", False),
    ("(x): return old(x, True)", "(x): return new(x, 1)", False),
    ("(x): return old(x)", "(x, y=None): return new(x)", True),
    ("(x): return old(x)", "(x): alias = x\n    return new(alias)", True),
    ("(x,y): return old(x)", "(x,y): return new(x) if x.shape[0] > 32 else x", True),
])
def test_price_follows_the_used_parameter_binding(task, tmp_path, before, after, priced):
    plan, pending, _, _ = _operator_case(task, tmp_path)
    for folder, definition in [("baseline", before), ("attempt", after)]:
        path = tmp_path / folder / "candidate/model.py"
        path.write_text("def forward" + definition.replace(": ", ":\n    ", 1))
    screening.predict(tmp_path, plan, pending)
    row, = read(tmp_path, "s1")["s1"]["operator_steps"]
    assert bool(row.get("local_changes")) is priced


def _assert_operator_price(tmp_path, plan, pending, priced):
    screening.predict(tmp_path, plan, pending)
    result = read(tmp_path, "s1")["s1"]
    row, = result["operator_steps"]
    assert result["metric_coverage"]["ttft"]["priced_steps"] == int(priced)
    if priced:
        assert row["local_changes"][0]["saved_us"] == 80
    else:
        assert not row["local_changes"] and row["gaps"] == ["unconfirmed_replacement"]


@pytest.mark.parametrize(("before", "after", "priced"), [
    ("x, *, chunks=1", "x, *, chunks=2", False),
    ("x, chunks=1", "x, chunks=2", False),
    ("x, chunks=1, /", "x, chunks=2, /", False),
    ("x, *, chunks", "x, *, chunks=None", False),
    ("x, chunks=True", "x, chunks=1", False),
    ("x, *, chunks=1", "x, *, chunks=1", True),
    ("x, chunks=1", "x, chunks=1, extra=2", True),
    ("x, *, extra=1, chunks=1", "x, *, chunks=1, extra=2", True),
])
def test_prices_require_equivalent_used_defaults(task, tmp_path, before, after, priced):
    plan, pending, _, _ = _operator_case(task, tmp_path)
    for folder, call, args in [("baseline", "old", before), ("attempt", "new", after)]:
        (tmp_path / folder / "candidate/model.py").write_text(
            f"def forward({args}): return {call}(x, chunks=chunks)")
    _assert_operator_price(tmp_path, plan, pending, priced)


@pytest.mark.parametrize(("signature", "args", "priced"), [
    ("x, scale", "x", False),
    ("x, *, scale", "x", False),
    ("x", "x, 1", False),
    ("x", "x, x=x", False),
    ("x, *values", "x, 1", True),
    ("x, **options", "x, scale=2", True),
])
def test_prices_require_valid_local_calls(task, tmp_path, signature, args, priced):
    plan, pending, _, _ = _operator_case(task, tmp_path)
    for folder, call in [("baseline", "old"), ("attempt", "new")]:
        (tmp_path / folder / "candidate/model.py").write_text(
            f"def old(*values, **options): return values[0]\ndef new({signature}): return x\n"
            f"def forward(x): return {call}({args})")
    _assert_operator_price(tmp_path, plan, pending, priced)


@pytest.mark.parametrize("shadow", [True, False])
def test_prices_follow_the_active_module_binding(task, tmp_path, shadow):
    plan, pending, policy, pair = _operator_case(task, tmp_path)
    policy["operator_pairs"] = [dict(pair, costs_us={"math.floor": "sdk", "math.ceil": 80})]
    imports = "from math import floor, ceil\n"
    local = "def ceil(x): return 200 * x\n"
    (tmp_path / "baseline/candidate/model.py").write_text(
        imports + "def forward(x): return floor(x)")
    (tmp_path / "attempt/candidate/model.py").write_text(
        (imports + local if shadow else local + imports) + "def forward(x): return ceil(x)")
    _assert_operator_price(tmp_path, plan, pending, not shadow)


@pytest.mark.parametrize(("signature", "args", "default", "priced"), [
    ("x, *, chunks={}", "x", "2", False),
    ("x, chunks={}, /", "x", "2", False),
    ("x, chunks={}", "x", "True", False),
    ("x, chunks={}", "x", "1", True),
    ("x, *, chunks={}", "x, chunks=1", "2", True),
    ("x, chunks={}", "x, 1", "2", True),
])
def test_prices_compare_omitted_local_defaults(task, tmp_path, signature, args, default, priced):
    plan, pending, _, _ = _operator_case(task, tmp_path)
    _plan.validate_mindie(plan["evaluation_settings"])
    helpers = (f"def old({signature.format(1)}): return x * chunks\n"
               f"def new({signature.format(default)}): return x * chunks\n")
    for folder, call in [("baseline", "old"), ("attempt", "new")]:
        (tmp_path / folder / "candidate/model.py").write_text(
            helpers + f"def forward(x): return {call}({args})")
    _assert_operator_price(tmp_path, plan, pending, priced)


@pytest.mark.parametrize(("before", "after", "priced"), [
    ("old", "ops.new", False),
    ("ops.old", "new", False),
    ("ops.old", "ops.new", True),
])
def test_prices_require_matching_default_evidence(task, tmp_path, before, after, priced):
    plan, pending, policy, pair = _operator_case(task, tmp_path)
    policy["operator_pairs"] = [dict(pair, costs_us={before: "sdk", after: 80})]
    _plan.validate_mindie(plan["evaluation_settings"])
    for folder, call in [("baseline", before), ("attempt", after)]:
        (tmp_path / folder / "candidate/model.py").write_text(
            "import ops\n"
            "def old(x, *, chunks=1): return x * chunks\n"
            "def new(x, *, chunks=2): return x * chunks\n"
            f"def forward(x): return {call}(x)")
    _assert_operator_price(tmp_path, plan, pending, priced)


@pytest.mark.parametrize("padding", [0, 5000])
@pytest.mark.parametrize(("source", "priced"), [
    ("WIDTH = {width}\ndef forward(x, *, chunks=WIDTH): return {call}(x, chunks=chunks)\n"
     "WIDTH = 99", False),
    ("WIDTH = 1\ndef forward(x, chunks=WIDTH): return {call}(x, chunks)\n"
     "WIDTH = {width}", True),
    ("WIDTH = {width}\ndef old(x, *, chunks=WIDTH): return x * chunks\n"
     "def new(x, *, chunks=WIDTH): return x * chunks\nWIDTH = 99\n"
     "def forward(x): return {call}(x)", False),
    ("WIDTH = 1\ndef old(x, chunks=WIDTH): return x * chunks\n"
     "WIDTH = 2\ndef new(x, chunks=WIDTH): return x * chunks\n"
     "def forward(x): return {call}(x)", False),
    ("WIDTH = {width}\ndef old(x, *, chunks=WIDTH * 2): return x * chunks\n"
     "def new(x, *, chunks=WIDTH * 2): return x * chunks\n"
     "def forward(x): return {call}(x)", False),
    ("WIDTH = {width}\ndef old(x, *, chunks=WIDTH * 2): return x * chunks\n"
     "def new(x, *, chunks=WIDTH * 2): return x * chunks\n"
     "def forward(x): return {call}(x, chunks=2)", True),
    ("WIDTH = 1\ndef old(x, chunks=WIDTH * 2): return x * chunks\n"
     "def new(x, chunks=2): return x * chunks\n"
     "def forward(x): return {call}(x)", True),
    ("def old(x, chunks=read_width()): return x * chunks\n"
     "def new(x, chunks=read_width()): return x * chunks\n"
     "def forward(x): return {call}(x)", False),
])
def test_prices_use_definition_time_defaults(task, tmp_path, source, priced, padding):
    plan, pending, _, _ = _operator_case(task, tmp_path)
    for folder, call, width in [("baseline", "old", 1), ("attempt", "new", 2)]:
        (tmp_path / folder / "candidate/model.py").write_text(
            source.format(width=width, call=call) + "\n" * padding)
    _assert_operator_price(tmp_path, plan, pending, priced)


@pytest.mark.parametrize(("port", "operand", "priced"), [
    (None, "x", False), (4096, "x", False), (4096, "x, residual", True),
    (256, "x, residual", False), (None, "x, residual", False),
])
def test_guards_need_the_actual_operand_port(task, tmp_path, port, operand, priced):
    plan, pending, policy, pair = _operator_case(task, tmp_path)
    step = _operator_step("o_proj", layers=4)
    if port:
        for kernel in step.physical_plan.kernels_by_rank[0][1]:
            kernel.inputs.append(SimpleNamespace(physical_shape=(port, 128), dtype="bf16"))
    policy["operator_table"] = [_mindie_ops.summarize(step, pair)]
    for folder, call in [("baseline", "old"), ("attempt", "new")]:
        (tmp_path / folder / "candidate/model.py").write_text(
            "def forward(x,residual):\n    if residual.shape[0] == x.shape[0]: "
            f"return {call}({operand})")
    _plan.validate_mindie(plan["evaluation_settings"])
    screening.predict(tmp_path, plan, pending)
    assert account.costs(tmp_path)[0]["s1_local_comparable"] is priced


@pytest.mark.parametrize(("before", "after", "bound"), [
    ("1024", "2048", False), ("8192", "2048", True), ("2048", "8192", False),
    ("1024", "limit", False), ("limit", "2048", False),
])
def test_quant_bounds_require_new_dispatch_at_this_shape(task, tmp_path, before, after, bound):
    plan, pending, policy, _ = _operator_case(task, tmp_path)
    policy["operator_table"] = [_quant_summary(policy["table"][0])]
    for folder, limit in [("baseline", before), ("attempt", after)]:
        (tmp_path / folder / "candidate/model.py").write_text(
            f"def forward(x):\n    if x.shape[0] >= {limit}: "
            "return ascend_qsa_shared_dynamic_quant(x)")
    screening.predict(tmp_path, plan, pending)
    result = read(tmp_path, "s1")["s1"]
    effect, = result["operator_steps"][0]["effects"]
    assert ("bounds" in effect) is bound
    assert result["metric_coverage"]["ttft"]["upper_bound_steps"] == int(bound)
    if before == "limit":
        assert effect["reason"] == "unconfirmed_dispatch"
        assert effect["reference"][0]["exposed_us"] == 90
    if (before, after) == ("1024", "2048"):
        assert effect["status"] == "excluded"


def _check_quant_result(task, tmp_path, before, after, evidence):
    plan, pending, policy, _ = _operator_case(task, tmp_path)
    policy["operator_table"] = [_quant_summary(policy["table"][0])]
    (tmp_path / "baseline/candidate/model.py").write_text(before)
    (tmp_path / "attempt/candidate/model.py").write_text(after)
    screening.predict(tmp_path, plan, pending)
    result = read(tmp_path, "s1")["s1"]
    effect, = result["operator_steps"][0]["effects"]
    assert result["metric_coverage"]["ttft"]["upper_bound_steps"] == int(evidence == "bounds")
    assert ("bounds" in effect) is (evidence == "bounds")
    if evidence == "excluded":
        assert effect["status"] == "excluded" and effect["reason"] == "no_dispatch_change"
    else:
        assert effect[evidence]


@pytest.mark.parametrize(("limit", "evidence"), [
    ("1024", "excluded"), ("8192", "bounds"), ("limit", "reference"),
])
@pytest.mark.parametrize(("retained", "added"), [
    ("{}", "{}"), ("torch.ops.vllm.{}.default", "torch.ops.vllm.{}"),
    ("torch.ops.vllm.{}", "torch.ops.vllm.{}.default"), ("{}", "torch.ops.vllm.{}"),
    ("torch.ops.vllm.reuse.default", "{}"),
])
def test_unchanged_quant_call_still_counts_in_parent_dispatch(
    task, tmp_path, limit, evidence, retained, added,
):
    op = "ascend_qsa_shared_dynamic_quant"
    source = (f'direct_register_custom_op("reuse", {op})\n'
              f"def forward(x):\n    if x.shape[0] >= {limit}:\n"
              f"        a = {retained.format(op)}(x)\n    return ")
    if retained.endswith(".default"):
        source = "\n" * 5000 + source
    _check_quant_result(task, tmp_path, source + "x", source + added.format(op) + "(x)", evidence)


@pytest.mark.parametrize(("invoke", "limit", "evidence"), [
    ("keep(x)", "1024", "excluded"),
    ("keep(x)", "8192", "bounds"),
    ("keep(x)", "limit", "reference"),
    ("if x.shape[0] < 1024: keep(x)", "1024", "bounds"),
    ("keep(value=x)", "1024", "excluded"),
    ("keep(*(x,))", "1024", "excluded"),
    ("keep(*[x])", "1024", "excluded"),
    ('keep(**{"value": x})', "1024", "excluded"),
    ("keep(*(other,))", "1024", "bounds"),
    ('keep(**{"value": other})', "1024", "bounds"),
    ("keep(*args)", "1024", "reference"),
    ("keep(**kwargs)", "1024", "reference"),
    ("if x.shape[0] < 1024: keep(*args)", "1024", "bounds"),
    ("keep(other)", "1024", "bounds"),
    ("pass", "1024", "bounds"),
])
def test_retained_local_quantizer_needs_the_same_input(task, tmp_path, invoke, limit, evidence):
    source = ("def keep(value):\n"
              f"    if value.shape[0] >= {limit}: return ascend_qsa_shared_dynamic_quant(value)\n"
              f"def forward(x, other, *args, **kwargs):\n    {invoke}\n    return ")
    _check_quant_result(task, tmp_path, source + "x",
                        source + "ascend_qsa_shared_dynamic_quant(x)", evidence)


@pytest.mark.parametrize("padding", [0, 5000])
@pytest.mark.parametrize(("retained", "added", "evidence"), [
    ("*(x,)", "x", "excluded"),
    ('**{"value": x}', "x", "excluded"),
    ("*args", "x", "reference"),
    ("**kwargs", "x", "reference"),
    ("transform(x)", "x", "reference"),
    ("x", "transform(x)", "reference"),
    ("first(x)", "second(x)", "reference"),
    ("other", "x", "bounds"),
])
def test_retained_quantizer_distinguishes_unknown_operands(
    task, tmp_path, padding, retained, added, evidence,
):
    source = ("\n" * padding + "def keep(value): return ascend_qsa_shared_dynamic_quant(value)\n"
              f"def forward(x, other, *args, **kwargs):\n    keep({retained})\n    return ")
    _check_quant_result(task, tmp_path, source + "x",
                        source + f"ascend_qsa_shared_dynamic_quant({added})", evidence)


@pytest.mark.parametrize("padding", [0, 5000])
@pytest.mark.parametrize(("before", "after", "evidence"), [
    ("keep(x)", "quant(x)", "excluded"),
    ("quant(x)", "keep(x)", "excluded"),
    ("keep(x)", "keep(value=x) + quant(x)", "excluded"),
    ("keep(*(x,))", "quant(x)", "excluded"),
    ("keep(other)", "quant(x)", "bounds"),
    ("keep(*args)", "quant(x)", "reference"),
    ("keep(x) if x.shape[0] >= 8192 else x", "quant(x)", "bounds"),
    ("keep(x) if enabled else x", "quant(x)", "reference"),
    ("x", "quant(x)", "bounds"),
])
def test_quant_helper_inlining_compares_both_sides(
    task, tmp_path, padding, before, after, evidence,
):
    source = ("\n" * padding + "def keep(value): return ascend_qsa_shared_dynamic_quant(value)\n"
              "def forward(x, other, *args): return ")
    op = "ascend_qsa_shared_dynamic_quant"
    _check_quant_result(task, tmp_path, source + before.replace("quant(", op + "("),
                        source + after.replace("quant(", op + "("), evidence)


@pytest.mark.parametrize("padding", [0, 5000])
@pytest.mark.parametrize(("parent", "guard", "evidence"), [
    ("direct", "x.shape[0] >= 8192", "excluded"),
    ("direct", "x.shape[0] >= 1024", "excluded"),
    ("identity", "x.shape[0] >= 8192", "excluded"),
    ("identity", "enabled", "reference"),
    ("identity", "x.shape[0] >= 1024", "bounds"),
    ("absent", "x.shape[0] >= 1024", "bounds"),
    ("absent", "enabled", "reference"),
])
def test_changed_quant_helper_follows_its_caller(task, tmp_path, padding, parent, guard, evidence):
    op = "ascend_qsa_shared_dynamic_quant"
    caller = f"def forward(x): return keep(x) if {guard} else x"
    before = {"direct": caller.replace("keep", op),
              "identity": "def keep(value): return value\n" + caller,
              "absent": "def forward(x): return x"}[parent]
    after = "\n" * padding + f"def keep(value): return {op}(value)\n" + caller
    _check_quant_result(task, tmp_path, before, after, evidence)


@pytest.mark.parametrize(("helper", "invoke", "evidence"), [
    ("def keep(v): return inner(v)", "keep(x)", "excluded"),
    ("def keep(v): return inner(v)", "keep(other)", "bounds"),
    ("def keep(v): return inner(v) if v.shape[0] >= 8192 else v", "keep(x)", "bounds"),
    ("def keep(v): return inner(v) if enabled else v", "keep(x)", "reference"),
    ("from helpers import keep", "keep(x)", "reference"),
    ("import helpers as h", "h.keep(x)", "reference"),
    ("from helpers import keep", "keep(other)", "bounds"),
    ("from helpers import keep", "keep(value=other)", "bounds"),
    ("from helpers import keep", "keep(other, enabled)", "bounds"),
    ("from helpers import keep", "keep()", "bounds"),
    ("from helpers import keep", "keep(value=x)", "reference"),
    ("from helpers import keep", "keep(x) if x.shape[0] < 1024 else x", "bounds"),
    ("from helpers import run\ndef keep(v): return run(v)", "keep(x)", "reference"),
    ("def keep(v):\n    from helpers import run\n    return run(v)", "keep(x)", "reference"),
    ("def keep(v): return keep(v)", "keep(x)", "reference"),
])
def test_quant_inlining_follows_helper_chains(task, tmp_path, helper, invoke, evidence):
    op = "ascend_qsa_shared_dynamic_quant"
    source = (f"def inner(value): return {op}(value)\n{helper}\n"
              "def forward(x, other): return ")
    _check_quant_result(task, tmp_path, source + invoke, source + f"{op}(x)", evidence)


@pytest.mark.parametrize(("invoke", "evidence"), [
    ("x", "reference"),
    ("self.keep(x, x.shape[0] > 8192)", "excluded"),
    ("self.keep(x, x.shape[0] < 8192)", "bounds"),
    ("self.keep(x, enabled)", "reference"),
    ("self.keep(x, enabled) + self.keep(x, True)", "bounds"),
    ("self.keep(x, False) + self.keep(x, enabled)", "reference"),
])
def test_quant_helper_binds_each_call_path(task, tmp_path, invoke, evidence):
    source = ("class Layer:\n"
              "    def inner(self, value, active): return {} if active else value\n"
              "    def keep(self, v, gate): return self.inner(active=gate, value=v)\n"
              f"    def forward(self, x): return {invoke}")
    _check_quant_result(task, tmp_path, source.format("value"),
                        source.format("ascend_qsa_shared_dynamic_quant(value)"), evidence)


@pytest.mark.parametrize("padding", [0, 5000])
@pytest.mark.parametrize(("before", "after", "evidence"), [
    ("Q(x)", "Q(hidden_states)", "excluded"),
    ("keep(x)", "keep(hidden_states)", "excluded"),
    ("outer(x)", "outer(hidden_states)", "excluded"),
    ("outer(x)", "Q(hidden_states)", "excluded"),
    ("Q(x)", "outer(hidden_states)", "excluded"),
    ("keep(x[0])", "Q(hidden_states[0])", "excluded"),
    ("keep(x.value)", "Q(hidden_states.value)", "excluded"),
    ("run(x)", "Q(hidden_states)", "reference"),
    ("run(x) if x.shape[0] > 8192 else x", "Q(hidden_states)", "bounds"),
    ("keep(other)", "Q(hidden_states)", "bounds"),
    ("run(other)", "Q(hidden_states)", "bounds"),
])
def test_quant_comparison_uses_argument_positions(task, tmp_path, padding, before, after, evidence):
    def source(name, expr):
        return ("\n" * padding + "from helpers import run\n"
                "def keep(v): return Q(v)\ndef outer(t): return keep(v=t)\n"
                f"def forward({name}, other, /): return {expr}").replace(
                    "Q(", "ascend_qsa_shared_dynamic_quant(")

    _check_quant_result(task, tmp_path, source("x", before),
                        source("hidden_states", after), evidence)


@pytest.mark.parametrize(("signature", "argument", "evidence"), [
    ("y, x, /", "y", "excluded"),
    ("y, x, /", "x", "bounds"),
    ("hidden_states, y", "hidden_states", "excluded"),
    ("*, hidden_states, y", "hidden_states", "reference"),
])
def test_quant_input_follows_the_caller_slot(task, tmp_path, signature, argument, evidence):
    helper = "def keep(v): return ascend_qsa_shared_dynamic_quant(v)\n"
    before = helper + "def forward(x, y, /): return keep(x)"
    after = helper + f"def forward({signature}): return keep({argument})"
    _check_quant_result(task, tmp_path, before, after, evidence)


@pytest.mark.parametrize("padding", [0, 5000])
@pytest.mark.parametrize(("before", "after", "evidence"), [
    ("keep(x)", "Q(x)", "excluded"),
    ("keep(x) if enabled else x", "Q(x)", "reference"),
    ("keep(x) if x.shape[0] > 8192 else x", "Q(x)", "bounds"),
    ("keep(other)", "Q(x)", "bounds"),
    ("outer(x)", "Q(x)", "excluded"),
    ("x", "keep(x)", "bounds"),
    ("x", "Q(x)", "bounds"),
])
def test_nested_quant_helper_is_bound_at_its_call(task, tmp_path, padding, before, after, evidence):
    def source(expr):
        return ("\n" * padding + "def forward(x, other):\n"
                "    def keep(v): return Q(v)\n"
                "    def outer(t): return keep(t)\n"
                f"    return {expr}").replace("Q(", "ascend_qsa_shared_dynamic_quant(")

    _check_quant_result(task, tmp_path, source(before), source(after), evidence)


@pytest.mark.parametrize(("invoke", "evidence"), [
    ("self.keep(x)", "reference"),
    ("cls.keep(x)", "reference"),
    ("super().keep(x)", "reference"),
    ("callback(x)", "reference"),
    ("apply(x)", "reference"),
    ("self.keep(other)", "bounds"),
    ("self.keep(x) if x.shape[0] > 8192 else x", "bounds"),
])
def test_unresolved_quant_helper_requires_matching_inputs(task, tmp_path, invoke, evidence):
    source = ("class Layer(Base):\n"
              "    def forward(self, x, other, callback):\n"
              "        cls = type(self)\n"
              "        apply = lambda v: ascend_qsa_shared_dynamic_quant(v)\n"
              "        return ")
    _check_quant_result(task, tmp_path, source + invoke,
                        source + "ascend_qsa_shared_dynamic_quant(x)", evidence)


@pytest.mark.parametrize(("value", "evidence"), [("x", "excluded"), ("other", "bounds")])
def test_nested_quant_capture_uses_the_value_at_invocation(task, tmp_path, value, evidence):
    source = ("def forward(x, other):\n"
              "    def keep(): return ascend_qsa_shared_dynamic_quant(v)\n"
              f"    v = {value}\n"
              "    result = {}\n    v = other\n    return result")
    _check_quant_result(task, tmp_path, source.format("keep()"),
                        source.format("ascend_qsa_shared_dynamic_quant(x)"), evidence)


@pytest.mark.parametrize("padding", [0, 5000])
@pytest.mark.parametrize(("before", "after", "body", "evidence"), [
    ("True", "False", "Q(v) if captured else v", "excluded"),
    ("False", "True", "Q(v) if captured else v", "bounds"),
    ("callback", "identity", "captured(v)", "reference"),
    ("identity", "callback", "captured(v)", "bounds"),
    ("x", "other", "Q(captured)", "excluded"),
    ("other", "x", "Q(captured)", "bounds"),
])
def test_guarded_closure_captures_at_invocation(
    task, tmp_path, padding, before, after, body, evidence,
):
    source = ("\n" * padding + "def identity(v): return v\n"
              "def forward(x, other, callback):\n"
              f"    captured = {before}\n"
              f"    def keep(v): return {body}\n"
              "    result = {} if x.shape[0] >= 1024 else x\n"
              f"    captured = {after}\n"
              "    return result").replace("Q(", "ascend_qsa_shared_dynamic_quant(")
    _check_quant_result(task, tmp_path, source.format("keep(x)"),
                        source.format("ascend_qsa_shared_dynamic_quant(x)"), evidence)


@pytest.mark.parametrize("padding", [0, 5000])
@pytest.mark.parametrize(("invoke", "evidence"), [
    ("keep(x, callback)", "reference"),
    ("keep(fn=alias, v=x)", "reference"),
    ("outer(x, callback)", "reference"),
    ("capture(x)", "reference"),
    ("keep(x, capture)", "reference"),
    ("keep(x, callback.run)", "reference"),
    ("keep(other, callback[0])", "bounds"),
    ("keep(other, callback)", "bounds"),
    ("keep(x, callback) if x.shape[0] > 8192 else x", "bounds"),
    ("guarded(x, callback)", "bounds"),
    ("keep(x, identity)", "bounds"),
    ("keep(x, quant)", "excluded"),
])
def test_quant_callback_follows_its_binding(task, tmp_path, padding, invoke, evidence):
    source = ("\n" * padding + "def keep(v, fn): return fn(v)\n"
              "def outer(t, op): return keep(t, op)\n"
              "def guarded(v, fn): return fn(v) if v.shape[0] > 8192 else v\n"
              "def identity(v): return v\n"
              "def quant(v): return ascend_qsa_shared_dynamic_quant(v)\n"
              "def forward(x, other, callback):\n"
              "    alias = callback\n"
              "    def capture(v): return alias(v)\n"
              "    return ")
    _check_quant_result(task, tmp_path, source + invoke,
                        source + "ascend_qsa_shared_dynamic_quant(x)", evidence)


@pytest.mark.parametrize("padding", [0, 5000])
@pytest.mark.parametrize(("guard", "evidence"), [
    ("x.shape[0] >= 1024", "excluded"),
    ("x.shape[0] >= 8192", "bounds"),
    ("enabled", "reference"),
])
def test_quant_nested_definitions_follow_the_branch(task, tmp_path, padding, guard, evidence):
    source = ("\n" * padding + "def forward(x):\n"
              f"    if {guard}:\n"
              "        def keep(v): return ascend_qsa_shared_dynamic_quant(v)\n"
              "    else:\n"
              "        def keep(v): return v\n"
              "    return ")
    _check_quant_result(task, tmp_path, source + "keep(x)",
                        source + "ascend_qsa_shared_dynamic_quant(x)", evidence)


@pytest.mark.parametrize(("invoke", "evidence"), [("saved(x)", "excluded"), ("keep(x)", "bounds")])
def test_quant_alias_keeps_the_original_definition(task, tmp_path, invoke, evidence):
    source = ("def forward(x):\n"
              "    def keep(v): return ascend_qsa_shared_dynamic_quant(v)\n"
              "    saved = keep\n"
              "    def keep(v): return v\n"
              "    return ")
    _check_quant_result(task, tmp_path, source + invoke,
                        source + "ascend_qsa_shared_dynamic_quant(x)", evidence)


@pytest.mark.parametrize(("invoke", "evidence"), [
    ("keep(x, callback)", "reference"),
    ("global_call(x)", "bounds"),
])
def test_quant_callback_only_shadows_the_global_in_its_scope(task, tmp_path, invoke, evidence):
    source = ("def callback(v): return v\n"
              "def global_call(v): return callback(v)\n"
              "def keep(v, fn): return fn(v)\n"
              "def forward(x, callback): return ")
    _check_quant_result(task, tmp_path, source + invoke,
                        source + "ascend_qsa_shared_dynamic_quant(x)", evidence)


def test_only_caller_guard_changes_for_an_unchanged_quantizer(task, tmp_path):
    source = ("def keep(value): return ascend_qsa_shared_dynamic_quant(value)\n"
              "def forward(x): return keep(x) if x.shape[0] > {} else x")
    _check_quant_result(task, tmp_path, source.format(8192), source.format(1024), "bounds")


@pytest.mark.parametrize("expression", [
    "debug.ascend_qsa_shared_dynamic_quant(x)",
    "torch_npu.npu_mm_all_reduce_base(x, w)",
])
def test_unrelated_names_do_not_identify_attention(task, tmp_path, expression):
    plan, pending, policy, _ = _tp2(task)
    policy.pop("window")
    _admit(tmp_path, pending, {"mlp.py": ["R3_model_graph"]})
    (tmp_path / "attempt/candidate/mlp.py").write_text("def feed_forward(x): " + expression)
    step = _operator_step("o_proj", "qkv_quant", "index_wq_quant", "qkv", "index_wq")
    policy["operator_table"] = [_mindie_ops.summarize(step, row) for row in policy["table"]]
    screening.predict(tmp_path, plan, pending)
    assert not read(tmp_path, "s1")["s1"]["operator_steps"][0]["effects"]


def test_matching_checks_deadline_within_one_step(task, tmp_path, monkeypatch):
    _, pending, policy, _ = _operator_case(task, tmp_path)
    calls = [{"call": "torch_npu.npu_mm_all_reduce_base"}]
    symbol = dict(symbol="_attention_mm_ar", parent=[], candidate=calls)
    result = dict(source_diff=[dict(file="model.py", symbols=[symbol])], gaps=[])
    policy["identity"]["tp"] = 2
    ticks = iter([1, 2])
    monkeypatch.setattr(_mindie_effects, "monotonic", lambda: next(ticks, 3))
    with pytest.raises(TimeoutError):
        _mindie_effects.describe(policy, result, pending["parent"], 2)


def test_quant_scope_distinguishes_main_draft_and_layer(task, tmp_path):
    plan, pending, policy, _ = _operator_case(task, tmp_path)
    (tmp_path / "attempt/candidate/model.py").write_text(
        "def forward(self, x):\n    if self.is_mtp and self.layer_id == 1:\n"
        "        return ascend_qsa_shared_dynamic_quant(x)")
    policy["operator_table"] = [_quant_summary(
        policy["table"][0], _operator_step(*_QUANT_OPS, layers=2),
        _operator_step(*_QUANT_OPS, layers=2, role="mtp."))]
    screening.predict(tmp_path, plan, pending)
    row, = read(tmp_path, "s1")["s1"]["operator_steps"]
    main, draft = row["effects"]
    assert main["status"] == "excluded" and "bounds" not in main
    assert draft["instances"] == 2 and draft["bounds"][0]["upper_bound_us"] == 90


@pytest.mark.parametrize(("guard", "bound", "reference"), [
    ("self.layer_id < 2", 180, 0),
    ("(self.layer_id or 0) < 2", 180, 0),
    ("(self.layer_id and 4) < 2", 90, 0),
    ("(self.layer_id or other) < 2", 90, 90),
    ("(other or 1) < 2", 0, 360),
    ("(other and 4) < 2", 0, 360),
    ("self.layer_id and self.layer_id < 3", 180, 0),
])
def test_quant_dispatch_uses_short_circuit_operand_values(task, tmp_path, guard, bound, reference):
    plan, pending, policy, _ = _operator_case(task, tmp_path)
    (tmp_path / "attempt/candidate/model.py").write_text(
        f"def forward(self, x):\n    if {guard}: return ascend_qsa_shared_dynamic_quant(x)")
    step = _operator_step(*_QUANT_OPS, layers=4)
    policy["operator_table"] = [_quant_summary(policy["table"][0], step)]
    screening.predict(tmp_path, plan, pending)
    result = read(tmp_path, "s1")["s1"]
    effect, = result["operator_steps"][0]["effects"]
    assert sum(v["upper_bound_us"] for v in effect.get("bounds", [])) == bound
    assert sum(v["exposed_us"] for v in effect.get("reference", [])) == reference
    assert result["metric_coverage"]["ttft"]["upper_bound_steps"] == int(bound > 0)


def test_quant_bounds_require_matching_extra_input_layouts(task, tmp_path):
    plan, pending, policy, _ = _operator_case(task, tmp_path, "ascend_qsa_shared_dynamic_quant(x)")
    step = _operator_step(*_QUANT_OPS)
    _, _, qkv_quant, *_ = step.physical_plan.kernels_by_rank[0][1]
    qkv_quant.inputs.append(SimpleNamespace(physical_shape=(128,), dtype="fp32"))
    policy["operator_table"] = [_quant_summary(policy["table"][0], step)]
    screening.predict(tmp_path, plan, pending)
    effect, = read(tmp_path, "s1")["s1"]["operator_steps"][0]["effects"]
    assert "bounds" not in effect and effect["reason"] == "unconfirmed_duplicate_quant"


@pytest.mark.parametrize("mode", [
    "limited", "cached", "timeout", "deferred", "unrequested", "no_budget",
])
def test_price_for_missing_step_does_not_discard_the_table(task, tmp_path, monkeypatch, mode):
    plan, pending, policy, case = task
    settings = plan["evaluation_settings"]
    step = case["steps"][1]
    case.update(estimate_seconds=70, operator_pairs=[dict(
        step, file="model.py", symbol="run", serial=True, source="test",
        costs_us={"old": 100, "new": 80}, occurrences=["r0:s0:i0:s0.l0.o_proj"],
    )])
    cached = dict(policy, table=policy["table"][:1]) if mode in {"cached", "timeout"} else None
    if mode == "unrequested":
        case["operator_pairs"][0]["lengths"] = [123]
        monkeypatch.setattr(prepare, "predict", lambda _: pytest.fail("unexpected SDK call"))
        with pytest.raises(ValueError, match="operator comparison"):
            prepare.prepare(settings, case)
        return
    if mode == "no_budget":
        with pytest.raises(ValueError, match="No prepared step"):
            prepare.prepare(settings, dict(case, estimate_seconds=101))
        return
    if mode == "cached":
        case["estimate_seconds"] = 101
    if mode == "timeout":
        def timeout(job):
            job["unavailable"] = "preparation_timeout"
            return []

        monkeypatch.setattr(prepare, "predict", timeout)
    if mode == "deferred":
        case.pop("history")
    settings["mindie_screening"] = result = prepare.prepare(settings, case, cached=cached)
    _plan.validate_mindie(settings)
    if mode == "deferred":
        monkeypatch.setattr(screening, "_prepare_missing",
                            Mock(return_value=dict(table=policy["table"][:1])))
        screening.record_full_run(tmp_path, plan, pending["parent"], "cold", 100, 10,
                                  deadline=time.time() + 30)
        result = screening._series(tmp_path, plan, pending)[2]["prepared"]
    assert result["table"] == policy["table"][:1]
    gap, = result["gaps"]
    assert gap["lengths"] == step["lengths"]
    assert gap["reason"] == ("preparation_timeout" if mode == "timeout" else "preparation_budget")


@pytest.mark.parametrize("bad", ["producer", "outputs", "consumer_ports", "source", "rank"])
def test_invalid_physical_evidence_cannot_supply_prices(task, tmp_path, bad):
    plan, _, policy, _ = _operator_case(task, tmp_path)
    step = _operator_step("qkv_quant", "index_wq_quant", rank=17 if bad == "rank" else 0)
    info = _mindie_ops.summarize(step, policy["table"][0])
    policy["operator_table"] = [info]
    for group in info["groups"]:
        if bad == "source":
            next(iter(group["instances"].values()))["source"] = "physical_plan"
        elif bad != "rank":
            group[bad] = True
    with pytest.raises(ValueError):
        _plan.validate_mindie(plan["evaluation_settings"])


def _timeline_step():
    step = _operator_step("qkv_quant", "index_wq_quant", "shared.down", "join")
    step.span_ns = 145
    kernels = step.physical_plan.kernels_by_rank[0][1]
    costs = step.evaluated_origin.kernels
    intervals = zip(kernels, costs, [5, 25, 25, 130], [25, 125, 115, 145])
    for i, (k, c, start, end) in enumerate(intervals):
        k.stream_id = int(i == 2)
        k.capture_mode = "eager"
        k.data_deps = [kernels[j].occurrence_key[-1] for j in ([], [0], [0], [1, 2])[i]]
        k.control_deps = []
        k.hccl_group = k.stream_overlap = SimpleNamespace(present=False)
        port = SimpleNamespace(port_name="input", producer_op_id="",
                               producer_port_name="out", producer_rank=-1, storage_format="ND",
                               physical_shape=(4096, 128), logical_shape=(4096, 128), dtype="bf16",
                               scale_plane="none", scale_shape=(), scale_dtype="")
        k.input_ports = [port]
        output = dict(vars(port), port_name="out", producer_port_name="",
                      dtype="int8" if i < 2 else "bf16")
        k.output_ports = [SimpleNamespace(**output)]
        if i == 3:
            port.producer_op_id = k.data_deps[-1]
        vars(c).update(start_ns=start, end_ns=end, duration_ns=end - start, exposed_ns=0,
                       duration_us=(end - start) / 1000, exposed_us=0,
                       implementation_id="quant" if i < 2 else "other", host_submit_ns=5,
                       descriptor_issue_ns=0, vector_ops=512, hbm_read_bytes=256 if i == 0 else 0,
                       hbm_write_bytes=128, host_dma_bytes=0,
                       issued_work=SimpleNamespace(present=True,
                                                   value=SimpleNamespace(total_aic_flops=0)))
        c.hbm_total_bytes = c.hbm_read_bytes + c.hbm_write_bytes
    step.evaluated_origin.stream_sync_edges = [SimpleNamespace(
        sync_kind="Barrier", src_occurrence_key=costs[2].occurrence_key,
        dst_occurrence_key=costs[3].occurrence_key, src_ts_ns=105, dst_ts_ns=130)]
    return step


def test_parent_replay_preserves_rank_ports_resources_and_overlap(monkeypatch):
    step = _timeline_step()
    row = dict(phase="prefill", prefix=0, lengths=[4096], ms=step.span_ns / 1e6)
    summary = _mindie_ops.summarize(step, row)
    entry = _mindie_ops.pack(summary)
    policy = dict(identity={"tp": 2}, table=[row], operator_table=[entry])
    _mindie_ops.validate(policy)
    decoded = _mindie_ops.unpack(entry)
    assert decoded["ranks"] == [0]
    graph = decoded["graph"]
    assert _mindie_ops.replay_parent(graph) == step.span_ns
    first, second, shared, join = graph["nodes"].values()
    assert [first["hbm_read_bytes"], second["hbm_read_bytes"]] == [256, 0]
    assert second["vector_ops"] == 512 and second["cube_flops"] == 0
    assert second["inputs"][0]["output"] == "out"
    assert shared["stream"] == 1 and join["wait_ns"] == 0
    assert graph["sync"][0]["src"] in join["data"]
    shared["duration_ns"] += 1
    with pytest.raises(ValueError, match="timing"):
        _mindie_ops.replay_parent(graph)
    with pytest.raises(ValueError):
        _mindie_ops.validate(dict(policy, operator_table=[dict(entry, evidence="broken")]))
    monkeypatch.setattr(_mindie_ops, "_MAX_BYTES", service_io.receipt_bytes([entry]) - 1)
    retained = []
    _mindie_ops.retain(retained, entry, 0)
    assert retained == [dict(_mindie_ops.request_fields(row), groups=[], ranks=[0],
                             span_ns=145, reason="operator_summary_limit")]
    record = dict(history="x" * (service_io.JSON_SIZE_LIMIT - 2 * service_io.receipt_bytes(entry)),
                  prepared=dict(operator_table=[entry, dict(entry)]))
    _mindie_ops.trim_receipt(record, record["prepared"])
    assert service_io.receipt_bytes(record) <= service_io.JSON_SIZE_LIMIT
    assert record["prepared"] == dict(operator_table=[entry], operator_gap="operator_summary_limit")


def _step_sdk(monkeypatch):
    sim = SimpleNamespace(ModelingError=ValueError, PrefillRequest=SimpleNamespace,
                          VerifyRequest=SimpleNamespace)
    monkeypatch.setitem(sys.modules, "mindie_agent", SimpleNamespace(sim=sim))
    monkeypatch.setattr(_mindie_sim, "version", lambda _: "fixture")
    monkeypatch.setattr(_mindie_sim, "resolve", lambda *_: SimpleNamespace(
        parallel=SimpleNamespace(dp=1)))

    def resolve(_, req):
        proposals = getattr(req, "proposal_tokens", 0)
        accepted = getattr(req, "accepted_tokens", None)
        prefix = getattr(req, "prefix_len", 0)
        rows = proposals + 1 if proposals else req.prompt_len - prefix
        phase = "verify" if proposals else "prefill"
        view = SimpleNamespace(context=req.ctx if proposals else prefix, q_len=rows,
                               semantic_phase=phase, execution_mode=phase, samples=True,
                               prefix_tokens=prefix, draft_prepare=True,
                               draft_verify=bool(proposals), draft_proposal_tokens=proposals,
                               draft_accepted_tokens=accepted, draft_acceptance_resolved=(
                                   accepted is not None), draft_advanced_tokens=(accepted or 0) + 1)
        return SimpleNamespace(active_tokens=rows, padded_tokens=max(rows, 8),
                               capture_mode="full_decode_only", capture_bucket=8,
                               verify_width=proposals + 1, per_rank_valid_tokens=(rows,),
                               per_rank_allocated_tokens=(rows,), per_rank_capture_buckets=(8,),
                               request_views=(view,))

    def predict(step):
        if step.verify_width > 1 and step.request_views[0].draft_accepted_tokens != 0:
            raise ValueError("vector_native_abi_unavailable:aclnnArgMax:rejected_unprobed")
        result = _operator_step("shared.down", rows=step.active_tokens // 2)
        result.span_ms = 2
        result.span_ns = 2_000_000
        result.calibration = SimpleNamespace(status="uncalibrated")
        result.dominant_bottleneck = "compute"
        return result

    class Tensor:
        name, dtype, shape = "x", "bf16", (2, 128)

    def node(name):
        return SimpleNamespace(op_id=name, stage=0, stream="shared", semantic_kind="gemm",
                               quant_role="linear", role="verify", logical_inputs=(Tensor,),
                               logical_outputs=(Tensor,), input_producers=(), data_deps=(),
                               control_deps=())

    ops = [node("s0.l0.shared.down"), node("s0.l1.shared.down"), node("draft0.s0.l0.rope")]
    graph = SimpleNamespace(deployment=SimpleNamespace(as_case=lambda: "case"),
                            nodes_by_rank=[(0, ops)])
    monkeypatch.setitem(sys.modules, "mindie_agent.sim.frontend",
                        SimpleNamespace(build_logical_graph=lambda _: graph))
    sim.resolve_step = resolve
    sim.predict = predict
    sim.operator_costs = Mock(side_effect=[
        {"operator_sum_ms": 0.005}, ValueError("unmodeled_operator_mechanism:rope"),
    ])
    monkeypatch.setattr(prepare, "predict", _mindie_sim.predict)
    return sim


def test_step_priority_and_partial_verify_reuse(task, monkeypatch):
    plan, _, _, case = task
    settings = plan["evaluation_settings"]
    sim = _step_sdk(monkeypatch)
    blocks = [dict(phase="prefill", lengths=[n + 4096], prefix=n)
              for n in range(0, 131072, 4096)]
    tail = dict(phase="prefill", lengths=[131088], prefix=131072)
    verify = dict(phase="verify", lengths=[131072], proposal_tokens=3, accepted_tokens=2)
    case.update(steps=[*blocks, tail, verify, verify], estimate_seconds=19)
    settings["mindie_screening"] = policy = prepare.prepare(settings, case)
    _plan.validate_mindie(settings)
    assert [s["prefix"] for s in policy["table"]] == [131072, 0, 61440, 126976]
    assert [s["shape"]["active_tokens"] for s in policy["operator_table"]] == [
        16, 4, 4096, 4096, 4096]
    assert sum(g["reason"] == "preparation_budget" for g in policy["gaps"]) == 29
    assert sim.operator_costs.call_count == 2
    partial = _mindie_ops.unpack(policy["operator_table"][1])
    assert not ({"ms", "span_ns"} & partial.keys())
    assert partial["shape"]["padded_tokens"] == 8
    assert partial["shape"]["per_rank_valid_tokens"] == [4]
    view, = partial["shape"]["requests"]
    assert (view["proposal_tokens"], view["accepted_tokens"], view["advanced_tokens"]) == (3, 2, 3)
    main, draft = partial["groups"]
    assert main["sample"]["isolated_us"] == 5 and len(main["instances"]) == 2
    assert draft["role"] == "draft0" and draft["gap"] == "unmodeled_operator_mechanism"
    case["steps"] = [tail, verify, dict(verify, accepted_tokens=0)]
    reused = prepare.prepare(settings, case, cached=policy)
    assert reused["operator_table"][0] == policy["operator_table"][1]
    assert len(reused["table"]) == 1
    success, = reused["verification"]
    assert success["span_ns"] == 2_000_000 and "ms" not in success
    assert sim.operator_costs.call_count == 2
    with pytest.raises(ValueError):
        _plan.validate_mindie(dict(settings, mindie_screening=dict(reused, gaps=[])))
    partial["graph"]["nodes"][main["sample"]["uid"]]["inputs"][0]["shape"][0] = 4096
    policy["operator_table"][1] = _mindie_ops.pack(partial)
    with pytest.raises(ValueError):
        _plan.validate_mindie(settings)
    policy["operator_table"][1] = reused["operator_table"][0]
    policy["operator_table"][1]["shape"]["requests"][0]["advanced_tokens"] = 4
    with pytest.raises(ValueError):
        _plan.validate_mindie(settings)


def test_delayed_verify_only_reaches_step_guards_without_scheduler(task, tmp_path, monkeypatch):
    plan, pending, _, case = task
    settings = plan["evaluation_settings"]
    _step_sdk(monkeypatch)
    case.pop("history")
    case["steps"] = [dict(phase="verify", proposal_tokens=3, lengths=[131072])]
    settings["mindie_screening"] = deferred = prepare.prepare(settings, case)
    _plan.validate_mindie(settings)
    job = dict(identity=deferred["identity"], steps=case["steps"], operator_table=[])
    assert not list(_mindie_sim.predict(job))
    monkeypatch.setattr(screening, "_prepare_missing", lambda *_: dict(job, table=[]))
    screening.record_full_run(tmp_path, plan, pending["parent"], "cold", 100, 10)
    _admit(tmp_path, pending, {"model.py": ["R3_model_graph"]})
    (tmp_path / "attempt/candidate/model.py").write_text(
        "def forward(x):\n    if x.shape[0] == 4: _overlap_replicated_mlp(x)")
    monkeypatch.setattr(_mindie_sim, "predict", lambda *_: pytest.fail("SDK during round"))
    monkeypatch.setattr(artifact_sandbox, "replay", lambda *_: pytest.fail("empty table"))
    screening.predict(tmp_path, plan, pending)
    receipt = read(tmp_path, "s1")["s1"]
    assert receipt["reason"] == "no_schedulable_step" and receipt["advice"] == "unknown"
    assert receipt["unmodeled_steps"][0]["operator"] == "aclnnArgMax"
    row, = receipt["operator_steps"]
    assert row["shape"]["requests"][0]["advanced_tokens"] is None
    assert row["effects"][0]["rows"] == [2]
    assert row["isolated_samples"][0]["isolated_us"] == 5 and "local_changes" not in row
    assert receipt["source_diff"][0]["symbols"][0]["candidate"][0]["step_guards"] == ["possible"]
    assert receipt["metric_coverage"]["tpot"]["priced_steps"] == 0


def test_delayed_priority_steps_share_the_frozen_limit(task, tmp_path, monkeypatch):
    plan, pending, cached, case = task
    settings = plan["evaluation_settings"]
    _step_sdk(monkeypatch)
    blocks = [dict(phase="prefill", lengths=[n + 4096], prefix=n)
              for n in range(0, 131072, 4096)]
    cached["table"] = [dict(s, ms=10) for s in blocks]
    cached["operator_table"] = [dict(s, groups=[]) for s in blocks]
    tail = dict(phase="prefill", lengths=[131088], prefix=131072)
    verify = dict(phase="verify", proposal_tokens=3, lengths=[131072])
    case.update(history={}, steps=[*blocks, tail, verify])
    deferred = prepare.prepare(settings, case, cached=cached)
    settings["mindie_screening"] = deferred
    _plan.validate_mindie(settings)
    job = dict(identity=cached["identity"], steps=deferred["deferred"]["steps"], operator_table=[])
    job["table"] = list(_mindie_sim.predict(job))
    monkeypatch.setattr(screening, "_prepare_missing", lambda *_: job)
    screening.record_full_run(tmp_path, plan, pending["parent"], "cold", 100, 10)
    _admit(tmp_path, pending, {"model.py": ["R3_model_graph"]})
    (tmp_path / "attempt/candidate/model.py").write_text("def forward(x): return shared_mlp(x)")
    screening.predict(tmp_path, plan, pending)
    result = read(tmp_path, "s1")["s1"]
    steps = result["operator_steps"]
    assert len(steps) == _mindie_ops.STEP_LIMIT and "step_limit" in result["gaps"]
    assert [s["shape"]["active_tokens"] for s in steps[:2]] == [16, 4]
    assert [s["prefix"] for s in steps[2:5]] == [0, 61440, 126976]
    assert result["metric_coverage"]["ttft"]["missing_steps"] == 2


@pytest.mark.parametrize("replica,die", [(1, 2), (0, 1)])
def test_tp2_dp2_keeps_both_representative_dies_and_one_span(replica, die):
    step = _timeline_step()
    _, kernels = deepcopy(step.physical_plan.kernels_by_rank[0])
    costs = deepcopy(step.evaluated_origin.kernels)
    for k, c in zip(kernels, costs):
        k.occurrence_key = c.occurrence_key = (replica, 0, die, k.occurrence_key[-1])
    step.physical_plan.kernels_by_rank.append((die, kernels))
    step.evaluated_origin.kernels.extend(costs)
    row = dict(phase="decode", lengths=[128, 96, 64], prefix=0, ms=step.span_ns / 1e6)
    summary = _mindie_ops.summarize(step, row)
    assert {g["rank"] for g in summary["groups"]} == {0, die}
    nodes = summary["graph"]["nodes"]
    prefix = f"r{replica}:s0:i{die}:s0.l0."
    assert prefix + "shared.down" in nodes[prefix + "join"]["data"]
    assert _mindie_ops.replay_parent(summary["graph"]) == step.span_ns
    _mindie_ops.validate(dict(identity={"tp": 2, "dp": 2}, table=[row],
                              operator_table=[_mindie_ops.pack(summary)]))


_QUANT_OPS = ("norm", "other", "qkv_quant", "index_wq_quant", "qkv", "index_wq")


def _quant_step(*parts, duration_ns=100_000, exposed_ns=90_000):
    def port(name, shape, dtype="bf16", producer="", output=""):
        return SimpleNamespace(port_name=name, producer_op_id=producer, producer_port_name=output,
                               producer_rank=-1, dtype=dtype, storage_format="ND",
                               physical_shape=shape, logical_shape=shape,
                               scale_plane="none", scale_shape=(), scale_dtype="")

    by_rank, costs = {}, []
    for part in parts:
        (rank, kernels), = part.physical_plan.kernels_by_rank
        rank_kernels = by_rank.setdefault(rank, [])
        for k, c in zip(kernels, part.evaluated_origin.kernels):
            name = k.occurrence_key[-1]
            shape = k.inputs[0].physical_shape
            producer = k.input_ports[0].producer_op_id
            if name.endswith("_quant"):
                k.input_ports = [port("x", shape, "bf16", producer, "normalized")]
                k.input_ports.extend(port("scale", t.physical_shape, t.dtype) for t in k.inputs[1:])
                k.output_ports = [port("payload", shape, "int8")]
            elif name.endswith((".qkv", ".index_wq")):
                k.inputs[0].dtype = "int8"
                k.input_ports = [port("payload", shape, "int8", producer, "payload")]
                k.output_ports = [port("output", shape)]
            else:
                k.input_ports = [port("x", shape)]
                k.output_ports = [port("output", shape)]
                if name.endswith((".norm", ".other")):
                    k.output_ports = [port("normalized", shape), port("residual", shape)]
            k.data_deps = [p.producer_op_id for p in k.input_ports if p.producer_op_id]
            k.control_deps = []
            k.capture_mode = "eager"
            k.hccl_group = k.stream_overlap = SimpleNamespace(present=False)
            start = len(rank_kernels) * duration_ns
            vars(c).update(start_ns=start, end_ns=start + duration_ns, duration_ns=duration_ns,
                           exposed_ns=exposed_ns, duration_us=duration_ns / 1000,
                           exposed_us=exposed_ns / 1000,
                           implementation_id=k.abi_binding.aclnn_symbol,
                           host_submit_ns=0, descriptor_issue_ns=0, vector_ops=512,
                           hbm_read_bytes=128, hbm_write_bytes=128, host_dma_bytes=0,
                           issued_work=SimpleNamespace(present=False))
            rank_kernels.append(k)
            costs.append(c)
    span = max(map(len, by_rank.values())) * duration_ns
    return SimpleNamespace(span_ns=span, span_ms=span / 1e6, dominant_bottleneck="compute",
                           calibration=SimpleNamespace(status="uncalibrated"),
                           physical_plan=SimpleNamespace(kernels_by_rank=list(by_rank.items())),
                           evaluated_origin=SimpleNamespace(kernels=costs, stream_sync_edges=[]))


def _quant_summary(row, *parts):
    step = _quant_step(*parts) if parts else _quant_step(_operator_step(*_QUANT_OPS))
    row["ms"] = step.span_ms
    summary = _mindie_ops.summarize(step, row)
    assert "graph" in summary
    return summary


@pytest.mark.parametrize("change,ranks", [
    ("same", [0, 1]), ("output", [0]), ("cached_output", [0]), ("input_name", [0, 1]),
    ("producer", [0]), ("missing", []), ("ambiguous", []),
])
def test_quant_reuse_matches_physical_output_per_die(task, tmp_path, monkeypatch, change, ranks):
    plan, pending, _, _ = _operator_case(_tp2(task), tmp_path, "ascend_qsa_shared_dynamic_quant(x)")
    settings, case = plan["evaluation_settings"], task[3]
    case.pop("window")
    case.update(tp=2, steps=[dict(phase="prefill", lengths=[4096])])
    sim = _step_sdk(monkeypatch)
    step = _quant_step(_operator_step(*_QUANT_OPS), _operator_step(*_QUANT_OPS, rank=1),
                       duration_ns=100, exposed_ns=80)
    norm, other, _, index_quant, _, _ = step.physical_plan.kernels_by_rank[1][1]
    port, = index_quant.input_ports
    if change == "output":
        port.producer_port_name = "residual"
    elif change == "input_name":
        port.port_name = "hidden_states"
    elif change == "producer":
        port.producer_op_id = other.occurrence_key[-1]
        index_quant.data_deps = [port.producer_op_id]
    elif change == "missing":
        port.producer_port_name = ""
    elif change == "ambiguous":
        norm.output_ports[1].port_name = "normalized"
    sim.predict = Mock(return_value=step)
    fresh = prepare.prepare(settings, case)
    cached = json.loads(json.dumps(fresh))
    if change == "cached_output":
        summary = _mindie_ops.unpack(cached["operator_table"][0])
        node = summary["graph"]["nodes"]["r0:s0:i1:s0.l0.index_wq_quant"]
        node["inputs"][0]["output"] = "residual"
        cached["operator_table"] = [_mindie_ops.pack(summary)]
    reused = prepare.prepare(settings, case, cached=cached)
    assert reused["operator_table"] == cached["operator_table"]
    settings["mindie_screening"] = reused
    _plan.validate_mindie(settings)
    screening.predict(tmp_path, plan, pending)
    sim.predict.assert_called_once()
    result = read(tmp_path, "s1")["s1"]
    row, = result["operator_steps"]
    effect, = row["effects"]
    assert effect.get("bounds", []) == [dict(rank=r, stream=0, upper_bound_us=0.08) for r in ranks]
    assert result["advice"] == "unknown"
    if not ranks:
        assert row["reason"] == "unsupported_plan" and reused["table"][0]["ms"] == step.span_ms


@pytest.mark.parametrize("damage", [
    "duration", "traffic", "layout", "producer", "output", "port_rank", "ranks", "sync", "buffer",
])
def test_graph_and_group_must_agree(task, damage):
    plan, _, policy, _ = task
    step = _timeline_step()
    row = dict(phase="prefill", prefix=0, lengths=[4096], ms=step.span_ns / 1e6)
    step.physical_plan.persistent_buffers = [
        SimpleNamespace(rank=0, buffer_id="r0:weight", layout=SimpleNamespace(dtype="bf16"))]
    port = step.physical_plan.kernels_by_rank[0][1][0].input_ports[0]
    port.producer_op_id, port.producer_rank = "r0:weight", 0
    entry = _mindie_ops.summarize(step, row)
    policy.update(table=[row], operator_table=[_mindie_ops.pack(entry)])
    _plan.validate_mindie(plan["evaluation_settings"])
    group = entry["groups"][-1]
    cost, = group["instances"].values()
    nodes = entry["graph"]["nodes"]
    port = nodes["r0:s0:i0:s0.l0.join"]["inputs"][0]
    if damage == "duration":
        cost["duration_us"] = 700
    elif damage == "traffic":
        cost["vector_ops"] += 1
    elif damage == "layout":
        group["shape"][0] = 2
    elif damage == "producer":
        port["producer"] = "absent"
    elif damage == "output":
        port["output"] = "absent"
    elif damage == "port_rank":
        port["producer_rank"] = 7
    elif damage == "ranks":
        policy["identity"]["tp"] = 2
        entry["ranks"].append(1)
    elif damage == "buffer":
        nodes["r0:s0:i0:s0.l0.qkv_quant"]["inputs"][0]["producer"] = "r0:missing"
    else:
        entry["graph"]["sync"][0]["src_ns"] = 24
    policy["operator_table"] = [_mindie_ops.pack(entry)]
    with pytest.raises(ValueError):
        _plan.validate_mindie(plan["evaluation_settings"])


@pytest.mark.parametrize("damage", [
    "duration", "exposure", "start", "outside", "sync", "units_and_sync", "missing", "valid",
])
def test_receipt_before_replay_and_reuse(task, tmp_path, monkeypatch, damage):
    plan, pending, _, pair = _operator_case(task, tmp_path)
    settings, case = plan["evaluation_settings"], task[3]
    sim = _step_sdk(monkeypatch)
    step = _timeline_step()
    step.span_ms = step.span_ns / 1e6
    step.calibration = SimpleNamespace(status="uncalibrated")
    step.dominant_bottleneck = "compute"
    receipt = step.evaluated_origin.kernels[2]
    receipt.duration_us = 0.0897
    if damage == "duration":
        receipt.duration_us, receipt.duration_ns = 0.12, 120
    elif damage == "exposure":
        receipt.exposed_ns = 200
    elif damage == "start":
        receipt.start_us = 1
    elif damage == "outside":
        receipt.start_ns, receipt.end_ns = 60, 150
    elif damage == "missing":
        del step.evaluated_origin.stream_sync_edges
    elif damage in ("sync", "units_and_sync"):
        step.evaluated_origin.stream_sync_edges[0].src_ts_ns = 0
        if damage == "units_and_sync":
            receipt.duration_us = 700
    sim.predict = Mock(return_value=step)
    pair.update(occurrences=["r0:s0:i0:s0.l0.shared.down"], costs_us={"old": "sdk", "new": 0.02})
    case.pop("window")
    case.update(steps=[_mindie_ops.request_fields(pair)], operator_pairs=[pair])
    fresh = prepare.prepare(settings, case)
    settings["mindie_screening"] = reused = prepare.prepare(settings, case, cached=fresh)
    sim.predict.assert_called_once()
    _plan.validate_mindie(settings)
    assert reused["table"][0]["ms"] == step.span_ms
    assert reused["operator_table"] == fresh["operator_table"]
    screening.predict(tmp_path, plan, pending)
    result = read(tmp_path, "s1")["s1"]
    row, = result["operator_steps"]
    assert row["span_ns"] == step.span_ns and row["shape"]["active_tokens"] == 4096
    assert result["advice"] == "unknown"
    assert result["metric_coverage"]["ttft"]["priced_steps"] == int(damage == "valid")
    if damage == "valid":
        assert row["local_changes"][0]["saved_us"] == pytest.approx(0.0697)
    else:
        assert not row["local_changes"]
        assert row["reason"] == ("incomplete_parent_graph" if damage == "missing"
                                 else "inconsistent_parent_graph")


@pytest.mark.parametrize("source", ["frozen", "cache", "history"])
@pytest.mark.parametrize("guard", ["", " if enabled else old(x)"], ids=["confirmed", "uncertain"])
def test_legacy_quant_groups_keep_timing_and_scope_without_output_evidence(
    task, tmp_path, monkeypatch, source, guard,
):
    plan, pending, policy, _ = _operator_case(
        _tp2(task), tmp_path, "ascend_qsa_shared_dynamic_quant(x)" + guard)
    settings = plan["evaluation_settings"]
    del policy["operator_pairs"]
    request = dict(phase="prefill", lengths=[4096], prefix=0)
    timing = dict(request, ms=0.0006, bottleneck="compute", calibration="uncalibrated")
    cost = dict(duration_us=0.1, exposed_us=0.08, compute_ops=0, hbm_total_bytes=384,
                link_bytes=0, source="evaluated_origin")
    summary = dict(request, groups=[
        dict(role="main", rank=0, op=op, kernel="DynamicQuant", stream=0, shape=[4096, 96],
             dtype="bf16", origins=[op], producer=["norm", "x"], outputs=["int8"],
             consumer_ports=["q"], instances={f"r0:s0:i0:s0.l0.{op}": cost})
        for op in ("qkv_quant", "index_wq_quant")
    ])
    policy.update(table=[timing], operator_table=[summary])
    predict = Mock(side_effect=AssertionError("unexpected SDK call"))
    monkeypatch.setattr(prepare, "predict", predict)
    monkeypatch.setattr(_mindie_sim, "predict", predict)
    if source == "cache":
        case = dict(task[3], tp=2, steps=[request])
        del case["window"]
        settings["mindie_screening"] = policy = prepare.prepare(settings, case, cached=policy)
        assert policy["operator_table"] == [summary]
    elif source == "history":
        path, groups, group = screening._series(tmp_path, plan, pending)
        group["prepared"] = dict(operator_table=[summary])
        path.parent.mkdir(exist_ok=True)
        durable_write_json(path, dict(groups=groups))
        policy["operator_table"] = []
    _plan.validate_mindie(settings)
    screening.predict(tmp_path, plan, pending)
    predict.assert_not_called()
    result = read(tmp_path, "s1")["s1"]
    effect, = result["operator_steps"][0]["effects"]
    assert policy["table"] == [timing] and result["advice"] == "unknown"
    assert effect["status"] == "scope" and effect["instances"] == 2
    assert "bounds" not in effect and "reference" not in effect
    coverage = result["metric_coverage"]["ttft"]
    assert coverage["scoped_steps"] == 1 and coverage["upper_bound_steps"] == 0


def test_incomplete_parent_graph_with_groups_is_invalid(task, tmp_path):
    plan, pending, policy, _ = _operator_case(task, tmp_path)
    step = _operator_step("qkv_quant", "index_wq_quant", "qkv", "index_wq")
    summary = _mindie_ops.summarize(step, policy["table"][0])
    summary.update(reason="incomplete_parent_graph", span_ns=5_000_000)
    policy["operator_table"] = [summary]
    (tmp_path / "attempt/candidate/model.py").write_text(
        "def forward(x): return ascend_qsa_shared_dynamic_quant(x)")
    screening.predict(tmp_path, plan, pending)
    result = read(tmp_path, "s1")["s1"]
    assert result["metric_coverage"]["ttft"]["upper_bound_steps"] == 0
    assert result["operator_steps"][0]["reason"] == "invalid_operator_summary"
    assert result["operator_steps"][0]["effects"][0]["status"] == "unknown"


@pytest.mark.parametrize("damage", ["fallback", "dropped", "stripped", "packed"])
def test_corrupt_parent_cannot_supply_candidate_prices(task, tmp_path, damage):
    plan, pending, policy, pair = _operator_case(task, tmp_path)
    pair["occurrences"] = ["r0:s0:i0:s0.l0.shared.down"]
    pair["costs_us"]["new"] = 0.02
    row, = policy["table"]
    step = _timeline_step()
    row["ms"] = step.span_ns / 1e6
    entry = _mindie_ops.summarize(step, row)
    policy["operator_table"] = [_mindie_ops.pack(entry)]
    settings = plan["evaluation_settings"]
    _plan.validate_mindie(settings)
    entry["groups"][-1]["instances"][pair["occurrences"][0]]["duration_us"] = 0.12
    if damage == "packed":
        entry = _mindie_ops.pack(entry)
    else:
        del entry["graph"]
        if damage == "fallback":
            entry["reason"] = "incomplete_parent_graph"
        elif damage == "stripped":
            del entry["span_ns"], entry["ranks"]
    policy["operator_table"] = [entry]
    with pytest.raises(ValueError):
        prepare.prepare(settings, task[3], cached=policy)
    screening.predict(tmp_path, plan, pending)
    result = read(tmp_path, "s1")["s1"]
    assert result["advice"] == "unknown"
    assert result["metric_coverage"]["ttft"]["priced_steps"] == 0
    assert result["operator_steps"][0]["reason"] == "invalid_operator_summary"


@pytest.mark.parametrize("damage", ["cycle", "producer", "shape"])
def test_logical_graph_must_match_local_evidence(task, monkeypatch, damage):
    plan, _, _, case = task
    _step_sdk(monkeypatch)
    settings = plan["evaluation_settings"]
    case["steps"] = [dict(phase="verify", lengths=[128], proposal_tokens=3)]
    settings["mindie_screening"] = policy = prepare.prepare(settings, case)
    entry = _mindie_ops.unpack(policy["operator_table"][0])
    uid, other, _ = entry["graph"]["nodes"]
    nodes = entry["graph"]["nodes"]
    if damage == "cycle":
        nodes[uid]["data"] = [other]
        nodes[other]["control"] = [uid]
    elif damage == "producer":
        nodes[other]["data"] = [uid]
        nodes[other]["producers"] = [[0, "s0.l0.shared.down", "missing"]]
    else:
        entry["groups"][0]["shape"][0] = 4096
    policy["operator_table"] = [_mindie_ops.pack(entry)]
    with pytest.raises(ValueError):
        _plan.validate_mindie(settings)


@pytest.mark.parametrize("reason", ["affine_device_abi_unavailable:A2:Cast:aclnnCast",
                                    "logical_obligation_bijection_mismatch:input_bindings"])
def test_unsupported_middle_step_preserves_neighbours(task, monkeypatch, reason):
    plan, _, _, case = task
    sim = _step_sdk(monkeypatch)
    predict = sim.predict

    def predict_one(step):
        if step.active_tokens == 8:
            raise sim.ModelingError(reason)
        return predict(step)

    sim.predict = predict_one
    case["steps"] = [dict(phase="prefill", lengths=[n]) for n in (4, 8, 16)]
    settings = plan["evaluation_settings"]
    settings["mindie_screening"] = policy = prepare.prepare(settings, case)
    _plan.validate_mindie(settings)
    assert [row["lengths"] for row in policy["table"]] == [[4], [16]]
    gap, = policy["gaps"]
    assert gap["reason"] == reason.split(":")[0] and "ms" not in gap
    if reason.startswith("affine"):
        assert gap["operator"] == "aclnnCast"
    assert policy["operator_table"][1]["shape"]["active_tokens"] == 8


@pytest.mark.parametrize("reason", [
    "catalog_draft_missing", "catalog_draft_mode_missing", "catalog_draft_mode_unavailable:mtp",
])
def test_draft_catalog_gap_is_local_to_explicit_verify(task, monkeypatch, reason):
    plan, _, _, case = task
    sim = _step_sdk(monkeypatch)

    class ModelingError(ValueError):
        pass

    sim.ModelingError = ModelingError
    scenario = SimpleNamespace(parallel=SimpleNamespace(dp=1),
                               speculation=SimpleNamespace(method="none"))
    monkeypatch.setattr(_mindie_sim, "resolve", lambda *_: scenario)
    verify = dict(phase="verify", lengths=[128], proposal_tokens=3, accepted_tokens=2)
    case["steps"] = [dict(phase="prefill", lengths=[128], prefix=124), verify,
                     dict(phase="prefill", lengths=[16])]
    predict = sim.predict
    error = sim.ModelingError(reason)

    def predict_one(step):
        if step.verify_width > 1:
            raise error
        return predict(step)

    sim.predict = Mock(side_effect=predict_one)
    graph = sys.modules["mindie_agent.sim.frontend"]
    monkeypatch.setattr(graph, "build_logical_graph", Mock(side_effect=error))
    settings = plan["evaluation_settings"]
    policy = prepare.prepare(settings, case)
    assert [s["lengths"] for s in policy["table"]] == [[128], [16]]
    assert policy["gaps"] == [dict(verify, prefix=0, reason=reason.partition(":")[0])]
    assert policy["operator_table"][1]["shape"]["active_tokens"] == 4
    assert not policy.get("verification")
    reused = prepare.prepare(settings, case, cached=policy)
    assert reused["operator_table"] == policy["operator_table"] and reused["gaps"] == policy["gaps"]
    for step, failure in [(case["steps"][0], error), (verify, ValueError(reason)),
                          (verify, sim.ModelingError("deployment_mismatch"))]:
        sim.predict.side_effect = failure
        with pytest.raises(type(failure)):
            prepare.prepare(settings, dict(case, steps=[step]))
    scenario.speculation.method = "mtp"
    sim.predict.side_effect = error
    with pytest.raises(sim.ModelingError):
        prepare.prepare(settings, dict(case, steps=[verify]))


@pytest.mark.skipif(find_spec("mindie_agent") is None, reason="requires the optional MindIE SDK")
def test_sdk_worker_keeps_requests_around_unsupported_verify(tmp_path):
    config = dict(soc="Ascend910_9362", tensor_parallel_size=2, data_parallel_size=2)
    conditions = dict(runtime="CANN", model="qwen3-8b", precision="bf16", effective_config=config)
    settings = dict(protocol_id="fixture", conditions=conditions)
    lengths = [128, 96, 64]
    verify = dict(phase="verify", lengths=lengths, proposal_tokens=3, accepted_tokens=2)
    case = dict(model=conditions["model"], sku=config["soc"], reuse=10, noise=0.04, steps=[
        dict(phase="prefill", lengths=[128], prefix=124), verify,
        dict(phase="decode", lengths=lengths), dict(phase="prefill", lengths=[16]),
    ])
    evaluation = tmp_path / "evaluation.json"
    evaluation.write_text(json.dumps(settings))

    def prepare_cli(name, workload, *args):
        request, output = tmp_path / "case.json", tmp_path / name
        request.write_text(json.dumps(workload))
        subprocess.run([sys.executable, "-I", "-B", prepare.__file__, evaluation, request, output,
                        *args], check=True)
        return json.loads(output.read_bytes())["mindie_screening"]

    eager = prepare_cli("eager.json", dict(case, history={"cold": [120]}))
    assert [r["lengths"] for r in eager["table"]] == [[128], lengths, [16]]
    assert eager["gaps"] == [dict(verify, prefix=0, reason="catalog_draft_mode_missing")]
    assert not eager.get("verification")
    assert eager["operator_table"][1]["shape"]["active_tokens"] == 12
    reused = prepare_cli("reuse.json", case, "--reuse", tmp_path / "eager.json")
    assert "deferred" not in reused
    settings["mindie_screening"] = prepare_cli("deferred.json", case)
    _plan.validate_mindie(settings)
    plan = dict(evaluation_settings=settings, mindie_history_by_epoch=True)
    base = dict(kind="baseline", attempt_id="base", conditions=conditions, reference_epoch=0)
    screening.record_full_run(tmp_path, plan, base, "cold", 120, 100, deadline=time.time() + 120)
    delayed = screening._series(tmp_path, plan, base)[2]["prepared"]
    for field in ("table", "gaps", "operator_table"):
        assert eager[field] == reused[field] == delayed[field]


@pytest.mark.parametrize("defer", [True, False])
def test_logical_only_cache_keeps_budget_gap(task, tmp_path, monkeypatch, defer):
    plan, pending, _, case = task
    settings = plan["evaluation_settings"]
    _step_sdk(monkeypatch)
    verify = dict(phase="verify", lengths=[131072], proposal_tokens=3, accepted_tokens=2)
    case.update(steps=[verify], history={"cold": [120]}, reuse=20)
    cached = prepare.prepare(settings, case)
    prefill = dict(phase="prefill", lengths=[4096])
    case.update(steps=[verify, prefill, prefill], estimate_seconds=999)
    if defer:
        case.pop("history")
    settings["mindie_screening"] = policy = prepare.prepare(settings, case, cached=cached)
    _plan.validate_mindie(settings)
    assert not policy["table"] and policy["operator_table"] == cached["operator_table"]
    screening.record_full_run(tmp_path, plan, pending["parent"], "cold", 120, 100,
                              deadline=time.time() + 240)
    _admit(tmp_path, pending, {"model.py": ["R3_model_graph"]})
    (tmp_path / "attempt/candidate/model.py").write_text(
        "def forward(x): return _overlap_replicated_mlp(x) if x.shape[0] == 2 else x")
    screening.predict(tmp_path, plan, pending)
    result = read(tmp_path, "s1")["s1"]
    assert result["metric_coverage"]["ttft"]["missing_steps"] == 1
    assert result["metric_coverage"]["tpot"]["missing_steps"] == 1
    abi, budget = result["unmodeled_steps"]
    assert abi == cached["gaps"][0] and budget["phase"] == "prefill"
    assert "budget" in budget["reason"] and "ms" not in budget
    assert result["operator_steps"][0]["effects"][0]["rows"] == [2]
    assert result["step_guard_basis"] == "global_step_hypothesis"


@pytest.mark.parametrize("damage", ["timing", "gap", "overlap", "deferred"])
def test_duplicate_evidence_rejected_before_reuse(task, damage):
    plan, _, policy, case = task
    first = policy["table"][0]
    gap = dict(case["steps"][1], reason="preparation_budget")
    if damage == "timing":
        policy["table"].insert(0, dict(first, ms=1))
    elif damage == "deferred":
        policy["deferred"] = dict(python=sys.executable, steps=[first], estimate_seconds=0)
    elif damage == "gap":
        policy.update(table=[first], gaps=[gap, dict(gap, reason="simulation_unavailable")])
    else:
        policy.update(gaps=[gap])
    with pytest.raises(ValueError):
        _plan.validate_mindie(plan["evaluation_settings"])
    with pytest.raises(ValueError):
        prepare.prepare(plan["evaluation_settings"], case, cached=policy)


def test_history_bounds_all_epochs_and_preserves_last_readable_index(task, tmp_path, monkeypatch):
    plan, pending, _, case = task
    settings = plan["evaluation_settings"]
    case.pop("history")
    settings["mindie_screening"] = prepare.prepare(settings, case)
    row = dict(case["steps"][0], ms=5, prefix=0)
    entry = _mindie_ops.summarize(_operator_step("o_proj", layers=5), row)
    monkeypatch.setattr(screening, "_prepare_missing", lambda *_: dict(
        table=[row], operator_table=[deepcopy(entry)], cpu_seconds=1))
    monkeypatch.setattr(service_io, "JSON_SIZE_LIMIT", 14000)
    path = tmp_path / ".private/mindie/history.json"
    for epoch in range(8):
        base = dict(pending["parent"], reference_epoch=epoch, attempt_id=f"b{epoch}")
        screening.record_full_run(tmp_path, plan, base, "cold", 120, 100)
        groups = service_io.read(path)["groups"]
        assert len(groups) == epoch + 1
        for i, group in enumerate(groups):
            assert group["scope"]["reference_epoch"] == i and group["attempts"] == [f"b{i}"]
            assert group["cold"] == [120] and group["cpu_seconds"] >= 1
            assert group["prepared"]["table"] == [row]
    assert groups[0]["prepared"]["operator_gap"] == "operator_summary_limit"
    assert groups[-1]["prepared"]["operator_table"] == [entry]
    before = path.read_bytes()
    too_large = dict(base, attempt_id="overflow", reference_epoch=8, stage_id="x" * 14000)
    with pytest.raises(ValueError, match="history"):
        screening.record_full_run(tmp_path, plan, too_large, "cold", 120, 100)
    assert path.read_bytes() == before


def test_verified_timeout_uses_last_checkpoint(tmp_path, monkeypatch):
    from inferrsi.harness.executor import local_process

    path = tmp_path / "result.json"
    first = [dict(phase="decode", prefix=0, lengths=[16], ms=2)]
    durable_write_json(path, dict(table=first, cpu_seconds=1))
    timed_out = dict(status="timeout", cleanup_verified=True, result_path=str(path))
    job = dict(identity={}, steps=first, budget_seconds=2)
    monkeypatch.setattr(local_process, "execute_command", lambda *args, **kwargs: timed_out)
    assert prepare.predict(job) == first
    assert job["cpu_seconds"] == 1 and job["unavailable"] == "preparation_timeout"
    assert _mindie_sim.worker_result(dict(timed_out, status="failed")) == {
        "unavailable": "simulation_failed",
    }
    timed_out["cleanup_verified"] = False
    with pytest.raises(RuntimeError, match="cleanup"):
        prepare.predict(job)


def test_duplicate_deferred_timings_leave_a_gap_and_keep_cached_rows(task, tmp_path, monkeypatch):
    plan, pending, policy, case = task
    first, second = policy["table"]
    settings = plan["evaluation_settings"]
    case.pop("history")
    cached = dict(policy, table=[first])
    settings["mindie_screening"] = prepare.prepare(settings, case, cached=cached)
    monkeypatch.setattr(screening, "_prepare_missing", lambda *_: dict(
        table=[second, dict(second, ms=1)]))
    screening.record_full_run(tmp_path, plan, pending["parent"], "cold", 120, 100)
    prepared = screening._series(tmp_path, plan, pending)[2]["prepared"]
    assert prepared["gaps"] == [dict(case["steps"][1], prefix=0, reason="preparation_error")]
    assert "table" not in prepared and settings["mindie_screening"]["table"] == [first]
