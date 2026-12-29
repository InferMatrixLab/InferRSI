import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

from inferrsi.benchmark.artifacts import atomic_write_json, sha256
from inferrsi.benchmark.validators.numerical_ruler import (
    METRICS,
    MetamorphicRule,
    NumericalRulerGate,
    TensorArtifact,
    TensorContract,
    _quantile_abs,
    _round_to_dtype,
    compare_tensors,
    load_tensor,
    measure_sample,
    summarize,
)
from inferrsi.harness.evaluator import inspect_project_step

CONTRACT = TensorContract(dtype="bfloat16", ndim=2, nan_policy="forbid")
CONTROL = {"core_precision": "bf16", "shape_case": "m65_n128_k256", "backend": "cpu"}
MULTIPLIERS = {name: 2.0 for name in METRICS}
GATE = NumericalRulerGate(
    matched_controls=("core_precision", "shape_case", "backend"),
    multipliers=MULTIPLIERS,
    bias_sigma=4.0,
    aggregate_budget_limit=1.0,
)
DATASET = "numerical-ruler-fixture-v1"

HARNESS_SETTINGS = {
    "quality key only": {"quality_key": "passed", "metric_key": "unused"},
    "frozen benchmark": {
        "quality_key": "passed",
        "metric_key": "unused",
        "quality_benchmark": DATASET,
    },
    "frozen benchmark and bound": {
        "quality_key": "passed",
        "metric_key": "unused",
        "quality_benchmark": DATASET,
        "quality_bound": {
            "metric": "passed",
            "comparator": "equal",
            "limit": 1,
            "unit": "boolean",
        },
    },
}


def _measured_record(
    sample_id: str,
    ratio: float = 0.5,
    *,
    contract: TensorContract = CONTRACT,
    gate: NumericalRulerGate = GATE,
    dataset: str = DATASET,
    **overrides,
) -> dict:
    metrics = {name: ratio for name in METRICS}
    metrics.update(overrides)
    return {
        "id": sample_id,
        "status": "MEASURED",
        "reasons": [],
        "dataset": dataset,
        "contract": contract.record(),
        "gate": gate.record(),
        "controls": {field: CONTROL[field] for field in gate.matched_controls},
        "metrics": metrics,
        "artifacts": {
            "ruler": {"dtype": "float64", "shape": [4, 8], "sha256": "a" * 64},
            "precision_ref": {"dtype": contract.dtype, "shape": [4, 8], "sha256": "b" * 64},
            "candidate": {"dtype": contract.dtype, "shape": [4, 8], "sha256": "c" * 64},
        },
    }


def _missing_record(sample_id: str) -> dict:
    return {"id": sample_id, "status": "INCONCLUSIVE", "reasons": ["ruler_missing"]}


def _retained_for(records: list[dict]) -> dict[str, str]:
    retained: dict[str, str] = {}
    for rec in records:
        sid = rec["id"]
        for role, meta in (rec.get("artifacts") or {}).items():
            if role == "metamorphic":
                for rule_name, rule_meta in meta.items():
                    rel = rule_meta.get("retained_path") or f"tensors/{sid}_meta_{rule_name}.pt"
                    rule_meta["retained_path"] = rel
                    retained[rel] = rule_meta["sha256"]
            else:
                rel = meta.get("retained_path") or f"tensors/{sid}_{role}.pt"
                meta["retained_path"] = rel
                retained[rel] = meta["sha256"]
    return retained


def _inspect_harness(tmp_path, report: dict, settings: dict) -> dict:
    result = tmp_path / "execution" / "quality-candidate" / "result.json"
    result.parent.mkdir(parents=True, exist_ok=True)
    result.write_text(json.dumps(report, allow_nan=False), encoding="utf-8")
    return inspect_project_step(
        tmp_path,
        settings,
        {"id": "quality-candidate", "phase": "quality", "side": "candidate"},
        {"status": "completed"},
    )


def test_module_imports_without_loading_torch():
    root = Path(__file__).resolve().parents[2]
    env = {**os.environ, "PYTHONPATH": str(root / "src")}
    code = (
        "import sys; "
        "import inferrsi.benchmark.validators; "
        "import inferrsi.benchmark.validators.numerical_ruler; "
        "assert 'torch' not in sys.modules; "
        "assert 'numpy' not in sys.modules"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    assert completed.returncode == 0


@pytest.mark.parametrize(
    "change",
    [
        {"matched_controls": ()},
        {"matched_controls": ["core_precision"]},
        {"matched_controls": ({"bad": 1},)},
        {"matched_controls": ("core_precision", "core_precision")},
        {"multipliers": {"max_abs": 2.0}},
        {"multipliers": {**MULTIPLIERS, "max_abs": 0.0}},
        {"multipliers": {**MULTIPLIERS, "eta_fro": -1.0}},
        {"multipliers": {**MULTIPLIERS, "p999_abs": float("inf")}},
        {"multipliers": {**MULTIPLIERS, "signed_bias": True}},
        {"bias_sigma": 0.0},
        {"bias_sigma": False},
        {"aggregate_budget_limit": -0.5},
        {"aggregate_budget_limit": float("nan")},
        {
            "metamorphic_rules": (
                MetamorphicRule("dup", 2.0, 0),
                MetamorphicRule("dup", 0.5, 0),
            )
        },
    ],
)
def test_gate_requires_explicit_positive_finite_parameters(change):
    fields = {
        "matched_controls": GATE.matched_controls,
        "multipliers": MULTIPLIERS,
        "bias_sigma": 4.0,
        "aggregate_budget_limit": 1.0,
        **change,
    }
    with pytest.raises(ValueError):
        NumericalRulerGate(**fields)


@pytest.mark.parametrize(
    "fields",
    [
        {"dtype": "int8", "ndim": 2},
        {"dtype": "bfloat16"},
        {"dtype": "bfloat16", "shape": ()},
        {"dtype": "bfloat16", "shape": (0, 8)},
        {"dtype": "bfloat16", "shape": (True, 8)},
        {"dtype": "bfloat16", "shape": (4, 8), "ndim": 3},
        {"dtype": "bfloat16", "ndim": 2, "nan_policy": "ignore"},
    ],
)
def test_tensor_contract_rejects_invalid_declarations(fields):
    with pytest.raises(ValueError):
        TensorContract(**fields)


@pytest.mark.parametrize(
    "name, factor, ulps",
    [
        ("", 2.0, 0),
        ("non_pow2", 3.0, 0),
        ("zero", 0.0, 0),
        ("neg", -2.0, 0),
        ("bool_ulp", 2.0, True),
        ("neg_ulp", 2.0, -1),
    ],
)
def test_metamorphic_rule_requires_power_of_two_factor_and_nonnegative_int_ulps(
    name, factor, ulps
):
    with pytest.raises(ValueError):
        MetamorphicRule(name, factor, ulps)


def test_gate_and_artifact_snapshot_inputs_against_later_mutation():
    torch = pytest.importorskip("torch")
    mult = dict(MULTIPLIERS)
    rules = [MetamorphicRule("scale2", 2.0, 0)]
    gate = NumericalRulerGate(("core_precision",), mult, 4.0, 0.9, rules)
    rec = _measured_record("a", ratio=0.95, gate=gate)
    before = summarize([rec], CONTRACT, gate, dataset=DATASET)
    mult["max_abs"] = 100.0
    rules.clear()
    after = summarize([rec], CONTRACT, gate, dataset=DATASET)
    assert before == after and after["verdict"] == "FAIL"
    assert len(gate.metamorphic_rules) == 1
    with pytest.raises(TypeError):
        gate.multipliers["max_abs"] = 10.0

    ctrl = dict(CONTROL)
    art = TensorArtifact(torch.ones((4, 8), dtype=torch.bfloat16), ctrl)
    ctrl["core_precision"] = "fp8"
    assert art.control["core_precision"] == "bf16"
    with pytest.raises(TypeError):
        art.control["core_precision"] = "fp8"


def test_legal_tiled_accumulation_order_passes_while_core_downgrade_fails():
    torch = pytest.importorskip("torch")
    gen = torch.Generator().manual_seed(2026)
    a = torch.randn((65, 256), generator=gen, dtype=torch.bfloat16)
    b = torch.randn((256, 128), generator=gen, dtype=torch.bfloat16)

    ruler_t = a.double() @ b.double()
    ref_t = (a.float() @ b.float()).to(torch.bfloat16)

    acc = torch.zeros((65, 128), dtype=torch.float32)
    for k0 in range(0, 256, 64):
        acc = acc + a[:, k0 : k0 + 64].float() @ b[k0 : k0 + 64, :].float()
    tiled_cand = acc.to(torch.bfloat16)

    ruler = TensorArtifact(ruler_t, CONTROL)
    ref = TensorArtifact(ref_t, CONTROL)
    good = TensorArtifact(tiled_cand, CONTROL)

    res_good = measure_sample("tiled_bf16", ruler, ref, good, CONTRACT, GATE, dataset=DATASET)
    report_good = summarize(
        [res_good],
        CONTRACT,
        GATE,
        dataset=DATASET,
        retained_evidence=_retained_for([res_good]),
    )
    assert report_good["verdict"] == "PASS" and report_good["passed"] is True
    assert json.loads(json.dumps(report_good, allow_nan=False))["verdict"] == "PASS"

    def fake_fp8_quant(x):
        xf = x.float()
        exp = torch.floor(torch.log2(xf.abs().clamp_min(1e-12)))
        step = torch.pow(2.0, exp - 3)
        return (torch.round(xf / step) * step).to(torch.bfloat16)

    downgraded = (fake_fp8_quant(a).float() @ fake_fp8_quant(b).float()).to(torch.bfloat16)
    bad = TensorArtifact(downgraded, CONTROL)
    res_bad = measure_sample("downgraded_fp8", ruler, ref, bad, CONTRACT, GATE, dataset=DATASET)
    report_bad = summarize([res_bad], CONTRACT, GATE, dataset=DATASET)
    assert report_bad["verdict"] == "FAIL" and report_bad["passed"] is False
    assert any("budget_ratio" in r for r in report_bad["reasons"])


def test_round_toward_zero_truncation_is_caught_by_signed_bias():
    torch = pytest.importorskip("torch")
    gen = torch.Generator().manual_seed(7)
    ruler_t = (torch.rand((128, 256), generator=gen, dtype=torch.float64) + 2.0)
    ref_t = ruler_t.to(torch.float32).to(torch.bfloat16)
    bits = ruler_t.to(torch.float32).view(torch.int32) & (-65536)
    rz_cand_t = bits.view(torch.float32).to(torch.bfloat16)

    res = measure_sample(
        "rz_trunc",
        TensorArtifact(ruler_t, CONTROL),
        TensorArtifact(ref_t, CONTROL),
        TensorArtifact(rz_cand_t, CONTROL),
        CONTRACT,
        GATE,
        dataset=DATASET,
    )
    report = summarize([res], CONTRACT, GATE, dataset=DATASET)
    assert report["verdict"] == "FAIL"
    assert any("signed_bias" in r for r in report["reasons"])


def test_missing_prescale_underflow_is_caught_by_norm_ratio():
    torch = pytest.importorskip("torch")
    ruler_t = torch.full((64, 512), 2.0**-11, dtype=torch.float64)
    ruler_t[:, 0] = 0.02
    ref_t = ruler_t.to(torch.bfloat16)
    collapsed_t = ref_t.clone()
    collapsed_t[:, 1:] = 0.0

    res = measure_sample(
        "norm_collapse",
        TensorArtifact(ruler_t, CONTROL),
        TensorArtifact(ref_t, CONTROL),
        TensorArtifact(collapsed_t, CONTROL),
        CONTRACT,
        GATE,
        dataset=DATASET,
    )
    report = summarize([res], CONTRACT, GATE, dataset=DATASET)
    assert report["verdict"] == "FAIL"
    assert any("norm_ratio" in r for r in report["reasons"])


def test_overflowing_bar_is_inconclusive_and_strict_json_safe():
    torch = pytest.importorskip("torch")
    fp64_contract = TensorContract(dtype="float64", ndim=2, nan_policy="forbid")
    wide_gate = NumericalRulerGate(
        matched_controls=GATE.matched_controls,
        multipliers={name: 1e200 for name in METRICS},
        bias_sigma=4.0,
        aggregate_budget_limit=1.0,
    )
    ruler = TensorArtifact(torch.tensor([[0.0, 1.0]], dtype=torch.float64), CONTROL)
    ref = TensorArtifact(torch.tensor([[1e200, 1.0]], dtype=torch.float64), CONTROL)
    cand = TensorArtifact(torch.tensor([[5e199, 1.0]], dtype=torch.float64), CONTROL)

    res = measure_sample(
        "bar_overflow", ruler, ref, cand, fp64_contract, wide_gate, dataset=DATASET
    )
    assert res["status"] == "INCONCLUSIVE"
    assert all(r.startswith("nonfinite_tolerance_bar:") for r in res["reasons"])
    rep = summarize([res], fp64_contract, wide_gate, dataset=DATASET)
    assert rep["verdict"] == "INCONCLUSIVE" and rep["passed"] is None
    assert json.loads(json.dumps(rep, allow_nan=False))["verdict"] == "INCONCLUSIVE"

    cand_blowup = TensorArtifact(torch.tensor([[1e200, -1e200]], dtype=torch.float64), CONTROL)
    res_fail = measure_sample(
        "cand_overflow", ruler, ruler, cand_blowup, fp64_contract, GATE, dataset=DATASET
    )
    assert res_fail["status"] == "FAIL"
    rep_fail = summarize([res_fail], fp64_contract, GATE, dataset=DATASET)
    assert json.loads(json.dumps(rep_fail, allow_nan=False))["verdict"] == "FAIL"


def test_dual_mode_nan_and_padded_tail_isolation():
    torch = pytest.importorskip("torch")
    prop_contract = TensorContract(dtype="float32", ndim=2, nan_policy="propagate")
    ruler_t = torch.ones((16, 8), dtype=torch.float64)
    ruler_t[2, 3] = float("nan")
    ref_t = ruler_t.to(torch.float32)
    cand_ok = ref_t.clone()
    cand_ok[12:, :] = float("nan")

    r_art = TensorArtifact(ruler_t, CONTROL, valid_tokens=12, padding_dim=0)
    p_art = TensorArtifact(ref_t, CONTROL, valid_tokens=12, padding_dim=0)
    c_ok = TensorArtifact(cand_ok, CONTROL, valid_tokens=12, padding_dim=0)
    res_isolated = measure_sample(
        "isolated", r_art, p_art, c_ok, prop_contract, GATE, dataset=DATASET
    )
    rep_ok = summarize(
        [res_isolated],
        prop_contract,
        GATE,
        dataset=DATASET,
        retained_evidence=_retained_for([res_isolated]),
    )
    assert rep_ok["verdict"] == "PASS"

    cand_swallow = cand_ok.clone()
    cand_swallow[2, 3] = 0.0
    res_swallow = measure_sample(
        "swallowed",
        r_art,
        p_art,
        TensorArtifact(cand_swallow, CONTROL, valid_tokens=12, padding_dim=0),
        prop_contract,
        GATE,
    )
    assert res_swallow["status"] == "FAIL"
    assert res_swallow["reasons"][0].startswith("candidate_nan_swallowed")

    cand_leak = cand_ok.clone()
    cand_leak[11, 0] = float("nan")
    res_leak = measure_sample(
        "leaked",
        r_art,
        p_art,
        TensorArtifact(cand_leak, CONTROL, valid_tokens=12, padding_dim=0),
        prop_contract,
        GATE,
    )
    assert res_leak["status"] == "FAIL"
    assert res_leak["reasons"][0].startswith("candidate_nan_contamination")

    forbid_contract = TensorContract(dtype="float32", ndim=2, nan_policy="forbid")
    both_bad = measure_sample(
        "forbid_both_nonfinite",
        r_art,
        p_art,
        TensorArtifact(cand_leak, CONTROL, valid_tokens=12, padding_dim=0),
        forbid_contract,
        GATE,
    )
    assert both_bad["status"] == "FAIL"
    assert both_bad["reasons"] == ["candidate_nonfinite: 2 non-finite active elements"]

    bad_ctrl = {**CONTROL, "backend": "cuda"}
    cand_vs_bad_ref = measure_sample(
        "forbid_cand_nan_with_bad_ref_control",
        TensorArtifact(ruler_t, bad_ctrl, valid_tokens=12, padding_dim=0),
        p_art,
        TensorArtifact(cand_leak, CONTROL, valid_tokens=12, padding_dim=0),
        forbid_contract,
        GATE,
    )
    assert cand_vs_bad_ref["status"] == "FAIL"
    assert cand_vs_bad_ref["reasons"] == ["candidate_nonfinite: 2 non-finite active elements"]

    finite_cand = torch.ones((16, 8), dtype=torch.float32)
    finite_cand[12:, :] = float("nan")
    ref_only_bad = measure_sample(
        "forbid_ref_only_nonfinite",
        r_art,
        p_art,
        TensorArtifact(finite_cand, CONTROL, valid_tokens=12, padding_dim=0),
        forbid_contract,
        GATE,
    )
    assert ref_only_bad["status"] == "INCONCLUSIVE"
    assert ref_only_bad["reasons"] == ["nonfinite_ruler", "nonfinite_precision_ref"]


def test_propagate_infinity_respects_format_infinity_capability():
    torch = pytest.importorskip("torch")
    if not hasattr(torch, "float8_e5m2fnuz") or not hasattr(torch, "float8_e5m2"):
        pytest.skip("PyTorch build lacks float8_e5m2 / float8_e5m2fnuz")

    ruler = torch.tensor([[1.0, float("inf"), -2.0, float("-inf")]], dtype=torch.float32)

    fnuz_contract = TensorContract(dtype="float8_e5m2fnuz", ndim=2, nan_policy="propagate")
    ref_fnuz = ruler.to(torch.float8_e5m2fnuz)
    cand_fnuz = ref_fnuz.clone()
    fnuz_res = measure_sample(
        "fnuz_inf",
        TensorArtifact(ruler, CONTROL),
        TensorArtifact(ref_fnuz, CONTROL),
        TensorArtifact(cand_fnuz, CONTROL),
        fnuz_contract,
        GATE,
        dataset=DATASET,
    )
    assert (
        summarize(
            [fnuz_res],
            fnuz_contract,
            GATE,
            dataset=DATASET,
            retained_evidence=_retained_for([fnuz_res]),
        )["verdict"]
        == "PASS"
    )

    e5m2_contract = TensorContract(dtype="float8_e5m2", ndim=2, nan_policy="propagate")
    ref_e5m2 = ruler.to(torch.float8_e5m2)
    cand_flipped = torch.tensor(
        [[1.0, float("-inf"), -2.0, float("-inf")]], dtype=torch.float32
    ).to(torch.float8_e5m2)
    e5m2_bad = measure_sample(
        "e5m2_flipped_inf",
        TensorArtifact(ruler, CONTROL),
        TensorArtifact(ref_e5m2, CONTROL),
        TensorArtifact(cand_flipped, CONTROL),
        e5m2_contract,
        GATE,
    )
    assert e5m2_bad["status"] == "FAIL"
    assert e5m2_bad["reasons"][0].startswith("candidate_inf_mismatch")


def test_zero_ulp_power_of_two_metamorphic_rule_catches_double_scaling():
    torch = pytest.importorskip("torch")
    rule = MetamorphicRule("qk_descale_reciprocal", output_factor=1.0, max_ulps=0)
    meta_gate = NumericalRulerGate(
        matched_controls=GATE.matched_controls,
        multipliers=MULTIPLIERS,
        bias_sigma=4.0,
        aggregate_budget_limit=1.0,
        metamorphic_rules=(rule,),
    )
    ruler_t = torch.linspace(-1.5, 1.5, 64, dtype=torch.float64).reshape(8, 8)
    ref_t = ruler_t.to(torch.bfloat16)
    cand_t = ref_t.clone()

    ok = measure_sample(
        "invariant_ok",
        TensorArtifact(ruler_t, CONTROL),
        TensorArtifact(ref_t, CONTROL),
        TensorArtifact(cand_t, CONTROL),
        CONTRACT,
        meta_gate,
        metamorphic={"qk_descale_reciprocal": TensorArtifact(cand_t.clone(), CONTROL)},
        dataset=DATASET,
    )
    assert (
        summarize(
            [ok],
            CONTRACT,
            meta_gate,
            dataset=DATASET,
            retained_evidence=_retained_for([ok]),
        )["verdict"]
        == "PASS"
    )

    broken_scaled = (cand_t.float() * 1.015625).to(torch.bfloat16)
    bad = measure_sample(
        "double_scaled",
        TensorArtifact(ruler_t, CONTROL),
        TensorArtifact(ref_t, CONTROL),
        TensorArtifact(cand_t, CONTROL),
        CONTRACT,
        meta_gate,
        metamorphic={"qk_descale_reciprocal": TensorArtifact(broken_scaled, CONTROL)},
    )
    assert bad["status"] == "FAIL"
    assert bad["reasons"][0].startswith("metamorphic_violation[qk_descale_reciprocal]")

    fp64_contract = TensorContract(dtype="float64", shape=(1, 1), nan_policy="forbid")
    one_ulp_gate = NumericalRulerGate(
        matched_controls=GATE.matched_controls,
        multipliers=MULTIPLIERS,
        bias_sigma=4.0,
        aggregate_budget_limit=1.0,
        metamorphic_rules=(MetamorphicRule("unit_pow2", output_factor=1.0, max_ulps=1),),
    )
    x = math.nextafter(1024.0, 0.0)
    one_below = math.nextafter(x, 0.0)
    two_below = math.nextafter(one_below, 0.0)
    base_art = TensorArtifact(torch.tensor([[x]], dtype=torch.float64), CONTROL)

    one_step_res = measure_sample(
        "one_ulp_below_pow2",
        base_art,
        base_art,
        base_art,
        fp64_contract,
        one_ulp_gate,
        metamorphic={
            "unit_pow2": TensorArtifact(torch.tensor([[one_below]], dtype=torch.float64), CONTROL)
        },
    )
    assert one_step_res["status"] == "MEASURED"
    assert one_step_res["diagnostics"]["metamorphic"]["unit_pow2"]["worst_ulp"] == 1.0

    two_step_res = measure_sample(
        "two_ulp_below_pow2",
        base_art,
        base_art,
        base_art,
        fp64_contract,
        one_ulp_gate,
        metamorphic={
            "unit_pow2": TensorArtifact(torch.tensor([[two_below]], dtype=torch.float64), CONTROL)
        },
    )
    assert two_step_res["status"] == "FAIL"
    assert "worst 2 ULP" in two_step_res["reasons"][0]


def test_large_quantile_subsample_and_even_median_json_safety():
    torch = pytest.importorskip("torch")
    large = torch.zeros((1 << 24) + 4, dtype=torch.float64)
    assert _quantile_abs(torch, large, 0.999) == 0.0
    large[-1] = 7.5
    assert _quantile_abs(torch, large, 1.0) == 7.5

    fp32_contract = TensorContract(dtype="float32", shape=(1,), nan_policy="forbid")
    tiny_mult_gate = NumericalRulerGate(
        matched_controls=GATE.matched_controls,
        multipliers={name: 1e-308 for name in METRICS},
        bias_sigma=4.0,
        aggregate_budget_limit=1.0,
    )
    r_one = TensorArtifact(torch.tensor([1.0], dtype=torch.float64), CONTROL)
    c_two = TensorArtifact(torch.tensor([2.0], dtype=torch.float32), CONTROL)
    s1 = measure_sample(
        "even_m1", r_one, c_two, c_two, fp32_contract, tiny_mult_gate, dataset=DATASET
    )
    s2 = measure_sample(
        "even_m2", r_one, c_two, c_two, fp32_contract, tiny_mult_gate, dataset=DATASET
    )
    even_rep = summarize([s1, s2], fp32_contract, tiny_mult_gate, dataset=DATASET)
    assert even_rep["verdict"] == "FAIL"
    assert all(math.isfinite(v) for v in even_rep["aggregate"]["median"].values())
    assert json.loads(json.dumps(even_rep, allow_nan=False))["verdict"] == "FAIL"


def test_fp8_single_rounding_zero_norm_scaling_and_propagate_precedence(tmp_path):
    torch = pytest.importorskip("torch")
    if hasattr(torch, "float8_e4m3fn"):
        below_mid = 1.0625 - 2.0**-52
        exact_tie = 1.0625
        above_mid = 1.0625 + 2.0**-25
        odd_tie = 1.1875
        pts = torch.tensor(
            [below_mid, exact_tie, above_mid, odd_tie, 1000.0, -1000.0], dtype=torch.float64
        )
        assert _round_to_dtype(torch, pts, "float8_e4m3fn").tolist() == [
            1.0,
            1.0,
            1.125,
            1.25,
            448.0,
            -448.0,
        ]
        fp8_contract = TensorContract(dtype="float8_e4m3fn", shape=(3,), nan_policy="forbid")
        unit_gate = NumericalRulerGate(
            matched_controls=GATE.matched_controls,
            multipliers={name: 1.0 for name in METRICS},
            bias_sigma=1.0,
            aggregate_budget_limit=1.0,
        )
        r_fp8 = TensorArtifact(
            torch.tensor([above_mid, 1.0, above_mid], dtype=torch.float64), CONTROL
        )
        ref_fp8 = TensorArtifact(
            torch.tensor([1.125, 1.0, 1.125], dtype=torch.float32).to(torch.float8_e4m3fn),
            CONTROL,
        )
        cand_fp8 = TensorArtifact(
            torch.tensor([1.0, 1.125, 1.0], dtype=torch.float32).to(torch.float8_e4m3fn),
            CONTROL,
        )
        fp8_res = measure_sample(
            "fp8_single_round",
            r_fp8,
            ref_fp8,
            cand_fp8,
            fp8_contract,
            unit_gate,
            dataset=DATASET,
        )
        fp8_rep = summarize(
            [fp8_res],
            fp8_contract,
            unit_gate,
            dataset=DATASET,
            retained_evidence=_retained_for([fp8_res]),
        )
        assert fp8_rep["verdict"] == "FAIL" and fp8_rep["passed"] is False

    fp64_vec = TensorContract(dtype="float64", shape=(2,), nan_policy="forbid")
    tight_unit_gate = NumericalRulerGate(
        matched_controls=GATE.matched_controls,
        multipliers={name: 1.0 for name in METRICS},
        bias_sigma=1.0,
        aggregate_budget_limit=0.25,
    )
    for vec in ([0.0, 0.0], [1e-200, 1e-200]):
        art = TensorArtifact(torch.tensor(vec, dtype=torch.float64), CONTROL)
        exact_res = measure_sample(
            "exact_vec", art, art, art, fp64_vec, tight_unit_gate, dataset=DATASET
        )
        exact_rep = summarize(
            [exact_res],
            fp64_vec,
            tight_unit_gate,
            dataset=DATASET,
            retained_evidence=_retained_for([exact_res]),
        )
        assert exact_rep["verdict"] == "PASS" and exact_rep["passed"] is True
        assert exact_res["metrics"]["norm_ratio"] == 0.0

    z_art = TensorArtifact(torch.tensor([0.0, 0.0], dtype=torch.float64), CONTROL)
    nz_art = TensorArtifact(torch.tensor([1e-5, 0.0], dtype=torch.float64), CONTROL)
    tiny_art = TensorArtifact(torch.tensor([1e-200, 1e-200], dtype=torch.float64), CONTROL)
    nonzero_vs_zero = measure_sample("nz_vs_zero", z_art, z_art, nz_art, fp64_vec, tight_unit_gate)
    assert nonzero_vs_zero["status"] == "FAIL"
    tiny_collapse = measure_sample(
        "tiny_collapse", tiny_art, tiny_art, z_art, fp64_vec, tight_unit_gate, dataset=DATASET
    )
    assert (
        summarize([tiny_collapse], fp64_vec, tight_unit_gate, dataset=DATASET)["verdict"] == "FAIL"
    )

    prop_1d = TensorContract(dtype="float32", shape=(1,), nan_policy="propagate")
    r_fin = TensorArtifact(torch.tensor([1.0], dtype=torch.float64), CONTROL)
    p_bad_ctrl = TensorArtifact(
        torch.tensor([1.0], dtype=torch.float32), {**CONTROL, "backend": "cuda"}
    )
    c_nan = TensorArtifact(torch.tensor([float("nan")], dtype=torch.float32), CONTROL)
    ms_prop = measure_sample("prop_bad_ref_ctrl", r_fin, p_bad_ctrl, c_nan, prop_1d, GATE)
    assert ms_prop["status"] == "FAIL"
    assert ms_prop["reasons"] == [
        "candidate_nan_contamination: 1 finite active elements became NaN/Inf"
    ]

    r_pt = tmp_path / "prop_ruler.pt"
    c_pt = tmp_path / "prop_cand.pt"
    torch.save(torch.tensor([1.0], dtype=torch.float64), r_pt)
    torch.save(torch.tensor([float("nan")], dtype=torch.float32), c_pt)
    r_sha = sha256(r_pt)
    missing_ref_rep = compare_tensors(
        [
            {
                "id": "missing_ref",
                "ruler": {"path": r_pt, "control": CONTROL, "sha256": r_sha},
                "precision_ref": {
                    "path": tmp_path / "absent_ref.pt",
                    "control": CONTROL,
                    "sha256": r_sha,
                },
                "candidate": {"path": c_pt, "control": CONTROL},
            },
            {
                "id": "missing_scale",
                "ruler": {"path": r_pt, "control": CONTROL, "sha256": r_sha},
                "precision_ref": {
                    "path": tmp_path / "absent_ref2.pt",
                    "control": CONTROL,
                    "sha256": r_sha,
                },
                "scale": {
                    "path": tmp_path / "absent_scale.pt",
                    "control": CONTROL,
                    "sha256": r_sha,
                },
                "candidate": {"path": c_pt, "control": CONTROL},
            },
            {
                "id": "missing_ruler",
                "ruler": {
                    "path": tmp_path / "absent_ruler.pt",
                    "control": CONTROL,
                    "sha256": r_sha,
                },
                "precision_ref": {
                    "path": tmp_path / "absent_ref3.pt",
                    "control": CONTROL,
                    "sha256": r_sha,
                },
                "candidate": {"path": c_pt, "control": CONTROL},
            },
        ],
        prop_1d,
        GATE,
        dataset=DATASET,
    )
    by_id = {s["id"]: (s["status"], s["reasons"]) for s in missing_ref_rep["samples"]}
    assert by_id["missing_ref"] == (
        "FAIL",
        ["candidate_nan_contamination: 1 finite active elements became NaN/Inf"],
    )
    assert by_id["missing_scale"] == (
        "FAIL",
        ["candidate_nan_contamination: 1 finite active elements became NaN/Inf"],
    )
    assert by_id["missing_ruler"][0] == "INCONCLUSIVE"
    assert missing_ref_rep["verdict"] == "FAIL"


def test_extreme_eta_fro_compensated_signed_bias_and_incomplete_metamorphic(tmp_path):
    torch = pytest.importorskip("torch")
    step_dir = tmp_path / "step"
    step_dir.mkdir()

    def write_pt(name: str, values: list[float]):
        p = step_dir / f"{name}.pt"
        torch.save(torch.tensor(values, dtype=torch.float64), p)
        return p

    def make_sample(sid: str, r_vals, p_vals, c_vals, meta=None):
        rp = write_pt(f"{sid}_r", r_vals)
        pp = write_pt(f"{sid}_p", p_vals)
        cp = write_pt(f"{sid}_c", c_vals)
        entry = {
            "id": sid,
            "ruler": {"path": rp, "control": CONTROL, "sha256": sha256(rp)},
            "precision_ref": {"path": pp, "control": CONTROL, "sha256": sha256(pp)},
            "candidate": {"path": cp, "control": CONTROL},
        }
        if meta is not None:
            entry["metamorphic"] = meta
        return entry

    fp64_1d = TensorContract(dtype="float64", ndim=1, nan_policy="forbid")
    eta_gate = NumericalRulerGate(
        matched_controls=GATE.matched_controls,
        multipliers={**{m: 4.0 for m in METRICS}, "eta_fro": 1.0},
        bias_sigma=1.0,
        aggregate_budget_limit=1.0,
    )
    eta_rep = compare_tensors(
        [
            make_sample(
                "eta_big",
                [1e308, 1e308, 1e308, 1e308],
                [7.5e307, 1e308, 1e308, 1e308],
                [5e307, 1e308, 1e308, 1e308],
            )
        ],
        fp64_1d,
        eta_gate,
        dataset=DATASET,
        step_dir=step_dir,
    )
    assert eta_rep["verdict"] == "FAIL" and eta_rep["passed"] is False
    assert eta_rep["samples"][0]["metrics"]["eta_fro"] == pytest.approx(2.0)

    bias_gate = NumericalRulerGate(
        matched_controls=GATE.matched_controls,
        multipliers={m: 2.0 for m in METRICS},
        bias_sigma=1.0,
        aggregate_budget_limit=1.0,
    )
    big_bias_rep = compare_tensors(
        [
            make_sample(
                "bias_big",
                [-5e307, -5e307],
                [1e307, 1e307],
                [5e307, 5e307],
            )
        ],
        fp64_1d,
        bias_gate,
        dataset=DATASET,
        step_dir=step_dir,
    )
    scaled_bias_rep = compare_tensors(
        [
            make_sample(
                "bias_unit",
                [-0.5, -0.5],
                [0.1, 0.1],
                [0.5, 0.5],
            )
        ],
        fp64_1d,
        bias_gate,
        dataset=DATASET,
        step_dir=step_dir,
    )
    assert big_bias_rep["verdict"] == "PASS" and big_bias_rep["passed"] is True
    assert big_bias_rep["samples"][0]["metrics"]["signed_bias"] == pytest.approx(
        scaled_bias_rep["samples"][0]["metrics"]["signed_bias"]
    )

    x, y = 2.0**-6, 2.0**-60
    perm_a = compare_tensors(
        [make_sample("perm_a", [1.0, 0.0, 1.0], [1.0 + x, 0.0, 1.0 - x], [1.0 + x, y, 1.0 - x])],
        fp64_1d,
        bias_gate,
        dataset=DATASET,
        step_dir=step_dir,
    )
    perm_b = compare_tensors(
        [make_sample("perm_b", [1.0, 1.0, 0.0], [1.0 + x, 1.0 - x, 0.0], [1.0 + x, 1.0 - x, y])],
        fp64_1d,
        bias_gate,
        dataset=DATASET,
        step_dir=step_dir,
    )
    assert perm_a["verdict"] == "FAIL" and perm_b["verdict"] == "FAIL"
    assert (
        perm_a["samples"][0]["diagnostics"]["candidate_error"]["signed_bias"]
        == perm_b["samples"][0]["diagnostics"]["candidate_error"]["signed_bias"]
    )

    id_rule = MetamorphicRule("identity", output_factor=1.0, max_ulps=0)
    meta_gate = NumericalRulerGate(
        matched_controls=GATE.matched_controls,
        multipliers={m: 2.0 for m in METRICS},
        bias_sigma=1.0,
        aggregate_budget_limit=1.0,
        metamorphic_rules=(id_rule,),
    )
    scaled_bad_ctrl = write_pt("meta_bad_ctrl", [1.5])
    over_bad_ctrl = compare_tensors(
        [
            make_sample(
                "over_bad_ctrl",
                [1.0],
                [1.125],
                [1.5],
                meta={
                    "identity": {"path": scaled_bad_ctrl, "control": {**CONTROL, "backend": "x"}}
                },
            )
        ],
        fp64_1d,
        meta_gate,
        dataset=DATASET,
        step_dir=step_dir,
    )
    over_missing_meta = compare_tensors(
        [
            make_sample(
                "over_missing_meta",
                [1.0],
                [1.125],
                [1.5],
                meta={"identity": {"path": step_dir / "no_meta.pt", "control": CONTROL}},
            )
        ],
        fp64_1d,
        meta_gate,
        dataset=DATASET,
        step_dir=step_dir,
    )
    assert over_bad_ctrl["verdict"] == "FAIL" and over_bad_ctrl["passed"] is False
    assert over_missing_meta["verdict"] == "FAIL" and over_missing_meta["passed"] is False

    tight_meta_gate = NumericalRulerGate(
        matched_controls=GATE.matched_controls,
        multipliers={m: 2.0 for m in METRICS},
        bias_sigma=1.0,
        aggregate_budget_limit=0.4,
        metamorphic_rules=(id_rule,),
    )
    agg_over_missing_meta = compare_tensors(
        [make_sample("agg_over_meta", [1.0], [1.125], [1.125])],
        fp64_1d,
        tight_meta_gate,
        dataset=DATASET,
        step_dir=step_dir,
    )
    assert agg_over_missing_meta["verdict"] == "FAIL"
    assert any(r.startswith("aggregate: ") for r in agg_over_missing_meta["reasons"])

    ok_triple_missing_meta = compare_tensors(
        [
            make_sample(
                "ok_missing_meta",
                [1.0],
                [1.125],
                [1.125],
                meta={"identity": {"path": step_dir / "no_meta2.pt", "control": CONTROL}},
            )
        ],
        fp64_1d,
        meta_gate,
        dataset=DATASET,
        step_dir=step_dir,
    )
    assert (
        ok_triple_missing_meta["verdict"] == "INCONCLUSIVE"
        and ok_triple_missing_meta["passed"] is None
    )
    assert ok_triple_missing_meta["samples"][0]["reasons"] == ["metamorphic[identity]_missing"]


def test_aggregate_limit_and_harness_quality_step_mapping(tmp_path):
    tight_gate = NumericalRulerGate(
        matched_controls=GATE.matched_controls,
        multipliers=MULTIPLIERS,
        bias_sigma=4.0,
        aggregate_budget_limit=0.85,
    )
    agg_fail = summarize(
        [_measured_record(name, ratio=0.95, gate=tight_gate) for name in ("s1", "s2", "s3")],
        CONTRACT,
        tight_gate,
        dataset=DATASET,
    )
    assert [s["status"] for s in agg_fail["samples"]] == ["PASS", "PASS", "PASS"]
    assert agg_fail["verdict"] == "FAIL" and agg_fail["passed"] is False
    assert agg_fail["reasons"][0].startswith("aggregate: ")

    mixed_agg_fail = summarize(
        [_measured_record("s1", ratio=0.95, gate=tight_gate), _missing_record("missing")],
        CONTRACT,
        tight_gate,
        dataset=DATASET,
    )
    assert [s["status"] for s in mixed_agg_fail["samples"]] == ["PASS", "INCONCLUSIVE"]
    assert mixed_agg_fail["aggregate"]["median"]["max_abs"] == 0.95
    assert mixed_agg_fail["verdict"] == "FAIL" and mixed_agg_fail["passed"] is False
    assert any(r.startswith("aggregate: ") for r in mixed_agg_fail["reasons"])

    mixed_agg_inc = summarize(
        [_measured_record("s1", ratio=0.5, gate=tight_gate), _missing_record("missing")],
        CONTRACT,
        tight_gate,
        dataset=DATASET,
    )
    assert mixed_agg_inc["aggregate"]["violations"] == []
    assert mixed_agg_inc["verdict"] == "INCONCLUSIVE" and mixed_agg_inc["passed"] is None

    mixed = summarize(
        [_measured_record("bad", max_abs=1.4), _missing_record("missing")],
        CONTRACT,
        GATE,
        dataset=DATASET,
    )
    assert mixed["verdict"] == "FAIL" and mixed["passed"] is False

    even_huge = summarize(
        [_measured_record("h1", ratio=1e308), _measured_record("h2", ratio=1e308)],
        CONTRACT,
        GATE,
        dataset=DATASET,
    )
    assert even_huge["verdict"] == "FAIL"
    assert even_huge["aggregate"]["median"]["max_abs"] == 1e308
    assert json.loads(json.dumps(even_huge, allow_nan=False))["verdict"] == "FAIL"

    step_dir = tmp_path / "execution" / "quality-candidate" / "tensors"
    step_dir.mkdir(parents=True)
    ok_files = {}
    for role, payload in (
        ("ruler", b"ok-ruler"),
        ("precision_ref", b"ok-ref"),
        ("candidate", b"ok-cand"),
    ):
        fpath = step_dir / f"ok_{role}.pt"
        fpath.write_bytes(payload)
        ok_files[role] = sha256(fpath)
    ok_rec = {
        **_measured_record("ok", 0.4),
        "artifacts": {
            "ruler": {"dtype": "float64", "shape": [4, 8], "sha256": ok_files["ruler"]},
            "precision_ref": {
                "dtype": "bfloat16",
                "shape": [4, 8],
                "sha256": ok_files["precision_ref"],
            },
            "candidate": {
                "dtype": "bfloat16",
                "shape": [4, 8],
                "sha256": ok_files["candidate"],
            },
        },
    }

    for settings in HARNESS_SETTINGS.values():
        pass_rep = summarize(
            [ok_rec],
            CONTRACT,
            GATE,
            dataset=DATASET,
            retained_evidence=_retained_for([ok_rec]),
        )
        unretained_rep = summarize([ok_rec], CONTRACT, GATE, dataset=DATASET)
        assert unretained_rep["verdict"] == "INCONCLUSIVE" and unretained_rep["passed"] is None
        assert unretained_rep["reasons"] == ["missing_or_incomplete_retained_evidence"]
        fail_rep = summarize([_measured_record("bad", 1.3)], CONTRACT, GATE, dataset=DATASET)
        inc_rep = summarize([_missing_record("gap")], CONTRACT, GATE, dataset=DATASET)
        assert _inspect_harness(tmp_path, pass_rep, settings)["status"] == "completed"
        unretained_harness = _inspect_harness(tmp_path, unretained_rep, settings)
        assert unretained_harness["status"] == "infrastructure_failure"
        assert unretained_harness["reason"] == "missing_boolean_quality_evidence"
        rejected = _inspect_harness(tmp_path, fail_rep, settings)
        assert rejected["status"] == "candidate_failure"
        assert rejected["reason"] == "candidate_check_rejected"
        missing_ev = _inspect_harness(tmp_path, inc_rep, settings)
        assert missing_ev["status"] == "infrastructure_failure"
        assert missing_ev["reason"] == "missing_boolean_quality_evidence"


def test_retained_evidence_validation_and_step_tamper_detection_without_torch(tmp_path):
    step_dir = tmp_path / "execution" / "quality-candidate"
    tensors_dir = step_dir / "tensors"
    tensors_dir.mkdir(parents=True)
    ruler_pt = tensors_dir / "ruler.pt"
    ref_pt = tensors_dir / "ref.pt"
    cand_pt = tensors_dir / "cand.pt"
    ruler_pt.write_bytes(b"frozen-ruler-bytes")
    ref_pt.write_bytes(b"frozen-ref-bytes")
    cand_pt.write_bytes(b"candidate-bytes")

    r_sha, p_sha, c_sha = sha256(ruler_pt), sha256(ref_pt), sha256(cand_pt)
    rec = {
        **_measured_record("s0", ratio=0.4),
        "artifacts": {
            "ruler": {
                "dtype": "float64",
                "shape": [4, 8],
                "sha256": r_sha,
                "retained_path": "tensors/ruler.pt",
            },
            "precision_ref": {
                "dtype": "bfloat16",
                "shape": [4, 8],
                "sha256": p_sha,
                "retained_path": "tensors/ref.pt",
            },
            "candidate": {
                "dtype": "bfloat16",
                "shape": [4, 8],
                "sha256": c_sha,
                "retained_path": "tensors/cand.pt",
            },
        },
    }
    retained = {
        "tensors/ruler.pt": r_sha,
        "tensors/ref.pt": p_sha,
        "tensors/cand.pt": c_sha,
    }
    report = summarize([rec], CONTRACT, GATE, dataset=DATASET, retained_evidence=retained)
    assert report["verdict"] == "PASS" and report["passed"] is True
    assert report["retained_evidence"] == retained

    partial_rep = summarize(
        [rec],
        CONTRACT,
        GATE,
        dataset=DATASET,
        retained_evidence={"tensors/ruler.pt": r_sha, "tensors/ref.pt": p_sha},
    )
    assert partial_rep["verdict"] == "INCONCLUSIVE" and partial_rep["passed"] is None
    assert partial_rep["reasons"] == ["missing_or_incomplete_retained_evidence"]

    with pytest.raises(ValueError, match="step-relative"):
        summarize(
            [rec],
            CONTRACT,
            GATE,
            dataset=DATASET,
            retained_evidence={"../escape.pt": c_sha},
        )
    with pytest.raises(ValueError, match="does not match"):
        summarize(
            [rec],
            CONTRACT,
            GATE,
            dataset=DATASET,
            retained_evidence={"tensors/cand.pt": "0" * 64},
        )
    with pytest.raises(ValueError, match="ruler, precision_ref, and candidate"):
        summarize(
            [{k: v for k, v in rec.items() if k != "artifacts"}],
            CONTRACT,
            GATE,
            dataset=DATASET,
        )

    settings = HARNESS_SETTINGS["frozen benchmark and bound"]
    ok = _inspect_harness(tmp_path, report, settings)
    assert ok["status"] == "completed"
    assert ok["evidence_files"]["execution/quality-candidate/tensors/cand.pt"] == c_sha

    cand_pt.write_bytes(b"tampered-candidate-bytes")
    tampered = inspect_project_step(
        tmp_path,
        settings,
        {"id": "quality-candidate", "phase": "quality", "side": "candidate"},
        {"status": "completed"},
    )
    assert tampered["status"] == "infrastructure_failure"
    assert tampered["reason"] == "retained_quality_evidence_changed"


def test_identical_digest_roles_still_require_distinct_retained_files_without_torch():
    r_sha = "1" * 64
    same_sha = "2" * 64
    rec = {
        **_measured_record("identical_ref_cand", ratio=0.0),
        "artifacts": {
            "ruler": {
                "dtype": "float64",
                "shape": [4, 8],
                "sha256": r_sha,
                "retained_path": "tensors/ruler.pt",
            },
            "precision_ref": {
                "dtype": "bfloat16",
                "shape": [4, 8],
                "sha256": same_sha,
                "retained_path": "tensors/ref.pt",
            },
            "candidate": {
                "dtype": "bfloat16",
                "shape": [4, 8],
                "sha256": same_sha,
                "retained_path": "tensors/cand.pt",
            },
        },
    }

    missing_cand = summarize(
        [rec],
        CONTRACT,
        GATE,
        dataset=DATASET,
        retained_evidence={"tensors/ruler.pt": r_sha, "tensors/ref.pt": same_sha},
    )
    assert missing_cand["verdict"] == "INCONCLUSIVE" and missing_cand["passed"] is None
    assert missing_cand["reasons"] == ["missing_or_incomplete_retained_evidence"]

    full_rep = summarize(
        [rec],
        CONTRACT,
        GATE,
        dataset=DATASET,
        retained_evidence={
            "tensors/ruler.pt": r_sha,
            "tensors/ref.pt": same_sha,
            "tensors/cand.pt": same_sha,
        },
    )
    assert full_rep["verdict"] == "PASS" and full_rep["passed"] is True

    aliased_rec = {
        **rec,
        "artifacts": {
            **rec["artifacts"],
            "candidate": {**rec["artifacts"]["candidate"], "retained_path": "tensors/ref.pt"},
        },
    }
    with pytest.raises(ValueError, match="distinct \\(retained_path, key\\)"):
        summarize(
            [aliased_rec],
            CONTRACT,
            GATE,
            dataset=DATASET,
            retained_evidence={"tensors/ruler.pt": r_sha, "tensors/ref.pt": same_sha},
        )

    packed_sha = "3" * 64
    cand_sha = "4" * 64
    packed_rec = {
        **_measured_record("packed_refs", ratio=0.1),
        "artifacts": {
            "ruler": {
                "dtype": "float64",
                "shape": [4, 8],
                "sha256": packed_sha,
                "retained_path": "tensors/refs.pt",
                "key": "ruler",
            },
            "precision_ref": {
                "dtype": "bfloat16",
                "shape": [4, 8],
                "sha256": packed_sha,
                "retained_path": "tensors/refs.pt",
                "key": "precision_ref",
            },
            "candidate": {
                "dtype": "bfloat16",
                "shape": [4, 8],
                "sha256": cand_sha,
                "retained_path": "tensors/cand.pt",
            },
        },
    }
    packed_rep = summarize(
        [packed_rec],
        CONTRACT,
        GATE,
        dataset=DATASET,
        retained_evidence={"tensors/refs.pt": packed_sha, "tensors/cand.pt": cand_sha},
    )
    assert packed_rep["verdict"] == "PASS" and packed_rep["passed"] is True


def test_compare_tensors_verifies_file_hashes_and_weights_only_loading(tmp_path):
    torch = pytest.importorskip("torch")
    ruler_t = torch.linspace(0.25, 2.0, 32, dtype=torch.float64).reshape(4, 8)
    ref_t = ruler_t.to(torch.bfloat16)
    cand_t = ref_t.clone()
    wrong_dtype_t = ruler_t.to(torch.float32)

    paths = {
        "ruler": tmp_path / "ruler.pt",
        "ref": tmp_path / "ref.pt",
        "cand": tmp_path / "cand.pt",
        "wrong_dtype": tmp_path / "wrong_dtype.pt",
    }
    torch.save({"out": ruler_t}, paths["ruler"])
    torch.save(ref_t, paths["ref"])
    torch.save(cand_t, paths["cand"])
    torch.save(wrong_dtype_t, paths["wrong_dtype"])

    ruler_art = load_tensor(paths["ruler"], CONTROL, key="out")
    ref_art = load_tensor(paths["ref"], CONTROL)

    def make_entry(sample_id, cand_path, ruler_sha=ruler_art.sha256):
        return {
            "id": sample_id,
            "ruler": {
                "path": str(paths["ruler"]),
                "key": "out",
                "control": CONTROL,
                "sha256": ruler_sha,
            },
            "precision_ref": {
                "path": str(paths["ref"]),
                "control": CONTROL,
                "sha256": ref_art.sha256,
            },
            "candidate": {"path": str(cand_path), "control": CONTROL},
        }

    unretained_report = compare_tensors(
        [make_entry("clean", paths["cand"])], CONTRACT, GATE, dataset=DATASET
    )
    assert unretained_report["samples"][0]["status"] == "PASS"
    assert unretained_report["verdict"] == "INCONCLUSIVE"
    assert unretained_report["passed"] is None
    assert unretained_report["reasons"] == ["missing_or_incomplete_retained_evidence"]

    mixed_report = compare_tensors(
        [
            make_entry("clean", paths["cand"]),
            make_entry("tampered_ruler", paths["cand"], ruler_sha="0" * 64),
            make_entry("missing_cand", tmp_path / "absent.pt"),
            make_entry("bad_contract", paths["wrong_dtype"], ruler_sha="0" * 64),
        ],
        CONTRACT,
        GATE,
        dataset=DATASET,
    )
    statuses = {s["id"]: (s["status"], s["reasons"][:1]) for s in mixed_report["samples"]}
    assert statuses["clean"] == ("PASS", [])
    assert statuses["tampered_ruler"] == ("INCONCLUSIVE", ["ruler_hash_mismatch"])
    assert statuses["missing_cand"] == ("INCONCLUSIVE", ["candidate_missing"])
    assert statuses["bad_contract"][0] == "FAIL"
    assert statuses["bad_contract"][1][0].startswith("candidate_tensor_contract: dtype")
    assert mixed_report["verdict"] == "FAIL"

    nan_cand_pt = tmp_path / "nan_cand.pt"
    nan_cand_t = cand_t.clone()
    nan_cand_t[0, 0] = float("nan")
    torch.save(nan_cand_t, nan_cand_pt)
    nan_with_bad_ruler = compare_tensors(
        [make_entry("nan_cand_bad_ruler", nan_cand_pt, ruler_sha="0" * 64)],
        CONTRACT,
        GATE,
        dataset=DATASET,
    )
    assert nan_with_bad_ruler["samples"][0]["status"] == "FAIL"
    assert nan_with_bad_ruler["samples"][0]["reasons"] == [
        "candidate_nonfinite: 1 non-finite active elements"
    ]
    assert nan_with_bad_ruler["verdict"] == "FAIL"

    step_dir = tmp_path / "execution" / "quality-candidate"
    step_tensors = step_dir / "tensors"
    step_tensors.mkdir(parents=True)
    step_paths = {
        "ruler": step_tensors / "ruler.pt",
        "ref": step_tensors / "ref.pt",
        "cand": step_tensors / "cand.pt",
    }
    torch.save({"out": ruler_t}, step_paths["ruler"])
    torch.save(ref_t, step_paths["ref"])
    torch.save(cand_t, step_paths["cand"])
    step_entry = {
        "id": "step_s0",
        "ruler": {
            "path": step_paths["ruler"],
            "key": "out",
            "control": CONTROL,
            "sha256": sha256(step_paths["ruler"]),
        },
        "precision_ref": {
            "path": step_paths["ref"],
            "control": CONTROL,
            "sha256": sha256(step_paths["ref"]),
        },
        "candidate": {"path": step_paths["cand"], "control": CONTROL},
    }
    step_report = compare_tensors(
        [step_entry], CONTRACT, GATE, dataset=DATASET, step_dir=step_dir
    )
    assert step_report["verdict"] == "PASS" and step_report["passed"] is True
    assert set(step_report["retained_evidence"]) == {
        "tensors/ruler.pt",
        "tensors/ref.pt",
        "tensors/cand.pt",
    }
    sample_arts = step_report["samples"][0]["artifacts"]
    assert step_report["retained_evidence"]["tensors/ruler.pt"] == sample_arts["ruler"]["sha256"]
    assert step_report["retained_evidence"]["tensors/cand.pt"] == sample_arts["candidate"]["sha256"]

    atomic_write_json(step_dir / "result.json", step_report)
    settings = HARNESS_SETTINGS["frozen benchmark and bound"]
    step_def = {"id": "quality-candidate", "phase": "quality", "side": "candidate"}
    assert inspect_project_step(tmp_path, settings, step_def, {"status": "completed"})[
        "status"
    ] == "completed"

    torch.save(cand_t + 1.0, step_paths["cand"])
    after_tamper = inspect_project_step(tmp_path, settings, step_def, {"status": "completed"})
    assert after_tamper["status"] == "infrastructure_failure"
    assert after_tamper["reason"] == "retained_quality_evidence_changed"

    corrupt_pt = tmp_path / "corrupt.pt"
    corrupt_pt.write_bytes(b"PK\x03\x04truncated-archive")
    corrupt_report = compare_tensors(
        [make_entry("corrupt_cand", corrupt_pt)], CONTRACT, GATE, dataset=DATASET
    )
    assert corrupt_report["verdict"] == "INCONCLUSIVE"
    assert corrupt_report["samples"][0]["reasons"][0].startswith("candidate_undecodable:")

    oversized_report = compare_tensors(
        [step_entry], CONTRACT, GATE, dataset=DATASET, step_dir=step_dir, max_bytes=16
    )
    assert oversized_report["verdict"] == "INCONCLUSIVE"
    assert oversized_report["samples"][0]["reasons"] == [
        "ruler_too_large",
        "precision_ref_too_large",
        "candidate_too_large",
    ]

    aliased_step_entry = {
        **step_entry,
        "candidate": {"path": step_paths["ref"], "control": CONTROL},
    }
    aliased_report = compare_tensors(
        [aliased_step_entry], CONTRACT, GATE, dataset=DATASET, step_dir=step_dir
    )
    assert aliased_report["verdict"] == "INCONCLUSIVE"
    assert aliased_report["samples"][0]["reasons"] == ["duplicate_role_locator: candidate"]

    with pytest.raises(ValueError, match="inside step_dir"):
        compare_tensors(
            [make_entry("outside", paths["cand"])],
            CONTRACT,
            GATE,
            dataset=DATASET,
            step_dir=step_dir,
        )


def test_frexp_norm_ratios_bigint_mean_and_decoded_candidate_contract(tmp_path):
    torch = pytest.importorskip("torch")
    step_dir = tmp_path / "step"
    step_dir.mkdir()
    fp64_1d = TensorContract(dtype="float64", ndim=1, nan_policy="forbid")

    def save_t(name, tensor):
        p = step_dir / f"{name}.pt"
        torch.save(tensor, p)
        return p

    def pinned_entry(name, values, dt=torch.float64):
        p = save_t(name, torch.tensor(values, dtype=dt))
        return {"path": p, "sha256": sha256(p), "control": CONTROL}

    def cand_entry(name, tensor):
        p = save_t(name, tensor)
        return {"path": p, "control": CONTROL}

    eta_gate = NumericalRulerGate(
        matched_controls=GATE.matched_controls,
        multipliers={**{m: 2.0 for m in METRICS}, "eta_fro": 1.0},
        bias_sigma=1.0,
        aggregate_budget_limit=1.0,
    )
    for tag, x_val, s_val in (
        ("sub", 2.0**-1074, 2.0**-400),
        ("sub4", 4.0 * 2.0**-1074, 4.0 * 2.0**-400),
    ):
        eta_rep = compare_tensors(
            [
                {
                    "id": tag,
                    "ruler": pinned_entry(f"{tag}_r", [1.0] + [0.0] * 15),
                    "precision_ref": pinned_entry(f"{tag}_p", [1.0, x_val] + [0.0] * 14),
                    "candidate": cand_entry(
                        f"{tag}_c",
                        torch.tensor([1.0, 2.0 * x_val] + [0.0] * 14, dtype=torch.float64),
                    ),
                    "scale": pinned_entry(f"{tag}_s", [s_val] * 16),
                }
            ],
            fp64_1d,
            eta_gate,
            dataset=DATASET,
            step_dir=step_dir,
        )
        assert eta_rep["verdict"] == "FAIL" and eta_rep["passed"] is False
        assert eta_rep["samples"][0]["metrics"]["eta_fro"] == pytest.approx(2.0)

    bias_gate = NumericalRulerGate(
        matched_controls=GATE.matched_controls,
        multipliers={m: 2.0 for m in METRICS},
        bias_sigma=1.0,
        aggregate_budget_limit=1.0,
    )
    big_b, mid_l = 2.0**970, 2.0**500
    for tag, div in (("raw", 1.0), ("scaled", 4096.0)):
        b, mid, u = big_b / div, mid_l / div, 1.0 / div
        bias_rep = compare_tensors(
            [
                {
                    "id": f"bias_{tag}",
                    "ruler": pinned_entry(f"b_{tag}_r", [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, b]),
                    "precision_ref": pinned_entry(
                        f"b_{tag}_p", [b, -b, 0.0, 0.0, 0.0, 0.0, b]
                    ),
                    "candidate": cand_entry(
                        f"b_{tag}_c",
                        torch.tensor(
                            [b, -b, mid, -0.5 * mid, -0.5 * mid, u, b], dtype=torch.float64
                        ),
                    ),
                }
            ],
            fp64_1d,
            bias_gate,
            dataset=DATASET,
            step_dir=step_dir,
        )
        assert bias_rep["verdict"] == "FAIL" and bias_rep["passed"] is False
        assert bias_rep["samples"][0]["diagnostics"]["candidate_error"][
            "signed_bias"
        ] == pytest.approx(u / 7.0)

    top = 2.0**1023
    unit_gate = NumericalRulerGate(
        matched_controls=GATE.matched_controls,
        multipliers={m: 1.0 for m in METRICS},
        bias_sigma=1.0,
        aggregate_budget_limit=1.0,
    )
    top_rep = compare_tensors(
        [
            {
                "id": "bias_top",
                "ruler": pinned_entry("bt_r", [0.0, 0.0, top]),
                "precision_ref": pinned_entry("bt_p", [top, top, top]),
                "candidate": cand_entry(
                    "bt_c", torch.tensor([top, top, top], dtype=torch.float64)
                ),
            }
        ],
        fp64_1d,
        unit_gate,
        dataset=DATASET,
        step_dir=step_dir,
    )
    assert top_rep["verdict"] == "PASS" and top_rep["passed"] is True
    assert top_rep["samples"][0]["diagnostics"]["candidate_error"][
        "signed_bias"
    ] == pytest.approx((2.0 / 3.0) * top)

    nr_gate = NumericalRulerGate(
        matched_controls=GATE.matched_controls,
        multipliers={m: 3.0 for m in METRICS},
        bias_sigma=1.0,
        aggregate_budget_limit=1.0,
    )
    for count in (1, 2):
        nr_rep = compare_tensors(
            [
                {
                    "id": f"nr_{count}",
                    "ruler": pinned_entry(f"nr_{count}_r", [1.0] * count),
                    "precision_ref": pinned_entry(f"nr_{count}_p", [2.0**537] * count),
                    "candidate": cand_entry(
                        f"nr_{count}_c",
                        torch.tensor([2.0**538] * count, dtype=torch.float64),
                    ),
                }
            ],
            fp64_1d,
            nr_gate,
            dataset=DATASET,
            step_dir=step_dir,
        )
        assert nr_rep["verdict"] == "PASS" and nr_rep["passed"] is True
        assert nr_rep["samples"][0]["metrics"]["norm_ratio"] == pytest.approx(2.0 / 3.0)

    fp32_1 = TensorContract(dtype="float32", shape=(1,), nan_policy="forbid")
    r_1 = pinned_entry("c_r1", [1.0], torch.float64)
    p_1 = pinned_entry("c_p1", [1.0], torch.float32)

    int_cand = compare_tensors(
        [
            {
                "id": "int_cand",
                "ruler": r_1,
                "precision_ref": p_1,
                "candidate": cand_entry("c_int", torch.tensor([1], dtype=torch.int32)),
            }
        ],
        fp32_1,
        bias_gate,
        dataset=DATASET,
        step_dir=step_dir,
    )
    assert int_cand["verdict"] == "FAIL" and int_cand["passed"] is False
    assert int_cand["samples"][0]["reasons"] == [
        "candidate_tensor_contract: dtype int32 != float32"
    ]

    scalar_cand = compare_tensors(
        [
            {
                "id": "scalar_cand",
                "ruler": r_1,
                "precision_ref": p_1,
                "candidate": cand_entry("c_scalar", torch.tensor(1.0, dtype=torch.float32)),
            }
        ],
        fp32_1,
        bias_gate,
        dataset=DATASET,
        step_dir=step_dir,
    )
    assert scalar_cand["verdict"] == "FAIL" and scalar_cand["passed"] is False
    assert scalar_cand["samples"][0]["reasons"] == [
        "candidate_tensor_contract: shape [] != [1]"
    ]

    empty_cand = compare_tensors(
        [
            {
                "id": "empty_cand",
                "ruler": r_1,
                "precision_ref": p_1,
                "candidate": cand_entry("c_empty", torch.zeros((0,), dtype=torch.float32)),
            }
        ],
        fp32_1,
        bias_gate,
        dataset=DATASET,
        step_dir=step_dir,
    )
    assert empty_cand["verdict"] == "FAIL" and empty_cand["passed"] is False
    assert empty_cand["samples"][0]["reasons"] == [
        "candidate_tensor_contract: shape [0] != [1]"
    ]

    meta_gate = NumericalRulerGate(
        matched_controls=GATE.matched_controls,
        multipliers={m: 2.0 for m in METRICS},
        bias_sigma=1.0,
        aggregate_budget_limit=1.0,
        metamorphic_rules=(MetamorphicRule(name="id", output_factor=1.0, max_ulps=0),),
    )
    int_meta = compare_tensors(
        [
            {
                "id": "int_meta",
                "ruler": r_1,
                "precision_ref": p_1,
                "candidate": cand_entry("c_ok", torch.tensor([1.0], dtype=torch.float32)),
                "metamorphic": {
                    "id": cand_entry("m_int", torch.tensor([1], dtype=torch.int32))
                },
            }
        ],
        fp32_1,
        meta_gate,
        dataset=DATASET,
        step_dir=step_dir,
    )
    assert int_meta["verdict"] == "FAIL" and int_meta["passed"] is False
    assert int_meta["samples"][0]["reasons"] == [
        "metamorphic_contract[id]: dtype int32 != float32"
    ]

    bad_ref = compare_tensors(
        [
            {
                "id": "int_ruler",
                "ruler": pinned_entry("r_int", [1], torch.int32),
                "precision_ref": p_1,
                "candidate": cand_entry("c_ok2", torch.tensor([1.0], dtype=torch.float32)),
            }
        ],
        fp32_1,
        bias_gate,
        dataset=DATASET,
        step_dir=step_dir,
    )
    assert bad_ref["verdict"] == "INCONCLUSIVE" and bad_ref["passed"] is None
    assert bad_ref["samples"][0]["reasons"] == ["ruler_undecodable: ValueError"]

    bad_tokens = compare_tensors(
        [
            {
                "id": "bad_valid_tokens",
                "ruler": r_1,
                "precision_ref": p_1,
                "candidate": {
                    **cand_entry("c_ok3", torch.tensor([1.0], dtype=torch.float32)),
                    "valid_tokens": 5,
                },
            }
        ],
        fp32_1,
        bias_gate,
        dataset=DATASET,
        step_dir=step_dir,
    )
    assert bad_tokens["verdict"] == "INCONCLUSIVE" and bad_tokens["passed"] is None
    assert bad_tokens["samples"][0]["reasons"] == ["candidate_slice_out_of_range"]


def test_canonical_step_paths_and_summarize_metamorphic_evidence_binding(tmp_path):
    step_dir = tmp_path / "execution" / "quality-candidate"
    (step_dir / "tensors").mkdir(parents=True)
    r_pt = step_dir / "r.pt"
    p_pt = step_dir / "p.pt"
    r_pt.write_bytes(b"ruler-bytes")
    p_pt.write_bytes(b"ref-bytes")
    r_sha, p_sha = sha256(r_pt), sha256(p_pt)

    for bad_rel in ("./p.pt", "tensors//p.pt", "tensors/./p.pt", "tensors/p.pt/"):
        bad_rec = {
            **_measured_record("alias", 0.4),
            "artifacts": {
                "ruler": {
                    "dtype": "float64",
                    "shape": [4, 8],
                    "sha256": r_sha,
                    "retained_path": "r.pt",
                },
                "precision_ref": {
                    "dtype": "bfloat16",
                    "shape": [4, 8],
                    "sha256": p_sha,
                    "retained_path": "p.pt",
                },
                "candidate": {
                    "dtype": "bfloat16",
                    "shape": [4, 8],
                    "sha256": p_sha,
                    "retained_path": bad_rel,
                },
            },
        }
        with pytest.raises(ValueError, match="step-relative"):
            summarize(
                [bad_rec],
                CONTRACT,
                GATE,
                dataset=DATASET,
                retained_evidence={"r.pt": r_sha, "p.pt": p_sha, bad_rel: p_sha},
            )
        clean_rec = _measured_record("clean", 0.4)
        with pytest.raises(ValueError, match="step-relative"):
            summarize(
                [clean_rec],
                CONTRACT,
                GATE,
                dataset=DATASET,
                retained_evidence={bad_rel: clean_rec["artifacts"]["candidate"]["sha256"]},
            )

    packed_pt = step_dir / "tensors" / "packed.pt"
    packed_pt.write_bytes(b"packed-archive")
    pk_sha = sha256(packed_pt)
    packed_rec = {
        **_measured_record("packed_ok", 0.4),
        "artifacts": {
            "ruler": {
                "dtype": "float64",
                "shape": [4, 8],
                "sha256": r_sha,
                "retained_path": "r.pt",
            },
            "precision_ref": {
                "dtype": "bfloat16",
                "shape": [4, 8],
                "sha256": pk_sha,
                "retained_path": "tensors/packed.pt",
                "key": "ref",
            },
            "candidate": {
                "dtype": "bfloat16",
                "shape": [4, 8],
                "sha256": pk_sha,
                "retained_path": "tensors/packed.pt",
                "key": "cand",
            },
        },
    }
    packed_rep = summarize(
        [packed_rec],
        CONTRACT,
        GATE,
        dataset=DATASET,
        retained_evidence={"r.pt": r_sha, "tensors/packed.pt": pk_sha},
    )
    assert packed_rep["verdict"] == "PASS" and packed_rep["passed"] is True

    id_rule = MetamorphicRule("id", output_factor=1.0, max_ulps=0)
    meta_gate = NumericalRulerGate(
        matched_controls=GATE.matched_controls,
        multipliers=MULTIPLIERS,
        bias_sigma=4.0,
        aggregate_budget_limit=0.8,
        metamorphic_rules=(id_rule,),
    )
    c_pt = step_dir / "c.pt"
    c_pt.write_bytes(b"cand-bytes")
    c_sha = sha256(c_pt)
    unverified_rec = {
        **_measured_record("no_meta", 0.4, gate=meta_gate),
        "artifacts": {
            "ruler": {
                "dtype": "float64",
                "shape": [4, 8],
                "sha256": r_sha,
                "retained_path": "r.pt",
            },
            "precision_ref": {
                "dtype": "bfloat16",
                "shape": [4, 8],
                "sha256": p_sha,
                "retained_path": "p.pt",
            },
            "candidate": {
                "dtype": "bfloat16",
                "shape": [4, 8],
                "sha256": c_sha,
                "retained_path": "c.pt",
            },
        },
    }
    ret_three = {"r.pt": r_sha, "p.pt": p_sha, "c.pt": c_sha}
    unverified_rep = summarize(
        [unverified_rec],
        CONTRACT,
        meta_gate,
        dataset=DATASET,
        retained_evidence=ret_three,
    )
    assert unverified_rep["verdict"] == "INCONCLUSIVE" and unverified_rep["passed"] is None
    assert unverified_rep["samples"][0]["reasons"] == ["metamorphic_unverified: id"]
    atomic_write_json(step_dir / "result.json", unverified_rep)
    harness_res = inspect_project_step(
        tmp_path,
        HARNESS_SETTINGS["frozen benchmark and bound"],
        {"id": "quality-candidate", "phase": "quality", "side": "candidate"},
        {"status": "completed"},
    )
    assert harness_res["status"] == "infrastructure_failure"

    over_bar_unverified = {
        **unverified_rec,
        "metrics": {name: 1.5 for name in METRICS},
    }
    fail_bar_rep = summarize(
        [over_bar_unverified],
        CONTRACT,
        meta_gate,
        dataset=DATASET,
        retained_evidence=ret_three,
    )
    assert fail_bar_rep["verdict"] == "FAIL" and fail_bar_rep["passed"] is False

    over_agg_unverified = {
        **unverified_rec,
        "metrics": {name: 0.9 for name in METRICS},
    }
    fail_agg_rep = summarize(
        [over_agg_unverified],
        CONTRACT,
        meta_gate,
        dataset=DATASET,
        retained_evidence=ret_three,
    )
    assert fail_agg_rep["verdict"] == "FAIL" and fail_agg_rep["passed"] is False


def test_metamorphic_propagate_negative_valid_tokens_and_missing_candidate_meta(tmp_path):
    torch = pytest.importorskip("torch")
    step_dir = tmp_path / "step"
    step_dir.mkdir()

    def save_t(name, tensor):
        p = step_dir / f"{name}.pt"
        torch.save(tensor, p)
        return p

    def pinned_entry(name, values, dt):
        p = save_t(name, torch.tensor(values, dtype=dt))
        return {"path": p, "sha256": sha256(p), "control": CONTROL}

    def cand_entry(name, tensor):
        p = save_t(name, tensor)
        return {"path": p, "control": CONTROL}

    prop_fp32 = TensorContract(dtype="float32", shape=(3,), nan_policy="propagate")
    id_rule = MetamorphicRule("id", output_factor=1.0, max_ulps=0)
    prop_gate = NumericalRulerGate(
        matched_controls=GATE.matched_controls,
        multipliers={m: 2.0 for m in METRICS},
        bias_sigma=1.0,
        aggregate_budget_limit=1.0,
        metamorphic_rules=(id_rule,),
    )
    vec = [1.0, float("nan"), float("inf")]
    r_prop = pinned_entry("pr_r", vec, torch.float64)
    p_prop = pinned_entry("pr_p", vec, torch.float32)
    c_prop = cand_entry("pr_c", torch.tensor(vec, dtype=torch.float32))

    bad_prop = compare_tensors(
        [
            {
                "id": "swallow_and_flip",
                "ruler": r_prop,
                "precision_ref": p_prop,
                "candidate": c_prop,
                "metamorphic": {
                    "id": cand_entry(
                        "pr_m_bad",
                        torch.tensor([1.0, 0.0, float("-inf")], dtype=torch.float32),
                    )
                },
            }
        ],
        prop_fp32,
        prop_gate,
        dataset=DATASET,
        step_dir=step_dir,
    )
    assert bad_prop["verdict"] == "FAIL" and bad_prop["passed"] is False
    bad_reasons = bad_prop["samples"][0]["reasons"]
    assert any(r.startswith("metamorphic_nan_swallowed[id]") for r in bad_reasons)
    assert any(r.startswith("metamorphic_inf_mismatch[id]") for r in bad_reasons)

    ok_prop = compare_tensors(
        [
            {
                "id": "preserve_nan_inf",
                "ruler": r_prop,
                "precision_ref": p_prop,
                "candidate": c_prop,
                "metamorphic": {
                    "id": cand_entry("pr_m_ok", torch.tensor(vec, dtype=torch.float32))
                },
            }
        ],
        prop_fp32,
        prop_gate,
        dataset=DATASET,
        step_dir=step_dir,
    )
    assert ok_prop["verdict"] == "PASS" and ok_prop["passed"] is True

    prop_4 = TensorContract(dtype="float32", shape=(4,), nan_policy="propagate")
    x4_gate = NumericalRulerGate(
        matched_controls=GATE.matched_controls,
        multipliers={m: 2.0 for m in METRICS},
        bias_sigma=1.0,
        aggregate_budget_limit=1.0,
        metamorphic_rules=(MetamorphicRule("x4", output_factor=4.0, max_ulps=0),),
    )
    ov_vec = [1e38, 1.0, float("nan"), float("inf")]
    ov_rep = compare_tensors(
        [
            {
                "id": "overflow_excluded",
                "ruler": pinned_entry("ov_r", ov_vec, torch.float64),
                "precision_ref": pinned_entry("ov_p", ov_vec, torch.float32),
                "candidate": cand_entry("ov_c", torch.tensor(ov_vec, dtype=torch.float32)),
                "metamorphic": {
                    "x4": cand_entry(
                        "ov_m",
                        torch.tensor(
                            [float("inf"), 4.0, float("nan"), float("inf")],
                            dtype=torch.float32,
                        ),
                    )
                },
            }
        ],
        prop_4,
        x4_gate,
        dataset=DATASET,
        step_dir=step_dir,
    )
    assert ov_rep["verdict"] == "PASS" and ov_rep["passed"] is True

    fp32_1 = TensorContract(dtype="float32", shape=(1,), nan_policy="forbid")
    r_1 = pinned_entry("b_r1", [1.0], torch.float64)
    p_1 = pinned_entry("b_p1", [1.0], torch.float32)
    c_1 = cand_entry("b_c1", torch.tensor([1.0], dtype=torch.float32))
    c_int = cand_entry("b_c_int", torch.tensor([1], dtype=torch.int32))

    for bad_tok in (-1, 2):
        solo = compare_tensors(
            [
                {
                    "id": f"solo_{bad_tok}",
                    "ruler": r_1,
                    "precision_ref": p_1,
                    "candidate": {**c_1, "valid_tokens": bad_tok},
                }
            ],
            fp32_1,
            GATE,
            dataset=DATASET,
            step_dir=step_dir,
        )
        assert solo["verdict"] == "INCONCLUSIVE" and solo["passed"] is None
        assert solo["samples"][0]["reasons"] == ["candidate_slice_out_of_range"]
        batch = compare_tensors(
            [
                {
                    "id": f"tok_{bad_tok}",
                    "ruler": r_1,
                    "precision_ref": p_1,
                    "candidate": {**c_1, "valid_tokens": bad_tok},
                },
                {
                    "id": f"fail_sib_{bad_tok}",
                    "ruler": r_1,
                    "precision_ref": p_1,
                    "candidate": c_int,
                },
            ],
            fp32_1,
            GATE,
            dataset=DATASET,
            step_dir=step_dir,
        )
        assert batch["verdict"] == "FAIL" and batch["passed"] is False
        assert [s["status"] for s in batch["samples"]] == ["INCONCLUSIVE", "FAIL"]

    neg_pad = compare_tensors(
        [
            {
                "id": "neg_pad",
                "ruler": r_1,
                "precision_ref": p_1,
                "candidate": {**c_1, "padding_dim": -1},
            }
        ],
        fp32_1,
        GATE,
        dataset=DATASET,
        step_dir=step_dir,
    )
    assert neg_pad["verdict"] == "INCONCLUSIVE" and neg_pad["passed"] is None
    assert neg_pad["samples"][0]["reasons"] == ["candidate_slice_out_of_range"]

    for non_int_tok in (True, "1", 1.5):
        with pytest.raises(ValueError, match="valid_tokens"):
            compare_tensors(
                [
                    {
                        "id": "bad_type",
                        "ruler": r_1,
                        "precision_ref": p_1,
                        "candidate": {**c_1, "valid_tokens": non_int_tok},
                    }
                ],
                fp32_1,
                GATE,
                dataset=DATASET,
                step_dir=step_dir,
            )

    missing_cand_path = step_dir / "absent_cand.pt"
    fp16_meta_rep = compare_tensors(
        [
            {
                "id": "no_cand_fp16_meta",
                "ruler": r_1,
                "precision_ref": p_1,
                "candidate": {"path": missing_cand_path, "control": CONTROL},
                "metamorphic": {
                    "id": cand_entry("m_fp16", torch.tensor([1.0], dtype=torch.float16))
                },
            }
        ],
        fp32_1,
        prop_gate,
        dataset=DATASET,
        step_dir=step_dir,
    )
    assert fp16_meta_rep["verdict"] == "FAIL" and fp16_meta_rep["passed"] is False
    assert fp16_meta_rep["samples"][0]["reasons"] == [
        "metamorphic_contract[id]: dtype float16 != float32"
    ]

    int32_meta_rep = compare_tensors(
        [
            {
                "id": "no_cand_int32_meta",
                "ruler": r_1,
                "precision_ref": p_1,
                "candidate": {"path": missing_cand_path, "control": CONTROL},
                "metamorphic": {
                    "id": cand_entry("m_int32", torch.tensor([1], dtype=torch.int32))
                },
            }
        ],
        fp32_1,
        prop_gate,
        dataset=DATASET,
        step_dir=step_dir,
    )
    assert int32_meta_rep["verdict"] == "FAIL" and int32_meta_rep["passed"] is False
    assert int32_meta_rep["samples"][0]["reasons"] == [
        "metamorphic_contract[id]: dtype int32 != float32"
    ]

    forbid_gate = NumericalRulerGate(
        matched_controls=GATE.matched_controls,
        multipliers={m: 2.0 for m in METRICS},
        bias_sigma=1.0,
        aggregate_budget_limit=1.0,
        metamorphic_rules=(id_rule,),
    )
    nan_meta_rep = compare_tensors(
        [
            {
                "id": "no_cand_nan_meta",
                "ruler": r_1,
                "precision_ref": p_1,
                "candidate": {"path": missing_cand_path, "control": CONTROL},
                "metamorphic": {
                    "id": cand_entry("m_nan", torch.tensor([float("nan")], dtype=torch.float32))
                },
            }
        ],
        fp32_1,
        forbid_gate,
        dataset=DATASET,
        step_dir=step_dir,
    )
    assert nan_meta_rep["verdict"] == "FAIL" and nan_meta_rep["passed"] is False
    assert nan_meta_rep["samples"][0]["reasons"][0].startswith("metamorphic_nonfinite[id]")

    ok_meta_no_cand = compare_tensors(
        [
            {
                "id": "no_cand_ok_meta",
                "ruler": r_1,
                "precision_ref": p_1,
                "candidate": {"path": missing_cand_path, "control": CONTROL},
                "metamorphic": {
                    "id": cand_entry("m_fp32_ok", torch.tensor([1.0], dtype=torch.float32))
                },
            }
        ],
        fp32_1,
        forbid_gate,
        dataset=DATASET,
        step_dir=step_dir,
    )
    assert ok_meta_no_cand["verdict"] == "INCONCLUSIVE" and ok_meta_no_cand["passed"] is None
    assert ok_meta_no_cand["samples"][0]["reasons"] == ["candidate_missing"]


def test_summarize_rejects_cross_plan_records_without_torch(tmp_path):
    r_sha, p_sha, c_sha = "1" * 64, "2" * 64, "3" * 64
    ret = {"r.pt": r_sha, "p.pt": p_sha, "c.pt": c_sha}
    base_contract = TensorContract(dtype="float32", shape=(4, 8), nan_policy="forbid")
    base_gate = NumericalRulerGate(
        matched_controls=GATE.matched_controls,
        multipliers={m: 4.0 for m in METRICS},
        bias_sigma=4.0,
        aggregate_budget_limit=0.85,
    )
    rec = {
        **_measured_record("s0", 0.5, contract=base_contract, gate=base_gate),
        "dataset": DATASET,
        "artifacts": {
            "ruler": {
                "dtype": "float64",
                "shape": [4, 8],
                "sha256": r_sha,
                "retained_path": "r.pt",
            },
            "precision_ref": {
                "dtype": "float32",
                "shape": [4, 8],
                "sha256": p_sha,
                "retained_path": "p.pt",
            },
            "candidate": {
                "dtype": "float32",
                "shape": [4, 8],
                "sha256": c_sha,
                "retained_path": "c.pt",
            },
        },
    }

    ok_rep = summarize([rec], base_contract, base_gate, dataset=DATASET, retained_evidence=ret)
    assert ok_rep["verdict"] == "PASS" and ok_rep["passed"] is True

    fp16_rep = summarize(
        [rec],
        TensorContract(dtype="float16", shape=(4, 8), nan_policy="forbid"),
        base_gate,
        dataset=DATASET,
        retained_evidence=ret,
    )
    assert fp16_rep["verdict"] == "FAIL" and fp16_rep["passed"] is False
    assert fp16_rep["aggregate"] is None
    assert fp16_rep["samples"][0]["reasons"] == [
        "candidate_tensor_contract: dtype float32 != float16"
    ]

    shape_rep = summarize(
        [rec],
        TensorContract(dtype="float32", shape=(4, 16), nan_policy="forbid"),
        base_gate,
        dataset=DATASET,
        retained_evidence=ret,
    )
    assert shape_rep["verdict"] == "FAIL" and shape_rep["passed"] is False
    assert shape_rep["aggregate"] is None
    assert shape_rep["samples"][0]["reasons"] == [
        "candidate_tensor_contract: shape [4, 8] != [4, 16]"
    ]

    ndim_rep = summarize(
        [rec],
        TensorContract(dtype="float32", ndim=3, nan_policy="forbid"),
        base_gate,
        dataset=DATASET,
        retained_evidence=ret,
    )
    assert ndim_rep["verdict"] == "FAIL" and ndim_rep["passed"] is False
    assert ndim_rep["aggregate"] is None

    strict_mult_gate = NumericalRulerGate(
        matched_controls=GATE.matched_controls,
        multipliers={m: 1.0 for m in METRICS},
        bias_sigma=4.0,
        aggregate_budget_limit=0.85,
    )
    seed_gate = NumericalRulerGate(
        matched_controls=(*GATE.matched_controls, "seed"),
        multipliers={m: 4.0 for m in METRICS},
        bias_sigma=4.0,
        aggregate_budget_limit=0.85,
    )
    sigma_gate = NumericalRulerGate(
        matched_controls=GATE.matched_controls,
        multipliers={m: 4.0 for m in METRICS},
        bias_sigma=1.0,
        aggregate_budget_limit=0.85,
    )
    limit_gate = NumericalRulerGate(
        matched_controls=GATE.matched_controls,
        multipliers={m: 4.0 for m in METRICS},
        bias_sigma=4.0,
        aggregate_budget_limit=0.5,
    )
    prop_contract = TensorContract(dtype="float32", shape=(4, 8), nan_policy="propagate")

    for alt_contract, alt_gate, alt_ds in (
        (base_contract, strict_mult_gate, DATASET),
        (base_contract, seed_gate, DATASET),
        (base_contract, sigma_gate, DATASET),
        (base_contract, limit_gate, DATASET),
        (prop_contract, base_gate, DATASET),
        (base_contract, base_gate, "other-dataset-v2"),
    ):
        mismatch_rep = summarize(
            [rec],
            alt_contract,
            alt_gate,
            dataset=alt_ds,
            retained_evidence=ret,
        )
        assert mismatch_rep["verdict"] == "INCONCLUSIVE" and mismatch_rep["passed"] is None
        assert mismatch_rep["aggregate"] is None
        assert _inspect_harness(
            tmp_path,
            mismatch_rep,
            HARNESS_SETTINGS["frozen benchmark and bound"],
        )["status"] == "infrastructure_failure"

    for stripped_key in ("dataset", "contract", "gate", "controls"):
        unbound = {k: v for k, v in rec.items() if k != stripped_key}
        ub_rep = summarize(
            [unbound], base_contract, base_gate, dataset=DATASET, retained_evidence=ret
        )
        assert ub_rep["verdict"] == "INCONCLUSIVE" and ub_rep["passed"] is None
        assert ub_rep["aggregate"] is None

    null_ds = {**rec, "dataset": None}
    null_ds_rep = summarize(
        [null_ds], base_contract, base_gate, dataset=DATASET, retained_evidence=ret
    )
    assert null_ds_rep["verdict"] == "INCONCLUSIVE" and null_ds_rep["passed"] is None
    assert null_ds_rep["aggregate"] is None

    stale_pre_fail = {
        "id": "stale_forbid",
        "status": "FAIL",
        "reasons": ["candidate_nonfinite: 2 non-finite active elements"],
        "dataset": DATASET,
        "contract": base_contract.record(),
        "gate": base_gate.record(),
        "artifacts": rec["artifacts"],
    }
    stale_to_prop = summarize(
        [stale_pre_fail], prop_contract, base_gate, dataset=DATASET, retained_evidence=ret
    )
    assert stale_to_prop["verdict"] == "INCONCLUSIVE" and stale_to_prop["passed"] is None

    stale_fp16_to_prop = summarize(
        [stale_pre_fail],
        TensorContract(dtype="float16", shape=(4, 8), nan_policy="propagate"),
        base_gate,
        dataset=DATASET,
        retained_evidence=ret,
    )
    assert stale_fp16_to_prop["verdict"] == "FAIL" and stale_fp16_to_prop["passed"] is False
    assert stale_fp16_to_prop["samples"][0]["reasons"] == [
        "candidate_tensor_contract: dtype float32 != float16"
    ]

    valid_over_agg = {
        **_measured_record("valid_hi", 0.9, contract=base_contract, gate=strict_mult_gate),
        "artifacts": {
            "ruler": {
                "dtype": "float64",
                "shape": [4, 8],
                "sha256": r_sha,
                "retained_path": "r2.pt",
            },
            "precision_ref": {
                "dtype": "float32",
                "shape": [4, 8],
                "sha256": p_sha,
                "retained_path": "p2.pt",
            },
            "candidate": {
                "dtype": "float32",
                "shape": [4, 8],
                "sha256": c_sha,
                "retained_path": "c2.pt",
            },
        },
    }
    stale_low = {**rec, "id": "stale_lo", "metrics": {m: 0.05 for m in METRICS}}
    undiluted = summarize(
        [valid_over_agg, stale_low],
        base_contract,
        strict_mult_gate,
        dataset=DATASET,
        retained_evidence={**ret, "r2.pt": r_sha, "p2.pt": p_sha, "c2.pt": c_sha},
    )
    assert undiluted["verdict"] == "FAIL" and undiluted["passed"] is False
    assert undiluted["aggregate"]["median"]["max_abs"] == 0.9


def test_measure_sample_records_bind_frozen_contract_and_gate_end_to_end(tmp_path):
    torch = pytest.importorskip("torch")
    step_dir = tmp_path / "execution" / "quality-candidate"
    (step_dir / "tensors").mkdir(parents=True)
    ctrl_seeded = {**CONTROL, "seed": 73}

    def write_loaded(rel: str, values, dt, ctrl=ctrl_seeded):
        fpath = step_dir / rel
        torch.save(torch.tensor(values, dtype=dt), fpath)
        return load_tensor(fpath, ctrl, retained_path=rel)

    r_art = write_loaded("tensors/r.pt", [1.0], torch.float64)
    p_art = write_loaded("tensors/p.pt", [1.125], torch.float32)
    c_art = write_loaded("tensors/c.pt", [1.25], torch.float32)
    ret = {
        "tensors/r.pt": r_art.sha256,
        "tensors/p.pt": p_art.sha256,
        "tensors/c.pt": c_art.sha256,
    }

    fp32_1 = TensorContract(dtype="float32", shape=(1,), nan_policy="forbid")
    loose_gate = NumericalRulerGate(
        matched_controls=GATE.matched_controls,
        multipliers={m: 4.0 for m in METRICS},
        bias_sigma=4.0,
        aggregate_budget_limit=1.0,
    )
    strict_gate = NumericalRulerGate(
        matched_controls=GATE.matched_controls,
        multipliers={m: 1.0 for m in METRICS},
        bias_sigma=4.0,
        aggregate_budget_limit=1.0,
    )
    seed_gate = NumericalRulerGate(
        matched_controls=(*GATE.matched_controls, "seed"),
        multipliers={m: 4.0 for m in METRICS},
        bias_sigma=4.0,
        aggregate_budget_limit=1.0,
    )

    rec_loose = measure_sample("s1", r_art, p_art, c_art, fp32_1, loose_gate, dataset=DATASET)
    matching_rep = summarize(
        [rec_loose], fp32_1, loose_gate, dataset=DATASET, retained_evidence=ret
    )
    assert matching_rep["verdict"] == "PASS" and matching_rep["passed"] is True
    assert _inspect_harness(
        tmp_path, matching_rep, HARNESS_SETTINGS["frozen benchmark and bound"]
    )["status"] == "completed"

    fresh_strict = measure_sample(
        "s1", r_art, p_art, c_art, fp32_1, strict_gate, dataset=DATASET
    )
    assert summarize(
        [fresh_strict], fp32_1, strict_gate, dataset=DATASET, retained_evidence=ret
    )["verdict"] == "FAIL"

    reused_strict = summarize(
        [rec_loose], fp32_1, strict_gate, dataset=DATASET, retained_evidence=ret
    )
    assert reused_strict["verdict"] != "PASS" and reused_strict["passed"] is not True
    assert reused_strict["aggregate"] is None
    assert _inspect_harness(
        tmp_path, reused_strict, HARNESS_SETTINGS["frozen benchmark and bound"]
    )["status"] == "infrastructure_failure"

    reused_seed = summarize(
        [rec_loose], fp32_1, seed_gate, dataset=DATASET, retained_evidence=ret
    )
    assert reused_seed["verdict"] != "PASS" and reused_seed["passed"] is not True
    assert reused_seed["aggregate"] is None

    reused_fp16 = summarize(
        [rec_loose],
        TensorContract(dtype="float16", shape=(1,), nan_policy="forbid"),
        loose_gate,
        dataset=DATASET,
        retained_evidence=ret,
    )
    assert reused_fp16["verdict"] == "FAIL" and reused_fp16["passed"] is False
    assert reused_fp16["aggregate"] is None

    reused_shape2 = summarize(
        [rec_loose],
        TensorContract(dtype="float32", shape=(2,), nan_policy="forbid"),
        loose_gate,
        dataset=DATASET,
        retained_evidence=ret,
    )
    assert reused_shape2["verdict"] == "FAIL" and reused_shape2["passed"] is False
    assert reused_shape2["aggregate"] is None

    fp32_shape2 = TensorContract(dtype="float32", shape=(2,), nan_policy="forbid")
    stale_shape_fail = measure_sample(
        "s_shape", r_art, p_art, c_art, fp32_shape2, loose_gate, dataset=DATASET
    )
    assert stale_shape_fail["status"] == "FAIL"
    stale_shape_to_1 = summarize(
        [stale_shape_fail], fp32_1, loose_gate, dataset=DATASET, retained_evidence=ret
    )
    assert stale_shape_to_1["verdict"] == "INCONCLUSIVE" and stale_shape_to_1["passed"] is None

    agg_gate = NumericalRulerGate(
        matched_controls=(*GATE.matched_controls, "seed"),
        multipliers={m: 2.0 for m in METRICS},
        bias_sigma=1.0,
        aggregate_budget_limit=0.75,
    )
    r2_art = write_loaded("tensors/r2.pt", [1.0], torch.float64)
    p2_art = write_loaded("tensors/p2.pt", [1.125], torch.float32)
    c2_exact = write_loaded("tensors/c2.pt", [1.0], torch.float32)
    ret_both = {
        **ret,
        "tensors/r2.pt": r2_art.sha256,
        "tensors/p2.pt": p2_art.sha256,
        "tensors/c2.pt": c2_exact.sha256,
    }
    rec_a = measure_sample("sa", r_art, p_art, c_art, fp32_1, agg_gate, dataset=DATASET)
    alone_a = summarize([rec_a], fp32_1, agg_gate, dataset=DATASET, retained_evidence=ret)
    assert alone_a["verdict"] == "FAIL" and alone_a["passed"] is False

    rec_b_other = measure_sample(
        "sb_other", r2_art, p2_art, c2_exact, fp32_1, agg_gate, dataset="other-dataset"
    )
    mixed_other = summarize(
        [rec_a, rec_b_other], fp32_1, agg_gate, dataset=DATASET, retained_evidence=ret_both
    )
    assert mixed_other["verdict"] == "FAIL" and mixed_other["passed"] is False
    assert mixed_other["aggregate"]["median"]["max_abs"] == pytest.approx(1.0)

    rec_b_unbound = measure_sample("sb_unbound", r2_art, p2_art, c2_exact, fp32_1, agg_gate)
    mixed_unbound = summarize(
        [rec_a, rec_b_unbound], fp32_1, agg_gate, dataset=DATASET, retained_evidence=ret_both
    )
    assert mixed_unbound["verdict"] == "FAIL" and mixed_unbound["passed"] is False
    assert mixed_unbound["aggregate"]["median"]["max_abs"] == pytest.approx(1.0)
    assert _inspect_harness(
        tmp_path, mixed_unbound, HARNESS_SETTINGS["frozen benchmark and bound"]
    )["status"] == "candidate_failure"

    solo_unbound = summarize(
        [rec_b_unbound],
        fp32_1,
        agg_gate,
        dataset=DATASET,
        retained_evidence={
            "tensors/r2.pt": r2_art.sha256,
            "tensors/p2.pt": p2_art.sha256,
            "tensors/c2.pt": c2_exact.sha256,
        },
    )
    assert solo_unbound["verdict"] == "INCONCLUSIVE" and solo_unbound["passed"] is None

    rec_b_same = measure_sample(
        "sb_same", r2_art, p2_art, c2_exact, fp32_1, agg_gate, dataset=DATASET
    )
    mixed_same = summarize(
        [rec_a, rec_b_same], fp32_1, agg_gate, dataset=DATASET, retained_evidence=ret_both
    )
    assert mixed_same["verdict"] == "PASS" and mixed_same["passed"] is True
    assert _inspect_harness(
        tmp_path, mixed_same, HARNESS_SETTINGS["frozen benchmark and bound"]
    )["status"] == "completed"

    vec_nonfin = [1.0, float("nan"), float("inf")]
    rn = write_loaded("tensors/rn.pt", vec_nonfin, torch.float64)
    pn = write_loaded("tensors/pn.pt", vec_nonfin, torch.float32)
    cn = write_loaded("tensors/cn.pt", vec_nonfin, torch.float32)
    ret_n = {
        "tensors/rn.pt": rn.sha256,
        "tensors/pn.pt": pn.sha256,
        "tensors/cn.pt": cn.sha256,
    }
    prop_3 = TensorContract(dtype="float32", shape=(3,), nan_policy="propagate")
    forbid_3 = TensorContract(dtype="float32", shape=(3,), nan_policy="forbid")
    rec_prop = measure_sample("sn", rn, pn, cn, prop_3, loose_gate, dataset=DATASET)
    assert summarize(
        [rec_prop], prop_3, loose_gate, dataset=DATASET, retained_evidence=ret_n
    )["verdict"] == "PASS"
    reused_forbid = summarize(
        [rec_prop], forbid_3, loose_gate, dataset=DATASET, retained_evidence=ret_n
    )
    assert reused_forbid["verdict"] != "PASS" and reused_forbid["passed"] is not True
    assert reused_forbid["aggregate"] is None
    assert _inspect_harness(
        tmp_path, reused_forbid, HARNESS_SETTINGS["frozen benchmark and bound"]
    )["status"] == "infrastructure_failure"

    rec_forbid_fail = measure_sample(
        "sn_forbid", rn, pn, cn, forbid_3, loose_gate, dataset=DATASET
    )
    assert rec_forbid_fail["status"] == "FAIL" and "metrics" not in rec_forbid_fail
    assert summarize(
        [rec_forbid_fail], forbid_3, loose_gate, dataset=DATASET, retained_evidence=ret_n
    )["verdict"] == "FAIL"
    reused_prop = summarize(
        [rec_forbid_fail], prop_3, loose_gate, dataset=DATASET, retained_evidence=ret_n
    )
    assert reused_prop["verdict"] == "INCONCLUSIVE" and reused_prop["passed"] is None
    assert _inspect_harness(
        tmp_path, reused_prop, HARNESS_SETTINGS["frozen benchmark and bound"]
    )["status"] == "infrastructure_failure"

    cn_bad_prop = write_loaded("tensors/cn_bad.pt", [1.0, 0.0, float("inf")], torch.float32)
    sib_fail = measure_sample(
        "sn_sib_fail", rn, pn, cn_bad_prop, prop_3, loose_gate, dataset=DATASET
    )
    with_valid_sib = summarize(
        [rec_forbid_fail, sib_fail],
        prop_3,
        loose_gate,
        dataset=DATASET,
        retained_evidence={**ret_n, "tensors/cn_bad.pt": cn_bad_prop.sha256},
    )
    assert with_valid_sib["verdict"] == "FAIL" and with_valid_sib["passed"] is False
    assert [s["status"] for s in with_valid_sib["samples"]] == ["INCONCLUSIVE", "FAIL"]
