"""Synthetic service sessions never initialize a physical device."""

import json
import shutil
import struct
import subprocess
import sys
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from mindie_screening import account
from stream_pool_operator import ascend, cann, prepare_ascend

from inferrsi.apps.cli.campaign_intake import _stage_box_state
from inferrsi.harness.evaluator import _cold_operator, service_evidence
from inferrsi.harness.evaluator import _operator_diff as diff
from inferrsi.harness.manager import _service_stages
from inferrsi.harness.manager.stream_pool.settlement import collect_settlement
from tests.fixtures.service_reuse import begin, call, diagnose, rejected
from tests.fixtures.service_reuse import campaign as campaign
from tests.harness.run_store_child import child_env


def test_only_cold_campaigns_load_operator_replay():
    code = """
import sys
from inferrsi.harness.executor.serving import _attempt
from inferrsi.harness.manager import _service_stages

modules = {"inferrsi.harness.evaluator._cold_operator", "inferrsi.harness.evaluator._operator_diff"}
assert _service_stages.operator_verifier({"evaluation_settings": {}}) is None
assert modules.isdisjoint(sys.modules)
plan = {"evaluation_settings": {"verify_cold_operator": True}}
assert _service_stages.operator_verifier(plan) is not None
assert modules.issubset(sys.modules)
"""
    subprocess.run([sys.executable, "-c", code], check=True, timeout=60, env=child_env())


def profile():
    return {
        "model": "synthetic", "workload": "decode", "soc": "synthetic-soc", "trace": "fixture",
        "driver": "test", "cann": "test", "lease": "7", "probe_seconds": 0.1,
        "hotspots": [
            {"operator": "rope", "duration_us": 1},
            {"operator": "rmsnorm", "duration_us": 3, "precision": "fp32",
             "arguments": [{"name": name, "mode": mode, "shape": [4], "dtype": "fp32"}
                           for name, mode in [("x", "input"), ("y", "input"), ("z", "output")]],
             "atol": 1e-5, "rtol": 1e-5},
        ],
    }


@pytest.mark.parametrize("change", [
    {"atol": -1}, {"rtol": float("nan")}, {"precision": "int8"}, {"arguments": None},
    {"operator": "../rope"}, {"duration_us": 0}, {"arguments": []},
])
def test_invalid_hotspot_is_not_enrolled(change):
    data = profile()
    data["hotspots"][1].update(change)
    with pytest.raises(ValueError):
        prepare_ascend.select(data)


def test_remapped_visibility_preserves_physical_lease():
    config = prepare_ascend.select(profile() | {"visible_device": "0"})
    assert config["visible_device"] == "0" and config["lease"] == "7"
    with pytest.raises(ValueError):
        prepare_ascend.select(profile() | {"visible_device": "1"})


def test_quantized_hotspot_uses_captured_bytes_in_short_measurement(tmp_path):
    data = profile() | {"quantization": "w4a8", "kv_cache_dtype": "bf16",
                        "engram_cpu_offload": True}
    row = data["hotspots"][1]
    row.update(precision="bf16", occurrence_key=[0, 0, 0, "s0.l2.proj"], arguments=[
        dict(name="packed", mode="input", shape=[2], dtype="int8", values=[-128, 127]),
        dict(name="out", mode="output", shape=[2], dtype="int8"),
    ])
    config = prepare_ascend.select(data)
    assert config["quantization"] == "w4a8" and config["kv_cache_dtype"] == "bf16"
    assert config["engram_cpu_offload"] and config["occurrence_key"] == row["occurrence_key"]

    def invoke(initial, offset):
        assert initial[0][offset:-offset] == b"\x80\x7f"
        return 1.0, [initial[0], initial[0]]

    ascend.probe((config, invoke, tmp_path, "reference"))
    job = dict(parent_s=2, noise=0.01, deadline=time.monotonic() + 30, hotspot={})
    result = ascend._short_measurement((config, invoke, tmp_path, "short"), job)
    assert result["samples_s"] == [1, 1, 1] and result["advice"] == "improvement"
    row["arguments"][0]["values"][1] = 128
    with pytest.raises(ValueError, match="outside declared dtype"):
        prepare_ascend.select(data)


def test_device_code_requires_the_complete_unique_executable_section():
    image = bytearray(72 + 3 * 64)
    image[:7] = b"\x7fELF\x02\x01\x01"
    struct.pack_into("<HH", image, 16, 1, 0x1029)
    struct.pack_into("<Q", image, 40, 72)
    struct.pack_into("<HH", image, 58, 64, 3)
    image[64:68] = b"code"
    struct.pack_into("<IQQQQ", image, 72 + 64 + 4, 1, 6, 0, 64, 4)
    assert ascend.device_code(bytes(image), 4) == b"code"
    for invalid in (3, 5):
        with pytest.raises(ValueError):
            ascend.device_code(bytes(image), invalid)
    for kind, flags in ((4, 0), (9, 0), (1, 6), (1, 3)):
        struct.pack_into("<IQQQQ", image, 72 + 128 + 4, kind, flags, 0, 68, 4)
        with pytest.raises(ValueError):
            ascend.device_code(bytes(image), 4)


@pytest.mark.parametrize("visible,lease", [(None, "7"), ("7,8", "7"), ("8", "7"), ("7", "8")])
def test_unverified_allocation_never_reaches_the_builder_or_runtime(
    tmp_path, monkeypatch, visible, lease,
):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("ASCEND_RT_VISIBLE_DEVICES", raising=False)
    if visible:
        monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", visible)
    monkeypatch.setenv("INFERRSI_COLD_DEVICE", lease)
    monkeypatch.setattr(ascend, "source", lambda *_: pytest.fail("Read source without a lease"))
    monkeypatch.setattr(cann, "load", lambda *_: pytest.fail("Opened an unallocated device"))
    request = {"effective_config": prepare_ascend.select(profile())}
    assert ascend.prepare("precheck", tmp_path, tmp_path, request)["status"] == "inconclusive"


@pytest.mark.parametrize("dtype", ["fp16", "bf16", "fp32", "int32", "int64"])
def test_encoding(dtype):
    x = [1, -1, 3, 2]
    assert list(diff.unpack(diff.pack(x, dtype), dtype)) == x


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("atol,rtol", [(0.0, 1e308), (1e308, 5e307)])
def test_unrepresentable_tolerance_stops_reference_and_replay(tmp_path, atol, rtol, legacy):
    data = profile()
    args = [dict(name="out", mode="output", dtype="fp32", shape=[2])]
    data["hotspots"][1].update(arguments=args, atol=atol, rtol=rtol)
    config = prepare_ascend.select(data)
    if legacy:
        del config["output_initialization"]
    suffixes = ("",) if legacy else ("", "-repeat")
    initial = diff.buffers(args, 257)
    original = diff.GUARD + diff.pack([0.0, 2.0], "fp32") + diff.GUARD
    candidate = diff.GUARD + diff.pack([0.0, -100.0], "fp32") + diff.GUARD
    for suffix in suffixes:
        (tmp_path / f"reference-257{suffix}.bin").write_bytes(original)
        (tmp_path / f"precheck-257{suffix}.bin").write_bytes(candidate)
    for run in (lambda: diff.check(config, initial, [original]),
                lambda: diff.check(config, initial, [candidate], [original]),
                lambda: _cold_operator._replay(tmp_path, config, 257, "precheck")):
        with pytest.raises(ValueError, match="tolerance") as error:
            run()
        assert not isinstance(error.value, diff.IncorrectResult)
    config.update(atol=0.0, rtol=0.5)
    assert _cold_operator._replay(tmp_path, config, 257, "precheck") == "Incorrect operator output"
    for suffix in suffixes:
        (tmp_path / f"precheck-257{suffix}.bin").write_bytes(
            diff.GUARD + diff.pack([0.0, 3.0], "fp32") + diff.GUARD
        )
    assert _cold_operator._replay(tmp_path, config, 257, "precheck") is None


@pytest.mark.parametrize("change", [
    {"shape": [False]}, {"shape": [-2, -2]}, {"dtype": "uint8"}, {"name": "y"},
    {"values": [1]}, {"mode": "read"}, {"dtype": "int64"}, {"samples": []},
    {"values": [0, 0, 0, float("nan")]}, {"values": [0.1] * 4, "dtype": "int32"},
])
def test_invalid_layout(change):
    args = profile()["hotspots"][1]["arguments"]
    args[0].update(change)
    with pytest.raises(ValueError):
        diff.validate(args)


@pytest.mark.parametrize("change", [
    {"atol": True}, {"rtol": -1}, {"atol": 10**400},
    {"probe_seconds": False}, {"probe_seconds": -1}, {"probe_seconds": 0},
    {"output_initialization": False}, {"output_initialization": "single"},
    {"arguments": [dict(name="x", mode="input", shape=[1], dtype="fp32")]},
    {"arguments": [dict(name="i", mode="output", shape=[0], dtype="int32")]},
    {"arguments": [dict(name="x", mode="inout", shape=[2], dtype="fp32", values=[1])]},
])
def test_invalid_effective_config_never_reaches_runtime_or_replay(tmp_path, monkeypatch, change):
    config = prepare_ascend.select(profile()) | change
    request = {"effective_config": config}
    monkeypatch.setattr(ascend, "allocation", lambda *_: pytest.fail("Invalid operator request"))
    receipt = ascend.prepare("precheck", tmp_path, tmp_path, request)
    assert receipt["status"] == "inconclusive"
    with pytest.raises(ValueError) as error:
        _cold_operator._replay(tmp_path, config, 257, "precheck")
    assert not isinstance(error.value, diff.IncorrectResult)
    assert str(error.value) == receipt["message"]


def test_unregistered_mixed_abi_has_independent_outputs_and_exact_indices():
    config = prepare_ascend.select(profile())
    config.update(operator="unseen", atol=0.1, rtol=0.0, arguments=[
        dict(name="a", shape=[1], dtype="fp16", mode="inout", samples=[[1], [2], [3]]),
        dict(name="b", shape=[1], dtype="int64", mode="input", values=[2]),
        dict(name="c", shape=[1], dtype="int32", mode="output"),
        dict(name="d", shape=[1], dtype="bf16", mode="output"),
    ])
    args = config["arguments"]
    diff.validate(args)
    initial = diff.buffers(args, 389)
    assert initial[0][64:-64] == diff.pack([2], "fp16")

    def outputs(a=1.0, c=900000, d=5.0):
        return [diff.GUARD + diff.pack([value], arg["dtype"]) + diff.GUARD
                for arg, value in zip(args, (a, 2, c, d), strict=True)]

    reference = outputs()
    diff.check(config, initial, reference)
    diff.check(config, initial, outputs(a=1.05), reference)
    for actual in (outputs(a=1.2), outputs(c=900001), outputs(d=float("nan")), outputs(d=7)):
        with pytest.raises(diff.IncorrectResult):
            diff.check(config, initial, actual, reference)
    for invalid in (initial, outputs(a=float("inf")), [bytes(len(x)) for x in reference]):
        with pytest.raises(ValueError) as error:
            diff.check(config, initial, invalid)
        assert not isinstance(error.value, diff.IncorrectResult)


def test_control_layouts_are_data_only():
    controls = prepare_ascend.HERE / "controls"
    cases = json.loads((controls / "cases.json").read_text())
    assert set(cases) == {path.stem for path in controls.glob("*.cpp")}
    for name, args in cases.items():
        data = profile()
        data["hotspots"][1].update(operator=name, arguments=args)
        config = prepare_ascend.select(data)
        assert config["operator"] == name and config["arguments"] == args
        assert len(diff.buffers(args, 513)) == len(args)


@pytest.mark.parametrize("dtype", ["fp16", "bf16", "fp32"])
def test_boundary_sample_preserves_captured_neighbors_and_tail(dtype):
    args = [dict(name="x", mode="inout", shape=[9], dtype=dtype,
                 samples=[[1] * 9, "boundary", [-1] * 9])]
    diff.validate(args)
    left, middle, right = [diff.buffers(args, seed)[0][64:-64] for seed in diff.SEEDS]
    assert left == diff.pack([1] * 9, dtype) and right == diff.pack([-1] * 9, dtype)
    assert middle.startswith(diff.pack([0.0, -0.0, 1, -1], dtype))
    values = diff.unpack(middle, dtype)
    assert 0 < values[4] == -values[5] < 1 < values[6] == -values[7] < float("inf")
    assert values[-1] == 0
    with pytest.raises(ValueError):
        diff.validate([args[0] | {"dtype": "int32"}])


@pytest.mark.parametrize("dtype,minimum", [("int32", -(2**31)), ("int64", -(2**63))])
def test_both_fills_allow_every_signed_output(tmp_path, dtype, minimum):
    config = prepare_ascend.select(profile())
    config["arguments"] = [dict(name="z", mode="output", shape=[3], dtype=dtype)]
    width = struct.calcsize(diff._FORMAT[dtype])
    data = diff.pack([minimum], dtype) + b"\xaa" * width + b"\x55" * width
    output = diff.GUARD + data + diff.GUARD
    for stage in ("reference", "precheck"):
        for suffix in ("", "-repeat"):
            (tmp_path / f"{stage}-257{suffix}.bin").write_bytes(output)
    assert _cold_operator._replay(tmp_path, config, 257, "precheck") is None
    (tmp_path / "precheck-257-repeat.bin").unlink()
    with pytest.raises(ValueError, match="Missing"):
        _cold_operator._replay(tmp_path, config, 257, "precheck")
    del config["output_initialization"]
    with pytest.raises(ValueError, match="Unexpected repeated"):
        _cold_operator._replay(tmp_path, config, 257, "precheck")
    (tmp_path / "reference-257-repeat.bin").unlink()
    with pytest.raises(ValueError, match="Unwritten reference"):
        _cold_operator._replay(tmp_path, config, 257, "precheck")


def test_output_initialization_is_frozen_with_protocol_version(tmp_path):
    controls = prepare_ascend.HERE / "controls"
    policy = prepare_ascend.prepare(tmp_path / "plan", profile(), controls / "rmsnorm.cpp",
                                    controls / "build.py")
    assert policy["protocol_id"] == "ascend-hotspot-cold-v2"
    config = policy["conditions"]["effective_config"]
    assert config["output_initialization"] == "aa55"
    _cold_operator.verify_protocol(policy)
    legacy = policy | {"protocol_id": "ascend-hotspot-cold-v1"}
    with pytest.raises(ValueError):
        _cold_operator.verify_protocol(legacy)
    del config["output_initialization"]
    with pytest.raises(ValueError):
        _cold_operator.verify_protocol(policy)
    _cold_operator.verify_protocol(legacy)


@pytest.mark.parametrize("matches", [True, False])
def test_timed_probe_compares_one_complete_read_even_at_the_fill_value(tmp_path, matches):
    config = prepare_ascend.select(profile())
    config["arguments"] = [dict(name="y", mode="output", shape=[1], dtype="int32")]
    data = diff.GUARD + (b"\xaa" if matches else b"\xff") * 4 + diff.GUARD
    for suffix in ("", "-repeat"):
        (tmp_path / f"reference-257{suffix}.bin").write_bytes(data)
    invoke = Mock(side_effect=lambda initial, _: (1.0, initial))
    operator = config, invoke, tmp_path, "service"
    if matches:
        assert ascend.probe(operator) == 1.0
        assert not (tmp_path / "service-257.bin").exists()
    else:
        with pytest.raises(diff.IncorrectResult, match="Incorrect operator output"):
            ascend.probe(operator)
        assert _cold_operator._replay(tmp_path, config, 257, "service") == (
            "Incorrect operator output"
        )
        (tmp_path / "service-257-repeat.bin").write_bytes(data)
        with pytest.raises(ValueError, match="Unexpected repeated"):
            _cold_operator._replay(tmp_path, config, 257, "service")
    invoke.assert_called_once()


def test_guard_damage_after_numeric_mismatch_stops_before_repeat():
    config = prepare_ascend.select(profile())
    config["arguments"].reverse()
    initial = diff.buffers(config["arguments"], 257)
    output = diff.GUARD + diff.pack([0.0] * 4, "fp32") + diff.GUARD
    expected = [output, *initial[1:]]
    observed = [*initial[:-1], bytes(len(initial[-1]))]
    capture = Mock(return_value=observed)
    with pytest.raises(diff.BoundaryViolation):
        diff.check_probe(config, 257, capture, expected)
    capture.assert_called_once()
    del config["output_initialization"]
    with pytest.raises(diff.IncorrectResult, match="Incorrect operator output"):
        diff.check_probe(config, 257, capture, expected)


@pytest.mark.parametrize("reference,candidate,reason", [
    ((1, 1), (0.75, 1.25), None),
    ((1, 1.25), (1, 1), None),
    ((1, 1.25), (1.5, 1.5), "Ambiguous reference tolerance"),
    ((1.25, 1), (1.5, 1.5), "Ambiguous reference tolerance"),
    ((1, 1.25), (2, 2), "Incorrect operator output"),
    ((1, 1), (2, 2), "Incorrect operator output"),
    ((1, 1), (1, 2), "Unstable candidate"),
    ((1, 1), (2, 3), "Unstable candidate"),
    ((1, 2), (1, 1), "Unstable reference"),
    ((None, None), (1, 1), "Output retained"),
    ((1, 1), (None, None), "Output retained"),
])
@pytest.mark.parametrize("phase,seed", [("precheck", 257), ("service", 513)])
def test_output_initialization_and_replay(tmp_path, reference, candidate, reason, phase, seed):
    config = prepare_ascend.select(profile())
    config.update(atol=0.25, rtol=0)
    config["arguments"][0]["mode"] = "inout"
    assert config["output_initialization"] == "aa55"

    def run(stage, values):
        calls = []

        def invoke(initial, offset):
            if calls:
                assert initial[:2] == calls[0][:2]
            expected = (b"\xaa", b"\x55")[len(calls)]
            assert initial[-1][offset:-offset] == expected * 16
            value = values[len(calls)]
            calls.append(initial)
            out = initial[-1] if value is None else (
                diff.GUARD + diff.pack([value] * 4, "fp32") + diff.GUARD
            )
            return 1.0, [*initial[:2], out]

        ascend.probe((config, invoke, tmp_path, stage), seed)
        assert len(calls) == 2

    def observe():
        run("reference", reference)
        run(phase, candidate)

    def replay():
        return _cold_operator._replay(tmp_path, config, seed, phase)

    if reason is None:
        observe()
        assert replay() is None
    elif reason == "Incorrect operator output":
        with pytest.raises(diff.IncorrectResult, match=reason):
            observe()
        assert replay() == reason
    else:
        for call_probe in (observe, replay):
            with pytest.raises(ValueError, match=reason) as exc:
                call_probe()
            assert not isinstance(exc.value, diff.IncorrectResult)


@pytest.mark.parametrize("fault", ["invalid_reference", "short_read", "missing_image", "overflow"])
def test_unusable_original_never_rejects_or_builds_the_candidate(tmp_path, monkeypatch, fault):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "7")
    monkeypatch.setenv("INFERRSI_COLD_DEVICE", "7")
    monkeypatch.setattr(ascend, "__file__", str(tmp_path / "kernel.py"))
    (tmp_path / "reference.cpp").write_bytes(b"trusted")
    (tmp_path / "build.py").write_text(
        "import shutil, sys\nshutil.copyfile(sys.argv[1], sys.argv[2])\n"
    )
    for name in ("candidate", "workspace"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "hotspot.cpp").write_bytes(b"modified")

    @contextmanager
    def load(image, config):
        assert image == b"trusted"

        def invoke(initial, offset):
            if fault == "overflow":
                out = diff.GUARD + diff.pack([2.0] * 4, "fp32") + diff.GUARD
                return 1.0, [*initial[:2], out]
            return 1.0, initial[:-1] if fault == "short_read" else initial

        yield [1, 2, 3], lambda: b"" if fault == "missing_image" else image, invoke

    monkeypatch.setattr(cann, "load", load)
    request = {"effective_config": prepare_ascend.select(profile())}
    if fault == "overflow":
        request["effective_config"].update(atol=0.0, rtol=1e308)
    receipt = ascend.prepare("precheck", tmp_path / "workspace", tmp_path, request)
    assert receipt["status"] == "inconclusive" and "passed" not in receipt
    assert not (tmp_path / "built-source.cpp").exists()
    assert (tmp_path / "reference-source.cpp").read_bytes() == b"trusted"
    witness = json.loads((tmp_path / "precheck-operator.json").read_bytes())
    assert witness["verdict"] == "INCONCLUSIVE" and witness["dispatch"] == "stop"


@pytest.mark.parametrize("field,value", [
    ("box_resident", {"enabled": 0}), ("box_zygote", {"enabled": True}),
    ("box_search_profile", "active"), ("cold_device_lease", None),
])
def test_cold_opt_out_requires_both_switches_and_no_other_box_controls(field, value):
    settings = prepare_ascend.settings("7")
    assert _stage_box_state(settings) is None
    assert _stage_box_state(settings | {field: value}) is not None


@pytest.mark.parametrize("device,argc,read_size,reason", [
    (8, 3, 3, "physical NPU"), (7, 2, 3, "kernel pointer count"),
    (7, 3, 0, "Incomplete device image"), (7, 3, 3, None),
])
def test_runtime_binds_the_queried_image_to_the_leased_function(
    monkeypatch, device, argc, read_size, reason,
):
    lib = Mock()
    monkeypatch.setattr(cann.c, "CDLL", lambda name: lib)

    def outputs(*values):
        def api(*args):
            for p, v in zip(args[-len(values):], values, strict=True):
                p._obj.value = v
            return 0
        return api

    image = cann.c.create_string_buffer(b"abc")
    for name in ("aclInit", "aclFinalize", "aclrtSetDevice", "aclrtResetDevice",
                 "aclrtDestroyStream", "aclrtBinaryUnLoad"):
        getattr(lib, name).return_value = 0
    lib.aclrtGetDeviceCount.side_effect = outputs(1)
    lib.aclrtGetPhyDevIdByLogicDevId.side_effect = outputs(device)
    lib.aclrtGetSocName.return_value = b"synthetic-soc"
    lib.aclrtGetVersion.side_effect = outputs(9, 1, 0)
    lib.aclrtCreateStream.side_effect = outputs(1)
    lib.aclrtBinaryLoadFromData.side_effect = outputs(2)
    lib.aclrtBinaryGetFunction.side_effect = outputs(3)
    lib.aclrtFunctionGetParamCount.side_effect = outputs(argc)
    lib.aclrtFunctionGetParamInfo.side_effect = lambda f, i, o, s: outputs(8 * i.value, 8)(o, s)
    lib.aclrtBinaryGetDevAddress.side_effect = outputs(cann.c.addressof(image), read_size)
    lib.aclrtMemcpy.side_effect = lambda d, n, s, m, k: cann.c.memmove(d, s, m.value) and 0
    context = cann.load(b"abc", prepare_ascend.select(profile()))
    if reason:
        with pytest.raises(ValueError, match=reason), context:
            pytest.fail("Unverified device or ABI")
    else:
        with context as (version, readback, invoke):
            assert version == [9, 1, 0] and readback() == b"abc"
            assert lib.aclrtBinaryGetDevAddress.call_args.args[0].value == 2
            assert lib.aclrtBinaryGetFunction.call_args.args[0].value == 2
            allocated = []

            def allocate(ptr, size, policy):
                allocated.append(cann.c.create_string_buffer(size.value))
                ptr._obj.value = cann.c.addressof(allocated[-1])
                return 0

            def launch(function, blocks, stream, options, args):
                assert (function.value, blocks, stream.value) == (3, 1, 1)
                pointers = [cann.c.c_void_p.from_address(p).value for p in args]
                assert pointers == [cann.c.addressof(buf) + 1 for buf in allocated]
                cann.c.memmove(pointers[2], b"c", 1)
                return 0

            lib.aclrtMalloc.side_effect = allocate
            lib.aclrtLaunchKernelWithArgsArray.side_effect = launch
            lib.aclrtSynchronizeStream.return_value = 0
            lib.aclrtFree.return_value = 0
            assert invoke([b"_a_", b"_b_", b"_?_"], 1)[1] == [b"_a_", b"_b_", b"_c_"]
            assert lib.aclrtFree.call_count == 3
        lib.aclrtBinaryUnLoad.assert_called_once()
    lib.aclFinalize.assert_called_once()


def commit(repo, data):
    (repo / "hotspot.cpp").write_text(data)
    subprocess.run(["git", "add", "hotspot.cpp"], cwd=repo, check=True)
    subprocess.run(["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                    "-c", "commit.gpgsign=false", "commit", "-qm", "Operator"], cwd=repo,
                   check=True)


@pytest.fixture
def cold(campaign, tmp_path, monkeypatch, request):
    monkeypatch.setenv("INFERRSI_BOX_LEASE_DIR", str(tmp_path / "leases"))
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "0")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    compiler = tmp_path / "build.py"
    compiler.write_text("import shutil, sys\nshutil.copyfile(sys.argv[1], sys.argv[2])\n")
    operator = getattr(request, "param", "rmsnorm")
    baseline_fault = operator in ("stale", "stale-a2", "warmup")
    commit(campaign["repo"], operator if baseline_fault else "baseline")
    directory = tmp_path / "prepared"
    data = profile()
    if operator in ("contended_on", "contended_off"):
        campaign["start"].extend(["--static-check-timeout-seconds", "6"])
        operator = "cpu_only" if operator == "contended_on" else "multistage"
    advisory = operator in ("mindie", "cpu_only", "stale_stack", "deferred", "legacy")
    if operator == "multistage" or advisory or baseline_fault:
        campaign["start"].append("--multistage")
        operator = "rmsnorm"
    if advisory:
        data["soc"] = "Ascend910_9362"
        if request.param == "stale_stack":
            data["driver"] = "other"
    data["hotspots"][1]["operator"] = operator
    data["visible_device"] = "0"
    policy = prepare_ascend.prepare(directory, data, campaign["repo"] / "hotspot.cpp", compiler)
    if advisory:
        policy["mindie_screening"] = {
            "identity": {"conditions": policy["conditions"], "version": "fixture",
                         "protocol_id": policy["protocol_id"],
                         "model": "synthetic", "sku": "Ascend910_9362", "tp": 1},
            "reuse": 10, "preparation_seconds": 1.0, "noise": 0.01,
            "history": {"cold": [100, 101]},
            "short_measurement": request.param in ("mindie", "stale_stack", "legacy"),
            "table": [{"phase": "decode", "ms": 1, "lengths": [1], "prefix": 0}],
            "hotspot": {"trace": data["trace"], "operator": operator,
                        "driver": data["driver"], "cann": data["cann"],
                        "sku": data["soc"], "occurrence": [0, 1, 0, operator],
                        "predicted_us": 5, "observed_us": 6},
        }
        if request.param in ("deferred", "legacy"):
            table = policy["mindie_screening"]["table"]
            policy["mindie_screening"].update(
                table=[], history={}, reuse=100, preparation_seconds=0,
                deferred={"steps": [{"phase": "decode", "lengths": [1]}],
                          "python": sys.executable, "estimate_seconds": 0},
            )
        if request.param == "legacy":
            from inferrsi.harness.executor.serving import _mindie
            from inferrsi.harness.manager import _state

            initialize = _state._service_initialize

            def legacy_plan(root, plan):
                del plan["mindie_history_by_epoch"]
                return initialize(root, plan)

            monkeypatch.setattr(_state, "_service_initialize", legacy_plan)
            monkeypatch.setattr(_mindie, "_prepare_missing", Mock(return_value={"table": table}))
    if operator == "repeated":
        policy["sampling"]["candidate"]["repetitions"] = 2
    assert policy["conditions"]["effective_config"]["operator"] == operator
    protocol = tmp_path / "protocol"
    shutil.copytree(directory / "protocol", protocol, dirs_exist_ok=True)
    shutil.copyfile(Path(__file__).parents[1] / "fixtures/stream_pool/ascend_driver.py",
                    protocol / "cann.py")
    campaign["start"][campaign["start"].index("engine.py")] = "hotspot.cpp"
    if "--multistage" in campaign["start"]:
        from inferrsi.harness.executor import service_revision
        from tests.fixtures.target_review import service_review

        policy["objectives"][0]["gain_threshold"] = 1
        revision = service_revision(campaign["repo"], ["hotspot.cpp"])
        review = service_review(
            campaign["root"], policy["conditions"], revision, policy, protocol,
            python=sys.executable, evaluation_prefix=[], attainable_value=1,
        )
        campaign["start"].extend(["--target-review", review])
    campaign["config"].write_text(json.dumps(policy))
    if getattr(request, "param", None) == "deferred" or baseline_fault:
        call(campaign, "start")
    else:
        begin(campaign)
    return campaign


@pytest.mark.parametrize("cold, launch, reason", [
    ("stale", "a1", "cold_operator_mismatch"),
    ("stale-a2", "a2", "cold_operator_mismatch"),
    ("warmup", "a1", "cold_operator_incorrect"),
], indirect=["cold"])
def test_paired_baseline_replays_cold_operator_rejection(cold, launch, reason):
    root = cold["root"]
    view = call(cold, "baseline", expected=2)
    row = view["latest_observation"]
    assert view["best"] is None and not view["can_finalize"]
    assert row["assessment"]["verdict"] == "INCONCLUSIVE"
    assert row["assessment"]["reason"] == reason
    assert row["execution"]["failed_launch"] == launch
    assert row["execution"]["measurements"] is None and row["execution"]["cleanup_verified"]
    attempt = root / row["path"]
    assert (attempt / "a2").exists() == (launch == "a2")
    failed = attempt if launch == "a1" else attempt / "a2"
    assert not (failed / "execution/measure-001").exists()
    plan = json.loads((root / "plan.json").read_text())
    state = json.loads((root / "state.json").read_text())
    assert state["initial_reference"] is None and state["comparison_parent"] is None
    operator = _service_stages.operator_verifier(plan)

    def replay():
        return service_evidence.service_settlement_reason(root, plan, state, row, operator=operator)

    assert service_evidence.evaluation_reason(root, plan, row, operator=operator) is None
    assert replay() is None
    evidence = "service-loaded.bin" if reason == "cold_operator_mismatch" else "service-257.bin"
    for path in (failed / evidence, failed / "execution/stop/result.json",
                 attempt / "service/owner.json"):
        original = path.read_bytes()
        path.write_bytes(b"{}")
        assert replay()
        path.write_bytes(original)
    assert replay() is None
    if launch == "a2":
        path = failed / "execution/execution.json"
        run = json.loads(path.read_text())
        service, = (step for step in run["steps"] if step["id"] == "service")
        service["started_at"] = row["started_at"]
        path.write_text(json.dumps(run))
        assert replay()


@pytest.mark.skipif(sys.platform != "linux", reason="Requires Linux process-group observation")
@pytest.mark.parametrize("cold", ["deferred"], indirect=True)
@pytest.mark.parametrize("cleanup", [False, None, "interrupted"])
def test_deferred_cleanup_holds_dispatch_until_same_baseline_recovers(cold, monkeypatch, cleanup):
    from inferrsi.harness.executor import launch_records, local_process
    from inferrsi.harness.executor.serving import _mindie

    root = cold["root"]
    execute = local_process.execute_command
    launches = []

    def simulate(command, directory, trial, deadline, **kwargs):
        if trial.name != "simulation":
            return execute(command, directory, trial, deadline, **kwargs)
        launches.append(trial)
        trial.mkdir()
        launch = kwargs["record_launch"](command)
        run = dict(pid=worker.pid, process_group_id=worker.pid, started_at="start")
        launch.launched(run)
        if cleanup == "interrupted":
            raise OSError("Lost supervisor before terminal receipt")
        launch.ended(dict(run, status="completed", domain_empty=cleanup, ended_at="end"), True)
        return {"status": "completed", "cleanup_verified": cleanup}

    monkeypatch.setattr(local_process, "execute_command", simulate)
    if cleanup == "interrupted":
        publish = _mindie.durable_write_json

        def lose_history(path, *args, **kwargs):
            if path.name == "history.json":
                raise OSError("Interrupted before publishing optional history")
            return publish(path, *args, **kwargs)

        monkeypatch.setattr(_mindie, "durable_write_json", lose_history)
    with subprocess.Popen([sys.executable, "-c", "input()"], stdin=subprocess.PIPE,
                          start_new_session=True) as worker:
        result = call(cold, "baseline", expected=2)
        assert len(launches) == 1
        assert result["next_action"] == "recover_existing_attempt_without_relaunch"
        pending = result["pending"]
        path = root / pending["path"] / "execution/execution.json"
        original = path.read_bytes()
        assert json.loads(original)["assessment"]["verdict"] == "PASS"
        assert call(cold, "recover", expected=2)["pending"] == pending
        proof = root.parent / "cleanup.json"
        proof.write_text(json.dumps({
            "attempt_id": pending["attempt_id"], "cleanup_complete": True, "services": [],
            "observed_at": time.time(), "reason": "Checked service owners",
        }))
        with pytest.raises(SystemExit):
            call(cold, "recover", "--cleanup-receipt", proof)
        assert "MindIE preparation process domain" in cold["capsys"].readouterr().err
        for args in (["round", "--candidate", str(cold["repo"]), "--hypothesis", "Test"],
                     ["final", "--reason", "Independent check"],
                     ["resume", "--reason", "Investigated"]):
            assert rejected(["session", *args, "--session", str(root)]) == 2
            cold["capsys"].readouterr()
        state = json.loads((root / "state.json").read_bytes())
        assert state["state"] == "blocked" and not state["attempts"] and not state["rounds"]
        assert worker.poll() is None
        worker.communicate(b"\n")
    with monkeypatch.context() as patch:
        patch.setattr(launch_records, "linux_process_domain", lambda: ("unknown", "unknown"))
        assert call(cold, "recover", expected=2)["pending"] == pending
    resumed = call(cold, "recover")
    assert resumed["best"]["attempt_id"] == pending["attempt_id"]
    assert path.read_bytes() == original
    assert call(cold, "recover")["pending"] is None
    diagnose(cold)
    commit(cold["repo"], "candidate")
    result = call(cold, "round", "--candidate", cold["repo"], "--hypothesis", "After cleanup")
    assert result["completed_rounds"] == 1
    row = result["latest_observation"]
    assert row["assessment"]["verdict"] == "PASS"
    if cleanup != "interrupted":
        path = root / ".private/mindie" / row["attempt_id"] / "s1.json"
        assert json.loads(path.read_bytes())["s1"] == {
            "status": "skipped", "reason": "preparation_cleanup_unverified",
        }
    assert len(launches) == 1


@pytest.mark.parametrize("cold", ["deferred"], indirect=True)
def test_cleaned_simulation_failure_allows_measurement(cold, monkeypatch, tmp_path):
    from inferrsi.harness.executor.serving import _mindie_sim

    worker = tmp_path / "unavailable.py"
    worker.write_text("raise SystemExit(1)\n")
    monkeypatch.setattr(_mindie_sim, "__file__", str(worker))
    baseline = call(cold, "baseline")["best"]
    private = cold["root"] / ".private/mindie"
    launch = private / baseline["attempt_id"] / "launch-simulation.json"
    assert json.loads(launch.read_bytes())["domain_empty"] is True
    diagnose(cold)
    commit(cold["repo"], "candidate")
    result = call(cold, "round", "--candidate", cold["repo"], "--hypothesis", "No prediction")
    row = result["latest_observation"]
    assert row["assessment"]["verdict"] == "PASS"
    assert json.loads((private / row["attempt_id"] / "s1.json").read_bytes())["s1"] == {
        "status": "skipped", "reason": "simulation_failed",
    }


@pytest.mark.parametrize("cold", ["contended_on", "contended_off"], indirect=True)
def test_mindie_cannot_delay_admission_under_session_lock_contention(cold, monkeypatch, request):
    import time
    from types import SimpleNamespace

    from inferrsi.harness.evaluator import _l1_timing
    from inferrsi.harness.evaluator.screening_replay import replay_screening_attempt_evidence
    from inferrsi.harness.executor.serving import _mindie
    from inferrsi.harness.manager import _l1_round, _l1_worker, _state, _static_round

    root = cold["root"]
    enabled = request.node.callspec.params["cold"] == "contended_on"
    scan, begin_prediction = _static_round.scan_handoff, _mindie.begin
    clock = SimpleNamespace(time=time.time, monotonic=time.monotonic)

    def hold_lock(inputs, deadline, *args, **kwargs):
        result = scan(inputs, deadline, *args, **kwargs)
        clock.now = deadline - 2
        clock.time = lambda: clock.now
        owner.enter_context(_state.file_lock(root / ".session.lock"))
        return result

    def release_lock(_):
        clock.now += 1.2
        owner.close()

    def predict(*args, **kwargs):
        clock.now += 0.9
        return begin_prediction(*args, **kwargs)

    def run_host(root, pending, *_):
        # Keep the S2 worker on the simulated admission clock.
        with monkeypatch.context() as hook:
            hook.setattr(time, "time", clock.time)
            _l1_worker.accept(root, root / pending["path"], pending["path"])

    commit(cold["repo"], "candidate")
    with ExitStack() as owner:
        clock.sleep = release_lock
        monkeypatch.setattr(_state, "time", clock)
        monkeypatch.setattr(_l1_round, "time", clock)
        monkeypatch.setattr(_l1_worker, "dispatch", run_host)
        monkeypatch.setattr(_static_round, "scan_handoff", hold_lock)
        monkeypatch.setattr(_mindie, "begin", predict)
        result = call(cold, "round", "--candidate", cold["repo"], "--hypothesis", "Lock contention")
    row = result["latest_observation"]
    aid = row["attempt_id"]
    receipt = _l1_timing.read_evidence(root, aid, "admission")
    original = json.loads(_static_round.private_l0_handoff_path(root, aid).read_bytes())
    assert original["deadline"] - receipt["admitted_at"] == pytest.approx(0.8)
    assert (root / ".private/mindie" / aid / "s1.json").exists() == enabled
    assert result["completed_rounds"] == 1 and row["assessment"]["verdict"] == "PASS"
    assert replay_screening_attempt_evidence(root, row["path"])["status"] == "verified"


@pytest.mark.parametrize("cold", ["cpu_only"], indirect=True)
def test_completed_mindie_prediction_cannot_bypass_failed_s2(cold, monkeypatch):
    from inferrsi.harness.evaluator.screening_replay import replay_screening_attempt_evidence
    from inferrsi.harness.manager import _l1_worker, _s2_host, _state

    def run_host(root, pending, *_):
        private = root / ".private/mindie" / pending["attempt_id"]
        assert json.loads((private / "s1.json").read_bytes())["s1"]["status"] == "completed"
        _l1_worker.accept(root, root / pending["path"], pending["path"])

    commit(cold["repo"], "candidate")
    monkeypatch.setattr(_l1_worker, "dispatch", run_host)
    monkeypatch.setattr(_s2_host, "_check_sources", Mock(side_effect=SyntaxError))
    with patch.object(_state, "_dispatch_downstream_after_precheck") as dispatch:
        result = call(cold, "round", "--candidate", cold["repo"], "--hypothesis", "S2 rejection")
        dispatch.assert_not_called()
    row = result["latest_observation"]
    assert row["execution"]["status"] == "not_started"
    checked = replay_screening_attempt_evidence(cold["root"], row["path"])
    assert checked["status"] == "verified" and checked["verdict"] == "FAIL"
    assert checked["basis"] == "s2_host"


@pytest.mark.parametrize("cold", ["cpu_only"], indirect=True)
def test_recover_interrupted_mindie_keeps_original_scan(cold, monkeypatch, capsys):
    from inferrsi.harness.evaluator.screening_replay import replay_screening_attempt_evidence
    from inferrsi.harness.executor.serving import _mindie
    from inferrsi.harness.manager import _static_round

    class Interrupted(Exception):
        pass

    root = cold["root"]
    commit(cold["repo"], "candidate")
    with monkeypatch.context() as hook:
        hook.setattr(_mindie, "begin", Mock(side_effect=Interrupted))
        with pytest.raises(Interrupted):
            call(cold, "round", "--candidate", cold["repo"], "--hypothesis", "S1 interruption")
    capsys.readouterr()
    pending = json.loads((root / "state.json").read_bytes())["pending"]
    scan = _static_round.read_l0_handoff(root, pending, exact=True)
    assert scan and scan["attempt_id"] == pending["attempt_id"]
    monkeypatch.setattr(_static_round, "scan_handoff", lambda *a, **kw: pytest.fail("rescanned"))
    monkeypatch.setattr(_mindie, "begin", lambda *a, **kw: pytest.fail("repeated S1"))
    result = call(cold, "recover")
    row = result["latest_observation"]
    assert row["attempt_id"] == pending["attempt_id"]
    assert row["assessment"]["verdict"] == "PASS" and result["completed_rounds"] == 1
    assert _static_round.read_l0_handoff(root, pending, exact=True) == scan
    assert replay_screening_attempt_evidence(root, row["path"])["status"] == "verified"


@pytest.mark.parametrize("cold", ["mindie", "cpu_only", "stale_stack", "legacy"], indirect=True)
def test_private_mindie_short_measurement(cold, request):
    from inferrsi.harness.evaluator.screening_replay import replay_screening_attempt_evidence

    mode = request.node.callspec.params["cold"]
    if mode == "legacy":
        history = cold["root"] / ".private/mindie/history.json"
        group, = json.loads(history.read_bytes())["groups"]
        assert set(group["scope"]) == {"stage_id", "protocol_id", "conditions"}
        group.update(cold=[100], preparation_seconds=10)
        history.write_text(json.dumps({"groups": [group]}))

    commit(cold["repo"], "candidate")
    result = call(cold, "round", "--candidate", cold["repo"], "--hypothesis", "Operator control")
    row = result["latest_observation"]
    assert row["assessment"]["verdict"] == "PASS"
    assert result["completed_rounds"] == 1
    assert "mindie_screening" not in json.dumps(row)
    private = cold["root"] / ".private/mindie" / row["attempt_id"]
    first = json.loads((private / "s1.json").read_bytes())
    if mode == "legacy":
        assert "reference_epoch" not in first
        assert first["budget_seconds"] == 9.9
        assert first["s1"]["step"] == group["prepared"]["table"][0]
        retained, = json.loads(history.read_bytes())["groups"]
        assert retained["scope"] == group["scope"] and retained["prepared"] == group["prepared"]
        assert retained["attempts"] == [first["parent_id"], row["attempt_id"]]
    else:
        assert first["reference_epoch"] == row["reference_epoch"]
    assert first["s1"]["status"] == "completed"
    assert first["s1"]["advice"] == "unknown"
    assert first["startup"] == "cold"
    assert first["charge_seconds"] == 0.1
    baseline = private.parent / first["parent_id"]
    assert (baseline / "reference.json").is_file()
    assert not (baseline / "s1.json").exists() and not (baseline / "s3.json").exists()
    third = json.loads((private / "s3.json").read_bytes())
    comparison, = account.costs(cold["root"])
    if mode in ("mindie", "legacy"):
        assert third["samples_s"] == [1, 1, 1]
        assert third["parent_s"] == 2 and third["relative_change"] == -0.5
        assert third["advice"] == "improvement"
        assert comparison["s3_relative_change"] == comparison["s4_compute_relative_change"] == -0.5
        assert comparison["s1_advice"] == "unknown" and comparison["s3_advice"] == "improvement"
    else:
        assert third["status"] == "skipped"
        assert comparison["s4_compute_relative_change"] is None
        assert third["reason"] == (
            "short_measurement_not_authorized" if mode == "cpu_only" else "unverified_software"
        )
    assert (private / "reference.json").exists()
    before = (private / "s3.json").stat().st_mtime_ns
    replay = replay_screening_attempt_evidence(cold["root"], row["path"])
    assert replay["status"] == "verified", replay
    assert (private / "s3.json").stat().st_mtime_ns == before


@pytest.mark.parametrize("cold,fault,verdict", [
    ("multistage", "candidate", "PASS"), ("multistage", "guard", "FAIL"),
    ("mindie", "guard", "FAIL"),
    ("rmsnorm", "candidate", "PASS"), ("swiglu", "candidate", "PASS"),
    ("rope", "candidate", "PASS"), ("swiglu", "value", "FAIL"), ("rope", "value", "FAIL"),
    ("rmsnorm", "guard", "FAIL"), ("rmsnorm", "value", "FAIL"), ("rmsnorm", "input", "FAIL"),
    ("rmsnorm", "partial", "INCONCLUSIVE"), ("rmsnorm", "unstable", "INCONCLUSIVE"),
    ("rmsnorm", "unwritten", "INCONCLUSIVE"),
    ("rmsnorm", "missing", "INCONCLUSIVE"), ("rmsnorm", "stale", "FAIL"),
    ("rmsnorm", "late-unclean", "INCONCLUSIVE"),
    ("unregistered", "quality", "FAIL"), ("unregistered", "candidate", "PASS"),
    ("unregistered", "warmup", "FAIL"), ("unregistered", "measure", "FAIL"),
    ("unregistered", "quality-guard", "FAIL"),
    ("repeated", "candidate", "PASS"),
], indirect=["cold"])
def test_cold_round(cold, fault, verdict):
    commit(cold["repo"], fault)
    pending = verdict == "INCONCLUSIVE"
    result = call(cold, "round", "--candidate", cold["repo"], "--hypothesis", "Operator control",
                  expected=2 if pending else 0)
    assert result["allocated_rounds"] == 1
    assert result["completed_rounds"] == int(not pending)
    row = result["latest_observation"]
    assert row["assessment"]["verdict"] == verdict
    if "mindie_screening" in json.loads(cold["config"].read_bytes()):
        private = cold["root"] / ".private/mindie" / row["attempt_id"]
        assert json.loads((private / "s3.json").read_bytes())["reason"] == (
            "device_precheck_incomplete"
        )
    assert row["execution"]["cleanup_verified"] is (fault != "late-unclean")
    steps = [s["id"] for s in row["execution"]["steps"]]
    assert steps[0] == "precheck" and steps.count("precheck") == 1
    attempt = cold["root"] / row["path"]
    if "--multistage" in cold["start"]:
        if fault == "candidate":
            _check_classification(cold["root"], row)
        assert row["pre_check"]["candidate_pre_check"] == "multistage"
        work = cold["root"] / f".private/l1-device-{row['attempt_id']}"
        assert json.loads((work / "result.json").read_bytes())["evidence"]["host"] == "passed"
        assert not (work / "started.json").exists()
        assert not (attempt / "pre_check_report.json").exists()
    precheck = json.loads((attempt / "precheck-operator.json").read_text())
    probe_failure = fault in ("warmup", "measure", "quality", "quality-guard")
    started = fault in ("candidate", "stale", "missing") or probe_failure
    assert precheck["verdict"] == ("PASS" if started else verdict)
    assert (attempt / "reference-source.cpp").read_bytes() == b"baseline"
    assert (attempt / "built-source.cpp").read_bytes() == fault.encode()
    assert (attempt / "service-operator.json").exists() == started
    measured = (attempt / "execution/measure-001/result.json").exists()
    assert measured == (fault in ("candidate", "measure", "quality", "quality-guard"))
    if started:
        loaded = json.loads((attempt / "service-operator.json").read_text())
        assert loaded["pid"] != precheck["pid"]
        assert loaded["verdict"] == ("PASS" if probe_failure else verdict)
    if not pending:
        plan = json.loads((cold["root"] / "plan.json").read_text())
        operator = _service_stages.operator_verifier(plan)

        def verify():
            return service_evidence.evaluation_reason(cold["root"], plan, row, operator=operator)

        assert service_evidence.evaluation_reason(cold["root"], plan, row) == (
            "unverifiable_evaluation_evidence"
        )
        assert verify() is None
        if fault == "candidate":
            execution = row["execution"]
            items = execution["steps"]
            with patch.dict(plan["evaluation_settings"], protocol_id="ascend-hotspot-cold-v1"):
                assert verify()
            with patch.dict(execution, client_cleanup_verified=False):
                assert verify()
            with patch.dict(execution, steps=[*items, {"id": "measure-999", "status": "failed"}]):
                assert verify()
            reordered = items.copy()
            i, j = steps.index("measure-001"), steps.index("stop")
            reordered[i], reordered[j] = reordered[j], reordered[i]
            with patch.dict(execution, steps=reordered):
                assert verify()
            failure = attempt / "service-257.bin"
            failure.write_bytes((attempt / "reference-257.bin").read_bytes())
            assert verify()
            failure.unlink()
            path = attempt / "execution/precheck/result.json"
            saved = path.read_bytes()
            with patch.dict(items[0]["result"], status="candidate_failure"), patch.dict(
                row["assessment"], verdict="FAIL", reason="functional_check_rejected",
            ):
                path.write_text(json.dumps(items[0]["result"]))
                assert verify()
            path.write_bytes(saved)
            assert verify() is None
        if fault in {"candidate", "value", "stale", "warmup", "measure", "quality"}:
            with patch.dict(plan["evaluation_settings"]["conditions"]["effective_config"], atol=1):
                assert verify()
            for step in row["execution"]["steps"]:
                if step["status"] == "skipped":
                    continue
                with patch.dict(step, status="failed"):
                    assert verify(), step["id"]
                if step["id"] == "service":
                    path, field = attempt / "service/owner.json", "domain_empty"
                else:
                    path = attempt / "execution" / step["id"] / "execution.json"
                    field = "cleanup_verified"
                original = path.read_bytes()
                process = json.loads(original)
                if step["id"] == "precheck":
                    for invalid in ({"returncode": False}, {"termination_requested": True}):
                        with patch.dict(step, invalid):
                            path.write_text(json.dumps(process | invalid))
                            assert verify() == "unverifiable_evaluation_evidence"
                path.write_text(json.dumps(process | {field: False}))
                assert verify(), step["id"]
                del process["pid"]
                path.write_text(json.dumps(process))
                assert verify(), step["id"]
                path.write_bytes(original)
            assert verify() is None
        if started:
            stop = attempt / "execution/stop/result.json"
            saved = stop.read_bytes()
            stop.unlink()
            assert verify()
            stop.write_bytes(saved)
            assert verify() is None
    if probe_failure:
        if fault.startswith("quality"):
            assert row["assessment"]["quality_passed"] is False
            assert "quality" in steps
            (attempt / "service-513.bin").unlink()
        else:
            assert row["assessment"]["reason"] == "cold_operator_incorrect"
            assert row["execution"]["measurements"] is None
            with patch.dict(row["execution"]["steps"][steps.index("quality")], status="completed"):
                assert verify()
            (attempt / "service-257.bin").unlink()
        assert verify()
    if fault in ("candidate", "stale", "value", "guard"):
        names = ["hotspot.o", "precheck-build.bin", "built-source.cpp",
                 "precheck-loaded.bin", "precheck-operator.json", "precheck-257.bin",
                 "reference.o", "reference-build.bin", "reference-source.cpp",
                 "reference-loaded.bin", "reference-operator.json", "reference-513.bin"]
        if started:
            names.extend(["service-loaded.bin", "service-operator.json"])
        for name in names:
            path = attempt / name
            original = path.read_bytes()
            path.unlink()
            assert verify()
            if not started:
                assert service_evidence.service_settlement_reason(
                    cold["root"], plan, {}, row, operator=operator,
                )
                if name == "precheck-loaded.bin":
                    assert collect_settlement(cold["root"])["records"][-1]["gaps"]
            if path.suffix == ".json":
                doc = json.loads(original)
                path.write_text(json.dumps(doc | {"pid": doc["pid"] + 1}))
                assert verify()
                doc["binding"]["attempt_id"] = "another-attempt"
                path.write_text(json.dumps(doc))
            elif name == "precheck-257.bin":
                path.write_bytes((attempt / "reference-257.bin").read_bytes() if not started
                                 else original[:-1])
            else:
                path.write_bytes(bytes([original[0] ^ 1]) + original[1:])
            assert verify()
            path.write_bytes(original)
        assert verify() is None
    if fault == "stale":
        assert row["assessment"]["reason"] == "cold_operator_mismatch"
        assert (attempt / "precheck-loaded.bin").read_bytes() == b"stale"
        assert (attempt / "service-loaded.bin").read_bytes() == b"older"
        assert not any(s.startswith(("warmup-", "measure-")) for s in steps)
        path = attempt / "execution/ready/result.json"
        ready = json.loads(path.read_text())
        ready["owner_pid"] += 1
        path.write_text(json.dumps(ready))
        assert verify()


@pytest.mark.parametrize("cold", ["repeated"], indirect=True)
def test_unverified_probe_stops_remaining_measurements(cold):
    commit(cold["repo"], "missing-probe")
    result = call(cold, "round", "--candidate", cold["repo"], "--hypothesis", "Lost readback",
                  expected=2)
    row = result["latest_observation"]
    assert row["assessment"]["verdict"] == "INCONCLUSIVE"
    steps = [step["id"] for step in row["execution"]["steps"]]
    assert "measure-001" in steps and "measure-002" not in steps
    assert "stop" in steps and row["execution"]["cleanup_verified"] is True


@pytest.mark.parametrize("cold", ["mindie"], indirect=True)
def test_s3_cleanup_failure_quarantines_device_before_service(cold, tmp_path):
    commit(cold["repo"], "unclean-short")
    result = call(cold, "round", "--candidate", cold["repo"], "--hypothesis", "Missing cleanup",
                  expected=2)
    assert result["completed_rounds"] == 0
    path, = cold["root"].glob("rounds/round-01/*/execution/execution.json")
    execution = json.loads(path.read_bytes())
    assert execution["assessment"]["verdict"] == "INCONCLUSIVE"
    assert execution["cleanup_verified"] is False and execution["failed_stage"] == "s3"
    assert not (path.parents[1] / "service").exists()
    assert list((tmp_path / "leases").glob("*.quarantined"))


def test_service_cleanup_failure_quarantines_the_device(cold, tmp_path):
    commit(cold["repo"], "unclean-service")
    result = call(cold, "round", "--candidate", cold["repo"], "--hypothesis", "Stop control",
                  expected=2)
    assert result["completed_rounds"] == 0
    path, = cold["root"].glob("rounds/round-01/*/execution/execution.json")
    execution = json.loads(path.read_text())
    assert execution["assessment"]["verdict"] == "INCONCLUSIVE"
    assert execution["cleanup_verified"] is False
    assert list((tmp_path / "leases").glob("*.quarantined"))


def test_timeout_never_fabricates_a_pass(cold):
    commit(cold["repo"], "late")
    result = call(cold, "round", "--candidate", cold["repo"], "--hypothesis", "Soft deadline",
                  expected=0 if hasattr(service_evidence, "coverage_dispatch") else 2)
    row = result["latest_observation"]
    attempt = cold["root"] / row["path"]
    receipt = json.loads((attempt / "execution/precheck/result.json").read_text())
    assert receipt == {"status": "completed", "screening": "INCONCLUSIVE",
                       "dispatch": "continue", "reason": "stage_timeout"}
    raw = json.loads((attempt / "precheck-operator.json").read_text())
    assert raw["verdict"] == "INCONCLUSIVE" and raw["dispatch"] == "continue"
    assert result["allocated_rounds"] == 1
    if hasattr(service_evidence, "coverage_dispatch"):
        assert result["completed_rounds"] == 1 and row["assessment"]["verdict"] == "PASS"
        assert sum(s["id"] == "service" for s in row["execution"]["steps"]) == 1
        plan = json.loads((cold["root"] / "plan.json").read_text())
        assert service_evidence.evaluation_reason(
            cold["root"], plan, row, operator=_service_stages.operator_verifier(plan),
        ) is None
        assert (attempt / "execution/measure-001/result.json").exists()
    else:
        assert result["completed_rounds"] == 0 and row["assessment"]["verdict"] == "INCONCLUSIVE"
        assert not (attempt / "service-operator.json").exists()


def _check_classification(root, row):
    from inferrsi.apps.integrations.stream_pool.collect import collect
    from inferrsi.benchmark.stream_pool.archive import index_history
    from inferrsi.harness.records.stream_pool.observation import root_id

    plan = json.loads((root / "plan.json").read_bytes())
    protocol = plan["evaluation_settings"]["protocol_id"]
    request = dict(pool_id="pool", slot_id="slot", slot_generation=1, session_id=root_id(root),
                   operation_id="operation", attempt_id=row["attempt_id"], source_revision="source",
                   revision=row["revision"], protocol_id=protocol,
                   reference_epoch=row["reference_epoch"],
                   run_id=row["execution"]["binding"]["run_id"])
    rule = {"version": "fixture-1", "domain": {"protocol_id": protocol,
            "protocol_path": row["protocol_path"], "conditions": row["conditions"]},
            "grid": {"mechanisms": {"R1_kernel": "kernel"}}}
    document = root.parent / "collect-request.json"
    request.update(root=root.name, rule_version=rule["version"])

    def observe():
        document.write_text(json.dumps({
            "version": 1, "classification_rule": rule, "requests": [request],
        }))
        return index_history(collect(None, document))["index"][0]

    item = observe()
    receipt = item["pool_receipts"]["S0"]
    assert receipt["mechanism"] == "R1_kernel" and receipt["aspect"] == "kernel"
    assert receipt["passed"] and receipt["attempt_id"] == row["attempt_id"]
    assert {gap["field"] for gap in item["pool_gaps"]} == {"S2", "same_window_canary"}
    assert item["excluded"] == "history_only"
    del rule["grid"]["mechanisms"]["R1_kernel"]
    assert "pool_receipts" not in observe()
    request["run_id"] = "other"
    assert observe()["status"] == "quarantined"


def test_dual_initialization_shares_only_immutable_inputs(monkeypatch):
    config = {"arguments": [
        {"name": "x", "shape": [4], "mode": "input", "dtype": "bf16"},
        {"name": "z", "shape": [4], "mode": "inout", "dtype": "bf16"},
        {"name": "y", "shape": [4], "mode": "output", "dtype": "bf16"},
    ], "output_initialization": "aa55", "atol": 0, "rtol": 0}
    build = Mock(wraps=diff.buffers)
    monkeypatch.setattr(diff, "buffers", build)
    inputs = diff.probe_inputs(config, 257)
    launches = []

    def capture(initial, suffix):
        launches.append(initial)
        return [initial[0], initial[1], initial[0]]

    reference = diff.check_probe(config, 257, capture, inputs=inputs)
    diff.check_probe(config, 257, capture, reference, inputs=inputs)
    build.assert_called_once()
    assert len({id(row) for row in launches}) == 4
    assert all(row[0] is inputs[0] and row[1] is inputs[1] for row in launches)
    assert [row[2][len(diff.GUARD)] for row in launches] == [0xAA, 0x55, 0xAA, 0x55]
