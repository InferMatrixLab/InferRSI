"""Synthetic service sessions never initialize a physical device."""

import json
import math
import shutil
import struct
import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest
from stream_pool_operator import ascend, cann, prepare_ascend

from inferrsi.apps.cli.campaign_intake import _stage_box_state
from inferrsi.harness.evaluator import service_evidence
from tests.fixtures.service_reuse import begin, call
from tests.fixtures.service_reuse import campaign as campaign


def profile():
    return {
        "model": "synthetic", "workload": "decode", "soc": "synthetic-soc", "trace": "fixture",
        "driver": "test", "cann": "test", "lease": "7", "probe_seconds": 0.1,
        "hotspots": [
            {"operator": "rope", "duration_us": 1},
            {"operator": "rmsnorm", "duration_us": 3, "epsilon": 1e-6, "precision": "fp32",
             "rows": 1, "width": 4, "atol": 1e-5, "rtol": 1e-5},
        ],
    }


@pytest.mark.parametrize("change", [
    {"atol": -1}, {"rtol": float("nan")}, {"precision": "int8"}, {"width": None},
    {"operator": "rope", "width": 3}, {"duration_us": 0}, {"epsilon": 0},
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


@pytest.mark.parametrize("dtype", ["fp16", "bf16", "fp32"])
def test_reference_equations_and_encoding(dtype):
    x = [1, -1, 3, 2]
    assert list(ascend.unpack(ascend.pack(x, dtype), dtype)) == x
    config = dict(width=4, epsilon=1e-6)
    result = ascend.reference(dict(config, operator="rmsnorm"), x, [2] * 4)
    assert list(result) == pytest.approx([2 * v / math.sqrt(3.75 + 1e-6) for v in x])
    result = ascend.reference(dict(config, operator="swiglu"), x, [2] * 4)
    assert list(result) == pytest.approx([2 * v * math.exp(v) / (1 + math.exp(v)) for v in x])
    result = ascend.reference(dict(config, operator="rope"), x, [0, 0, 1, 1])
    assert list(result) == [-3, -2, 1, -1]


@pytest.mark.parametrize("field,value", [
    ("box_resident", {"enabled": 0}), ("box_zygote", {"enabled": True}),
    ("box_search_profile", "active"), ("cold_device_lease", None),
])
def test_cold_opt_out_requires_both_switches_and_no_other_box_controls(field, value):
    settings = prepare_ascend.settings("7")
    assert _stage_box_state(settings) is None
    assert _stage_box_state(settings | {field: value}) is not None


@pytest.mark.parametrize("device,argc,read_size,reason", [
    (8, 3, 3, "physical NPU"), (7, 2, 3, "three kernel pointers"),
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
    commit(campaign["repo"], "baseline")
    directory = tmp_path / "prepared"
    data = profile()
    operator = getattr(request, "param", "rmsnorm")
    data["hotspots"][1]["operator"] = operator
    data["visible_device"] = "0"
    policy = prepare_ascend.prepare(directory, data, campaign["repo"] / "hotspot.cpp", compiler)
    assert policy["conditions"]["effective_config"]["operator"] == operator
    protocol = tmp_path / "protocol"
    shutil.copytree(directory / "protocol", protocol, dirs_exist_ok=True)
    shutil.copyfile(Path(__file__).parents[1] / "fixtures/stream_pool/ascend_driver.py",
                    protocol / "cann.py")
    campaign["start"][campaign["start"].index("engine.py")] = "hotspot.cpp"
    campaign["config"].write_text(json.dumps(policy))
    begin(campaign)
    return campaign


@pytest.mark.parametrize("cold,fault,verdict", [
    ("rmsnorm", "candidate", "PASS"), ("swiglu", "candidate", "PASS"),
    ("rope", "candidate", "PASS"), ("swiglu", "value", "FAIL"), ("rope", "value", "FAIL"),
    ("rmsnorm", "guard", "FAIL"), ("rmsnorm", "value", "FAIL"), ("rmsnorm", "input", "FAIL"),
    ("rmsnorm", "partial", "INCONCLUSIVE"), ("rmsnorm", "unstable", "INCONCLUSIVE"),
    ("rmsnorm", "missing", "INCONCLUSIVE"), ("rmsnorm", "stale", "FAIL"),
    ("rmsnorm", "late-unclean", "INCONCLUSIVE"),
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
    assert row["execution"]["cleanup_verified"] is (fault != "late-unclean")
    steps = [s["id"] for s in row["execution"]["steps"]]
    assert steps[0] == "precheck" and steps.count("precheck") == 1
    attempt = cold["root"] / row["path"]
    precheck = json.loads((attempt / "precheck-operator.json").read_text())
    assert precheck["verdict"] == ("PASS" if fault in ("stale", "missing") else verdict)
    started = fault in ("candidate", "stale", "missing")
    assert (attempt / "service-operator.json").exists() == started
    assert (attempt / "execution/measure-001/result.json").exists() == (verdict == "PASS")
    if started:
        loaded = json.loads((attempt / "service-operator.json").read_text())
        assert loaded["pid"] != precheck["pid"] and loaded["verdict"] == verdict
    if not pending:
        plan = json.loads((cold["root"] / "plan.json").read_text())
        assert service_evidence.evaluation_reason(cold["root"], plan, row) is None
    if started and not pending:
        for name in ("hotspot.o", "precheck-build.bin", "built-source.cpp",
                     "precheck-loaded.bin", "service-loaded.bin",
                     "precheck-operator.json", "service-operator.json"):
            path = attempt / name
            original = path.read_bytes()
            path.unlink()
            assert service_evidence.evaluation_reason(cold["root"], plan, row)
            if path.suffix == ".json":
                doc = json.loads(original)
                path.write_text(json.dumps(doc | {"pid": doc["pid"] + 1}))
                assert service_evidence.evaluation_reason(cold["root"], plan, row)
                doc["binding"]["attempt_id"] = "another-attempt"
                path.write_text(json.dumps(doc))
            else:
                path.write_bytes(bytes([original[0] ^ 1]) + original[1:])
            assert service_evidence.evaluation_reason(cold["root"], plan, row)
            path.write_bytes(original)
        assert service_evidence.evaluation_reason(cold["root"], plan, row) is None
    if fault == "stale":
        assert row["assessment"]["reason"] == "cold_operator_mismatch"
        assert (attempt / "precheck-loaded.bin").read_bytes() == b"stale"
        assert (attempt / "service-loaded.bin").read_bytes() == b"older"
        assert not any(s.startswith(("warmup-", "measure-")) for s in steps)
        path = attempt / "execution/ready/result.json"
        ready = json.loads(path.read_text())
        ready["owner_pid"] += 1
        path.write_text(json.dumps(ready))
        assert service_evidence.evaluation_reason(cold["root"], plan, row)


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
        assert service_evidence.evaluation_reason(cold["root"], plan, row) is None
        assert (attempt / "execution/measure-001/result.json").exists()
    else:
        assert result["completed_rounds"] == 0 and row["assessment"]["verdict"] == "INCONCLUSIVE"
        assert not (attempt / "service-operator.json").exists()
