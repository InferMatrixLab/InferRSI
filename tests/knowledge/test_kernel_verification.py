"""Exercise the optional local scripts without requiring a device or a plugin."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = (Path(__file__).parents[2] / "src/inferrsi/knowledge/data/skill_library"
           / "playbooks/optimization/kernel-writing-guide/scripts")
CPU = {"device": "cpu", "atol": 1e-6, "rtol": 1e-6}


def test_missing_dependency_never_passes(tmp_path):
    case = tmp_path / "case.py"
    case.write_text("def unused(): pass\nkernel_fn = reference_fn = get_inputs = unused\n")
    for script, args in (
        ("verify_kernel.py", [str(case), "--device", "cuda", "--atol", "0", "--rtol", "0"]),
        ("triton_tail.py", []),
    ):
        proc = subprocess.run(
            [sys.executable, "-E", "-S", str(SCRIPTS / script), *args],
            capture_output=True, text=True, check=False,
        )
        assert proc.returncode == 2, proc.stderr
        assert json.loads(proc.stdout)["status"] == "UNAVAILABLE"


@pytest.fixture
def torch(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    return pytest.importorskip("torch")


def test_one_sample_independent_inputs_and_tolerance(torch):
    from verify_kernel import verify_kernel

    inputs = []
    observed = []

    def sample():
        inputs.append(torch.arange(6.).reshape(2, 3).t())
        return inputs

    def record(x):
        observed.append(x)
        return x

    result = verify_kernel(lambda x: record(x) + 1e-7, record, sample, **CPU)
    assert result["status"] == "PASS"
    assert len(inputs) == 1 and len(observed) == 2
    assert len({x.data_ptr() for x in [*inputs, *observed]}) == 3
    assert all(x.stride() == inputs[0].stride() for x in observed)


@pytest.mark.parametrize("expected, wrong, atol", [
    (16777216, 16777217, 1e-6),
    (True, False, 1),
    (1, True, 0),  # Equal values with different dtypes.
])
def test_discrete_outputs_must_match_exactly(torch, expected, wrong, atol):
    from verify_kernel import verify_kernel

    def check(value):
        return verify_kernel(
            lambda x: torch.tensor([value]), lambda x: torch.tensor([expected]),
            lambda: [torch.ones(1)], device="cpu", atol=atol, rtol=0,
        )["status"]

    assert check(expected) == "PASS"
    assert check(wrong) == "FAIL"


@pytest.mark.parametrize("replacement", [16777217, 16777216.0])
def test_discrete_input_mutation_without_version_bump_fails(torch, replacement):
    from verify_kernel import verify_kernel

    x = torch.tensor([16777216])

    def mutate(arg):
        arg.data = torch.tensor([replacement])
        return x.clone()

    result = verify_kernel(mutate, torch.clone, lambda: [x], **CPU)
    assert result["status"] == "FAIL"
    assert "modified an input" in result["detail"]


@pytest.mark.parametrize("flag", ["is_conj", "is_neg"])
def test_clone_must_preserve_view_flags_before_evaluation(torch, flag):
    from verify_kernel import verify_kernel

    x = torch.tensor([1 + 2j]).conj() if flag == "is_conj" else torch._neg_view(torch.ones(1))
    assert getattr(x, flag)() and not getattr(x.clone(), flag)()
    calls = []

    def record(arg):
        calls.append(arg)
        return arg

    result = verify_kernel(record, record, lambda: [x], **CPU)
    assert result["status"] == "FAIL"
    assert flag in result["detail"]
    assert not calls
    assert verify_kernel(record, record, lambda: [x.clone()], **CPU)["status"] == "PASS"


def test_strided_slice_cannot_hide_incorrect_contiguous_read(torch):
    from verify_kernel import verify_kernel

    x = torch.arange(8.)[::2]

    def wrong_stride(arg):
        return arg.as_strided(arg.shape, (1,)).clone()

    assert x.clone().tolist() == [0, 2, 4, 6]
    assert wrong_stride(x).tolist() == [0, 1, 2, 3]
    result = verify_kernel(wrong_stride, torch.clone, lambda: [x], **CPU)
    assert result["status"] == "FAIL"
    assert "layout" in result["detail"]


def test_changed_storage_offset_fails_before_evaluation(torch):
    from verify_kernel import verify_kernel

    def unexpected(x):
        pytest.fail("must not evaluate a copy with a different storage offset")

    result = verify_kernel(unexpected, unexpected, lambda: [torch.arange(8.)[1:]], **CPU)
    assert result["status"] == "FAIL"
    assert "layout" in result["detail"]


@pytest.mark.parametrize("bad", [
    lambda x: x.add_(1).sub_(1),
    lambda x: (x, x),
    lambda x: x.double(),
    lambda x: x.unsqueeze(0),
    lambda x: x.to("meta"),
    lambda x: x * float("nan"),
    lambda x: x * float("inf"),
    lambda x: x + 1,
])
def test_bad_kernel_or_reference_fails(torch, bad):
    from verify_kernel import verify_kernel

    def identity(x):
        return x

    for kernel, reference in ((bad, identity), (identity, bad)):
        result = verify_kernel(kernel, reference, lambda: [torch.ones(3)], **CPU)
        assert result["status"] == "FAIL"
        assert result["detail"]


def test_unavailable_device_never_uses_cpu(torch, monkeypatch):
    from verify_kernel import verify_kernel

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    result = verify_kernel(None, None, None, device="cuda", atol=0, rtol=0)
    assert result["status"] == "UNAVAILABLE"


def test_parity_alone_cannot_detect_a_bypassed_kernel(torch):
    from triton_tail import run_case

    def reference(x):
        return x.square() + 1

    for size in (255, 256, 257):
        def inputs():
            return [torch.arange(size, dtype=torch.float)]

        def kernel(x):
            return x * x + 1

        def broken(x):
            y = kernel(x)
            y[-1] = 0
            return y

        assert run_case(kernel, reference, inputs, bypass=False, **CPU)["status"] == "PASS"
        assert run_case(broken, reference, inputs, bypass=False, **CPU)["status"] == "FAIL"
        missed = run_case(kernel, reference, inputs, bypass=True, **CPU)
        assert missed["direct"] == "PASS" and missed["candidate_calls"] == 0
        assert missed["status"] == "FAIL"
