"""Local L0 check for a pure tensor function. Only run cases you have reviewed."""

import argparse
import json
import math
import runpy


def _matches_exactly(torch, a, b):
    # torch.equal alone accepts equal values of different dtypes.
    return (
        a.device == b.device and a.dtype == b.dtype and a.shape == b.shape
        and a.layout == b.layout and torch.equal(a, b)
    )


def _evaluate(torch, fn, inputs, target, accelerator, label):
    args = [x.clone() for x in inputs]
    for i, (x, arg) in enumerate(zip(inputs, args)):
        if arg.stride() != x.stride() or arg.storage_offset() != x.storage_offset():
            raise ValueError(f"clone changed input {i} layout (stride or storage offset)")
        if arg.is_conj() != x.is_conj() or arg.is_neg() != x.is_neg():
            raise ValueError(f"clone changed input {i} view flags (is_conj or is_neg)")
    versions = [x._version for x in args]
    out = fn(*args)
    if accelerator is not None:
        accelerator.synchronize(target)
    for original, arg, version in zip(inputs, args, versions):
        if arg._version != version or not _matches_exactly(torch, original, arg):
            raise ValueError(f"{label} modified an input")
    if not isinstance(out, torch.Tensor):
        raise ValueError(f"{label} must return one tensor")
    if out.device != target or not torch.isfinite(out).all():
        raise ValueError(f"{label} returned a wrong-device or non-finite output")
    return out.clone()


def verify_kernel(kernel_fn, reference_fn, get_inputs, *, device, atol, rtol):
    """Run one case. The caller owns shapes, tolerances and dispatch evidence."""
    case = {"device": device, "atol": atol, "rtol": rtol}
    if device not in ("cpu", "cuda", "npu") or not all(
        math.isfinite(t) and t >= 0 for t in (atol, rtol)
    ):
        raise ValueError("Specify cpu, cuda or npu and finite nonnegative tolerances")
    try:
        import torch

        if device == "npu":
            import torch_npu  # noqa: F401 - registers torch.npu
        accelerator = None if device == "cpu" else getattr(torch, device)
        target = torch.device("cpu")
        if accelerator is not None:
            if not accelerator.is_available():
                return {**case, "status": "UNAVAILABLE", "detail": f"{device} unavailable"}
            target = torch.device(device, accelerator.current_device())
    except (AttributeError, ImportError, OSError, RuntimeError) as exc:
        return {**case, "status": "UNAVAILABLE", "detail": str(exc)}

    try:
        with torch.inference_mode(False), torch.no_grad():
            inputs = get_inputs()
            if not isinstance(inputs, list) or not inputs or not all(
                isinstance(x, torch.Tensor) and x.device == target and x.numel()
                and torch.isfinite(x).all() for x in inputs
            ):
                raise ValueError(f"expected nonempty finite tensor inputs on {target}")
            expected = _evaluate(torch, reference_fn, inputs, target, accelerator, "reference")
            actual = _evaluate(torch, kernel_fn, inputs, target, accelerator, "kernel")
            case.update(shape=list(actual.shape), dtype=str(actual.dtype))
            if actual.is_floating_point() or actual.is_complex():
                torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
            elif not _matches_exactly(torch, actual, expected):
                raise ValueError("integer or boolean output does not match the reference exactly")
    except ImportError as exc:
        return {**case, "status": "UNAVAILABLE", "detail": str(exc)}
    except Exception as exc:
        return {**case, "status": "FAIL", "detail": f"{type(exc).__name__}: {exc}"}
    return {**case, "status": "PASS"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", help="Trusted local Python file. This executes its code.")
    parser.add_argument("--device", choices=("cpu", "cuda", "npu"), required=True)
    parser.add_argument("--atol", required=True, type=float)
    parser.add_argument("--rtol", required=True, type=float)
    args = parser.parse_args()
    try:
        case = runpy.run_path(args.case)
        result = verify_kernel(
            case["kernel_fn"], case["reference_fn"], case["get_inputs"],
            device=args.device, atol=args.atol, rtol=args.rtol,
        )
    except ImportError as exc:
        result = {"status": "UNAVAILABLE", "detail": str(exc)}
    except Exception as exc:
        result = {"status": "FAIL", "detail": f"{type(exc).__name__}: {exc}"}
    print(json.dumps(result))
    return {"PASS": 0, "FAIL": 1, "UNAVAILABLE": 2}[result["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
