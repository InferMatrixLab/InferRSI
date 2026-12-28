"""CUDA/Triton example. Check a masked tail and the example caller separately."""

import argparse
import json

from verify_kernel import verify_kernel

try:
    import triton
    import triton.language as tl
except (ImportError, OSError):
    triton = None

if triton is not None:
    @triton.jit
    def square_bias(x, y, n, BLOCK: tl.constexpr):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        v = tl.load(x + i, mask=i < n, other=0.0)
        tl.store(y + i, v * v + 1.0, mask=i < n)


def run_case(kernel_fn, reference_fn, get_inputs, *, bypass, **options):
    # A correct kernel can still be dead code. Observe the caller separately.
    result = verify_kernel(kernel_fn, reference_fn, get_inputs, **options)
    if result["status"] != "PASS":
        return result
    launches = 0

    def caller(*args):
        nonlocal launches
        if bypass:
            return reference_fn(*args)
        out = kernel_fn(*args)
        launches += 1
        return out

    replay = verify_kernel(caller, reference_fn, get_inputs, **options)
    replay["direct"] = result["status"]
    replay["candidate_calls"] = launches
    if replay["status"] == "PASS" and not launches:
        replay.update(status="FAIL", detail="caller still uses the reference")
    return replay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    faults = parser.add_mutually_exclusive_group()
    faults.add_argument("--break-tail", action="store_true")
    faults.add_argument("--bypass", action="store_true")
    args = parser.parse_args()
    try:
        import torch
    except (ImportError, OSError) as exc:
        print(json.dumps({"status": "UNAVAILABLE", "detail": str(exc)}))
        return 2
    if triton is None or not torch.cuda.is_available() or torch.version.cuda is None:
        print(json.dumps({"status": "UNAVAILABLE", "detail": "Triton and CUDA required"}))
        return 2

    block = 256

    def kernel_fn(x):
        y = torch.zeros_like(x)
        n = x.numel() - int(args.break_tail)
        square_bias[(triton.cdiv(x.numel(), block),)](x, y, n, BLOCK=block)
        return y

    def reference_fn(x):
        return x.square() + 1

    codes = []
    for size in (block - 1, block, block + 1):
        result = run_case(
            kernel_fn, reference_fn,
            lambda: [torch.arange(size, dtype=torch.float32, device="cuda")],
            device="cuda", atol=1e-6, rtol=1e-6, bypass=args.bypass,
        )
        print(json.dumps({
            **result, "n": size, "gpu": torch.cuda.get_device_name(),
            "torch": torch.__version__, "triton": triton.__version__,
        }))
        codes.append({"PASS": 0, "FAIL": 1, "UNAVAILABLE": 2}[result["status"]])
    return max(codes)


if __name__ == "__main__":
    raise SystemExit(main())
