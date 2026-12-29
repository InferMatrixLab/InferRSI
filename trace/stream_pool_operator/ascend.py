"""Frozen one-kernel Ascend precheck, service load and numerical controls."""

import json
import os
import subprocess
import sys
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path
from statistics import median

from inferrsi.harness.evaluator._cold_operator import device_code
from inferrsi.harness.evaluator._device_runtime import CoverageGap, allocation
from inferrsi.harness.evaluator._operator_diff import (
    GUARD,
    SEEDS,
    IncorrectResult,
    check_probe,
    probe_inputs,
    readback,
    validate_config,
)
from inferrsi.harness.records.atomic_json import durable_write_json

if __package__:
    from . import cann
else:
    if __name__ == "__main__":
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    import cann


def _capture(path, data):
    with path.open("xb") as output:
        output.write(data)


def probe(operator, count=257, *, short=False):
    config, invoke, attempt, phase = operator
    timed = short or (phase == "service" and count != SEEDS[-1])
    elapsed = observed = None

    def reference(initial, suffix):
        path = attempt / f"reference-{count}{suffix}.bin"
        return list(readback(initial, path.read_bytes()))

    def capture(initial, suffix):
        nonlocal elapsed, observed
        elapsed, observed = invoke(initial, len(GUARD))
        if not timed:
            _capture(attempt / f"{phase}-{count}{suffix}.bin", b"".join(observed))
        return observed

    inputs = probe_inputs(config, count)
    expected = None if phase == "reference" else check_probe(
        config, count, reference, inputs=inputs,
    )
    try:
        check_probe(config, count, capture, expected, timed=timed, inputs=inputs)
    except IncorrectResult:
        if timed and not short:
            _capture(attempt / f"{phase}-{count}.bin", b"".join(observed))
        raise
    return elapsed


def _short_measurement(operator, job):
    """Use fresh readbacks with the formal launch-to-sync timing boundary."""
    samples = []
    result = {"status": "inconclusive", "advice": "unknown", "samples_s": samples}
    estimate = job["parent_s"]
    try:
        for count in range(3):
            before = time.monotonic()
            if before + (3 - count) * estimate >= job["deadline"]:
                return dict(result, reason="insufficient_budget")
            elapsed = probe(operator, SEEDS[0], short=True)
            if not elapsed or elapsed <= 0:
                raise ValueError("Invalid device timing")
            samples.append(elapsed)
            estimate = max(estimate, time.monotonic() - before)
    except (IncorrectResult, ValueError, OSError):
        return dict(result, reason="unverified_sample")
    observed = median(samples)
    delta = observed / job["parent_s"] - 1
    noise = max(job["noise"], (max(samples) - min(samples)) / job["parent_s"])
    if abs(delta) > noise:
        result["advice"] = "regression" if delta > 0 else "improvement"
    return dict(result, status="completed", parent_s=job["parent_s"], median_s=observed,
                relative_change=delta, hotspot=job["hotspot"])


def source(workspace):
    path = workspace / "hotspot.cpp"
    if (workspace.is_symlink() or list(workspace.iterdir()) != [path] or path.is_symlink()
            or not path.is_file() or path.stat().st_nlink != 1):
        raise ValueError("Unexpected candidate tree")
    return path.read_bytes()


def _build(attempt, phase, code):
    reference = phase == "reference"
    binary = attempt / ("reference.o" if reference else "hotspot.o")
    built = attempt / ("reference-source.cpp" if reference else "built-source.cpp")
    retained = attempt / ("reference-build.bin" if reference else "precheck-build.bin")
    if phase != "service":
        if binary.exists() or binary.is_symlink():
            raise ValueError("Nonempty build slot")
        _capture(built, code)
        builder = Path(__file__).resolve().with_name("build.py")
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        subprocess.run([sys.executable, "-I", "-B", builder, built, binary,
                        attempt / "effective-config.json"], cwd=builder.parent, check=True, env=env)
    if binary.is_symlink() or not binary.is_file() or binary.stat().st_nlink != 1:
        raise ValueError("Missing operator build")
    image = binary.read_bytes()
    if not image or built.read_bytes() != code:
        raise ValueError("Unverified operator build")
    if phase != "service":
        _capture(retained, image)
    elif image != retained.read_bytes():
        raise ValueError("Build changed before service launch")
    return image


@contextmanager
def _load(attempt, phase, witness, code, previous=None):
    config = witness["binding"]["effective_config"]
    image = _build(attempt, phase, code)
    with cann.load(image, config) as (version, read, invoke):
        witness["acl_version"] = version
        if previous and version != previous["acl_version"]:
            raise ValueError("AscendCL version changed")
        loaded = read()
        confirmed = read()
        if type(loaded) is not bytes or not loaded or loaded != confirmed:
            raise ValueError("Incomplete or unstable device image")
        expected = device_code(image, len(loaded))
        if phase == "service" and expected != (attempt / "precheck-loaded.bin").read_bytes():
            raise ValueError("Inconsistent device payload")
        witness.update(build_bytes=len(image), loaded_bytes=len(loaded),
                       confirmed_code=confirmed.hex())
        _capture(attempt / f"{phase}-loaded.bin", loaded)
        if loaded != expected:
            if phase == "service":
                raise IncorrectResult("Cold service loaded different device code")
            raise ValueError("Device image cannot be related to this build")
        yield config, invoke, attempt, phase


def _reference(attempt, request):
    """Finish the trusted execution and release its context before building the candidate."""
    code = Path(__file__).resolve().with_name("reference.cpp").read_bytes()
    witness = {"binding": request, "pid": os.getpid()}
    with _load(attempt, "reference", witness, code) as operator:
        for seed in SEEDS:
            probe(operator, seed)
    durable_write_json(attempt / "reference-operator.json", witness, exclusive=True)
    return witness


def prepare(phase, workspace, attempt, request, resources=None):
    precheck = phase == "precheck"
    config = request["effective_config"]
    raw = attempt / f"{phase}-operator.json"
    witness = {"verdict": "INCONCLUSIVE", "reason": "interrupted", "dispatch": "stop",
               "binding": request, "pid": os.getpid()}
    durable_write_json(raw, witness)
    try:
        validate_config(config)
        if "output_initialization" not in config:
            raise ValueError("Missing output initialization")
        allocation("npu")
        if (config["lease"] != os.environ.get("INFERRSI_COLD_DEVICE")
                or config["visible_device"] != os.environ["ASCEND_RT_VISIBLE_DEVICES"]):
            raise ValueError("Cold lease mismatch")
        code = source(attempt / "candidate")
        if not code or source(workspace) != code:
            raise ValueError("Workspace differs from retained candidate")
        if precheck:
            previous = _reference(attempt, request)
        else:
            previous = json.loads((attempt / "precheck-operator.json").read_bytes())
            if (previous["binding"] != request or previous["pid"] == os.getpid()
                    or previous["dispatch"] != "continue"
                    or previous["verdict"] not in ("PASS", "INCONCLUSIVE")):
                raise ValueError("No matching precheck")
        with ExitStack() as stack:
            operator = stack.enter_context(_load(attempt, phase, witness, code, previous))
            if source(workspace) != code:
                raise ValueError("Candidate changed during compilation")
            if precheck:
                end = time.monotonic() + config["probe_seconds"]
                for seed in SEEDS[:-1]:
                    witness["last_seed"] = seed
                    probe(operator, seed)
                    late = time.monotonic() >= end
                    if late:
                        break
            else:
                resources.enter_context(stack.pop_all())
        if precheck and late:
            witness.update(reason="stage_timeout", dispatch="continue")
            return {"status": "completed", "screening": "INCONCLUSIVE",
                    "dispatch": "continue", "reason": "stage_timeout"}
        witness.update(verdict="PASS", reason="verified", dispatch="continue")
        return {"status": "completed", "passed": True} if precheck else operator
    except IncorrectResult as exc:
        witness.update(verdict="FAIL", reason=str(exc))
        raise
    except Exception as exc:
        witness["reason"] = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
        if precheck and not isinstance(exc, cann.CleanupError):
            return {"status": "inconclusive", "message": witness["reason"]}
        raise
    finally:
        durable_write_json(raw, witness)


def _run_short(attempt, job, output):
    """Only a sealed S2 pass may supply the image for this supervised child."""
    request = json.loads((attempt / "request.json").read_bytes())
    previous = json.loads((attempt / "precheck-operator.json").read_bytes())
    config = request["effective_config"]
    allocation("npu")
    if (job["attempt_id"] != request["attempt_id"] or previous["binding"] != request
            or previous["verdict"] != "PASS" or previous["dispatch"] != "continue"
            or config["lease"] != os.environ.get("INFERRSI_COLD_DEVICE")
            or config["visible_device"] != os.environ["ASCEND_RT_VISIBLE_DEVICES"]):
        raise ValueError("Unverified S3 allocation or precheck")
    if cann.software_versions() != (config["driver"], config["cann"]):
        return {"status": "skipped", "reason": "unverified_software"}
    image = (attempt / "precheck-build.bin").read_bytes()
    expected = (attempt / "precheck-loaded.bin").read_bytes()
    if (not expected or image != (attempt / "hotspot.o").read_bytes()
            or device_code(image, len(expected)) != expected):
        raise ValueError("S3 image does not match the verified build")
    active = output.with_name("device-active")
    active.touch(exist_ok=False)
    with cann.load(image, config) as (version, read, invoke):
        if version != previous["acl_version"] or read() != expected or read() != expected:
            raise ValueError("S3 device or image changed")
        result = _short_measurement((config, invoke, attempt, "short"), job)
    active.unlink()
    return result


if __name__ == "__main__":
    output = Path(os.environ["INFERRSI_RESULT_PATH"])
    try:
        result = _run_short(Path(sys.argv[1]), json.loads(sys.argv[2]), output)
    except (ValueError, CoverageGap, cann.CleanupError):
        sys.exit(78)
    durable_write_json(output, result, exclusive=True)
