"""Reconstruct cold operator identity from private per-attempt evidence."""

import struct

from ..records import service_io
from . import _operator_diff as diff


def device_code(image, size):
    """Identify the entire loadable payload of a self-contained Ascend ELF64 object."""
    if size == len(image) and size:
        return image
    if (len(image) < 64 or image[:7] != b"\x7fELF\x02\x01\x01"
            or struct.unpack_from("<HH", image, 16) != (1, 0x1029)):
        raise ValueError("Incomplete device image")
    table, = struct.unpack_from("<Q", image, 40)
    stride, count = struct.unpack_from("<HH", image, 58)
    if table < 64 or stride != 64 or table + stride * count > len(image):
        raise ValueError("Invalid section table")
    code = None
    for index in range(count):
        kind, flags, _, offset, length = struct.unpack_from(
            "<IQQQQ", image, table + index * stride + 4,
        )
        if kind in (4, 9):
            raise ValueError("Relocated kernel")
        if flags & 2:
            if (code is not None or kind != 1 or flags != 6 or not size or length != size
                    or offset < 64 or offset + length > table):
                raise ValueError("Ambiguous device payload")
            code = image[offset:offset + length]
    if code is None:
        raise ValueError("Missing device payload")
    return code


def _bytes(directory, name):
    path = service_io.safe_path(directory, name)
    if not path.is_file() or path.stat().st_nlink != 1:
        raise ValueError("Missing or aliased operator artifact")
    return path.read_bytes()


def _load(directory, stage, binding, pid, image):
    doc = service_io.read(service_io.safe_path(directory, f"{stage}-operator.json"))
    loaded = _bytes(directory, f"{stage}-loaded.bin")
    if (doc["binding"] != binding or doc["pid"] != pid or type(pid) is not int or pid <= 0
            or doc["build_bytes"] != len(image) or doc["loaded_bytes"] != len(loaded)
            or not loaded or doc["confirmed_code"] != loaded.hex()
            or not isinstance(doc["acl_version"], list) or len(doc["acl_version"]) != 3
            or not all(type(n) is int for n in doc["acl_version"])):
        raise ValueError("Unverified operator readback")
    return doc, loaded


def verify_protocol(settings):
    """Keep single-capture and paired evidence bound to their frozen protocol versions."""
    config = settings["conditions"]["effective_config"]
    protocol = settings["protocol_id"]
    if not ((protocol == "ascend-hotspot-cold-v1" and "output_initialization" not in config)
            or (protocol == "ascend-hotspot-cold-v2"
                and config.get("output_initialization") == "aa55")):
        raise ValueError("Inconsistent output initialization protocol")


def _replay(directory, config, seed, phase):
    diff.validate_config(config)
    return _replay_seed(directory, config, seed, phase)


def _replay_seed(directory, config, seed, phase):
    def capture(stage):
        if not diff.paired_outputs(config) and service_io.safe_path(
            directory, f"{stage}-{seed}-repeat.bin",
        ).exists():
            raise ValueError("Unexpected repeated operator capture")

        def load(initial, suffix):
            data = _bytes(directory, f"{stage}-{seed}{suffix}.bin")
            return list(diff.readback(initial, data))
        return load

    inputs = diff.probe_inputs(config, seed)
    expected = diff.check_probe(config, seed, capture("reference"), inputs=inputs)
    if phase:
        timed = phase == "service" and seed != diff.SEEDS[-1]
        if timed and service_io.safe_path(directory, f"{phase}-{seed}-repeat.bin").exists():
            raise ValueError("Unexpected repeated measurement")
        try:
            diff.check_probe(config, seed, capture(phase), expected, timed=timed, inputs=inputs)
        except diff.IncorrectResult as exc:
            return str(exc)
    return None


def verify_quality(directory, config, receipt):
    failure = _replay(directory, config, diff.SEEDS[-1], "service")
    if (failure != receipt.get("message")
            or bool(failure) != (receipt.get("status") == "candidate_failure")):
        raise ValueError("Unverified operator quality")


def verify_probes(directory, config, execution, receipt, sampling, *, failed):
    """Reconcile the ordered sampling prefix and the failure-only service capture."""
    stages = [s["id"] for s in execution["steps"] if s["id"] in (
        "precheck", "service", "ready", "quality", "stop"
    ) or s["id"].startswith(("warmup-", "measure-"))]
    names = [f"warmup-{i + 1:03d}" for i in range(sampling["warmups"])]
    names.extend(f"measure-{i + 1:03d}" for i in range(sampling["repetitions"]))
    if failed:
        names = names[:sum(s.startswith(("warmup-", "measure-")) for s in stages)]
    capture = service_io.safe_path(directory, f"service-{diff.SEEDS[0]}.bin")
    if (not names or stages != ["precheck", "service", "ready", *names, "quality", "stop"]
            or capture.exists() is not failed
            or service_io.safe_path(directory, f"service-{diff.SEEDS[0]}-repeat.bin").exists()):
        raise ValueError("Unverified operator execution")
    if not failed:
        return
    if (execution["measurements"] is not None or execution["quality_score"] is not None
            or any(s["status"] != "skipped" for s in execution["steps"]
                   if s["id"] in ("quality", "profile"))):
        raise ValueError("Continued after a confirmed mismatch")
    for name in names:
        doc = receipt(name)
        if name != names[-1] and doc["status"] != "completed":
            raise ValueError("Unverified operator receipt")
    reason = _replay(directory, config, diff.SEEDS[0], "service")
    if not reason or doc["status"] != "candidate_failure" or doc["message"] != reason:
        raise ValueError("Unverified operator failure")


def verify_stage(directory, execution, name, receipt):
    """Require a single clean client execution for each retained operator result."""
    step, = (s for s in execution["steps"] if s["id"] == name)
    process = service_io.read(service_io.safe_path(directory, f"execution/{name}/execution.json"))
    if (execution["cleanup_verified"] is not True or process["status"] != "completed"
            or execution.get("client_cleanup_verified", True) is not True
            or type(process["pid"]) is not int or process["pid"] <= 0
            or process.get("termination_requested", False) is not False
            or type(process["returncode"]) is not int
            or process["returncode"] != 0 or process["process_exited"] is not True
            or process["cleanup_verified"] is not True or step["execution_status"] != "completed"
            or any(step.get(k) != v for k, v in process.items()) or step["result"] != receipt):
        raise ValueError("Unverified operator stage")
    return step


def verify_precheck(directory, execution, receipt, protocol):
    step = verify_stage(directory, execution, "precheck", receipt)
    image = _bytes(directory, "hotspot.o")
    if (not image or image != _bytes(directory, "precheck-build.bin")
            or _bytes(directory, "built-source.cpp") != _bytes(directory, "candidate/hotspot.cpp")):
        raise ValueError("Unverified operator build")
    doc, code = _load(directory, "precheck", execution["binding"], step["pid"], image)
    if code != device_code(image, len(code)):
        raise ValueError("Precheck did not load this build")
    original = _bytes(directory, "reference.o")
    reference, loaded = _load(directory, "reference", execution["binding"], step["pid"], original)
    if (original != _bytes(directory, "reference-build.bin")
            or loaded != device_code(original, len(loaded))
            or _bytes(directory, "reference-source.cpp") != _bytes(protocol, "reference.cpp")
            or reference["acl_version"] != doc["acl_version"]
            or doc["last_seed"] not in diff.SEEDS[:-1]):
        raise ValueError("Unverified original implementation")
    failure = None
    config = execution["binding"]["effective_config"]
    diff.validate_config(config)
    for seed in diff.SEEDS:
        phase = "precheck" if seed <= doc["last_seed"] else None
        reason = _replay_seed(directory, config, seed, phase)
        if reason:
            if seed != doc["last_seed"]:
                raise ValueError("Continued after a confirmed mismatch")
            failure = reason
    if receipt.get("passed") is False:
        valid = (failure and doc["verdict"] == "FAIL" and doc["dispatch"] == "stop"
                 and doc["reason"] == failure and all(
                     s is step or s["status"] == "skipped" for s in execution["steps"]
                 ))
    elif receipt.get("passed") is True:
        valid = (not failure and doc["last_seed"] == diff.SEEDS[-2]
                 and (doc["verdict"], doc["dispatch"], doc["reason"]) ==
                 ("PASS", "continue", "verified"))
    else:
        valid = (not failure and doc["verdict"] == receipt["screening"] == "INCONCLUSIVE"
                 and doc["dispatch"] == receipt["dispatch"] == "continue"
                 and doc["reason"] == receipt["reason"] == "stage_timeout")
    if not valid or receipt["status"] != "completed":
        raise ValueError("Inconsistent precheck decision")
    return image, code, doc


def verify_service(directory, execution, ready, precheck, stop, owner):
    image, expected, previous = precheck
    launch, = (s for s in execution["steps"] if s["id"] == "service")
    if (launch["status"] != "completed" or type(owner["returncode"]) is not int
            or launch["returncode"] != owner["returncode"]
            or owner["domain_empty"] is not True
            or execution["external_cleanup_verified"] is not True
            or stop["status"] != "completed" or stop["cleanup_complete"] is not True):
        raise ValueError("Unverified operator service cleanup")
    doc, code = _load(directory, "service", execution["binding"], launch["pid"], image)
    matches = code == expected
    state = (("PASS", "continue", "verified") if matches else
             ("FAIL", "stop", "Cold service loaded different device code"))
    if (doc["pid"] == previous["pid"] or doc["pid"] != ready["owner_pid"]
            or doc["acl_version"] != previous["acl_version"] or len(code) != len(expected)
            or ready["operator_match"] is not matches
            or (doc["verdict"], doc["dispatch"], doc["reason"]) != state):
        raise ValueError("Inconsistent cold service load")
