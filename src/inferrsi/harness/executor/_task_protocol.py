"""Freeze supplied task resources and run their task-owned evaluation protocol.

Task discovery belongs to the caller. This module accepts a resource directory;
it neither imports Benchmark nor contains model-specific acceptance rules. Protocol
code never runs in this process: each operation runs ``protocol_child.py`` in a
separate isolated interpreter under a deadline, inside its own process group or
Windows Job, and returns one strict JSON envelope (#412 R3).
"""

import json
import math
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

from ..records.artifact_primitives import sha256
from . import local_process, protocol_child
from .launch_records import LaunchRecord

# One protocol operation must finish within this time; the child and every process in
# its group or Job are then stopped and the operation fails with kind "timeout".
PROTOCOL_TIMEOUT_SECONDS = 120.0
# The child writes stdout and stderr to files in a private scratch directory. These two
# limits apply when Harness reads those files, not while the child writes them; the
# deadline above bounds the run. Harness reads at most this many bytes of envelope ...
STDOUT_LIMIT_BYTES = 16 * 1024 * 1024
# ... and copies at most this tail of stderr to its own stderr after every operation.
STDERR_TAIL_BYTES = 4096
# The child entry that every operation runs as a separate script.
CHILD_ENTRY = Path(protocol_child.__file__).resolve()
_RESULT_TYPES = {"validate_arguments": dict, "arguments": list, "assess": dict}


class TaskProtocolError(ValueError):
    """A protocol operation gave no valid result. ``kind`` names the failure class.

    ``type_name`` is the type a caller records for this failure. For
    ``protocol_exception`` the protocol itself raised: ``str()`` is its own message and
    ``type_name`` its own exception type, the record the in-process call left before
    #412 R3. For every other kind ``type_name`` is ``TaskProtocolError`` and ``str()``
    starts with the kind, so transport, identity and result failures stay distinct.
    """

    def __init__(self, kind: str, message: str, *, error_type: str | None = None,
                 cleanup_verified: bool | None = None):
        super().__init__(message if kind == "protocol_exception" else f"{kind}: {message}")
        self.kind = kind
        self.type_name = error_type if kind == "protocol_exception" else type(self).__name__
        # Only the process supervisor (or conclusive refusal to launch) can
        # establish this fact. Unknown cleanup must retain the caller's lease.
        self.cleanup_verified = cleanup_verified


def _tail(path: Path) -> str:
    with path.open("rb") as stream:
        stream.seek(max(0, path.stat().st_size - STDERR_TAIL_BYTES))
        return stream.read().decode("utf-8", "replace")


def _response_problem(response, operation: str) -> str | None:
    if not isinstance(response, dict):
        return "envelope is not an object"
    version = response.get("schema_version")
    if type(version) is not int or version != protocol_child.SCHEMA_VERSION:
        return "envelope schema_version mismatch"
    keys = set(response)
    if keys == {"schema_version", "operation", "result"}:
        if response["operation"] != operation:
            return "envelope answers another operation"
        result = response["result"]
        if not isinstance(result, _RESULT_TYPES[operation]):
            return f"{operation} result must be a {_RESULT_TYPES[operation].__name__}"
        if operation == "arguments" and not all(isinstance(item, str) for item in result):
            return "arguments result must be a list of strings"
        return None
    if keys != {"schema_version", "operation", "error"}:
        return "envelope must hold either result or error"
    error = response["error"]
    if not isinstance(error, dict) or error.get("kind") not in protocol_child.CHILD_ERROR_KINDS:
        return "envelope error has no known kind"
    expected = {"kind", "type", "message"} | (
        {"exit_code"} if error["kind"] == "system_exit" else set())
    if (set(error) != expected or not isinstance(error["type"], str)
            or not isinstance(error["message"], str)
            or (error["kind"] == "system_exit" and type(error["exit_code"]) is not int)):
        return "envelope error object is malformed"
    if response["operation"] != (None if error["kind"] == "request" else operation):
        return "envelope answers another operation"
    return None


def run_task_protocol(
    root: Path, protocol_sha256: str, operation: str, *, deadline=None,
    launch_directory: Path | None = None, protocol_name: str = "optimization.py", **arguments,
):
    """Run a digest-bound operation of the task protocol or its source replay assessor.

    Path arguments must be absolute. The child's stderr tail is copied to this process's
    stderr after every operation. A protocol ``SystemExit`` is raised again with its
    exit code unless the caller journals the operation inside a managed attempt. Managed
    calls and other failures raise ``TaskProtocolError``. Descendants that the
    protocol leaves running are stopped with the child. An optional absolute
    monotonic deadline further bounds the shared protocol timeout.
    """
    if protocol_name != "optimization.py" and not (
            protocol_name == "box_sources.py" and operation == "assess"):
        raise TaskProtocolError("request", "Unsupported task protocol entry")
    path = Path(root).resolve() / protocol_name
    timeout = PROTOCOL_TIMEOUT_SECONDS
    if deadline is not None:
        if type(deadline) not in (int, float) or not math.isfinite(deadline):
            raise TaskProtocolError("request", "deadline must be finite monotonic time")
        timeout = min(timeout, deadline - time.monotonic())
        if timeout <= 0:
            raise TaskProtocolError("timeout", "deadline expired before protocol execution",
                                    cleanup_verified=True)
    if path.is_symlink() or sha256(path) != protocol_sha256:
        raise TaskProtocolError("identity", "protocol bytes differ from the frozen digest")
    request = {"schema_version": protocol_child.SCHEMA_VERSION, "operation": operation,
               "protocol": str(path), "protocol_sha256": protocol_sha256,
               "arguments": {name: str(value) if isinstance(value, Path) else value
                             for name, value in arguments.items()}}
    try:
        protocol_child.check_request(request)
        data = protocol_child.dumps_strict(request)
    except (TypeError, ValueError) as error:
        raise TaskProtocolError("request", str(error)) from error
    with tempfile.TemporaryDirectory(prefix="inferrsi-protocol-") as temporary:
        work = Path(temporary)
        (work / "request.json").write_bytes(data)
        argv = [sys.executable, "-I", "-B", str(CHILD_ENTRY), str(work / "request.json")]
        options = {}
        if launch_directory is not None:
            stage = "box-sources" if protocol_name == "box_sources.py" else operation
            options["launch"] = LaunchRecord.numbered(launch_directory, f"protocol-{stage}", argv)
        # The scratch directory is the working directory, so a stray relative write
        # cannot land among the frozen resources.
        record = local_process._supervise(
            argv, work, dict(os.environ), work / "stdout", work / "stderr",
            min(time.monotonic() + timeout, deadline) if deadline is not None
            else time.monotonic() + timeout, **options)
        stderr = _tail(work / "stderr") if (work / "stderr").is_file() else ""
        # Diagnostics contract: after every operation, whatever its result, the last
        # STDERR_TAIL_BYTES of the child's stderr (protocol prints included) are copied to
        # this process's stderr. The scratch directory with the full logs is then deleted.
        sys.stderr.write(stderr)
        sys.stderr.flush()
        if record["status"] == "cancelled" and record["cancellation_source"] == (
                "keyboard_interrupt"):
            raise KeyboardInterrupt
        if record["status"] == "timeout":
            raise TaskProtocolError(
                "timeout", f"{operation} exceeded {timeout:g} s; {stderr}",
                cleanup_verified=record["domain_empty"] if record["pid"] is not None else True)
        if record["status"] not in ("completed", "failed"):
            raise TaskProtocolError("launch", f"{record['status']}: {record['error']}")
        if record["returncode"] != 0:
            raise TaskProtocolError(
                "exit_status", f"child exited with {record['returncode']}; {stderr}")
        if record["domain_empty"] is not True:
            raise TaskProtocolError("cleanup", "the protocol left a live process behind")
        if (work / "stdout").stat().st_size > STDOUT_LIMIT_BYTES:
            raise TaskProtocolError("output_limit", f"envelope exceeds {STDOUT_LIMIT_BYTES} bytes")
        raw = (work / "stdout").read_bytes()
    try:
        response = protocol_child.loads_strict(raw)
    except (UnicodeDecodeError, ValueError, RecursionError) as error:
        raise TaskProtocolError("malformed_response", str(error)) from error
    problem = _response_problem(response, operation)
    if problem is not None:
        raise TaskProtocolError("invalid_response", problem)
    if "result" in response:
        return response["result"]
    error = response["error"]
    if error["kind"] == "system_exit":
        if launch_directory is not None:
            raise TaskProtocolError(
                "protocol_exception", f"exit code {error['exit_code']}", error_type="SystemExit"
            )
        raise SystemExit(error["exit_code"])
    if error["kind"] == "protocol_exception":
        raise TaskProtocolError("protocol_exception", error["message"], error_type=error["type"])
    raise TaskProtocolError(error["kind"], f"{error['type']}: {error['message']}")


def resolve_round_execution(manifest, *, box=None, async_overlap=None, box_zygote=None,
                            settings=None, local_target=False):
    """Resolve one task at a time. Undeclared legacy tasks keep their old plan."""
    policy = manifest.get("round_execution")
    if box not in (None, "auto", "on", "off") or async_overlap not in (None, "on", "off"):
        raise ValueError("Invalid benchmark execution override")
    if box_zygote not in (None, "auto", "on", "off"):
        raise ValueError("Invalid benchmark Zygote override")
    if policy is None:
        if box not in (None, "off") or async_overlap == "on" or box_zygote == "on":
            raise ValueError("Task has not declared a round execution adapter")
        return {}
    if (not isinstance(policy, dict) or set(policy) != {"adapter", "box", "async_overlap"}
            or policy["adapter"] not in ("ascend_ttft", "python_worker", "python_sources")
            or policy["box"] not in ("auto", "on", "off")
            or type(policy["async_overlap"]) is not bool):
        raise ValueError("Invalid task round_execution declaration")
    overlap = policy["async_overlap"] if async_overlap is None else async_overlap == "on"
    resolved = {"adapter": policy["adapter"], "box": box or policy["box"],
                "async_overlap": overlap}
    if box_zygote == "on" and (resolved["box"] == "off" or policy["adapter"] != "ascend_ttft"):
        raise ValueError("Required Box Zygote needs an enabled Ascend serving adapter")
    if box_zygote is not None:
        resolved["box_zygote"] = box_zygote
    if policy["adapter"] == "ascend_ttft" and resolved["box"] != "off":
        reason = (settings or {}).get("box_ineligible_reason")
        if local_target and not reason:
            from .device_lease import resolve_box_lease_dir

            if os.name != "posix" or not os.getenv("INFERRSI_BOX_LEASE_DIR"):
                reason = "no_managed_resident_device_lease"
            else:
                resolve_box_lease_dir()
        if reason:
            if resolved["box"] == "on" or box_zygote == "on":
                raise ValueError(f"Required Box profile unavailable: {reason}")
            resolved["ineligible_reason"] = reason
    elif (local_target and policy["adapter"] != "ascend_ttft"
          and resolved["box"] != "off" and os.name != "posix"):
        if resolved["box"] == "on":
            raise ValueError("Required Box source worker needs a private Unix socket")
        resolved["ineligible_reason"] = "unsupported_source_worker_platform"
    return {"round_execution": resolved}


def prepare_task_protocol(
    source: Path, destination: Path, arguments: list[str], *,
    shared_resources: tuple[Path, ...] = (),
) -> dict:
    """Validate task arguments and freeze the resources used by subsequent operations."""
    path = source / "optimization.py"
    if not path.is_file():
        raise ValueError("This task has no iterative evaluation protocol")
    digest = sha256(path)
    settings = run_task_protocol(source, digest, "validate_arguments", arguments=arguments)
    if any(path.is_symlink() for path in source.rglob("*")):
        raise ValueError("Task resources must be regular files")
    shutil.copytree(source, destination, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    # Apps supplies shared dependencies. Keep them inside the same frozen manifest
    # as task-owned files without allowing either source to shadow the other.
    for resource in shared_resources:
        if resource.is_symlink() or not resource.is_file():
            raise ValueError("Shared task resources must be regular files")
        target = destination / resource.name
        if target.exists():
            raise ValueError(f"Duplicate task resource: {resource.name}")
        shutil.copyfile(resource, target)
    frozen = {path.relative_to(destination).as_posix(): sha256(path)
              for path in destination.rglob("*") if path.is_file()}
    # The validated bytes are the frozen bytes that every later operation must match.
    if frozen["optimization.py"] != digest:
        raise ValueError("The task protocol changed while its resources were frozen")
    return {"evaluation_settings": settings, "frozen_files": frozen}


def assess_packaged_task(root, directory, plan, execution):
    """Invoke the assessor from the task resources originally supplied by Apps."""
    policy = plan.get("round_execution", {})
    boxed = policy.get("box", "off") != "off"
    proof = directory / "box-execution.json"
    transaction_files = {}
    if boxed and proof.is_file():
        if proof.is_symlink() or proof.stat().st_size > STDOUT_LIMIT_BYTES:
            raise ValueError("Unsafe packaged Box receipt")
        receipt = json.loads(proof.read_bytes())
        if (receipt.get("version") != 1
                or receipt.get("adapter") != policy["adapter"]
                or receipt.get("policy") != policy
                or receipt.get("attempt_id") != directory.name.removeprefix("attempt-")
                or receipt.get("candidate_sha256") != sha256(directory / "candidate.py")
                or receipt.get("cleanup_verified") is not True
                or (directory.parent == root / "final")
                != (receipt["mode"] == "independent_final")):
            raise ValueError("Box receipt does not prove the submitted attempt and cleanup")
        if policy["adapter"] == "ascend_ttft":
            from .serving.packaged import verify_transactions

            transaction_files = verify_transactions(root, directory, receipt)
        elif receipt["mode"] != "independent_final":
            from .serving.packaged_python import verify_preparation

            transaction_files = verify_preparation(root, directory, receipt, plan)
        execution = {**execution, "box_execution": receipt}
    elif boxed and execution.get("returncode") == 0:
        raise ValueError("Missing packaged Box execution receipt")
    result = run_task_protocol(
        root / "frozen", plan["frozen_files"]["optimization.py"], "assess",
        launch_directory=directory, directory=directory,
        settings=plan["evaluation_settings"], execution=execution,
    )
    if boxed and proof.is_file():
        result.setdefault("evidence_files", {}).update({proof.name: sha256(proof),
                                                        **transaction_files})
        result["box_mode"] = receipt["mode"]
        result["box_execution"] = _execution_summary(receipt)
    return result


def _execution_summary(proof):
    """Keep launch scope and fallbacks visible without exposing the worker's private files."""
    info = {"mode": proof["mode"], "scope": proof.get("scope", "inference_service"),
            "cleanup_verified": proof["cleanup_verified"]}
    if proof["mode"] == "independent_final":
        info["scope"] = "cold_final"
    if reason := proof.get("reason"):
        info["reason"] = reason
    if "worker_reused" in proof:
        info["worker_reused"] = proof["worker_reused"]
    if proof.get("routes"):
        info["routes"] = []
        for route in proof["routes"]:
            launch = route.get("launch_route") or {}
            zygote = route.get("zygote") or {}
            row = {
                "requested": route["requested"], "mode": route.get("mode"),
                "resident_reused": route["resident_reused"],
                "zygote_route": launch.get("mode"), "zygote_reason": launch.get("reason"),
                "zygote_reused": zygote.get("reused"), "generation": zygote.get("generation"),
                "reason": route.get("reason"), "disposition": route["disposition"],
                "window": {name: route[name] for name in (
                    "started_at", "ready_at", "measured_at", "ended_at",
                ) if name in route},
            }
            info["routes"].append(row)
    return info
