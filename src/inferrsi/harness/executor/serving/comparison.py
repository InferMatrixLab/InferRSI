"""Execute a frozen single-device A/B/B/A comparison."""

from __future__ import annotations

import json
import os
import subprocess
import time
import uuid
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ...evaluator import mixed_task
from ...evaluator.service import (
    aggregate_service_measurements,
    service_quality_passed,
    service_quality_score,
    service_ready,
)
from ...records import service_io
from ...records.artifact_primitives import digest, sha256
from ...records.atomic_json import durable_write_json, sync_directory
from .. import runtime_environment
from ..local_process import supervised_service
from ..trials.external import execute_trial
from ._plan import retain_service_revision

# Execution order is fixed by the already-frozen comparison plan.
COMPARISON_SLOTS = ("A1", "B1", "B2", "A2")
REQUEST_PATH = "INFERRSI_COMPARISON_REQUEST"


class ComparisonError(ValueError):
    """The comparison lacks compatible execution evidence."""


def _write_receipt(path: Path, receipt: Mapping[str, Any]) -> None:
    durable_write_json(path, dict(receipt))


def read_document(path: Path) -> dict:
    """Read a bounded JSON object, including the digests used for comparison evidence."""
    if path.is_symlink() or not path.is_file() or path.stat().st_size > service_io.JSON_SIZE_LIMIT:
        raise ComparisonError(f"Missing, symbolic or oversized JSON: {path.name}")
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(document, dict):
            digest(document)
            return document
    except (ValueError, RecursionError) as error:
        raise ComparisonError(f"Invalid JSON: {path.name}") from error
    raise ComparisonError(f"Expected a JSON object: {path.name}")


def observation_time(value: str) -> datetime:
    try:
        if value.endswith("Z"):
            value = value[:-1] + "+00:00"
        parsed = datetime.fromisoformat(value)
        if parsed.utcoffset() is not None:
            return parsed
    except (AttributeError, ValueError):
        pass
    raise ComparisonError("Expected a timestamp with a UTC offset")


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ComparisonError(message)


def _command(value) -> bool:
    return isinstance(value, list) and bool(value) and all(
        isinstance(arg, str) and arg for arg in value
    )


def validate_comparison_plan(plan: dict) -> None:
    """Validate an explicit fixture/plan without deciding admission for new sessions."""
    try:
        digest(plan)
        _require(plan["mode"] in ("hot", "cold"), "Expected a frozen hot or cold mode")
        _require(isinstance(plan["device_id"], str) and bool(plan["device_id"]), "Missing device")
        _require(Path(plan["cwd"]).is_absolute() and _command(plan["adapter"]), "Invalid adapter")
        for key in ("run_seconds", "stage_seconds"):
            _require(service_io.positive_number(plan[key]), f"Invalid {key}")
        _require(
            type(plan["warmup_requests"]) is int and plan["warmup_requests"] > 0,
            "Expected a positive frozen warmup count",
        )
        _require(
            isinstance(plan["workload"], dict) and bool(plan["workload"]),
            "Missing frozen workload and measurement conditions",
        )
        checks = plan["reset_checks"]
        _require(
            _command(checks) or (plan["mode"] == "cold" and checks == []),
            "Missing frozen cache reset checks",
        )
        _require(set(plan["variants"]) == {"A", "B"}, "Expected frozen A and B variants")
        for variant in plan["variants"].values():
            _require(Path(variant["repo"]).is_absolute(), "Expected an absolute revision source")
            _require(isinstance(variant["config"], dict), "Missing effective service config")
            _require(_command(variant["launch"]), "Invalid service launch command")
        settings = plan["evaluation_settings"]
        _require(
            bool(settings["scenarios"] and settings["objectives"] and settings["quality"]),
            "Missing frozen scenarios, metrics or quality gate",
        )
        _require(
            not mixed_task.uses_kl_fallback(settings),
            "A single comparison sample cannot supply a mixed KL review window",
        )
    except (AttributeError, KeyError, TypeError) as error:
        raise ComparisonError("Incomplete frozen comparison plan") from error


def _identity(owner: dict) -> dict:
    return {key: owner[key] for key in ("pid", "process_group_id", "started_at")}


class _Comparison:
    def __init__(self, root, plan, attempt_id, deadline, cancellation):
        self.root = root
        self.plan = plan
        self.deadline = deadline
        self.cancellation = cancellation
        self.binding = {
            "attempt_id": attempt_id,
            "device_id": plan["device_id"],
            "mode": plan["mode"],
            "plan_sha256": digest(plan),
            "workload_sha256": digest(plan["workload"]),
        }
        self.progress = {
            **self.binding, "services": [], "samples": [], "unconfirmed_adapters": [],
        }
        self.directory = root / "execution"
        self.directory.mkdir()
        self.save_progress()
        sync_directory(root)

    def save_progress(self):
        _write_receipt(self.directory / "progress.json", self.progress)

    def check_interruption(self):
        if self.cancellation is not None and self.cancellation.is_set():
            raise InterruptedError("Comparison interrupted")
        if time.monotonic() >= self.deadline:
            raise ComparisonError("Comparison time budget expired")

    def stage(self, name, directory, binding, *, cleanup=False, **context):
        if not cleanup:
            self.check_interruption()
        directory.parent.mkdir(parents=True, exist_ok=True)
        request = directory.parent / f"{name}.request.json"
        _write_receipt(request, {
            "stage": name,
            "binding": binding,
            "workload": self.plan["workload"],
            "evaluation_settings": self.plan["evaluation_settings"],
            "warmup_requests": self.plan["warmup_requests"],
            "reset_checks": self.plan["reset_checks"],
            **context,
        })
        record_path = directory / "execution.json"
        relative = record_path.relative_to(self.root).as_posix()
        self.progress["unconfirmed_adapters"].append(relative)
        self.save_progress()
        deadline = time.monotonic() + self.plan["stage_seconds"]
        execution = execute_trial(
            tuple(self.plan["adapter"]), Path(self.plan["cwd"]), directory,
            deadline if cleanup else min(deadline, self.deadline), None,
            environment={**runtime_environment(), REQUEST_PATH: str(request)},
            include_cleanup=True,
        )
        _write_receipt(record_path, execution)
        if execution.get("cleanup_verified") is True:
            self.progress["unconfirmed_adapters"].remove(relative)
            self.save_progress()
        _require(
            execution["status"] == "completed" and execution.get("cleanup_verified") is True,
            f"{name}: adapter failed or its process domain is not empty",
        )
        relative_result = Path(execution["result_path"]).relative_to(self.root).as_posix()
        path = service_io.safe_path(self.root, relative_result)
        result = read_document(path)
        _require(digest(result.get("binding")) == digest(binding), f"{name}: binding mismatch")
        with path.open("r+b") as raw:
            os.fsync(raw.fileno())
        for parent in path.parents:
            sync_directory(parent)
            if parent == self.directory:
                break
        return path, result, execution

    def sample(self, directory, process, binding, slot, *, reuse):
        self.check_interruption()
        _require(process.poll() is None, "Service exited before sampling")
        sample = {**binding, "slot": slot, "sample_id": uuid.uuid4().hex}
        if reuse:
            _, reset, _ = self.stage("reset", directory / "reset", sample)
            checks = reset.get("checks")
            _require(
                type(reset.get("queued")) is int and reset["queued"] == 0
                and type(reset.get("in_flight")) is int and reset["in_flight"] == 0
                and isinstance(checks, dict)
                and all(checks.get(key) is True for key in self.plan["reset_checks"]),
                "Reset did not establish the frozen cache and queue conditions",
            )
        _, warmup, _ = self.stage("warmup", directory / "warmup", sample)
        _require(
            type(warmup.get("completed_requests")) is int
            and warmup["completed_requests"] == self.plan["warmup_requests"],
            "Warmup did not satisfy frozen conditions",
        )
        _require(process.poll() is None, "Service exited before measurement")
        path, result, execution = self.stage("measure", directory / "measure", sample)
        _require(process.poll() is None, "Service exited during measurement")
        started_at = observation_time(result.get("started_at"))
        ended_at = observation_time(result.get("ended_at"))
        _require(
            observation_time(execution["process_started_at"]) <= started_at <= ended_at
            <= observation_time(execution["process_ended_at"]),
            "Measurement timestamps are outside the measurement window",
        )
        settings = self.plan["evaluation_settings"]
        # Validate each independent sample with the existing serving metric and quality rules.
        # This lifecycle comparison does not estimate a performance improvement.
        measurement = aggregate_service_measurements(
            {**settings, "sampling": {"sample": {"repetitions": 1}}}, [result], "sample",
        )
        quality = service_quality_score(settings, result["quality"])
        self.progress["samples"].append({
            **sample,
            "raw": path.relative_to(self.root).as_posix(),
            "raw_sha256": sha256(path),
            "metrics": measurement["values"],
            "quality_passed": service_quality_passed(
                settings, quality, self.plan.get("quality_reference")
            ),
        })
        self.save_progress()

    def serve(self, revision_root, variant, slots):
        self.check_interruption()
        service_id = uuid.uuid4().hex
        binding = {
            **self.binding,
            "service_id": service_id,
            "revision": variant["revision"],
            "effective_config": variant["config"],
        }
        directory = self.directory / service_id
        directory.mkdir()
        request = directory / "launch.json"
        _write_receipt(request, {"stage": "launch", "binding": binding})
        owner_path = directory / "service" / "owner.json"
        launch = {
            "service_id": service_id,
            "owner": owner_path.relative_to(self.root).as_posix(),
            "cleaned": False,
        }
        self.progress["services"].append(launch)
        self.save_progress()
        try:
            with supervised_service(
                variant["launch"], revision_root,
                {**runtime_environment(), REQUEST_PATH: str(request)},
                owner_path.parent, binding,
            ) as (process, owner):
                _write_receipt(owner_path, owner)
                sync_directory(directory)
                binding = {**binding, **_identity(owner)}
                try:
                    _, ready, _ = self.stage("ready", directory / "ready", binding)
                    _require(
                        process.poll() is None
                        and service_ready(ready, revision=variant["revision"], pid=process.pid),
                        "Backend did not prove readiness of the retained revision and instance",
                    )
                    for index, slot in enumerate(slots):
                        self.sample(directory / slot, process, binding, slot, reuse=index > 0)
                        self.check_interruption()
                except (KeyboardInterrupt, InterruptedError):
                    self.progress["interrupted_at"] = datetime.now(timezone.utc).isoformat()
                    self.save_progress()
                    raise
                finally:
                    self.stage("stop", directory / "stop", binding, cleanup=True)
        finally:
            if owner_path.is_file():
                owner = read_document(owner_path)
                _write_receipt(owner_path, owner)
                if owner.get("domain_empty") is True:
                    _, cleanup, _ = self.stage(
                        "cleanup", directory / "cleanup", binding, cleanup=True,
                    )
                    launch["cleaned"] = cleanup.get("device_empty") is True
                    self.save_progress()
        _require(
            launch["cleaned"] and not self.progress["unconfirmed_adapters"],
            "Device or process domain cleanup is unconfirmed",
        )

    def run(self):
        _, preflight, _ = self.stage("preflight", self.directory / "preflight", self.binding)
        _require(
            preflight.get("exclusive") is True and preflight.get("device_empty") is True,
            "The device must be exclusive and empty before the comparison",
        )
        revision_roots = {}
        for name, variant in self.plan["variants"].items():
            destination = self.directory / name
            retain_service_revision(
                Path(variant["repo"]), destination, variant.get("include"),
                variant["revision"], deadline=self.deadline,
            )
            revision_roots[name] = destination
        slots = ((slot,) for slot in COMPARISON_SLOTS)
        if self.plan["mode"] == "hot":
            slots = (("A1",), ("B1", "B2"), ("A2",))
        for group in slots:
            name = group[0][0]
            self.serve(revision_roots[name], self.plan["variants"][name], group)
        return self.progress


def execute_service_comparison(
    root, plan, attempt_id, *, deadline, cancellation=None, before_dispatch=None,
) -> dict:
    """Produce receipts under an attempt already admitted by Manager.

    The launch and adapter commands receive a JSON request via INFERRSI_COMPARISON_REQUEST.
    The adapter writes each stage's result to INFERRSI_RESULT_PATH and echoes its binding.
    The retained requests and results associate the workload and samples with OS ownership.
    """
    try:
        comparison = _Comparison(root, plan, attempt_id, deadline, cancellation)
        # Empty progress is durable. No adapter or service can start before
        # Manager has committed its permission to dispatch.
        if before_dispatch is not None:
            before_dispatch()
        return comparison.run()
    except (KeyError, TypeError, subprocess.SubprocessError) as error:
        raise ComparisonError(f"Incomplete comparison evidence: {error}") from error
