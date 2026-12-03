"""Own one leased service for a sequence of diagnostic Box activations."""

from __future__ import annotations

import os
import socket
import subprocess
import time
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from inferrsi.box.control import Box
from inferrsi.box.patch import PatchSpec
from inferrsi.box.protocol import BoxError, Identity, decode, encode, source_hash
from inferrsi.box.serving import exchange

from ... import evaluator
from ...records import service_io
from ...records.atomic_json import atomic_write_json
from ..candidates import members
from ..device_lease import DeviceLease, LeaseError
from ..local_process import supervised_service


class BoxSearchError(RuntimeError):
    """A managed search boundary could not be verified."""


@dataclass(frozen=True)
class BoxSearchProfile:
    """An explicitly enrolled runtime profile supplied by the application.

    Enrollment identifies independent qualification for the exact conditions.
    A session records its registration digest and cannot enroll a profile itself.
    """

    id: str
    qualification: str
    device: str
    conditions_digest: str
    protocol_digest: str
    module: str
    module_path: str
    targets: tuple[str, ...]
    workload: str
    workload_input: object
    reset_items: tuple[str, ...]
    warmup_requests: int
    participant: str

    @property
    def registration(self):
        return "sha256:" + source_hash(encode(asdict(self)).decode("ascii"))

    def supports(self, root, plan, parent, candidates):
        settings = plan["evaluation_settings"]
        protocol = service_io.safe_path(root, parent["protocol_path"])
        configuration = (
            service_io.safe_path(root, parent["stage_protocol"])
            if "stage_protocol" in parent else None
        )
        return (
            os.name == "posix"
            and hasattr(socket, "AF_UNIX")
            and bool(self.qualification)
            and settings.get("box_search_profile") == self.registration
            and (plan.get("comparison") or {}).get("protocol") == "reference_then_candidate"
            and plan.get("service_lifetime") == {"scope": "attempt"}
            and "reference_path" not in settings["quality"]
            and self.conditions_digest == conditions_digest(parent["conditions"])
            and all(
                job["conditions"] == parent["conditions"]
                and job["protocol_path"] == parent["protocol_path"] for job in candidates
            )
            and self.protocol_digest == protocol_digest(
                protocol, settings, python=plan["python"], prefix=plan["evaluation_prefix"],
                configuration=configuration,
            )
        )


def conditions_digest(conditions):
    return "sha256:" + source_hash(encode(conditions).decode("ascii"))


def protocol_digest(protocol, settings, *, python, prefix, configuration=None):
    """Bind enrollment to the actual retained launcher and evaluation scripts."""
    # The active configuration is already bound through its parsed settings below.
    # A later stage can name its own enrollment in that JSON without hashing its own digest.
    config_file = (
        configuration.relative_to(protocol).as_posix()
        if configuration is not None and configuration.is_relative_to(protocol) else None
    )
    document = {
        "configuration": config_file,
        "files": {
            name: [sha256(path.read_bytes()).hexdigest(), path.stat().st_mode & 0o111]
            for name, path in members(protocol).items() if name != config_file
        },
        "settings": {key: value for key, value in settings.items() if key != "box_search_profile"},
        "python": python,
        "launcher_prefix": prefix,
    }
    return "sha256:" + source_hash(encode(document).decode("ascii"))


def _complete_delta(parent, candidate, module_path, deadline):
    """Bind every changed Git path before a worker can receive candidate code."""
    remaining = deadline - time.time()
    if remaining <= 0:
        raise BoxSearchError("search deadline expired during candidate admission")
    try:
        raw = subprocess.check_output(
            ["git", "--no-replace-objects", "-C", candidate["source_repo"], "diff", "--raw", "-z",
             "--no-renames", "--no-ext-diff", parent["revision"], candidate["revision"], "--"],
            stderr=subprocess.DEVNULL, timeout=remaining,
        )
    except subprocess.CalledProcessError:
        return False
    except subprocess.TimeoutExpired as error:
        raise BoxSearchError("search deadline expired during candidate admission") from error
    delta = raw.split(b"\0")
    if len(delta) != 3 or delta[1:] != [os.fsencode(module_path), b""]:
        return False
    old_mode, new_mode, _, _, status = delta[0].split()
    return old_mode == b":" + new_mode and new_mode in (b"100644", b"100755") and status == b"M"


class _AttachedLab:
    """Box control attached to the process launched by the Executor."""

    def __init__(self, owner):
        self.owner = owner
        self.reset_items = owner.profile.reset_items

    def start(self, deadline):
        saw_socket = False
        last_refused = None
        while time.monotonic() < min(deadline, self.owner.end):
            self.owner.require_owner()
            if self.owner.socket.is_socket():
                saw_socket = True
                try:
                    startup = self.owner.control({"action": "startup"}, deadline)
                except BoxSearchError as error:
                    # bind() exposes the Unix socket path before listen() activates it.
                    if isinstance(error.__cause__, ConnectionRefusedError):
                        last_refused = error.__cause__
                        time.sleep(0.01)
                        continue
                    raise
                if startup != {"pid": self.owner.process.pid, **self.owner.provenance(
                    self.owner.loaded_revision, self.owner.parent_hash, self.owner.start_identity
                )}:
                    raise BoxSearchError("Box readiness did not bind the loaded parent and owner")
                return self.owner.start_identity
            time.sleep(0.01)
        if last_refused is not None:
            raise TimeoutError(
                "Box service startup deadline expired (socket refused connections)"
            ) from last_refused
        detail = "socket never appeared" if not saw_socket else "socket not ready"
        raise TimeoutError(f"Box service startup deadline expired ({detail})")

    def exchange(self, data, deadline, cancellation):
        return encode(self.owner.control(
            {"action": "transaction", "command": decode(data)}, deadline,
        ))

    def cleanup(self, deadline):
        return self.owner.close()


class ManagedBoxSearch:
    def __init__(self, directory, profile, settings, cancellation):
        self.directory = directory
        self.profile = profile
        self.settings = settings
        self.cancellation = cancellation
        self.service_id = uuid4().hex
        self.start_identity = Identity(
            uuid4().hex, uuid4().hex, profile.participant, 0, uuid4().hex
        )
        self.service_receipt = directory / "service-endpoint.json"
        self._timeout = settings["sampling"]["stage_timeout_seconds"]
        self._scratch = TemporaryDirectory(prefix="bx-search-")
        self.socket = Path(self._scratch.name) / "box.sock"
        self.bootstrap = self.socket.with_suffix(".json")
        self._domain = self.process = self.owner = self.box = None
        self._sealed = False
        self._launch_unconfirmed = False
        self.cleanup_verified = None
        self.cleanup_error = None
        self.client_cleanup_verified = True
        self.end = self._close_external = self._parent_source = None
        self.loaded_root = self.loaded_revision = self.parent_hash = None
        self._observed_requests = set()
        self._provenance = None

    def provenance(self, revision, artifact, identity):
        return {
            "profile": self.profile.registration,
            "loaded_root": str(self.loaded_root),
            "loaded_revision": self.loaded_revision,
            "revision": revision,
            "artifact_id": "sha256:" + artifact,
            "identity": asdict(identity),
        }

    def require_owner(self):
        if self.cancellation is not None and self.cancellation.is_set():
            raise BoxSearchError("managed Box search cancelled")
        if (
            self._sealed or self.process is None or self.process.poll() is not None
            or self.owner.get("pid") != self.process.pid
        ):
            raise BoxSearchError("managed Box process owner was lost")
        try:
            if os.getpgid(self.process.pid) != self.owner["process_group_id"]:
                raise BoxSearchError("managed Box owner moved outside its process domain")
        except ProcessLookupError as error:
            raise BoxSearchError("managed Box process owner was lost") from error

    def control(self, message, deadline):
        self.require_owner()
        try:
            response = exchange(self.socket, message, min(self.end, deadline), self.cancellation)
        except TimeoutError:
            raise
        except (OSError, BoxError) as error:
            raise BoxSearchError("managed Box control channel failed") from error
        self.require_owner()
        if "error" in response:
            raise BoxSearchError("managed Box service rejected control: " + response["error"])
        return response["result"]

    def module_source(self, workspace):
        path = service_io.safe_path(workspace, self.profile.module_path)
        return path.read_bytes().decode("utf-8")

    def open(
        self, workspace, argv, environment, expected, pending, end, close_external, evidence,
        *, on_launch_rejected,
    ):
        self.end = end
        started = time.monotonic()
        if self.process is None:
            self.loaded_root = workspace.resolve()
            self.loaded_revision = expected["revision"]
            parent_source = self.module_source(workspace)
            self.parent_hash = source_hash(parent_source)
            atomic_write_json(
                self.bootstrap,
                {
                    "socket": str(self.socket),
                    "identity": asdict(self.start_identity),
                    "profile": self.profile.registration,
                    "loaded_root": str(self.loaded_root),
                    "loaded_revision": self.loaded_revision,
                    "parent_hash": self.parent_hash,
                    "startup_deadline": self.end,
                },
            )
            self._close_external = close_external
            def launch_rejected():
                self._launch_unconfirmed = False
                on_launch_rejected()

            domain = supervised_service(
                argv, workspace, {**environment, "INFERRSI_BOX_SERVICE": str(self.bootstrap)},
                self.directory / "service", expected, on_launch_rejected=launch_rejected,
            )
            self._launch_unconfirmed = True
            self.process, self.owner = domain.__enter__()
            self._domain = domain
            self.box = Box(_AttachedLab(self), timeout=self._timeout)
            self._parent_source = self.read_source(evidence, "parent_source")
            evidence["startup_seconds"] = time.monotonic() - started
            if self._parent_source["source_hash"] != self.parent_hash:
                raise BoxSearchError("loaded Box module differs from materialized parent")
        self.require_owner()
        self._prove_parent(evidence, key="source_before")
        revision, artifact = self.loaded_revision, self.parent_hash
        if pending["role"] == "candidate":
            revision = expected["revision"]
            source = self.module_source(workspace)
            artifact = source_hash(source)
            identity = self.box.identity
            patch = PatchSpec(
                uuid4().hex, self.profile.module, identity.instance_id, identity.generation,
                self.parent_hash, self.profile.targets, source, self.loaded_revision, revision,
            )
            evidence["patch_id"] = patch.patch_id
            details = self._receipt(
                evidence, "install", self.box.install(patch, cancellation=self.cancellation)
            )
            if (
                details.get("patch_stack") != [patch.patch_id]
                or details.get("source_hashes", {}).get(self.profile.module) != artifact
                or details.get("baseline_revision") != self.loaded_revision
                or details.get("candidate_revision") != revision
            ):
                raise BoxSearchError("Box install did not prove the materialized candidate")
        self._provenance = self.provenance(revision, artifact, self.box.identity)
        evidence["activation"] = self._provenance
        check = self.box.check(
            self.profile.workload, self.profile.workload_input, cancellation=self.cancellation
        )
        details = self._receipt(evidence, "check", check)
        if not self.box.accept_evidence(check) or (
            pending["role"] == "candidate"
            and not all(
                details.get("witnesses", {}).get(
                    f"{self.profile.module}:{target}", {}
                ).get("hit") is True
                for target in self.profile.targets
            )
        ):
            raise BoxSearchError("Box check did not prove the current workload and target")
        evidence["ready_seconds"] = time.monotonic() - started
        return self.process, self.owner

    def read_source(self, evidence, key):
        return self._receipt(
            evidence, key, self.box.source(self.profile.module, cancellation=self.cancellation)
        )

    def _receipt(self, evidence, key, receipt):
        evidence[key] = {
            k: receipt[k] for k in ("operation_id", "transaction_id", "identity", "code", "phase")
        }
        details = receipt["details"]
        evidence[key]["details"] = {
            k: v for k, v in details.items() if k not in ("source", "output")
        }
        if receipt["code"] != "ok" or self.box.isolated:
            raise BoxSearchError(f"Box {key} did not settle (code {receipt['code']})")
        return details

    def _prove_parent(self, evidence, key):
        source = self.read_source(evidence, key)
        if any(
            source.get(name) != self._parent_source.get(name)
            for name in ("module", "source_hash", "patch_stack", "bindings")
        ) or source["patch_stack"] != []:
            raise BoxSearchError("Box source did not prove restoration of the parent")

    def restored(self, evidence):
        started = time.monotonic()
        self.require_owner()
        if "patch_id" in evidence:
            patch_id = evidence["patch_id"]
            details = self._receipt(
                evidence, "uninstall", self.box.uninstall(patch_id, cancellation=self.cancellation)
            )
            if details["removed_patch_ids"] != [patch_id]:
                raise BoxSearchError("Box uninstall did not remove the active candidate")
        self._receipt(
            evidence, "reset", self.box.reset("state", cancellation=self.cancellation)
        )
        self._prove_parent(evidence, key="source_after")
        self.require_owner()
        evidence.update(parent_restored=True, restore_seconds=time.monotonic() - started)

    def begin_stage(self, name, deadline):
        phase = name.split("-", 1)[0]
        if phase not in ("warmup", "screening", "measure", "quality"):
            return None
        if phase == "warmup":
            required = self.profile.warmup_requests
        elif phase == "quality":
            required = self.settings["quality"]["samples"]
        else:
            required = sum(row["requests"] for row in self.settings["scenarios"])
        stage_id = uuid4().hex
        reply = self.control(
            {"action": "begin", "stage": {
                "stage_id": stage_id, "provenance": self._provenance,
                "limit": required, "deadline": min(deadline, self.end),
            }},
            deadline,
        )
        if reply != {"stage_id": stage_id}:
            raise BoxSearchError("invalid Box stage admission receipt")
        return stage_id, required

    def finish_stage(self, scope, document, deadline, definition):
        self.require_owner()
        if scope is None:
            return
        stage_id, required = scope
        reply = self.control(
            {"action": "finish", "stage_id": stage_id, "deadline": deadline}, deadline
        )
        trusted = reply.get("requests")
        claimed = document.get("box_requests")
        definition["box_request_audit"] = {"stage_id": stage_id, "requests": trusted}
        if (
            reply.get("stage_id") != stage_id or not isinstance(claimed, list)
            or not isinstance(trusted, list) or len(claimed) != required
            or len(trusted) != required or not all(isinstance(row, dict) for row in claimed)
        ):
            raise BoxSearchError("incomplete Box request evidence for the current stage")
        claimed_ids = {request.get("request_id"): request for request in claimed
                       if isinstance(request.get("request_id"), str)}
        if len(claimed_ids) != required:
            raise BoxSearchError("ambiguous Box request identities in stage result")
        ids = set()
        for request in trusted:
            request_id = request.get("request_id")
            if (
                not isinstance(request_id, str) or not request_id or request_id in ids
                or request_id in self._observed_requests
                or request != {**self._provenance, "stage_id": stage_id, "request_id": request_id}
                or claimed_ids.get(request_id) != request
            ):
                raise BoxSearchError("stale or incompatible Box request evidence")
            ids.add(request_id)
        self._observed_requests.update(ids)

    def close(self):
        if self._sealed:
            return self.cleanup_verified
        self._sealed = True
        if self.process is None:
            self.cleanup_verified = not self._launch_unconfirmed and self.client_cleanup_verified
        else:
            external = False
            try:
                external = self._close_external()
            except (Exception, KeyboardInterrupt):
                # The process domain still has to be torn down when the stop command fails.
                pass
            finally:
                # Reap an already-exited leader before the supervisor signals its domain.
                try:
                    self.process.poll()
                    self._domain.__exit__(None, None, None)
                except (OSError, KeyboardInterrupt) as error:
                    self.cleanup_error = service_io.error_excerpt(
                        str(error) or "cleanup interrupted"
                    )
                self.cleanup_verified = (
                    self.owner["domain_empty"] is True and external is True
                    and self.client_cleanup_verified
                )
        self._scratch.cleanup()
        return self.cleanup_verified


def execute_service_search(
    root, directory, plan, parent, candidates, deadline, *,
    profile: BoxSearchProfile | None = None,
    lease: DeviceLease | None = None,
    cancellation=None, begin_ownership=None, end_ownership=None,
):
    """Evaluate a managed diagnostic batch using the frozen service attempt protocol."""
    from ._attempt import execute_service_attempt

    comparison = plan.get("comparison")
    lifetime = plan.get("service_lifetime")
    if (
        comparison is not None and comparison.get("protocol") != "reference_then_candidate"
        or lifetime not in (None, {"scope": "attempt"})
    ):
        raise ValueError("Screening requires the sequential comparison and attempt lifetime")
    if "short_check" in (comparison or {}).get("reference_guard", {}):
        raise ValueError("Use session round for the frozen reference short-check")
    candidates = tuple(candidates)
    if len(candidates) < 2 or parent["role"] != "baseline" or any(
        job["role"] != "candidate" for job in candidates
    ) or any(job["kind"] != "search" for job in (parent, *candidates)):
        raise ValueError("service search needs a diagnostic parent and at least two candidates")
    if len({job["attempt_id"] for job in (parent, *candidates)}) != 1 + len(candidates):
        raise ValueError("search attempt IDs must be unique")
    if directory.exists():
        raise ValueError("service search requires a fresh evidence directory")
    directory.mkdir(parents=True)
    started = time.monotonic()
    result = {
        "source": "independent_search", "qualification": "search_only",
        "comparison": comparison, "service_lifetime": lifetime,
        "attempts": [], "cleanup_verified": True,
    }

    ownership_started = False

    def before_runtime():
        nonlocal ownership_started
        if not ownership_started:
            ownership_started = True
            if begin_ownership is not None:
                begin_ownership()
        result["cleanup_verified"] = False

    def run(managed=None):
        parent_result = None
        for index, job in enumerate((parent, *candidates)):
            if cancellation is not None and cancellation.is_set() or time.time() >= deadline:
                raise BoxSearchError("service search deadline expired or was cancelled")
            child = directory / ("parent" if index == 0 else f"candidate-{index:03d}")
            child.mkdir()
            if index:
                job = {**job, "parent": parent_result}
                if job.get("initial") is None and not plan.get("stage_parent_only"):
                    job["initial"] = parent_result
            else:
                job = {**job, "reference_kind": "stage_baseline", "parent": None, "initial": None}
            execution = execute_service_attempt(
                root, child, plan, job, deadline, managed_search=managed, cancellation=cancellation,
                before_runtime=before_runtime,
            )
            result["attempts"].append({
                "candidate_id": job["candidate_id"], "revision": job["revision"],
                "path": child.relative_to(root).as_posix(), "execution": execution,
            })
            if managed is None:
                result["cleanup_verified"] = execution["cleanup_verified"] is True
                if not result["cleanup_verified"]:
                    break
            verdict = execution["assessment"]["verdict"]
            if verdict == "INCONCLUSIVE" or (index == 0 and verdict != "PASS"):
                break
            if index == 0:
                parent_result = {
                    "measurements": execution["measurements"],
                    "quality_score": execution["quality_score"],
                }

    try:
        supported = profile is not None and lease is not None and profile.supports(
            root, plan, parent, candidates
        )
        fallback_reason = None
        if not supported:
            fallback_reason = "profile_or_frozen_policy_not_enrolled"
        elif any(job["revision"] == parent["revision"] for job in candidates):
            fallback_reason = "candidate_matches_parent_revision"
        elif not all(
            _complete_delta(parent, job, profile.module_path, deadline) for job in candidates
        ):
            fallback_reason = "candidate_delta_outside_enrolled_module"
        if fallback_reason is not None:
            result["fallback_reason"] = fallback_reason
            run()
        else:
            managed = ManagedBoxSearch(
                directory, profile, plan["evaluation_settings"], cancellation,
            )
            try:
                with lease.guard(profile.device) as reservation:
                    result.update(
                        source="box_hot_search", profile=profile.registration,
                        qualification_reference=profile.qualification,
                        service_id=managed.service_id,
                        instance_id=managed.start_identity.instance_id,
                        lease_id=managed.start_identity.lease_id,
                    )
                    try:
                        run(managed)
                    finally:
                        result["cleanup_verified"] = False
                        result["cleanup_verified"] = managed.close()
                        if managed.cleanup_error is not None:
                            result["cleanup_error"] = managed.cleanup_error
                        if result["cleanup_verified"] is True:
                            reservation.confirm_cleanup()
            finally:
                managed.close()
    except (BoxSearchError, LeaseError, OSError, ValueError, KeyError, TypeError,
            KeyboardInterrupt) as error:
        result["error"] = service_io.error_excerpt(str(error) or "service search interrupted")
    finally:
        result["elapsed_seconds"] = time.monotonic() - started
        result["status"] = "completed" if (
            len(result["attempts"]) == len(candidates) + 1
            and result["cleanup_verified"] is True and "error" not in result
            and all(
                row["execution"]["assessment"]["verdict"] != "INCONCLUSIVE"
                for row in result["attempts"]
            )
        ) else "inconclusive"
        try:
            for attempt in result["attempts"]:
                execution = attempt["execution"]
                execution["cleanup_verified"] = result["cleanup_verified"]
                if not result["cleanup_verified"]:
                    execution["diagnostic_assessment"] = execution["assessment"]
                    execution["assessment"] = evaluator.service_assessment(
                        "INCONCLUSIVE", "managed_search_cleanup_unverified", eligible=False,
                    )
                    if "checkpoint" in execution:
                        execution["checkpoint"]["assessment"] = execution["assessment"]
                attempt_dir = service_io.safe_path(root, attempt["path"])
                atomic_write_json(attempt_dir / "execution/execution.json", execution)
            atomic_write_json(directory / "search.json", result)
        finally:
            if result["cleanup_verified"] and ownership_started and end_ownership is not None:
                end_ownership()
    return result
