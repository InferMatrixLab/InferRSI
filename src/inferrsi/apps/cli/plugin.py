"""Read-only runtime capabilities for native plugin adapters."""

from __future__ import annotations

import os
import re

from ... import __version__
from .task_input import yaml_parser

SKILL_REFERENCE = "references/optimization-components.md"
TRACE_REFERENCE = "references/agent-trace.md"


def components_enabled() -> bool:
    """Only the invoking host selects the optional CLI view."""
    from ...harness.records import agent_trace

    return agent_trace.autonomous() or os.getenv("INFERRSI_AGENT_GUIDANCE") == "1"


def validate_capabilities(document: dict) -> None:
    """Check the v1 envelope; compatible minor versions may add fields/operations.

    Validation establishes the message shape, not host support or authorization.
    Callers must still recognize each operation's ID, schemas and effect.
    """
    if not isinstance(document, dict):
        raise ValueError("plugin capabilities must be an object")
    major = document.get("protocol_major")
    minor = document.get("protocol_minor")
    if type(major) is not int or major != 1:
        raise ValueError("unsupported plugin protocol major; expected 1")
    if type(minor) is not int or minor < 0:
        raise ValueError("plugin protocol minor must be a nonnegative integer")
    if not isinstance(document.get("runtime_version"), str) or not document["runtime_version"]:
        raise ValueError("plugin runtime_version must be a nonempty string")
    if "content_sha256" not in document:
        raise ValueError("plugin content_sha256 is required")
    digest = document["content_sha256"]
    if digest is not None and (
        not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None
    ):
        raise ValueError("plugin content_sha256 must be null or 64 lowercase hexadecimal digits")
    operations = document.get("operations")
    if not isinstance(operations, list):
        raise ValueError("plugin operations must be an array")
    identifiers = set()
    for operation in operations:
        if not isinstance(operation, dict):
            raise ValueError("each plugin operation must be an object")
        for field in ("id", "input_schema", "output_schema", "effect"):
            if not isinstance(operation.get(field), str) or not operation[field]:
                raise ValueError(f"plugin operation {field} must be a nonempty string")
        if operation["id"] in identifiers:
            raise ValueError("duplicate plugin operation ID")
        identifiers.add(operation["id"])
        if type(operation.get("available")) is not bool:
            raise ValueError("plugin operation available must be a boolean")
        if "reason_code" not in operation:
            raise ValueError("plugin operation reason_code is required")
        reason = operation["reason_code"]
        if operation["available"]:
            if reason is not None:
                raise ValueError("an available plugin operation must have null reason_code")
        elif not isinstance(reason, str) or not reason:
            raise ValueError("an unavailable plugin operation must have a nonempty reason_code")


_CLI_ACTIONS = (
    ("Session", "session.status", "session status", "observe",
     "Read best, budget and gates with session status --session DIR. Each eligible query may "
     "replay all paired profiles on the local CPU. Cost grows with trace count and size. "
     "Avoid polling with guidance enabled.",
     "session", "--session DIR",
     "Original status with optional agent_guidance. Computing hints may replay retained "
     "profiles on the local CPU"),
    ("Session", "evidence.read", "session status --round-receipt", "observe",
     "Verify a retained round", "completed_round",
     "N --session DIR", "Verified round receipt"),
    ("Session", "session.wait", "session wait", "observe", "Wait for one attempt", "async_box",
     "--session DIR --attempt ID --until settled", "Settled observation or provisional timeout"),
    ("Session", "session.recover", "session recover", "device", "Recover interrupted work",
     "recovery",
     "--session DIR", "Updated session and cleanup status"),
    ("Session", "session.refresh", "session refresh-references", "device",
     "Restore comparable references", "service",
     "--session DIR --reason TEXT "
     "(--conditions FILE | --next-stage | --stage-config FILE | --drift)",
     "Updated reference epoch"),
    ("Session", "session.resume", "session resume", "session_write",
     "Resume an eligible session", "continuation",
     "--session DIR --reason TEXT", "Resumed session status"),
    ("Knowledge", "knowledge.directory", "knowledge directory", "session_write",
     "Browse local files with your own tools or cite a file used in a candidate",
     "knowledge_enabled_non_service_search", "--session DIR [--cite ID/FILE]",
     "Directory id, path and a knowledge_directory inventory for local search. "
     "For --knowledge-ref use the delivered_context reference.path returned by --cite"),
    ("Profiler", "profile.analyze", "profile summarize", "offline_cpu",
     "Summarize a capture", "capture",
     "--directory DIR --capture-id ID", "Decoded profile summary"),
    ("Profiler", "profile.capture", "session profile", "device",
     "Request diagnostic backfill", "reproducible_settled_service_round",
     "--session DIR --round N", "Diagnostic capture status"),
    ("Analyzer", "profile.compare", "profile compare", "offline_cpu",
     "Compare paired profiles using the frozen bindings digest from an independent workload record",
     "verified_manifest_and_bindings_sha256_from_independent_workload_record",
     "--directory DIR --manifest FILE --bindings-sha256 SHA256",
     "Evidence availability and paired changes"),
    ("Analyzer", "session.diagnose", "session diagnose", "session_write",
     "Record a supported bottleneck", "measurement",
     "--session DIR --bottleneck TEXT --evidence FILE", "Session with retained diagnosis"),
    ("Evaluation", "session.baseline", "session baseline", "device",
     "Measure original implementation", "project",
     "--session DIR", "Baseline measurement and session status"),
    ("Evaluation", "candidate.screen", "session screen-candidates", "device",
     "Screen hypotheses", "screening_protocol",
     "--session DIR --candidate CHECKOUT", "Screening observations"),
    ("Evaluation", "candidate.evaluate", "session round", "device",
     "Evaluate a frozen candidate", "round_admission",
     "--session DIR --candidate PATH --hypothesis TEXT [--knowledge-ref RECEIPT]",
     "Round result or provisional attempt ID"),
    ("Evaluation", "session.final", "session final", "device",
     "Retest selected candidate", "final_admission",
     "--session DIR", "Independent final assessment"),
)


_TRACE_ACTIONS = (
    ("Trace", "trace.decision", "trace decision", "trace_write", "Record a choice", "session",
     "--session DIR --work-id ID --task TASK --action ACTION --reason CODE",
     "Event ID and time"),
    ("Trace", "trace.start", "trace span-start", "trace_write", "Mark actual start", "session",
     "--session DIR --work-id ID --span-id ID --actor ACTOR", "Event ID and time"),
    ("Trace", "trace.end", "trace span-end", "trace_write", "Mark actual end", "span_id",
     "--session DIR --work-id ID --span-id ID --status STATUS [--attempt ID]",
     "Event ID and time, optional current evaluation timing"),
    ("Trace", "trace.artifact", "trace artifact", "trace_write",
     "Record use of an output", "work_id",
     "--session DIR --work-id ID --artifact-id ID --outcome OUTCOME --reason CODE",
     "Event ID and time"),
    ("Trace", "trace.report", "trace report", "observe", "Replay decisions and overlap", "session",
     "--session DIR", "Timeline, coverage, overlap and gaps"),
)


_DRAFT_ACTIONS = (
    ("Candidate", "draft.prepare", "session draft prepare", "session_write",
     "Stage an isolated candidate copy", "frozen_candidate_delegation",
     "--session DIR --work-id ID --reason CODE", "Private workspace and base digest"),
    ("Candidate", "draft.review", "session draft review", "session_write",
     "Preview a candidate against current owner edits", "open_draft",
     "--session DIR --work-id ID", "Merged diff and review digest"),
    ("Candidate", "draft.accept", "session draft accept", "session_write",
     "Apply the reviewed bytes to the working candidate", "settled_search",
     "--session DIR --work-id ID --review-sha256 SHA --reason CODE", "Accepted draft receipt"),
    ("Candidate", "draft.discard", "session draft discard", "session_write",
     "Close a draft without editing the candidate", "open_draft",
     "--session DIR --work-id ID --reason CODE", "Discard receipt"),
)


def capabilities(bundle_identity: dict | None = None) -> dict:
    """Describe this interpreter/runtime, without project access or host probing."""
    digest = None
    if bundle_identity is not None:
        if bundle_identity.get("runtime_version") != __version__:
            raise ValueError("plugin bundle runtime version does not match the loaded runtime")
        digest = bundle_identity.get("content_sha256")
        if digest is None:
            raise ValueError("plugin bundle is missing its content_sha256")
    try:
        yaml_parser()
    except ImportError:
        available = False
    else:
        available = True
    result = {
        "protocol_major": 1,
        "protocol_minor": 0,
        "runtime_version": __version__,
        "content_sha256": digest,
        "operations": [{
            "id": "task.preview",
            "effect": "read_only",
            "input_schema": "inferrsi.task.v1",
            "output_schema": "inferrsi.task-preview.v1",
            "available": available,
            "reason_code": None if available else "missing_pyyaml",
        }],
    }
    if components_enabled():
        from ...harness.records import agent_trace

        traced = agent_trace.enabled()
        actions = _CLI_ACTIONS + _TRACE_ACTIONS if traced else _CLI_ACTIONS
        if agent_trace.autonomous():
            actions += (("Session", "session.feedback", "session wait", "observe",
                         "Wake on performance feedback or completion; retain the round handle",
                         "synchronous_qwen_image_npu_round",
                         "--session DIR --attempt ID --until feedback [--timeout SECONDS]",
                         "Attempt-bound status with optional provisional guidance"),
                        ("Analyzer", "candidate.impact", "session status", "observe",
                         "Compare a hypothetical net saving with the observed latency gap",
                         "comparable_qwen_image_npu_feedback",
                         "--session DIR --attempt ID --candidate-impact-ms SAVING COST",
                         "Optional owner estimate, without measurement or selection"),)
        if traced and os.getenv("INFERRSI_AGENT_DRAFT_ISOLATED") == "1":
            from ...harness.manager import draft_host_available

            if draft_host_available():
                actions += _DRAFT_ACTIONS
        result["protocol_minor"] = 1
        result["skill_reference"] = TRACE_REFERENCE if traced else SKILL_REFERENCE
        result["cli_actions"] = [
            {"component": component, "id": name, "command": command,
             "effect": effect, "purpose": purpose, "requires": requires,
             "inputs": inputs, "returns": output}
            for component, name, command, effect, purpose, requires, inputs, output in actions
        ]
    validate_capabilities(result)
    return result
