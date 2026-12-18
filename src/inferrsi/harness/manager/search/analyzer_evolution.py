"""Bounded Harness controller for P2 Analyzer rule evolution.

Owns durable state/budget persistence, development-evidence verification and
delivery-boundary packing, Evolver call dispatch and interrupted-call recovery
via ``_agent_sessions.py``, equal-budget repeated H0 control recording,
mandatory rerun confirmation, and the single-use held-out claim lock.

Imports only stdlib and Harness internals (no Benchmark, Knowledge or Apps
imports). Apps supplies Benchmark validation/selection rules, AnalysisPolicy/
AnalysisSpace builders, and offline CPU comparison callbacks.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
import urllib.error
import uuid
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from ...records.artifact_primitives import digest, file_lock
from ...records.atomic_json import (
    REPLACE_ATTEMPTS,
    REPLACE_DELAY_SECONDS,
    atomic_write_json,
    durable_write_json,
)
from ...records.optimization_log import read_regular
from .._agent_sessions import (
    agent_session_status,
    bind_agent_session,
    dispatch_agent_session,
    prepare_agent_session,
    record_agent_session,
)

SCHEMA_VERSION = 1
_MAX_EVIDENCE_FILE_BYTES = 2 * 1024 * 1024
_DEFAULT_SESSION_MAX_SECONDS = 300.0
_SAFE_ERROR_CODE_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")


def _sanitize_error_code(code: object, *, default: str) -> str:
    if isinstance(code, str) and _SAFE_ERROR_CODE_RE.fullmatch(code):
        return code
    return default


def _classify_provider_exception(exc: Exception) -> tuple[str, str, int | None]:
    """Map a provider exception to controlled error metadata without raw message text."""
    error_type = type(exc).__name__
    if isinstance(exc, urllib.error.HTTPError):
        raw_code = getattr(exc, "code", None)
        status = int(raw_code) if type(raw_code) is int and 100 <= raw_code <= 599 else None
        return "provider_http_error", error_type, status
    if isinstance(exc, urllib.error.URLError):
        if isinstance(exc.reason, TimeoutError):
            return "provider_timeout", error_type, None
        return "provider_transport_error", error_type, None
    if isinstance(exc, TimeoutError):
        return "provider_timeout", error_type, None
    if isinstance(exc, json.JSONDecodeError):
        return "provider_invalid_json", error_type, None
    if isinstance(exc, ConnectionError):
        return "provider_connection_error", error_type, None
    if isinstance(exc, OSError):
        return "provider_io_error", error_type, None
    return "provider_call_error", error_type, None


class ProviderNotCreatedError(RuntimeError):
    """Raised when a provider call failed before creating any remote/billable attempt."""

    def __init__(self, message: str = "", *, code: str = "provider_not_created") -> None:
        super().__init__(message)
        self.code = _sanitize_error_code(code, default="provider_not_created")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _compact_json_bytes(payload: object) -> bytes:
    return json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")


def _finite_positive(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def _finite_nonneg(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def _atomic_write_text(path: Path, text: str) -> None:
    path = Path(path)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with temporary.open("wb") as stream:
            stream.write(text.encode("utf-8"))
            stream.flush()
            os.fsync(stream.fileno())
        for attempt in range(REPLACE_ATTEMPTS):
            try:
                temporary.replace(path)
                return
            except PermissionError:
                if attempt + 1 == REPLACE_ATTEMPTS:
                    raise
                time.sleep(REPLACE_DELAY_SECONDS)
    finally:
        if temporary.exists():
            temporary.unlink()


def pack_analyzer_evolver_context(
    evidence_items: Sequence[Mapping],
    *,
    parent_receipt: Mapping,
    space_document: Mapping,
    context_bytes: int,
    development_split: str = "development",
    prior_rounds: Sequence[Mapping] = (),
) -> tuple[str, dict]:
    """Pack verified development-only Analyzer evidence under ``context_bytes``.

    Refuses any held-out or non-development split item and verifies every item's
    SHA-256 digest before including it. Items that exceed the remaining byte
    budget are recorded in ``omitted_evidence`` (never truncated mid-item) so
    the proposal validator can reject citations to undelivered evidence.
    """
    if type(context_bytes) is not int or context_bytes < 1:
        raise ValueError("context_bytes must be a positive integer")

    header_doc = {
        "schema_version": SCHEMA_VERSION,
        "kind": "analyzer_evolver_context",
        "parent_rule": dict(parent_receipt),
        "analysis_space": dict(space_document),
        "prior_rounds": [
            {
                "round": r.get("round"),
                "candidate_id": r.get("candidate_id"),
                "weight_overrides": r.get("weight_overrides"),
                "outcome": r.get("outcome"),
                "reason": r.get("reason"),
                "dev_conclusion": r.get("dev_conclusion"),
                "dev_top_k_hit_rate": r.get("dev_top_k_hit_rate"),
                "dev_delta_top_k_hit_rate": r.get("dev_delta_top_k_hit_rate"),
            }
            for r in prior_rounds
        ],
    }
    header_text = (
        "=== ANALYZER EVOLVER CONTEXT ===\n"
        + _compact_json_bytes(header_doc).decode("utf-8")
        + "\n"
    )
    used_bytes = len(header_text.encode("utf-8"))
    if used_bytes > context_bytes:
        raise ValueError(
            f"context_bytes ({context_bytes}) is smaller than the required Evolver header "
            f"({used_bytes} bytes)"
        )

    chunks = [header_text]
    delivered: list[dict] = []
    omitted: list[dict] = []
    seen_ids: set[str] = set()

    for raw_item in evidence_items:
        if not isinstance(raw_item, Mapping):
            raise ValueError("Each Evolver evidence item must be a mapping")
        eid = raw_item.get("evidence_id")
        if not isinstance(eid, str) or not eid.strip():
            raise ValueError("Each Evolver evidence item requires a nonempty evidence_id")
        if eid in seen_ids:
            raise ValueError(f"Duplicate Evolver evidence_id: {eid!r}")
        seen_ids.add(eid)

        split = raw_item.get("split")
        if split == "heldout" or split != development_split:
            raise ValueError(
                f"Evidence item {eid!r} split {split!r} cannot enter the development Evolver "
                f"context (expected {development_split!r})"
            )

        expected_sha = raw_item.get("expected_sha256")
        if not isinstance(expected_sha, str) or len(expected_sha) != 64:
            raise ValueError(f"Evidence item {eid!r} requires a 64-hex expected_sha256")

        if "path" in raw_item and raw_item["path"] is not None:
            path = Path(raw_item["path"])
            if path.is_symlink():
                raise ValueError(f"Evidence item {eid!r} path must not be a symbolic link")
            raw_bytes = read_regular(path, _MAX_EVIDENCE_FILE_BYTES)
            if len(raw_bytes) > _MAX_EVIDENCE_FILE_BYTES:
                raise ValueError(f"Evidence item {eid!r} exceeds size limit")
            actual_sha = _sha256_bytes(raw_bytes)
            if actual_sha != expected_sha:
                raise ValueError(
                    f"Evidence item {eid!r} SHA-256 mismatch: expected {expected_sha}, "
                    f"got {actual_sha}"
                )
            body_text = raw_bytes.decode("utf-8")
        elif "payload" in raw_item:
            raw_bytes = _compact_json_bytes(raw_item["payload"])
            actual_sha = _sha256_bytes(raw_bytes)
            if actual_sha != expected_sha:
                raise ValueError(
                    f"Evidence item {eid!r} payload SHA-256 mismatch: expected {expected_sha}, "
                    f"got {actual_sha}"
                )
            body_text = raw_bytes.decode("utf-8")
        else:
            raise ValueError(f"Evidence item {eid!r} must provide either path or payload")

        block = f"--- EVIDENCE {eid} sha256={actual_sha} ---\n{body_text}\n"
        block_bytes = len(block.encode("utf-8"))
        entry_meta = {
            "evidence_id": eid,
            "kind": raw_item.get("kind", "development_evidence"),
            "sha256": actual_sha,
            "state": "verified",
            "bytes": block_bytes,
        }
        if used_bytes + block_bytes <= context_bytes:
            chunks.append(block)
            used_bytes += block_bytes
            delivered.append(entry_meta)
        else:
            omitted.append({**entry_meta, "reason": "context_limit"})

    context_text = "".join(chunks)
    context_raw = context_text.encode("utf-8")
    receipt = {
        "schema_version": SCHEMA_VERSION,
        "context_sha256": _sha256_bytes(context_raw),
        "context_bytes_used": len(context_raw),
        "context_bytes_limit": context_bytes,
        "delivered_evidence": delivered,
        "omitted_evidence": omitted,
    }
    return context_text, receipt


class AnalyzerEvolutionController:
    """Durable, bounded Harness controller for P2 Analyzer rule evolution."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root).resolve()
        self._lock_path = self.root / ".evolution.lock"
        self._plan_path = self.root / "plan.json"
        self._state_path = self.root / "state.json"
        self._frozen_candidate_path = self.root / "frozen_candidate.json"
        self._holdout_claim_path = self.root / "holdout_claim.json"
        self._holdout_result_path = self.root / "holdout_result.json"
        self._selected_policy_path = self.root / "selected_policy.json"

    def _lock(self):
        return file_lock(self._lock_path)

    def _save_state(self, state: dict) -> None:
        atomic_write_json(self._state_path, state)

    def _load(self) -> tuple[dict, dict]:
        if not self._plan_path.is_file() or not self._state_path.is_file():
            raise ValueError(f"Evolution directory is not initialized: {self.root}")
        plan = json.loads(self._plan_path.read_text(encoding="utf-8"))
        state = json.loads(self._state_path.read_text(encoding="utf-8"))
        if digest(plan) != state.get("plan_digest"):
            raise ValueError("Frozen Analyzer evolution plan changed after initialization")
        return plan, state

    def initialize(
        self,
        *,
        evolver_mode: str,
        config: Mapping,
        space_document: Mapping,
        space_sha256: str,
        h0_receipt: Mapping,
        dev_suite_sha256: str,
        heldout_suite_sha256: str | None = None,
        provider_metadata: Mapping | None = None,
    ) -> dict:
        """Create and freeze a new Analyzer evolution plan and initial state."""
        if evolver_mode not in ("deterministic", "provider"):
            raise ValueError(f"Unsupported evolver_mode: {evolver_mode!r}")
        if self.root.exists():
            raise ValueError(f"Evolution output directory already exists: {self.root}")
        self.root.mkdir(parents=True, exist_ok=False)
        (self.root / "rounds").mkdir()
        (self.root / "h0_control").mkdir()

        plan = {
            "schema_version": SCHEMA_VERSION,
            "kind": "analyzer_evolution_plan",
            "evolver_mode": evolver_mode,
            "config": dict(config),
            "space_document": dict(space_document),
            "space_sha256": space_sha256,
            "h0_receipt": dict(h0_receipt),
            "dev_suite_sha256": dev_suite_sha256,
            "heldout_suite_sha256": heldout_suite_sha256,
            "provider_metadata": dict(provider_metadata) if provider_metadata else None,
        }
        plan_digest = digest(plan)
        state = {
            "schema_version": SCHEMA_VERSION,
            "plan_digest": plan_digest,
            "status": "running",
            "stop_reason": None,
            "current_round": 0,
            "selected_rule": dict(h0_receipt),
            "frozen_candidate": None,
            "holdout_claimed": False,
            "holdout_decision": None,
            "pending_provider_job": None,
            "tried_weight_keys": [],
            "h0_control": {
                "target_repeats": int(config.get("h0_control_repeats", 1)),
                "repeats_completed": 0,
                "all_consistent": False,
                "repeat_records": [],
            },
            "budget": {
                "total_units": float(config["total_budget_units"]),
                "spent_units": 0.0,
                "active_reservations": {},
                "settled_job_ids": [],
                "uncertain_calls": [],
                "evolver_calls_submitted": 0,
                "evolver_calls_reconciled": 0,
                "evolver_calls_not_created": 0,
                "usage_tokens_known": True,
                "total_input_tokens": 0,
                "total_output_tokens": 0,
            },
            "rounds": [],
        }
        with self._lock():
            durable_write_json(self._plan_path, plan, exclusive=True)
            self._save_state(state)
            return self._view(plan, state)

    def verify_frozen_inputs(
        self,
        *,
        evolver_mode: str,
        space_sha256: str,
        h0_config_sha256: str,
        dev_suite_sha256: str,
        heldout_suite_sha256: str | None = None,
    ) -> dict:
        """Verify resumed inputs match the frozen plan exactly."""
        with self._lock():
            plan, state = self._load()
            if plan["evolver_mode"] != evolver_mode:
                raise ValueError("Resumed evolver_mode disagrees with frozen plan")
            if plan["space_sha256"] != space_sha256:
                raise ValueError("AnalysisSpace changed after evolution plan freeze")
            if plan["h0_receipt"]["config_sha256"] != h0_config_sha256:
                raise ValueError("Baseline H0 AnalysisPolicy changed after evolution plan freeze")
            if plan["dev_suite_sha256"] != dev_suite_sha256:
                raise ValueError("Development suite changed after evolution plan freeze")
            if plan["heldout_suite_sha256"] != heldout_suite_sha256:
                raise ValueError("Held-out suite disagrees with frozen evolution plan")
            return self._view(plan, state)

    @staticmethod
    def _reserved_total(budget: Mapping) -> float:
        return sum(float(entry["units"]) for entry in budget["active_reservations"].values())

    def _effective_remaining(self, budget: Mapping) -> float:
        return (
            float(budget["total_units"])
            - float(budget["spent_units"])
            - self._reserved_total(budget)
        )

    @staticmethod
    def _validate_dev_report_binding(
        plan: Mapping, doc: object, *, label: str,
    ) -> None:
        if not isinstance(doc, Mapping):
            raise ValueError(f"{label} must be a JSON object")
        if doc.get("kind") != "analyzer_comparison":
            raise ValueError(f"{label} must be an analyzer_comparison report")
        expected_sha = plan["dev_suite_sha256"]
        meta = doc.get("metadata")
        actual_sha = meta.get("suite_sha256") if isinstance(meta, Mapping) else None
        if actual_sha != expected_sha:
            raise ValueError(
                f"{label} requires metadata.suite_sha256 matching frozen plan ({expected_sha})"
            )

    def _durable_dev_report_evaluated(self, plan: Mapping, round_dir: Path) -> bool:
        """Check whether a round persisted a development evaluation report matching the plan."""
        found = False
        for name in ("dev_report.json", "rerun_report.json"):
            report_path = round_dir / name
            if not report_path.is_file():
                continue
            try:
                doc = json.loads(report_path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise ValueError(
                    f"Durable {round_dir.name}/{name} is unreadable or corrupt"
                ) from exc
            self._validate_dev_report_binding(plan, doc, label=f"Durable {round_dir.name}/{name}")
            found = True
        return found

    def _evaluated_dev_round_count(self, plan: Mapping, state: Mapping) -> int:
        """Count distinct development-evaluated rounds across state and durable round artifacts."""
        evaluated_rounds: set[int] = set()
        for rec in state.get("rounds", []):
            if isinstance(rec, Mapping) and rec.get("dev_evaluated") and type(
                rec.get("round")
            ) is int:
                evaluated_rounds.add(int(rec["round"]))
        rounds_root = self.root / "rounds"
        if rounds_root.is_dir():
            for child in sorted(rounds_root.iterdir()):
                if not child.is_dir() or not child.name.startswith("round-"):
                    continue
                suffix = child.name.removeprefix("round-")
                if not suffix.isdigit():
                    continue
                if self._durable_dev_report_evaluated(plan, child):
                    evaluated_rounds.add(int(suffix))
        return len(evaluated_rounds)

    def _reconcile_durable_provider_job(self, plan: dict, state: dict) -> None:
        """Reconstruct a pending provider job and reservation if interrupted around dispatch."""
        if plan.get("evolver_mode") != "provider":
            return
        next_round = int(state["current_round"]) + 1
        round_dir = self.root / "rounds" / f"round-{next_round:04d}"
        job_dir = round_dir / "agent_job"
        if not (
            job_dir.is_dir()
            and (job_dir / "request.json").is_file()
            and (job_dir / "state.json").is_file()
        ):
            return
        job_view = agent_session_status(job_dir, read_only=True)
        job_id = job_view["job_id"]
        budget = state["budget"]
        reserve_units = float(plan["config"]["call_reservation_units"])
        changed = False

        settlement_path = round_dir / "settlement.json"
        if settlement_path.is_file():
            settlement = json.loads(settlement_path.read_text(encoding="utf-8"))
            if not isinstance(settlement, Mapping):
                raise ValueError(f"Durable settlement.json for round {next_round} is malformed")
            if job_id not in budget["settled_job_ids"] or job_id in budget["active_reservations"]:
                self._apply_settlement(budget, job_id, settlement)
                changed = True
            pending = state.get("pending_provider_job")
            if isinstance(pending, Mapping) and pending.get("job_id") == job_id:
                state["pending_provider_job"] = None
                changed = True
            frozen_covers_round = False
            if self._frozen_candidate_path.is_file():
                try:
                    frozen_doc = json.loads(self._frozen_candidate_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    frozen_doc = None
                if (
                    isinstance(frozen_doc, Mapping)
                    and frozen_doc.get("plan_digest") == state["plan_digest"]
                    and frozen_doc.get("round") == next_round
                ):
                    frozen_covers_round = True
            if not frozen_covers_round and not any(
                rec.get("round") == next_round for rec in state["rounds"]
            ):
                dev_done = self._durable_dev_report_evaluated(plan, round_dir)
                if settlement.get("status") == "not_created" and not dev_done:
                    rec = {
                        "round": next_round,
                        "job_id": job_id,
                        "outcome": "provider_not_created",
                        "reason": str(settlement.get("reason") or "recovered_not_created"),
                        "dev_evaluated": False,
                    }
                elif dev_done:
                    rec = {
                        "round": next_round,
                        "job_id": job_id,
                        "outcome": "recovered_after_dev_evaluation",
                        "reason": str(settlement.get("reason") or "interrupted_after_dev_report"),
                        "dev_evaluated": True,
                    }
                else:
                    rec = {
                        "round": next_round,
                        "job_id": job_id,
                        "outcome": "recovered_after_settlement",
                        "reason": str(settlement.get("reason") or "interrupted_after_settlement"),
                        "dev_evaluated": False,
                    }
                state["rounds"].append(rec)
                changed = True
            if not frozen_covers_round:
                if int(state["current_round"]) < next_round:
                    state["current_round"] = next_round
                    changed = True
                prev_status = state["status"]
                prev_stop = state["stop_reason"]
                self._finalize_if_exhausted(plan, state)
                if state["status"] != prev_status or state["stop_reason"] != prev_stop:
                    changed = True
            if changed:
                self._save_state(state)
            return

        if job_id in budget["settled_job_ids"]:
            return

        if job_id not in budget["active_reservations"]:
            budget["active_reservations"][job_id] = {
                "round": next_round,
                "units": reserve_units,
                "reserved_at": time.time(),
            }
            changed = True
        expected_pending = {
            "round": next_round,
            "job_id": job_id,
            "job_dir": f"rounds/round-{next_round:04d}/agent_job",
            "delivery_receipt_path": f"rounds/round-{next_round:04d}/delivery_receipt.json",
            "reserved_units": reserve_units,
        }
        if state.get("pending_provider_job") != expected_pending:
            state["pending_provider_job"] = expected_pending
            changed = True
        if job_view.get("state") != "prepared":
            min_submitted = len(budget["settled_job_ids"]) + len(budget["active_reservations"])
            if budget["evolver_calls_submitted"] < min_submitted:
                budget["evolver_calls_submitted"] = min_submitted
                changed = True
            if not any(item.get("job_id") == job_id for item in budget["uncertain_calls"]):
                budget["uncertain_calls"].append({
                    "job_id": job_id,
                    "round": next_round,
                    "reserved_units": reserve_units,
                    "error": "Interrupted after agent job dispatch before state persistence",
                })
                changed = True
        if changed:
            self._save_state(state)

    def _reconcile_durable_frozen_candidate(self, plan: dict, state: dict) -> None:
        if not self._frozen_candidate_path.is_file():
            return
        frozen = json.loads(self._frozen_candidate_path.read_text(encoding="utf-8"))
        max_rounds = int(plan["config"]["max_rounds"])
        if (
            not isinstance(frozen, Mapping)
            or frozen.get("plan_digest") != state["plan_digest"]
            or type(frozen.get("round")) is not int
            or not 1 <= frozen["round"] <= max_rounds
            or not isinstance(frozen.get("candidate_receipt"), Mapping)
            or not isinstance(frozen["candidate_receipt"].get("config_sha256"), str)
        ):
            raise ValueError("Durable frozen_candidate.json disagrees with frozen plan")

        frozen_round = int(frozen["round"])
        frozen_dict = dict(frozen)
        changed = False
        if state.get("frozen_candidate") is None:
            state["frozen_candidate"] = frozen_dict
            changed = True
        elif state["frozen_candidate"] != frozen_dict:
            raise ValueError("State frozen_candidate disagrees with durable frozen_candidate.json")

        has_round = any(
            isinstance(rec, Mapping) and rec.get("round") == frozen_round
            for rec in state["rounds"]
        )
        if not has_round:
            if frozen_round != int(state["current_round"]) + 1:
                raise ValueError(
                    f"Durable frozen_candidate.json round ({frozen_round}) cannot be reconciled "
                    f"against current_round ({state['current_round']})"
                )
            saved_round = frozen_dict.get("round_record")
            if (
                not isinstance(saved_round, Mapping)
                or saved_round.get("round") != frozen_round
                or saved_round.get("outcome") != "frozen_for_holdout"
                or saved_round.get("dev_evaluated") is not True
            ):
                raise ValueError(
                    "Durable frozen_candidate.json is missing a valid round_record to "
                    "reconcile the evolution round ledger"
                )
            restored_round = json.loads(json.dumps(saved_round))
            restored_round["reconciled_from_frozen_candidate"] = True
            state["rounds"].append(restored_round)
            changed = True

        if int(state["current_round"]) < frozen_round:
            state["current_round"] = frozen_round
            changed = True

        wkey = frozen_dict.get("weight_key")
        if isinstance(wkey, str) and wkey not in state["tried_weight_keys"]:
            state["tried_weight_keys"].append(wkey)
            changed = True

        if plan.get("evolver_mode") == "deterministic":
            expected_job_id = f"deterministic-r{frozen_round:04d}"
            expected_units = float(plan["config"]["call_reservation_units"])
            budget = state["budget"]
            settled_ids = budget.setdefault("settled_job_ids", [])
            if expected_job_id not in settled_ids:
                det_charge = frozen_dict.get("deterministic_charge")
                if (
                    not isinstance(det_charge, Mapping)
                    or det_charge.get("round") != frozen_round
                    or det_charge.get("job_id") != expected_job_id
                    or not _finite_nonneg(det_charge.get("charged_units"))
                    or abs(float(det_charge["charged_units"]) - expected_units) > 1e-12
                ):
                    raise ValueError(
                        "Durable frozen_candidate.json is missing valid deterministic_charge "
                        "metadata to reconcile budget spend"
                    )
                charged_f = float(det_charge["charged_units"])
                if float(budget["spent_units"]) + charged_f > float(budget["total_units"]) + 1e-12:
                    raise ValueError(
                        f"Reconciling deterministic charge ({charged_f}) would exceed frozen "
                        f"total_budget_units ({budget['total_units']})"
                    )
                budget["evolver_calls_submitted"] += 1
                budget["evolver_calls_reconciled"] += 1
                budget["spent_units"] += charged_f
                settled_ids.append(expected_job_id)
                changed = True

        if (
            not state.get("holdout_claimed")
            and state.get("holdout_decision") is None
            and (state.get("status") != "ready_for_holdout" or state.get("stop_reason") is not None)
        ):
            state["status"] = "ready_for_holdout"
            state["stop_reason"] = None
            changed = True

        if changed:
            self._save_state(state)

    def _reconcile_durable_holdout(self, plan: dict, state: dict) -> dict | None:
        if not self._holdout_claim_path.is_file():
            return None
        claim = json.loads(self._holdout_claim_path.read_text(encoding="utf-8"))
        if not isinstance(claim, Mapping) or claim.get("plan_digest") != state["plan_digest"]:
            raise ValueError("Durable holdout_claim.json disagrees with frozen plan")
        if not self._holdout_result_path.is_file():
            # Held-out evaluation was interrupted after writing the durable single-use claim.
            # Finalize durably with H0 retained without ever re-invoking held-out evaluation.
            gate = {
                "decision": "retain_h0",
                "reason": "holdout_interrupted_after_claim",
                "scope": "offline_cpu_paired_profile_only",
                "inference": "descriptive_only",
                "is_formal_pass": False,
                "limitation": (
                    "Offline CPU paired-Profile held-out evaluation was interrupted after "
                    "consuming the single-use held-out claim; H0 is retained without re-running "
                    "the held-out suite."
                ),
            }
            selected = dict(plan["h0_receipt"])
            result_doc = {
                "schema_version": SCHEMA_VERSION,
                "claim": dict(claim),
                "gate": gate,
                "selected_rule": selected,
                "holdout_report": None,
            }
            durable_write_json(self._holdout_result_path, result_doc, exclusive=True)
            if not self._selected_policy_path.is_file():
                durable_write_json(self._selected_policy_path, selected, exclusive=True)
            state["holdout_claimed"] = True
            state["holdout_decision"] = dict(gate)
            state["selected_rule"] = selected
            state["status"] = "completed_h0_retained"
            state["stop_reason"] = "holdout_interrupted_after_claim"
            self._save_state(state)
            return result_doc
        if not state["holdout_claimed"]:
            state["holdout_claimed"] = True
            self._save_state(state)
        result_doc = json.loads(self._holdout_result_path.read_text(encoding="utf-8"))
        if not isinstance(result_doc, Mapping):
            raise ValueError("Durable holdout_result.json must be a JSON object")
        gate = result_doc.get("gate")
        if not isinstance(gate, Mapping):
            raise ValueError("Durable holdout_result.json is missing a valid gate object")
        decision = gate.get("decision")
        if decision == "accept_h1":
            frozen = state.get("frozen_candidate")
            if not isinstance(frozen, Mapping) or not isinstance(
                frozen.get("candidate_receipt"), Mapping
            ):
                raise ValueError(
                    "Durable holdout_result.json accepts H1 without a frozen candidate receipt"
                )
            expected_selected = frozen["candidate_receipt"]
            expected_status = "accepted_h1"
            expected_stop = None
        else:
            expected_selected = plan["h0_receipt"]
            expected_status = "completed_h0_retained"
            expected_stop = gate.get("reason")
        if not self._selected_policy_path.is_file():
            durable_write_json(self._selected_policy_path, expected_selected, exclusive=True)
        changed = (
            state.get("holdout_decision") != gate
            or state.get("selected_rule") != expected_selected
            or state.get("status") != expected_status
            or state.get("stop_reason") != expected_stop
        )
        if changed:
            state["holdout_decision"] = dict(gate)
            state["selected_rule"] = dict(expected_selected)
            state["status"] = expected_status
            state["stop_reason"] = expected_stop
            self._save_state(state)
        return result_doc

    def _view(self, plan: dict, state: dict) -> dict:
        budget = state["budget"]
        reserved = self._reserved_total(budget)
        effective_tokens_known = (
            bool(budget.get("usage_tokens_known"))
            and not budget["active_reservations"]
            and not budget["uncertain_calls"]
        )
        return {
            "root": str(self.root),
            "status": state["status"],
            "evolver_mode": plan["evolver_mode"],
            "current_round": state["current_round"],
            "max_rounds": plan["config"]["max_rounds"],
            "h0_receipt": plan["h0_receipt"],
            "selected_rule": state["selected_rule"],
            "frozen_candidate": state["frozen_candidate"],
            "holdout_claimed": state["holdout_claimed"],
            "holdout_decision": state["holdout_decision"],
            "pending_provider_job": state["pending_provider_job"],
            "stop_reason": state["stop_reason"],
            "h0_control": state["h0_control"],
            "budget": {
                **budget,
                "usage_tokens_known": effective_tokens_known,
                "reserved_units": reserved,
                "effective_remaining_units": self._effective_remaining(budget),
            },
            "rounds": list(state["rounds"]),
        }

    def frozen_config(self) -> dict:
        """Return a copy of the immutable configuration frozen in plan.json."""
        with self._lock():
            plan, _ = self._load()
            return dict(plan["config"])

    def frozen_provider_metadata(self) -> dict | None:
        """Return a copy of the immutable provider metadata frozen in plan.json."""
        with self._lock():
            plan, _ = self._load()
            meta = plan.get("provider_metadata")
            return dict(meta) if isinstance(meta, Mapping) else None

    def has_orphaned_holdout_claim(self) -> bool:
        """Return True if a durable holdout claim survived without a durable result."""
        with self._lock():
            return (
                self._holdout_claim_path.is_file()
                and not self._holdout_result_path.is_file()
            )

    def required_h0_control_repeats(self) -> int:
        """Return the minimum equal-budget H0 control repeats matching evaluated dev rounds."""
        with self._lock():
            plan, state = self._load()
            self._reconcile_durable_provider_job(plan, state)
            self._reconcile_durable_frozen_candidate(plan, state)
            return max(1, self._evaluated_dev_round_count(plan, state))

    def status(self) -> dict:
        """Read current durable controller state and remaining budget."""
        with self._lock():
            plan, state = self._load()
            self._reconcile_durable_provider_job(plan, state)
            self._reconcile_durable_frozen_candidate(plan, state)
            self._reconcile_durable_holdout(plan, state)
            return self._view(plan, state)

    def _record_usage_tokens(self, budget: dict, usage: Mapping | None) -> None:
        if usage is None:
            budget["usage_tokens_known"] = False
            return
        inp = usage.get("input_tokens")
        out = usage.get("output_tokens")
        if type(inp) is int and type(out) is int and inp >= 0 and out >= 0:
            budget["total_input_tokens"] += inp
            budget["total_output_tokens"] += out
        else:
            budget["usage_tokens_known"] = False

    def _apply_settlement(self, budget: dict, job_id: str, settlement: Mapping) -> None:
        settled = budget.setdefault("settled_job_ids", [])
        if job_id not in settled:
            kind = settlement.get("status")
            if kind == "not_created":
                budget["evolver_calls_not_created"] += 1
            elif kind == "reconciled":
                charged = settlement.get("charged_units")
                if not _finite_nonneg(charged):
                    raise ValueError("Settlement charged_units must be finite and nonnegative")
                charged_f = float(charged)
                reservation = budget["active_reservations"].get(job_id)
                if reservation is not None:
                    reserved_f = float(reservation["units"])
                    if charged_f > reserved_f + 1e-12:
                        raise ValueError(
                            f"Settlement charged_units ({charged_f}) exceeds reserved "
                            f"call_reservation_units upper bound ({reserved_f}) for {job_id}"
                        )
                if float(budget["spent_units"]) + charged_f > float(budget["total_units"]) + 1e-12:
                    raise ValueError(
                        f"Settlement charged_units ({charged_f}) would exceed frozen "
                        f"total_budget_units ({budget['total_units']})"
                    )
                budget["spent_units"] += charged_f
                budget["evolver_calls_reconciled"] += 1
                if settlement.get("usage_units_unknown"):
                    budget["usage_tokens_known"] = False
                self._record_usage_tokens(budget, settlement.get("usage"))
            else:
                raise ValueError(f"Unsupported settlement status: {kind!r}")
            settled.append(job_id)
        budget["active_reservations"].pop(job_id, None)
        budget["uncertain_calls"] = [
            item for item in budget["uncertain_calls"] if item.get("job_id") != job_id
        ]

    def _finalize_if_exhausted(self, plan: dict, state: dict) -> None:
        if state["status"] != "running":
            return
        if state.get("pending_provider_job") is not None:
            return
        config = plan["config"]
        budget = state["budget"]
        if state["current_round"] >= config["max_rounds"]:
            state["status"] = "completed_h0_retained"
            state["stop_reason"] = "max_rounds_exhausted"
            return
        if self._effective_remaining(budget) + 1e-12 < float(config["call_reservation_units"]):
            state["status"] = "completed_h0_retained"
            state["stop_reason"] = "budget_exhausted"

    def run_h0_control(
        self,
        *,
        evaluate_h0_control: Callable[[int], Mapping],
        min_repeats: int | None = None,
    ) -> dict:
        """Run equal-budget repeated H0-vs-H0 control comparisons on development suite."""
        with self._lock():
            plan, state = self._load()
            self._reconcile_durable_provider_job(plan, state)
            self._reconcile_durable_frozen_candidate(plan, state)
            ctrl = state["h0_control"]
            target = int(ctrl["target_repeats"])
            if min_repeats is not None and int(min_repeats) > target:
                target = int(min_repeats)
                ctrl["target_repeats"] = target
            while ctrl["repeats_completed"] < target:
                repeat_idx = ctrl["repeats_completed"] + 1
                report = dict(evaluate_h0_control(repeat_idx))
                self._validate_dev_report_binding(plan, report, label="H0 control report")
                cand = report.get("summary", {}).get("candidate", {})
                status = report.get("conclusion", {}).get("status")
                consistent = (
                    status == "no_change"
                    and cand.get("exact_replay_consistent") is True
                    and cand.get("safety_gates_passed") is True
                )
                repeat_path = self.root / "h0_control" / f"repeat-{repeat_idx:04d}.json"
                atomic_write_json(repeat_path, report)
                ctrl["repeat_records"].append({
                    "repeat": repeat_idx,
                    "conclusion_status": status,
                    "top_k_hit_rate": cand.get("top_k_hit_rate"),
                    "exact_replay_consistent": cand.get("exact_replay_consistent"),
                    "safety_gates_passed": cand.get("safety_gates_passed"),
                    "consistent": consistent,
                    "report_path": f"h0_control/repeat-{repeat_idx:04d}.json",
                })
                ctrl["repeats_completed"] = repeat_idx
                ctrl["all_consistent"] = ctrl["repeats_completed"] >= 1 and all(
                    rec.get("consistent") is True for rec in ctrl["repeat_records"]
                )
                self._save_state(state)
            return dict(ctrl)

    def _evaluate_proposal_in_round(
        self,
        *,
        plan: dict,
        state: dict,
        round_index: int,
        round_dir: Path,
        delivery_receipt: dict,
        proposal: object,
        validate_proposal: Callable[[object, Mapping, Mapping], dict],
        build_candidate: Callable[[Mapping], dict],
        weight_key_for: Callable[[Mapping], str],
        evaluate_development: Callable[[Mapping], dict],
        select_development: Callable[[Mapping], dict],
        check_rerun: Callable[[Mapping, Mapping], dict],
    ) -> dict:
        record: dict = {
            "round": round_index,
            "delivery_context_sha256": delivery_receipt["context_sha256"],
            "delivered_evidence_count": len(delivery_receipt["delivered_evidence"]),
            "omitted_evidence_count": len(delivery_receipt["omitted_evidence"]),
        }
        atomic_write_json(round_dir / "proposal.json", {"proposal": proposal})

        try:
            validated = validate_proposal(proposal, plan["h0_receipt"], delivery_receipt)
            candidate_receipt = build_candidate(validated)
        except ValueError as exc:
            record.update({
                "outcome": "proposal_rejected",
                "reason": str(exc),
                "dev_evaluated": False,
            })
            state["rounds"].append(record)
            state["current_round"] = round_index
            self._finalize_if_exhausted(plan, state)
            self._save_state(state)
            return record

        wkey = weight_key_for(candidate_receipt["weights"])
        record.update({
            "candidate_id": candidate_receipt["id"],
            "candidate_config_sha256": candidate_receipt["config_sha256"],
            "weight_overrides": validated["weight_overrides"],
            "hypothesis": validated["hypothesis"],
            "cited_evidence": validated["cited_evidence"],
        })
        if wkey in state["tried_weight_keys"]:
            record.update({
                "outcome": "duplicate_skipped",
                "reason": "weight_vector_already_tried",
                "dev_evaluated": False,
            })
            state["rounds"].append(record)
            state["current_round"] = round_index
            self._finalize_if_exhausted(plan, state)
            self._save_state(state)
            return record

        state["tried_weight_keys"].append(wkey)
        dev_report = evaluate_development(candidate_receipt)
        self._validate_dev_report_binding(plan, dev_report, label="Evaluated development report")
        atomic_write_json(round_dir / "dev_report.json", dev_report)
        dev_sel = select_development(dev_report)
        record.update({
            "dev_evaluated": True,
            "dev_conclusion": dev_report.get("conclusion", {}).get("status"),
            "dev_top_k_hit_rate": dev_report.get("summary", {}).get("candidate", {}).get(
                "top_k_hit_rate"
            ),
            "dev_delta_top_k_hit_rate": (dev_report.get("delta") or {}).get("top_k_hit_rate"),
            "dev_selection": dev_sel,
        })

        if dev_sel["decision"] != "advance_to_rerun":
            record.update({
                "outcome": "dev_retained_h0",
                "reason": dev_sel["reason"],
            })
            state["rounds"].append(record)
            state["current_round"] = round_index
            self._finalize_if_exhausted(plan, state)
            self._save_state(state)
            return record

        rerun_report = evaluate_development(candidate_receipt)
        self._validate_dev_report_binding(plan, rerun_report, label="Rerun development report")
        atomic_write_json(round_dir / "rerun_report.json", rerun_report)
        rerun_decision = check_rerun(dev_report, rerun_report)
        record["rerun_decision"] = rerun_decision
        if rerun_decision["decision"] != "freeze_for_holdout":
            record.update({
                "outcome": "rerun_retained_h0",
                "reason": rerun_decision["reason"],
            })
            state["rounds"].append(record)
            state["current_round"] = round_index
            self._finalize_if_exhausted(plan, state)
            self._save_state(state)
            return record

        record.update({
            "outcome": "frozen_for_holdout",
            "reason": rerun_decision["reason"],
        })
        frozen_record: dict = {
            "schema_version": SCHEMA_VERSION,
            "plan_digest": state["plan_digest"],
            "round": round_index,
            "candidate_receipt": dict(candidate_receipt),
            "proposal": validated,
            "dev_top_k_hit_rate": record["dev_top_k_hit_rate"],
            "dev_report_path": f"rounds/round-{round_index:04d}/dev_report.json",
            "rerun_report_path": f"rounds/round-{round_index:04d}/rerun_report.json",
            "weight_key": wkey,
            "round_record": dict(record),
        }
        if plan.get("evolver_mode") == "deterministic":
            frozen_record["deterministic_charge"] = {
                "job_id": f"deterministic-r{round_index:04d}",
                "round": round_index,
                "charged_units": float(plan["config"]["call_reservation_units"]),
            }
        durable_write_json(self._frozen_candidate_path, frozen_record, exclusive=True)
        state["frozen_candidate"] = frozen_record
        state["status"] = "ready_for_holdout"
        state["rounds"].append(record)
        state["current_round"] = round_index
        self._save_state(state)
        return record

    def run_round(
        self,
        *,
        evidence_items: Sequence[Mapping],
        validate_proposal: Callable[[object, Mapping, Mapping], dict],
        build_candidate: Callable[[Mapping], dict],
        weight_key_for: Callable[[Mapping], str],
        evaluate_development: Callable[[Mapping], dict],
        select_development: Callable[[Mapping], dict],
        check_rerun: Callable[[Mapping, Mapping], dict],
        propose_deterministic: Callable[
            [Mapping, Mapping, Sequence[str], Mapping, Mapping, int], dict | None
        ] | None = None,
        provider: Callable[[str, str, Mapping, int], Mapping] | None = None,
        prompt_builder: Callable[[str, Mapping, Mapping, int], str] | None = None,
    ) -> dict:
        """Execute one bounded evolution round (deterministic control or LLM provider)."""
        with self._lock():
            plan, state = self._load()
            self._reconcile_durable_provider_job(plan, state)
            self._reconcile_durable_frozen_candidate(plan, state)
            self._reconcile_durable_holdout(plan, state)

            if state["holdout_claimed"]:
                raise ValueError("Cannot run evolution rounds after held-out suite is claimed")
            if state["pending_provider_job"] is not None:
                raise ValueError(
                    "An interrupted provider call is still pending reconciliation; "
                    "reconcile it before starting a new round"
                )
            if state["status"] != "running":
                raise ValueError(
                    f"Evolution controller is not running (status={state['status']!r})"
                )
            self._finalize_if_exhausted(plan, state)
            if state["status"] != "running":
                self._save_state(state)
                return {"outcome": state["status"], "reason": state["stop_reason"]}

            round_index = state["current_round"] + 1
            round_dir = self.root / "rounds" / f"round-{round_index:04d}"
            round_dir.mkdir(parents=True, exist_ok=True)
            config = plan["config"]
            context_text, delivery_receipt = pack_analyzer_evolver_context(
                evidence_items,
                parent_receipt=plan["h0_receipt"],
                space_document=plan["space_document"],
                context_bytes=int(config["context_bytes"]),
                development_split=config["development_split"],
                prior_rounds=state["rounds"],
            )
            _atomic_write_text(round_dir / "context.txt", context_text)
            atomic_write_json(round_dir / "delivery_receipt.json", delivery_receipt)

            budget = state["budget"]
            reserve_units = float(config["call_reservation_units"])

            if plan["evolver_mode"] == "deterministic":
                if propose_deterministic is None:
                    raise ValueError("Deterministic mode requires propose_deterministic callback")
                proposal = propose_deterministic(
                    plan["space_document"],
                    plan["h0_receipt"]["weights"],
                    list(state["tried_weight_keys"]),
                    delivery_receipt,
                    plan["h0_receipt"],
                    round_index,
                )
                if proposal is None:
                    state["status"] = "completed_h0_retained"
                    state["stop_reason"] = "search_space_exhausted"
                    self._save_state(state)
                    return {
                        "round": round_index,
                        "outcome": "search_space_exhausted",
                        "reason": "search_space_exhausted",
                    }
                det_job_id = f"deterministic-r{round_index:04d}"
                settled_ids = budget.setdefault("settled_job_ids", [])
                if det_job_id not in settled_ids:
                    budget["evolver_calls_submitted"] += 1
                    budget["evolver_calls_reconciled"] += 1
                    budget["spent_units"] += reserve_units
                    settled_ids.append(det_job_id)
                return self._evaluate_proposal_in_round(
                    plan=plan,
                    state=state,
                    round_index=round_index,
                    round_dir=round_dir,
                    delivery_receipt=delivery_receipt,
                    proposal=proposal,
                    validate_proposal=validate_proposal,
                    build_candidate=build_candidate,
                    weight_key_for=weight_key_for,
                    evaluate_development=evaluate_development,
                    select_development=select_development,
                    check_rerun=check_rerun,
                )

            # Online provider mode routed through _agent_sessions.py with reservation & recovery.
            if provider is None:
                raise ValueError("Provider mode requires a provider callable")
            prompt_text = (
                prompt_builder(
                    context_text, plan["h0_receipt"], plan["space_document"], round_index
                )
                if prompt_builder is not None
                else context_text
            )
            job_dir = round_dir / "agent_job"
            meta = plan.get("provider_metadata") or {}
            prepared = prepare_agent_session(
                job_dir,
                prompt=prompt_text,
                workspace=self.root,
                title=f"analyzer-evolve-r{round_index:04d}",
                max_seconds=_DEFAULT_SESSION_MAX_SECONDS,
                model=meta.get("model"),
                effort=meta.get("effort"),
                task_reference=f"analyzer-evolve:{state['plan_digest'][:12]}:r{round_index}",
                frozen_inputs=(round_dir / "delivery_receipt.json",),
            )
            job_id = prepared["job_id"]
            # Persist budget reservation and pending job BEFORE single-create dispatch
            # so any interruption at or after dispatch retains the reservation durably.
            budget["active_reservations"][job_id] = {
                "round": round_index,
                "units": reserve_units,
                "reserved_at": time.time(),
            }
            state["pending_provider_job"] = {
                "round": round_index,
                "job_id": job_id,
                "job_dir": f"rounds/round-{round_index:04d}/agent_job",
                "delivery_receipt_path": f"rounds/round-{round_index:04d}/delivery_receipt.json",
                "reserved_units": reserve_units,
            }
            self._save_state(state)

            dispatched = dispatch_agent_session(job_dir)
            if not dispatched.get("may_create"):
                raise ValueError("Agent session refused single-create dispatch")

            budget["evolver_calls_submitted"] += 1
            self._save_state(state)

            try:
                response = provider(job_id, prompt_text, delivery_receipt, round_index)
            except ProviderNotCreatedError as exc:
                err_code = _sanitize_error_code(
                    getattr(exc, "code", None), default="provider_not_created",
                )
                err_type = type(exc).__name__
                obs_path = round_dir / "provider_not_created.json"
                atomic_write_json(obs_path, {
                    "state": "failed",
                    "host": "provider",
                    "creation_outcome": "not_created",
                    "native_receipt": {
                        "job_id": job_id,
                        "error_code": err_code,
                        "error_type": err_type,
                    },
                })
                record_agent_session(job_dir, observation=obs_path)
                settlement = {
                    "schema_version": SCHEMA_VERSION,
                    "job_id": job_id,
                    "status": "not_created",
                    "charged_units": 0.0,
                    "reason": err_code,
                    "error_code": err_code,
                    "error_type": err_type,
                }
                durable_write_json(round_dir / "settlement.json", settlement, exclusive=True)
                self._apply_settlement(budget, job_id, settlement)
                state["pending_provider_job"] = None
                record = {
                    "round": round_index,
                    "outcome": "provider_not_created",
                    "reason": err_code,
                    "error_code": err_code,
                    "error_type": err_type,
                    "dev_evaluated": False,
                }
                state["rounds"].append(record)
                state["current_round"] = round_index
                self._finalize_if_exhausted(plan, state)
                self._save_state(state)
                return record
            except Exception as exc:
                # Interrupted after dispatch: reservation stays held in active_reservations!
                # Never persist raw exception messages, which may embed HTTP headers or secrets.
                err_code, err_type, http_status = _classify_provider_exception(exc)
                uncertain_entry: dict = {
                    "job_id": job_id,
                    "round": round_index,
                    "reserved_units": reserve_units,
                    "error_code": err_code,
                    "error_type": err_type,
                    "error": f"{err_code} ({err_type})",
                }
                if http_status is not None:
                    uncertain_entry["http_status"] = http_status
                budget["uncertain_calls"].append(uncertain_entry)
                self._save_state(state)
                interrupted_rec: dict = {
                    "round": round_index,
                    "job_id": job_id,
                    "outcome": "provider_call_interrupted",
                    "reason": err_code,
                    "error_code": err_code,
                    "error_type": err_type,
                    "reservation_held": True,
                    "dev_evaluated": False,
                }
                if http_status is not None:
                    interrupted_rec["http_status"] = http_status
                return interrupted_rec

            if not isinstance(response, Mapping) or "proposal" not in response:
                budget["uncertain_calls"].append({
                    "job_id": job_id,
                    "round": round_index,
                    "reserved_units": reserve_units,
                    "error": "Malformed provider response missing proposal",
                })
                self._save_state(state)
                return {
                    "round": round_index,
                    "job_id": job_id,
                    "outcome": "provider_call_interrupted",
                    "reason": "Malformed provider response missing proposal",
                    "reservation_held": True,
                    "dev_evaluated": False,
                }

            native_sid = str(response.get("session_id") or f"provider-{uuid.uuid4().hex[:12]}")
            bind_receipt_path = round_dir / "provider_bind_receipt.json"
            atomic_write_json(bind_receipt_path, {
                "host": "provider",
                "session_id": native_sid,
                "round": round_index,
            })
            bind_agent_session(
                job_dir, host="provider", session_id=native_sid, receipt=bind_receipt_path,
            )
            obs_path = round_dir / "provider_observation.json"
            obs_payload: dict = {
                "state": "completed",
                "host": "provider",
                "session_id": native_sid,
                "host_id": None,
                "native_receipt": {
                    "job_id": job_id,
                    "session_id": native_sid,
                    "round": round_index,
                },
            }
            usage = response.get("usage")
            if (
                isinstance(usage, Mapping)
                and type(usage.get("input_tokens")) is int
                and type(usage.get("output_tokens")) is int
            ):
                obs_payload["usage_scope"] = "session_total"
                obs_payload["usage"] = dict(usage)
            atomic_write_json(obs_path, obs_payload)
            record_agent_session(job_dir, observation=obs_path)
            _ = agent_session_status(job_dir, read_only=True)

            raw_charged = response.get("charged_units", reserve_units)
            if raw_charged is None:
                charged = reserve_units
            elif not _finite_nonneg(raw_charged) or float(raw_charged) > reserve_units + 1e-12:
                err_msg = (
                    f"Provider charged_units ({raw_charged!r}) violates reserved "
                    f"call_reservation_units upper bound ({reserve_units})"
                )
                budget["uncertain_calls"].append({
                    "job_id": job_id,
                    "round": round_index,
                    "reserved_units": reserve_units,
                    "error": err_msg,
                })
                self._save_state(state)
                raise ValueError(err_msg)
            else:
                charged = float(raw_charged)
            settlement = {
                "schema_version": SCHEMA_VERSION,
                "job_id": job_id,
                "status": "reconciled",
                "charged_units": float(charged),
                "usage": dict(usage) if isinstance(usage, Mapping) else None,
                "usage_units_unknown": not isinstance(usage, Mapping),
            }
            durable_write_json(round_dir / "settlement.json", settlement, exclusive=True)
            self._apply_settlement(budget, job_id, settlement)
            state["pending_provider_job"] = None
            return self._evaluate_proposal_in_round(
                plan=plan,
                state=state,
                round_index=round_index,
                round_dir=round_dir,
                delivery_receipt=delivery_receipt,
                proposal=response["proposal"],
                validate_proposal=validate_proposal,
                build_candidate=build_candidate,
                weight_key_for=weight_key_for,
                evaluate_development=evaluate_development,
                select_development=select_development,
                check_rerun=check_rerun,
            )

    def reconcile_provider_call(
        self,
        *,
        outcome: str,
        charged_units: float | None = None,
        usage: Mapping | None = None,
        proposal: object | None = None,
        reason: str = "reconciled",
        validate_proposal: Callable[[object, Mapping, Mapping], dict] | None = None,
        build_candidate: Callable[[Mapping], dict] | None = None,
        weight_key_for: Callable[[Mapping], str] | None = None,
        evaluate_development: Callable[[Mapping], dict] | None = None,
        select_development: Callable[[Mapping], dict] | None = None,
        check_rerun: Callable[[Mapping, Mapping], dict] | None = None,
    ) -> dict:
        """Settle an interrupted provider call without losing or double-counting its budget."""
        if outcome not in ("not_created", "reconciled"):
            raise ValueError(f"Unsupported reconciliation outcome: {outcome!r}")
        with self._lock():
            plan, state = self._load()
            self._reconcile_durable_provider_job(plan, state)
            pending = state.get("pending_provider_job")
            if pending is None:
                raise ValueError("No pending interrupted provider call to reconcile")

            job_id = pending["job_id"]
            round_index = int(pending["round"])
            round_dir = self.root / "rounds" / f"round-{round_index:04d}"
            settlement_path = round_dir / "settlement.json"
            if settlement_path.is_file():
                settlement = json.loads(settlement_path.read_text(encoding="utf-8"))
            else:
                if outcome == "not_created":
                    actual_charged = 0.0
                else:
                    reserved_bound = float(pending["reserved_units"])
                    actual_charged = (
                        reserved_bound
                        if charged_units is None
                        else float(charged_units)
                    )
                    if not _finite_nonneg(actual_charged):
                        raise ValueError("charged_units must be finite and nonnegative")
                    if actual_charged > reserved_bound + 1e-12:
                        raise ValueError(
                            f"charged_units ({actual_charged}) exceeds reserved "
                            f"call_reservation_units upper bound ({reserved_bound})"
                        )
                settlement = {
                    "schema_version": SCHEMA_VERSION,
                    "job_id": job_id,
                    "status": outcome,
                    "charged_units": actual_charged,
                    "usage": dict(usage) if isinstance(usage, Mapping) else None,
                    "usage_units_unknown": outcome == "reconciled" and not isinstance(
                        usage, Mapping
                    ),
                    "reason": reason,
                }
                durable_write_json(settlement_path, settlement, exclusive=True)

            self._apply_settlement(state["budget"], job_id, settlement)
            state["pending_provider_job"] = None

            if outcome == "reconciled" and proposal is not None:
                if any(
                    cb is None
                    for cb in (
                        validate_proposal,
                        build_candidate,
                        weight_key_for,
                        evaluate_development,
                        select_development,
                        check_rerun,
                    )
                ):
                    raise ValueError(
                        "Reconciling with a recovered proposal requires evaluation callbacks"
                    )
                delivery_receipt = json.loads(
                    (self.root / pending["delivery_receipt_path"]).read_text(encoding="utf-8")
                )
                return self._evaluate_proposal_in_round(
                    plan=plan,
                    state=state,
                    round_index=round_index,
                    round_dir=round_dir,
                    delivery_receipt=delivery_receipt,
                    proposal=proposal,
                    validate_proposal=validate_proposal,
                    build_candidate=build_candidate,
                    weight_key_for=weight_key_for,
                    evaluate_development=evaluate_development,
                    select_development=select_development,
                    check_rerun=check_rerun,
                )

            record = {
                "round": round_index,
                "job_id": job_id,
                "outcome": f"reconciled_{outcome}",
                "reason": reason,
                "dev_evaluated": False,
            }
            state["rounds"].append(record)
            state["current_round"] = round_index
            self._finalize_if_exhausted(plan, state)
            self._save_state(state)
            return record

    def evaluate_holdout(
        self,
        *,
        evaluate_heldout: Callable[[Mapping], dict],
        evaluate_gate: Callable[[Mapping], dict],
    ) -> dict:
        """Consume the single-use held-out gate once for the frozen candidate."""
        with self._lock():
            plan, state = self._load()
            self._reconcile_durable_provider_job(plan, state)
            self._reconcile_durable_frozen_candidate(plan, state)
            self._reconcile_durable_holdout(plan, state)

            if state["holdout_claimed"] or self._holdout_claim_path.exists():
                raise ValueError("Held-out suite has already been claimed (single-use gate)")
            if state["status"] != "ready_for_holdout" or state["frozen_candidate"] is None:
                raise ValueError(
                    f"Held-out evaluation requires status='ready_for_holdout' "
                    f"(got {state['status']!r})"
                )

            dev_eval_count = self._evaluated_dev_round_count(plan, state)
            required_h0_repeats = max(1, dev_eval_count)
            ctrl = state["h0_control"]
            if (
                int(ctrl.get("repeats_completed", 0)) < required_h0_repeats
                or ctrl.get("all_consistent") is not True
            ):
                raise ValueError(
                    f"Equal-budget repeated H0 control requires at least {required_h0_repeats} "
                    f"consistent H0 repeat(s) before held-out acceptance "
                    f"(completed={ctrl.get('repeats_completed')}, "
                    f"all_consistent={ctrl.get('all_consistent')})"
                )

            frozen = state["frozen_candidate"]
            claim = {
                "schema_version": SCHEMA_VERSION,
                "plan_digest": state["plan_digest"],
                "claimed_at": time.time(),
                "candidate_receipt": dict(frozen["candidate_receipt"]),
            }
            # Persist single-use lock BEFORE calling evaluate_heldout.
            durable_write_json(self._holdout_claim_path, claim, exclusive=True)
            state["holdout_claimed"] = True
            self._save_state(state)

            try:
                holdout_report = evaluate_heldout(frozen["candidate_receipt"])
                expected_hold_sha = plan.get("heldout_suite_sha256")
                if expected_hold_sha is not None:
                    hold_meta = (
                        holdout_report.get("metadata")
                        if isinstance(holdout_report, Mapping)
                        else None
                    )
                    actual_hold_sha = (
                        hold_meta.get("suite_sha256") if isinstance(hold_meta, Mapping) else None
                    )
                    if actual_hold_sha != expected_hold_sha:
                        raise ValueError(
                            f"Evaluated held-out suite SHA-256 ({actual_hold_sha!r}) "
                            f"disagrees with frozen plan ({expected_hold_sha!r})"
                        )
                gate = evaluate_gate(holdout_report)
            except Exception as exc:
                gate = {
                    "decision": "retain_h0",
                    "reason": "holdout_evaluation_error",
                    "error": f"{type(exc).__name__}: {exc}",
                    "scope": "offline_cpu_paired_profile_only",
                    "inference": "descriptive_only",
                    "is_formal_pass": False,
                }
                holdout_report = None

            selected = (
                dict(frozen["candidate_receipt"])
                if gate.get("decision") == "accept_h1"
                else dict(plan["h0_receipt"])
            )
            result_doc = {
                "schema_version": SCHEMA_VERSION,
                "claim": claim,
                "gate": dict(gate),
                "selected_rule": selected,
                "holdout_report": holdout_report,
            }
            durable_write_json(self._holdout_result_path, result_doc, exclusive=True)
            durable_write_json(self._selected_policy_path, selected, exclusive=True)

            state["holdout_decision"] = dict(gate)
            state["selected_rule"] = selected
            if gate.get("decision") == "accept_h1":
                state["status"] = "accepted_h1"
                state["stop_reason"] = None
            else:
                state["status"] = "completed_h0_retained"
                state["stop_reason"] = gate.get("reason")
            self._save_state(state)
            return result_doc


__all__ = [
    "AnalyzerEvolutionController",
    "ProviderNotCreatedError",
    "SCHEMA_VERSION",
    "pack_analyzer_evolver_context",
]
