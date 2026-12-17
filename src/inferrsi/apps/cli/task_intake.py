"""intake/v1 CLI: evaluate, answer and summarize confirmation records.

The contract lives in ``inferrsi.apps.cli.intake_contract``. This module loads the
versioned per-task spec and the record file, applies the pure contract
functions and writes the record back. It starts nothing and measures nothing;
``execution`` stays ``not started`` until an existing operation is authorized.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import uuid
from contextlib import suppress
from importlib.resources import files
from pathlib import Path

from ...knowledge.atomic.generation import InstalledGeneration
from ...knowledge.atomic.reader import AtomicReader
from ..storage._staging import create_staging_file, ensure_output_parent
from ..storage.artifacts import file_lock
from . import intake_contract as intake

_SCHEMA_RESOURCE = "references/intake.json"
_TASKS_SOURCE = "src/inferrsi/knowledge/data/skill_library/tasks/"


def _spec_root() -> Path:
    return Path(str(files("inferrsi").joinpath("knowledge", "data", "skill_library", "tasks")))


def spec_path(task: str) -> Path:
    return _spec_root() / task / "intake.json"


def _sealed_spec(task: str, generation: InstalledGeneration) -> dict:
    reference = generation.tasks.get(task)
    if reference is None:
        raise intake.IntakeError("unknown_task", f"No installed task composition for {task}")
    reader = AtomicReader(generation, permits=lambda _pin, operation: operation == "read")
    delivery = reader.read_selection(
        reference, revision=generation.compositions[reference]["revision"], layer="L3",
        resource=_SCHEMA_RESOURCE, max_bytes=sys.maxsize, context={},
    )
    if delivery.receipt["status"] != "delivered" or len(delivery.bodies) != 1:
        raise intake.IntakeError("unavailable_spec", f"No sealed intake schema for {task}")
    (body,) = delivery.bodies
    (receipt,) = delivery.receipt["delivered"]
    if (receipt["source_path"] != f"{_TASKS_SOURCE}{task}/intake.json"
            or receipt["source_range_verification"] != "verified_at_build"
            or receipt["source_byte_range"] != [0, len(body)]
            or receipt["source"]["sha256"] != receipt["sha256"]):
        raise intake.IntakeError("unavailable_spec", f"Unverified sealed intake schema for {task}")
    try:
        spec = intake.load_spec(json.loads(body))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise intake.IntakeError("invalid_spec", f"{task}/intake.json: {exc}") from exc
    if spec["task"] != task:
        raise intake.IntakeError("invalid_spec", f"Sealed intake schema belongs to {spec['task']}")
    return spec


def load_spec(task: str) -> dict:
    try:
        generation = InstalledGeneration.from_package(release_default=True)
    except (KeyError, OSError, ValueError) as exc:
        raise intake.IntakeError("unavailable_generation", str(exc)) from exc
    if generation is not None:
        return _sealed_spec(task, generation)
    path = spec_path(task)
    if not path.is_file():
        raise intake.IntakeError("unknown_task", f"No intake spec is packaged for {task}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise intake.IntakeError("invalid_spec", f"{task}/intake.json: {exc}") from exc
    return intake.load_spec(data)


def read_record(path: Path) -> dict:
    try:
        raw = Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        raise intake.IntakeError(
            "unreadable_record", f"cannot read {path}: {exc.strerror or exc}") from exc
    try:
        record = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise intake.IntakeError("invalid_record", f"{path}: {exc}") from exc
    if not isinstance(record, dict):
        raise intake.IntakeError("invalid_record", f"{path}: record must be an object")
    return record


def _payload(record: dict) -> str:
    return json.dumps(record, ensure_ascii=False, indent=2) + "\n"


def write_record(path: Path, record: dict) -> str:
    """Write the record atomically; return the sha256 of the written bytes."""
    path = Path(path)
    ensure_output_parent(path)
    raw = _payload(record).encode("utf-8")
    descriptor, temp = create_staging_file(path, path.name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(raw)
        os.replace(temp, path)
    except BaseException:
        with suppress(OSError):
            temp.unlink()
        raise
    return hashlib.sha256(raw).hexdigest()


def frozen_values(path: Path) -> dict:
    """Acceptance values stated by a frozen gate task file, keyed by spec path."""
    values, _ = _frozen_snapshot(path)
    return values


def _frozen_snapshot(path: Path) -> tuple[dict, str]:
    from . import task_input

    preview = task_input.preview(path, include_source_digest=True)
    if not preview["valid"]:
        first = preview["errors"][0]
        raise intake.IntakeError(
            "invalid_frozen", f"frozen gate record: {first['field']} {first['message']}")
    acceptance = preview["task"]["acceptance"]
    values = {f"acceptance.{name}": value for name, value in acceptance.items()
              if name != "reference" and preview["sources"][f"acceptance.{name}"] == "yaml"}
    return values, preview["source_sha256"]


def parse_sets(items: list[str]) -> dict:
    values = {}
    for item in items:
        path, separator, value = item.partition("=")
        if not separator or not path.strip():
            raise intake.IntakeError("invalid_set", f"--set expects PATH=VALUE, got {item!r}")
        values[path.strip()] = value
    return values


def _persist(path: Path, record: dict, view: dict) -> None:
    for path_key, field in record["fields"].items():
        field["status"] = view["fields"][path_key]["status"]
    record["open_questions"] = view["questions"]
    record["blockers"] = view["blockers"]
    record["conflicts"] = view["conflicts"]
    record["allowed_next"] = view["allowed_next"]
    record["complete"] = view["complete"]
    write_record(path, record)


def _evaluate_gate(record: dict, spec: dict, frozen_path: Path | None,
                   *, selecting_reference: bool) -> tuple[dict, dict | None]:
    snapshot = record.get("selected_gate")
    selected_path = None
    if snapshot:
        selected_path = Path(record.get("selected_gate_file", snapshot["reference"]))
    if frozen_path is None:
        frozen_path = selected_path
    frozen, source_digest = _frozen_snapshot(frozen_path) if frozen_path else (None, None)
    reference = intake.selected_reference(record)
    reference_path = selected_path or (Path(reference) if reference else None)
    if frozen_path and reference and reference_path.resolve() == frozen_path.resolve():
        snapshot = {"reference": reference, "values": frozen, "sha256": source_digest}
        if selecting_reference:
            record["selected_gate"] = snapshot
            record["selected_gate_file"] = str(frozen_path.resolve())
        if record.get("selected_gate") == snapshot:
            matching = {}
            for field in spec["fields"]:
                key = field["path"]
                entry = record["fields"].get(key, {})
                if key in frozen and entry.get("status") != "conflicting":
                    if entry.get("value") in (None, frozen[key]):
                        matching[key] = frozen[key]
            record = intake.set_fields(record, spec, matching, source="frozen_gate")
        else:
            record.pop("selected_gate", None)
            record.pop("selected_gate_file", None)
            record.pop("brief_decision", None)
            record.pop("campaign_launch", None)
            record["fields"][intake.REFERENCE] = {
                "value": reference, "source": "repo_inspection", "status": "assumed",
            }
            record["revision"] += 1
    return record, frozen


def _evaluate_and_save(path: Path, record: dict, spec: dict, frozen_path: Path | None,
                       *, selecting_reference: bool, require_approved_brief: bool = False) -> dict:
    record, frozen = _evaluate_gate(record, spec, frozen_path,
                                    selecting_reference=selecting_reference)
    view = intake.evaluate(record, spec, frozen=frozen)
    if require_approved_brief and view["brief_review"] != "approved":
        raise intake.IntakeError("stale_answer", "Present the current task brief before answering")
    _persist(path, record, view)
    return view


def evaluate_command(args) -> dict:
    record_path = Path(args.record)
    existing = record_path.is_file()
    if existing:
        record = read_record(record_path)
    else:
        if not args.task:
            raise intake.IntakeError(
                "missing_task", "the record does not exist yet; pass --task")
        record = intake.new_record(args.task, record_id="intake-" + uuid.uuid4().hex[:12])
    if args.task and args.task != record["task"]:
        raise intake.IntakeError(
            "task_mismatch", f"the record already records {record['task']}, not {args.task}")
    spec = load_spec(record["task"])
    record = intake.reconcile_record(record, spec)
    values = parse_sets(args.set)
    selecting = intake.REFERENCE in values and args.source in ("prompt", "grilling_brief")
    bind_file = selecting and not existing
    if existing and selecting and intake.selected_reference(record) != values[intake.REFERENCE]:
        if intake.evaluate(record, spec)["brief_review"] != "changes_requested":
            raise intake.IntakeError("user_answer_required",
                                     "Use the reference question to record the user's reply")
        previous = intake.selected_reference(record)
        record["fields"] = {key: entry for key, entry in record["fields"].items()
                            if key != intake.REFERENCE and not (
                                previous and entry.get("authority_reference") == previous)}
        record.pop("selected_gate", None)
        record.pop("selected_gate_file", None)
        bind_file = True
    if values:
        record = intake.set_fields(record, spec, values, source=args.source)
    return _evaluate_and_save(record_path, record, spec, args.frozen,
                              selecting_reference=bind_file)


def answer_command(args) -> dict:
    record_path = Path(args.record)
    record = read_record(record_path)
    spec = load_spec(record["task"])
    approving_file_brief = (
        args.value == "approve" and not args.unknown
        and args.question.startswith(intake.BRIEF_QUESTION_PREFIX)
        and record.get("selected_gate") is not None
    )
    record = intake.answer(record, spec, question_id=args.question,
                           value=args.value, unknown=bool(args.unknown))
    selected = record["fields"].get(intake.REFERENCE, {}).get("source") == f"answer:{args.question}"
    # The approval applies to the gate already selected in the brief.
    frozen_path = None if approving_file_brief else args.frozen
    return _evaluate_and_save(record_path, record, spec, frozen_path, selecting_reference=selected,
                              require_approved_brief=approving_file_brief)


def summary_command(args) -> dict:
    record = read_record(Path(args.record))
    spec = load_spec(record["task"])
    record, frozen = _evaluate_gate(record, spec, args.frozen, selecting_reference=False)
    return intake.summary(record, spec, frozen=frozen)


def campaign_gate(path: Path, *, expected_task: str = "task-performance",
                  frozen: dict | None = None, record: dict | None = None) -> tuple[dict, dict]:
    """Evaluate the supplied or on-disk record for ``session start project``.

    Never starts or measures anything. The caller retains the returned record, so the
    bytes kept next to the campaign are the ones this gate evaluated.
    """
    if record is None:
        record = read_record(Path(path))
    if record.get("task") != expected_task:
        raise intake.IntakeError(
            "task_mismatch", f"{path} records {record.get('task')}, not {expected_task}")
    spec = load_spec(expected_task)
    record = intake.reconcile_record(record, spec)
    record, selected = _evaluate_gate(record, spec, None, selecting_reference=False)
    view = intake.evaluate(record, spec, frozen=frozen if frozen is not None else selected)
    return {
        "status": "ready" if view["complete"] else "blocked",
        "task": expected_task,
        "record": str(path),
        "revision": record["revision"],
        "complete": view["complete"],
        "questions": view["questions"],
        "brief_review": view["brief_review"],
        "task_brief": view["task_brief"],
        "blockers": view["blockers"],
        "conflicts": view["conflicts"],
        "allowed_next": view["allowed_next"],
        "execution": "not started",
    }, record


def prepare_launch(path, record, launch):
    if record.get("campaign_launch") != launch:
        record["campaign_launch"] = launch
        record.pop("brief_decision", None)
        record["revision"] += 1
    view = _evaluate_and_save(path, record, load_spec(record["task"]), None,
                              selecting_reference=False)
    return {**view, "status": "prepared", "execution": "not started"}


def attach_record(session_dir: Path, record: dict, gate: dict) -> dict:
    """Retain the gated record in the campaign directory and name its digest."""
    digest = write_record(Path(session_dir) / "intake.json", record)
    return {"intake": {
        "record": "intake.json",
        "task": record["task"],
        "revision": record["revision"],
        "sha256": digest,
        "brief_id": gate["task_brief"]["id"],
        "gate": gate["status"],
    }}


def _render_brief(view: dict) -> list[str]:
    brief = view["task_brief"]
    if not brief:
        return []
    candidate_lines = []
    for stage in brief.get("candidate_stages", [brief]):
        if "stage_id" in stage:
            candidate_lines.append(f"Stage {stage['stage_id']}")
        if "candidate_gains" in stage:
            gains = ", ".join(stage["candidate_gains"])
            candidate_lines.append(f"Candidate gain (at least one): {gains}")
        if "candidate_prefilter" in stage:
            candidate_lines.append(
                f"Additional candidate prefilter: {stage['candidate_prefilter']}"
            )
    return [f"Task brief (revision {brief['revision']}, {view['brief_review']})",
            f"Performance target: {brief['performance_target']}",
            *(f"Required for final retest: {minimum}" for minimum in brief.get("final_minima", [])),
            *candidate_lines,
            f"Accuracy on {brief['benchmark']}: {brief['quality_gate']}",
            *([f"Box screening: {brief['box_screening']['summary']}"]
              if "box_screening" in brief else []),
            *([brief["box_round"]["summary"]] if "box_round" in brief else []),
            *([f"Frozen gate SHA-256 {brief['frozen_gate_sha256']}"]
              if "frozen_gate_sha256" in brief else []),
            *(f"  {key}: {value}" for key, value in brief["conditions"].items()),
            *([json.dumps(brief["campaign_launch"], ensure_ascii=False, indent=2)]
              if "campaign_launch" in brief else [])]


def _render_questions(view: dict) -> list[str]:
    lines = []
    if view["questions"]:
        lines.append("Ask the user the following questions using the host question-card tool. "
                     "Wait for their reply before measurement or candidate work. "
                     "Use numbered text when the tool is unavailable.")
        lines.append("questions:")
        for question in view["questions"]:
            lines.append(f"  {question['id']}  {question['question']}")
            for option in question["options"]:
                hint = f"  ({option['hint']})" if option.get("hint") else ""
                lines.append(f"      - {option['value']}{hint}")
            lines.append("      - unknown  (record as unknown; dependent stages stay blocked)")
    return lines


def render(view: dict) -> str:
    lines = [f"task: {view['task']}  revision: {view['revision']}  "
             f"complete: {'true' if view['complete'] else 'false'}"]
    lines.extend(_render_brief(view))
    lines.extend(_render_questions(view))
    if view["conflicts"]:
        lines.append("conflicts:")
        for item in view["conflicts"]:
            lines.append(f"  {item['field']}: record {item.get('record_value')!r} vs "
                         f"frozen {item.get('frozen_value')!r}")
    if view["blockers"]:
        lines.append("blocked stages:")
        for blocker in view["blockers"]:
            fields = ", ".join(
                f"{item['field']} ({item['status']})" for item in blocker["blocked_by"])
            lines.append(f"  {blocker['stage']}: {fields}")
    lines.append("allowed next: " + ", ".join(view["allowed_next"]))
    return "\n".join(lines)


def render_summary(view: dict) -> str:
    lines = [f"task: {view['task']}  revision: {view['revision']}  "
             f"complete: {'true' if view['complete'] else 'false'}"]
    lines.extend(_render_brief(view))
    for label, values in (("confirmed", view["confirmed"]), ("proposed", view["proposed"])):
        if values:
            lines.append(f"{label}:")
            for path, value in values.items():
                lines.append(f"  {path} = {json.dumps(value, ensure_ascii=False)}")
    if view["unknown"]:
        lines.append("unknown:")
        lines.extend(f"  {path}" for path in view["unknown"])
    if view["conflicts"]:
        lines.append("conflicts:")
        for item in view["conflicts"]:
            lines.append(f"  {item['field']}: record {item.get('record_value')!r} vs "
                         f"frozen {item.get('frozen_value')!r}")
    if view["blockers"]:
        lines.append("blocked stages:")
        for blocker in view["blockers"]:
            lines.append(f"  {blocker['stage']}")
    lines.append("allowed next: " + ", ".join(view["allowed_next"]))
    return "\n".join(lines)


def command(args) -> int:
    try:
        if args.intake_action == "summary":
            result = summary_command(args)
        else:
            path = args.record
            path.parent.mkdir(parents=True, exist_ok=True)
            with file_lock(path.with_name(path.name + ".lock")):
                if args.intake_action == "evaluate":
                    result = evaluate_command(args)
                else:
                    result = answer_command(args)
    except BlockingIOError:
        print(json.dumps({"error": "record_busy", "message": "Retry after the current update",
                          "execution": "not started"}))
        return 2
    except intake.IntakeError as exc:
        print(json.dumps({"error": exc.code, "message": str(exc), "execution": "not started"},
                         ensure_ascii=False, indent=2))
        return 2
    if getattr(args, "json", False):
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    else:
        print(render_summary(result) if args.intake_action == "summary" else render(result))
    return 0
