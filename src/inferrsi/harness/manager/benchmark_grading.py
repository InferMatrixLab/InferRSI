"""Host-only ledger for grading packaged benchmark submissions."""

import math
import time
from contextlib import contextmanager
from functools import partial
from pathlib import Path

from .. import evaluator, executor
from ..executor import candidates
from ..records.artifact_primitives import digest, sha256
from ..records.atomic_json import atomic_write_json
from . import _agent_sessions, _search_profile, _state
from ._runtime import session_runtime_identity

SOURCE = "harness/manager/benchmark_grading.py"


def runtime_identity():
    """Pin the additional grading entry point, outside the managed session runtime."""
    return {**session_runtime_identity(), SOURCE: sha256(Path(__file__))}


def start(root: Path, *, settings: dict, task_source: Path, arguments: list[str],
          shared_resources: tuple[Path, ...] = ()):
    """Create the comparison's bound ledger once, before any submission is accepted."""
    job = settings["grading_job"]
    budget = settings["max_seconds"]
    timeout = settings["evaluation_timeout_seconds"]
    reserve = settings["final_reserve_seconds"]
    if (not isinstance(job, str) or not job.strip() or settings["task_source"] != "benchmark"
            or settings["knowledge_allowed"] is not False
            or settings["diagnosis_required"] is not False or settings["round_mode"] != "exact"
            or type(settings["round_limit"]) is not int or settings["round_limit"] < 1
            or not math.isfinite(budget) or not 0 < timeout <= reserve < budget):
        raise ValueError("Invalid plain benchmark grading settings")
    if settings["runtime_identity"] != runtime_identity():
        raise ValueError("Plain grading runtime differs from the frozen comparison")
    root.mkdir()
    protocol = executor.prepare_task_protocol(
        task_source, root / "frozen", arguments, shared_resources=shared_resources,
    )
    if any(settings[key] != value for key, value in protocol.items()):
        raise ValueError("Plain grading task differs from the frozen comparison")
    baseline = "frozen/baseline.py"
    fingerprint = candidates.identity(root / baseline)
    plan = {
        **settings, "schema_version": 2, "candidate_kind": "file",
        "candidate_name": "candidate.py", "working_candidate": "work/candidate.py",
        "baseline_path": baseline, "baseline_sha256": fingerprint,
        "comparison": {"protocol": "task_protocol"}, "service_lifetime": {"scope": "task_protocol"},
    }
    (root / "work").mkdir()
    (root / plan["working_candidate"]).write_bytes((root / baseline).read_bytes())
    started = time.time()
    binding = digest(plan)
    atomic_write_json(root / "plan.json", plan)
    atomic_write_json(root / "campaign.json", {
        "campaign_id": root.name, "managed_optimization": True,
        "plan_digest": binding, "task": plan["task"],
    })
    atomic_write_json(root / "state.json", {
        "schema_version": 1, "plan_digest": binding, "started_at": started,
        "deadline": started + budget, "state": "active", "rounds": [],
        "contexts": [], "pending": None, "final": None,
        "best": {"path": baseline, "sha256": fingerprint,
                 "score": plan["selection"]["initial_score"], "kind": "baseline"},
    })


@contextmanager
def reserve(job: Path, reference: dict):
    """Exclude native observations and competing submissions until the final settles."""
    if not job.is_dir():
        raise ValueError("Grade requires a running, bound plain trial")
    with _agent_sessions._locked(job), bound_job(job, reference) as job_id:
        yield job_id


@contextmanager
def bound_job(job: Path, reference: dict):
    """Read the native binding without taking the grading worker's job lock."""
    if not job.is_dir():
        raise ValueError("Grade requires a running, bound plain trial")
    host = _agent_sessions.agent_session_status(job, read_only=True)
    actual = host["request"].get("task_reference")
    if (host["state"] != "running" or not host["native_session"] or host["deadline_exceeded"]
            or not isinstance(actual, dict) or type(actual.get("attempt")) is not int
            or actual != reference):
        raise ValueError("Grade requires a running, bound plain trial")
    yield host["job_id"]
    current = _agent_sessions.agent_session_status(job, read_only=True)
    if any(current[key] != host[key] for key in ("request", "native_session", "state")):
        raise ValueError("Plain grading job binding changed during evaluation")


def _verify_inputs(plan, state, settings):
    if (not settings.get("grading_job") or plan["runtime_identity"] != runtime_identity()
            or plan.get("search_profiling") != settings.get("search_profiling")
            or any(plan.get(key) != value for key, value in settings.items())
            or state["contexts"] or state.get("diagnoses")):
        raise ValueError("Plain grading inputs differ from the frozen comparison")


def profile(root: Path, *, settings: dict, step: int):
    """Called with the job reservation, never while holding the comparison lock."""
    with _state._locked(root):
        plan, state = _state._load(root)
        _verify_inputs(plan, state, settings)
        return _search_profile.request(root, plan, state, completed=step - 1)


def submission_status(root: Path, *, settings: dict, step: int):
    """Only acknowledge a sealed, accepted attempt. The grading host owns all feedback."""
    from . import _async_round, _round_worker

    plan, state = _state._control(root)
    _verify_inputs(plan, state, settings)
    if (not plan.get("round_execution", {}).get("async_overlap")
            or type(step) is not int or not 1 <= step <= plan["round_limit"]):
        raise ValueError("Status requires an asynchronous plain submission within budget")
    if step <= len(state["rounds"]):
        return {"status": "await_grade_feedback"}
    pending = _async_round.live_async_pending(root, state)
    if (pending and pending["round_number"] == step
            and _round_worker.accepted(root / pending["path"], pending["attempt_id"])):
        return {"status": "submitted", "attempt_id": pending["attempt_id"]}
    return {"status": "await_submission"}


def grade(root: Path, *, candidate: Path, description: str, settings: dict, step: int):
    """Use the ordinary round and final implementations for selection and assessment."""
    plan, state, _ = _state.read_session_records(root)
    _verify_inputs(plan, state, settings)
    if type(step) is not int or step != len(state["rounds"]) + 1 or step > plan["round_limit"]:
        raise ValueError("Grade requires the next --step within the frozen round budget")
    evaluate = partial(
        _state.evaluate_round, root, usage=None, execute=executor.execute_ordinary,
        assess=partial(evaluator.assess_ordinary, assess_packaged=executor.assess_packaged_task),
    )
    result = evaluate(candidate=candidate, hypothesis=description)
    if result.get("status") == "submitted":
        # Keep the native job reservation through settlement and the automatic cold final.
        from ._async_round import wait_service_round

        result = wait_service_round(root, attempt_id=result["attempt_id"])
        if result.get("reached") != "settled":
            raise ValueError("Plain grading worker exited without a settled assessment")
    if step == plan["round_limit"] and result["state"] == "active":
        evaluate(candidate=None, hypothesis="Independent final of the selected candidate",
                 final=True)
    return _state.read_session_records(root)[1]
