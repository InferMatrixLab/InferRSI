"""Review the same snapshot as the comparison report, without reopening any sessions."""

import re

from . import case_trace

_ASSESSMENTS = ("completed", "candidate_failure", "infrastructure_failure", "interrupted")
_VERDICTS = ("PASS", "FAIL", "INCONCLUSIVE")
_STATUSES = ("pending", "running", "completed", "failed", "blocked")
_OWNERSHIP = (
    "attempt", "grading_job", "legacy_trial_only", "campaign_mismatch", "request_mismatch",
)


def _choice(value, choices):
    return value if value in choices else None


def _flag(value):
    return value if type(value) is bool else None


def _history(trial, root):
    """Attempt summaries are not candidate evaluations. Only the last has round details."""
    history = []
    for index, item in enumerate(trial["attempts"]):
        number = item["attempt"]
        if type(number) is not int or number != index + 1:
            raise ValueError("Expected consecutive comparison attempts")
        check = item.get("reverification")
        history.append({
            "attempt_id": f"attempt-{number}", "attempt": number,
            "ref": f"{root}/attempts/{index}",
            "status": _choice(item.get("status"), _STATUSES),
            "eligible": _flag(item.get("eligible")),
            "campaign_ownership": _choice(item.get("campaign_ownership"), _OWNERSHIP),
            "reverification": None if check is None else {
                "status": _choice(check.get("status"), _STATUSES),
                "eligible": _flag(check.get("eligible")),
                "verified": _flag(check.get("verified")),
            },
        })
    if not history:
        raise ValueError("Missing current comparison attempt")
    return history


def _metrics(source, ref, *, final=False):
    # The workflow's round field can contain a task score. A carried best score
    # never measures this round, and selection alone supplies no final value.
    value = source.get("speedup")
    if value is None:
        return []
    name = "final_speedup" if final else "round_speedup_or_score"
    return [case_trace.metric(name, value, "×" if final else None, ref=ref + "/speedup")]


def _evaluations(trial, root, current):
    for index, row in enumerate(trial["trace"]):
        ref = f"{root}/trace/{index}"
        number = row["round"]
        if type(number) is not int or number < 1:
            raise ValueError("Invalid comparison round")
        quality = row.get("quality")
        adopted = _flag(row.get("adopted"))
        # The report uses the task verdict as fallback when quality_passed
        # was not recorded. A task verdict is not a separate quality check.
        yield case_trace.attempt(
            f"attempt-{current}:round-{number}", phase="search", ref=ref,
            round=number, status=_choice(row.get("assessment_status"), _ASSESSMENTS),
            decision="adopted" if adopted else None, adopted=adopted,
            quality_passed=_flag(quality), verdict=_choice(quality, _VERDICTS),
            metrics=_metrics(row, ref), attempt=current,
        )
    final = trial.get("final")
    if not final or final.get("assessment") is None:
        return
    ref = root + "/final"
    assessment = final["assessment"]
    selected = final.get("selected_candidate") or {}
    candidate = selected.get("candidate_id")
    yield case_trace.attempt(
        f"attempt-{current}:final", phase="final", ref=ref, attempt=current,
        status=_choice(assessment.get("status"), _ASSESSMENTS),
        verdict=_choice(assessment.get("verdict"), _VERDICTS),
        quality_passed=_flag(assessment.get("quality_passed")),
        target_met=_flag(assessment.get("target_met")),
        binding_verified=_flag((final.get("binding") or {}).get("verified")),
        delivery_accepted=_flag(final.get("delivery_accepted")),
        selection=_choice(selected.get("kind"), ("candidate", "baseline")),
        candidate_id=candidate if isinstance(candidate, str)
        and re.fullmatch(r"candidate-[0-9]+", candidate) else None,
        metrics=_metrics(final, ref, final=True),
    )


def comparison_review(report, json_digest):
    """Reconstruct one Case Trace per trial, including pending and failed arms."""
    cases = []
    for index, trial in enumerate(report["trials"]):
        task, repeat, arm = trial["task"], trial["repeat"], trial["condition"]
        if (not isinstance(task, str) or not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", task)
                or type(repeat) is not int or repeat < 1
                or arm not in ("on", "off", "inferrsi", "plain", "candidate", "baseline")):
            raise ValueError("Invalid comparison case identity")
        root = f"/trials/{index}"
        history = _history(trial, root)
        current = history[-1]["attempt"]
        cases.append(case_trace.make_case(
            f"comparison:{json_digest}:trial:{index + 1}", f"{task} · {arm} · repeat {repeat}",
            "reconstructed", attempts=_evaluations(trial, root, current),
            exclusion_reasons=["review_only", "summary_only"],
            comparison={
                "sha256": json_digest, "ref": root, "focus": report["focus"], "task": task,
                "repeat": repeat, "condition": arm, "current_attempt": current,
                "status": _choice(trial.get("status"), _STATUSES),
                "eligible": _flag(trial.get("eligible")),
                "metrics_comparable": _flag(trial.get("metrics_comparable")),
                "attempts": history,
            },
        ))
    return case_trace.review(cases)
