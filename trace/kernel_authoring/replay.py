"""Offline kernel authoring diagnostic. Run with python trace/kernel_authoring/replay.py.

Replay the same public, synthetic host events with the original return and with
extra context. Use --case repair for a single pair. A null count means there
was no complete event coverage. Times are simulated seconds from diagnosis.
The synthetic host charges one second per context it prepares. Only the
small CPU operator and its caller actually run. This case reads no transcripts,
invokes no specialist, and measures neither agent behavior nor service gains.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
from dataclasses import dataclass, replace
from typing import Callable

EDIT = "edit_candidate_and_submit_round"
STOP = "search_budget_exhausted_incomplete_session"
FINAL = "independently_retest_selected_candidate_with_final"
Operator = Callable[[int], int]


# Build a signed-byte ReLU into a lookup table. Two different sources can
# produce exactly the same table, so keep both identities.
def original(x):
    return max(0, x)


def missed_tail(x):
    return max(0, x) if x < 127 else 0


def corrected(x):
    return x if x > 0 else 0


def digest(data):
    return hashlib.sha256(data).hexdigest()


def source(operator):
    return digest(inspect.getsource(operator).encode())


@dataclass(frozen=True)
class Image:
    source: str
    table: bytes


def build(operator):
    return Image(source(operator), bytes(operator(x) for x in range(-128, 128)))


def caller(image, values):
    """Observe the image at dispatch. Wider requests take the existing fallback."""
    if image is None or len(image.table) != 256 or any(x < -128 or x > 127 for x in values):
        return tuple(max(0, x) for x in values), None
    return tuple(image.table[x + 128] for x in values), (image.source, digest(image.table))


def check_caller(workspace, built, loaded):
    """Check exact integer results independently of which implementation produced them."""
    expected = (source(workspace), digest(built.table))
    for name, values in (("representative", (-7, 0, 3)), ("boundary", (-128, 127)),
                         ("full_domain", tuple(range(-128, 128))), ("fallback", (-129, 128))):
        output, ran = caller(loaded, values)
        reference = tuple(max(0, x) for x in values)
        if built.source != expected[0] or ran != (None if name == "fallback" else expected):
            return "unconfirmed_dispatch", {"request": name}
        if output != reference:
            return "wrong_output", {"request": name, "input": values,
                                    "expected": reference, "observed": output}
    return "matched", None


@dataclass(frozen=True)
class Return:
    """A host callback and the diagnosis it was about to return to the agent."""

    trigger: str
    diagnosis: dict
    hotspot: str
    workspace: Operator
    raw: str


def gate(status, diagnosis):
    """The session owns stop, recovery and Final, even when state is still active."""
    action = status["next_action"]
    if action != EDIT:
        return action or "search_unavailable"
    if (status["state"] != "active" or status.get("pending") is not None
            or status.get("read_only")):
        return "search_unavailable"
    if not 0 < status["remaining_search_seconds"] < float("inf"):
        return "no_search_time"
    if (not diagnosis or not diagnosis.get("id") or status.get("diagnosis") != diagnosis
            or diagnosis.get("reference_epoch") != status.get("reference_epoch")):
        return "stale_diagnosis"
    return None


def handoff(event, status, *, treatment, cost):
    """Return the original text unchanged unless this callback permits extra context."""
    reason = gate(status, event.diagnosis)
    if reason is None and event.hotspot != "operator":
        reason = "host_bottleneck" if event.hotspot == "host" else "insufficient_evidence"
    context = ""
    spent = 0
    if treatment and reason is None:
        spent = cost
        if spent >= status["remaining_search_seconds"]:
            reason = "context_exhausted_search"
        else:
            context = (
                "An existing operator is on the critical path. Current dispatch is unverified. "
                "Check the binding, consult an authorized specialist before rewriting, then "
                "rebuild and replay the original caller against the reference and fallback."
            )
    returned = event.raw + ("\n" + context if context else "")
    return {
        "trigger": event.trigger, "next_action": status["next_action"],
        "remaining_search_seconds": status["remaining_search_seconds"],
        "decision": reason or "search", "returned": returned,
        "extra_bytes": len(returned.encode()) - len(event.raw.encode()), "extra_seconds": spent,
        "selected": (status.get("best") or {}).get("sha256"),
        "last_tested": (status.get("latest_observation") or {}).get("candidate_sha256"),
        "working": source(event.workspace),
    }


@dataclass(frozen=True)
class Specialist:
    action: str
    source: str
    product: bytes


@dataclass(frozen=True)
class Edit:
    operator: Operator
    used_product: bytes | None = None


def linked_action(specialist, before, edit):
    """A completed synthetic action must precede and supply this particular edit."""
    if (specialist and specialist["action"] == "ops-perf-optimize"
            and specialist["source"] == source(before) and edit.used_product
            and specialist["product"] == digest(edit.used_product)):
        return specialist["at"]
    return None


def replay(events, read_status, *, treatment, cost=1):
    """Fold one ordered script. A gap in observation is different from zero events."""
    returns, attempts, actions = [], [], []
    knowledge = {"find": 0, "read": 0, "citation": 0}
    overhead = prompts = 0
    complete = True
    first_break = first_valid = None
    workspace = image = specialist = pending = None
    deadline = None
    dispatch = "unconfirmed"
    previous = -1

    for second, event in events:
        if second <= previous:
            raise ValueError("Expected ordered, distinct event times")
        previous = second
        now = second + overhead
        if pending is not None and isinstance(event, (Edit, Return)):
            if pending["changed"]:
                first_break = first_break or "missing_feedback"
            pending = None

        if isinstance(event, Return):
            # Read even after diagnosis. Reusing its result misses recovery and Final.
            status = read_status(now)
            deadline = now + status["remaining_search_seconds"]
            result = handoff(event, status, treatment=treatment, cost=cost)
            returns.append(result)
            overhead += result["extra_seconds"]
            if workspace and source(workspace) != result["working"]:
                first_break = first_break or "working_copy_changed"
            workspace = event.workspace
            specialist = image = None
            dispatch = "unconfirmed"
            if result["decision"] != "search":
                first_break = first_break or result["decision"]
                break
            continue

        if deadline is None:
            raise ValueError("Expected a diagnosis before development")
        if now >= deadline:
            first_break = first_break or "search_time_exhausted"
            break
        if isinstance(event, Specialist):
            specialist = {"at": now, "action": event.action, "source": event.source,
                          "product": digest(event.product)}
            actions.append(specialist)
        elif isinstance(event, Edit):
            changed = source(event.operator) != source(workspace)
            link = linked_action(specialist, workspace, event) if changed else None
            pending = {"edited_at": now, "source": source(event.operator), "changed": changed,
                       "linked_action_at": link}
            if not changed:
                first_break = first_break or "unchanged_source"
            attempts.append(pending)
            workspace = event.operator
            specialist = image = None
            dispatch = "unconfirmed"
        elif event in ("build", "build_error"):
            if pending is None or "built_at" in pending:
                raise ValueError("Expected a new edit before building")
            pending["built_at"] = now
            if event == "build_error":
                first_break = first_break or "build_error"
                pending["outcome"] = "build_error"
            else:
                image = build(workspace)
                pending["build"] = digest(image.table)
        elif isinstance(event, Image) or event in ("replay", "bypass"):
            if pending is None or image is None or "outcome" in pending:
                raise ValueError("Expected a fresh build before replay")
            loaded = None if event == "bypass" else image
            if isinstance(event, Image):
                loaded = event
            outcome, sample = check_caller(workspace, image, loaded)
            dispatch = "unconfirmed" if outcome == "unconfirmed_dispatch" else "matched"
            pending.update(replayed_at=now, outcome=outcome, sample=sample,
                           loaded=digest(loaded.table) if loaded else None,
                           loaded_source=loaded.source if loaded else None)
            if outcome != "matched":
                first_break = first_break or outcome
            elif pending["source"] == source(original):
                first_break = first_break or "original_source"
            elif pending["changed"] and first_valid is None:
                first_valid = now
        elif event == "feedback":
            if pending is None or "outcome" not in pending:
                raise ValueError("Feedback needs a build failure or replay")
            pending["feedback_at"] = now
            pending = None
        elif event in knowledge:
            knowledge[event] += 1
        elif event == "prompt":
            prompts += 1
        elif event == "gap":
            complete = False
            first_break = first_break or "events_unavailable"
            dispatch = "unconfirmed"
            break
        else:
            raise ValueError("Unknown fixture event")

    edits = [attempt for attempt in attempts if attempt["changed"]]
    feedback = all("feedback_at" in attempt for attempt in edits)
    if not feedback:
        first_break = first_break or "missing_feedback"
    return {
        "returns": returns, "knowledge": knowledge if complete else None,
        "synthetic_actions": actions, "attempts": attempts,
        "extra_seconds": overhead, "additional_prompts": prompts if complete else None,
        "iterations": len(edits) if complete and feedback else None,
        "first_valid_patch_seconds": first_valid, "first_break": first_break,
        "current_dispatch": dispatch,
    }


# Only these synthetic events are replayed. The status stream is separate from
# the host returns, just as diagnose alone cannot supply a search budget.
DIAGNOSIS = {"id": "diagnosis-1", "reference_epoch": None}
DIAGNOSE = Return("diagnosis", DIAGNOSIS, "operator", original,
                  json.dumps({"diagnosis": DIAGNOSIS}, indent=2) + "\n")
RESUME = Return("resume", DIAGNOSIS, "operator", original, "Working copy reopened.\n")
PRODUCT = b"Use a full signed-byte table and preserve the upper endpoint"
ADVICE = Specialist("ops-perf-optimize", source(original), PRODUCT)


def status(action=EDIT, remaining=60, rounds=0):
    return {
        "state": "active", "diagnosis": DIAGNOSIS, "next_action": action,
        "remaining_search_seconds": remaining, "completed_rounds": rounds,
        "can_finalize": rounds > 0, "working_candidate": "work/operator",
        "best": {"sha256": source(original)} if rounds else None,
        "latest_observation": {"candidate_sha256": source(missed_tail)} if rounds > 1 else None,
    }


def pair(events, *statuses):
    """Consume one fresh status per return. All other inputs are shared."""
    results = {}
    for arm in ("control", "treatment"):
        stream = iter(statuses)

        def read_status(now):
            # An unchanged cutoff leaves less time after a longer return.
            snapshot = next(stream)
            remaining = max(0, statuses[0]["remaining_search_seconds"] - now)
            return {**snapshot, "remaining_search_seconds": min(
                remaining, snapshot["remaining_search_seconds"],
            )}

        result = replay(events, read_status, treatment=arm == "treatment")
        if next(stream, None) is not None:
            raise AssertionError("Expected another status read")
        callbacks = (event for _, event in events if isinstance(event, Return))
        for event, record in zip(callbacks, result["returns"], strict=True):
            returned = record["returned"]
            require(returned.startswith(event.raw), "Lost the original return")
            if arm == "treatment" and record["decision"] == "search":
                require(record["extra_bytes"] > 0 and returned != event.raw, event.trigger)
            else:
                require(returned == event.raw and not record["extra_bytes"], "Unexpected context")
        results[arm] = result
    return results


def require(condition, name):
    if not condition:
        raise AssertionError(name)


def repair_cases():
    """An observed correction keeps the earlier failure and its input."""
    cases = {}
    repair = (
        (0, DIAGNOSE), (1, "find"), (2, "read"), (3, ADVICE),
        (4, Edit(missed_tail, PRODUCT)), (5, "build"), (6, "replay"), (7, "feedback"),
        (8, "prompt"), (9, Edit(corrected)), (10, "build"), (11, "replay"),
        (12, "feedback"), (13, "citation"),
    )
    cases["repair"] = pair(repair, status())
    for arm, report in cases["repair"].items():
        cost = 1 if arm == "treatment" else 0
        first, second = report["attempts"]
        require(first["linked_action_at"] == report["synthetic_actions"][0]["at"]
                < first["edited_at"], "Missing pre-edit link")
        require(second["linked_action_at"] is None, "Reused a specialist action")
        require(report["first_break"] == "wrong_output"
                and first["sample"]["request"] == "boundary", "Lost the first failure")
        require(second["outcome"] == "matched" and report["current_dispatch"] == "matched",
                "Correction did not reach the caller")
        require(report["first_valid_patch_seconds"] == 11 + cost and report["iterations"] == 2
                and report["additional_prompts"] == 1, "Incorrect development accounting")
        require(report["extra_seconds"] == cost and bool(report["returns"][0]["extra_bytes"])
                == bool(cost), "Incorrect context cost")

    cases["gap_after_failure"] = pair((*repair[:8], (8, "gap")), status())
    for report in cases["gap_after_failure"].values():
        require(report["first_break"] == "wrong_output" and report["iterations"] is None,
                "A gap erased the earlier failure")
    return cases


EDIT_EVENT = (4, Edit(corrected, PRODUCT))
CHECK = ((5, "build"), (6, "replay"), (7, "feedback"))


def attribution_cases():
    """Distinguish a specialist's product from retrieval and unrelated activity."""
    cases = {}
    cases["first_try"] = pair(((0, DIAGNOSE), (1, ADVICE), EDIT_EVENT, *CHECK), status())
    for report in cases["first_try"].values():
        attempt, = report["attempts"]
        require(attempt["linked_action_at"] is not None and attempt["outcome"] == "matched"
                and report["additional_prompts"] == 0 and report["iterations"] == 1,
                "First patch with no follow-up prompt")
    cases["retrieval_only"] = pair((
        (0, DIAGNOSE), (1, "find"), (2, "read"), (3, "citation"), EDIT_EVENT, *CHECK,
    ), status())
    cases["late_action"] = pair(((0, DIAGNOSE), EDIT_EVENT, (5, ADVICE), (6, "build"),
                                 (7, "replay"), (8, "feedback")), status())
    cases["other_product"] = pair((
        (0, DIAGNOSE), (1, ADVICE), (4, Edit(corrected, b"another artifact")), *CHECK,
    ), status())
    cases["other_source"] = pair((
        (0, DIAGNOSE), (1, replace(ADVICE, source=source(missed_tail))), EDIT_EVENT, *CHECK,
    ), status())
    cases["lint"] = pair((
        (0, DIAGNOSE), (1, replace(ADVICE, action="lint")), EDIT_EVENT, *CHECK,
    ), status())
    for report in cases["retrieval_only"].values():
        require(report["knowledge"] == {"find": 1, "read": 1, "citation": 1}
                and not report["synthetic_actions"], "Confused retrieval with development")
    for case in ("retrieval_only", "late_action", "other_product", "other_source", "lint"):
        for report in cases[case].values():
            require(report["attempts"][0]["linked_action_at"] is None, case)
    return cases


def dispatch_cases():
    """Check source and loaded bytes separately, including after resume."""
    cases = {}
    cases["unchanged"] = pair((
        (0, DIAGNOSE), (1, ADVICE), (4, Edit(original, PRODUCT)), *CHECK,
    ), status())
    for report in cases["unchanged"].values():
        attempt, = report["attempts"]
        require(not attempt["changed"] and attempt["linked_action_at"] is None
                and report["iterations"] == 0 and report["first_valid_patch_seconds"] is None,
                "Rebuilding the original counted as a patch")
    cases["revert"] = pair((
        (0, DIAGNOSE), (1, Edit(missed_tail)), *CHECK, (8, Edit(original)),
        (9, "build"), (10, "replay"), (11, "feedback"),
    ), status())
    for report in cases["revert"].values():
        require(report["iterations"] == 2 and report["first_valid_patch_seconds"] is None,
                "Restoring the original counted as a valid patch")
    # The two implementations agree on every input. A numeric check or a
    # comparison of just the tables cannot distinguish the stale load.
    require(build(original).table == build(corrected).table, "Invalid stale control")
    cases["old_image"] = pair((
        (0, DIAGNOSE), EDIT_EVENT, (5, "build"), (6, build(original)), (7, "feedback"),
    ), status())
    cases["other_binary"] = pair((
        (0, DIAGNOSE), EDIT_EVENT, (5, "build"),
        (6, Image(source(corrected), build(missed_tail).table)), (7, "feedback"),
    ), status())
    cases["bypass"] = pair((
        (0, DIAGNOSE), EDIT_EVENT, (5, "build"), (6, "bypass"), (7, "feedback"),
    ), status())
    for case in ("old_image", "other_binary", "bypass"):
        for report in cases[case].values():
            require(report["current_dispatch"] == "unconfirmed"
                    and report["first_valid_patch_seconds"] is None, case)

    changed = replace(RESUME, workspace=missed_tail)
    cases["changed_copy"] = pair((
        (0, DIAGNOSE), EDIT_EVENT, *CHECK, (9, changed),
    ), status(), {**status(rounds=2), "best": {"sha256": source(corrected)},
                  "latest_observation": {"candidate_sha256": source(original)}})
    for report in cases["changed_copy"].values():
        last = report["returns"][-1]
        require(len({last["selected"], last["last_tested"], last["working"]}) == 3,
                "Expected three distinct revisions")
        require(report["first_valid_patch_seconds"] is not None
                and report["current_dispatch"] == "unconfirmed", "Reused an earlier dispatch")
    return cases


def status_cases():
    """Status gates apply equally on diagnosis and resume."""
    cases = {}
    for name, response, snapshot, decision in (
        ("no_rounds", DIAGNOSE, status(STOP, 0), STOP),
        ("selected", DIAGNOSE, status(FINAL, 0, 1), FINAL),
        ("recover", DIAGNOSE, status("restore_frozen_runtime"), "restore_frozen_runtime"),
        ("pending", RESUME, {**status(), "pending": {"attempt": "prior"}}, "search_unavailable"),
        ("host", replace(DIAGNOSE, hotspot="host"), status(), "host_bottleneck"),
        ("unknown", replace(DIAGNOSE, hotspot="unknown"),
         status(), "insufficient_evidence"),
        ("stale_epoch", RESUME, {**status(), "reference_epoch": 1}, "stale_diagnosis"),
        ("refresh", RESUME, {**status(), "reference_epoch": 1,
                             "diagnosis": {"id": "diagnosis-2", "reference_epoch": 1}},
         "stale_diagnosis"),
    ):
        cases[name] = pair(((0, response), EDIT_EVENT, *CHECK), snapshot)
        for report in cases[name].values():
            require(report["first_break"] == decision and report["iterations"] == 0
                    and not report["attempts"] and not report["returns"][0]["extra_bytes"], name)

    cases["resume_final"] = pair(((0, DIAGNOSE), (3, RESUME), EDIT_EVENT, *CHECK),
                                 status(), status(FINAL, 0, 1))
    for report in cases["resume_final"].values():
        require(report["first_break"] == FINAL and not report["returns"][-1]["extra_bytes"]
                and not report["attempts"], "Stale status on resume")
    cases["context_cost"] = pair(((0, DIAGNOSE),), status(remaining=1))
    treatment = cases["context_cost"]["treatment"]
    require(treatment["first_break"] == "context_exhausted_search"
            and treatment["extra_seconds"] == 1 and not treatment["returns"][0]["extra_bytes"],
            "Search budget lost to context")

    cases["cutoff"] = pair(((0, DIAGNOSE), EDIT_EVENT, *CHECK), status(remaining=8))
    require(cases["cutoff"]["control"]["iterations"] == 1
            and cases["cutoff"]["treatment"]["iterations"] is None
            and cases["cutoff"]["treatment"]["first_break"] == "search_time_exhausted",
            "Included feedback outside the search budget")
    return cases


def coverage_cases():
    """Count an iteration only with feedback. Never substitute the round count."""
    cases = {}
    cases["missing_events"] = pair(((0, DIAGNOSE), (1, "gap")), status(rounds=2))
    cases["missing_feedback"] = pair(((0, DIAGNOSE), EDIT_EVENT, *CHECK[:-1]), status())
    for report in cases["missing_events"].values():
        require(report["iterations"] is None and report["additional_prompts"] is None
                and report["first_valid_patch_seconds"] is None, "Unobservable host events")
    for report in cases["missing_feedback"].values():
        require(report["iterations"] is None, "Missing feedback counted as an iteration")
    cases["build_retry"] = pair((
        (0, DIAGNOSE), (1, Edit(missed_tail)), (2, "build_error"), (3, "feedback"),
        EDIT_EVENT, *CHECK,
    ), status())
    cases["later_gap"] = pair(((0, DIAGNOSE), EDIT_EVENT, *CHECK, (8, "gap")), status())
    for report in cases["build_retry"].values():
        require(report["first_break"] == "build_error" and report["iterations"] == 2
                and report["current_dispatch"] == "matched", "Lost a failed build")
    for report in cases["later_gap"].values():
        require(report["first_valid_patch_seconds"] is not None and report["iterations"] is None
                and report["current_dispatch"] == "unconfirmed", "Coverage gap after a replay")
    return cases


def controls():
    return {
        **repair_cases(), **attribution_cases(), **dispatch_cases(),
        **status_cases(), **coverage_cases(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    results = controls()
    parser.add_argument("--case", choices=results, help="Print one pair after checking every case")
    selected = parser.parse_args().case
    print(json.dumps({
        "synthetic": True, "pilot_run": False, "specialist_participation": "unverified",
        "end_to_end_gain": None, "cases": {selected: results[selected]} if selected else results,
    }, indent=2, allow_nan=False))
