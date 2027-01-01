"""Schedule retained-source diagnostics under the session lock, after formal publication."""

import json
import time

from ..executor._profile_child import ascend_pd_decode, resident_ttft
from ..executor.search_profile import replay
from ..profiler import search
from ..records.artifact_primitives import digest
from ..records.atomic_json import durable_write_json
from ..records.service_io import safe_path


def _receipt(directory):
    path = directory / "receipt.json"
    if (directory.is_symlink() or path.is_symlink() or not path.is_file()
            or path.stat().st_size > 32768):
        raise ValueError("Diagnostic receipt changed")
    return json.loads(path.read_bytes())


def _baseline_resubmissions(state, item):
    """Find attempts that could make an old refresh baseline look current."""
    key = item["binding"]
    epoch = key["reference_epoch"]
    if not epoch or item.get("trigger") != "baseline":
        return []
    # Only the first receipt of a refreshed epoch could have been written for
    # the open slot. v1 can choose "baseline" again after an inconclusive retry.
    first = next((p for p in state["search_profiles"]
                  if p["binding"]["reference_epoch"] == epoch), item)
    if first["capture_id"] != item["capture_id"]:
        return []
    prior_slot = key["before_round"] - 1
    rounds = [a for a in state["attempts"]
              if a["kind"] == "round" and a["round_number"] == prior_slot]
    if not any(a["reference_epoch"] < epoch and a["assessment"]["verdict"] == "INCONCLUSIVE"
               for a in rounds):
        return []
    return [a for a in rounds if a["reference_epoch"] == epoch]


def _misplaced_baseline(state, item):
    return "after_observation_sha256" not in item and bool(_baseline_resubmissions(state, item))


def _verify_resubmission(state, item):
    # Refresh may have published the new epoch but stopped before collecting.
    # A later request can then be the first baseline. Link it to a verified
    # observation without changing the binding or relabelling an old receipt.
    if "after_observation_sha256" in item and not any(
        a["observation_sha256"] == item["after_observation_sha256"]
        and a["assessment"]["verdict"] == "INCONCLUSIVE"
        and a["best_after"]["sha256"] == item["binding"]["source_sha256"]
        for a in _baseline_resubmissions(state, item)
    ):
        raise ValueError("Diagnostic receipt changed")


def _refresh_duplicate(plan, state, previous, item):
    """Identify the old baseline and adoption pair for a reused sequential slot."""
    attempts = state.get("attempts")
    if plan.get("schema_version") != 4 or not attempts or not _misplaced_baseline(state, previous):
        return False
    key = item["binding"]
    epoch = key["reference_epoch"]
    profiles = state["search_profiles"]
    adopted = attempts[-1]
    slot = key["before_round"] - 1
    mode = plan["search_profiling"]["mode"]
    return (
        type(epoch) is int and epoch > 0 and epoch == state["reference_epoch"]
        and item is profiles[-1]
        and (mode, item.get("trigger")) in (("auto", "advance"), ("each", "each"))
        and previous["binding"]["source_sha256"] != key["source_sha256"]
        and adopted["kind"] == "round" and adopted["selected"]
        and adopted["round_number"] == slot and adopted["reference_epoch"] == epoch
        and adopted["candidate_sha256"] == key["source_sha256"]
        and adopted["parent"]["attempt_id"] == state["initial_reference"]["attempt_id"]
        and adopted["parent"]["sha256"] == previous["binding"]["source_sha256"]
    )


def check(root, plan, state, *, read_only=False):
    """An incomplete launch is never evidence of a free allocation."""
    parent = root / "search-profiles"
    marker = parent / "inflight.json"
    if parent.is_symlink() or (not read_only and (marker.exists() or marker.is_symlink())):
        raise ValueError("Diagnostic cleanup unconfirmed. Verify the allocation before resuming.")
    prior = None
    for item in state.get("search_profiles", ()):
        key = item["binding"]
        index = key["before_round"]
        epoch = key["reference_epoch"]
        if (key["plan_digest"] != state["plan_digest"] or digest(key) != item["capture_id"]
                or item["formal_evidence"] is not False or type(index) is not int
                or not 0 < index <= len(state["rounds"]) + 1
                or index > plan["round_limit"]
                or digest(_receipt(search.directory(root, key))) != digest(item)):
            raise ValueError("Diagnostic receipt changed")
        if plan.get("schema_version") == 4:
            if (type(epoch) is not int or not 0 <= epoch <= state["reference_epoch"]
                    or (prior and epoch < prior["binding"]["reference_epoch"])):
                raise ValueError("Diagnostic receipt changed")
            _verify_resubmission(state, item)
        if (prior and epoch == prior["binding"]["reference_epoch"]
                and index <= prior["binding"]["before_round"]):
            if (index == prior["binding"]["before_round"]
                    and _refresh_duplicate(plan, state, prior, item)):
                raise ValueError(
                    "Duplicate diagnostic slot after reference refresh. "
                    "Preserve this session and start a new one."
                )
            raise ValueError("Diagnostic receipt changed")
        prior = item
        if "attempts" not in state:
            expected = (plan["baseline_sha256"] if index == 1
                        else state["rounds"][index - 2]["best_after"]["sha256"])
            if epoch is not None or key["source_sha256"] != expected:
                raise ValueError("Diagnostic does not match the retained candidate")


def proposal_boundary(plan, state):
    """Read completed rounds and the next proposal slot from a project or benchmark snapshot."""
    if plan.get("schema_version") == 4:
        from . import _sequential_project as sequential

        return sequential.completed_rounds(state), sequential.next_round_number(state)
    settled = len(state["rounds"])
    return settled, settled + 1


def capture(root, plan, state, *, requested=False, before_round=None):
    if before_round is None:
        _, before_round = proposal_boundary(plan, state)
    policy = plan.get("search_profiling")
    if (not policy or not search.enabled(policy["mode"]) or state["state"] != "active"
            or state.get("pending") or state.get("reference_block_reason")
            or state.get("cleanup_unconfirmed") or before_round > plan["round_limit"]):
        if requested:
            raise ValueError("No eligible diagnostic before the next round")
        return
    key = search.binding(state, before_round=before_round)
    profiles = state.setdefault("search_profiles", [])
    if profiles and profiles[-1]["binding"] == key:
        return
    history = search.history(state, version=policy["version"])
    reason = search.decide(policy, history, requested=requested)
    if not reason:
        if requested:
            raise ValueError("Frozen profiling mode disallows another diagnostic")
        return
    # Never publish a conflicting slot, even if a prior session stopped mid-refresh.
    if any(p["binding"]["reference_epoch"] == key["reference_epoch"]
           and p["binding"]["before_round"] >= before_round for p in profiles):
        raise ValueError("Diagnostic receipt changed")
    directory = search.directory(root, key)
    directory.parent.mkdir(mode=0o700, exist_ok=True)
    check(root, plan, state)
    if directory.exists():
        # Recovery after the receipt was committed, before state publication.
        item = _receipt(directory)
        if digest(item.get("binding")) != digest(key) or item.get("trigger") != reason:
            raise ValueError("Mismatched retained profile")
        if plan.get("schema_version") == 4:
            check(root, plan, {**state, "search_profiles": [*profiles, item]})
            # A published legacy baseline can stay in history. An orphan
            # that cannot prove it followed the retry must not occupy its slot.
            if _misplaced_baseline(state, item):
                raise ValueError("Diagnostic receipt changed")
    else:
        directory.mkdir(mode=0o700)
        marker = directory.parent / "inflight.json"
        source = safe_path(root, state["best"]["path"])
        durable_write_json(marker, key, exclusive=True)
        started = time.monotonic()
        remaining = state["deadline"] - plan["final_reserve_seconds"] - time.time()
        deadline = started + min(remaining, plan["evaluation_timeout_seconds"])
        result = replay(root, directory, plan, source, key["source_sha256"], deadline)
        coverage = (
            "dispatch_to_first_token" if resident_ttft(plan)
            else "decode_span_first_to_last_token" if ascend_pd_decode(plan)
            else "full_replay_including_setup_and_overlapping_operators"
        )
        item = {
            "binding": key, "capture_id": digest(key), "trigger": reason,
            "elapsed_seconds": time.monotonic() - started, "formal_evidence": False,
            "coverage": coverage,
            **result,
        }
        if requested and (attempts := _baseline_resubmissions(state, item)):
            item["after_observation_sha256"] = attempts[-1]["observation_sha256"]
            _verify_resubmission(state, item)
        durable_write_json(directory / "receipt.json", item, exclusive=True)
        marker.unlink()
    profiles.append(item)
    durable_write_json(root / "state.json", state)


def feedback(state, *, before_round):
    result = search.feedback(state, before_round=before_round)
    # A rejected resubmission can leave the old baseline with the same source and slot.
    if result and _misplaced_baseline(state, result["profiling"]):
        return {}
    return result


def request(root, plan, state, *, completed):
    settled, before_round = proposal_boundary(plan, state)
    if type(completed) is not int or completed != settled:
        raise ValueError("Request the current retained source after exactly N settled rounds")
    capture(root, plan, state, requested=True, before_round=before_round)
    return feedback(state, before_round=before_round)
