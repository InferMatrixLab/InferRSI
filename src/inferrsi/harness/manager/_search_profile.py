"""Schedule retained-source diagnostics under the session lock, after formal publication."""

import json
import time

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


def check(root, plan, state, *, read_only=False):
    """An incomplete launch is never evidence of a free allocation."""
    parent = root / "search-profiles"
    marker = parent / "inflight.json"
    if parent.is_symlink() or (not read_only and (marker.exists() or marker.is_symlink())):
        raise ValueError("Diagnostic cleanup unconfirmed. Verify the allocation before resuming.")
    previous = {}
    for item in state.get("search_profiles", ()):
        key = item["binding"]
        index = key["before_round"]
        epoch = key["reference_epoch"]
        if (key["plan_digest"] != state["plan_digest"] or digest(key) != item["capture_id"]
                or item["formal_evidence"] is not False or type(index) is not int
                or not previous.get(epoch, 0) < index <= len(state["rounds"]) + 1
                or index > plan["round_limit"]
                or digest(_receipt(search.directory(root, key))) != digest(item)):
            raise ValueError("Diagnostic receipt changed")
        previous[epoch] = index
        if "attempts" not in state:
            expected = (plan["baseline_sha256"] if index == 1
                        else state["rounds"][index - 2]["best_after"]["sha256"])
            if epoch is not None or key["source_sha256"] != expected:
                raise ValueError("Diagnostic does not match the retained candidate")


def capture(root, plan, state, *, requested=False):
    policy = plan.get("search_profiling")
    if (not policy or not search.enabled(policy["mode"]) or state["state"] != "active"
            or state.get("pending") or state.get("reference_block_reason")
            or len(state["rounds"]) >= plan["round_limit"]):
        if requested:
            raise ValueError("No eligible diagnostic before the next round")
        return
    key = search.binding(state)
    profiles = state.setdefault("search_profiles", [])
    if profiles and profiles[-1]["binding"] == key:
        return
    reason = search.decide(policy, search.history(state), requested=requested)
    if not reason:
        if requested:
            raise ValueError("Frozen profiling mode disallows another diagnostic")
        return
    directory = search.directory(root, key)
    directory.parent.mkdir(mode=0o700, exist_ok=True)
    check(root, plan, state)
    if directory.exists():
        # Recovery after the receipt was committed, before state publication.
        item = _receipt(directory)
        if item["binding"] != key or item["trigger"] != reason:
            raise ValueError("Mismatched retained profile")
    else:
        directory.mkdir(mode=0o700)
        marker = directory.parent / "inflight.json"
        source = safe_path(root, state["best"]["path"])
        durable_write_json(marker, key, exclusive=True)
        started = time.monotonic()
        remaining = state["deadline"] - plan["final_reserve_seconds"] - time.time()
        deadline = started + min(remaining, plan["evaluation_timeout_seconds"])
        result = replay(root, directory, plan, source, key["source_sha256"], deadline)
        item = {
            "binding": key, "capture_id": digest(key), "trigger": reason,
            "elapsed_seconds": time.monotonic() - started, "formal_evidence": False,
            "coverage": "full_replay_including_setup_and_overlapping_operators", **result,
        }
        durable_write_json(directory / "receipt.json", item, exclusive=True)
        marker.unlink()
    profiles.append(item)
    durable_write_json(root / "state.json", state)


def request(root, plan, state, *, completed):
    if type(completed) is not int or completed != len(state["rounds"]):
        raise ValueError("Request the current retained source after exactly N settled rounds")
    capture(root, plan, state, requested=True)
    return search.feedback(state)
