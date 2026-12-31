"""Frozen pre-proposal diagnostics shared by projects and packaged searches."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, get_args

from ..records.artifact_primitives import digest
from .plan import DEFAULT_STALL, stall_streak

Mode = Literal["auto", "each", "first", "off"]
MODES = get_args(Mode)
DEFAULT_MODE = "auto"


def enabled(mode):
    return mode not in (None, "off")


def allows_request(mode):
    return mode == "auto"


def freeze(mode):
    if mode is None:
        return {}
    if mode not in MODES:
        raise ValueError("Unknown search profiling mode")
    return {"search_profiling": {"version": 2, "mode": mode, "stall_rounds": DEFAULT_STALL}}


@dataclass
class _Progress:
    """For one epoch, fold each selection and its preceding capture exactly once."""

    initial: float | None = None
    anchor: float | None = None
    adopted: bool = False
    stalls: int = 0
    due: str | None = "baseline"

    def settle(self, row, interval):
        # A proposal can be interrupted before the baseline objective is measured.
        if self.initial is None:
            self.initial = row.get("initial_score", row["best_score_before"])
        if row["captured"]:
            self.anchor, self.stalls = row["best_score_before"], 0
        self.due = None
        if row.get("inconclusive"):
            return
        if row["outcome"] == "adopted":
            first, anchor = self.initial, self.anchor
            if (not self.adopted or first is None or anchor is None
                    or abs(row["score"] - first) >= 2 * abs(anchor - first)):
                self.due = "advance"
            self.adopted, self.stalls = True, 0
        else:
            self.stalls += 1
            if self.stalls % interval == 0:
                self.due = "stalled"


def _trigger(mode, event, requested):
    if not enabled(mode):
        return None
    if event == "baseline":
        return event
    if mode == "first":
        return None
    if requested and allows_request(mode):
        return "requested"
    return "each" if mode == "each" else event


def decide(policy, history, *, requested=False):
    """Profile the retained input to the next proposal. Never look across arms or epochs."""
    if type(policy["version"]) is not int or policy["version"] not in (1, 2):
        raise ValueError("Unknown search profiling version")
    if policy["version"] == 1:
        if not history or policy["mode"] != "auto" or requested:
            return _trigger(policy["mode"], None if history else "baseline", requested)
        return _legacy_progress(policy, history)
    progress = _Progress()
    for row in history:
        progress.settle(row, policy["stall_rounds"])
    return _trigger(policy["mode"], progress.due, requested)


def _legacy_progress(policy, history):
    # A first advance, then a doubling of cumulative gain since the last capture.
    # No hardware-specific latency threshold or change to the scoring gates.
    previous = history[-1]
    if previous["outcome"] == "adopted":
        first = history[0]["best_score_before"]
        if first is None:
            return "advance"
        anchor = next((row["best_score_before"] for row in reversed(history)
                       if row["captured"]), first)
        if anchor is None or abs(previous["score"] - first) >= 2 * abs(anchor - first):
            return "advance"
        return None
    interval = policy["stall_rounds"]
    start = next((i for i in range(len(history) - 1, -1, -1) if history[i]["captured"]), 0)
    failures = (row["outcome"] != "adopted" for row in history[start:-1])
    return "stalled" if stall_streak(failures, interval) == interval else None


def _selection(record, captured, initial):
    return {**record["selection"], "captured": captured, "initial_score": initial,
            "inconclusive": record["assessment"]["verdict"] == "INCONCLUSIVE"}


def history(state, *, version=2):
    if version == 1:
        return _legacy_history(state)
    if version != 2:
        raise ValueError("Unknown search profiling version")
    epoch = state.get("reference_epoch")
    available = {p["binding"]["before_round"]: p["binding"]["source_sha256"]
                 for p in state.get("search_profiles", ())
                 if p["binding"]["reference_epoch"] == epoch and p["available"] is True}
    rows = []
    for i, record in enumerate(state.get("attempts", state["rounds"]), 1):
        if record["kind"] != "round" or record.get("reference_epoch") != epoch:
            continue
        initial = (state.get("initial_reference") or {}).get(
            "score", record["selection"]["best_score_before"])
        number = record.get("round_number", i)
        # A retry must not reuse a capture or move an issued capture to a different parent.
        source = available.pop(number, None)
        captured = source is not None and (epoch is None or source == record["parent"]["sha256"])
        rows.append(_selection(record, captured, initial))
    return rows


def _legacy_history(state):
    records = state.get("attempts", state["rounds"])
    captured = {p["binding"]["before_round"] for p in state.get("search_profiles", ())
                if p["binding"]["reference_epoch"] == state.get("reference_epoch")}
    return [
        {**r["selection"], "captured": r.get("round_number", i) in captured}
        for i, r in enumerate(records, 1)
        if r.get("kind") == "round" and "selection" in r
        and r.get("reference_epoch") == state.get("reference_epoch")
        and r["assessment"].get("verdict") != "INCONCLUSIVE"
    ]


def verified_schedule(plan, state):
    """Check every proposed round of a packaged run against the frozen strategy."""
    policy = plan.get("search_profiling")
    if policy:
        if type(policy.get("version")) is not int or policy["version"] not in (1, 2):
            return False
        if policy["version"] == 2:
            try:
                return _verified_schedule(plan, state, policy)
            except ValueError:
                return False
    profiles = {p["binding"]["before_round"]: p for p in state.get("search_profiles", ())}
    if not policy:
        return not profiles
    for i in range(len(state["rounds"])):
        item = profiles.get(i + 1)
        reason = decide(policy, _legacy_history({**state, "rounds": state["rounds"][:i]}),
                        requested=bool(item and item["trigger"] == "requested"))
        if (item["trigger"] if item else None) != reason:
            return False
    return True


def _available(item, key, mode, progress):
    """Validate the receipt for this proposal before consuming any of its evidence."""
    trigger = item.get("trigger")
    if (not trigger or trigger != _trigger(mode, progress.due, trigger == "requested")
            or digest(item["binding"]) != digest(key) or item.get("capture_id") != digest(key)
            or item.get("formal_evidence") is not False or type(item.get("available")) is not bool
            or (not item["available"] and "operators" in item)):
        raise ValueError("Diagnostic receipt differs from the frozen policy")
    return item["available"]


def _verified_schedule(plan, state, policy):
    """Replay proposals in order. Later receipts cannot influence earlier decisions."""
    if state["plan_digest"] != digest(plan):
        return False
    sequential = plan.get("schema_version") == 4
    if sequential:
        if "attempts" not in state:
            return False
    elif state.get("attempts", state["rounds"]) != state["rounds"]:
        return False  # An alternate history cannot hide a submitted packaged proposal.
    profiles = state.get("search_profiles", ())
    if not isinstance(profiles, (list, tuple)):
        return False
    profiles = list(reversed(profiles))
    if not all(isinstance(item, dict) for item in profiles):
        return False
    epoch, initial, open_slot = None, None, None
    source = None if sequential else plan["baseline_sha256"]
    progress, before = _Progress(), 1
    last_slot = None

    def consume(*, required=False):
        nonlocal last_slot
        if before > plan["round_limit"]:
            return False
        key = _binding(state["plan_digest"], epoch, before, source)
        if not profiles or profiles[-1].get("binding") != key:
            if required and _trigger(policy["mode"], progress.due, False):
                raise ValueError("Missing diagnostic receipt")
            return False
        if last_slot == (epoch, before):
            raise ValueError("Duplicate diagnostic slot")
        last_slot = (epoch, before)
        return _available(profiles.pop(), key, policy["mode"], progress)

    def new_proposal(record):
        number = record.get("round_number", before)
        if (source is None or type(number) is not int or not 0 < number <= plan["round_limit"]
                or record.get("reference_epoch") != epoch):
            raise ValueError("Invalid proposal boundary")
        if sequential:
            parent = record.get("parent")
            if (type(record.get("reference_epoch")) is not int or not isinstance(parent, dict)
                    or parent.get("sha256") != source):
                raise ValueError("Invalid proposal reference")
        if number == before:
            return True
        if not sequential or number != open_slot or not record.get("retry_of"):
            raise ValueError("Unexpected proposal number")
        return False

    # Only sequential attempts mix proposals with reference and final events.
    kinds = ("baseline", "refresh", "round", "final") if sequential else ("round",)
    for record in state.get("attempts", state["rounds"]):
        if not isinstance(record, dict) or record.get("kind") not in kinds:
            return False
        kind, verdict = record["kind"], record["assessment"]["verdict"]
        if kind in ("baseline", "refresh") and verdict == "PASS":
            if source is not None:
                consume()  # An issued tail may precede the reference refresh.
            source = record.get("parent_sha256") or record["candidate_sha256"]
            epoch, initial = record["reference_epoch"], record["assessment"]["score"]
            progress, before = _Progress(), open_slot or before
        if kind != "round":
            continue
        number = record.get("round_number", before)
        captured = False
        if new_proposal(record):
            captured = consume(required=True)
            before += 1
        elif record["best_after"]["sha256"] != source:
            # An issued receipt for the old parent stays historical after a retry.
            consume()
        score = initial if sequential else record["selection"]["best_score_before"]
        progress.settle(_selection(record, captured, score), policy["stall_rounds"])
        open_slot = number if verdict == "INCONCLUSIVE" else None
        source = record["best_after"]["sha256"]

    pending = state.get("pending") or {}
    required = pending.get("kind") == "round" and new_proposal(pending)
    if source is not None:
        consume(required=required)
    return not profiles


def feedback(state, *, before_round=None):
    """Only the session's bounded, path-free evidence is delivered to either agent."""
    profiles = state.get("search_profiles")
    if (profiles and state["state"] == "active"
            and profiles[-1]["binding"] == binding(state, before_round=before_round)):
        return {"profiling": profiles[-1]}
    return {}


def binding(state, *, before_round=None):
    number = len(state["rounds"]) + 1 if before_round is None else before_round
    return _binding(state["plan_digest"], state.get("reference_epoch"), number,
                    state["best"]["sha256"])


def _binding(plan_digest, epoch, number, source):
    return {"schema_version": 1, "plan_digest": plan_digest, "before_round": number,
            "reference_epoch": epoch, "source_sha256": source}


def directory(root, key):
    return root / "search-profiles" / digest(key)
