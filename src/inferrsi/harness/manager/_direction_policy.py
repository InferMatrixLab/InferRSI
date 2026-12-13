"""Opt-in direction-selection policy for ordinary packaged-task sessions.

Manager owns the loop: it admits a round only against the outstanding one-time
decision receipt and feeds each settled round back here. This module keeps the
policy configuration, the plateau rule, the UCB selection rule, the reward and
the incremental arm statistics. It is pure bookkeeping: it starts no process,
reads no session file at settlement time and never changes a budget. No
applicability filter exists in this version: each decision offers every declared
mechanism of the frozen configuration, minus the mechanisms excluded as
infeasible in the current epoch. A deterministic round-robin sequence is kept
only as a diagnostic to replay beside the selected one.
"""

import hashlib
import json
import math
import random
import re
import sys
import uuid
from collections import deque
from decimal import Decimal
from pathlib import Path

from ..records.artifact_primitives import digest

POLICY_KEY = "direction_policy"
STATE_KEY = "direction_policy"
VERSION = 1
KINDS = ("initialization", "score_based", "singleton")
ARMED = "armed"
ACTIVE = "active"
EXHAUSTED = "exhausted"
_FIELDS = {"schema_version", "id", "mechanisms", "alpha", "plateau", "attempt_cap"}
_IDENTIFIER = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_DECISION = ("id", "round", "epoch", "kind", "mechanism_id", "available", "excluded",
             "availability")


def read(path: Path) -> dict:
    """Read and validate a caller-supplied policy before any session record is written."""
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError("The direction policy must name a regular JSON file")
    with path.open("rb") as stream:
        raw = stream.read(65537)
    if len(raw) > 65536:
        raise ValueError("The direction policy file exceeds 64 KiB")
    try:
        document = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError) as error:
        raise ValueError("The direction policy file must contain a UTF-8 JSON object") from error
    return validate(document)


def validate(document) -> dict:
    """Return the canonical configuration, or name the first invalid declaration."""
    if not isinstance(document, dict) or set(document) != _FIELDS:
        raise ValueError("A direction policy declares schema_version, id, mechanisms, alpha, "
                         "plateau and attempt_cap, and no other field")
    if type(document["schema_version"]) is not int or document["schema_version"] != 1:
        raise ValueError("Unsupported direction policy schema")
    if document["id"] != "ucb":
        raise ValueError("Only the ucb direction policy is supported")
    mechanisms = document["mechanisms"]
    if not isinstance(mechanisms, list) or not mechanisms:
        raise ValueError("Declare at least one mechanism")
    ids = []
    for item in mechanisms:
        if (not isinstance(item, dict) or set(item) != {"id", "skills"}
                or not isinstance(item["id"], str) or not _IDENTIFIER.fullmatch(item["id"])
                or not isinstance(item["skills"], list)
                or any(not isinstance(skill, str) or not skill.strip() for skill in item["skills"])
                or len(set(item["skills"])) != len(item["skills"])):
            raise ValueError("Each mechanism declares a lowercase id and a list of distinct "
                             "skill ids")
        ids.append(item["id"])
    if len(set(ids)) != len(ids):
        raise ValueError("Declare each mechanism once; the list order breaks ties")
    plateau = document["plateau"]
    if (not isinstance(plateau, dict) or set(plateau) != {"window", "epsilon"}
            or type(plateau["window"]) is not int or plateau["window"] < 1
            or type(plateau["epsilon"]) not in (int, float)
            or not 0 <= plateau["epsilon"] < 1):
        raise ValueError("The plateau rule needs a positive integer window and an epsilon "
                         "between 0 and 1")
    cap = document["attempt_cap"]
    if type(cap) is not int or cap < 1:
        raise ValueError("The attempt cap must be a positive integer")
    if cap < len(ids):
        raise ValueError("The attempt cap must allow at least one attempt per declared mechanism")
    config = {"schema_version": 1, "id": "ucb",
              "mechanisms": [{"id": item["id"], "skills": list(item["skills"])}
                             for item in mechanisms],
              "plateau": {"window": plateau["window"], "epsilon": float(plateau["epsilon"])},
              "attempt_cap": cap}
    alpha = document["alpha"]
    # Even a once-tried mechanism must have a finite, JSON-serializable bonus at the cap.
    if (type(alpha) not in (int, float) or not 0 < alpha <= sys.float_info.max
            or not math.isfinite(alpha * math.sqrt(2 * math.log(1 + cap)))):
        raise ValueError("UCB needs a positive alpha with a finite exploration bonus")
    config["alpha"] = float(alpha)
    return config


def freeze(config: dict) -> dict:
    """Bind a validated configuration to its rule version and configuration digest."""
    identity = {key: value for key, value in config.items() if key != "schema_version"}
    identity["version"] = VERSION
    return {**config, "version": VERSION, "config_sha256": digest(identity)}


def frozen(plan: dict) -> dict | None:
    """Return the policy receipt frozen in a plan, or None when the session has none."""
    receipt = plan.get(POLICY_KEY)
    if receipt is None:
        return None
    if (not isinstance(receipt, dict) or type(receipt.get("version")) is not int
            or receipt["version"] != VERSION):
        raise ValueError("Frozen direction policy changed")
    identity = {key: value for key, value in receipt.items()
                if key not in ("schema_version", "config_sha256")}
    if digest(identity) != receipt.get("config_sha256"):
        raise ValueError("Frozen direction policy changed")
    return freeze(validate({key: receipt[key] for key in _FIELDS if key in receipt}))


def initial(policy: dict, state: dict, phase: str) -> dict:
    """Start empty statistics: pre-checkpoint rounds give context, not reward attribution."""
    diagnoses = state.get("diagnoses") or []
    return {
        "schema_version": 1, "config_sha256": policy["config_sha256"], "phase": phase,
        "session_id": uuid.uuid4().hex, "attempts": 0, "epoch": 0,
        "bottleneck": diagnoses[-1].get("bottleneck") if diagnoses else None,
        "reference_epoch": state.get("reference_epoch"),
        "resets": [], "plateau": None, "receipt": None, "exclusions": [], "stop": None,
        "arms": {mechanism["id"]: {"pulls": 0, "reward": 0.0}
                 for mechanism in policy["mechanisms"]},
        "decisions": [],
    }


def improvement(metric: str, before, after) -> float | None:
    """Relative gain of `after` over `before` on the frozen selection metric."""
    if (type(before) not in (int, float) or type(after) not in (int, float)
            or not math.isfinite(before) or not math.isfinite(after) or before <= 0 or after <= 0):
        return None
    # Compare the decimal scores as recorded. A float subtraction can turn 1.98 -> 2 into
    # a gain just above 1%, while a tolerance would also accept genuinely larger gains.
    before, after = Decimal(str(before)), Decimal(str(after))
    return float((before - after) / before if metric == "minimize" else (after - before) / after)


def is_conclusive(assessment: dict) -> bool:
    """An evaluation can finish successfully without a conclusive verdict."""
    return (assessment.get("status") in ("completed", "candidate_failure")
            and assessment.get("verdict") != "INCONCLUSIVE")


def plateau(policy: dict, rounds, metric: str) -> dict | None:
    """Find the first qualifying window using only retained conclusive rounds."""
    window, epsilon = policy["plateau"]["window"], policy["plateau"]["epsilon"]
    members = deque()
    for number, record in enumerate(rounds, 1):
        if not is_conclusive(record["assessment"]):
            continue
        if members and record.get("reference_epoch") != members[-1].get("reference_epoch"):
            members.clear()
        members.append(record)
        if len(members) < window:
            continue
        start = members.popleft()["selection"]
        before = start["best_score_before"]
        best = record["best_after"]["score"]
        gain = improvement(metric, before, best)
        if gain is not None and gain <= epsilon:
            hit = {"round": number, "window": window, "improvement": gain, "epsilon": epsilon,
                   "incumbent_before_window": before, "best": best,
                   "denominator": best if metric == "maximize" else before}
            # Earlier sessions retained scores only in the window comparison.
            if "best_sha256_before" in start:
                hit.update(incumbent_before_window_sha256=start["best_sha256_before"],
                           best_sha256=record["best_after"]["sha256"])
            return hit
    return None


def binding(state: dict, number: int, diagnosis_id) -> dict:
    """What a decision is bound to: the next round, the current diagnosis and incumbent."""
    diagnoses = state.get("diagnoses")
    return {"round": number, "diagnosis_id": diagnosis_id,
            "bottleneck": diagnoses[-1].get("bottleneck") if diagnosis_id and diagnoses else None,
            "reference_epoch": state.get("reference_epoch"),
            "incumbent": state["best"]["sha256"]}


def _index(arm: dict, total: int, alpha: float) -> float:
    return arm["reward"] / arm["pulls"] + alpha * math.sqrt(2 * math.log(1 + total) / arm["pulls"])


def selection_stream(seed: int, epoch: int, number: int) -> random.Random:
    """The policy-selection generator of one decision, separate from every other one.

    It is keyed by an integer digest of the seed, epoch and round, so a replay or
    a resumed session reproduces the same draws without relying on how the
    interpreter hashes a string seed, and no other generator shares its state.
    UCB draws no random number; a selection rule that does must draw from here
    and nowhere else, so policy draws never alter candidate generation.
    """
    keyed = hashlib.sha256(f"{seed}:{epoch}:{number}".encode()).digest()
    return random.Random(int.from_bytes(keyed[:8], "big"))


def round_robin(available, pulls: dict, order: dict):
    """The diagnostic sequence: the least pulled available mechanism, ties in declaration order."""
    return min(available, key=lambda item: (pulls.get(item, 0), order[item]))


def decide(policy: dict, direction: dict, number: int, ties=None, available=None) -> dict:
    """Select the mechanism for one round from `available`; `ties` binds that round.

    No applicability filter exists in this version, so the available set is every
    declared mechanism minus the exclusions recorded for the epoch. Each decision
    logs that fallback and the exclusions it applied. UCB is deterministic: an
    untried available arm comes first, then the index decides and the declaration
    order breaks equal scores.
    """
    order = {mechanism["id"]: index for index, mechanism in enumerate(policy["mechanisms"])}
    available = list(order) if available is None else list(available)
    available_ids = set(available)
    excluded = [item for item in order if item not in available_ids]
    arms = direction["arms"]
    decision = {
        "id": f"direction-{direction['session_id']}-{len(direction['decisions']) + 1:03d}",
        "round": number,
        "epoch": direction["epoch"], **(ties or {}), "available": available, "excluded": excluded,
        "availability": "declared_minus_exclusions" if excluded else "all_declared",
        "kind": None, "mechanism_id": None,
        "skills": {mechanism["id"]: mechanism["skills"] for mechanism in policy["mechanisms"]},
    }
    if len(available) == 1:
        decision.update(kind="singleton", mechanism_id=available[0])
    elif any(arms[item]["pulls"] == 0 for item in available):
        decision.update(kind="initialization", mechanism_id=next(
            item for item in available if arms[item]["pulls"] == 0))
    else:
        total = sum(arm["pulls"] for arm in arms.values())
        scores = {item: _index(arms[item], total, policy["alpha"]) for item in available}
        decision.update(
            kind="score_based", scores=scores,
            mechanism_id=max(available, key=lambda item: (scores[item], -order[item])))
    return decision


def sync(direction: dict, policy: dict, ties: dict) -> dict:
    """Bring the outstanding decision up to date with the session; the caller persists it."""
    if direction["config_sha256"] != policy["config_sha256"]:
        raise ValueError("Direction policy state differs from the frozen plan")
    if direction["phase"] != ACTIVE:
        return direction
    if (direction["bottleneck"] != ties["bottleneck"]
            or direction["reference_epoch"] != ties["reference_epoch"]):
        # Re-recording the same bottleneck renews the receipt but preserves the evidence.
        reason = ("reference_epoch" if direction["reference_epoch"] != ties["reference_epoch"]
                  else "diagnosis")
        direction["epoch"] += 1
        direction.update(bottleneck=ties["bottleneck"],
                         reference_epoch=ties["reference_epoch"], receipt=None, stop=None)
        for arm in direction["arms"].values():
            arm.update(pulls=0, reward=0.0)
        # The reset keeps its evidence: the diagnosis or reference epoch that started it.
        direction["resets"].append({
            "epoch": direction["epoch"], "round": ties["round"],
            "attempts": direction["attempts"], "reason": reason,
            "diagnosis_id": ties["diagnosis_id"], "reference_epoch": ties["reference_epoch"]})
    if direction["attempts"] >= policy["attempt_cap"]:
        direction.update(phase=EXHAUSTED, receipt=None,
                         stop={"reason": "attempt_cap", "round": ties["round"]})
        return direction
    receipt = direction["receipt"]
    if receipt and all(receipt[key] == value for key, value in ties.items()):
        return direction
    # Exclusions are an append-only log; only those of the current epoch apply.
    excluded = {item["mechanism_id"] for item in direction["exclusions"]
                if item["epoch"] == direction["epoch"]}
    available = [item for item in order_of(policy) if item not in excluded]
    if not available:
        # Nothing declared remains feasible: stop the search rather than invent an arm.
        direction.update(phase=EXHAUSTED, receipt=None,
                         stop={"reason": "no_available_mechanism", "round": ties["round"]})
        return direction
    decision = decide(policy, direction, ties["round"], ties, available)
    direction["decisions"].append({key: decision[key] for key in _DECISION})
    direction["receipt"] = decision
    return direction


def order_of(policy: dict) -> list:
    """The declared mechanism ids; the declaration order breaks every tie."""
    return [mechanism["id"] for mechanism in policy["mechanisms"]]


def exclude(direction: dict, mechanism_id: str, reason: str, now: float) -> None:
    """Spend the outstanding decision on a verified infeasible direction.

    The mechanism leaves the available set for the rest of the epoch and keeps its
    statistics; the next sync issues a new decision without spending an attempt.
    """
    direction["exclusions"].append({
        "mechanism_id": mechanism_id, "receipt": direction["receipt"]["id"],
        "epoch": direction["epoch"], "reason": reason.strip(), "recorded_at": now})
    direction["receipt"] = None


def reward(metric: str, outcome: str, before, score) -> float:
    """Normalized marginal gain of an adopted candidate; every other conclusive result is zero."""
    if outcome != "adopted":
        return 0.0
    value = improvement(metric, before, score)
    return 0.0 if value is None else min(max(value, 0.0), 1.0)


def attribute(direction: dict, mechanism_id: str, value: float) -> None:
    """Count one conclusive pull of a mechanism."""
    arm = direction["arms"][mechanism_id]
    arm["pulls"] += 1
    arm["reward"] += value


def settle(direction: dict, record: dict, metric: str) -> None:
    """Attribute one settled round; an inconclusive round consumes budget only."""
    conclusive = is_conclusive(record["assessment"])
    value = None
    if conclusive:
        selection = record["selection"]
        value = reward(metric, selection["outcome"], selection["best_score_before"],
                       record["assessment"]["score"])
        attribute(direction, record[STATE_KEY]["mechanism_id"], value)
    record[STATE_KEY].update(conclusive=conclusive, reward=value)


def _can_issue(state, plan):
    # A cleanup gate can be released. Keep the decision available when that happens.
    return (len(state["rounds"]) < plan["round_limit"] and state.get("state") != "completed"
            and not state.get("integrity_error") and not state.get("pending"))


def advance(direction: dict, policy: dict, state: dict, plan: dict, diagnosis_id) -> None:
    """Re-evaluate the policy after the round records or the diagnosis changed."""
    ties = binding(state, len(state["rounds"]) + 1, diagnosis_id)
    if direction["phase"] == ARMED:
        hit = plateau(policy, state["rounds"], plan["selection"]["direction"])
        if hit is not None:
            direction.update(phase=ACTIVE, plateau=hit,
                             bottleneck=ties["bottleneck"], reference_epoch=ties["reference_epoch"])
    if direction["phase"] != ACTIVE:
        return
    if not _can_issue(state, plan) and direction["attempts"] < policy["attempt_cap"]:
        direction["receipt"] = None
        return
    sync(direction, policy, ties)


def attributed(state: dict) -> list:
    """Every admitted attempt record, including an in-flight or unrun one."""
    return [record for record in (
        *state.get("rounds", ()), *state.get("unrun_attempts", ()),
        *([state["pending"]] if state.get("pending") else []),
    ) if record.get(STATE_KEY) is not None]


def exposures(state: dict) -> dict:
    """Admitted attempts by decision kind.

    Only a round is an exposure: a decision spent on an exclusion, or left outstanding
    when the search ended, tested nothing. An effective UCB exposure is the
    `score_based` count, a choice between already-tried feasible mechanisms.
    """
    counts = dict.fromkeys(KINDS, 0)
    for record in attributed(state):
        counts[record[STATE_KEY]["kind"]] += 1
    return counts


def verify(state: dict, plan: dict) -> None:
    """Check the statistics against the retained records, so a repeated settlement is visible."""
    policy = frozen(plan)
    direction = state.get(STATE_KEY)
    if policy is None or not isinstance(direction, dict):
        raise ValueError("Direction policy state differs from the frozen plan")
    arms, decisions = direction.get("arms"), direction.get("decisions")
    exclusions = direction.get("exclusions")
    resets = direction.get("resets")
    if (direction.get("schema_version") != 1
            or not isinstance(direction.get("session_id"), str)
            or not re.fullmatch("[0-9a-f]{32}", direction["session_id"])
            or direction.get("config_sha256") != policy["config_sha256"]
            or direction.get("phase") not in (ARMED, ACTIVE, EXHAUSTED)
            or (direction.get("stop") is None) != (direction.get("phase") != EXHAUSTED)
            or not isinstance(arms, dict)
            or set(arms) != {m["id"] for m in policy["mechanisms"]}
            or not isinstance(decisions, list)
            or not isinstance(exclusions, list)
            # Each reset starts one epoch, so the epoch counter equals the reset count.
            or not isinstance(resets, list) or type(direction.get("epoch")) is not int
            or direction["epoch"] != len(resets)
            or [item.get("epoch") if isinstance(item, dict) else None for item in resets]
            != list(range(1, len(resets) + 1))
            or any(not isinstance(item, dict) or not isinstance(item.get("id"), str)
                   or type(item.get("epoch")) is not int
                   or item.get("kind") not in KINDS for item in decisions)
            or any(not isinstance(item, dict) or not isinstance(item.get("mechanism_id"), str)
                   or item["mechanism_id"] not in arms
                   or type(item.get("epoch")) is not int
                   or not isinstance(item.get("reason"), str) or not item["reason"].strip()
                   for item in exclusions)):
        raise ValueError("Direction policy state differs from the frozen plan")
    records = attributed(state)
    issued = {item["id"] for item in decisions}
    if (type(direction.get("attempts")) is not int or len(records) != direction["attempts"]
            or len(records) > policy["attempt_cap"]
            or (direction["phase"] == ARMED and decisions)
            or any(not isinstance(record[STATE_KEY], dict)
                   or not isinstance(record[STATE_KEY].get("receipt"), str)
                   or record[STATE_KEY]["receipt"] not in issued for record in records)
            or any(not isinstance(item.get("receipt"), str) or item["receipt"] not in issued
                   for item in exclusions)):
        raise ValueError("Direction attempts differ from the retained decisions")
    # One decision admits one attempt or one exclusion: never both, never twice.
    consumed = [record[STATE_KEY]["receipt"] for record in records] + [
        item["receipt"] for item in exclusions]
    if len(consumed) != len(set(consumed)) or len(
            {(item["epoch"], item["mechanism_id"]) for item in exclusions}) != len(exclusions):
        raise ValueError("Direction decisions were consumed more than once")
    # Replay in issuance order. An unrun attempt or exclusion leaves the round number open.
    attempts = {record[STATE_KEY]["receipt"]: record for record in records}
    removed = {item["receipt"]: item for item in exclusions}
    declared, excluded = order_of(policy), set()
    replay = {"session_id": direction["session_id"], "epoch": 0, "decisions": [],
              "arms": {key: {"pulls": 0, "reward": 0.0} for key in declared}}
    hit = plateau(policy, state["rounds"], plan["selection"]["direction"])
    if (digest(direction.get("plateau")) != digest(hit)
            or (hit is None) != (direction["phase"] == ARMED)):
        raise ValueError("Direction plateau differs from the retained rounds")
    number = hit["round"] + 1 if hit else 1
    decision = None
    for item in decisions:
        if item["epoch"] == replay["epoch"] + 1:
            replay["epoch"] += 1
            excluded.clear()
            for arm in replay["arms"].values():
                arm.update(pulls=0, reward=0.0)
        available = [key for key in declared if key not in excluded]
        if not available:
            raise ValueError("Direction decision has no available mechanism")
        decision = decide(policy, replay, number, available=available)
        if item != {key: decision[key] for key in _DECISION}:
            raise ValueError("Direction decision differs from the replayed selection")
        replay["decisions"].append(item)
        if exclusion := removed.get(item["id"]):
            if any(exclusion[key] != item[key] for key in ("epoch", "mechanism_id")):
                raise ValueError("Direction exclusion differs from the retained decision")
            excluded.add(item["mechanism_id"])
        if record := attempts.get(item["id"]):
            tied = record[STATE_KEY]
            if any(tied.get(key) != item[key] for key in (
                    "epoch", "kind", "mechanism_id", "available", "excluded")):
                raise ValueError("Direction round differs from the retained decision")
            if record.get("assessment", {}).get("status") not in (None, "not_started"):
                if number > len(state["rounds"]) or state["rounds"][number - 1] is not record:
                    raise ValueError("Direction decision bound to the wrong round")
                feedback = {"mechanism_id": item["mechanism_id"]}
                settle(replay, {**record, STATE_KEY: feedback}, plan["selection"]["direction"])
                if any(tied.get(key) != value for key, value in feedback.items()):
                    raise ValueError("Direction feedback differs from the retained round")
                number += 1
    if replay["epoch"] != direction["epoch"] or replay["arms"] != arms:
        raise ValueError("Direction statistics differ from the retained rounds")
    if direction["phase"] != ARMED and number != len(state["rounds"]) + 1:
        raise ValueError("Direction rounds differ from the retained decisions")
    pending = state.get("pending") or {}
    diagnoses = state.get("diagnoses")
    latest = diagnoses[-1]["id"] if diagnoses else None
    ties = binding(state, number, latest)
    if direction["phase"] == ACTIVE and (_can_issue(state, plan) or pending.get("kind") == "round"):
        if any(direction.get(key) != ties[key] for key in ("bottleneck", "reference_epoch")):
            raise ValueError("Direction epoch differs from the current diagnosis")
    if direction["phase"] == ACTIVE and pending.get("kind") == "round":
        # No new decision can be issued until the admitted attempt is settled.
        if (not decision or attempts.get(decision["id"]) is not pending
                or pending.get("diagnosis_id") != latest):
            raise ValueError("Direction pending round differs from the latest decision")
    elif pending.get(STATE_KEY) is not None:
        raise ValueError("Direction pending binding is not for an active round")
    stop = None
    if len(records) == policy["attempt_cap"] and pending.get("kind") != "round":
        stop = {"reason": "attempt_cap", "round": number}
    elif len(excluded) == len(declared):
        stop = {"reason": "no_available_mechanism", "round": number}
    if direction.get("stop") != stop:
        raise ValueError("Direction stop differs from the retained decisions")
    expected = None
    if direction["phase"] == ACTIVE and _can_issue(state, plan):
        if not decision or decision["id"] in consumed:
            raise ValueError("Direction policy has no outstanding decision")
        expected = {**decision, **ties}
    if "receipt" not in direction or direction["receipt"] != expected:
        raise ValueError("Direction receipt differs from the replayed decision")


def _arms(direction: dict, policy: dict) -> list:
    return [{"id": mechanism["id"], "skills": mechanism["skills"],
             "pulls": direction["arms"][mechanism["id"]]["pulls"],
             "mean_reward": (direction["arms"][mechanism["id"]]["reward"]
                             / direction["arms"][mechanism["id"]]["pulls"]
                             if direction["arms"][mechanism["id"]]["pulls"] else None)}
            for mechanism in policy["mechanisms"]]


def view(direction: dict, policy: dict, state: dict, metric: str) -> dict:
    """Project the policy for status: the current decision and incremental statistics."""
    window, epsilon = policy["plateau"]["window"], policy["plateau"]["epsilon"]
    conclusive = [record for record in state["rounds"]
                  if is_conclusive(record.get("assessment", {}))
                  and isinstance(record.get("selection"), dict)]
    before, gain = None, None
    if conclusive:
        before = conclusive[-min(window, len(conclusive))]["selection"].get("best_score_before")
        gain = improvement(metric, before, state["best"]["score"])
    kinds = exposures(state)
    return {
        "policy": policy["id"], "version": policy["version"],
        "config_sha256": policy["config_sha256"], "phase": direction["phase"],
        "attempts": direction["attempts"], "attempt_cap": policy["attempt_cap"],
        "epoch": direction["epoch"], "epoch_resets": len(direction["resets"]),
        "exposures": kinds, "effective_exposures": kinds["score_based"],
        "arms": _arms(direction, policy),
        "plateau": direction["plateau"],
        "window": {"conclusive_rounds": len(conclusive), "window": window,
                   "incumbent_before_window": before, "improvement": gain, "epsilon": epsilon},
        "excluded": [{"mechanism_id": item["mechanism_id"], "reason": item["reason"]}
                     for item in direction["exclusions"] if item["epoch"] == direction["epoch"]],
        "stop": direction["stop"], "receipt": direction["receipt"],
    }


def report(direction: dict, policy: dict, state: dict) -> dict:
    """Project the policy for summary: the mechanism sequence beside a round-robin replay.

    An effective exposure is a score-based choice between tried feasible mechanisms;
    initialization and singleton attempts are reported beside it, not counted in it.
    """
    order = {mechanism["id"]: index for index, mechanism in enumerate(policy["mechanisms"])}
    pulls, epoch, sequence, replay = {}, None, [], []
    kinds = exposures(state)
    for number, record in enumerate(state["rounds"], 1):
        tied = record.get(STATE_KEY)
        if tied is None:
            continue
        if tied["epoch"] != epoch:
            epoch, pulls = tied["epoch"], {}
        chosen = round_robin(tied["available"], pulls, order)
        replay.append({"round": number, "available": list(tied["available"]),
                       "mechanism_id": chosen})
        sequence.append({
            "round": number, "receipt": tied["receipt"], "epoch": tied["epoch"],
            "mechanism_id": tied["mechanism_id"], "kind": tied["kind"],
            "status": record["assessment"]["status"], "reward": tied.get("reward"),
        })
        if is_conclusive(record["assessment"]):
            pulls[chosen] = pulls.get(chosen, 0) + 1
    return {
        "policy": policy["id"], "config_sha256": policy["config_sha256"],
        "phase": direction["phase"], "stop": direction["stop"],
        "attempts": direction["attempts"],
        "attempt_cap": policy["attempt_cap"], "exposures": kinds,
        "effective_exposures": kinds["score_based"],
        "epoch_resets": direction["resets"], "exclusions": direction["exclusions"],
        "arms": _arms(direction, policy),
        "plateau": direction["plateau"], "sequence": sequence,
        "round_robin_replay": replay,
    }
