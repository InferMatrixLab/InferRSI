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
from pathlib import Path

from ..records.artifact_primitives import digest

POLICY_KEY = "direction_policy"
STATE_KEY = "direction_policy"
VERSION = 1
POLICIES = ("ucb",)
CONCLUSIVE = ("completed", "candidate_failure")
KINDS = ("initialization", "score_based", "singleton")
ARMED = "armed"
ACTIVE = "active"
EXHAUSTED = "exhausted"
_FIELDS = {"schema_version", "id", "mechanisms", "alpha", "plateau", "attempt_cap"}
_IDENTIFIER = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_BINDING = ("round", "diagnosis_id", "reference_epoch", "incumbent")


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
    name = document["id"]
    if name not in POLICIES:
        raise ValueError("Choose a direction policy among " + ", ".join(POLICIES))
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
            or not math.isfinite(plateau["epsilon"]) or not 0 <= plateau["epsilon"] < 1):
        raise ValueError("The plateau rule needs a positive integer window and an epsilon "
                         "between 0 and 1")
    cap = document["attempt_cap"]
    if type(cap) is not int or cap < 1:
        raise ValueError("The attempt cap must be a positive integer")
    if cap < len(ids):
        raise ValueError("The attempt cap must allow at least one attempt per declared mechanism")
    config = {"schema_version": 1, "id": name,
              "mechanisms": [{"id": item["id"], "skills": list(item["skills"])}
                             for item in mechanisms],
              "plateau": {"window": plateau["window"], "epsilon": float(plateau["epsilon"])},
              "attempt_cap": cap}
    alpha = document["alpha"]
    if type(alpha) not in (int, float) or not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("UCB needs a finite positive exploration coefficient alpha")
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
        "attempts": 0, "epoch": 0,
        "diagnosis_id": diagnoses[-1]["id"] if diagnoses else None,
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
    return 1 - after / before if metric == "minimize" else 1 - before / after


def plateau(policy: dict, rounds, best, metric: str) -> dict | None:
    """Detect a plateau: the last window of conclusive rounds gained at most epsilon.

    The gain compares the verified best after the window with the incumbent
    immediately before it. Inconclusive and interrupted rounds are not window members.
    """
    window, epsilon = policy["plateau"]["window"], policy["plateau"]["epsilon"]
    conclusive = [record for record in rounds
                  if record.get("assessment", {}).get("status") in CONCLUSIVE
                  and isinstance(record.get("selection"), dict)]
    if len(conclusive) < window:
        return None
    members = conclusive[-window:]
    if len({record.get("reference_epoch") for record in members}) != 1:
        return None
    before = members[0]["selection"].get("best_score_before")
    gain = improvement(metric, before, best)
    if gain is None or gain > epsilon:
        return None
    # The hit names its comparison base and the divisor, so the gain can be recomputed.
    return {"round": len(rounds), "window": window, "improvement": gain, "epsilon": epsilon,
            "incumbent_before_window": before, "best": best,
            "denominator": _denominator(metric, before, best)}


def _denominator(metric: str, before, best):
    """The divisor of a relative gain: the new best when maximizing, the incumbent otherwise."""
    return best if metric == "maximize" else before


def binding(state: dict, number: int, diagnosis_id) -> dict:
    """What a decision is bound to: the next round, the current diagnosis and incumbent."""
    return {"round": number, "diagnosis_id": diagnosis_id,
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
    excluded = [item for item in order if item not in available]
    arms = direction["arms"]
    decision = {
        "id": f"direction-{len(direction['decisions']) + 1:03d}", "round": number,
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


def current(receipt, ties, epoch: int) -> bool:
    """Whether an outstanding decision still matches the session it was issued for."""
    return bool(receipt) and receipt["epoch"] == epoch and all(
        receipt[key] == ties[key] for key in _BINDING)


def sync(direction: dict, policy: dict, ties: dict) -> dict:
    """Bring the outstanding decision up to date with the session; the caller persists it."""
    if direction["config_sha256"] != policy["config_sha256"]:
        raise ValueError("Direction policy state differs from the frozen plan")
    if direction["phase"] != ACTIVE:
        return direction
    if (direction["diagnosis_id"] != ties["diagnosis_id"]
            or direction["reference_epoch"] != ties["reference_epoch"]):
        # A new diagnosis or reference epoch starts fresh statistics; an ordinary
        # incumbent improvement does not.
        reason = ("reference_epoch" if direction["reference_epoch"] != ties["reference_epoch"]
                  else "diagnosis")
        direction["epoch"] += 1
        direction.update(diagnosis_id=ties["diagnosis_id"],
                         reference_epoch=ties["reference_epoch"], receipt=None, stop=None)
        for arm in direction["arms"].values():
            arm.update(pulls=0, reward=0.0)
        # The reset keeps its evidence: the diagnosis or reference epoch that started it.
        direction["resets"].append({
            "epoch": direction["epoch"], "round": ties["round"],
            "attempts": direction["attempts"], "reason": reason,
            "diagnosis_id": ties["diagnosis_id"], "reference_epoch": ties["reference_epoch"]})
    if current(direction["receipt"], ties, direction["epoch"]):
        return direction
    direction["receipt"] = None
    if direction["attempts"] >= policy["attempt_cap"]:
        direction.update(phase=EXHAUSTED, stop={"reason": "attempt_cap", "round": ties["round"]})
        return direction
    # Exclusions are an append-only log; only those of the current epoch apply.
    excluded = {item["mechanism_id"] for item in direction["exclusions"]
                if item["epoch"] == direction["epoch"]}
    available = [item for item in order_of(policy) if item not in excluded]
    if not available:
        # Nothing declared remains feasible: stop the search rather than invent an arm.
        direction.update(phase=EXHAUSTED,
                         stop={"reason": "no_available_mechanism", "round": ties["round"]})
        return direction
    decision = decide(policy, direction, ties["round"], ties, available)
    direction["decisions"].append({key: decision[key] for key in (
        "id", "round", "epoch", "kind", "mechanism_id", "available", "excluded",
        "availability")})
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
    conclusive = record["assessment"]["status"] in CONCLUSIVE
    value = None
    if conclusive:
        selection = record["selection"]
        value = reward(metric, selection["outcome"], selection["best_score_before"],
                       record["assessment"]["score"])
        attribute(direction, record[STATE_KEY]["mechanism_id"], value)
    record[STATE_KEY].update(conclusive=conclusive, reward=value)


def advance(direction: dict, policy: dict, state: dict, plan: dict, diagnosis_id) -> None:
    """Re-evaluate the policy after the round records or the diagnosis changed."""
    best = state["best"]["score"]
    if direction["phase"] == ARMED and best is not None:
        hit = plateau(policy, state["rounds"], best, plan["selection"]["direction"])
        if hit is not None:
            direction.update(phase=ACTIVE, plateau=hit, diagnosis_id=diagnosis_id,
                             reference_epoch=state.get("reference_epoch"))
    if direction["phase"] != ACTIVE:
        return
    rounds = len(state["rounds"])
    # No further round can be admitted against a decision issued now. A session held at
    # a cleanup gate still gets its decision: it stays valid once the gate is released.
    if (rounds >= plan["round_limit"] or state.get("pending")
            or state.get("state") == "completed" or state.get("integrity_error")):
        direction["receipt"] = None
        return
    sync(direction, policy, binding(state, rounds + 1, diagnosis_id))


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
            or any(not isinstance(item, dict) or item.get("mechanism_id") not in arms
                   or type(item.get("epoch")) is not int
                   or not isinstance(item.get("reason"), str) or not item["reason"].strip()
                   for item in exclusions)):
        raise ValueError("Direction policy state differs from the frozen plan")
    records = attributed(state)
    issued = [item["id"] for item in decisions]
    if (type(direction.get("attempts")) is not int or len(records) != direction["attempts"]
            or issued != [f"direction-{number:03d}" for number in range(1, len(issued) + 1)]
            or any(not isinstance(record[STATE_KEY], dict)
                   or record[STATE_KEY].get("receipt") not in issued for record in records)
            or any(item.get("receipt") not in issued for item in exclusions)):
        raise ValueError("Direction attempts differ from the retained decisions")
    # One decision admits one attempt or one exclusion: never both, never twice.
    consumed = [record[STATE_KEY]["receipt"] for record in records] + [
        item["receipt"] for item in exclusions]
    if len(consumed) != len(set(consumed)) or len(
            {(item["epoch"], item["mechanism_id"]) for item in exclusions}) != len(exclusions):
        raise ValueError("Direction decisions were consumed more than once")
    declared, by_id = order_of(policy), {item["id"]: item for item in decisions}
    excluded, epoch = set(), None
    for item in decisions:
        if item["epoch"] != epoch:
            epoch, excluded = item["epoch"], set()
        # Every decision logs the fallback and the exclusions recorded before it.
        if (item.get("available") != [name for name in declared if name not in excluded]
                or item.get("excluded") != [name for name in declared if name in excluded]
                or item.get("availability") != (
                    "declared_minus_exclusions" if excluded else "all_declared")):
            raise ValueError("Direction decisions differ from the recorded exclusions")
        excluded.update(other["mechanism_id"] for other in exclusions
                        if other["receipt"] == item["id"])
    if any(by_id[item["receipt"]]["epoch"] != item["epoch"] for item in exclusions):
        raise ValueError("Direction exclusions differ from the retained decisions")
    # A retained round may only claim the mechanism, epoch and available set of its decision.
    if any(any(record[STATE_KEY].get(key) != by_id[record[STATE_KEY]["receipt"]].get(key)
               for key in ("epoch", "kind", "mechanism_id", "available", "excluded"))
           for record in records):
        raise ValueError("Direction rounds differ from the retained decisions")
    if any(not isinstance(arm, dict) for arm in arms.values()):
        raise ValueError("Direction statistics differ from the retained rounds")
    totals = {key: [0, 0.0] for key in arms}
    for record in records:
        tied = record[STATE_KEY]
        if (type(tied.get("epoch")) is int and tied["epoch"] == direction["epoch"]
                and (record.get("assessment") or {}).get("status") in CONCLUSIVE):
            if (tied.get("mechanism_id") not in totals
                    or type(tied.get("reward")) not in (int, float)):
                raise ValueError("Direction statistics differ from the retained rounds")
            totals[tied["mechanism_id"]][0] += 1
            totals[tied["mechanism_id"]][1] += tied["reward"]
    if any(totals[key] != [arm.get("pulls"), arm.get("reward")] for key, arm in arms.items()):
        raise ValueError("Direction statistics differ from the retained rounds")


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
                  if record.get("assessment", {}).get("status") in CONCLUSIVE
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
        replay.append({"round": number, "available": list(tied["available"]),
                       "mechanism_id": round_robin(tied["available"], pulls, order)})
        sequence.append({
            "round": number, "receipt": tied["receipt"], "epoch": tied["epoch"],
            "mechanism_id": tied["mechanism_id"], "kind": tied["kind"],
            "status": record["assessment"]["status"], "reward": tied.get("reward"),
        })
        if record["assessment"]["status"] in CONCLUSIVE:
            pulls[tied["mechanism_id"]] = pulls.get(tied["mechanism_id"], 0) + 1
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
