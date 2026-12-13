"""Offline check of the direction policy rule on synthetic rewards (CPU only).

The selection rule is the one a session runs (harness.manager._direction_policy),
so the tables cannot drift from the implementation. The rewards are synthetic:
a mechanism has first and later success probabilities, and a success earns a
lognormal gain capped at one, like a session reward. The tables show the scale
of the UCB exploration bonus against the scale of measured gains, the pull
pattern to expect from each coefficient, and how often it leaves the diagnostic
round-robin sequence. `published` reproduces, with the session rule, the pull
patterns that were computed by hand before this tool existed. The tables
illustrate how alpha behaves; they are not device evidence and do not choose
alpha for a task.

    python tools/direction_alpha_replay.py                     # bonus table and scenarios
    python tools/direction_alpha_replay.py --attempts 8 20 --alphas 0.02 0.05 0.1
    python tools/direction_alpha_replay.py --repeats 500       # quick
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
from pathlib import Path

# Run from a plain checkout too: the rule is read from this tree, not from an installed copy.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from inferrsi.harness.manager import _direction_policy as policy_module  # noqa: E402

ARMS = 3
DEFAULT_ALPHAS = (0.02, 0.05, 0.1, 0.2, 0.5, 1.0)
DEFAULT_ATTEMPTS = (8, 12, 20)
GAIN_SCALES = (0.02, 0.05, 0.10)
LOG_SIGMA = 0.6
# Per mechanism: success probability of its first attempt, of later attempts, and the
# median gain on success. The first declared mechanism comes first. A first
# implementation often fails, so one scenario lowers every first-attempt rate.
SCENARIOS = {
    "dominant-first": ((0.7, 0.7, 0.08), (0.4, 0.4, 0.04), (0.2, 0.2, 0.01)),
    "dominant-last": ((0.2, 0.2, 0.01), (0.4, 0.4, 0.04), (0.7, 0.7, 0.08)),
    "equal": ((0.5, 0.5, 0.05), (0.5, 0.5, 0.05), (0.5, 0.5, 0.05)),
    "one-good": ((0.7, 0.7, 0.10), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
    "first-pull-penalty": ((0.2, 0.7, 0.08), (0.2, 0.4, 0.04), (0.2, 0.2, 0.01)),
    "all-dead": ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
}
# Pull patterns published on the governing Issue before this tool existed: three arms,
# eight attempts, every attempt of a mechanism yielding its fixed mean reward. Each row
# is (true mean rewards, alpha, published pull counts, published order or None).
# https://github.com/InferMatrixLab/InferRSI/issues/947#issuecomment-7350839423
PUBLISHED_ATTEMPTS = 8
PUBLISHED = (
    ((0.10, 0.02, 0.00), 1.0, [3, 3, 2], (0, 1, 2, 0, 1, 2, 0, 1)),
    ((0.05, 0.01, 0.00), 1.0, [3, 3, 2], (0, 1, 2, 0, 1, 2, 0, 1)),
    ((0.30, 0.00, 0.00), 1.0, [4, 2, 2], None),
    ((0.10, 0.02, 0.00), 0.1, [4, 2, 2], None),
    ((0.05, 0.01, 0.00), 0.1, [4, 2, 2], None),
)


def bonus_table(alphas, attempts, arms):
    """The UCB bonus for a least-pulled mechanism under balanced round-robin allocation."""
    rows = []
    for total in attempts:
        per_arm, rest = divmod(total, arms)
        if per_arm == 0:
            continue
        root = math.sqrt(2 * math.log(1 + total) / per_arm)
        rows.append({
            "attempts": total, "pulls_per_mechanism": per_arm, "mechanisms_with_extra_pull": rest,
            "bonus": {str(alpha): round(alpha * root, 6) for alpha in alphas},
            # The alpha at which the bonus equals a gain of this size.
            "alpha_for_gain": {str(gain): round(gain / root, 6) for gain in GAIN_SCALES},
        })
    return rows


def _policy(alpha, attempts):
    """The frozen policy for one UCB exploration coefficient."""
    return policy_module.freeze(policy_module.validate({
        "schema_version": 1, "id": "ucb",
        "mechanisms": [{"id": f"m{index}", "skills": []} for index in range(ARMS)],
        "alpha": alpha, "plateau": {"window": 3, "epsilon": 0.01}, "attempt_cap": attempts}))


def _reference(attempts):
    """The round-robin sequence a session report replays beside the selected one."""
    order = {f"m{index}": index for index in range(ARMS)}
    pulls, sequence = {}, []
    for _ in range(attempts):
        chosen = policy_module.round_robin(order, pulls, order)
        pulls[chosen] = pulls.get(chosen, 0) + 1
        sequence.append(order[chosen])
    return sequence


def _run(policy, attempts, reward):
    """Decide and attribute `attempts` times; `reward(mechanism_id, first)` values each pull."""
    direction = policy_module.initial(policy, {}, policy_module.ACTIVE)
    sequence, kinds, total = [], [], 0.0
    for number in range(1, attempts + 1):
        receipt = policy_module.decide(policy, direction, number)
        chosen = receipt["mechanism_id"]
        value = reward(chosen, direction["arms"][chosen]["pulls"] == 0)
        direction["attempts"] += 1
        direction["receipt"] = None
        policy_module.attribute(direction, chosen, value)
        sequence.append(int(chosen[1:]))
        kinds.append(receipt["kind"])
        total += value
    return sequence, kinds, total


def _draw(mechanism, first, rng):
    """Reward of one attempt: a success is an adopted candidate with a lognormal gain."""
    first_rate, later_rate, gain = mechanism
    if rng.random() >= (first_rate if first else later_rate):
        return 0.0
    return min(1.0, rng.lognormvariate(math.log(gain), LOG_SIGMA))


def _mean_gain(gain):
    """Mean of a successful draw with the same cap as _draw."""
    if not gain:
        return 0.0
    # For X lognormal with median gain, E[min(X, 1)] = E[X * 1{X < 1}] + P(X >= 1).
    cdf = statistics.NormalDist().cdf
    z = -math.log(gain) / LOG_SIGMA
    return gain * math.exp(LOG_SIGMA ** 2 / 2) * cdf(z - LOG_SIGMA) + cdf(-z)


def trajectory(policy, arms, attempts, rng):
    """Run one budget of attempts with the session rule on synthetic rewards."""
    return _run(policy, attempts,
                lambda chosen, first: _draw(arms[int(chosen[1:])], first, rng))


def pull_pattern(means, alpha, attempts):
    """Sequence and pull counts when every pull of a mechanism yields its fixed mean reward."""
    sequence, _, _ = _run(_policy(alpha, attempts), attempts,
                          lambda chosen, first: means[int(chosen[1:])])
    return sequence, [sequence.count(index) for index in range(ARMS)]


def published_table():
    """Reproduce the pull patterns published on the Issue before this tool existed."""
    rows = []
    for means, alpha, published, order in PUBLISHED:
        sequence, pulls = pull_pattern(means, alpha, PUBLISHED_ATTEMPTS)
        rows.append({
            "mean_rewards": list(means), "alpha": alpha, "attempts": PUBLISHED_ATTEMPTS,
            "sequence": sequence, "pulls": pulls,
            "matches_published": (pulls == published
                                  and (order is None or sequence == list(order))),
        })
    return rows


def _mean(values):
    present = [value for value in values if value is not None]
    return round(statistics.mean(present), 6) if present else None


def simulate(name, arms, alpha, attempts, repeats, seed):
    """Collect one coefficient's outcome distribution over `repeats` independent budgets."""
    policy = _policy(alpha, attempts)
    rng = random.Random(f"{seed}:{name}:{alpha!r}")
    expected = [(first, later, _mean_gain(gain)) for first, later, gain in arms]
    top = max((first + (attempts - 1) * later) * mean for first, later, mean in expected)
    reference = _reference(attempts)
    totals, shares, departures, scores, patterns = [], [], [], [], []
    for _ in range(repeats):
        sequence, kinds, total = trajectory(policy, arms, attempts, rng)
        totals.append(total)
        # Every arm is initialized once. Compare with spending the budget on the best fixed arm.
        pulls = [sequence.count(index) for index in range(ARMS)]
        attained = sum((first + (count - 1) * later) * mean
                       for count, (first, later, mean) in zip(pulls, expected))
        shares.append(attained / top if top else None)
        departures.append(sequence != reference)
        scores.append(kinds.count("score_based"))
        patterns.append(pulls)
    return {
        "scenario": name, "attempts": attempts, "alpha": policy["alpha"],
        "mean_reward": _mean(totals),
        "monte_carlo_se": (round(statistics.stdev(totals) / math.sqrt(repeats), 6)
                           if repeats > 1 else None),
        # The pull pattern to expect from this coefficient: mean pulls per mechanism, and
        # the pulls the diagnostic round-robin sequence would spend.
        "mean_pulls": [round(sum(pull[index] for pull in patterns) / len(patterns), 6)
                       for index in range(ARMS)],
        "round_robin_pulls": [reference.count(index) for index in range(ARMS)],
        "best_arm_share": _mean(shares), "departs_from_round_robin": _mean(departures),
        "score_based_decisions": _mean(scores),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--alphas", type=float, nargs="+", default=DEFAULT_ALPHAS,
                        help="UCB exploration coefficients to compare")
    parser.add_argument("--attempts", type=int, nargs="+", default=DEFAULT_ATTEMPTS,
                        help=f"attempt budgets after the plateau (at least {ARMS})")
    parser.add_argument("--repeats", type=int, default=2000,
                        help="independent simulated budgets per table row")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if args.repeats < 2:
        parser.error("need at least two repeats")
    # Validate every requested policy before starting the simulations.
    try:
        for attempts in args.attempts:
            for alpha in args.alphas:
                _policy(alpha, attempts)
    except ValueError as error:
        parser.error(str(error))
    rows = [simulate(name, arms, alpha, attempts, args.repeats, args.seed)
            for attempts in args.attempts for name, arms in SCENARIOS.items()
            for alpha in args.alphas]
    print(json.dumps({
        "settings": {**vars(args), "arms": ARMS, "log_sigma": LOG_SIGMA},
        "bonus": bonus_table(args.alphas, args.attempts, ARMS),
        "rows": rows,
        "published": published_table(),
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
