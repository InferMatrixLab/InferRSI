"""Independent forced guesses about the final rendered material, never a live judge."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from .cards import digest, finite


@dataclass(frozen=True)
class Sample:
    pair: str
    arm: str
    rendered: bytes


@dataclass(frozen=True)
class Guess:
    seen_sha256: str
    arm: str


def shuffle(samples: tuple[Sample, ...], seed: int) -> tuple[Sample, ...]:
    """Private key. Show the independent rater only each rendered payload in order."""
    n = len(samples)
    if (not n or n % 2 or len({s.pair for s in samples}) != n
            or any(not s.pair or type(s.rendered) is not bytes or not s.rendered for s in samples)
            or any(sum(s.arm == arm for s in samples) != n // 2 for arm in ("A", "B"))
            or type(seed) is not int):
        raise ValueError("Expected balanced, independent samples")
    ordered = list(samples)
    random.Random(seed).shuffle(ordered)
    return tuple(ordered)


def check_blinding(samples: tuple[Sample, ...], guesses: tuple[Guess, ...], *,
                   seed: int, margin: float, alpha: float, independent: bool, leak: bool):
    """A two-sided Hoeffding interval must fit wholly inside the equivalence band."""
    if (not finite(margin) or not 0 < margin < 0.5 or not finite(alpha) or not 0 < alpha < 1
            or len(guesses) != len(samples)):
        raise ValueError("Invalid registered bounds or missing guesses")
    correct = 0
    for sample, guess in zip(shuffle(samples, seed), guesses):
        if guess.arm not in ("A", "B") or guess.seen_sha256 != digest(sample.rendered):
            raise ValueError("Missing forced choice or different final material")
        correct += sample.arm == guess.arm
    n = len(samples)
    rate = correct / n
    radius = math.sqrt(math.log(2 / alpha) / (2 * n))
    lo, hi = max(0, rate - radius), min(1, rate + radius)
    return {"n": n, "correct": correct, "interval": (lo, hi),
            "eligible": independent is True and leak is False
            and lo >= 0.5 - margin and hi <= 0.5 + margin}
