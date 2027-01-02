"""Generic asynchronous media/communication quality gate.

The gate checks protocol identity and output parity. It reports execution-time
fallback separately and never turns restart or hot-update savings into a model
performance score.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping

_SHA256 = re.compile(r"[0-9a-fA-F]{64}")


def _digest(value: object) -> bool:
    return isinstance(value, str) and bool(_SHA256.fullmatch(value.removeprefix("sha256:")))


def _canonical_digest(value: str) -> str:
    return value.removeprefix("sha256:").casefold()


def _ranks(value: object, expected: Iterable[int] | None) -> list[int]:
    if (not isinstance(value, list) or any(type(rank) is not int or rank < 0 for rank in value)
            or len(set(value)) != len(value) or value != sorted(value)):
        raise ValueError("Source ranks are not ordered")
    if expected is not None and value != list(expected):
        raise ValueError("Source ranks differ from the expected order")
    return value


def validate_async_quality_receipt(
    receipt: object, *, expected_ranks: Iterable[int] | None = None,
) -> dict:
    """Validate a portable asynchronous receipt and return a quality verdict.

    Required fields are deliberately media-neutral. Each artifact carries its
    candidate and reference digest, so callers can use PCM, video, text or any
    other complete output without task-specific defaults.
    """
    if not isinstance(receipt, Mapping) or set(receipt) != {
        "status", "events", "source_ranks", "artifacts", "fallback",
        "model_performance_score_eligible", "execution_acceleration_seconds",
    }:
        raise ValueError("Invalid asynchronous quality receipt")
    if type(receipt["model_performance_score_eligible"]) is not bool:
        raise ValueError("Invalid model-performance score eligibility")
    events = receipt["events"]
    if (not isinstance(events, Mapping) or set(events) != {"expected", "completed"}
            or any(type(events[key]) is not int or events[key] < 0
                   for key in ("expected", "completed"))
            or events["completed"] != events["expected"]):
        raise ValueError("Asynchronous events are incomplete")
    _ranks(receipt["source_ranks"], expected_ranks)
    artifacts = receipt["artifacts"]
    if (not isinstance(artifacts, Mapping) or not artifacts
            or any(not isinstance(value, Mapping)
                   or set(value) != {"sha256", "reference_sha256"}
                   or not _digest(value["sha256"])
                   or not _digest(value["reference_sha256"])
                   for value in artifacts.values())):
        raise ValueError("Invalid asynchronous output artifacts")
    parity = all(_canonical_digest(value["sha256"]) == _canonical_digest(value["reference_sha256"])
                 for value in artifacts.values())
    fallback = receipt["fallback"]
    if (not isinstance(fallback, Mapping)
            or set(fallback) != {"mode", "status", "score_eligible"}
            or fallback["mode"] not in {"none", "hot", "cold"}
            or fallback["status"] not in {"not_used", "completed", "failed"}
            or type(fallback["score_eligible"]) is not bool):
        raise ValueError("Invalid asynchronous fallback receipt")
    if fallback["mode"] == "cold" and (
        fallback["status"] != "completed" or fallback["score_eligible"]
    ):
        raise ValueError("Cold fallback must complete without a performance score")
    acceleration = receipt["execution_acceleration_seconds"]
    if (acceleration is not None
            and (type(acceleration) not in (int, float) or not math.isfinite(acceleration)
                 or acceleration < 0)):
        raise ValueError("Invalid execution acceleration")
    if receipt["status"] not in {"completed", "failed", "fallback"}:
        raise ValueError("Invalid asynchronous status")
    quality = (receipt["status"] == "completed"
               and fallback["status"] != "failed"
               and events["completed"] == events["expected"])
    quality = quality and parity
    return {
        "verdict": "PASS" if quality else "FAIL",
        "quality_pass": quality,
        "model_performance_score_eligible": bool(
            quality and receipt["model_performance_score_eligible"]
            and fallback["score_eligible"]
        ),
        "execution_acceleration_seconds": acceleration,
        "fallback_mode": fallback["mode"],
    }
